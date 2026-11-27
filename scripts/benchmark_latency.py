#!/usr/bin/env python
# Copyright (c) 2026 The LiveFoley Authors.
# Licensed under CC BY-NC 4.0 (see LICENSE).
"""Streaming latency benchmark: time-to-first-frame (TTFF) and real-time factor (RTF).

    python scripts/benchmark_latency.py --input examples/demo.jsonl
    python scripts/benchmark_latency.py --input my_clip.mp4 --hops 016 --texts none

Definitions
  TTFF  video frames are released on the wall clock at 25 fps. TTFF is the time from
        the first frame to the first playable 80 ms audio chunk on the host. It includes
        the structural wait for the first video window (2 / 4 / 8 frames for hop
        008 / 016 / 032) plus all compute (Synchformer window, reducer, LM prefill and
        step, local DiT, streaming VAE decode, device-to-host copy).
        "Glitch-free start" is the smallest start delay at which no later chunk would
        arrive late (max_i(t_i - 0.08 i)).
  RTF   serial compute time / audio duration = decode RTF (LM + local DiT + local
        encoder + streaming VAE, measured on whole clips) + front-end RTF (one
        Synchformer window + reducer row, times windows per second of audio).
        RTF < 1 means faster than real time on a single stream without pipelining.
  The caption is encoded by T5 before the stream starts (not part of TTFF; ~a few ms).
  Every (hop, text) configuration is warmed up first, offline and through one discarded
  streaming session, so compilation and cuDNN autotuning are not part of the timings.

Default configuration = the fastest one: Triton kernel level "fast", cuDNN autotuning,
and torch.compile with CUDA graphs for the local DiT, the LM decoding step and the
local encoder (--compile 2). CFG 6, 20 Euler steps, k_inf 0.15, 8-patch VAE context.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

PATCH_SEC = 0.08
WIN_PERIOD = {"008": 0.08, "016": 0.16, "032": 0.32}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(REPO / "examples" / "demo.jsonl"), help="video file or jsonl")
    ap.add_argument("--weights", default=str(REPO / "weights" / "livefoley"))
    ap.add_argument("--hops", default="008,016,032")
    ap.add_argument("--texts", default="text,none", help="'text' uses the jsonl caption (or --caption)")
    ap.add_argument("--caption", default="Ambient sound matching the scene.",
                    help="caption for clips that have none (text runs)")
    ap.add_argument("--cfg", type=float, default=6.0)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--k_inf", type=float, default=0.15)
    ap.add_argument("--compile", type=int, default=2, choices=[0, 1, 2],
                    help="0 eager | 1 local DiT CUDA graphs | 2 + LM step and local encoder")
    ap.add_argument("--kernels", default="fast", choices=["off", "exact", "fast"])
    ap.add_argument("--cudnn_benchmark", type=int, default=1)
    ap.add_argument("--no_triton", action="store_true",
                    help="measure without Triton (kernels off, no torch.compile)")
    ap.add_argument("--max_clips", type=int, default=3)
    ap.add_argument("--frontend_reps", type=int, default=40)
    ap.add_argument("--out", default="latency.json")
    return ap.parse_args()


def p50(xs):
    return statistics.median(xs) if xs else float("nan")


def main():
    args = parse_args()
    import torch
    from livefoley import kernels
    from livefoley import video as V
    from livefoley.pipeline import LiveFoleyPipeline
    from livefoley.vae.streaming import StreamingVAEDecoder

    kernels.set_level(args.kernels)
    try:
        pipe = LiveFoleyPipeline.from_pretrained(args.weights, k_inf=args.k_inf,
                                                 allow_no_triton=True if args.no_triton else None)
    except (FileNotFoundError, RuntimeError) as e:
        raise SystemExit(str(e))
    if not pipe.triton:
        args.compile = 0
    torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark)
    if args.compile >= 1:
        pipe.enable_compile(streaming=args.compile >= 2)
    m, dev = pipe.model, pipe.device

    # ---- clips ---------------------------------------------------------------
    inp = Path(args.input)
    if inp.suffix == ".jsonl":
        items = []
        for line in inp.read_text().splitlines():
            if line.strip():
                it = json.loads(line)
                v = it.get("video") or it.get("video_path")
                v = v if os.path.isabs(v) else str((inp.parent / v) if (inp.parent / v).exists() else Path(v).resolve())
                items.append({"video": v, "caption": it.get("caption")})
    else:
        items = [{"video": str(inp), "caption": None}]
    items = items[: args.max_clips]
    clips = []
    with tempfile.TemporaryDirectory() as work:
        for it in items:
            V.check_input(it["video"])
            v25 = V.reencode_25fps(it["video"], os.path.join(work, Path(it["video"]).stem + "_25.mp4"), V.MAX_SECONDS)
            frames, n = V.load_frames_25fps(v25, source_name=it["video"])
            rows = V.grid_rows_from_frames(frames, n, pipe.synchformer, dev)
            cap = (it["caption"] or "").strip() or args.caption
            clips.append({"name": Path(it["video"]).stem, "frames": frames, "n": n, "rows": rows,
                          "tf": pipe.encode_caption(cap), "caption": cap})
    print(f"[bench] {torch.cuda.get_device_name(0)} | torch {torch.__version__} | kernels {kernels.get_level()} "
          f"| compile {args.compile} | cudnn.benchmark {bool(args.cudnn_benchmark)} | clips "
          + ", ".join(f"{c['name']} ({c['n'] * PATCH_SEC:.2f}s)" for c in clips), flush=True)

    def tokens(c, hop):
        rows = V.select_rows(c["rows"], c["n"], hop).unsqueeze(0).to(dev).float()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            tok = m.reduce_sync_windows(rows, hop)
        return tok[:, : min(c["n"], tok.shape[1])].clone()

    # ---- 1) front end: one Synchformer window + one reducer row --------------
    win = clips[0]["frames"][:16]
    def frontend_once(hop):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        x = win.permute(1, 0, 2, 3).unsqueeze(0).unsqueeze(0).to(dev)
        x = V.normalize_frames_u8(x, torch.float32)
        with torch.inference_mode():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = pipe.synchformer(x)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                m.sync_bridge.set_mode(hop)
                m.sync_bridge.forward_window(f.float().reshape(1, 8, -1), 5)
        torch.cuda.synchronize()
        return time.perf_counter() - t0
    for _ in range(5):
        frontend_once("016")
    fe = [frontend_once("016") for _ in range(args.frontend_reps)]
    fe_row = p50(fe)
    print(f"[bench] front end per window: {fe_row * 1e3:.1f} ms (p50)", flush=True)

    # ---- 2) decode RTF on whole clips --------------------------------------------
    def run_decode(tok, tf, hop):
        m.set_hop(hop)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            sdec = StreamingVAEDecoder(pipe.vae, m.patch_size, 8)
            gen = m.generate_streaming(tok, n_steps=tok.shape[1], inference_timesteps=args.steps,
                                       cfg_value=args.cfg, text_feats=tf)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            last = 0.0
            for p in gen:
                sdec.push(p).cpu()
                last = time.perf_counter() - t0
        return last / (tok.shape[1] * PATCH_SEC)

    results = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "kernels": kernels.get_level(),
               "compile": args.compile, "cudnn_benchmark": bool(args.cudnn_benchmark), "cfg": args.cfg,
               "steps": args.steps, "k_inf": args.k_inf, "frontend_window_ms": fe_row * 1e3, "runs": []}
    hops = [h.strip() for h in args.hops.split(",") if h.strip()]
    texts = [t.strip() for t in args.texts.split(",") if t.strip()]
    for hop in hops:
        toks = [tokens(c, hop) for c in clips]
        for text in texts:
            for c, tok in zip(clips, toks):                       # warm-up (compiles, autotunes)
                run_decode(tok, c["tf"] if text == "text" else None, hop)
            rtf_dec = statistics.mean(run_decode(tok, c["tf"] if text == "text" else None, hop)
                                      for c, tok in zip(clips, toks))
            fe_rtf = fe_row / WIN_PERIOD[hop]
            # ---- 3) real-time simulation (frames paced at 25 fps) ----------------
            def simulate(c, paced=True):
                sess = pipe.start_stream(hop=hop, caption=c["caption"] if text == "text" else None,
                                         max_seconds=c["n"] / V.TOKEN_RATE, cfg=args.cfg, steps=args.steps)
                emit = []
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for k in range(c["frames"].shape[0]):
                    target = (k + 1) / 25.0                       # frame k is fully available
                    while paced and time.perf_counter() - t0 < target:
                        time.sleep(0.0005)
                    sess.push_frames(c["frames"][k:k + 1])
                    for _ in sess.pop_chunks():
                        emit.append(time.perf_counter() - t0)
                    if sess.done:
                        break
                sess.close()
                return emit
            simulate(clips[0], paced=False)                       # warm-up through the streaming path
            ttffs, unders, safes = [], [], []
            for c in clips:
                emit = simulate(c)
                ttff = emit[0]
                ttffs.append(ttff)
                unders.append(sum(1 for i, e in enumerate(emit) if e - (ttff + PATCH_SEC * i) > 1e-3))
                safes.append(max(e - PATCH_SEC * i for i, e in enumerate(emit)))   # start delay with no underrun
            r = {"hop": hop, "text": text, "ttff_ms": statistics.mean(ttffs) * 1e3,
                 "ttff_ms_per_clip": [round(t * 1e3, 1) for t in ttffs], "underruns": unders,
                 "glitch_free_start_ms": statistics.mean(safes) * 1e3,
                 "rtf_decode": rtf_dec, "rtf_frontend": fe_rtf, "rtf_total": rtf_dec + fe_rtf}
            results["runs"].append(r)
            print(f"[bench] hop {hop} {text:4s}: TTFF {r['ttff_ms']:.0f} ms | RTF {r['rtf_total']:.3f} "
                  f"(decode {rtf_dec:.3f} + front end {fe_rtf:.3f}) | underruns {unders} | glitch-free start "
                  f"{r['glitch_free_start_ms']:.0f} ms", flush=True)
    results["peak_mem_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[bench] saved {args.out}")


if __name__ == "__main__":
    main()
