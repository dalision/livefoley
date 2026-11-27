#!/usr/bin/env python
# Copyright (c) 2026 The LiveFoley Authors.
# Licensed under CC BY-NC 4.0 (see LICENSE).
"""LiveFoley inference: video (+ optional caption) -> 48 kHz stereo audio.

    # one video, no caption (V2A)
    python inference.py --input clip.mp4 --output out/
    # one video with a caption (VT2A)
    python inference.py --input clip.mp4 --caption "a dog barks twice" --output out/
    # a jsonl file: one {"video": ..., "caption": ... (optional), "id": ... (optional)} per line
    python inference.py --input examples/demo.jsonl --output out/

Defaults are the paper setting: hop 0.16 s ("016"), CFG 6.0, 20 Euler steps,
k_inf 0.15. Each clip uses at most its first 9.92 s (the training window); longer
inputs are truncated with a warning. Writes <id>.wav (PCM 16-bit, 48 kHz stereo)
and, unless --no_mux, <id>.mp4 (the input video with the generated audio).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="a video file or a .jsonl list")
    ap.add_argument("--caption", default=None, help="caption for a single --input video (ignored for jsonl)")
    ap.add_argument("--output", default="outputs", help="output directory")
    ap.add_argument("--weights", default=str(REPO / "weights" / "livefoley"),
                    help="directory with livefoley.safetensors, config.json, tokenizer/")
    ap.add_argument("--hop", default="016", choices=["008", "016", "032"],
                    help="video hop: 0.08 / 0.16 / 0.32 s (one model serves all three)")
    ap.add_argument("--cfg", type=float, default=6.0, help="classifier-free guidance scale")
    ap.add_argument("--steps", type=int, default=20, help="Euler steps of the local DiT")
    ap.add_argument("--k_inf", type=float, default=0.15, help="inference noise on the local-encoder input")
    ap.add_argument("--seed", type=int, default=0, help="random seed (set before every clip)")
    ap.add_argument("--max_seconds", type=float, default=9.92, help="use at most this many seconds (<= 9.92)")
    ap.add_argument("--no_mux", action="store_true", help="do not write the muxed mp4")
    ap.add_argument("--no_text", action="store_true", help="ignore captions (pure video-to-audio)")
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile the local DiT with CUDA graphs (~3.8x faster per clip; needs Triton; "
                         "the paper's evaluation used it)")
    ap.add_argument("--kernels", default=None, choices=["exact", "fast", "off"],
                    help="level of the hand-written Triton kernels (default exact = bit-identical ones only; "
                         "off = PyTorch ops; does not affect --compile)")
    ap.add_argument("--no_triton", action="store_true",
                    help="run without Triton (kernels and torch.compile off): ~5x slower, outputs still correct. "
                         "Also: env LIVEFOLEY_NO_TRITON=1")
    ap.add_argument("--frontend_chunk", type=int, default=0,
                    help="Synchformer windows per batch (0 = all at once, ~12 GiB for 9.92 s; e.g. 16 to "
                         "save memory, features then differ in the last bits)")
    ap.add_argument("--feature_cache", default=None,
                    help="directory of per-clip Synchformer features <id>.npz (read if present and made "
                         "from the same video / max_seconds, written otherwise)")
    ap.add_argument("--pad_to_sec", type=float, default=0.0,
                    help="zero-pad / trim every wav to this length (9.92 for av-benchmark)")
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th item starting at i")
    ap.add_argument("--resume", action="store_true", help="skip items whose wav already exists")
    ap.add_argument("--device", default="cuda", help="CUDA device, e.g. cuda or cuda:1 (CPU is not supported)")
    return ap.parse_args()


def read_items(args):
    inp = Path(args.input)
    if not inp.exists():
        raise SystemExit(f"--input not found: {inp}")
    if inp.suffix.lower() == ".jsonl":
        if args.caption:
            print("[livefoley] warning: --caption is ignored for a jsonl input (use the per-line 'caption' field)")
        items = []
        for ln, line in enumerate(inp.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                it = json.loads(line)
            except json.JSONDecodeError as e:
                raise SystemExit(f"{inp}:{ln}: invalid JSON ({e})")
            video = it.get("video") or it.get("video_path") if isinstance(it, dict) else None
            if not video:
                raise SystemExit(f"{inp}:{ln}: missing 'video' field")
            if not os.path.isabs(video):        # relative to the jsonl file first, then to the cwd
                cands = [inp.parent / video, Path(video)]
                found = next((c for c in cands if c.exists()), None)
                if found is None:
                    raise SystemExit(f"{inp}:{ln}: video not found: {video} (tried {', '.join(map(str, cands))})")
                video = str(found.resolve())
            elif not os.path.exists(video):
                raise SystemExit(f"{inp}:{ln}: video not found: {video}")
            cap = it.get("caption")
            if cap is not None and not isinstance(cap, str):
                raise SystemExit(f"{inp}:{ln}: 'caption' must be a string")
            items.append({"id": str(it.get("id") or Path(video).stem), "video": video, "caption": cap, "line": ln})
    else:
        items = [{"id": inp.stem, "video": str(inp), "caption": args.caption, "line": 0}]
    seen = {}
    for it in items:
        if it["id"] in seen:
            raise SystemExit(f"duplicate output id '{it['id']}' (lines {seen[it['id']]} and {it['line']}): "
                             "give the items distinct 'id' fields so outputs do not overwrite each other")
        seen[it["id"]] = it["line"]
    return items


def parse_shard(s):
    try:
        i, n = (int(x) for x in s.split("/"))
        assert n >= 1 and 0 <= i < n
        return i, n
    except Exception:  # noqa: BLE001
        raise SystemExit(f"--shard must be 'i/n' with 0 <= i < n, got {s!r}")


def write_wav(path, wav, sr, pad_to=None):
    import soundfile as sf
    arr = wav.detach().float().cpu().numpy().T                      # (N, C)
    if pad_to:
        if arr.shape[0] > pad_to:
            arr = arr[:pad_to]
        elif arr.shape[0] < pad_to:
            arr = np.pad(arr, ((0, pad_to - arr.shape[0]), (0, 0)))
    arr = np.clip(arr, -1.0, 1.0)
    tmp = f"{path}.tmp.{os.getpid()}.wav"
    sf.write(tmp, arr, sr, format="WAV", subtype="PCM_16")
    os.replace(tmp, path)


def cache_key(video, max_seconds):
    return hashlib.sha1(f"{os.path.abspath(video)}|{max_seconds:.4f}".encode()).hexdigest()


def main():
    args = parse_args()
    if not (0 < args.max_seconds <= 9.92 + 1e-9):
        raise SystemExit(f"--max_seconds must be in (0, 9.92]: LiveFoley generates at most 9.92 s per clip "
                         f"(got {args.max_seconds})")
    si, sn = parse_shard(args.shard)
    items = read_items(args)

    import torch
    from livefoley import kernels
    from livefoley import video as V
    from livefoley.pipeline import LiveFoleyPipeline

    if args.kernels:
        kernels.set_level(args.kernels)
    items = [it for i, it in enumerate(items) if i % sn == si]
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.resume:
        items = [it for it in items if not (out_dir / f"{it['id']}.wav").exists()]
    if not items:
        print("nothing to do")
        return
    if args.no_text:
        for it in items:
            it["caption"] = None

    t0 = time.time()
    try:
        pipe = LiveFoleyPipeline.from_pretrained(args.weights, device=args.device, k_inf=args.k_inf,
                                                 load_text=any((it["caption"] or "").strip() for it in items),
                                                 allow_no_triton=True if args.no_triton else None)
    except (FileNotFoundError, RuntimeError) as e:
        raise SystemExit(str(e))
    if args.compile:
        pipe.enable_compile()
    print(f"[livefoley] loaded in {time.time() - t0:.1f}s | hop {args.hop} cfg {args.cfg} steps {args.steps} "
          f"k_inf {args.k_inf} seed {args.seed} kernels {kernels.get_level()} | {len(items)} item(s)", flush=True)

    sr = pipe.sample_rate
    pad_to = int(round(args.pad_to_sec * sr)) if args.pad_to_sec > 0 else None
    cache = Path(args.feature_cache) if args.feature_cache else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    n_ok = n_fail = 0
    with tempfile.TemporaryDirectory() as work:
        for i, it in enumerate(items):
            t1 = time.time()
            try:
                npz = cache / f"{it['id']}.npz" if cache else None
                key = cache_key(it["video"], args.max_seconds)
                rows = None
                if npz is not None and npz.exists():
                    with np.load(npz) as z:
                        # files written by this script carry a key; external feature files without one
                        # (same format: syncwin fp16 (n, 8, 768), n_frames) are trusted as they are
                        if "key" not in z.files or str(z["key"]) == key:
                            rows = torch.from_numpy(np.ascontiguousarray(z["syncwin"]))
                            n_frames = min(int(z["n_frames"]), V.tokens_for_seconds(args.max_seconds))
                            n_frames -= n_frames % 2
                if rows is None:
                    rows, n_frames, _ = pipe.video_to_grid_rows(it["video"], work, args.max_seconds,
                                                                args.frontend_chunk)
                    if npz is not None:
                        tmp = str(npz) + f".tmp.{os.getpid()}.npz"
                        np.savez(tmp, syncwin=rows.numpy(), n_frames=np.int64(n_frames), key=np.str_(key))
                        os.replace(tmp, npz)
                caption = (it["caption"] or "").strip() or None
                tf = pipe.encode_caption(caption)
                wav, _ = pipe.generate_from_grid_rows(rows, n_frames, args.hop, tf, args.cfg, args.steps, args.seed)
                wav_path = out_dir / f"{it['id']}.wav"
                write_wav(wav_path, wav, sr, pad_to)
                if not args.no_mux:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        V.mux(it["video"], str(wav_path), str(out_dir / f"{it['id']}.mp4"), wav.shape[-1] / sr)
                n_ok += 1
                print(f"[{i + 1}/{len(items)}] {it['id']}: {wav.shape[-1] / sr:.2f}s audio "
                      f"{'with' if caption else 'without'} caption in {time.time() - t1:.1f}s", flush=True)
            except Exception as e:  # noqa: BLE001
                n_fail += 1
                print(f"[{i + 1}/{len(items)}] {it['id']}: FAILED {type(e).__name__}: {e}", flush=True)
    print(f"[livefoley] done: {n_ok} ok, {n_fail} failed -> {out_dir}", flush=True)
    if n_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
