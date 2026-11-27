#!/usr/bin/env python
# Copyright (c) 2026 The LiveFoley Authors.
# Licensed under CC BY-NC 4.0 (see LICENSE).
"""Streaming demo: feed a video frame by frame (optionally paced at 25 fps, as a live
camera would) and write the audio that was produced chunk by chunk.

    python scripts/stream_demo.py --input examples/assets/police_chase.mp4 --realtime --fast \
        --caption "A police siren wails as engines roar and tires screech." --output outputs/stream_police.wav

Every 80 ms audio chunk is generated from the video seen so far (no look-ahead beyond the
current window). At most 9.92 s are streamed per session. The streaming output is not
identical to inference.py's offline output (see README, "Streaming").
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="video file (the first 9.92 s are streamed)")
    ap.add_argument("--caption", default=None, help="optional caption")
    ap.add_argument("--output", default="outputs/stream.wav", help="wav file for the streamed audio")
    ap.add_argument("--weights", default=str(REPO / "weights" / "livefoley"), help="packed weights directory")
    ap.add_argument("--hop", default="016", choices=["008", "016", "032"], help="video hop (0.08/0.16/0.32 s)")
    ap.add_argument("--cfg", type=float, default=6.0, help="classifier-free guidance scale")
    ap.add_argument("--steps", type=int, default=20, help="Euler steps of the local DiT")
    ap.add_argument("--context", type=int, default=8,
                    help="VAE decode context in 80 ms patches (quality/latency knob; 32 = closer to offline)")
    ap.add_argument("--seed", type=int, default=0, help="random seed")
    ap.add_argument("--realtime", action="store_true", help="release frames on the wall clock at 25 fps")
    ap.add_argument("--fast", action="store_true",
                    help="low-latency setup: Triton 'fast' kernels + cuDNN autotuning + torch.compile; "
                         "runs one discarded warm-up stream first")
    ap.add_argument("--no_triton", action="store_true",
                    help="run without Triton (much slower than real time; for testing only)")
    args = ap.parse_args()

    import soundfile as sf
    import torch
    from livefoley import kernels
    from livefoley import video as V
    from livefoley.pipeline import LiveFoleyPipeline

    if args.fast:
        kernels.set_level("fast")
    try:
        pipe = LiveFoleyPipeline.from_pretrained(args.weights, load_text=bool(args.caption),
                                                 allow_no_triton=True if args.no_triton else None)
    except (FileNotFoundError, RuntimeError) as e:
        raise SystemExit(str(e))
    if args.fast and pipe.triton:
        torch.backends.cudnn.benchmark = True
        pipe.enable_compile(streaming=True)
    with tempfile.TemporaryDirectory() as work:
        V.check_input(args.input)
        v25 = V.reencode_25fps(args.input, str(Path(work) / "in25.mp4"), V.MAX_SECONDS)
        frames, n = V.load_frames_25fps(v25, source_name=args.input)

    def run(realtime):
        sess = pipe.start_stream(hop=args.hop, caption=args.caption, max_seconds=n / V.TOKEN_RATE,
                                 cfg=args.cfg, steps=args.steps, context_patches=args.context, seed=args.seed)
        chunks, first = [], None
        t0 = time.perf_counter()
        for k in range(frames.shape[0]):
            if realtime:
                while time.perf_counter() - t0 < (k + 1) / V.VIDEO_FPS:
                    time.sleep(0.0005)
            sess.push_frames(frames[k:k + 1])
            for chunk in sess.pop_chunks():
                if first is None:
                    first = time.perf_counter() - t0
                chunks.append(chunk)
            if sess.done:
                break
        sess.close()
        return chunks, first, time.perf_counter() - t0

    if args.fast and pipe.triton:
        t = time.perf_counter()
        run(False)                     # compiles CUDA graphs and autotunes cuDNN for these shapes
        print(f"warm-up stream: {time.perf_counter() - t:.1f}s")
    chunks, first, total = run(args.realtime)
    wav = torch.cat(chunks, dim=-1)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, wav.clamp(-1, 1).numpy().T, pipe.sample_rate, subtype="PCM_16")
    print(f"{len(chunks)} chunks ({wav.shape[-1] / pipe.sample_rate:.2f}s audio) in {total:.2f}s; "
          f"first chunk after {first * 1e3:.0f} ms{' (real-time pacing)' if args.realtime else ''} -> {args.output}")


if __name__ == "__main__":
    main()
