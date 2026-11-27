# Streaming

This page describes real-time generation from incoming frames, the latency benchmark, and how streamed output relates to offline output.

## Session API

The `pipe.start_stream()` method returns a session that consumes 25 fps frames (uint8, (F, 3, 224, 224)) as they arrive. The `push_frames()` method stores frames right away (the first frame and the last 16 are kept). Every 2, 4 or 8 frames (for hop 008, 016 or 032), it completes one 16-frame Synchformer window and reduces it to 1, 2 or 4 video tokens. The `pop_chunks()` method then generates, decodes and yields every 80 ms audio chunk as soon as it is computed (via the LM step, the local DiT and the sliding-window VAE decode). Patch i only needs video tokens 0..i. The `step(frames)` method combines `push_frames` and returns all ready chunks as a list. You can check `sess.done`; frames that arrive after the session has produced its T = max_seconds x 12.5 chunks are ignored. Call `close()` at the end.

```python
from livefoley import video as V
frames, n = V.load_frames_25fps(V.reencode_25fps("clip.mp4", "/tmp/clip25.mp4"))   # (2n, 3, 224, 224) uint8
sess = pipe.start_stream(hop="008", caption="engine revving", max_seconds=n / 12.5, context_patches=8)
for k in range(frames.shape[0]):                  # e.g. one camera frame every 40 ms
    sess.push_frames(frames[k:k+1])
    for chunk in sess.pop_chunks():               # (2, 3840) float32 = 80 ms at 48 kHz
        play(chunk)
    if sess.done: break                           # at most 9.92 s per session
sess.close()
```

* `hop`: `008`, `016` or `032` (default `016`).
* `caption`: optional.
* `max_seconds`: must be <= 9.92. A session produces at most 9.92 s (124 chunks of 80 ms) and must be at least one hop.
* `cfg`: 6.0.
* `steps`: 20.
* `context_patches`: 8. This is the left context of the sliding-window VAE decode in 80 ms patches.
* `seed`: 0.

### Changing the caption on the fly

```python
pipe.model.set_text(pipe.encode_caption("new caption"))   # between two chunks; None removes the caption
```

Only the caption K/V is recomputed. The audio KV cache and the DiT history are kept, and the new caption applies from the next generated patch. It needs a running stream (the first caption is the `caption` argument of `start_stream`) and the caption encoder loaded (`from_pretrained(..., load_text=True)`, the default).

### `scripts/stream_demo.py`

```bash
python scripts/stream_demo.py --input examples/assets/police_chase.mp4 --realtime --fast \
    --caption "A police siren wails as engines roar and tires screech." --output outputs/stream_police.wav
```

This script runs the loop above on a video file (first 9.92 s) and writes the streamed audio. With `--fast` it first warms up silently (~2 min the first time) before the paced stream starts. It prints the number of chunks, the wall time and when the first chunk arrived.

* `--input`: required.
* `--caption`: optional.
* `--output`: default `outputs/stream.wav`.
* `--weights`: packed weights directory.
* `--hop`: default `016`.
* `--cfg`: 6.0.
* `--steps`: 20.
* `--context`: 8 (VAE decode context in 80 ms patches; 32 = closer to offline).
* `--seed`: 0.
* `--realtime`: release frames on the wall clock at 25 fps.
* `--fast`: Triton `fast` kernels + cuDNN autotuning + `torch.compile`, and one discarded warm-up stream first.
* `--no_triton`: run without Triton (much slower than real time; for testing only).

## Warm-up for real-time use

For real-time use, enable the fast path (`kernels.set_level("fast")`, `torch.backends.cudnn.benchmark = True`, `pipe.enable_compile(streaming=True)`) and run one discarded stream with the same hop before going live. The first stream compiles CUDA graphs and autotunes cuDNN and is far slower than real time. `stream_demo.py --fast` and the latency benchmark do this.

```python
from livefoley import kernels
import torch
kernels.set_level("fast")
torch.backends.cudnn.benchmark = True
pipe.enable_compile(streaming=True)
```

Real-time streaming needs Triton (required by default, see [PERFORMANCE.md](PERFORMANCE.md#triton-is-required)); without it (`--no_triton`) the RTF at hop 0.08 s is 3.27 to 3.56, far from real time.

## Streaming vs. offline output

Streamed samples diverge from `inference.py` output even with the same seed, for two reasons. (1) The VAE decoder has causal attention with unbounded context; streaming decodes each chunk with only `context_patches` patches of left context. On the same latents (an example clip) the default 8 gives ~31.5 dB SNR against the whole-clip decode (worst 80 ms chunk ~15 dB, i.e. audible); 32 gives ~45 and 34 dB at a higher per-chunk cost. (2) The streaming front-end runs the Synchformer on one window at a time, which uses different GPU kernels than the offline 124-window batch. All metrics in the paper and the README are computed offline.

## Latency

Measurements use a fresh environment built from `environment.yml` (pinned Triton 3.6.0), a single stream on one otherwise idle NVIDIA A800 80GB, three 9.92 s VGGSound test clips (`XE4NRSDLYG8_000020`, `wTviJbMRU18_000223` and `2qg5P9IJ_9U_000070`), CFG 6, 20 steps, k_inf 0.15 and `scripts/benchmark_latency.py` defaults (Triton level `fast`, cuDNN autotuning, `torch.compile` with CUDA graphs for the local DiT, the LM step and the local encoder, and an 8-patch VAE context). Every configuration is warmed up first, offline and through one discarded streaming session, so compilation and autotuning are not part of the timings.

* TTFF: frames are released on the wall clock at 25 fps. This is the time from the first frame to the first playable 80 ms chunk on the host, including the structural wait for the first window (2, 4 or 8 frames for hop 008, 016 or 032) and all compute (Synchformer window, reducer, LM prefill and step, local DiT, streaming VAE decode, device-to-host copy). The caption is encoded by T5 before the stream starts and is not included (a few ms).
* RTF: serial compute time / audio duration. This equals the decode RTF (LM + local DiT + local encoder + streaming VAE, measured on whole clips) + the front-end RTF (one Synchformer window + reducer row, times windows per second of audio). The front end is included, with no pipelining. RTF < 1 means faster than real time.
* Glitch-free start: the smallest start delay at which no later chunk would arrive late (reported by the benchmark).

| hop | TTFF (w/o text) | TTFF (w/ text) | RTF (w/o text) | RTF (w/ text) |
|---|---|---|---|---|
| 0.08 s | 162 ms | 159 ms | 0.653 | 0.652 |
| 0.16 s | 239 ms | 240 ms | 0.562 | 0.563 |
| 0.32 s | 397 ms | 398 ms | 0.517 | 0.517 |

TTFF is the structural wait for the first window (80, 160 or 320 ms of video) plus ~80 ms of compute. No chunk arrived late after the first one (0 late chunks). The decode RTF is the same for every hop. The hop 0.08 s RTF is higher because the Synchformer (~14 ms per window) runs every 80 ms instead of every 160 or 320 ms.

An earlier run of the same setup gave TTFF 159 / 238 / 399 ms and RTF 0.658 / 0.566 / 0.520 (w/o text). On a shared machine whose CPU is busy with other jobs, TTFF stays the same but late chunks appear, because the decode loop is bound by CPU kernel-launch overhead. Without Triton (`--no_triton`, hop 0.08 s) the RTF is 3.27 to 3.56, which is not real time.

Reproduce with

```bash
python scripts/benchmark_latency.py --input examples/demo.jsonl
python scripts/benchmark_latency.py --input my_clip.mp4 --hops 016 --texts none
```

The benchmark takes ~8 to 9 min; the first 2 to 3 min are warm-up and compilation with no output. The first command uses the first three example clips (`police_chase`, `vr_table_tennis`, `neon_street`), so numbers differ slightly from the table (we measured TTFF 155 / 235 / 395 ms and RTF 0.633 / 0.552 / 0.511 for hops 0.08 / 0.16 / 0.32 s on an A800). With `stream_demo.py --realtime --fast` on `police_chase` (hop 0.16 s, caption) the first chunk arrived after 242 ms and 122 chunks (9.76 s) streamed in 9.85 s. Peak GPU memory is ~38 GiB. Flags:

* `--hops`: default `008,016,032`.
* `--texts`: default `text,none`. `text` uses the jsonl caption or `--caption` (default "Ambient sound matching the scene.").
* `--cfg`, `--steps`, `--k_inf`.
* `--compile`: 0 eager, 1 local DiT CUDA graphs, 2 (default) + LM step and local encoder.
* `--kernels`: default `fast`.
* `--cudnn_benchmark`: default 1.
* `--no_triton`: measure without Triton (kernels off, no `torch.compile`).
* `--max_clips`: default 3.
* `--frontend_reps`: default 40.
* `--out`: default `latency.json`.
