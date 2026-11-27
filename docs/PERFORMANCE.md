# Performance: Triton and torch.compile

LiveFoley's real-time speed comes from Triton (custom GPU kernels) and `torch.compile` with CUDA graphs; this page covers the Triton requirement and self-check, running without Triton, `torch.compile`, the kernel levels and Triton versions.

## Triton is required

Triton is pinned as `triton==3.6.0` in `environment.yml` and `requirements.txt`, the exact version torch 2.11.0+cu128 requires, so `pip check` passes. At start-up every entry point (`inference.py`, `scripts/stream_demo.py`, `scripts/benchmark_latency.py`, `LiveFoleyPipeline.from_pretrained`) runs a self-check and stops with an error if Triton is missing, cannot be imported, is older than 3.0, or cannot compile and launch our kernels; the error names the problem and the fix.

The self-check compiles and launches each custom kernel (VAE SnakeBeta, Synchformer divided attention exact + fast, fused add/LayerNorm) and a small `torch.compile` graph once on the GPU, and compares them with the PyTorch reference. It runs in a subprocess, so a crash inside the CUDA driver is caught and reported (with the `export LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:$LD_LIBRARY_PATH` hint) instead of killing the program. A PASS is cached in `~/.cache/livefoley/selfcheck.json` and re-checked when python, torch, triton, the GPU, the driver or `LD_LIBRARY_PATH` change, so later runs add no start-up time; the first check takes ~20 s.

Run it by hand right after installing (required):

```bash
python scripts/check_env.py      # prints torch / triton / CUDA / driver / ffmpeg versions and runs the self-check
# ... Triton        PASS
# RESULT: PASS
```

`check_env.py` always re-runs the self-check (it ignores the cache) and exits with code 0 only on PASS; `python -m livefoley.selfcheck` (with `src/` on the path) runs the self-check alone.

## Running without Triton

`--no_triton` (`inference.py`, `stream_demo.py`, `benchmark_latency.py`), `allow_no_triton=True` (`LiveFoleyPipeline.from_pretrained`) or the environment variable `LIVEFOLEY_NO_TRITON=1` skip the check and print a prominent warning. The custom kernels and `torch.compile` are then disabled. Outputs are still correct (identical to `--kernels off` eager output), but generation is about 5x slower and not real time: measured RTF at hop 0.08 s (single stream, A800, CFG 6, 20 steps) is 3.27 to 3.56 without Triton versus 0.65 with it. Use it only for testing on machines where Triton cannot work.

## torch.compile

* `inference.py --compile` compiles the local DiT with CUDA graphs (`mode="reduce-overhead"`), ~3.8x faster per clip after the first; this is what the paper's evaluation used (reference speed ~8 s per 10 s clip per A800, two workers per 80 GB GPU).
* `pipe.enable_compile(streaming=True)` additionally compiles the LM decoding step and the local encoder (the low-latency configuration of the benchmark; `stream_demo.py --fast` uses it).
* `torch.compile` needs Triton; under the no-Triton opt-out it is skipped with a one-line message.
* `torch._dynamo.config.suppress_errors` is set, so a module that fails to compile stays in eager mode instead of stopping the run.
* Eager and compiled results are statistically equivalent but not bit-identical.
* The first clip or stream pays the compile time; for streaming, warm up first (see [STREAMING.md](STREAMING.md#warm-up-for-real-time-use)).

## Triton kernels

`--kernels {exact,fast,off}` (or `LIVEFOLEY_KERNELS`, or `livefoley.kernels.set_level()`) only selects the level of the hand-written Triton kernels; `off` = plain PyTorch ops. It does not disable `torch.compile` (`--compile`), and Triton is still required unless you opt out. Default for `inference.py` is `exact`; the latency benchmark and `stream_demo.py --fast` use `fast`.

| `--kernels` / `LIVEFOLEY_KERNELS` | what runs | output |
|---|---|---|
| `exact` (default) | fused SnakeBeta in the VAE decoder; fused data movement of the Synchformer's divided space-time attention | bit-identical to `off` |
| `fast` | `exact` + fully fused divided attention + fused add/LayerNorm/cast in the Synchformer | Synchformer output differs from `off` by 0.68 % relative L2; for latency, not for metric runs |
| `off` | PyTorch ops only for these layers | reference |

`exact` was verified bit-identical to `off` on real data (Synchformer features of a clip and a full VAE decode). In `fast`, the fused attention differs by ~1 bf16 ulp on ~1e-5 of its outputs and the fused add + LayerNorm uses two-pass statistics instead of PyTorch's Welford order; over the 12 Synchformer blocks this adds up to 0.68 % relative L2 on the Synchformer output (91 % of elements change in the last bits, max abs difference 1.25). Metric runs should use `exact`.

## Triton versions

Tested with 3.6.0 (default, pinned) and 3.8.0. Eager outputs are bit-identical with both. `torch.compile` generates its kernels with the installed Triton, so `--compile` samples are statistically equivalent but not bit-identical across Triton versions. Our evaluation's compiled run used 3.8.0; for bit-exact agreement with it, install it as below (pip then reports the torch pin as a conflict, which is harmless). The latency numbers in the README and STREAMING.md were measured with the pinned 3.6.0.

```bash
pip install --no-deps triton==3.8.0
```

## Numerics

`from_pretrained()` enables TF32 for fp32 matmuls process-wide (as in the paper's evaluation; it affects the fp32 VAE decoder) and leaves `cudnn.benchmark` off; the latency tools turn cuDNN autotuning on explicitly. See [USAGE.md](USAGE.md#global-side-effects).
