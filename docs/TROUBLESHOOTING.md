# Troubleshooting

When something goes wrong, start with `python scripts/check_env.py`: it checks versions, the GPU, ffmpeg and Triton and prints the fix for each FAIL.

### Triton self-check failed at start-up
Every entry point checks Triton before loading the model and stops with an error that names the problem and the fix; run `python scripts/check_env.py` to see the full report. A typical fix is to run `pip install triton==3.6.0` in the `livefoley` environment. If the environment was built without `PYTHONNOUSERSITE=1`, pip may have skipped packages it found in `~/.local`, so torch and triton can be the wrong versions: rebuild with `PYTHONNOUSERSITE=1 conda env create -f environment.yml`. Only as a last resort, run without Triton (`--no_triton`, ~5x slower, not real time; see [PERFORMANCE.md](PERFORMANCE.md#running-without-triton)).

### Self-check reports a crash when launching a Triton kernel
The self-check runs in a subprocess, so a crash inside the CUDA driver is reported instead of killing the program. We saw such a crash (segmentation fault at the first kernel launch) only once: Triton 3.8 on one machine with NVIDIA A800 80GB GPUs and driver 550 (CUDA 12.4); putting the CUDA forward-compatibility `libcuda` first fixed it: `export LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:$LD_LIBRARY_PATH`. With the pinned Triton 3.6.0 the self-check passed on driver 545 and on driver 550 without the compat library. If the self-check reports a crash, follow its hint; the PASS cache is re-checked automatically when `LD_LIBRARY_PATH` changes.

### "WARNING: running WITHOUT Triton"
This is printed when `--no_triton`, `allow_no_triton=True` or `LIVEFOLEY_NO_TRITON=1` is set. Kernels and `torch.compile` are off; outputs are correct but ~5x slower and not real time. Unset `LIVEFOLEY_NO_TRITON` or drop the flag once Triton passes `check_env.py`.

### Late chunks in a real-time stream
The decode loop is bound by CPU kernel-launch overhead; on a shared machine whose CPU is busy with other jobs TTFF stays the same but late chunks appear. Use an idle machine, warm up first (see [STREAMING.md](STREAMING.md#warm-up-for-real-time-use)) and make sure Triton is active (not `--no_triton`).

### Warning that ffmpeg is not 4.3.x
Features then differ for non-25 fps input, and `check_env.py` reports it as FAIL. Install `environment-ffmpeg.yml` or set `LIVEFOLEY_FFMPEG` to an ffmpeg 4.3.2 binary (see [USAGE.md](USAGE.md#ffmpeg-432)).

### "ffmpeg not found" error
Install ffmpeg 4.3.2 (`conda env create -f environment-ffmpeg.yml`) or set `LIVEFOLEY_FFMPEG`.

### Out of GPU memory
Offline needs ~18 GiB for a 9.92 s clip; use `--frontend_chunk 16` (features then differ in the last bits). Two `--compile` workers fit on one 80 GB GPU. The latency benchmark needs ~38 GiB.

### "warning: ... only the first 9.92 s are used"
LiveFoley generates at most 9.92 s per clip (the training window). Split longer videos yourself. `--max_seconds` above 9.92 is rejected.

### First clip or first stream is slow
The first run ever pays the Triton self-check (~20 s, cached afterwards). `stream_demo.py --fast` warms up silently for ~2 min the first time, and `benchmark_latency.py` prints nothing for its first 2 to 3 min (warm-up and compilation); the whole benchmark takes ~8 to 9 min on the example clips. `--compile` or `enable_compile()` compile CUDA graphs on the first clip (and cuDNN autotunes when `torch.backends.cudnn.benchmark` is on). Later clips are fast; for streaming, run one discarded warm-up stream (see [STREAMING.md](STREAMING.md#warm-up-for-real-time-use)).

### Streamed audio differs from `inference.py` output
This is expected; see [STREAMING.md](STREAMING.md#streaming-vs-offline-output).

### Individual VGGSound samples differ from ours
This is expected; aggregate metrics should agree; see [REPRODUCE.md](REPRODUCE.md).

### A clip is reported as `FAILED` and the run exits with status 1
The message names the error (e.g. no video stream, cannot be opened); other clips are still processed. Fix the input and rerun with `--resume`.
