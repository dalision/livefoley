# Usage

This page covers installation details, the full `inference.py` reference, and the Python API. Streaming is in [STREAMING.md](STREAMING.md), Triton kernels and speed in [PERFORMANCE.md](PERFORMANCE.md), and problems in [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Installation

The tested setup uses Python 3.13, PyTorch 2.11.0 (CUDA 12.8 build, cuDNN 9.19, Triton 3.6.0: pinned, the exact version torch 2.11.0+cu128 requires) on an NVIDIA A800 80GB with a CUDA 12.x driver. torchaudio is not needed.

```bash
# Option A - conda (recommended)
PYTHONNOUSERSITE=1 conda env create -f environment.yml   # Python 3.13 + torch 2.11.0+cu128 + triton 3.6.0 + deps
conda env create -f environment-ffmpeg.yml   # ffmpeg 4.3.2 for the video front-end (separate env)
conda activate livefoley

# Option B - pip
export PYTHONNOUSERSITE=1
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
# + an ffmpeg 4.3.2 binary: conda env create -f environment-ffmpeg.yml, or export LIVEFOLEY_FFMPEG=/path/to/ffmpeg
```

Without `PYTHONNOUSERSITE=1`, pip skips packages it already finds in `~/.local` (the user site), so the environment can end up with other torch or triton versions than the pinned ones; at run time Python would also import packages from there. `environment.yml` therefore sets `PYTHONNOUSERSITE=1` as a conda environment variable on every activation: activate the environment again after creating it. For an environment created earlier, run `conda env config vars set PYTHONNOUSERSITE=1 -n livefoley` and re-activate; with Option B, keep `PYTHONNOUSERSITE=1` exported when running. The environment takes ~7 GB on disk (~9 GB peak including caches).

Then verify the environment. This step is required: do not continue until it prints PASS.

```bash
python scripts/check_env.py            # --device N to test another GPU
# ... Triton        PASS
# RESULT: PASS
```

It prints the python, torch, triton, CUDA, driver and ffmpeg versions, checks the GPU and ffmpeg 4.3.2, and runs the Triton self-check (details in [PERFORMANCE.md](PERFORMANCE.md#triton-is-required)); on FAIL it prints the problem and the fix, and exit code 0 means PASS.

### ffmpeg 4.3.2

The ffmpeg version matters because inputs are re-encoded to 25 fps (short side 256, H.264, no audio) before feature extraction. Different ffmpeg versions pick different frames for non-25 fps video. On ten 30 fps VGGSound test clips, ffmpeg 4.4 changed the video features by 6.7 % relative L2 on average and up to 14 %, versus 0.2 % with 4.3.2. conda-forge's ffmpeg 4.3.2 cannot be installed next to Python 3.13, hence the second environment (`livefoley-ffmpeg`, from `environment-ffmpeg.yml`). The lookup order checks `$LIVEFOLEY_FFMPEG` if set. It then looks for a conda env named `livefoley-ffmpeg` found next to the active env, under the conda base, in `$CONDA_ENVS_PATH` or in `~/.conda/envs`. Finally, it falls back to `ffmpeg` on `PATH`. It warns once if the binary is not ffmpeg 4.3.x. For a conda-installed ffmpeg, a stray `LD_LIBRARY_PATH` is dropped when calling it so it finds its own libraries.

### Hardware and memory

* A CUDA GPU is required (CPU inference is not supported; `--device` picks e.g. `cuda:1`).
* Offline generation of a 9.92 s clip peaks at ~16 GiB allocated / ~18 GiB reserved GPU memory. Most of it is the video front-end, which runs all Synchformer windows of a clip in one batch (~12 GiB for 9.92 s).
* `--frontend_chunk 16` lowers that memory usage (features then differ in the last bits).
* The latency benchmark (compiled, CUDA graphs) peaks at ~38 GiB.
* Batch evaluation: two workers fit on one 80 GB GPU with `--compile`.

## Weights

```bash
hf download Dalision/livefoley --local-dir weights/livefoley
```

```
weights/livefoley/
├── config.json              # rebuilds all four networks
├── livefoley.safetensors    # generator (bf16) + VAE decoder (fp32) + Synchformer tower (fp32) + flan-t5-base encoder (bf16)
└── tokenizer/               # flan-t5-base tokenizer
```

The packed checkpoint is 5.0 GiB (5.4 GB). Use `--weights` to load them from another directory. The T5 encoder is only loaded when at least one clip has a caption. The bundled flan-t5-base encoder and tokenizer are Apache-2.0.

## Demo

```bash
bash scripts/demo.sh                          # outputs/demo/
OUT=my_out bash scripts/demo.sh --hop 008 --compile   # extra arguments are passed to inference.py
```

`examples/demo.jsonl` has 6 clips from the project-page demos (audio removed, at most 9.88 s, 25 fps):

| file | source | length | caption in `demo.jsonl` |
|---|---|---|---|
| `police_chase.mp4` | HD gameplay | 9.9 s | "A police siren wails as engines roar and tires screech." |
| `vr_table_tennis.mp4` | VR gameplay | 9.9 s | none |
| `neon_street.mp4` | game scenery | 8.0 s | "A busy city street with crowd chatter, footsteps and passing traffic." |
| `double_bass.mp4` | VGGSound test clip | 9.9 s | "A double bass is bowed slowly, warm woody tones in a quiet room." |
| `desert_dunes.mp4` | game scenery | 8.0 s | none |
| `acoustic_guitar.mp4` | VGGSound test clip | 9.9 s | none |

Outputs are `<id>.wav` and `<id>.mp4` with the generated audio. `examples/my_videos_template.jsonl` is a template for your own list. `scripts/demo.sh` runs the plain offline (eager) path, ~25 to 35 s per clip on an A800; add `--compile` for the faster offline path, and see [STREAMING.md](STREAMING.md) for real-time use.

## `inference.py`

```bash
# single video, no caption (video-to-audio)
python inference.py --input examples/assets/desert_dunes.mp4 --output out/
# single video with a caption
python inference.py --input examples/assets/police_chase.mp4 --caption "a police siren wails as engines roar and tires screech" --output out/
# a list
python inference.py --input examples/demo.jsonl --output out/
```

### JSONL format

```json
{"id": "my_clip", "video": "/path/to/clip.mp4", "caption": "Waves crash on rocks while gulls call."}
```

* One clip per line; blank lines are skipped.
* `video` is required (`video_path` is accepted as an alias).
* `caption` (string) and `id` are optional; `id` defaults to the video file name without extension and must be unique (duplicate ids are an error, so outputs never overwrite each other).
* Relative video paths are resolved against the jsonl's folder first, then the current directory.
* `--caption` is ignored, with a warning, for a jsonl input.
* `--no_text` drops all captions.

### All flags

| Flag | Default | Notes |
|---|---|---|
| `--input` | required | `.mp4` (or any ffmpeg-readable video) or `.jsonl` |
| `--caption` | none | caption for a single `--input` video (ignored, with a warning, for jsonl) |
| `--output` | `outputs` | writes `<id>.wav` (48 kHz stereo, PCM 16) and `<id>.mp4` |
| `--weights` | `weights/livefoley` | directory with the packed checkpoint |
| `--hop` | `016` | video hop: `008` / `016` / `032` = 0.08 / 0.16 / 0.32 s |
| `--cfg` | `6.0` | classifier-free guidance scale |
| `--steps` | `20` | Euler steps of the local DiT |
| `--k_inf` | `0.15` | noise added to the LM's audio history at inference (as in the paper) |
| `--seed` | `0` | seed, re-applied before every clip |
| `--max_seconds` | `9.92` | use at most this much of each video (must be ≤ 9.92) |
| `--compile` | off | `torch.compile` the local DiT with CUDA graphs (~3.8x faster per clip after the first; needs Triton; the paper's evaluation used it) |
| `--no_mux` / `--no_text` | off | skip the mp4 / ignore captions |
| `--frontend_chunk` | `0` | Synchformer windows per batch (0 = all, ~12 GiB for 9.92 s) |
| `--feature_cache DIR` | none | store / reuse per-clip Synchformer features (`<id>.npz`, keyed by video path and `--max_seconds`) |
| `--pad_to_sec` | `0` | pad or trim every wav (use `9.92` for av-benchmark) |
| `--shard i/n`, `--resume` | | split a list over processes / skip finished clips |
| `--kernels` | `exact` | level of the hand-written Triton kernels (does not affect `--compile`), see [PERFORMANCE.md](PERFORMANCE.md#triton-kernels) |
| `--no_triton` | off | run without Triton (kernels and `torch.compile` off): ~5x slower, not real time, outputs still correct; same as `LIVEFOLEY_NO_TRITON=1`, see [PERFORMANCE.md](PERFORMANCE.md#running-without-triton) |
| `--device` | `cuda` | CUDA device (`cuda:1`, ...) |


### Output and defaults

* The paper setting is the default: hop 0.16 s, CFG 6, 20 steps, k_inf 0.15, offline VAE decode.
* Each clip uses at most its first 9.92 s (the training window); longer inputs are truncated with a warning.
* The generated audio covers a whole number of 80 ms tokens (up to 9.92 s); at hop 0.32 s a clip whose token count is not a multiple of 4 loses its last 0.16 s.
* wavs are 48 kHz stereo PCM 16-bit, clipped to [-1, 1].
* The muxed mp4 is the input video (stream copy) with the generated audio as AAC 320 kbps, cut to the audio length (with stream copy the video can run to the next keyframe, a few frames at most).

### Choosing a hop

One model serves all three hops. A smaller hop gives lower latency (the first window is 80 / 160 / 320 ms of video). A larger hop gives the reducer fresher context per window and slightly better synchronisation (DeSync) at the cost of latency; see the results table in the README.

### Batch runs

* `--shard i/n` processes every n-th item starting at i (0 <= i < n), e.g. one process per GPU with `CUDA_VISIBLE_DEVICES`.
* `--resume` skips items whose wav already exists.
* `--feature_cache DIR` stores per-clip Synchformer features as `<id>.npz` and reuses them across runs (e.g. all hops / with and without caption).
* Files written by inference.py carry a key (SHA-1 of the absolute video path and `--max_seconds`) and are recomputed when it does not match; external feature files without a key, in the same format (`syncwin` fp16 of shape (n, 8, 768) plus `n_frames`), are trusted as they are.
* Writes are atomic (temp file then rename).
* `--pad_to_sec 9.92` zero-pads / trims every wav to equal length, as av-benchmark expects.
* The full VGGSound recipe is `scripts/reproduce_vggsound.sh`, see [REPRODUCE.md](REPRODUCE.md).

### Errors

* The input file / jsonl lines are checked before the model loads: missing `--input`, invalid JSON, a missing `video` field, a video that does not exist, a non-string caption, duplicate ids and a bad `--shard` value stop with a clear message naming the jsonl line.
* `--max_seconds` must be in (0, 9.92].
* A clip that fails during generation (e.g. a file with no video stream or that ffmpeg cannot open) is reported as `FAILED` and skipped; the run continues and exits with status 1 if any clip failed.
* "nothing to do" is printed when every item is already done (with `--resume`) or the shard is empty.

## Python API

```python
import sys; sys.path.insert(0, "src")
from livefoley.pipeline import LiveFoleyPipeline

pipe = LiveFoleyPipeline.from_pretrained("weights/livefoley")   # note: enables TF32 for fp32 matmuls (process-wide)
out = pipe.generate("clip.mp4", caption="a door creaks open", hop="016", cfg=6.0, steps=20, seed=0)
wav, sr = out["wav"], out["sample_rate"]          # (2, N) float32, 48000
```

### Global side effects

* `from_pretrained()` first runs the Triton self-check and raises `TritonCheckError` (with the fix) if it fails; `allow_no_triton=True` (or `LIVEFOLEY_NO_TRITON=1`) skips it, prints a warning and runs without Triton (~5x slower).
* `from_pretrained()` also sets `torch.backends.cuda.matmul.allow_tf32 = True` and `torch.set_float32_matmul_precision("high")` (the numerics the paper's evaluation used; it affects the fp32 VAE decoder); it does not change `cudnn.benchmark`.
* `enable_compile()` sets `torch._dynamo.config.suppress_errors` (a module that fails to compile stays in eager mode). Under the no-Triton opt-out it prints one line and does not compile.
* `enable_compile(streaming=True)` permanently swaps the model's LM step / local encoder / caption K/V builder for compiled versions, which offline `generate()` then uses too (same model, slightly different floating-point results than eager).
* Calling `enable_compile()` again is a no-op, except that `streaming=True` after a plain call adds the streaming compilation.
