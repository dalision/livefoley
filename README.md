<h1 align="center">LiveFoley</h1>

<p align="center"><em>Dynamic Real-Time Video-to-Audio Generation for Immersive Interactive Worlds</em></p>

<p align="center"><b>Official implementation of the paper</b><br/>
<i><a href="https://arxiv.org/abs/2611.05988">LiveFoley: Dynamic Real-Time Video-to-Audio Generation for Immersive Interactive Worlds</a></i></p>

<p align="center">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey"></a>
  <a href="https://arxiv.org/abs/2611.05988"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2611.05988-b31b1b"></a>
  <a href="https://dalision.github.io/livefoley-page/"><img alt="Project page" src="https://img.shields.io/badge/Project-Page-green"></a>
  <a href="https://huggingface.co/Dalision/livefoley"><img alt="Model weights" src="https://img.shields.io/badge/HF%20weights-Dalision%2Flivefoley-yellow"></a>
</p>

<p align="center"><a href="https://dalision.github.io/livefoley-page/static/videos/overview/livefoley_demo.mp4"><img src="assets/teaser.jpg" width="90%" alt="LiveFoley demo video"></a></p>
<p align="center"><sub>Click to watch the demo video (also in <a href="assets/livefoley_demo.mp4"><code>assets/livefoley_demo.mp4</code></a>); more samples on the <a href="https://dalision.github.io/livefoley-page/">project page</a>.</sub></p>
<!-- Optional inline player: upload the mp4 to a GitHub issue/comment and paste the user-attachments URL here, e.g.
<p align="center"><video src="https://github.com/user-attachments/assets/<id>" width="90%" controls></video></p>
-->

LiveFoley takes a **streaming video** and an **optional text caption** to generate **48 kHz stereo audio** while the video plays, producing every 80 ms of audio from the frames seen so far for games, AR/VR scenes, and live camera feeds. **One model** serves three video hops (0.08, 0.16, and 0.32 s, where a larger hop increases latency but improves synchronization) and runs **faster than real time** on a single GPU. This repository contains the offline and streaming inference code, the latency benchmark, and the evaluation recipe, but no training code (see the model description at [`docs/MODEL.md`](docs/MODEL.md)).

---

## 📰 News

- **2026-11**: inference code, streaming API and weights ([Dalision/livefoley](https://huggingface.co/Dalision/livefoley)) released; paper on [arXiv (2611.05988)](https://arxiv.org/abs/2611.05988).

## ✨ Highlights

- **🌊 Streaming by construction**: uses a causal LM, history-only local DiT, and causal VAE to produce the first audio ~160 ms after the first frame (hop 0.08 s, A800).
- **🎛️ One model, three hops**: choose a video hop of 0.08, 0.16, or 0.32 s at inference time with `--hop`.
- **📝 Live-editable text**: an optional text caption sharpens the sound category and can be swapped mid-stream.
- **🔊 48 kHz stereo**: generated from a single packed checkpoint of ~5 GB.
- **⚡ Real time on one GPU**: achieves an RTF of 0.52 to 0.65 on an A800 with a single stream and no pipelining.

## Quick start

### 1. Environment

```bash
PYTHONNOUSERSITE=1 conda env create -f environment.yml   # Python 3.13 + PyTorch 2.11 (CUDA 12.8) + Triton 3.6.0
conda env create -f environment-ffmpeg.yml                 # ffmpeg 4.3.2 for the video front-end (found automatically)
conda activate livefoley                                   # (re-)activate: the env sets PYTHONNOUSERSITE=1
python scripts/check_env.py                                # required: must end with "RESULT: PASS"
```

The environment takes ~7 GB on disk (~9 GB peak including caches) and sets `PYTHONNOUSERSITE=1` whenever it is activated, so activate it again after creating it if it was already active. For an environment created earlier, run `conda env config vars set PYTHONNOUSERSITE=1 -n livefoley` and re-activate.

> **Triton is required and must work for real-time speed.** Triton is pinned as `triton==3.6.0` in the environment files, and `PYTHONNOUSERSITE=1` must be set both when building and when running, otherwise pip skips, and Python imports, packages from `~/.local`. Every entry point runs a start-up self-check that compiles and launches the custom kernels and a small `torch.compile` graph (cached after the first PASS, taking ~20 s the first time) and stops with an error naming the fix if Triton is missing or broken. Run `python scripts/check_env.py` right after installing and do not continue until it prints PASS; running without Triton (`--no_triton`) is possible but ~5x slower and not real time, see [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md#running-without-triton).

A CUDA GPU is required (tested on an NVIDIA A800 80GB; offline generation of a 9.92 s clip needs ~18 GiB of GPU memory). See [`docs/USAGE.md`](docs/USAGE.md#installation) for the pip-only installation, ffmpeg details, and memory notes.

### 2. Model weights

```bash
hf download Dalision/livefoley --local-dir weights/livefoley
```

```
weights/livefoley/
├── config.json              # rebuilds all four networks
├── livefoley.safetensors    # generator + VAE decoder + Synchformer tower + flan-t5-base encoder
└── tokenizer/               # flan-t5-base tokenizer
```

### 3. Run the demo

```bash
bash scripts/demo.sh         # 6 example clips (3 with a caption, 3 without) -> outputs/demo/
```

Each clip produces `<id>.wav` (48 kHz stereo) and `<id>.mp4` (the input video with the generated audio). The example clips (8 to 10 s each, audio removed) come from the project-page demos: two VGGSound test clips, two game scenery clips, one VR and one HD gameplay clip. The demo runs the plain offline (eager) path, ~25 to 35 s per clip on an A800; real-time speed needs `--compile` or the streaming path (see [Results](#results) for latency).

## Inference

```bash
# a list of clips
python inference.py --input examples/demo.jsonl --output out/
# a single video, optionally with a caption
python inference.py --input examples/assets/police_chase.mp4 --caption "a police siren wails as engines roar and tires screech" --output out/
python inference.py --input examples/assets/desert_dunes.mp4 --output out/        # no caption
```

The jsonl file lists one clip per line; `caption` and `id` are optional, and `id` defaults to the file name:

```json
{"id": "my_clip", "video": "/path/to/clip.mp4", "caption": "Waves crash on rocks while gulls call."}
```

| Flag | Default | Notes |
|---|---|---|
| `--input` | required | a video file or a `.jsonl` list |
| `--output` | `outputs` | writes `<id>.wav` and `<id>.mp4` |
| `--hop` | `016` | video hop: `008` / `016` / `032` = 0.08 / 0.16 / 0.32 s |
| `--caption` | none | caption for a single video (jsonl uses the per-line `caption`) |
| `--cfg` | `6.0` | classifier-free guidance scale |
| `--steps` | `20` | Euler steps of the local DiT |
| `--seed` | `0` | random seed, re-applied before every clip |
| `--compile` | off | `torch.compile` with CUDA graphs, ~3.8x faster per clip after the first (used for the paper's evaluation) |
| `--no_triton` | off | run without Triton (kernels and `torch.compile` off): ~5x slower, not real time, outputs still correct |

The default flags match the paper setting, and each clip uses at most its first **9.92 s**. For everything else (weights path, `--k_inf`, `--kernels`, memory, feature cache, sharding, resume, padding), the jsonl rules, and the Python API, see [`docs/USAGE.md`](docs/USAGE.md).

## Streaming

```python
from livefoley.pipeline import LiveFoleyPipeline          # with src/ on sys.path
pipe = LiveFoleyPipeline.from_pretrained("weights/livefoley")
sess = pipe.start_stream(hop="008", caption="engine revving")
for frame in camera:                                      # uint8 (1, 3, 224, 224), 25 fps
    for chunk in sess.step(frame): play(chunk)            # (2, 3840) float32 = 80 ms at 48 kHz
sess.close()
```

A streaming session produces at most **9.92 s** of audio (124 chunks). For real-time speed, enable the fast path and warm up first, or run a complete paced stream using `python scripts/stream_demo.py --input clip.mp4 --realtime --fast`. Find details on warm-up, caption swapping, and how streamed output differs from offline output in [`docs/STREAMING.md`](docs/STREAMING.md).

## Results

We evaluate on the VGGSound test set (**15,234 clips**, shared with Omni2Sound and SoundAtlas) using 8 s clips, a CFG of 6, and 20 steps. Metrics are computed with [av-benchmark](https://github.com/hkchengrex/av-benchmark) (PQ from audiobox-aesthetics). Rows marked "w/" use one Gemini-generated caption per clip, while "w/o" rows use no caption.

| hop | text | FD_PANNs↓ | FD_PaSST↓ | FD_VGG↓ | KL_PANNs↓ | IS↑ | PQ↑ | DeSync↓ | IB↑ |
|---|---|---|---|---|---|---|---|---|---|
| 0.08 s (008) | w/o | 9.53 | 125.50 | 1.89 | 2.44 | 11.00 | 6.45 | 0.490 | 0.284 |
| 0.16 s (016) | w/o | 9.30 | 124.50 | 1.83 | 2.41 | 11.16 | 6.45 | 0.473 | 0.286 |
| 0.32 s (032) | w/o | 9.27 | 124.51 | 1.78 | 2.41 | 11.22 | 6.42 | 0.453 | 0.285 |
| 0.08 s (008) | w/ | 6.66 | 123.62 | 1.81 | 1.56 | 11.63 | 6.41 | 0.513 | 0.295 |
| 0.16 s (016) | w/ | 6.62 | 122.95 | 1.75 | 1.57 | 11.65 | 6.41 | 0.496 | 0.296 |
| 0.32 s (032) | w/ | 6.47 | 123.13 | 1.67 | 1.57 | 11.69 | 6.40 | 0.479 | 0.296 |

Streaming latency is measured for a single stream on one NVIDIA A800 80GB with the pinned environment (Triton 3.6.0), a CFG of 6 and 20 steps (TTFF is the time from the first video frame to the first playable 80 ms chunk, and RTF is the compute time divided by the audio duration):

| hop | TTFF | RTF |
|---|---|---|
| 0.08 s | 162 ms | 0.653 |
| 0.16 s | 239 ms | 0.562 |
| 0.32 s | 397 ms | 0.517 |

The table above used three 9.92 s VGGSound test clips (`XE4NRSDLYG8_000020`, `wTviJbMRU18_000223` and `2qg5P9IJ_9U_000070`). To check latency on your machine, run the command below; it uses the first three example clips (`police_chase`, `vr_table_tennis`, `neon_street`; reference numbers on an A800 are TTFF 155 / 235 / 395 ms and RTF 0.633 / 0.552 / 0.511 for hops 0.08 / 0.16 / 0.32 s). It takes ~8 to 9 min, and the first 2 to 3 min are warm-up and compilation with no output.

```bash
python scripts/benchmark_latency.py --input examples/demo.jsonl
```

Quality numbers: [`docs/REPRODUCE.md`](docs/REPRODUCE.md). Latency definitions and the full table: [`docs/STREAMING.md`](docs/STREAMING.md#latency).

## Citation

```bibtex
@article{dai2026livefoley,
  title   = {LiveFoley: Dynamic Real-Time Video-to-Audio Generation for Immersive Interactive Worlds},
  author  = {Dai, Yusheng and Iashin, Vladimir and Wang, Kangdi and Jiang, Yuxuan and Viertola, Ilpo and
             Wang, Weiqiang and Ke, Qiuhong and Zhao, Min and Cai, Jianfei},
  journal = {arXiv preprint arXiv:2611.05988},
  year    = {2026}
}
```

## Acknowledgements

- [VoxCPM](https://github.com/OpenBMB/VoxCPM): MiniCPM-4 style backbone, local encoder and local diffusion transformer code (Apache-2.0).
- [stable-audio-tools](https://github.com/Stability-AI/stable-audio-tools): causal Oobleck VAE decoder code (MIT), with attention code from [x-transformers](https://github.com/lucidrains/x-transformers) (MIT).
- [Synchformer](https://github.com/v-iashin/Synchformer) (MIT) and [MotionFormer](https://github.com/facebookresearch/Motionformer) (see NOTICE): visual tower.
- [flan-t5-base](https://huggingface.co/google/flan-t5-base) (Apache-2.0): caption encoder.
- [av-benchmark](https://github.com/hkchengrex/av-benchmark): evaluation.

## License

Code and model weights: [CC BY-NC 4.0](LICENSE), **non-commercial research use only**. Third-party files keep their upstream licenses, listed in [`NOTICE`](NOTICE) with full texts in [`licenses/`](licenses/). The demo video and example clips are for non-commercial demonstration of this code only.
