# Reproducing the VGGSound results

The paper table is computed on the **VGGSound test set (15,234 clips**, the same list
as Omni2Sound / SoundAtlas; ids in `docs/vggsound_test_15234.txt`, every clip covers at
least 8.32 s) with an **8 s** evaluation window, CFG 6, 20 Euler steps, k_inf 0.15 and
offline VAE decoding.

* **Without caption (w/o text): fully reproducible** from the VGGSound test videos.
* **With caption (w/ text):** we used one Gemini-generated caption per clip. These
  captions are **not released**. You can run the "w/" setting with your own captions by
  adding a `caption` field to each jsonl line; numbers will then differ from the table.

## 1. Generate

```bash
# one worker per GPU; features are extracted once and shared by all runs;
# only the ids of docs/vggsound_test_15234.txt are used (missing videos are reported)
VIDEOS=/data/vggsound/test_videos GPUS=0,1,2,3 bash scripts/reproduce_vggsound.sh
# -> outputs/vggsound/{008,016,032}_none/<id>.wav   (and *_text/ if your jsonl has captions)
```

What the script runs for each configuration:

```bash
python inference.py --input vggsound_test.jsonl --output outputs/vggsound/016_none --hop 016 \
    --cfg 6.0 --steps 20 --k_inf 0.15 --seed 0 --compile --no_mux --pad_to_sec 9.92 \
    --feature_cache outputs/vggsound/features --no_text
```

Notes

* Use **ffmpeg 4.3.2** (`environment-ffmpeg.yml`). VGGSound videos are mostly 30 fps;
  other ffmpeg versions choose different frames when converting to 25 fps.
* `--pad_to_sec 9.92` writes equal-length wavs (av-benchmark batches them); only the
  first 8 s are scored.
* `--compile` (CUDA graphs on the local DiT) is what our evaluation used; eager mode
  gives statistically equivalent results but not bit-identical samples.
* **Individual samples are not bit-reproducible.** The weights are bit-identical to the
  evaluated checkpoint and, given the same video features and seed, this code reproduces
  our evaluation pipeline bit for bit (eager mode; with `--compile` only under Triton 3.8.0,
  because `torch.compile` generates its kernels with the installed Triton). But (a) the paper run used one random-number
  stream per worker instead of a fixed per-clip seed, and (b) the online video front-end
  differs by ~0.2 % relative L2 from the cached features the evaluation used (same recipe,
  different PyTorch version / GPU kernels). Individual clips therefore differ, while the
  aggregate metrics should agree within normal sampling noise.
* Reference speed: ~8 s per 10 s clip per A800 with `--compile` (two workers per
  80 GB GPU fit in memory).

## 2. Score with av-benchmark

Install [av-benchmark](https://github.com/hkchengrex/av-benchmark) in its own
environment (it needs its own torch / ffmpeg versions) and download its weights as
described in its README. Then:

```bash
cd av-benchmark
# (a) once: video features of the ground-truth test videos (ImageBind + Synchformer), 8 s
python extract_video.py --gt_cache ./vggsound_test_cache --video_path /data/vggsound/test_videos \
    --gt_batch_size 16 --audio_length=8
# (b) per configuration: FD / KL / IS / IB / DeSync against the ground-truth audio
python evaluate.py --gt_audio /data/vggsound/test_audio --gt_cache ./vggsound_test_cache \
    --pred_audio ../livefoley/outputs/vggsound/016_none \
    --pred_cache ../livefoley/outputs/vggsound/016_none_cache \
    --audio_length=8 --skip_clap
```

Precomputed VGGSound ground-truth caches are also linked from the av-benchmark README.

**PQ** (production quality) comes from
[audiobox-aesthetics](https://github.com/facebookresearch/audiobox-aesthetics), averaged
over all generated wavs:

```bash
pip install audiobox_aesthetics
ls outputs/vggsound/016_none/*.wav | python -c "import json,sys; [print(json.dumps({'path': l.strip()})) for l in sys.stdin]" > files.jsonl
audio-aes files.jsonl --batch-size 32 > aes.jsonl     # take the mean of the "PQ" field
```

Column mapping to the table: FD_PANNs, FD_PaSST, FD_VGG, KL_PANNs, IS (PANNs),
DeSync, IB (ImageBind score) from av-benchmark; PQ from audiobox-aesthetics.
