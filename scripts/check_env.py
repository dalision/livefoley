#!/usr/bin/env python
# Copyright (c) 2026 The LiveFoley Authors.
# Licensed under CC BY-NC 4.0 (see LICENSE).
"""Check the LiveFoley environment: versions, GPU, ffmpeg and a full Triton self-check
(each custom kernel and torch.compile is compiled and launched once on the GPU).

    python scripts/check_env.py [--device 0]

Prints PASS / FAIL with the fix. Exit code 0 = PASS.
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def ver(pkg):
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return "not installed"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", type=int, default=0, help="CUDA device index")
    args = ap.parse_args()
    ok = True
    import torch
    print(f"python        {sys.version.split()[0]} ({sys.executable})")
    print(f"torch         {torch.__version__} (CUDA {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()})")
    print(f"triton        {ver('triton')}   (tested: 3.6.0, 3.8.0)")
    for p in ("torchvision", "transformers", "av", "safetensors", "huggingface_hub", "soundfile"):
        print(f"{p:13s} {ver(p)}")
    if not torch.cuda.is_available():
        print("GPU           none -> FAIL: LiveFoley needs a CUDA GPU")
        return 1
    name = torch.cuda.get_device_name(args.device)
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i",
                              str(args.device)], capture_output=True, timeout=30).stdout.decode().strip()
    except Exception:  # noqa: BLE001
        smi = "?"
    from livefoley.selfcheck import cuda_driver_version
    api = cuda_driver_version()
    api = f"{api // 1000}.{api % 1000 // 10}" if api else "?"
    mem = torch.cuda.get_device_properties(args.device).total_memory / 2 ** 30
    print(f"GPU           {name}, {mem:.0f} GiB, driver {smi} (CUDA driver API {api})")
    if mem < 20:
        print("              note: offline generation of a 9.92 s clip needs ~18 GiB (use --frontend_chunk 16 to lower)")

    from livefoley import video as V
    ff = V.ffmpeg_bin()
    try:
        line = subprocess.run([ff, "-version"], capture_output=True, env=V._ffmpeg_env(ff),
                              timeout=30).stdout.decode(errors="replace").splitlines()[0]
    except Exception as e:  # noqa: BLE001
        line = f"not runnable ({e})"
    ff_ok = " 4.3." in line
    print(f"ffmpeg        {ff}: {line}")
    if not ff_ok:
        ok = False
        print("              FAIL: the video front-end expects ffmpeg 4.3.2 -> conda env create -f "
              "environment-ffmpeg.yml (found automatically) or export LIVEFOLEY_FFMPEG=/path/to/ffmpeg")

    from livefoley.selfcheck import INSTALL_CMD, OPT_OUT, run_check
    print("Triton self-check (compiles and launches every kernel once, in a subprocess) ...", flush=True)
    res = run_check(args.device, force=True)
    for k, v in res["steps"].items():
        print(f"  {k:14s} {v}")
    if res["ok"]:
        print("Triton        PASS")
    else:
        ok = False
        print(f"Triton        FAIL: {res['problem']}")
        print(f"  fix: {res['fix']}")
        print(f"  install: {INSTALL_CMD}")
        print(f"  {OPT_OUT}")
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
