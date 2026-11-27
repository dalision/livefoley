# Copyright (c) 2026 The LiveFoley Authors.
# Licensed under CC BY-NC 4.0 (see LICENSE).
#
# `_read_video_frames` / `_read_from_stream` follow torchvision 0.24
# `torchvision.io.read_video` (pyav backend), BSD 3-Clause License,
# Copyright (c) Soumith Chintala 2016. torchvision removed that API, and the
# frame selection must stay identical to what the evaluation features used.
"""Video front-end: any video file -> Synchformer window rows for a chosen hop.

Recipe (identical to the one used to build the evaluation features):
  1. ffmpeg re-encode to 25 fps, short side 256, H.264 (libx264 veryfast, yuv420p);
  2. decode the first n_frames * 2 frames (n_frames = 80 ms tokens, <= 124, even);
  3. Resize(256, antialias) + CenterCrop(224) on uint8 frames, scale to [-1, 1];
  4. 16-frame windows with a hop of 2 frames (repeat-first-frame padding at the head),
     all windows through the Synchformer in one bf16-autocast batch, stored as fp16;
  5. for hop "016" / "032" keep every 2nd / 4th window (window k ends at frame 2(k+1)).
"""
from __future__ import annotations

import gc
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

TOKEN_RATE = 12.5      # audio tokens per second
VIDEO_FPS = 25
MAX_TOKENS = 124       # 9.92 s: the training window, the per-clip / per-stream limit
MAX_SECONDS = MAX_TOKENS / TOKEN_RATE
MIN_SECONDS = 0.4
HOP_FRAMES = {"008": 2, "016": 4, "032": 8}
GRID_HOP = 2           # rows are always computed on the 0.08 s grid


_FFMPEG = None


def tokens_for_seconds(seconds: float) -> int:
    """Number of 80 ms tokens that fit in `seconds` (even, <= 124). The epsilon guards
    against float error, e.g. 9.28 * 12.5 = 115.99999999999999."""
    n = min(int(math.floor(seconds * TOKEN_RATE + 1e-6)), MAX_TOKENS)
    return n - n % 2


def check_max_seconds(max_seconds: float) -> float:
    if not (0 < max_seconds <= MAX_SECONDS + 1e-9):
        raise ValueError(f"max_seconds={max_seconds} is outside (0, {MAX_SECONDS:.2f}]: LiveFoley generates at "
                         f"most {MAX_SECONDS:.2f} s per clip / per stream (its training window)")
    return float(max_seconds)


def _conda_env_dirs():
    """Candidate parents of a `livefoley-ffmpeg` conda env."""
    dirs = []
    for base in (os.environ.get("CONDA_EXE"), os.environ.get("CONDA_PYTHON_EXE")):
        if base:
            dirs.append(Path(base).resolve().parents[1] / "envs")
    dirs.append(Path(sys.prefix).resolve().parent)          # sibling of the active env
    for d in os.environ.get("CONDA_ENVS_PATH", "").split(os.pathsep):
        if d:
            dirs.append(Path(d).expanduser())
    dirs.append(Path.home() / ".conda" / "envs")
    return dirs


def ffmpeg_bin() -> str:
    """ffmpeg used for the 25 fps re-encode: $LIVEFOLEY_FFMPEG, else a conda env named
    `livefoley-ffmpeg` (environment-ffmpeg.yml) found next to the active env, under the
    conda base, in $CONDA_ENVS_PATH or ~/.conda/envs, else `ffmpeg` on PATH.
    Warns once if it is not ffmpeg 4.3.x (the version the evaluation features used)."""
    global _FFMPEG
    if _FFMPEG is None:
        cand = os.environ.get("LIVEFOLEY_FFMPEG")
        if not cand:
            for d in _conda_env_dirs():
                p = d / "livefoley-ffmpeg" / "bin" / "ffmpeg"
                if p.exists():
                    cand = str(p)
                    break
        _FFMPEG = cand or shutil.which("ffmpeg") or "ffmpeg"
        try:
            out = subprocess.run([_FFMPEG, "-version"], capture_output=True, env=_ffmpeg_env(_FFMPEG),
                                 timeout=30).stdout.decode(errors="replace")
            ver = out.split("\n")[0]
            if " 4.3." not in ver:
                import warnings
                warnings.warn(f"[livefoley] {ver.strip() or _FFMPEG}: the video front-end was built with "
                              "ffmpeg 4.3.2; other versions can pick different frames for non-25 fps input "
                              "(see README). Set LIVEFOLEY_FFMPEG to an ffmpeg 4.3.2 binary.")
        except Exception:  # noqa: BLE001
            pass
    return _FFMPEG


def _ffmpeg_env(binary):
    """A conda-installed ffmpeg finds its libraries through its RPATH; a stray
    LD_LIBRARY_PATH (e.g. pointing at another env) would take precedence, so drop it."""
    env = dict(os.environ)
    root = Path(binary).resolve().parent.parent if os.path.sep in str(binary) else None
    if root is not None and (root / "conda-meta").is_dir():
        env.pop("LD_LIBRARY_PATH", None)
    return env


def _run(cmd, timeout=900):
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout, env=_ffmpeg_env(cmd[0]))
    except FileNotFoundError:
        raise RuntimeError(f"{cmd[0]} not found: install ffmpeg 4.3.2 (conda env create -f "
                           "environment-ffmpeg.yml) or set LIVEFOLEY_FFMPEG") from None
    if r.returncode != 0:
        msg = r.stderr.decode(errors="replace").strip().splitlines()
        raise RuntimeError(f"{os.path.basename(cmd[0])} failed (rc={r.returncode}): " + " | ".join(msg[-4:]))
    return r


def check_input(path: str) -> float:
    """Clear errors for unusable inputs; returns the input duration in seconds (0 if unknown)."""
    import av
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"input video not found: {path}")
    try:
        with av.open(str(p), metadata_errors="ignore") as c:
            if not c.streams.video:
                raise ValueError(f"{path}: no video stream")
    except ValueError:
        raise
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"{path}: cannot be opened as a video ({type(e).__name__}: {e})") from None
    return probe_duration(str(p)) or 0.0


def reencode_25fps(src: str, dst: str, max_seconds: Optional[float] = None) -> str:
    """Re-encode to 25 fps / short side 256 / H.264, no audio. With max_seconds, only the
    first max_seconds + 1 s are encoded (the frames that are used do not change)."""
    cmd = [ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-i", str(src),
           "-vf", "fps=25,scale='if(gt(iw,ih),-2,256)':'if(gt(iw,ih),256,-2)'",
           "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-an"]
    if max_seconds is not None:
        cmd += ["-t", f"{max_seconds + 1.0:.3f}"]
    _run(cmd + ["-y", str(dst)])
    return dst


def probe_duration(path: str) -> Optional[float]:
    """min(video stream duration, container duration) in seconds."""
    import av
    try:
        with av.open(str(path), metadata_errors="ignore") as container:
            durations = []
            if container.streams.video:
                stream = container.streams.video[0]
                if stream.duration:
                    durations.append(float(stream.duration * stream.time_base))
            if container.duration:
                durations.append(float(container.duration / av.time_base))
            return min(durations) if durations else None
    except Exception:  # noqa: BLE001
        return None


_CALLED_TIMES = 0


def _read_from_stream(container, start_offset, end_offset, stream):
    import av
    global _CALLED_TIMES
    _CALLED_TIMES += 1
    if _CALLED_TIMES % 10 == 9:
        gc.collect()          # PyAV has reference cycles
    start_offset = int(math.floor(start_offset * (1 / stream.time_base)))
    if end_offset != float("inf"):
        end_offset = int(math.ceil(end_offset * (1 / stream.time_base)))
    frames = {}
    should_buffer = True
    max_buffer_size = 5
    extradata = stream.codec_context.extradata
    if extradata and b"DivX" in extradata:
        d = extradata[extradata.find(b"DivX"):]
        o = re.search(rb"DivX(\d+)Build(\d+)(\w)", d) or re.search(rb"DivX(\d+)b(\d+)(\w)", d)
        if o is not None:
            should_buffer = o.group(3) == b"p"
    seek_offset = max(start_offset - 1, 0)
    if should_buffer:
        seek_offset = max(seek_offset - max_buffer_size, 0)
    ff_error = getattr(av, "FFmpegError", None) or getattr(av, "AVError")
    try:
        container.seek(seek_offset, any_frame=False, backward=True, stream=stream)
    except ff_error:
        return []
    buffer_count = 0
    try:
        for frame in container.decode(video=0):
            frames[frame.pts] = frame
            if frame.pts >= end_offset:
                if should_buffer and buffer_count < max_buffer_size:
                    buffer_count += 1
                    continue
                break
    except ff_error:
        pass
    result = [frames[i] for i in sorted(frames) if start_offset <= frames[i].pts <= end_offset]
    if len(frames) > 0 and start_offset > 0 and start_offset not in frames:
        preceding = [i for i in frames if i < start_offset]
        if preceding:
            result.insert(0, frames[max(preceding)])
    return result


def _read_video_frames(path: str, start_sec: float, end_sec: float) -> torch.Tensor:
    """-> (T, 3, H, W) uint8 RGB frames with start_sec <= pts <= end_sec."""
    import av
    av.logging.set_level(av.logging.ERROR)
    frames = []
    ff_error = getattr(av, "FFmpegError", None) or getattr(av, "AVError")
    try:
        with av.open(str(path), metadata_errors="ignore") as container:
            if container.streams.video:
                frames = _read_from_stream(container, start_sec, end_sec, container.streams.video[0])
    except ff_error:
        pass
    arrs = [f.to_rgb().to_ndarray() for f in frames]
    if not arrs:
        return torch.empty((0, 3, 1, 1), dtype=torch.uint8)
    return torch.as_tensor(np.stack(arrs)).permute(0, 3, 1, 2)


def load_frames_25fps(video25: str, max_seconds: float = MAX_SECONDS,
                      source_name: Optional[str] = None) -> Tuple[torch.Tensor, int]:
    """25 fps file -> (uint8 (2 * n_frames, 3, 224, 224), n_frames) with n_frames the number
    of 80 ms tokens (even, 4 <= n_frames <= 124)."""
    from torchvision.transforms import v2 as T

    name = source_name or video25
    duration = probe_duration(video25)
    if not duration or duration <= MIN_SECONDS:
        raise ValueError(f"{name}: too short or unreadable (duration {duration or 0:.2f} s; "
                         f"LiveFoley needs at least {MIN_SECONDS} s of video)")
    n_frames = tokens_for_seconds(min(duration, check_max_seconds(max_seconds)))
    if n_frames < 4:
        raise ValueError(f"{name}: too short ({duration:.2f} s; needs at least {MIN_SECONDS} s)")
    rgb = _read_video_frames(video25, 0.0, n_frames / TOKEN_RATE + 0.01)
    need = n_frames * 2
    if not rgb.numel() or rgb.shape[0] < int(0.9 * need):
        raise ValueError(f"{video25}: decoded {rgb.shape[0] if rgb.numel() else 0}/{need} frames")
    if rgb.shape[0] < need:
        rgb = torch.cat([rgb, rgb[-1:].repeat(need - rgb.shape[0], 1, 1, 1)], dim=0)
    rgb = rgb[:need]
    rgb = T.Compose([T.Resize(256, antialias=True), T.CenterCrop(224)])(rgb)
    return rgb, n_frames


def normalize_frames_u8(frames_u8: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    return frames_u8.to(dtype).div_(255.0).sub_(0.5).div_(0.5)


@torch.no_grad()
def grid_rows_from_frames(frames_u8: torch.Tensor, n_frames: int, synchformer, device,
                          chunk: int = 0) -> torch.Tensor:
    """(2 * n_frames, 3, 224, 224) uint8 -> 0.08 s grid rows (n_frames, 8, 768) fp16.

    Row k covers frames [2(k+1) - 16, 2(k+1)). All windows go through the Synchformer in
    ONE batch by default (that is how the evaluation features were computed; the batch
    shape selects the bf16 GEMM kernels); for 124 windows this needs ~12 GiB of GPU memory.
    `chunk` > 0 (e.g. 16) processes that many windows at a time to bound memory, at the cost
    of tiny numerical differences in the features."""
    from .model.sync_reducer import build_sliding_windows

    seg = frames_u8.reshape(n_frames // 2, 4, 3, 224, 224).permute(0, 2, 1, 3, 4).contiguous()
    seg = seg.unsqueeze(0).to(device)                                   # (1, S, 3, 4, 224, 224)
    wins = build_sliding_windows(seg, window_frames=16, hop_frames=GRID_HOP)   # (1, n_frames, 3, 16, ...)
    pieces = [wins] if chunk <= 0 else [wins[:, i:i + chunk] for i in range(0, wins.shape[1], chunk)]
    outs = []
    for p in pieces:
        x = normalize_frames_u8(p, torch.float32)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            f = synchformer(x)
        if not torch.isfinite(f).all():
            with torch.autocast(device_type="cuda", enabled=False):
                f = synchformer(x)
        outs.append(f.float())
    feats = torch.cat(outs, dim=1)                                      # (1, n_win * 8, 768)
    return feats[0].reshape(-1, 8, 768).to(torch.float16).cpu()


def select_rows(grid_rows: torch.Tensor, n_frames: int, hop: str) -> torch.Tensor:
    """0.08 s grid rows -> rows of one hop: windows ending at frames hop, 2*hop, ... ."""
    hf = HOP_FRAMES[hop]
    idx = [e // 2 - 1 for e in range(hf, 2 * n_frames + 1, hf)]
    if not idx or idx[-1] >= grid_rows.shape[0]:
        raise ValueError(f"not enough rows ({grid_rows.shape[0]}) for n_frames={n_frames} hop={hop}")
    return grid_rows[idx]


def video_to_grid_rows(video: str, synchformer, device, work_dir: str, max_seconds: float = MAX_SECONDS,
                       chunk: int = 0):
    """Any video -> (grid rows (n_frames, 8, 768) fp16, n_frames, input duration in s).
    Inputs longer than max_seconds (<= 9.92 s) are truncated with a warning."""
    max_seconds = check_max_seconds(max_seconds)
    src_dur = check_input(video)
    if src_dur > max_seconds + 0.01:
        print(f"[livefoley] warning: {video} is {src_dur:.2f} s long: only the first {max_seconds:.2f} s are "
              f"used (LiveFoley generates at most {MAX_SECONDS:.2f} s per clip)", file=sys.stderr, flush=True)
    Path(work_dir).mkdir(parents=True, exist_ok=True)
    video25 = str(Path(work_dir) / f"{Path(video).stem}_{os.getpid()}_25fps.mp4")
    try:
        reencode_25fps(video, video25, max_seconds)
        frames, n_frames = load_frames_25fps(video25, max_seconds, source_name=video)
    finally:
        if os.path.exists(video25):
            os.remove(video25)
    rows = grid_rows_from_frames(frames, n_frames, synchformer, device, chunk=chunk)
    return rows, n_frames, src_dur


def mux(video: str, wav: str, out: str, seconds: float):
    """Put the generated audio under the (original) video, trimmed to the audio length
    (with stream copy the video may run to the next keyframe, at most a few frames)."""
    cmd = [ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-i", str(video), "-i", str(wav),
           "-map", "0:v:0", "-map", "1:a:0",
           "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", "-t", f"{seconds:.3f}",
           "-movflags", "+faststart", "-shortest", "-y", str(out)]
    r = subprocess.run(cmd, capture_output=True, env=_ffmpeg_env(cmd[0]))
    if r.returncode != 0:     # e.g. a source codec mp4 cannot hold -> re-encode the video
        cmd[cmd.index("copy")] = "libx264"
        _run(cmd)
