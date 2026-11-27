# Copyright (c) 2026 The LiveFoley Authors.
# Licensed under CC BY-NC 4.0 (see LICENSE).
"""Optional Triton kernels for the frozen VAE decoder and the Synchformer.

Three levels, selected with :func:`set_level` (or the ``LIVEFOLEY_KERNELS``
environment variable):

``"exact"`` (default)
    Only kernels whose output is bit-identical to the PyTorch code they replace:
    the fused SnakeBeta of the VAE decoder and the data-movement part of the
    Synchformer's divided space-time attention.
``"fast"``
    ``exact`` plus two Synchformer kernels that are not bit-identical: the fully fused
    divided attention (~1 bf16 ulp on ~1e-5 of its outputs) and a fused residual-add +
    LayerNorm + cast (two-pass statistics instead of PyTorch's Welford order). The
    differences compound over the 12 blocks: the Synchformer output differs from the
    PyTorch path by ~0.6 % relative L2 (most elements change in the last bits). Meant for
    latency, not for metric runs; used by the latency benchmark.
``"off"``
    Plain PyTorch everywhere.

Triton is required by default: LiveFoleyPipeline.from_pretrained() runs a self-check
(livefoley/selfcheck.py) and stops with an error if Triton is missing or cannot compile and
launch these kernels. Running without Triton is an explicit opt-out (--no_triton /
allow_no_triton=True / LIVEFOLEY_NO_TRITON=1), which sets the level to "off". The level
only controls these hand-written kernels; torch.compile is controlled separately
(--compile) and also needs Triton.
"""
from __future__ import annotations

import os
import warnings

_LEVELS = ("off", "exact", "fast")
_level = os.environ.get("LIVEFOLEY_KERNELS", "exact").strip().lower() or "exact"
if _level not in _LEVELS:
    warnings.warn(f"LIVEFOLEY_KERNELS={_level!r} is not one of {_LEVELS}; using 'exact'")
    _level = "exact"

_disabled = set()
_strict = False          # self-check: re-raise kernel errors instead of falling back
_opted_out = False       # user chose to run without Triton (no extra warnings)

try:
    import triton  # noqa: F401
    import triton.language as tl  # noqa: F401
    from triton.language.extra import cuda as _tl_cuda  # noqa: F401
    _ver = tuple(int(p) for p in triton.__version__.split(".")[:2])
    TRITON_AVAILABLE = _ver >= (3, 0)
    _why = "" if TRITON_AVAILABLE else f"triton {triton.__version__} < 3.0"
except Exception as _e:  # noqa: BLE001
    TRITON_AVAILABLE = False
    _why = f"triton not importable ({type(_e).__name__})"

_announced = False


def set_level(level: str) -> None:
    global _level
    level = level.strip().lower()
    if level not in _LEVELS:
        raise ValueError(f"kernel level must be one of {_LEVELS}, got {level!r}")
    _level = level


def get_level() -> str:
    return _level


def enabled(name: str, fast_only: bool = False) -> bool:
    """Whether kernel `name` may run now (level, availability, earlier failures)."""
    global _announced
    if _level == "off" or name in _disabled:
        return False
    if fast_only and _level != "fast":
        return False
    if not TRITON_AVAILABLE:
        if not _announced and not _opted_out:
            warnings.warn(f"[livefoley] Triton kernels disabled: {_why}; using the PyTorch path")
            _announced = True
        return False
    return True


def opt_out() -> None:
    """Run without Triton: all hand-written kernels off, no further warnings."""
    global _opted_out
    _opted_out = True
    set_level("off")


def opted_out() -> bool:
    return _opted_out


def disable(name: str, exc: BaseException) -> None:
    """Called when a kernel raised. Normal runs have passed the start-up self-check, so this
    is a last-resort safety net: warn once and fall back to PyTorch for good."""
    if _strict:
        raise exc
    if name not in _disabled:
        _disabled.add(name)
        warnings.warn(f"[livefoley] Triton kernel '{name}' failed ({type(exc).__name__}: "
                      f"{str(exc).splitlines()[0][:120] if str(exc) else ''}); using the PyTorch path")
