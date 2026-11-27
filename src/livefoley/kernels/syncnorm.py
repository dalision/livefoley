# Copyright (c) 2026 The LiveFoley Authors.
# Licensed under CC BY-NC 4.0 (see LICENSE).
"""Fused residual-add + LayerNorm + bf16 cast for the frozen Synchformer blocks.

Fast level only: NOT bit-identical. PyTorch's layer-norm kernel accumulates the row
statistics with a Welford scheme whose order cannot be replayed in Triton; this kernel
uses the two-pass formula (mean, then mean of squared deviations), which is as accurate
but differs in the last bits.

Reference (DividedSpaceTimeBlock under bf16 autocast, residual stream x in fp32):
    y = norm(x + delta).to(bf16), residual = x + delta
"""
from __future__ import annotations

import torch

from . import TRITON_AVAILABLE, disable, enabled

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _add_ln_cast(X, DELTA, W, BI, XO, Y, C: tl.constexpr, EPS, ADD: tl.constexpr, BC: tl.constexpr):
        r = tl.program_id(0).to(tl.int64)
        c = tl.arange(0, BC)
        m = c < C
        v = tl.load(X + r * C + c, m, other=0.0)
        if ADD:
            v = v + tl.load(DELTA + r * C + c, m, other=0.0).to(tl.float32)
            tl.store(XO + r * C + c, v, m)
        mu = tl.div_rn(tl.sum(tl.where(m, v, 0.0), 0), C)
        dv = tl.where(m, v - mu, 0.0)
        rstd = tl.rsqrt(tl.div_rn(tl.sum(dv * dv, 0), C) + EPS)
        y = rstd * dv * tl.load(W + c, m, other=0.0) + tl.load(BI + c, m, other=0.0)
        tl.store(Y + r * C + c, y.to(Y.dtype.element_ty), m)


def _pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


def ln_cast(x: torch.Tensor, norm: torch.nn.LayerNorm, delta: torch.Tensor = None):
    """-> (residual_fp32, normalised_bf16), or None outside the envelope."""
    if not (enabled("syncnorm", fast_only=True) and x.is_cuda and x.is_contiguous()
            and x.dtype == torch.float32 and isinstance(norm, torch.nn.LayerNorm)
            and norm.elementwise_affine and norm.weight is not None and norm.bias is not None
            and norm.weight.dtype == torch.float32 and len(norm.normalized_shape) == 1
            and norm.normalized_shape[0] == x.shape[-1] and not torch.is_grad_enabled()
            and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16):
        return None
    C = x.shape[-1]
    if C > 8192 or x.numel() >= 2 ** 31:
        return None
    if delta is not None and not (delta.is_cuda and delta.is_contiguous() and delta.shape == x.shape
                                 and delta.dtype == torch.bfloat16):
        return None
    try:
        rows = x.numel() // C
        xo = torch.empty_like(x) if delta is not None else x
        y = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
        _add_ln_cast[(rows,)](x, delta if delta is not None else x, norm.weight, norm.bias, xo, y, C,
                              float(norm.eps), ADD=int(delta is not None), BC=_pow2(C), num_warps=4,
                              enable_fp_fusion=False)
        return xo, y
    except Exception as e:  # noqa: BLE001
        disable("syncnorm", e)
        return None
