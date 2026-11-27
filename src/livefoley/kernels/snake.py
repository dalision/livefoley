# Copyright (c) 2026 The LiveFoley Authors.
# Licensed under CC BY-NC 4.0 (see LICENSE).
"""Fused SnakeBeta forward (inference only), bit-identical to the PyTorch expression

    y = x + (1 / (exp(beta) + 1e-9)) * sin(x * exp(alpha)) ** 2        (fp32)

The kernel replays the same fp32 operations in the same order: libdevice exp / sin
(the functions PyTorch's CUDA kernels call), round-to-nearest division, s * s for the
square and no fused multiply-add (enable_fp_fusion=False). One read of x and one write
of y instead of ~5 full-tensor passes.
"""
from __future__ import annotations

import torch

from . import TRITON_AVAILABLE, disable, enabled

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl
    from triton.language.extra import cuda as _tl_cuda

    @triton.jit
    def _snake_params(A, B, EA, INV, N: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        a = tl.load(A + i, i < N, other=0)
        b = tl.load(B + i, i < N, other=0)
        a = _tl_cuda.libdevice.exp(a)
        b = _tl_cuda.libdevice.exp(b)
        tl.store(EA + i, a, i < N)
        tl.store(INV + i, tl.div_rn(1.0, b + EPS), i < N)

    @triton.jit
    def _snake_fwd(X, EA, INV, Y, N, C, T, BLOCK: tl.constexpr):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = i < N
        c = (i // T) % C
        x = tl.load(X + i, m, other=0).to(tl.float32)
        a = tl.load(EA + c, m, other=0)
        inv = tl.load(INV + c, m, other=0)
        s = _tl_cuda.libdevice.sin(x * a)
        y = x + inv * (s * s)
        tl.store(Y + i, y.to(Y.dtype.element_ty), m)


def snake_beta(x: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor, eps: float):
    """(B, C, T) fp32 -> (B, C, T) fp32, or None when the fused path does not apply."""
    if not (enabled("snake") and x.is_cuda and x.dim() == 3 and x.is_contiguous()
            and x.dtype == torch.float32 and alpha.dtype == beta.dtype == torch.float32
            and alpha.numel() == x.shape[1] == beta.numel()
            and alpha.is_contiguous() and beta.is_contiguous()
            and not (torch.is_grad_enabled() and (x.requires_grad or alpha.requires_grad))):
        return None
    try:
        C = x.shape[1]
        ea = torch.empty_like(alpha)
        inv = torch.empty_like(beta)
        _snake_params[(triton.cdiv(C, 256),)](alpha, beta, ea, inv, C, float(eps), BLOCK=256,
                                             enable_fp_fusion=False)
        y = torch.empty_like(x)
        n = x.numel()
        _snake_fwd[(triton.cdiv(n, 1024),)](x, ea, inv, y, n, C, x.shape[2], BLOCK=1024,
                                           enable_fp_fusion=False)
        return y
    except Exception as e:  # noqa: BLE001
        disable("snake", e)
        return None
