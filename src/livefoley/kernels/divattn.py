# Copyright (c) 2026 The LiveFoley Authors.
# Licensed under CC BY-NC 4.0 (see LICENSE).
"""Fused divided space-time attention for the frozen Synchformer (inference only).

Reference: ``synchformer.model.DividedAttention.forward`` under bf16 autocast for the
16-frame MotionFormer (12 heads, d=64, f=8 temporal slots, n=196 patches, N=1+f*n).
DividedSpaceTimeBlock calls it twice per block, with

    time   "b (f n) d" -> "(b n) f d"      (sequences of 1+8 tokens)
    space  "b (f n) d" -> "(b f) n d"      (sequences of 1+196 tokens)

and the reference spends most of its time in ~19 full-tensor einops copies per block.
Here `qkv`, `proj`, the CLS attention and (on the exact path) the attention itself
stay in PyTorch and receive bit-identical inputs with unchanged strides; the data
movement becomes three kernels:

  _kv_split   qkv (b, N, 3, h, d) -> kf, vf (b*h, N, d) + the scaled CLS query +
              the rearranged per-group q / k / v, in one pass;
  _scores     (fast level only) q / k gathered in place, scores, the softmax of
              PyTorch's softmax_warp_forward and optionally `@ v`;
  _merge      scatters the per-group output into the (b, N, h*d) buffer `proj` reads.

Exact level: only the data movement is fused (sim -> softmax -> @v stays in PyTorch),
which is bit-identical on every GPU. Fast level: sim / softmax / @v are folded into
`_scores`; about 1e-5 of the output elements differ by one bf16 ulp. On sm_103
GPUs the time-pattern `sim` of the exact level is also done in Triton,
where it matches cuBLAS bit for bit.
"""
from __future__ import annotations

import torch

from . import TRITON_AVAILABLE, disable, enabled

_TIME = ("b (f n) d", "(b n) f d")
_SPACE = ("b (f n) d", "(b f) n d")


if TRITON_AVAILABLE:
    import triton
    import triton.language as tl
    from triton.language.extra import cuda as _tl_cuda


    @triton.jit
    def _kv_split(QKV, KF, VF, CQ, QP, KP, VP, N, NPAT: tl.constexpr,
                  NF: tl.constexpr, NROW1: tl.constexpr, H: tl.constexpr,
                  D: tl.constexpr, SCALE, MODE: tl.constexpr, BN: tl.constexpr):
        """qkv (B, N, 3, H, D) -> kf/vf (B*H, N, D) + cq (B*H, D) scaled, plus the
        rearranged patch tensors the ATen part still needs.

        kf/vf == rearrange(k or v, "b n (h d) -> (b h) n d");
        cq     == (rearrange(q, ...) * scale)[:, 0].
        MODE 0 (time, Triton scores):  v_ only, token 1 + j*NPAT + s -> row
                                       bh*NPAT + s, column 1 + j
        MODE 1 (space, ATen attention): q_ (scaled), k_ and v_, token
                                       1 + j*NPAT + s -> row bh*NF + j, column
                                       1 + s (q_ has no CLS column: column s)
        MODE 2 (fully fused scores):   neither
        MODE 3 (time, ATen attention): q_ (scaled), k_ and v_, token
                                       1 + j*NPAT + s -> row bh*NPAT + s, column
                                       1 + j (q_ has no CLS column: column j)
        The CLS column of k_/v_ is filled by the caller with one broadcast copy."""
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = (pid_bh // H).to(tl.int64)
        hi = (pid_bh % H).to(tl.int64)
        bh = pid_bh.to(tl.int64)
        rn = pid_n * BN + tl.arange(0, BN)
        rd = tl.arange(0, D)
        m = rn < N
        row = b * N * 3 * H * D + rn.to(tl.int64)[:, None] * (3 * H * D) + hi * D + rd[None, :]
        k = tl.load(QKV + row + H * D, m[:, None], other=0)
        v = tl.load(QKV + row + 2 * H * D, m[:, None], other=0)
        o = bh * N * D + rn.to(tl.int64)[:, None] * D + rd[None, :]
        tl.store(KF + o, k, m[:, None])
        tl.store(VF + o, v, m[:, None])
        if MODE != 2:
            mp = m & (rn >= 1)
            p = rn - 1
            j = (p // NPAT).to(tl.int64)
            s = (p % NPAT).to(tl.int64)
            if MODE == 1:
                vrow = (bh * NF + j) * NROW1 + 1 + s
            else:
                vrow = (bh * NPAT + s) * NROW1 + 1 + j
            tl.store(VP + vrow[:, None] * D + rd[None, :], v, mp[:, None])
            if MODE == 1 or MODE == 3:
                tl.store(KP + vrow[:, None] * D + rd[None, :], k, mp[:, None])
                q = tl.load(QKV + row, mp[:, None], other=0).to(tl.float32) * SCALE
                if MODE == 1:
                    qrow = (bh * NF + j) * NPAT + s
                else:
                    qrow = (bh * NPAT + s) * NF + j
                tl.store(QP + qrow[:, None] * D + rd[None, :],
                         q.to(QP.dtype.element_ty), mp[:, None])
        if pid_n == 0:
            q0 = tl.load(QKV + b * N * 3 * H * D + hi * D + rd)
            tl.store(CQ + bh * D + rd, (q0.to(tl.float32) * SCALE).to(CQ.dtype.element_ty))

    @triton.jit
    def _softmax_aten(sim, J: tl.constexpr, NP: tl.constexpr, ITERS: tl.constexpr,
                      WARP: tl.constexpr, M: tl.constexpr):
        """ATen softmax_warp_forward over the last axis of a (M, NP) fp32 tile."""
        x = tl.where(tl.arange(0, NP)[None, :] < J, sim, float("-inf"))
        e = _tl_cuda.libdevice.exp(x - tl.max(x, 1)[:, None])
        e = tl.where(tl.arange(0, NP)[None, :] < J, e, 0.0)   # exp(-inf) is 0 anyway
        if ITERS == 1:
            acc = tl.reshape(e, (M, WARP))
        else:
            # lane l of warp iteration it holds column it*WARP + l; ATen sums the
            # iterations serially in increasing order (`sum += elements[it]`).
            g = tl.reshape(e, (M, ITERS, WARP))
            rit = tl.arange(0, ITERS)
            acc = tl.zeros((M, WARP), tl.float32)
            for it in tl.static_range(ITERS):
                acc = acc + tl.sum(tl.where(rit[None, :, None] == it, g, 0.0), 1)
        # butterfly warp reduction, shfl_xor offsets WARP/2 ... 1
        s = tl.sum(tl.reshape(acc, (M, 2, WARP // 2)), 1)
        if WARP >= 4:
            s = tl.sum(tl.reshape(s, (M, 2, WARP // 4)), 1)
        if WARP >= 8:
            s = tl.sum(tl.reshape(s, (M, 2, WARP // 8)), 1)
        if WARP >= 16:
            s = tl.sum(tl.reshape(s, (M, 2, WARP // 16)), 1)
        if WARP >= 32:
            s = tl.sum(tl.reshape(s, (M, 2, WARP // 32)), 1)
        return tl.div_rn(e, tl.reshape(s, (M, 1)))

    @triton.jit
    def _scores(QKV, KF, VF, ATTN, OUT, NSEQ, NPAT: tl.constexpr, NF: tl.constexpr,
                NBLK: tl.constexpr, H: tl.constexpr, D: tl.constexpr, SCALE,
                SPACE: tl.constexpr, BM: tl.constexpr, MROW: tl.constexpr,
                J: tl.constexpr, NP: tl.constexpr, ITERS: tl.constexpr,
                WARP: tl.constexpr, FUSE_AV: tl.constexpr):
        """One program per (b, head, group, row block of BM queries).

        time  (SPACE 0): group = patch s, MROW = NF rows, query row i and key
                         j >= 1 are tokens 1 + i*NPAT + s / 1 + (j-1)*NPAT + s
        space (SPACE 1): group = frame j, MROW = NPAT rows, query row i and key
                         j >= 1 are tokens 1 + g*NPAT + i / 1 + g*NPAT + (j-1)
        Key 0 is the CLS token in both cases.  FUSE_AV == 0 stores softmax(sim)
        in its final (batch, MROW, J) layout for the ATen bmm; FUSE_AV == 1 also
        multiplies by v_ and stores into OUT (not bitwise)."""
        pid = tl.program_id(0)
        mb = pid % NBLK
        rest = pid // NBLK
        ngrp: tl.constexpr = NPAT if SPACE == 0 else NF
        grp = (rest % ngrp).to(tl.int64)
        bh = rest // ngrp
        b = (bh // H).to(tl.int64)
        hi = (bh % H).to(tl.int64)
        bh64 = bh.to(tl.int64)
        ri = mb * BM + tl.arange(0, BM)
        rj = tl.arange(0, NP)
        rd = tl.arange(0, D)
        if SPACE == 0:
            tok_i = 1 + ri.to(tl.int64) * NPAT + grp
            tok_j = tl.where(rj == 0, 0, 1 + (rj.to(tl.int64) - 1) * NPAT + grp)
        else:
            tok_i = 1 + grp * NPAT + ri.to(tl.int64)
            tok_j = tl.where(rj == 0, 0, 1 + grp * NPAT + (rj.to(tl.int64) - 1))
        mi = ri[:, None] < MROW
        mj = rj[:, None] < J
        q = tl.load(QKV + b * NSEQ * 3 * H * D + tok_i[:, None] * (3 * H * D)
                    + hi * D + rd[None, :], mi, other=0).to(tl.float32) * SCALE
        kvp = bh64 * NSEQ * D + tok_j[:, None] * D + rd[None, :]
        k = tl.load(KF + kvp, mj, other=0)
        sim = tl.dot(q.to(k.dtype), tl.trans(k)).to(k.dtype).to(tl.float32)
        a = _softmax_aten(sim, J, NP, ITERS, WARP, BM).to(k.dtype)
        if FUSE_AV == 0:
            vbat = (bh64 * ngrp + grp) if SPACE == 0 else (bh64 * NF + grp)
            ap = (ATTN + (vbat * MROW + ri.to(tl.int64))[:, None] * J + rj[None, :])
            tl.store(ap, a, mi & (rj[None, :] < J))
        else:
            v = tl.load(VF + kvp, mj, other=0)
            out = tl.dot(tl.where(rj[None, :] < J, a, 0.0).to(k.dtype), v)
            tl.store(OUT + b * NSEQ * H * D + tok_i[:, None] * (H * D) + hi * D
                     + rd[None, :], out.to(OUT.dtype.element_ty), mi)

    @triton.jit
    def _merge(OV, OUT, NSEQ, NPAT: tl.constexpr, NF: tl.constexpr, H: tl.constexpr,
               D: tl.constexpr, SPACE: tl.constexpr, MROW: tl.constexpr,
               MP: tl.constexpr):
        """ov (batch, MROW, D) -> out (B, NSEQ, H*D): the `rearrange(out, to ->
        from)` + `cat` + `rearrange("(b h) n d -> b n (h d)")` of the reference."""
        pid = tl.program_id(0)
        ngrp: tl.constexpr = NPAT if SPACE == 0 else NF
        grp = (pid % ngrp).to(tl.int64)
        bh = pid // ngrp
        b = (bh // H).to(tl.int64)
        hi = (bh % H).to(tl.int64)
        ri = tl.arange(0, MP)
        rd = tl.arange(0, D)
        m = ri[:, None] < MROW
        src = ((bh.to(tl.int64) * ngrp + grp) * MROW + ri.to(tl.int64))[:, None] * D + rd[None, :]
        val = tl.load(OV + src, m, other=0)
        if SPACE == 0:
            tok = 1 + ri.to(tl.int64) * NPAT + grp
        else:
            tok = 1 + grp * NPAT + ri.to(tl.int64)
        tl.store(OUT + b * NSEQ * H * D + tok[:, None] * (H * D) + hi * D + rd[None, :],
                 val, m)



_TIME_SIM_OK = {}


def _time_sim_ok(dev: torch.device) -> bool:
    """The Triton time-pattern `sim` equals cuBLAS bit for bit only where cuBLAS picks
    the s161616 kernel (verified on sm_103)."""
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    ok = _TIME_SIM_OK.get(idx)
    if ok is None:
        ok = _TIME_SIM_OK[idx] = torch.cuda.get_device_capability(idx) == (10, 3)
    return ok


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


def _divided_attention(qkv: torch.Tensor, num_heads: int, scale: float,
                      einops_from: str, einops_to: str, einops_dims: dict,
                      attn_fn, patch_av) -> torch.Tensor | None:
    """Fused body of DividedAttention.forward, or None to fall back to eager.

    qkv:      (B, N, 3*H*D) bf16 contiguous, N = 1 + f*n
    attn_fn:  (q, k, v) -> out, the untouched eager `qkv_attn` (used for the CLS
              branch, and for the whole patch attention of the space pattern)
    patch_av: (attn, v_) -> (batch, MROW, D), the untouched ATen `attn @ v_`
    Returns the (B, N, H*D) bf16 tensor self.proj consumes.
    """
    pat = (einops_from, einops_to)
    if not (enabled("divattn") and pat in (_TIME, _SPACE) and qkv.is_cuda and qkv.dim() == 3
            and qkv.is_contiguous() and qkv.dtype == torch.bfloat16
            and not torch.is_grad_enabled()):
        return None
    space = pat == _SPACE
    if set(einops_dims) != {"f" if space else "n"}:
        return None
    B, N, three_hd = qkv.shape
    H = int(num_heads)
    if three_hd % (3 * H) != 0:
        return None
    D = three_hd // (3 * H)
    if space:
        f = int(einops_dims["f"])
        n, rem = divmod(N - 1, f) if f > 0 else (0, 1)
    else:
        n = int(einops_dims["n"])
        f, rem = divmod(N - 1, n) if n > 0 else (0, 1)
    if rem != 0 or f < 1 or n < 1 or D % 16 or D > 128:
        return None
    mrow = n if space else f
    J = 1 + mrow
    NP = _next_pow2(J)
    if NP > 256 or NP < 16:
        return None                       # kernel keeps a (BM, NP) fp32 tile
    WARP = min(NP, 32)
    ITERS = NP // WARP
    nbat = B * H * (f if space else n)     # v_ / attn batch count
    if qkv.numel() >= 2 ** 31 or nbat * J * D >= 2 ** 31:
        return None
    dev, dt = qkv.device, qkv.dtype
    bh = B * H
    full = enabled("divattn_full", fast_only=True)
    kf = torch.empty(bh, N, D, dtype=dt, device=dev)
    vf = torch.empty_like(kf)
    cq = torch.empty(bh, 1, D, dtype=dt, device=dev)
    empty = torch.empty(0, dtype=dt, device=dev)
    if full:
        mode = 2
    elif space:
        mode = 1
    else:
        mode = 0 if _time_sim_ok(dev) else 3
    vp = kp = qp = empty
    if mode != 2:
        vp = torch.empty(nbat, J, D, dtype=dt, device=dev)
    if mode in (1, 3):
        kp = torch.empty(nbat, J, D, dtype=dt, device=dev)
        qp = torch.empty(nbat, mrow, D, dtype=dt, device=dev)
    BN = 64
    _kv_split[(triton.cdiv(N, BN), bh)](
        qkv, kf, vf, cq, qp, kp, vp, N, n, f, J, H, D, float(scale),
        MODE=mode, BN=BN, enable_fp_fusion=False)
    cls_out = attn_fn(cq, kf, vf)                        # ATen, bit-identical
    out = torch.empty(B, N, H * D, dtype=dt, device=dev)
    if mode in (1, 3):
        # cuBLAS picks a kernel tl.dot cannot replay for this `sim` (space: m16n8k8;
        # time on GPUs other than sm_103), so sim -> softmax -> @v_ stays in ATen
        kp.view(bh, nbat // bh, J, D)[:, :, 0] = kf[:, 0:1]   # repeat(cls_k) + cat
        vp.view(bh, nbat // bh, J, D)[:, :, 0] = vf[:, 0:1]
        ov = attn_fn(qp, kp, vp)
    else:
        attn = empty if full else torch.empty(nbat, mrow, J, dtype=dt, device=dev)
        BM = 32 if space else 16
        nblk = -(-mrow // BM)
        _scores[(nbat * nblk,)](
            qkv, kf, vf, attn, out, N, n, f, nblk, H, D, float(scale),
            SPACE=int(space), BM=BM, MROW=mrow, J=J, NP=NP, ITERS=ITERS, WARP=WARP,
            FUSE_AV=int(full), num_warps=4 if space else 1, enable_fp_fusion=False)
        if full:
            out.view(B, N, H, D)[:, 0] = cls_out.view(B, H, D)
            return out
        vp.view(bh, nbat // bh, J, D)[:, :, 0] = vf[:, 0:1]   # repeat(cls_v) + cat
        ov = patch_av(attn, vp)                               # ATen, bit-identical
    _merge[(nbat,)](ov, out, N, n, f, H, D, SPACE=int(space), MROW=mrow,
                    MP=_next_pow2(mrow), num_warps=4 if space else 1,
                    enable_fp_fusion=False)
    out.view(B, N, H, D)[:, 0] = cls_out.view(B, H, D)
    return out


def divided_attention(qkv, num_heads, scale, einops_from, einops_to, einops_dims, attn_fn, patch_av):
    """Fused DividedAttention body, or None (caller runs the PyTorch code)."""
    if not enabled("divattn"):
        return None
    try:
        return _divided_attention(qkv, num_heads, scale, einops_from, einops_to, einops_dims,
                                  attn_fn, patch_av)
    except Exception as e:  # noqa: BLE001
        disable("divattn", e)
        return None
