# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# Copyright 2020 Ross Wightman
# Copyright (c) 2024 Vladimir Iashin
# Copyright (c) 2026 The LiveFoley Authors.
#
# The visual tower of Synchformer (https://github.com/v-iashin/Synchformer, MIT
# License), i.e. a MotionFormer video transformer with divided space-time
# attention (https://github.com/facebookresearch/Motionformer, Apache License
# 2.0) followed by a per-frame spatial aggregation layer. This file keeps only
# the inference path of the 16-frame / 224x224 divided-attention configuration;
# module names follow the originals so that the weights load unchanged.
"""Synchformer visual tower: (B, S, 3, 16, 224, 224) windows -> (B, S * 8, 768)."""
from __future__ import annotations

import einops
import torch
import torch.nn as nn
from einops import rearrange, repeat
from torch import einsum

from ..config import SynchformerConfig
from ..kernels import divattn as _divattn
from ..kernels import syncnorm as _syncnorm


def qkv_attn(q, k, v):
    sim = einsum("b i d, b j d -> b i j", q, k)
    attn = sim.softmax(dim=-1)
    return einsum("b i j, b j d -> b i d", attn, v)


def _patch_av(attn, v_):
    return einsum("b i j, b j d -> b i d", attn, v_)


class DividedAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, einops_from, einops_to, **einops_dims):
        h = self.num_heads
        qkv = self.qkv(x)
        fused = _divattn.divided_attention(qkv, h, self.scale, einops_from, einops_to, einops_dims,
                                           qkv_attn, _patch_av)
        if fused is not None:
            return self.proj(fused)

        q, k, v = qkv.chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> (b h) n d", h=h), (q, k, v))
        q *= self.scale
        (cls_q, q_), (cls_k, k_), (cls_v, v_) = map(lambda t: (t[:, 0:1], t[:, 1:]), (q, k, v))
        # the CLS token attends to all patches across time and space
        cls_out = qkv_attn(cls_q, k, v)
        q_, k_, v_ = map(lambda t: rearrange(t, f"{einops_from} -> {einops_to}", **einops_dims), (q_, k_, v_))
        r = q_.shape[0] // cls_k.shape[0]
        cls_k, cls_v = map(lambda t: repeat(t, "b () d -> (b r) () d", r=r), (cls_k, cls_v))
        k_ = torch.cat((cls_k, k_), dim=1)
        v_ = torch.cat((cls_v, v_), dim=1)
        out = qkv_attn(q_, k_, v_)
        out = rearrange(out, f"{einops_to} -> {einops_from}", **einops_dims)
        out = torch.cat((cls_out, out), dim=1)
        out = rearrange(out, "(b h) n d -> b n (h d)", h=h)
        return self.proj(out)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class DividedSpaceTimeBlock(nn.Module):
    def __init__(self, dim=768, num_heads=12, mlp_ratio=4.0, qkv_bias=True):
        super().__init__()
        self.einops_from_space = "b (f n) d"
        self.einops_to_space = "(b f) n d"
        self.einops_from_time = "b (f n) d"
        self.einops_to_time = "(b n) f d"
        norm_layer = lambda d: nn.LayerNorm(d, eps=1e-6)  # noqa: E731
        self.norm1 = norm_layer(dim)
        self.attn = DividedAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.timeattn = DividedAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))
        self.norm3 = norm_layer(dim)

    @staticmethod
    def _add_norm(norm, resid, delta=None):
        got = _syncnorm.ln_cast(resid, norm, delta)
        if got is not None:
            return got
        resid = resid if delta is None else resid + delta
        return resid, norm(resid)

    def forward(self, x, seq_len=196, num_frames=8):
        x, y3 = self._add_norm(self.norm3, x)
        time_output = self.timeattn(y3, self.einops_from_time, self.einops_to_time, n=seq_len)
        time_residual, y1 = self._add_norm(self.norm1, x, time_output)
        space_output = self.attn(y1, self.einops_from_space, self.einops_to_space, f=num_frames)
        space_residual, y2 = self._add_norm(self.norm2, time_residual, space_output)
        return space_residual + self.mlp(y2)


class PatchEmbed3D(nn.Module):
    def __init__(self, img_size=224, in_chans=3, patch_size=16, z_block_size=2, embed_dim=768):
        super().__init__()
        self.height = img_size // patch_size
        self.width = img_size // patch_size
        self.z_block_size = z_block_size
        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=(z_block_size, patch_size, patch_size),
                              stride=(z_block_size, patch_size, patch_size))

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class SpatialTransformerEncoderLayer(nn.TransformerEncoderLayer):
    """Per-frame spatial pooling: a pre-norm encoder layer over [CLS | h*w patches]
    whose CLS output is kept. (B*S, D, t, h, w) -> (B*S, t, D)."""

    def __init__(self, d_model, nhead, dim_feedforward):
        super().__init__(d_model=d_model, nhead=nhead, activation=nn.GELU(), batch_first=True,
                         dim_feedforward=dim_feedforward, dropout=0.0, layer_norm_eps=1e-6, norm_first=True)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.self_attn.embed_dim))

    def forward(self, x):
        BS, D, t, h, w = x.shape
        x = einops.rearrange(x, "BS D t h w -> (BS t) (h w) D")
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=-2)
        x = super().forward(src=x, src_mask=None)
        return einops.rearrange(x[:, 0, :], "(BS t) D -> BS t D", BS=BS, t=t)


class SynchformerVisual(nn.Module):
    def __init__(self, cfg: SynchformerConfig = SynchformerConfig()):
        super().__init__()
        self.embed_dim = cfg.embed_dim
        self.temporal_resolution = cfg.window_frames // cfg.temporal_patch       # 8 slots per window
        self.num_patches_2d = (cfg.img_size // cfg.patch_size) ** 2             # 196
        self.patch_embed_3d = PatchEmbed3D(cfg.img_size, 3, cfg.patch_size, cfg.temporal_patch, cfg.embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches_2d + 1, cfg.embed_dim))
        self.temp_embed = nn.Parameter(torch.zeros(1, self.temporal_resolution, cfg.embed_dim))
        self.blocks = nn.ModuleList([DividedSpaceTimeBlock(cfg.embed_dim, cfg.num_heads, cfg.mlp_ratio, True)
                                     for _ in range(cfg.depth)])
        self.norm = nn.LayerNorm(cfg.embed_dim, eps=1e-6)
        self.spatial_attn_agg = SpatialTransformerEncoderLayer(cfg.embed_dim, cfg.num_heads,
                                                               cfg.mlp_ratio * cfg.embed_dim)

    def _features(self, x):
        """x (BS, 3, 16, 224, 224) -> (BS, 1 + 8 * 196, D)."""
        B = x.shape[0]
        x = self.patch_embed_3d(x)
        x = torch.cat((self.cls_token.expand(B, -1, -1), x), dim=1)
        npatch = self.num_patches_2d
        cls_embed = self.pos_embed[:, 0, :].unsqueeze(1)
        tile_pos_embed = self.pos_embed[:, 1:, :].repeat(1, self.temporal_resolution, 1)
        tile_temporal_embed = self.temp_embed.repeat_interleave(npatch, 1)
        total_pos_embed = torch.cat([cls_embed, tile_pos_embed + tile_temporal_embed], dim=1)
        x = x + total_pos_embed
        for blk in self.blocks:
            x = blk(x, seq_len=npatch, num_frames=self.temporal_resolution)
        return x

    @torch.no_grad()
    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """(B, S, 3, 16, 224, 224) in [-1, 1] -> (B, S * 8, 768)."""
        frames = frames.float()
        B, S, C, T, H, W = frames.shape
        x = frames.unsqueeze(0).view(1, B * S, C, T, H, W)[0]
        x = self._features(x)
        x = self.norm(x[:, 1:, :])
        t = T // self.patch_embed_3d.z_block_size
        x = x.permute(0, 2, 1).view(B * S, self.embed_dim, t, self.patch_embed_3d.height,
                                    self.patch_embed_3d.width)
        x = self.spatial_attn_agg(x)                     # (B*S, t, D)
        x = x.view(B, S, *x.shape[1:])
        return x.reshape(B, S * x.shape[2], x.shape[3])
