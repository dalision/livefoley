# Copyright (c) 2023 Stability AI and The LiveFoley Authors.
# SPDX-License-Identifier: MIT
#
# Decoder half of a fully causal Oobleck audio autoencoder with a causal
# transformer in front of the convolutional decoder. Derived from
# stable-audio-tools (https://github.com/Stability-AI/stable-audio-tools, MIT
# License); the attention / rotary / feed-forward code there is itself adapted
# from x-transformers by Phil Wang (MIT License). Only the inference path of the
# decoder is kept.
"""48 kHz stereo causal VAE decoder: (B, T, 64) latents @ 50 Hz -> (B, 2, 960*T) audio."""
from __future__ import annotations

import math
from functools import reduce
from typing import List

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from torch.nn.utils import weight_norm

from ..config import VAEDecoderConfig, VAETransformerConfig
from ..kernels import snake as _snake_kernel


# ----------------------------------------------------------------------------- transformer
class RotaryEmbedding(nn.Module):
    def __init__(self, dim, base=10000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward_from_seq_len(self, seq_len):
        t = torch.arange(seq_len, device=self.inv_freq.device).to(torch.float32)
        freqs = torch.einsum("i , j -> i j", t, self.inv_freq)
        return torch.cat((freqs, freqs), dim=-1)


def _rotate_half(x):
    x = rearrange(x, "... (j d) -> ... j d", j=2)
    x1, x2 = x.unbind(dim=-2)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(t, freqs, scale=1):
    out_dtype = t.dtype
    dtype = reduce(torch.promote_types, (t.dtype, freqs.dtype, torch.float32))
    rot_dim, seq_len = freqs.shape[-1], t.shape[-2]
    freqs, t = freqs.to(dtype), t.to(dtype)
    freqs = freqs[-seq_len:, :]
    t, t_unrotated = t[..., :rot_dim], t[..., rot_dim:]
    t = (t * freqs.cos() * scale) + (_rotate_half(t) * freqs.sin() * scale)
    t, t_unrotated = t.to(out_dtype), t_unrotated.to(out_dtype)
    return torch.cat((t, t_unrotated), dim=-1)


class LayerNorm(nn.Module):
    """Bias-free LayerNorm (beta is a fixed zero buffer)."""

    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.register_buffer("beta", torch.zeros(dim))

    def forward(self, x):
        return F.layer_norm(x, x.shape[-1:], weight=self.gamma, bias=self.beta)


class GLU(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.act = nn.SiLU()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x):
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * self.act(gate)


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        inner = int(dim * mult)
        self.ff = nn.Sequential(GLU(dim, inner), nn.Identity(), nn.Linear(inner, dim), nn.Identity())

    def forward(self, x):
        return self.ff(x)


class SelfAttention(nn.Module):
    def __init__(self, dim, dim_heads=64, causal=True):
        super().__init__()
        self.num_heads = dim // dim_heads
        self.causal = causal
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)

    def forward(self, x, rotary_freqs):
        h = self.num_heads
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=h), (q, k, v))
        q_dtype, k_dtype = q.dtype, k.dtype
        freqs = rotary_freqs.to(torch.float32)
        q = apply_rotary_pos_emb(q.to(torch.float32), freqs).to(q_dtype)
        k = apply_rotary_pos_emb(k.to(torch.float32), freqs).to(k_dtype)
        causal = self.causal and q.shape[-2] > 1
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=causal)
        out = rearrange(out, " b h n d -> b n (h d)")
        return self.to_out(out)


class TransformerBlock(nn.Module):
    def __init__(self, dim, dim_heads, causal):
        super().__init__()
        self.pre_norm = LayerNorm(dim)
        self.self_attn = SelfAttention(dim, dim_heads=dim_heads, causal=causal)
        self.ff_norm = LayerNorm(dim)
        self.ff = FeedForward(dim)

    def forward(self, x, rotary_freqs):
        x = x + self.self_attn(self.pre_norm(x), rotary_freqs)
        return x + self.ff(self.ff_norm(x))


class ContinuousTransformer(nn.Module):
    def __init__(self, cfg: VAETransformerConfig):
        super().__init__()
        self.project_in = nn.Linear(cfg.dim_in, cfg.dim, bias=False)
        self.project_out = nn.Linear(cfg.dim, cfg.dim_out, bias=False)
        self.rotary_pos_emb = RotaryEmbedding(max(cfg.dim_heads // 2, 32))
        self.layers = nn.ModuleList([TransformerBlock(cfg.dim, cfg.dim_heads, cfg.causal)
                                     for _ in range(cfg.depth)])

    def forward(self, x):
        x = self.project_in(x)
        freqs = self.rotary_pos_emb.forward_from_seq_len(x.shape[1])
        for layer in self.layers:
            x = layer(x, freqs)
        return self.project_out(x)


# ----------------------------------------------------------------------------- conv decoder
class SnakeBeta(nn.Module):
    """x + 1 / exp(beta) * sin(exp(alpha) * x)^2 (log-scale alpha / beta)."""

    def __init__(self, in_features):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(in_features))
        self.beta = nn.Parameter(torch.zeros(in_features))
        self.no_div_by_zero = 0.000000001

    def forward(self, x):
        y = _snake_kernel.snake_beta(x, self.alpha, self.beta, self.no_div_by_zero)
        if y is not None:
            return y
        alpha = torch.exp(self.alpha.unsqueeze(0).unsqueeze(-1))
        beta = torch.exp(self.beta.unsqueeze(0).unsqueeze(-1))
        return x + (1.0 / (beta + self.no_div_by_zero)) * pow(torch.sin(x * alpha), 2)


def _extra_padding(x, kernel_size, stride, padding_total):
    length = x.shape[-1]
    n_frames = (length - kernel_size + padding_total) / stride + 1
    ideal_length = (math.ceil(n_frames) - 1) * stride + (kernel_size - padding_total)
    return ideal_length - length


class CausalConv1d(nn.Conv1d):
    """Conv1d with left (causal) padding."""

    def forward(self, x):
        kernel_size = (self.kernel_size[0] - 1) * self.dilation[0] + 1
        stride = self.stride[0]
        padding_total = kernel_size - stride
        extra = _extra_padding(x, kernel_size, stride, padding_total)
        return super().forward(F.pad(x, (padding_total, extra), "constant", 0.0))


class CausalConvTranspose1d(nn.ConvTranspose1d):
    """ConvTranspose1d trimmed on the right (causal)."""

    def forward(self, x):
        padding_total = self.kernel_size[0] - self.stride[0]
        y = super().forward(x)
        return y[..., 0: y.shape[-1] - padding_total]


def WNConv1d(*args, **kwargs):
    return weight_norm(CausalConv1d(*args, **kwargs))


def WNConvTranspose1d(*args, **kwargs):
    return weight_norm(CausalConvTranspose1d(*args, **kwargs))


class ResidualUnit(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.layers = nn.Sequential(
            SnakeBeta(channels),
            WNConv1d(channels, channels, kernel_size=7, dilation=dilation, padding=0),
            SnakeBeta(channels),
            WNConv1d(channels, channels, kernel_size=1),
        )

    def forward(self, x):
        return self.layers(x) + x


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.layers = nn.Sequential(
            SnakeBeta(in_channels),
            WNConvTranspose1d(in_channels, out_channels, kernel_size=2 * stride, stride=stride, padding=0),
            ResidualUnit(out_channels, 1),
            ResidualUnit(out_channels, 3),
            ResidualUnit(out_channels, 9),
        )

    def forward(self, x):
        return self.layers(x)


class OobleckDecoder(nn.Module):
    def __init__(self, out_channels: int, channels: int, latent_dim: int, c_mults: List[int], strides: List[int]):
        super().__init__()
        c_mults = [1] + list(c_mults)
        layers = [WNConv1d(latent_dim, c_mults[-1] * channels, kernel_size=7, padding=0)]
        for i in range(len(c_mults) - 1, 0, -1):
            layers.append(DecoderBlock(c_mults[i] * channels, c_mults[i - 1] * channels, strides[i - 1]))
        layers += [SnakeBeta(c_mults[0] * channels),
                   WNConv1d(c_mults[0] * channels, out_channels, kernel_size=7, padding=0, bias=False),
                   nn.Identity()]
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class VAEDecoder(nn.Module):
    """Normalized latents (B, T, 64) -> waveform (B, 2, 960 * T). Runs in fp32."""

    def __init__(self, cfg: VAEDecoderConfig):
        super().__init__()
        self.sample_rate = cfg.sample_rate
        self.downsampling_ratio = cfg.downsampling_ratio
        self.latent_dim = cfg.latent_dim
        self.io_channels = cfg.out_channels
        self.post_transformer = ContinuousTransformer(cfg.post_transformer)
        self.decoder = OobleckDecoder(cfg.out_channels, cfg.channels, cfg.latent_dim, cfg.c_mults, cfg.strides)
        # per-channel latent statistics: z = z_std * z_norm + z_mean
        self.register_buffer("z_mean", torch.zeros(1, 1, cfg.latent_dim))
        self.register_buffer("z_std", torch.ones(1, 1, cfg.latent_dim))

    def fold_weight_norm(self):
        """Replace the weight-norm (g, v) pairs by the weights they produce. Call after
        moving to the target device: the result is the same tensor the weight-norm hook
        would compute on every forward."""
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)) and hasattr(m, "weight_g"):
                torch.nn.utils.remove_weight_norm(m)
        return self

    @torch.no_grad()
    def decode_latents(self, z_norm: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", enabled=False):
            z = self.z_std.to(z_norm.dtype) * z_norm + self.z_mean.to(z_norm.dtype)
            x = self.post_transformer(z)
            return self.decoder(x.permute(0, 2, 1))
