# Copyright 2025 OpenBMB (VoxCPM) and The LiveFoley Authors.
# SPDX-License-Identifier: Apache-2.0
#
# The local encoder, the local diffusion transformer and its flow-matching
# sampler are derived from VoxCPM (https://github.com/OpenBMB/VoxCPM, Apache
# License 2.0). Changes: a history-only 3-patch denoising window with per-patch
# (LM state, video) adaLN conditioning, video classifier-free guidance on the
# velocity, and removal of the training code.
"""Local encoder (latent patch -> embedding) and local DiT + Euler sampler."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from einops import rearrange

from ..config import BackboneConfig
from .backbone import Backbone

N_PATCHES = 3   # denoising window: [clean j-2 | clean j-1 | noisy j]
N_CLEAN = 2


class LocalEncoder(nn.Module):
    """(B, T, P, D) latent patches -> (B, T, H): a bidirectional transformer over the
    P latents of each patch plus a learned read-out token."""

    def __init__(self, config: BackboneConfig, input_dim: int = 64):
        super().__init__()
        self.special_token = nn.Parameter(torch.zeros(1, 1, 1, config.hidden_size))
        self.in_proj = nn.Linear(input_dim, config.hidden_size, bias=True)
        self.encoder = Backbone(config)

    def forward(self, x):
        B, T, P, D = x.shape
        x = self.in_proj(x)
        special_tokens = self.special_token.expand(B, T, 1, -1)
        x = torch.cat([special_tokens, x], dim=2)
        x = rearrange(x, "b t p c -> (b t) p c")
        outputs, _ = self.encoder(x, is_causal=False)
        return rearrange(outputs[:, 0, :], "(b t) c -> b t c", b=B)


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, scale=1000):
        if x.ndim < 1:
            x = x.unsqueeze(0)
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, dtype=x.dtype, device=x.device) * -emb)
        emb = scale * x.unsqueeze(1) * emb.unsqueeze(0)
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class TimestepEmbedding(nn.Module):
    def __init__(self, in_channels: int, time_embed_dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim, bias=True)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim, bias=True)

    def forward(self, sample):
        return self.linear_2(self.act(self.linear_1(sample)))


class LocalDiT(nn.Module):
    """History-only local diffusion transformer.

    The sequence is [cond_proj(clean patch j-2, j-1) | in_proj(noisy patch j)] (3P
    tokens, bidirectional, RoPE over the full window). Each patch k of the window is
    modulated by its own adaLN condition y_k = cond_mlp([t_emb, mu_k, v_k]) built from
    the LM state mu_k and the video token v_k of that patch. Nothing after patch j is
    ever read."""

    def __init__(self, config: BackboneConfig, in_channels: int = 64):
        super().__init__()
        self.config = config
        hidden = config.hidden_size
        self.in_proj = nn.Linear(in_channels, hidden, bias=True)
        self.cond_proj = nn.Linear(in_channels, hidden, bias=True)
        self.out_proj = nn.Linear(hidden, in_channels, bias=True)
        self.time_embeddings = SinusoidalPosEmb(hidden)
        self.time_mlp = TimestepEmbedding(hidden, hidden)
        self.delta_time_mlp = TimestepEmbedding(hidden, hidden)
        self.cond_mlp = nn.Linear(3 * hidden, hidden, bias=True)
        self.decoder = Backbone(config)
        self.adaln_mods = nn.ModuleList(
            nn.Sequential(nn.SiLU(), nn.Linear(hidden, 6 * hidden, bias=True))
            for _ in range(config.num_hidden_layers))

    def forward(self, x, mu_win, t, cond, dt, v_win):
        """x (N, C, P) noisy patch | mu_win, v_win (N, 3, H) | t, dt (N,) | cond (N, C, 2P)
        -> (N, C, P) velocity of the noisy patch."""
        h_x = self.in_proj(x.transpose(1, 2).contiguous())
        h_c = self.cond_proj(cond.transpose(1, 2).contiguous())
        prefix = h_c.size(1)
        h = torch.cat([h_c, h_x], dim=1)
        N, L, H = h.shape
        P = h_x.size(1)
        t_emb = self.time_mlp(self.time_embeddings(t).to(h.dtype))
        dt_emb = self.delta_time_mlp(self.time_embeddings(dt).to(h.dtype))
        t_part = (t_emb + dt_emb).view(N, 1, H).expand(N, N_PATCHES, H)
        y = self.cond_mlp(torch.cat([t_part, mu_win.to(h.dtype), v_win.to(h.dtype)], dim=-1))

        dec = self.decoder
        if dec.rope_emb is not None:
            position_emb = dec.rope_emb(torch.arange(L, dtype=torch.long, device=h.device))
        else:
            position_emb = None
        for layer, ada in zip(dec.layers, self.adaln_mods):
            (shift_a, scale_a, gate_a,
             shift_m, scale_m, gate_m) = ada(y).repeat_interleave(P, dim=1).chunk(6, dim=-1)
            resid_scale = (layer.scale_depth / math.sqrt(layer.num_hidden_layers)
                           if layer.use_mup else 1.0)
            hn = layer.input_layernorm(h) * (1 + scale_a) + shift_a
            attn_out, _ = layer.self_attn(hn, position_emb, is_causal=False)
            h = h + gate_a * attn_out * resid_scale
            hn = layer.post_attention_layernorm(h) * (1 + scale_m) + shift_m
            h = h + gate_m * layer.mlp(hn) * resid_scale
        h = dec.norm(h)
        return self.out_proj(h[:, prefix:, :]).transpose(1, 2).contiguous()


class FlowSampler(nn.Module):
    """Euler flow-matching sampler (t: 1 = noise -> 0 = data) around the local DiT, with
    classifier-free guidance on the predicted velocity and CFG-zero* rescaling.

    Under guidance the two branches share the noisy patch, the timestep and the clean
    audio history byte-for-byte; they differ only in the video-dependent condition
    (mu_win vs mu_win_null from the null-video LM stream, v_win vs v_win_null)."""

    def __init__(self, in_channels: int, estimator: LocalDiT):
        super().__init__()
        self.in_channels = in_channels
        self.estimator = estimator

    @torch.inference_mode()
    def forward(self, mu_win, n_timesteps, patch_size, cond, v_win, mu_win_null=None, v_win_null=None,
                cfg_value: float = 1.0, temperature: float = 1.0, sway_sampling_coef: float = 1.0,
                use_cfg_zero_star: bool = True):
        b = mu_win.shape[0]
        z = torch.randn((b, self.in_channels, patch_size), device=mu_win.device, dtype=mu_win.dtype) * temperature
        t_span = torch.linspace(1, 0, n_timesteps + 1, device=mu_win.device, dtype=mu_win.dtype)
        t_span = t_span + sway_sampling_coef * (torch.cos(torch.pi / 2 * t_span) - 1 + t_span)
        return self.solve_euler(z, t_span, mu_win, cond, v_win, mu_win_null, v_win_null,
                                cfg_value, use_cfg_zero_star)

    @staticmethod
    def optimized_scale(positive_flat, negative_flat):
        dot_product = torch.sum(positive_flat * negative_flat, dim=1, keepdim=True)
        squared_norm = torch.sum(negative_flat ** 2, dim=1, keepdim=True) + 1e-8
        return dot_product / squared_norm

    def solve_euler(self, x, t_span, mu_win, cond, v_win, mu_win_null, v_win_null, cfg_value, use_cfg_zero_star):
        t, dt = t_span[0], t_span[0] - t_span[1]
        b = x.size(0)
        use_cfg = cfg_value != 1.0
        zero_init_steps = max(1, int(len(t_span) * 0.04))
        for step in range(1, len(t_span)):
            if use_cfg_zero_star and step <= zero_init_steps:
                dphi_dt = torch.zeros_like(x)
            elif not use_cfg:
                t_in = t.expand(b).to(x.dtype)
                dphi_dt = self.estimator(x, mu_win, t_in, cond, torch.zeros_like(t_in), v_win)
            else:
                x_in = torch.cat([x, x], dim=0)
                cond_in = torch.cat([cond, cond], dim=0)
                mu_in = torch.cat([mu_win, mu_win_null], dim=0)
                v_in = torch.cat([v_win, v_win_null], dim=0)
                t_in = t.expand(2 * b).to(x.dtype)
                dphi_dt = self.estimator(x_in, mu_in, t_in, cond_in, torch.zeros_like(t_in), v_in)
                dphi_dt, cfg_dphi_dt = torch.split(dphi_dt, [b, b], dim=0)
                pos, neg = dphi_dt.float(), cfg_dphi_dt.float()
                if use_cfg_zero_star:
                    st_star = self.optimized_scale(pos.reshape(b, -1), neg.reshape(b, -1))
                    st_star = st_star.view(b, *([1] * (pos.dim() - 1)))
                else:
                    st_star = 1.0
                dphi_dt = (neg * st_star + cfg_value * (pos - neg * st_star)).to(x.dtype)
            x = x - dt * dphi_dt
            t = t - dt
            if step < len(t_span) - 1:
                dt = t - t_span[step + 1]
        return x
