# Copyright 2025 OpenBMB (VoxCPM) and The LiveFoley Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Derived from the MiniCPM-4 backbone shipped with VoxCPM
# (https://github.com/OpenBMB/VoxCPM, Apache License 2.0). Changes: per-head
# QK-norm, a per-layer text cross-attention block, per-row KV-cache positions,
# and removal of everything that is not needed for inference.
"""MiniCPM-4 style causal transformer (inference only)."""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from ..config import BackboneConfig


def rms_layernorm(hidden: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    old_dtype = hidden.dtype
    variance = hidden.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
    hidden = (hidden * torch.rsqrt(variance + eps)).to(old_dtype)
    return hidden * weight


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        return rms_layernorm(hidden_states, self.weight, self.variance_epsilon)


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    orig_dtype = q.dtype
    q = q.to(torch.float32)
    k = k.to(torch.float32)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed.to(orig_dtype), k_embed.to(orig_dtype)


class LongRoPE(nn.Module):
    """Rotary embedding with LongRoPE frequency factors (cos / sin tables cached)."""

    def __init__(self, config: BackboneConfig):
        super().__init__()
        self.dim = config.kv_channels if config.kv_channels else config.hidden_size // config.num_attention_heads
        self.base = config.rope_theta
        self.max_position_embeddings = config.max_position_embeddings
        rs = config.rope_scaling
        self.short_factor = rs.short_factor
        self.long_factor = rs.long_factor
        self.original_max_position_embeddings = rs.original_max_position_embeddings
        scale = self.max_position_embeddings / self.original_max_position_embeddings
        self.scaling_factor = math.sqrt(1 + math.log(scale) / math.log(self.original_max_position_embeddings))
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        self._set_cos_sin_cache(self.max_position_embeddings, self.inv_freq.device, torch.float32)

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        factors = self.long_factor if seq_len > self.original_max_position_embeddings else self.short_factor
        ext_factors = torch.tensor(factors, dtype=torch.float32, device=device)
        freqs = torch.mul(torch.outer(t, 1.0 / ext_factors).to(device=device),
                          self.inv_freq.to(device=device).to(dtype))
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_cached = emb.cos().to(dtype) * self.scaling_factor
        self.sin_cached = emb.sin().to(dtype) * self.scaling_factor

    def forward(self, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.cos_cached[position_ids], self.sin_cached[position_ids]


class Attention(nn.Module):
    def __init__(self, config: BackboneConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = (config.hidden_size // config.num_attention_heads
                         if config.kv_channels is None else config.kv_channels)
        self.num_key_value_heads = config.num_key_value_heads
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self.qk_norm = bool(config.qk_norm)
        if self.qk_norm:  # per-head RMSNorm on q / k, before RoPE
            self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def _qkv(self, hidden_states, bsz, q_len):
        q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        v = self.v_proj(hidden_states)
        if self.qk_norm:
            q = self.q_norm(q).to(q.dtype)
            k = self.k_norm(k).to(k.dtype)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        return q, k, v

    def forward(self, hidden_states, position_emb, is_causal: bool):
        """Full-sequence attention (prefill / local encoder / local DiT)."""
        bsz, q_len, _ = hidden_states.size()
        q, k, v = self._qkv(hidden_states, bsz, q_len)
        if position_emb is not None:
            cos, sin = position_emb
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=is_causal, enable_gqa=True)
        out = out.transpose(1, 2).contiguous().reshape(bsz, q_len, self.num_heads * self.head_dim)
        return self.o_proj(out), (k, v)

    def forward_step(self, hidden_states, position_emb, position_id, kv_cache):
        """One decoding step against the static KV cache.

        position_id: (N,) with N == 1 (all rows share one position) or N == batch
        (each row writes / attends at its own position)."""
        bsz, _ = hidden_states.size()
        q, k, v = self._qkv(hidden_states, bsz, 1)
        if position_emb is not None:
            cos, sin = position_emb
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
        key_cache, value_cache = kv_cache
        n_pos = position_id.size(0)
        if n_pos == 1:
            key_cache[:, :, position_id, :] = k.to(key_cache.dtype)
            value_cache[:, :, position_id, :] = v.to(value_cache.dtype)
        else:
            rows = torch.arange(bsz, device=key_cache.device)
            key_cache[rows, :, position_id, :] = k[:, :, 0, :].to(key_cache.dtype)
            value_cache[rows, :, position_id, :] = v[:, :, 0, :].to(value_cache.dtype)
        # (N, 1, 1, L): row b attends to cache slots 0..position_id[b]
        attn_mask = (torch.arange(key_cache.size(2), device=key_cache.device).view(1, -1)
                     <= position_id.view(-1, 1)).view(n_pos, 1, 1, -1)
        q = q.contiguous()
        key_cache = key_cache.contiguous()
        value_cache = value_cache.contiguous()
        out = torch.nn.functional.scaled_dot_product_attention(
            q, key_cache, value_cache, attn_mask=attn_mask, enable_gqa=True)
        out = out.transpose(1, 2).contiguous().reshape(bsz, self.num_heads * self.head_dim)
        return self.o_proj(out)


class MLP(nn.Module):
    def __init__(self, config: BackboneConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class TextCrossAttention(nn.Module):
    """Non-causal cross-attention from the LM states to a static caption sequence.

    The caption side is projected once per caption (``prepare_kv``); swapping the
    caption mid-stream only swaps these K/V tensors, the audio KV cache is untouched.
    K/V use grouped heads (query head h reads K/V head h // group)."""

    def __init__(self, config: BackboneConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        kvh = config.text_xattn_kv_heads or config.num_key_value_heads
        assert self.num_heads % kvh == 0
        self.num_kv_heads = int(kvh)
        self.num_groups = self.num_heads // self.num_kv_heads
        self.context_norm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.wq = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.wkv = nn.Linear(self.hidden_size, 2 * self.num_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

    def prepare_kv(self, context: torch.Tensor):
        B, L, _ = context.shape
        k, v = self.wkv(self.context_norm(context)).chunk(2, dim=-1)
        k = k.view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
        return k, v

    def forward(self, x, text_kv, text_mask):
        squeeze = x.dim() == 2
        if squeeze:
            x = x.unsqueeze(1)
        B, T, _ = x.shape
        k, v = text_kv
        q = self.wq(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k, v = k.to(q.dtype), v.to(q.dtype)
        if self.num_groups > 1:
            L = k.shape[2]
            k = k[:, :, None].expand(B, self.num_kv_heads, self.num_groups, L, self.head_dim) \
                .reshape(B, self.num_heads, L, self.head_dim)
            v = v[:, :, None].expand(B, self.num_kv_heads, self.num_groups, L, self.head_dim) \
                .reshape(B, self.num_heads, L, self.head_dim)
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=text_mask[:, None, None, :], is_causal=False)
        out = self.wo(out.transpose(1, 2).reshape(B, T, self.hidden_size))
        return out[:, 0] if squeeze else out


class DecoderLayer(nn.Module):
    def __init__(self, config: BackboneConfig):
        super().__init__()
        self.self_attn = Attention(config)
        self.mlp = MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if config.text_xattn:
            self.text_attention_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.text_cross_attn = TextCrossAttention(config)
        else:
            self.text_cross_attn = None
        self.scale_depth = config.scale_depth
        self.num_hidden_layers = config.num_hidden_layers
        self.use_mup = config.use_mup

    def _residual(self, residual, delta):
        if self.use_mup:
            return residual + delta * (self.scale_depth / math.sqrt(self.num_hidden_layers))
        return residual + delta

    def _text_block(self, hidden_states, text_kv, text_mask):
        if self.text_cross_attn is None:
            return hidden_states
        delta = self.text_cross_attn(self.text_attention_norm(hidden_states), text_kv, text_mask)
        return self._residual(hidden_states, delta)

    def forward(self, hidden_states, position_emb, is_causal, text_kv=None, text_mask=None):
        residual = hidden_states
        hidden_states, kv = self.self_attn(self.input_layernorm(hidden_states), position_emb, is_causal)
        hidden_states = self._residual(residual, hidden_states)
        hidden_states = self._text_block(hidden_states, text_kv, text_mask)
        residual = hidden_states
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))
        return self._residual(residual, hidden_states), kv

    def forward_step(self, hidden_states, position_emb, position_id, kv_cache, text_kv=None, text_mask=None):
        residual = hidden_states
        hidden_states = self.self_attn.forward_step(
            self.input_layernorm(hidden_states), position_emb, position_id, kv_cache)
        hidden_states = self._residual(residual, hidden_states)
        hidden_states = self._text_block(hidden_states, text_kv, text_mask)
        residual = hidden_states
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))
        return self._residual(residual, hidden_states)


class StaticKVCache:
    """Static per-layer KV cache with one fill length per batch row."""

    def __init__(self, num_layers, num_kv_heads, dim_kv_head, batch_size, device, dtype, max_length):
        self.max_length = max_length
        self.num_layers = num_layers
        self.batch_size = batch_size
        self.kv_cache = torch.zeros(2, num_layers, batch_size, num_kv_heads, max_length, dim_kv_head,
                                    device=device, dtype=dtype)
        self.current_length: Union[int, torch.Tensor] = 0
        self._max_len = 0

    def get_layer_cache(self, layer_idx: int):
        return self.kv_cache[0, layer_idx], self.kv_cache[1, layer_idx]

    def _lengths(self) -> torch.Tensor:
        cur = self.current_length
        if not torch.is_tensor(cur):
            self._max_len = int(cur)
            cur = torch.full((self.batch_size,), int(cur), dtype=torch.long, device=self.kv_cache.device)
        return cur

    def step(self) -> torch.Tensor:
        """(B,) position each row writes next; advances every row by one."""
        cur = self._lengths()
        if self._max_len >= self.max_length:
            raise ValueError("KV cache is full")
        ret = cur.clone()
        self.current_length = cur + 1
        self._max_len += 1
        return ret

    def fill_caches(self, kv_caches: List[Tuple[torch.Tensor, torch.Tensor]]):
        L = kv_caches[0][0].size(2)
        self.kv_cache.zero_()
        for i in range(self.num_layers):
            self.kv_cache[0, i, :, :, :L, :] = kv_caches[i][0]
            self.kv_cache[1, i, :, :, :L, :] = kv_caches[i][1]
        self.current_length = torch.full((self.batch_size,), L, dtype=torch.long, device=self.kv_cache.device)
        self._max_len = L


class Backbone(nn.Module):
    """Stack of decoder layers + final RMSNorm (no token embedding)."""

    def __init__(self, config: BackboneConfig):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList([DecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rope_emb = None if config.no_rope else LongRoPE(config)
        self.kv_cache: Optional[StaticKVCache] = None

    def forward(self, inputs_embeds, is_causal: bool = True, text_kv=None, text_mask=None):
        if self.rope_emb is not None:
            position_ids = torch.arange(0, inputs_embeds.size(1), dtype=torch.long, device=inputs_embeds.device)
            position_emb = self.rope_emb(position_ids)
        else:
            position_emb = None
        hidden_states = inputs_embeds
        caches = []
        for li, layer in enumerate(self.layers):
            hidden_states, kv = layer(hidden_states, position_emb, is_causal,
                                      text_kv=None if text_kv is None else text_kv[li], text_mask=text_mask)
            caches.append(kv)
        return self.norm(hidden_states), caches

    def forward_step(self, inputs_embeds, position_id, text_kv=None, text_mask=None):
        assert self.kv_cache is not None, "KV cache is not set up"
        position_id = torch.as_tensor(position_id, device=inputs_embeds.device).reshape(-1)
        if self.rope_emb is not None:
            cos, sin = self.rope_emb(position_id)
            n_pos = position_id.size(0)
            position_emb = (cos.view(n_pos, 1, 1, -1), sin.view(n_pos, 1, 1, -1))
        else:
            position_emb = None
        hidden_states = inputs_embeds
        for i, layer in enumerate(self.layers):
            hidden_states = layer.forward_step(hidden_states, position_emb, position_id,
                                               self.kv_cache.get_layer_cache(i),
                                               text_kv=None if text_kv is None else text_kv[i],
                                               text_mask=text_mask)
        return self.norm(hidden_states)

    def prepare_text_kv(self, context: torch.Tensor):
        return [layer.text_cross_attn.prepare_kv(context) for layer in self.layers]

    def setup_cache(self, batch_size: int, max_length: int, device, dtype):
        c = self.config
        head_dim = c.hidden_size // c.num_attention_heads if c.kv_channels is None else c.kv_channels
        self.kv_cache = StaticKVCache(c.num_hidden_layers, c.num_key_value_heads, head_dim,
                                      batch_size, device, dtype, max_length)
