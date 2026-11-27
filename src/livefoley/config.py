# Copyright (c) 2026 The LiveFoley Authors.
# Licensed under CC BY-NC 4.0 (see LICENSE).
"""Configuration objects for LiveFoley.

All four networks of the release (the LiveFoley generator, the VAE decoder, the
Synchformer visual tower and the flan-t5-base text encoder) are rebuilt from a
single ``config.json`` stored next to ``livefoley.safetensors``.
"""
from __future__ import annotations

import copy
import dataclasses
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


def _build(cls, data: Optional[dict]):
    """Instantiate a (possibly nested) dataclass from a plain dict."""
    if data is None:
        return cls()
    kwargs = {}
    hints = {f.name: f for f in dataclasses.fields(cls)}
    for key, value in data.items():
        if key not in hints:
            raise ValueError(f"{cls.__name__}: unknown config key {key!r}")
        ftype = hints[key].type
        sub = _NESTED.get((cls.__name__, key))
        kwargs[key] = _build(sub, value) if sub is not None and isinstance(value, dict) else value
    return cls(**kwargs)


@dataclass
class RopeScalingConfig:
    type: str = "longrope"
    long_factor: List[float] = field(default_factory=list)
    short_factor: List[float] = field(default_factory=list)
    original_max_position_embeddings: int = 32768


@dataclass
class BackboneConfig:
    """MiniCPM-4 style transformer used by the LM, the local encoder and the local DiT."""
    hidden_size: int = 2048
    intermediate_size: int = 6144
    max_position_embeddings: int = 32768
    num_attention_heads: int = 16
    num_hidden_layers: int = 28
    num_key_value_heads: int = 2
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    kv_channels: Optional[int] = 128
    rope_scaling: RopeScalingConfig = field(default_factory=RopeScalingConfig)
    use_mup: bool = False
    scale_depth: float = 1.4
    no_rope: bool = False
    qk_norm: bool = False
    text_xattn: bool = False
    text_xattn_kv_heads: Optional[int] = None


@dataclass
class LocalConfig:
    """Width / depth of the local encoder or the local DiT (the rest is copied from the LM)."""
    hidden_dim: int = 1024
    ffn_dim: int = 4096
    num_heads: int = 16
    num_layers: int = 12
    kv_channels: int = 128


@dataclass
class SyncConfig:
    """Video front-end: Synchformer window rows -> one 768-d token per 0.08 s."""
    feature_dim: int = 768
    concat_proj_dim: int = 512
    reducer_heads: int = 12
    reducer_ffn_dim: int = 3072
    reducer_layers: int = 2
    slots_per_window: int = 8
    # hop name -> {hop_frames (25 fps), out_slots, n_cold}
    modes: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {
        "016": {"hop_frames": 4, "out_slots": [6, 7], "n_cold": 3},
        "008": {"hop_frames": 2, "out_slots": [7], "n_cold": 7},
        "032": {"hop_frames": 8, "out_slots": [4, 5, 6, 7], "n_cold": 1},
    })
    default_mode: str = "016"


@dataclass
class TextCondConfig:
    enabled: bool = True
    t5_dim: int = 768
    max_tokens: int = 64


@dataclass
class LiveFoleyConfig:
    lm_config: BackboneConfig = field(default_factory=BackboneConfig)
    encoder_config: LocalConfig = field(default_factory=LocalConfig)
    dit_config: LocalConfig = field(default_factory=LocalConfig)
    sync_config: SyncConfig = field(default_factory=SyncConfig)
    text_cond: TextCondConfig = field(default_factory=TextCondConfig)
    patch_size: int = 4          # VAE latents per AR token (4 x 20 ms = 80 ms)
    feat_dim: int = 64           # VAE latent channels
    max_length: int = 512        # KV-cache length (tokens)
    sample_rate: int = 48000
    audio_channels: int = 2
    token_rate: float = 12.5     # AR tokens per second
    max_tokens: int = 124        # 9.92 s, the training window


@dataclass
class VAETransformerConfig:
    dim: int = 512
    dim_in: int = 64
    dim_out: int = 64
    depth: int = 8
    dim_heads: int = 32
    causal: bool = True


@dataclass
class VAEDecoderConfig:
    out_channels: int = 2
    channels: int = 128
    c_mults: List[int] = field(default_factory=lambda: [1, 2, 4, 8, 16])
    strides: List[int] = field(default_factory=lambda: [2, 3, 4, 5, 8])
    latent_dim: int = 64
    post_transformer: VAETransformerConfig = field(default_factory=VAETransformerConfig)
    sample_rate: int = 48000
    downsampling_ratio: int = 960


@dataclass
class SynchformerConfig:
    """Synchformer (MotionFormer, divided space-time attention) visual tower, 16 frames x 224^2."""
    img_size: int = 224
    patch_size: int = 16
    temporal_patch: int = 2
    window_frames: int = 16
    embed_dim: int = 768
    depth: int = 12
    num_heads: int = 12
    mlp_ratio: int = 4


_NESTED = {
    ("BackboneConfig", "rope_scaling"): RopeScalingConfig,
    ("LiveFoleyConfig", "lm_config"): BackboneConfig,
    ("LiveFoleyConfig", "encoder_config"): LocalConfig,
    ("LiveFoleyConfig", "dit_config"): LocalConfig,
    ("LiveFoleyConfig", "sync_config"): SyncConfig,
    ("LiveFoleyConfig", "text_cond"): TextCondConfig,
    ("VAEDecoderConfig", "post_transformer"): VAETransformerConfig,
}


@dataclass
class ReleaseConfig:
    """Everything in ``config.json``."""
    model: LiveFoleyConfig
    vae: VAEDecoderConfig
    synchformer: SynchformerConfig
    text_encoder: Dict[str, Any]     # a transformers T5Config dict (flan-t5-base)
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, data: dict) -> "ReleaseConfig":
        return cls(
            model=_build(LiveFoleyConfig, data["model"]),
            vae=_build(VAEDecoderConfig, data["vae"]),
            synchformer=_build(SynchformerConfig, data["synchformer"]),
            text_encoder=copy.deepcopy(data["text_encoder"]),
            raw=copy.deepcopy(data),
        )

    @classmethod
    def from_json(cls, path: str) -> "ReleaseConfig":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def local_backbone_config(lm: BackboneConfig, local: LocalConfig) -> BackboneConfig:
    """Config of the local encoder / local DiT: the LM config with the local width and
    depth; QK-norm and text cross-attention are LM-only."""
    cfg = copy.deepcopy(lm)
    cfg.hidden_size = local.hidden_dim
    cfg.intermediate_size = local.ffn_dim
    cfg.num_attention_heads = local.num_heads
    cfg.num_hidden_layers = local.num_layers
    cfg.kv_channels = local.kv_channels
    cfg.qk_norm = False
    cfg.text_xattn = False
    return cfg
