# Copyright (c) 2026 The LiveFoley Authors.
# Licensed under CC BY-NC 4.0 (see LICENSE).
"""The LiveFoley generator: autoregressive LM over 80 ms latent patches + a
history-only local DiT, conditioned on streaming video tokens and an optional caption.

Timeline: one AR step = one patch of 4 VAE latents = 80 ms of 48 kHz stereo audio.

    LM input at step i : input_fusion([audio embedding of patch i-1 (BOS at i=0) |
                                       sync_in_proj(video token i)])
    LM (28 layers)     : causal self-attention over the audio history, plus a text
                         cross-attention block in every layer (caption or a learned
                         null token)
    local DiT          : denoises patch i from noise with the window
                         [clean i-2 | clean i-1 | noisy i]; each slot is modulated by
                         (LM state, video token) of its own patch. No future input.
    CFG                : two streams, cond = (caption, video) and uncond =
                         (null caption, null video); guidance acts on the DiT velocity.
"""
from __future__ import annotations

from typing import Generator, Optional

import torch
import torch.nn as nn

from ..config import LiveFoleyConfig, local_backbone_config
from .backbone import Backbone
from .local import FlowSampler, LocalDiT, LocalEncoder
from .sync_reducer import SlidingSyncReducer


class LiveFoleyModel(nn.Module):
    def __init__(self, config: LiveFoleyConfig):
        super().__init__()
        self.config = config
        self.feat_dim = config.feat_dim
        self.patch_size = config.patch_size
        lm_cfg = config.lm_config
        lm_cfg.text_xattn = bool(config.text_cond.enabled)
        hidden = lm_cfg.hidden_size

        self.base_lm = Backbone(lm_cfg)
        self.feat_encoder = LocalEncoder(local_backbone_config(lm_cfg, config.encoder_config),
                                         input_dim=config.feat_dim)
        self.enc_to_lm_proj = nn.Linear(config.encoder_config.hidden_dim, hidden)
        self.feat_decoder = FlowSampler(
            config.feat_dim,
            LocalDiT(local_backbone_config(lm_cfg, config.dit_config), in_channels=config.feat_dim))
        self.lm_to_dit_proj = nn.Linear(hidden, config.dit_config.hidden_dim)

        sc = config.sync_config
        self.sync_bridge = SlidingSyncReducer(
            dim=sc.feature_dim, heads=sc.reducer_heads, ffn_dim=sc.reducer_ffn_dim,
            num_layers=sc.reducer_layers, slots_per_window=sc.slots_per_window,
            modes=sc.modes, default_mode=sc.default_mode)
        self.sync_in_proj = nn.Linear(sc.feature_dim, sc.concat_proj_dim, bias=False)
        self.dit_sync_proj = nn.Linear(sc.feature_dim, config.dit_config.hidden_dim, bias=False)
        self.input_fusion = nn.Linear(hidden + sc.concat_proj_dim, hidden, bias=False)
        self.sync_null = nn.Parameter(torch.zeros(sc.feature_dim))     # learned "no video" token
        self.bos_emb = nn.Parameter(torch.zeros(hidden))

        tc = config.text_cond
        if tc.enabled:
            self.text_adapter = nn.Sequential(
                nn.Linear(tc.t5_dim, hidden, bias=False), nn.SiLU(), nn.Linear(hidden, hidden, bias=False))
            self.text_null = nn.Parameter(torch.zeros(hidden))           # learned "no caption" token

        self.k_inf = 0.0            # inference-time noise on the local-encoder input (see set_k_inf)
        self._cache_ready = False
        self._text_cond_live = None
        self._stream_active = False
        self._stream_S = None

    # ------------------------------------------------------------------ video
    def set_hop(self, hop: str):
        """Select the video hop: "008", "016" or "032" (0.08 / 0.16 / 0.32 s)."""
        self.sync_bridge.set_mode(hop)

    def reduce_sync_windows(self, rows: torch.Tensor, hop: Optional[str] = None) -> torch.Tensor:
        """(B, n_rows, 8, 768) Synchformer window rows -> (B, T, 768) tokens at 12.5 Hz.
        Token i conditions (and is index-aligned with) audio patch i."""
        if hop is not None:
            self.sync_bridge.set_mode(hop)
        B, n_rows, slots, D = rows.shape
        return self.sync_bridge(rows.reshape(B, n_rows * slots, D))

    def _fuse(self, audio_embed, sync_tokens):
        return self.input_fusion(torch.cat([audio_embed, self.sync_in_proj(sync_tokens)], dim=-1))

    # ------------------------------------------------------------------ text
    def build_text_cond(self, text_feats, text_len, dtype):
        """(B, P, t5_dim) T5 features + (B,) lengths -> (per-layer K/V, mask (B, P)).
        Rows with text_len == 0 attend to a single learned null token."""
        B, P, _ = text_feats.shape
        wdt = self.text_adapter[0].weight.dtype
        ctx = self.text_adapter(text_feats.to(device=self.text_null.device, dtype=wdt)).to(dtype)
        text_len = text_len.to(device=ctx.device, dtype=torch.long)
        has = (text_len > 0).view(B, 1, 1)
        null = self.text_null.to(dtype).view(1, 1, -1).expand(B, P, -1)
        ctx = torch.where(has, ctx, null)
        n_att = torch.where(text_len > 0, text_len.clamp(max=P), torch.ones_like(text_len))
        mask = torch.arange(P, device=ctx.device).view(1, P) < n_att.view(B, 1)
        return self.base_lm.prepare_text_kv(ctx), mask

    def _text_kwargs(self) -> dict:
        if self._text_cond_live is None:
            return {}
        kv, mask = self._text_cond_live
        return {"text_kv": kv, "text_mask": mask}

    @torch.inference_mode()
    def set_text(self, text_feats: Optional[torch.Tensor], length: Optional[int] = None):
        """Set or replace the caption of the running stream.

        text_feats: (1, L, 768) T5 features (1 <= L <= max_tokens), or None for no caption.
        Call it between two yields of ``generate_streaming`` to change the caption on the
        fly: only the caption K/V is recomputed, the audio KV cache and the DiT history are
        kept, and the new caption applies from the next generated patch. The caption of the
        first patch is the ``text_feats`` argument of ``generate`` / ``generate_streaming``."""
        tc = self.config.text_cond
        if not tc.enabled:
            raise ValueError("this model has no text conditioning")
        if not self._stream_active:
            raise RuntimeError("set_text() needs a running stream; pass the first caption as "
                               "text_feats= to generate / generate_streaming")
        S = self._stream_S
        param = next(self.parameters())
        if text_feats is None:
            feats = param.new_zeros((S, 1, tc.t5_dim), dtype=torch.float32)
            lens = torch.zeros(S, dtype=torch.long, device=param.device)
        else:
            assert text_feats.dim() == 3 and text_feats.shape[0] == 1 and text_feats.shape[2] == tc.t5_dim
            if length is not None:
                text_feats = text_feats[:, : int(length)]
            L = int(text_feats.shape[1])
            assert 1 <= L <= tc.max_tokens, f"caption length {L} not in [1, {tc.max_tokens}]"
            feats = text_feats.to(param.device, torch.float32).expand(S, -1, -1).clone()
            lens = torch.zeros(S, dtype=torch.long, device=param.device)
            lens[0] = L                     # the uncond stream (row 1) always keeps the null caption
        self._text_cond_live = self.build_text_cond(feats, lens, param.dtype)

    # ------------------------------------------------------------------ inference
    def set_k_inf(self, k: float):
        """Variance-preserving noise on the local-encoder input at inference,
        x' = sqrt(k) * eps + sqrt(1 - k) * x (the paper uses k = 0.15)."""
        self.k_inf = float(k)

    def _encode_patch(self, x):
        k = self.k_inf
        if k > 0:
            x = (k ** 0.5) * torch.randn_like(x) + ((1.0 - k) ** 0.5) * x
        return self.feat_encoder(x)

    def _ensure_cache(self, batch: int, kv_ref: torch.Tensor):
        cache = self.base_lm.kv_cache if self._cache_ready else None
        if (cache is None or cache.kv_cache.shape[2] != batch or cache.kv_cache.dtype != kv_ref.dtype
                or cache.kv_cache.device != kv_ref.device):
            self.base_lm.setup_cache(batch, self.config.max_length, kv_ref.device, kv_ref.dtype)
            self._cache_ready = True

    @torch.inference_mode()
    def generate(self, *args, **kwargs) -> torch.Tensor:
        """Offline generation; returns all patches (1, T, P, D) (normalized VAE latents)."""
        return torch.cat(list(self._inference(*args, **kwargs)), dim=1)

    def generate_streaming(self, *args, **kwargs) -> Generator[torch.Tensor, None, None]:
        """Yields one (1, 1, P, D) latent patch (80 ms) per step. Patch i only reads
        video tokens 0..i, so the caller may append tokens as the video arrives."""
        return self._inference(*args, **kwargs)

    @torch.inference_mode()
    def _inference(self, sync_tokens: torch.Tensor, n_steps: Optional[int] = None,
                   inference_timesteps: int = 20, cfg_value: float = 6.0,
                   text_feats: Optional[torch.Tensor] = None):
        """sync_tokens (1, T, 768) reduced video tokens; text_feats (1, L, 768) or None."""
        B, T, _ = sync_tokens.shape
        assert B == 1, "streaming inference is single-stream"
        n_steps = min(n_steps or T, T)
        param = next(self.parameters())
        device, dtype = param.device, param.dtype
        tc = self.config.text_cond
        if text_feats is not None and not tc.enabled:
            raise ValueError("text_feats given but the model has no text conditioning")
        assert n_steps + 1 <= self.config.max_length
        sync_tokens = sync_tokens.to(device, dtype)

        use_cfg = cfg_value != 1.0
        S = 2 if use_cfg else 1                      # streams: [cond, uncond]
        null = self.sync_null.to(device, dtype).view(1, 1, -1)

        def sync_at(i):
            tok = sync_tokens[:, i: i + 1]
            return torch.cat([tok, null], dim=0) if use_cfg else tok

        self._stream_S = S
        self._stream_active = True
        self._text_cond_live = None
        if tc.enabled:
            self.set_text(text_feats)
        tkw = self._text_kwargs

        bos = self.bos_emb.to(dtype).view(1, 1, -1).expand(S, 1, -1)
        enc_outputs, kv = self.base_lm(inputs_embeds=self._fuse(bos, sync_at(0)), is_causal=True, **tkw())
        self._ensure_cache(S, kv[0][0])
        self.base_lm.kv_cache.fill_caches(kv)
        lm_hidden = enc_outputs[:, -1, :]

        # history rings (depth 2): per-stream LM states and the shared clean patches
        dH = self.lm_to_dit_proj.out_features
        mu_ring = torch.zeros((S, 2, dH), dtype=dtype, device=device)
        clean_ring = torch.zeros((1, 2, self.patch_size, self.feat_dim), dtype=dtype, device=device)
        v_win_null = self.dit_sync_proj(null.expand(1, 3, -1))

        def video_win(j):   # [sync_{j-2}, sync_{j-1}, sync_j]; null before the clip start
            return torch.cat([sync_tokens[:, k: k + 1] if 0 <= k < T else null for k in (j - 2, j - 1, j)], dim=1)

        try:
            for i in range(n_steps):
                mu = self.lm_to_dit_proj(lm_hidden)
                mu_win_all = torch.cat([mu_ring, mu.unsqueeze(1)], dim=1)
                pred = self.feat_decoder(
                    mu_win=mu_win_all[0:1],
                    mu_win_null=mu_win_all[1:2] if use_cfg else None,
                    v_win=self.dit_sync_proj(video_win(i)),
                    v_win_null=v_win_null if use_cfg else None,
                    patch_size=self.patch_size,
                    cond=clean_ring.reshape(1, 2 * self.patch_size, self.feat_dim).transpose(1, 2).contiguous(),
                    n_timesteps=inference_timesteps,
                    cfg_value=cfg_value,
                ).transpose(1, 2)
                pred_feat = pred.contiguous()                         # (1, P, D)
                yield pred_feat.unsqueeze(1)
                mu_ring = torch.cat([mu_ring[:, 1:], mu.unsqueeze(1)], dim=1)
                clean_ring = torch.cat([clean_ring[:, 1:], pred_feat.unsqueeze(1)], dim=1)
                if i + 1 >= n_steps:
                    break
                curr_embed = self.enc_to_lm_proj(self._encode_patch(pred_feat.unsqueeze(1))).expand(S, -1, -1)
                nxt = self._fuse(curr_embed, sync_at(i + 1))
                lm_hidden = self.base_lm.forward_step(nxt[:, 0, :], self.base_lm.kv_cache.step(), **tkw()).clone()
        finally:
            self.base_lm.kv_cache.current_length = 0
            self._text_cond_live = None
            self._stream_active = False
            self._stream_S = None
