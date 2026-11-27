# Copyright (c) 2026 The LiveFoley Authors.
# Licensed under CC BY-NC 4.0 (see LICENSE).
"""Sliding-window streaming VAE decode.

Each new 80 ms latent patch is decoded together with the previous `context_patches`
patches and only the newest 80 ms of audio is kept. The decoder contains causal
transformer layers with an unbounded left context, so a finite window is NOT exactly
equal to decoding the whole clip at once (measured: -19 to -39 dB difference at 8
context patches). Offline decoding is what the paper's metrics use; this class is for
low-latency playback.
"""
import torch


class StreamingVAEDecoder:
    def __init__(self, vae, patch_size: int = 4, context_patches: int = 8):
        self.vae = vae
        self.patch_size = patch_size
        self.context_patches = context_patches
        self.patch_samples = patch_size * vae.downsampling_ratio      # 4 * 960 = 3840 samples
        self._buf = []

    def reset(self):
        self._buf = []

    @torch.no_grad()
    def push(self, patch: torch.Tensor) -> torch.Tensor:
        """(1, 1, P, D) or (1, P, D) normalized latent patch -> (1, 2, 3840) fp32 audio."""
        if patch.dim() == 4:
            patch = patch.squeeze(1)
        self._buf.append(patch)
        self._buf = self._buf[-(self.context_patches + 1):]
        window = torch.cat(self._buf, dim=1)
        wav = self.vae.decode_latents(window.float())
        return wav[..., -self.patch_samples:]
