# Copyright (c) 2026 The LiveFoley Authors.
# Licensed under CC BY-NC 4.0 (see LICENSE).
"""Sliding-window video reducer.

A frozen Synchformer runs on 16-frame (0.64 s @ 25 fps) windows that slide with a
hop of 2 / 4 / 8 frames (0.08 / 0.16 / 0.32 s). Each window yields 8 feature slots
(one per 2 frames). The reducer is a small transformer over the 8 slots of each
window; it keeps the newest hop/2 slots, so every hop produces exactly one 768-d
token per 80 ms -- the token rate of the audio LM. One set of weights serves all
three hops (a learned per-hop embedding tells the model which hop is active), and
the first windows of a stream, which reach before frame 0 and are padded by
repeating the first frame, get a learned per-hop cold-start bias.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def build_sliding_windows(frames: torch.Tensor, window_frames: int = 16, hop_frames: int = 4) -> torch.Tensor:
    """(B, S, C, T, H, W) contiguous segment tiling -> (B, n_win, C, Wf, H, W).

    Window k (1-based) covers frames [hop*k - Wf, hop*k); windows that start before
    frame 0 are left-padded by repeating the first frame (stream-head cold start)."""
    B, S, C, T, H, W = frames.shape
    assert (S * T) % hop_frames == 0, f"frame count {S * T} not divisible by hop {hop_frames}"
    video = frames.permute(0, 2, 1, 3, 4, 5).reshape(B, C, S * T, H, W)
    wins = []
    for end in range(hop_frames, S * T + 1, hop_frames):
        start = end - window_frames
        if start < 0:
            pad = video[:, :, :1].expand(B, C, -start, H, W)
            wins.append(torch.cat([pad, video[:, :, :end]], dim=2))
        else:
            wins.append(video[:, :, start:end])
    return torch.stack(wins, dim=1).contiguous()


class _Block(nn.Module):
    """Pre-norm transformer block: x += attn(norm1(x)); x += fc2(gelu(fc1(norm2(x))))."""

    def __init__(self, dim: int, heads: int, ffn_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, ffn_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(ffn_dim, dim)

    def forward(self, x):
        h = self.norm1(x)
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + h
        return x + self.fc2(self.act(self.fc1(self.norm2(x))))


class SlidingSyncReducer(nn.Module):
    """(B, n_win * slots, D) window slots -> (B, n_win * tokens_per_hop, D) tokens."""

    def __init__(self, dim=768, heads=12, ffn_dim=3072, num_layers=2, slots_per_window=8,
                 modes: dict = None, default_mode: str = "016"):
        super().__init__()
        modes = {str(k): dict(v) for k, v in modes.items()}
        self.modes = modes
        self.mode_names = list(modes.keys())
        self._mode_index = {m: i for i, m in enumerate(self.mode_names)}
        self.slots_per_window = slots_per_window
        self.pos_emb = nn.Parameter(torch.zeros(1, slots_per_window, dim))
        self.blocks = nn.ModuleList([_Block(dim, heads, ffn_dim) for _ in range(num_layers)])
        max_cold = max(m["n_cold"] for m in modes.values())
        max_tph = max(len(m["out_slots"]) for m in modes.values())
        self.cold_bias_all = nn.Parameter(torch.zeros(len(self.mode_names), max_cold, max_tph, dim))
        self.mode_emb = nn.Parameter(torch.zeros(len(self.mode_names), dim))
        # the per-hop rows of cold_bias_all / mode_emb are tied to this hop order
        self.register_buffer("mode_sig", torch.tensor(bytearray(",".join(self.mode_names).encode()),
                                                      dtype=torch.uint8), persistent=True)
        self.set_mode(default_mode)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        key = prefix + "mode_sig"
        if key in state_dict:
            got = bytes(state_dict[key].tolist()).decode(errors="replace")
            want = ",".join(self.mode_names)
            if got != want:
                raise ValueError(f"hop registry mismatch: weights [{got}] vs config [{want}]")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def set_mode(self, mode: str):
        assert mode in self.modes, f"unknown hop {mode!r} (have {list(self.modes)})"
        self.active_mode = mode
        self.out_slots = list(self.modes[mode]["out_slots"])
        self.n_cold = int(self.modes[mode]["n_cold"])
        return self

    @property
    def hop_frames(self) -> int:
        return int(self.modes[self.active_mode]["hop_frames"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        sw = self.slots_per_window
        assert L % sw == 0, f"L={L} not divisible by slots_per_window={sw}"
        n_win = L // sw
        mi = self._mode_index[self.active_mode]
        tph = len(self.out_slots)
        h = x.reshape(B * n_win, sw, D) + self.pos_emb
        for blk in self.blocks:
            h = blk(h)
        y = h[:, self.out_slots, :].reshape(B, n_win, tph, D)
        if self.n_cold > 0:
            k = min(self.n_cold, n_win)
            bias = torch.cat([self.cold_bias_all[mi, :k, :tph].to(y.dtype),
                              y.new_zeros(n_win - k, tph, D)], dim=0)
            y = y + bias.unsqueeze(0)
        y = y + self.mode_emb[mi].to(y.dtype)
        return y.reshape(B, n_win * tph, D)

    def forward_window(self, x: torch.Tensor, index: int) -> torch.Tensor:
        """Streaming: one window (B, slots, D) that is window number `index` (0-based) of
        the stream -> its (B, tokens_per_hop, D) tokens. Same math as forward()."""
        B, sw, D = x.shape
        mi = self._mode_index[self.active_mode]
        tph = len(self.out_slots)
        h = x + self.pos_emb
        for blk in self.blocks:
            h = blk(h)
        y = h[:, self.out_slots, :]
        if index < self.n_cold:
            y = y + self.cold_bias_all[mi, index, :tph].to(y.dtype).unsqueeze(0)
        return y + self.mode_emb[mi].to(y.dtype)
