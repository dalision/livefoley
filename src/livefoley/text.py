# Copyright (c) 2026 The LiveFoley Authors.
# Licensed under CC BY-NC 4.0 (see LICENSE).
"""Frozen flan-t5-base encoder (bf16) used for captions."""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn


class T5CaptionEncoder(nn.Module):
    """Caption -> (1, L, 768) fp32 features (L <= max_length valid tokens).

    The encoder weights come from the packed checkpoint (prefix ``t5.``); the tokenizer
    from the ``tokenizer/`` folder of the weights directory. Runs in bf16 with autocast
    disabled (fp16 overflows in flan-t5)."""

    def __init__(self, t5_config: Dict, tokenizer_dir: str, max_length: int = 64):
        super().__init__()
        from transformers import AutoTokenizer, T5Config, T5EncoderModel

        cfg = T5Config(**{k: v for k, v in t5_config.items() if k not in ("architectures", "transformers_version")})
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
        self.model = T5EncoderModel(cfg)
        self.model.eval().requires_grad_(False)
        self.max_length = int(max_length)

    def train(self, mode: bool = True):
        return super().train(False)

    @torch.no_grad()
    def encode(self, texts, pad_to_max: bool = False):
        """-> (B, L, 768) fp32 features (zero at padded positions), (B, L) bool mask."""
        enc = self.tokenizer(list(texts), truncation=True, max_length=self.max_length,
                             padding="max_length" if pad_to_max else "longest", return_tensors="pt")
        device = next(self.model.parameters()).device
        input_ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device).to(torch.bool)
        with torch.autocast(device_type=device.type, enabled=False):
            hidden = self.model(input_ids=input_ids, attention_mask=mask)["last_hidden_state"]
        return hidden.float() * mask.unsqueeze(-1), mask

    @torch.no_grad()
    def encode_caption(self, caption: Optional[str]) -> Optional[torch.Tensor]:
        """One caption -> (1, L, 768) fp32 features of its valid tokens, or None."""
        if caption is None or not str(caption).strip():
            return None
        feats, mask = self.encode([str(caption).strip()])
        feats = feats[:, : int(mask.sum())].float()
        if not torch.isfinite(feats).all():
            raise RuntimeError("non-finite T5 features")
        return feats
