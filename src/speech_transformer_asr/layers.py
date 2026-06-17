"""Full encoder/decoder layers, each composing the sublayers in ``sublayers.py``."""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from .sublayers import CrossAttentionLayer, FeedForwardLayer, SelfAttentionLayer


class SelfAttentionEncoderLayer(nn.Module):
    """Full (non-causal) self-attention + feed-forward; can attend to all input positions."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.15):
        super().__init__()
        self.self_attn = SelfAttentionLayer(d_model, num_heads, dropout)
        self.ffn = FeedForwardLayer(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        x, attn_weights = self.self_attn(x, key_padding_mask=key_padding_mask, attn_mask=None)
        x = self.ffn(x)
        return x, attn_weights


class CrossAttentionDecoderLayer(nn.Module):
    """Causal self-attention over targets, then cross-attention into the encoder output, then feed-forward."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.15):
        super().__init__()
        self.self_attn = SelfAttentionLayer(d_model, num_heads, dropout)
        self.cross_attn = CrossAttentionLayer(d_model, num_heads, dropout)
        self.ffn = FeedForwardLayer(d_model, d_ff, dropout)

    def forward(
        self,
        x: torch.Tensor,
        encoder_out: torch.Tensor,
        self_attn_mask: Optional[torch.Tensor] = None,
        self_key_padding_mask: Optional[torch.Tensor] = None,
        cross_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, self_attn_weights = self.self_attn(x, key_padding_mask=self_key_padding_mask, attn_mask=self_attn_mask)
        x, cross_attn_weights = self.cross_attn(x, encoder_out, key_padding_mask=cross_key_padding_mask)
        x = self.ffn(x)
        return x, self_attn_weights, cross_attn_weights
