"""Pre-norm transformer sublayers shared by the encoder and decoder.

Each sublayer normalizes its input, applies the sublayer operation, and adds
the result back to the (unnormalized) residual stream — the standard
"pre-LN" pattern, which tends to train more stably than the original
post-LN transformer. A final LayerNorm is applied once after the whole
encoder/decoder stack (see ``EncoderDecoderTransformer``), since pre-LN
stacks otherwise leave the residual stream unnormalized at the very end.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


class SelfAttentionLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.15):
        super().__init__()
        self.mha = nn.MultiheadAttention(d_model, num_heads, dropout=0.0, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        residual = x
        x_norm = self.norm(x)
        attn_out, attn_weights = self.mha(
            x_norm, x_norm, x_norm, key_padding_mask=key_padding_mask, attn_mask=attn_mask, need_weights=True
        )
        return residual + self.dropout(attn_out), attn_weights


class CrossAttentionLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.15):
        super().__init__()
        self.mha = nn.MultiheadAttention(d_model, num_heads, dropout=0.0, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, memory: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        residual = x
        x_norm = self.norm(x)
        attn_out, attn_weights = self.mha(x_norm, memory, memory, key_padding_mask=key_padding_mask, need_weights=True)
        return residual + self.dropout(attn_out), attn_weights


class FeedForwardLayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.15):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model)
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        return residual + self.dropout(self.ffn(self.norm(x)))
