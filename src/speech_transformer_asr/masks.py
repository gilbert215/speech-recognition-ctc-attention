"""Padding/causal attention masks and sinusoidal positional encoding."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def make_padding_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """Boolean mask of shape ``[batch, max_len]``, True at padded positions.

    Matches the convention expected by ``nn.MultiheadAttention``'s
    ``key_padding_mask`` argument.
    """
    device = lengths.device
    positions = torch.arange(max_len, device=device).unsqueeze(0)
    return positions >= lengths.unsqueeze(1)


def make_causal_mask(size: int, device: torch.device) -> torch.Tensor:
    """Boolean mask of shape ``[size, size]``, True where attention should be blocked
    (i.e. position i may not attend to position j > i)."""
    return torch.triu(torch.ones(size, size, dtype=torch.bool, device=device), diagonal=1)


class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding (no learnable parameters)."""

    def __init__(self, d_model: int, max_len: int = 2000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns the positional encoding slice for ``x``'s sequence length, to be added to ``x``."""
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            raise ValueError(
                f"Sequence length {seq_len} exceeds the precomputed positional encoding "
                f"length {self.pe.size(1)}; increase model.max_len."
            )
        return self.pe[:, :seq_len, :]
