"""1D->2D convolutional subsampling: turns raw feature frames into a shorter,
richer sequence before the transformer encoder sees them.

Subsampling the time axis is standard practice for speech transformers: an
80-feature-per-frame, ~10ms-per-frame input would otherwise produce sequences
far longer than text transformers are typically used with, making full
self-attention expensive and the CTC/attention alignment harder to learn.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


def _conv_out_length(length: torch.Tensor, kernel_size: int, stride: int) -> torch.Tensor:
    return torch.div(length - kernel_size, stride, rounding_mode="floor") + 1


class Conv2DSubsampling(nn.Module):
    """Two stride-(2,1)/(1,1) Conv2d+GELU layers treating (time, freq) as an image.

    Only the time axis is subsampled (the first conv has stride 2 in time,
    stride 1 in frequency); the frequency axis is fully consumed into the
    channel dimension before the final linear projection back to ``d_model``.
    """

    def __init__(self, input_dim: int, d_model: int, dropout: float = 0.15):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, d_model, kernel_size=(3, 3), stride=(2, 1)),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, kernel_size=(3, 3), stride=(1, 1)),
            nn.GELU(),
        )
        # Frequency axis shrinks by (kernel-1) at each conv layer, stride 1 throughout.
        freq_after = input_dim - 2 - 2
        if freq_after <= 0:
            raise ValueError(f"input_dim={input_dim} is too small for this subsampling stack.")
        self.linear_out = nn.Linear(d_model * freq_after, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """``x``: [batch, time, freq] -> [batch, time', d_model], plus updated lengths."""
        x = x.unsqueeze(1)  # [batch, 1, time, freq]
        x = self.conv(x)  # [batch, d_model, time', freq']
        b, c, t, f = x.shape
        x = x.permute(0, 2, 1, 3).contiguous().view(b, t, c * f)
        x = self.linear_out(x)
        x = self.dropout(x)
        return x, self._subsampled_lengths(lengths)

    @staticmethod
    def _subsampled_lengths(lengths: torch.Tensor) -> torch.Tensor:
        lengths = _conv_out_length(lengths, kernel_size=3, stride=2)  # conv1, time axis
        lengths = _conv_out_length(lengths, kernel_size=3, stride=1)  # conv2, time axis
        return lengths.clamp(min=1)


class SpeechEmbedding(nn.Module):
    """Thin wrapper so the embedding step is a single named submodule."""

    def __init__(self, input_dim: int, d_model: int, dropout: float = 0.15):
        super().__init__()
        self.cnn = Conv2DSubsampling(input_dim, d_model, dropout)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.cnn(x, lengths)
