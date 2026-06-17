"""Hybrid CTC/attention encoder-decoder Transformer for ASR.

A speech-frame encoder (CNN subsampling + a self-attention transformer
stack) maps MFCC/filterbank features to a hidden representation; two heads
read off of it: ``ctc_head`` predicts a token distribution per encoder
frame for use with CTC loss (no decoder needed), and a transformer decoder
attends over the encoder output to autoregressively predict the next token,
trained with cross-entropy against teacher-forced targets. Training jointly
on both objectives (a "hybrid CTC/attention" model) is a standard, effective
recipe: CTC gives a strong, monotonic-alignment-friendly training signal,
while the attention decoder can model non-monotonic and longer-range
dependencies that CTC's per-frame independence assumption can't.
"""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn

from .embedding import SpeechEmbedding
from .layers import CrossAttentionDecoderLayer, SelfAttentionEncoderLayer
from .masks import PositionalEncoding, make_causal_mask, make_padding_mask


class EncoderDecoderTransformer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        max_len: int,
        d_model: int = 320,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 4,
        num_encoder_heads: int = 4,
        num_decoder_heads: int = 4,
        d_ff_encoder: int = 1280,
        d_ff_decoder: int = 1280,
        skip_encoder_pe: bool = False,
        skip_decoder_pe: bool = False,
        dropout: float = 0.15,
        weight_tying: bool = False,
        **_ignored,  # tolerate extra config keys (e.g. time_reduction, reduction_method)
    ):
        super().__init__()
        self.skip_encoder_pe = skip_encoder_pe
        self.skip_decoder_pe = skip_decoder_pe

        self.source_embedding = SpeechEmbedding(input_dim, d_model, dropout)
        self.positional_encoding = PositionalEncoding(d_model, max_len)

        self.enc_layers = nn.ModuleList(
            [SelfAttentionEncoderLayer(d_model, num_encoder_heads, d_ff_encoder, dropout) for _ in range(num_encoder_layers)]
        )
        self.encoder_norm = nn.LayerNorm(d_model)

        self.target_embedding = nn.Embedding(num_classes, d_model)
        self.dec_layers = nn.ModuleList(
            [CrossAttentionDecoderLayer(d_model, num_decoder_heads, d_ff_decoder, dropout) for _ in range(num_decoder_layers)]
        )
        self.decoder_norm = nn.LayerNorm(d_model)

        self.final_linear = nn.Linear(d_model, num_classes)
        self.ctc_head = nn.Linear(d_model, num_classes)
        self.dropout = nn.Dropout(dropout)

        if weight_tying:
            self.final_linear.weight = self.target_embedding.weight

    def encode(
        self, feats: torch.Tensor, feat_lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        x, lengths = self.source_embedding(feats, feat_lengths)
        if not self.skip_encoder_pe:
            x = x + self.positional_encoding(x)
        x = self.dropout(x)

        pad_mask = make_padding_mask(lengths, x.size(1))
        attn_weights = []
        for layer in self.enc_layers:
            x, w = layer(x, key_padding_mask=pad_mask)
            attn_weights.append(w)
        x = self.encoder_norm(x)
        return x, lengths, pad_mask, attn_weights

    def decode(
        self,
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
        encoder_out: torch.Tensor,
        encoder_pad_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        x = self.target_embedding(targets)
        if not self.skip_decoder_pe:
            x = x + self.positional_encoding(x)
        x = self.dropout(x)

        dec_pad_mask = make_padding_mask(target_lengths, x.size(1))
        causal_mask = make_causal_mask(x.size(1), x.device)

        self_attns, cross_attns = [], []
        for layer in self.dec_layers:
            x, sa, ca = layer(
                x, encoder_out, self_attn_mask=causal_mask,
                self_key_padding_mask=dec_pad_mask, cross_key_padding_mask=encoder_pad_mask,
            )
            self_attns.append(sa)
            cross_attns.append(ca)

        x = self.decoder_norm(x)
        logits = self.final_linear(x)
        return logits, self_attns, cross_attns

    def forward(
        self,
        feats: torch.Tensor,
        shifted_targets: torch.Tensor,
        feat_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
    ):
        """
        Args:
            feats: ``[batch, time, input_dim]`` padded input features.
            shifted_targets: ``[batch, label_time]`` decoder input tokens (teacher forcing, SOS-prefixed).
            feat_lengths: ``[batch]`` true (pre-padding) feature lengths.
            target_lengths: ``[batch]`` true (pre-padding) target lengths, matching ``shifted_targets``.

        Returns:
            seq_logits: ``[batch, label_time, num_classes]`` attention-decoder token logits.
            ctc_logits: ``[batch, enc_time, num_classes]`` per-frame CTC logits (pre-log-softmax).
            encoder_lengths: ``[batch]`` encoder output lengths (post-subsampling), for CTC.
            cross_attn_weights: list of per-layer decoder cross-attention weights (for visualization).
        """
        encoder_out, encoder_lengths, encoder_pad_mask, _ = self.encode(feats, feat_lengths)
        ctc_logits = self.ctc_head(encoder_out)
        seq_logits, _, cross_attn_weights = self.decode(shifted_targets, target_lengths, encoder_out, encoder_pad_mask)
        return seq_logits, ctc_logits, encoder_lengths, cross_attn_weights

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
