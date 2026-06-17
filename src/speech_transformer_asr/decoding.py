"""Autoregressive decoding: greedy (beam width 1) and beam search.

Both operate on a trained ``EncoderDecoderTransformer``, generating tokens
one at a time by feeding each step's output back in as the next step's
input, until every sequence in the batch has produced an EOS token or hit
``max_length``.
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn.functional as F

from .tokenizer import H4Tokenizer


@torch.inference_mode()
def greedy_decode(
    model: torch.nn.Module,
    encoder_out: torch.Tensor,
    encoder_pad_mask: torch.Tensor,
    tokenizer: H4Tokenizer,
    max_length: int,
    temperature: float = 1.0,
) -> List[List[int]]:
    """Greedy autoregressive decoding (equivalent to beam search with beam_width=1)."""
    batch_size = encoder_out.size(0)
    device = encoder_out.device

    tokens = torch.full((batch_size, 1), tokenizer.sos_id, dtype=torch.long, device=device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    for _ in range(max_length):
        lengths = torch.full((batch_size,), tokens.size(1), dtype=torch.long, device=device)
        logits, _, _ = model.decode(tokens, lengths, encoder_out, encoder_pad_mask)
        next_logits = logits[:, -1, :] / max(temperature, 1e-6)
        next_token = torch.argmax(next_logits, dim=-1)

        next_token = torch.where(finished, torch.full_like(next_token, tokenizer.pad_id), next_token)
        tokens = torch.cat([tokens, next_token.unsqueeze(1)], dim=1)
        finished = finished | (next_token == tokenizer.eos_id)
        if torch.all(finished):
            break

    return _strip_special_tokens(tokens, tokenizer)


@torch.inference_mode()
def beam_search_decode(
    model: torch.nn.Module,
    encoder_out: torch.Tensor,
    encoder_pad_mask: torch.Tensor,
    tokenizer: H4Tokenizer,
    max_length: int,
    beam_width: int = 4,
    temperature: float = 1.0,
    repeat_penalty: float = 1.0,
) -> List[List[int]]:
    """Batched beam search, one utterance at a time (simple and easy to verify;
    not optimized for large beam widths or large batches)."""
    if beam_width <= 1:
        return greedy_decode(model, encoder_out, encoder_pad_mask, tokenizer, max_length, temperature)

    results = []
    for i in range(encoder_out.size(0)):
        enc_i = encoder_out[i : i + 1]
        mask_i = encoder_pad_mask[i : i + 1]
        results.append(
            _beam_search_single(model, enc_i, mask_i, tokenizer, max_length, beam_width, temperature, repeat_penalty)
        )
    return results


def _beam_search_single(model, encoder_out, encoder_pad_mask, tokenizer, max_length, beam_width, temperature, repeat_penalty):
    device = encoder_out.device
    beams = [(torch.tensor([tokenizer.sos_id], device=device), 0.0, False)]  # (tokens, log_prob, finished)

    for _ in range(max_length):
        candidates = []
        for tokens, log_prob, finished in beams:
            if finished:
                candidates.append((tokens, log_prob, True))
                continue

            length = torch.tensor([tokens.size(0)], device=device)
            logits, _, _ = model.decode(tokens.unsqueeze(0), length, encoder_out, encoder_pad_mask)
            next_logits = logits[0, -1, :] / max(temperature, 1e-6)

            if repeat_penalty != 1.0:
                for t in set(tokens.tolist()):
                    next_logits[t] /= repeat_penalty

            log_probs = F.log_softmax(next_logits, dim=-1)
            top_log_probs, top_indices = torch.topk(log_probs, beam_width)

            for lp, idx in zip(top_log_probs.tolist(), top_indices.tolist()):
                new_tokens = torch.cat([tokens, torch.tensor([idx], device=device)])
                candidates.append((new_tokens, log_prob + lp, idx == tokenizer.eos_id))

        candidates.sort(key=lambda c: c[1], reverse=True)
        beams = candidates[:beam_width]
        if all(finished for _, _, finished in beams):
            break

    best_tokens = beams[0][0]
    return _strip_special_tokens(best_tokens.unsqueeze(0), tokenizer)[0]


def _strip_special_tokens(tokens: torch.Tensor, tokenizer: H4Tokenizer) -> List[List[int]]:
    """Drops the leading SOS and everything from the first EOS onward."""
    results = []
    for seq in tokens.tolist():
        seq = seq[1:]  # drop SOS
        if tokenizer.eos_id in seq:
            seq = seq[: seq.index(tokenizer.eos_id)]
        results.append(seq)
    return results
