"""Training and evaluation loops for the hybrid CTC/attention ASR model.

The training objective is a weighted sum of an attention-decoder
cross-entropy loss (teacher-forced, label-smoothed) and a CTC loss computed
directly on the encoder output — see the module docstring in ``model.py``
for why both are used together. Evaluation additionally decodes each batch
(greedy by default) and reports Character Error Rate (CER), which is the
metric this assignment was scored on.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .decoding import beam_search_decode, greedy_decode
from .tokenizer import H4Tokenizer

try:
    import Levenshtein

    def _edit_distance(a: str, b: str) -> int:
        return Levenshtein.distance(a, b)
except ImportError:  # pragma: no cover

    def _edit_distance(a: str, b: str) -> int:
        if len(a) < len(b):
            a, b = b, a
        previous_row = list(range(len(b) + 1))
        for i, ca in enumerate(a, start=1):
            current_row = [i]
            for j, cb in enumerate(b, start=1):
                cost = 0 if ca == cb else 1
                current_row.append(min(previous_row[j] + 1, current_row[j - 1] + 1, previous_row[j - 1] + cost))
            previous_row = current_row
        return previous_row[-1]


def compute_losses(
    model: torch.nn.Module,
    feats: torch.Tensor,
    shifted: torch.Tensor,
    golden: torch.Tensor,
    feat_lengths: torch.Tensor,
    text_lengths: torch.Tensor,
    pad_id: int,
    blank_id: int,
    label_smoothing: float,
    ctc_weight: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (total_loss, attention_ce_loss, ctc_loss).

    ``shifted``/``golden`` both have length ``text_lengths + 1`` (SOS-prefixed
    / EOS-suffixed); CTC uses the raw, un-prefixed token ids (``golden``
    without its trailing EOS) and the raw ``text_lengths``.
    """
    decoder_target_lengths = text_lengths + 1
    seq_logits, ctc_logits, encoder_lengths, _ = model(feats, shifted, feat_lengths, decoder_target_lengths)

    ce_loss = F.cross_entropy(
        seq_logits.reshape(-1, seq_logits.size(-1)), golden.reshape(-1),
        ignore_index=pad_id, label_smoothing=label_smoothing,
    )

    log_probs = F.log_softmax(ctc_logits, dim=-1).transpose(0, 1)  # [time, batch, classes]
    ctc_targets = golden[:, :-1]  # raw token ids, no SOS/EOS, still padded
    ctc_loss = F.ctc_loss(
        log_probs, ctc_targets, encoder_lengths, text_lengths, blank=blank_id, zero_infinity=True
    )

    total_loss = (1 - ctc_weight) * ce_loss + ctc_weight * ctc_loss
    return total_loss, ce_loss, ctc_loss


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    tokenizer: H4Tokenizer,
    device: str,
    label_smoothing: float,
    ctc_weight: float,
    grad_clip: float = 2.0,
) -> float:
    model.train()
    total_loss = 0.0
    progress = tqdm(dataloader, desc="train", leave=False)

    for feats, shifted, golden, feat_lengths, text_lengths in progress:
        feats, shifted, golden = feats.to(device), shifted.to(device), golden.to(device)
        feat_lengths, text_lengths = feat_lengths.to(device), text_lengths.to(device)

        optimizer.zero_grad()
        loss, ce_loss, ctc_loss = compute_losses(
            model, feats, shifted, golden, feat_lengths, text_lengths,
            tokenizer.pad_id, tokenizer.blank_id, label_smoothing, ctc_weight,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item()
        progress.set_postfix(loss=f"{total_loss / (progress.n + 1):.4f}", ce=f"{ce_loss.item():.4f}", ctc=f"{ctc_loss.item():.4f}")

    return total_loss / len(dataloader)


@torch.inference_mode()
def evaluate(
    model: torch.nn.Module,
    dataloader: DataLoader,
    tokenizer: H4Tokenizer,
    device: str,
    label_smoothing: float,
    ctc_weight: float,
    max_length: int,
    beam_width: int = 1,
) -> Tuple[float, float]:
    """Returns (average joint loss, character error rate as a percentage)."""
    model.eval()
    total_loss = 0.0
    total_edits = 0
    total_chars = 0
    progress = tqdm(dataloader, desc="val", leave=False)

    for feats, shifted, golden, feat_lengths, text_lengths in progress:
        feats, shifted, golden = feats.to(device), shifted.to(device), golden.to(device)
        feat_lengths, text_lengths = feat_lengths.to(device), text_lengths.to(device)

        loss, _, _ = compute_losses(
            model, feats, shifted, golden, feat_lengths, text_lengths,
            tokenizer.pad_id, tokenizer.blank_id, label_smoothing, ctc_weight,
        )
        total_loss += loss.item()

        encoder_out, _, encoder_pad_mask, _ = model.encode(feats, feat_lengths)
        if beam_width <= 1:
            predictions = greedy_decode(model, encoder_out, encoder_pad_mask, tokenizer, max_length)
        else:
            predictions = beam_search_decode(model, encoder_out, encoder_pad_mask, tokenizer, max_length, beam_width)

        for i, pred_ids in enumerate(predictions):
            ref_ids = golden[i, : text_lengths[i].item()].cpu().tolist()
            pred_text = tokenizer.decode(pred_ids)
            ref_text = tokenizer.decode(ref_ids)
            total_edits += _edit_distance(pred_text, ref_text)
            total_chars += max(len(ref_text), 1)

        progress.set_postfix(loss=f"{total_loss / (progress.n + 1):.4f}")

    cer = 100.0 * total_edits / total_chars
    return total_loss / len(dataloader), cer


@torch.inference_mode()
def predict(
    model: torch.nn.Module,
    dataloader: DataLoader,
    tokenizer: H4Tokenizer,
    device: str,
    max_length: int,
    beam_width: int = 1,
) -> List[str]:
    """Run inference on an unlabeled dataset and return one transcription per utterance."""
    model.eval()
    transcriptions: List[str] = []

    for feats, feat_lengths in tqdm(dataloader, desc="predict"):
        feats, feat_lengths = feats.to(device), feat_lengths.to(device)
        encoder_out, _, encoder_pad_mask, _ = model.encode(feats, feat_lengths)

        if beam_width <= 1:
            predictions = greedy_decode(model, encoder_out, encoder_pad_mask, tokenizer, max_length)
        else:
            predictions = beam_search_decode(model, encoder_out, encoder_pad_mask, tokenizer, max_length, beam_width)

        transcriptions.extend(tokenizer.decode(ids) for ids in predictions)

    return transcriptions
