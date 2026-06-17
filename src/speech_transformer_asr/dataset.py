"""Feature/transcript dataset for the encoder-decoder ASR model.

Each utterance is a variable-length feature array (``.npy``, shape
``(T, num_feats)`` — e.g. log-mel filterbank or MFCC frames) paired with a
plain-text transcript file. Batches return SOS-prefixed decoder inputs and
EOS-suffixed targets alongside true (pre-padding) lengths for both features
and transcripts, matching what the model and CTC/cross-entropy losses need.

Note: the original assignment's data-loading code (``hw4lib.data.ASRDataset``)
wasn't included in the uploaded files, so this directory layout and the
``global_mvn`` / ``cepstral`` normalization choices are a reasonable,
explicitly-documented reconstruction rather than a copy of the original.
"""
from __future__ import annotations

import glob
import os
from typing import List, Optional, Tuple

import numpy as np
import torch
import torchaudio.transforms as T
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from .tokenizer import H4Tokenizer


class ASRDataset(Dataset):
    def __init__(
        self,
        root: str,
        partition: str,
        tokenizer: H4Tokenizer,
        is_train_partition: bool,
        subset: float = 1.0,
        norm: str = "global_mvn",
        global_stats: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        specaug: bool = False,
        freq_mask_width_range: int = 5,
        num_freq_mask: int = 2,
        time_mask_width_range: int = 40,
        num_time_mask: int = 2,
    ):
        self.tokenizer = tokenizer
        self.is_train_partition = is_train_partition
        self.norm = norm
        self.specaug = specaug and is_train_partition

        feats_dir = os.path.join(root, partition, "feats")
        text_dir = os.path.join(root, partition, "text")

        feat_files = sorted(glob.glob(os.path.join(feats_dir, "*.npy")))
        text_files = sorted(glob.glob(os.path.join(text_dir, "*.txt")))
        if len(feat_files) != len(text_files):
            raise ValueError(
                f"Mismatched feature ({len(feat_files)}) and text ({len(text_files)}) "
                f"counts in partition '{partition}'."
            )

        subset_size = int(subset * len(feat_files))
        feat_files = feat_files[:subset_size]
        text_files = text_files[:subset_size]

        self.feats: List[np.ndarray] = []
        self.shifted: List[List[int]] = []
        self.golden: List[List[int]] = []
        self.text_lengths: List[int] = []

        self.feat_max_len = 0
        self.text_max_len = 0

        for feat_file, text_file in tqdm(zip(feat_files, text_files), total=len(feat_files), desc=f"Loading {partition}"):
            feat = np.load(feat_file).astype(np.float32)
            self.feats.append(feat)
            self.feat_max_len = max(self.feat_max_len, len(feat))

            with open(text_file, "r") as f:
                text = f.read().strip()
            shifted, golden, length = tokenizer.encode_for_training(text)
            self.shifted.append(shifted)
            self.golden.append(golden)
            self.text_lengths.append(length)
            self.text_max_len = max(self.text_max_len, len(shifted))

        if norm == "global_mvn":
            if global_stats is not None:
                self.global_mean, self.global_std = global_stats
            elif is_train_partition:
                self.global_mean, self.global_std = self._compute_global_stats()
            else:
                raise ValueError("global_stats must be provided for non-training partitions when norm='global_mvn'.")
            self._apply_global_mvn()
        elif norm == "cepstral":
            self._apply_cepstral_norm()
        elif norm != "none":
            raise ValueError(f"Unknown norm '{norm}'.")

        if self.specaug:
            self.freq_masking = [T.FrequencyMasking(freq_mask_width_range) for _ in range(num_freq_mask)]
            self.time_masking = [T.TimeMasking(time_mask_width_range) for _ in range(num_time_mask)]

    def _compute_global_stats(self) -> Tuple[np.ndarray, np.ndarray]:
        all_frames = np.concatenate(self.feats, axis=0)
        return all_frames.mean(axis=0, keepdims=True), all_frames.std(axis=0, keepdims=True) + 1e-8

    def _apply_global_mvn(self) -> None:
        self.feats = [(f - self.global_mean) / self.global_std for f in self.feats]

    def _apply_cepstral_norm(self) -> None:
        self.feats = [(f - f.mean(axis=0, keepdims=True)) / (f.std(axis=0, keepdims=True) + 1e-8) for f in self.feats]

    def __len__(self) -> int:
        return len(self.feats)

    def __getitem__(self, index: int):
        feat = torch.tensor(self.feats[index], dtype=torch.float32)
        shifted = torch.tensor(self.shifted[index], dtype=torch.long)
        golden = torch.tensor(self.golden[index], dtype=torch.long)
        return feat, shifted, golden, self.text_lengths[index]

    def collate_fn(self, batch):
        feats, shifted, golden, text_lengths = zip(*batch)

        feat_lengths = torch.tensor([len(f) for f in feats])
        padded_feats = pad_sequence(feats, batch_first=True, padding_value=0.0)

        if self.specaug:
            padded_feats = padded_feats.permute(0, 2, 1)  # [batch, freq, time]
            for mask in self.freq_masking:
                padded_feats = mask(padded_feats)
            for mask in self.time_masking:
                padded_feats = mask(padded_feats)
            padded_feats = padded_feats.permute(0, 2, 1)

        padded_shifted = pad_sequence(shifted, batch_first=True, padding_value=self.tokenizer.pad_id)
        padded_golden = pad_sequence(golden, batch_first=True, padding_value=self.tokenizer.pad_id)
        text_lengths = torch.tensor(text_lengths)

        return padded_feats, padded_shifted, padded_golden, feat_lengths, text_lengths


class ASRTestDataset(Dataset):
    """Unlabeled feature dataset for inference."""

    def __init__(self, root: str, partition: str, norm: str, global_stats: Tuple[np.ndarray, np.ndarray], subset: float = 1.0):
        feats_dir = os.path.join(root, partition, "feats")
        feat_files = sorted(glob.glob(os.path.join(feats_dir, "*.npy")))
        subset_size = int(subset * len(feat_files))
        feat_files = feat_files[:subset_size]

        self.feats = [np.load(f).astype(np.float32) for f in tqdm(feat_files, desc=f"Loading {partition}")]

        if norm == "global_mvn":
            mean, std = global_stats
            self.feats = [(f - mean) / std for f in self.feats]
        elif norm == "cepstral":
            self.feats = [(f - f.mean(axis=0, keepdims=True)) / (f.std(axis=0, keepdims=True) + 1e-8) for f in self.feats]

    def __len__(self) -> int:
        return len(self.feats)

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.tensor(self.feats[index], dtype=torch.float32)

    def collate_fn(self, batch):
        lengths = torch.tensor([len(f) for f in batch])
        padded = pad_sequence(batch, batch_first=True, padding_value=0.0)
        return padded, lengths
