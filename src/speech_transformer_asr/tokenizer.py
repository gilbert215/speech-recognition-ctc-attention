"""A thin, ASR-flavored wrapper around a HuggingFace ``tokenizers`` BPE tokenizer.

The original assignment loaded one of several pretrained tokenizer JSON
files (``tokenizer_char.json`` / ``tokenizer_1000.json`` / etc.) by token
count; that tokenizer source wasn't included in the uploaded files, so this
wraps the standard ``tokenizers`` library directly. Any tokenizer trained
with that library (including ones with different special tokens) will work
as long as it defines the three special tokens below.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer


class H4Tokenizer:
    def __init__(
        self,
        tokenizer_path: str,
        sos_token: str = "<sos>",
        eos_token: str = "<eos>",
        pad_token: str = "<pad>",
    ):
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.sos_token = sos_token
        self.eos_token = eos_token
        self.pad_token = pad_token

        self.sos_id = self._require_token_id(sos_token)
        self.eos_id = self._require_token_id(eos_token)
        self.pad_id = self._require_token_id(pad_token)
        # CTC needs a blank class; reusing <pad> is a common, simple choice
        # since pad never appears at a valid (non-padding) position.
        self.blank_id = self.pad_id

    def _require_token_id(self, token: str) -> int:
        token_id = self.tokenizer.token_to_id(token)
        if token_id is None:
            raise ValueError(f"Special token '{token}' not found in tokenizer vocabulary.")
        return token_id

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    def encode(self, text: str) -> List[int]:
        return self.tokenizer.encode(text).ids

    def decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=True)

    def encode_for_training(self, text: str) -> "tuple[List[int], List[int], int]":
        """Returns (shifted_input_ids, golden_target_ids, length).

        ``shifted`` is SOS-prefixed (decoder input for teacher forcing);
        ``golden`` is EOS-suffixed (cross-entropy target). Both have the
        same length. ``length`` is the raw token count, excluding SOS/EOS,
        which is what CTC loss expects as the target length.
        """
        ids = self.encode(text)
        shifted = [self.sos_id] + ids
        golden = ids + [self.eos_id]
        return shifted, golden, len(ids)


def train_toy_tokenizer(texts: Sequence[str], vocab_size: int, output_path: str,
                         sos_token: str = "<sos>", eos_token: str = "<eos>", pad_token: str = "<pad>") -> None:
    """Trains a small BPE tokenizer and saves it to ``output_path``.

    Intended for tests/examples — for real training data, train a tokenizer
    on your full transcript corpus instead.
    """
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    trainer = BpeTrainer(vocab_size=vocab_size, special_tokens=[pad_token, sos_token, eos_token, "<unk>"])
    tokenizer.train_from_iterator(texts, trainer=trainer)
    tokenizer.save(output_path)
