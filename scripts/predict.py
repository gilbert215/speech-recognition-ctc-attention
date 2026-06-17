#!/usr/bin/env python
"""Run inference with a trained checkpoint and write a transcriptions CSV.

Example:
    python scripts/predict.py --checkpoint checkpoints/best_model.pth \
        --data-root /path/to/data --output predictions.csv
"""
from __future__ import annotations

import argparse
import os
import sys

from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from speech_transformer_asr.checkpoint import load_checkpoint
from speech_transformer_asr.config import load_config
from speech_transformer_asr.dataset import ASRDataset, ASRTestDataset
from speech_transformer_asr.engine import predict
from speech_transformer_asr.model import EncoderDecoderTransformer
from speech_transformer_asr.tokenizer import H4Tokenizer
from speech_transformer_asr.utils import get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True, help="Path to a saved model checkpoint (.pth).")
    parser.add_argument("--data-root", default=None, help="Override data.root from the config.")
    parser.add_argument("--tokenizer-path", default=None, help="Override tokenizer.path from the config.")
    parser.add_argument("--partition", default=None, help="Defaults to data.test_partition from the config.")
    parser.add_argument("--max-length", type=int, default=200, help="Max tokens to generate per utterance.")
    parser.add_argument("--output", default="predictions.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.data_root:
        cfg.data.root = args.data_root
    if args.tokenizer_path:
        cfg.tokenizer.path = args.tokenizer_path
    partition = args.partition or cfg.data.test_partition

    device = get_device()
    tokenizer = H4Tokenizer(
        cfg.tokenizer.path, cfg.tokenizer.sos_token, cfg.tokenizer.eos_token, cfg.tokenizer.pad_token
    )

    # global_mvn normalization needs train-set statistics; recompute them
    # from the training partition rather than persisting them separately.
    global_stats = None
    if cfg.data.norm == "global_mvn":
        train_data = ASRDataset(
            root=cfg.data.root, partition=cfg.data.train_partition, tokenizer=tokenizer,
            is_train_partition=True, norm="global_mvn",
        )
        global_stats = (train_data.global_mean, train_data.global_std)

    test_data = ASRTestDataset(root=cfg.data.root, partition=partition, norm=cfg.data.norm, global_stats=global_stats)
    test_loader = DataLoader(
        test_data, batch_size=cfg.data.batch_size, shuffle=False, collate_fn=test_data.collate_fn
    )

    model = EncoderDecoderTransformer(
        input_dim=cfg.model.input_dim,
        num_classes=tokenizer.vocab_size,
        max_len=cfg.model.max_len,
        d_model=cfg.model.d_model,
        num_encoder_layers=cfg.model.num_encoder_layers,
        num_decoder_layers=cfg.model.num_decoder_layers,
        num_encoder_heads=cfg.model.num_encoder_heads,
        num_decoder_heads=cfg.model.num_decoder_heads,
        d_ff_encoder=cfg.model.d_ff_encoder,
        d_ff_decoder=cfg.model.d_ff_decoder,
        skip_encoder_pe=cfg.model.skip_encoder_pe,
        skip_decoder_pe=cfg.model.skip_decoder_pe,
        dropout=cfg.model.dropout,
        weight_tying=cfg.model.weight_tying,
    ).to(device)

    checkpoint = load_checkpoint(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', '?')} (cer={checkpoint.get('cer', float('nan')):.2f}%)")

    transcriptions = predict(
        model, test_loader, tokenizer, device, args.max_length, beam_width=cfg.recognition.beam_width
    )

    with open(args.output, "w") as f:
        f.write("index,transcription\n")
        for i, text in enumerate(transcriptions):
            f.write(f'{i},"{text}"\n')
    print(f"Wrote {len(transcriptions)} transcriptions to {args.output}")


if __name__ == "__main__":
    main()
