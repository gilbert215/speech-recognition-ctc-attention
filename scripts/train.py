#!/usr/bin/env python
"""Train the hybrid CTC/attention speech transformer.

Example:
    python scripts/train.py --config configs/default.yaml --data-root /path/to/data
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from speech_transformer_asr.checkpoint import save_checkpoint
from speech_transformer_asr.config import load_config
from speech_transformer_asr.dataset import ASRDataset
from speech_transformer_asr.engine import evaluate, train_one_epoch
from speech_transformer_asr.model import EncoderDecoderTransformer
from speech_transformer_asr.optim import create_optimizer, create_scheduler
from speech_transformer_asr.tokenizer import H4Tokenizer
from speech_transformer_asr.utils import get_device, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data-root", default=None, help="Override data.root from the config.")
    parser.add_argument("--tokenizer-path", default=None, help="Override tokenizer.path from the config.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training.epochs from the config.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def maybe_init_wandb(cfg):
    """Initialize a Weights & Biases run if explicitly enabled and configured.

    Requires the WANDB_API_KEY environment variable; credentials are never
    read from the config file or committed to source control.
    """
    if not cfg.training.use_wandb:
        return None
    if "WANDB_API_KEY" not in os.environ:
        print("training.use_wandb is true but WANDB_API_KEY is not set; skipping W&B logging.")
        return None

    import wandb

    return wandb.init(project=cfg.training.wandb_project, entity=cfg.training.wandb_entity, name=cfg.training.run_name)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.data_root:
        cfg.data.root = args.data_root
    if args.tokenizer_path:
        cfg.tokenizer.path = args.tokenizer_path
    if args.epochs:
        cfg.training.epochs = args.epochs

    set_seed(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    tokenizer = H4Tokenizer(
        cfg.tokenizer.path, cfg.tokenizer.sos_token, cfg.tokenizer.eos_token, cfg.tokenizer.pad_token
    )

    train_data = ASRDataset(
        root=cfg.data.root, partition=cfg.data.train_partition, tokenizer=tokenizer, is_train_partition=True,
        subset=cfg.data.subset, norm=cfg.data.norm, specaug=cfg.data.specaug,
        freq_mask_width_range=cfg.data.specaug_conf.freq_mask_width_range,
        num_freq_mask=cfg.data.specaug_conf.num_freq_mask,
        time_mask_width_range=cfg.data.specaug_conf.time_mask_width_range,
        num_time_mask=cfg.data.specaug_conf.num_time_mask,
    )
    global_stats = (train_data.global_mean, train_data.global_std) if cfg.data.norm == "global_mvn" else None
    val_data = ASRDataset(
        root=cfg.data.root, partition=cfg.data.val_partition, tokenizer=tokenizer, is_train_partition=False,
        norm=cfg.data.norm, global_stats=global_stats,
    )

    train_loader = DataLoader(
        train_data, batch_size=cfg.data.batch_size, shuffle=True,
        num_workers=cfg.data.num_workers, pin_memory=(device == "cuda"), collate_fn=train_data.collate_fn,
    )
    val_loader = DataLoader(
        val_data, batch_size=cfg.data.batch_size, shuffle=False,
        num_workers=cfg.data.num_workers, pin_memory=(device == "cuda"), collate_fn=val_data.collate_fn,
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
    print(f"Model parameters: {model.num_parameters():,}")

    optimizer = create_optimizer(model, cfg.optimizer)
    scheduler = create_scheduler(optimizer, cfg.scheduler)
    run = maybe_init_wandb(cfg)

    best_cer = float("inf")
    checkpoint_dir = cfg.training.checkpoint_dir
    best_checkpoint_path = os.path.join(checkpoint_dir, "best_model.pth")
    max_decode_length = max(val_data.text_max_len, 50)

    for epoch in range(cfg.training.epochs):
        lr = optimizer.param_groups[0]["lr"]
        train_loss = train_one_epoch(
            model, train_loader, optimizer, tokenizer, device,
            cfg.loss.label_smoothing, cfg.loss.ctc_weight, cfg.training.grad_clip,
        )
        val_loss, val_cer = evaluate(
            model, val_loader, tokenizer, device, cfg.loss.label_smoothing, cfg.loss.ctc_weight,
            max_decode_length, beam_width=cfg.recognition.beam_width,
        )

        if cfg.scheduler.name == "reduce_lr":
            scheduler.step(val_loss)
        else:
            scheduler.step()

        print(
            f"epoch {epoch + 1}/{cfg.training.epochs} | lr {lr:.6f} | "
            f"train_loss {train_loss:.4f} | val_loss {val_loss:.4f} val_cer {val_cer:.2f}%"
        )
        if run is not None:
            run.log({"epoch": epoch + 1, "lr": lr, "train_loss": train_loss, "val_loss": val_loss, "val_cer": val_cer})

        save_checkpoint(os.path.join(checkpoint_dir, "last.pth"), model, optimizer, scheduler, epoch + 1, val_cer)

        if val_cer <= best_cer:
            best_cer = val_cer
            save_checkpoint(best_checkpoint_path, model, optimizer, scheduler, epoch + 1, val_cer)
            print(f"  saved new best checkpoint (val_cer={val_cer:.2f}%) -> {best_checkpoint_path}")

    print(f"Training complete. Best validation CER: {best_cer:.2f}%")
    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
