"""Optimizer and learning-rate-scheduler factories matching the YAML config."""
from __future__ import annotations

from typing import Optional

import torch

from .config import OptimizerConfig, SchedulerConfig


def create_optimizer(model: torch.nn.Module, cfg: OptimizerConfig) -> torch.optim.Optimizer:
    params = model.parameters()
    if cfg.name == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=cfg.betas, eps=cfg.eps)
    if cfg.name == "adam":
        return torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=cfg.betas, eps=cfg.eps)
    if cfg.name == "sgd":
        return torch.optim.SGD(params, lr=cfg.lr, weight_decay=cfg.weight_decay, momentum=cfg.momentum)
    raise ValueError(f"Unknown optimizer '{cfg.name}'.")


def _build_base_scheduler(optimizer: torch.optim.Optimizer, cfg: SchedulerConfig):
    if cfg.name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.T_max, eta_min=cfg.eta_min)
    if cfg.name == "cosine_warm":
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=cfg.T_0, T_mult=cfg.T_mult, eta_min=cfg.eta_min
        )
    if cfg.name == "reduce_lr":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=cfg.factor, patience=cfg.patience, min_lr=cfg.min_lr
        )
    raise ValueError(f"Unknown scheduler '{cfg.name}'.")


def create_scheduler(optimizer: torch.optim.Optimizer, cfg: SchedulerConfig):
    """Builds the configured scheduler, optionally preceded by a linear/exponential warmup phase.

    Returns a ``torch.optim.lr_scheduler.SequentialLR`` when warmup is enabled
    (warmup runs for ``cfg.warmup_epochs`` epochs, then the base scheduler
    takes over), or just the base scheduler otherwise. ``ReduceLROnPlateau``
    can't be composed with ``SequentialLR`` (it isn't a standard epoch-driven
    scheduler), so warmup is skipped for that case.
    """
    base_scheduler = _build_base_scheduler(optimizer, cfg)

    if not cfg.warmup_enabled or cfg.name == "reduce_lr":
        return base_scheduler

    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=cfg.warmup_start_factor, total_iters=cfg.warmup_epochs
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_scheduler, base_scheduler], milestones=[cfg.warmup_epochs]
    )
