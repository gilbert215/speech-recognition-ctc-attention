"""Typed configuration objects loaded from YAML files."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


@dataclass
class TokenizerConfig:
    path: str = "tokenizer.json"
    sos_token: str = "<sos>"
    eos_token: str = "<eos>"
    pad_token: str = "<pad>"


@dataclass
class SpecAugConfig:
    apply_freq_mask: bool = True
    freq_mask_width_range: int = 5
    num_freq_mask: int = 2
    apply_time_mask: bool = True
    time_mask_width_range: int = 40
    num_time_mask: int = 2


@dataclass
class DataConfig:
    root: str = "data"
    train_partition: str = "train-clean-100"
    val_partition: str = "dev-clean"
    test_partition: str = "test-clean"
    subset: float = 1.0
    batch_size: int = 16
    num_workers: int = 2
    norm: str = "global_mvn"
    num_feats: int = 80
    specaug: bool = False
    specaug_conf: SpecAugConfig = field(default_factory=SpecAugConfig)


@dataclass
class ModelConfig:
    input_dim: int = 80
    d_model: int = 320
    num_encoder_layers: int = 6
    num_decoder_layers: int = 4
    num_encoder_heads: int = 4
    num_decoder_heads: int = 4
    d_ff_encoder: int = 1280
    d_ff_decoder: int = 1280
    skip_encoder_pe: bool = False
    skip_decoder_pe: bool = False
    dropout: float = 0.15
    weight_tying: bool = False
    max_len: int = 2000


@dataclass
class TrainingConfig:
    epochs: int = 50
    use_wandb: bool = False
    wandb_project: str = "speech-transformer-asr"
    wandb_entity: Optional[str] = None
    run_name: Optional[str] = None
    gradient_accumulation_steps: int = 1
    grad_clip: float = 2.0
    checkpoint_dir: str = "checkpoints"


@dataclass
class LossConfig:
    label_smoothing: float = 0.1
    ctc_weight: float = 0.3


@dataclass
class OptimizerConfig:
    name: str = "adamw"
    lr: float = 0.0005
    weight_decay: float = 0.000001
    betas: tuple = (0.9, 0.999)
    eps: float = 1e-8
    momentum: float = 0.9  # only used when name == "sgd"


@dataclass
class SchedulerConfig:
    """Holds the active scheduler's hyperparameters, flattened from whichever
    of ``cosine`` / ``cosine_warm`` / ``reduce_lr`` block matches ``name``."""

    name: str = "cosine"
    T_max: int = 50
    eta_min: float = 1e-7
    T_0: int = 10
    T_mult: int = 10
    factor: float = 0.1
    patience: int = 10
    min_lr: float = 1e-7
    warmup_enabled: bool = True
    warmup_epochs: int = 10
    warmup_start_factor: float = 0.1


@dataclass
class RecognitionConfig:
    beam_width: int = 1
    temperature: float = 1.0
    repeat_penalty: float = 1.0


@dataclass
class ExperimentConfig:
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    recognition: RecognitionConfig = field(default_factory=RecognitionConfig)


def _merge(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _fields(dc) -> Dict[str, Any]:
    return dict(dc.__dict__)


def _coerce_float(value: Any) -> Any:
    """Guards against PyYAML parsing bare ``1e-8``-style values as strings."""
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def _parse_optimizer(raw: Dict[str, Any], default: OptimizerConfig) -> OptimizerConfig:
    name = raw.get("name", default.name)
    sub = raw.get(name, {})
    return OptimizerConfig(
        name=name,
        lr=raw.get("lr", default.lr),
        weight_decay=raw.get("weight_decay", default.weight_decay),
        betas=tuple(sub.get("betas", default.betas)),
        eps=_coerce_float(sub.get("eps", default.eps)),
        momentum=sub.get("momentum", default.momentum),
    )


def _parse_scheduler(raw: Dict[str, Any], default: SchedulerConfig) -> SchedulerConfig:
    name = raw.get("name", default.name)
    sub = raw.get(name, {})
    warmup = raw.get("warmup", {})
    return SchedulerConfig(
        name=name,
        T_max=sub.get("T_max", default.T_max),
        eta_min=_coerce_float(sub.get("eta_min", default.eta_min)),
        T_0=sub.get("T_0", default.T_0),
        T_mult=sub.get("T_mult", default.T_mult),
        factor=sub.get("factor", default.factor),
        patience=sub.get("patience", default.patience),
        min_lr=_coerce_float(sub.get("min_lr", default.min_lr)),
        warmup_enabled=warmup.get("enabled", default.warmup_enabled),
        warmup_epochs=warmup.get("epochs", default.warmup_epochs),
        warmup_start_factor=warmup.get("start_factor", default.warmup_start_factor),
    )


def load_config(path: Optional[str] = None) -> ExperimentConfig:
    """Build an ExperimentConfig, optionally overriding defaults from a YAML file."""
    cfg = ExperimentConfig()
    if path is None:
        return cfg

    with open(Path(path), "r") as f:
        overrides = yaml.safe_load(f) or {}

    tokenizer_dict = _merge(_fields(cfg.tokenizer), overrides.get("tokenizer", {}))

    data_raw = _merge(_fields(cfg.data), overrides.get("data", {}))
    specaug_override = data_raw.pop("specaug_conf", {})
    if not isinstance(specaug_override, dict):
        specaug_override = _fields(specaug_override)
    specaug_conf = _merge(_fields(cfg.data.specaug_conf), specaug_override)

    model_dict = _merge(_fields(cfg.model), overrides.get("model", {}))
    training_dict = _merge(_fields(cfg.training), overrides.get("training", {}))
    loss_dict = _merge(_fields(cfg.loss), overrides.get("loss", {}))
    recognition_dict = _merge(_fields(cfg.recognition), overrides.get("recognition", {}))

    return ExperimentConfig(
        tokenizer=TokenizerConfig(**tokenizer_dict),
        data=DataConfig(**data_raw, specaug_conf=SpecAugConfig(**specaug_conf)),
        model=ModelConfig(**model_dict),
        training=TrainingConfig(**training_dict),
        loss=LossConfig(**loss_dict),
        optimizer=_parse_optimizer(overrides.get("optimizer", {}), cfg.optimizer),
        scheduler=_parse_scheduler(overrides.get("scheduler", {}), cfg.scheduler),
        recognition=RecognitionConfig(**recognition_dict),
    )
