"""Configuration helpers for the baseline Gaussian trainers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REQUIRED_CONFIG_FIELDS = {
    "root": ["seed", "device", "data", "model", "training"],
    "data": ["dataset_file", "window", "standardize_beta"],
    "model": [
        "embedding_dim",
        "conv_channels",
        "conv_layers",
        "kernel_size",
        "dropout",
        "hidden_dim",
        "sigma_min",
        "sigma_max",
        "use_gene_id_embedding",
        "gene_hash_buckets",
        "gene_embedding_dim",
    ],
    "training": [
        "stage",
        "batch_size",
        "epochs",
        "learning_rate",
        "weight_decay",
        "selection_metric",
        "monitor_mode",
        "early_stopping_patience",
        "early_stopping_min_delta",
        "grad_clip_norm",
        "num_workers",
        "output_dir",
        "checkpoint_dir",
        "use_wandb",
        "wandb_project",
        "wandb_run_name",
    ],
}

SUPPORTED_CONFIDENCE_WEIGHTS = {None, "none", "neg_log_p", "inverse_variance"}
COMMON_TRAINING_DEFAULTS = {
    "lambda_effect": 1.0,
    "lambda_sigma": 1.0,
    "lambda_allele": 0.0,
    "lambda_direction": 1.0,
    "lambda_calibration": 0.0,
    "lambda_entropy": 0.0,
    "measurement_se_floor": 1e-4,
    "direction_margin": 0.0,
    "confidence_weight": "none",
    "max_confidence_weight": 1.0,
    "confidence_weight_alpha": 1.0,
    "monitor_mode": "min",
    "train_split": "train",
    "val_split": "val",
    "progress_interval": 50,
    "effect_only": True,
    "stage1_monitor_metric": "val/loss",
    "stage2_monitor_metric": "val/loss",
    "stage2_learning_rate": None,
    "stage1_checkpoint_path": None,
    "init_checkpoint": None,
}


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a mapping in config file: {path}")
    return config


def set_by_dot_path(config: dict[str, Any], dot_path: str, value: Any) -> dict[str, Any]:
    """Set a nested config value using a W&B-style dotted key."""
    current = config
    parts = dot_path.split(".")
    for key in parts[:-1]:
        if key not in current or not isinstance(current[key], dict):
            current[key] = {}
        current = current[key]
    current[parts[-1]] = value
    return config


def _missing_fields(config: dict[str, Any], section: str, required: list[str]) -> list[str]:
    source = config if section == "root" else config.get(section, {})
    return [f"{section}.{key}" if section != "root" else key for key in required if key not in source]


def apply_config_defaults(config: dict[str, Any]) -> dict[str, Any]:
    """Fill optional defaults for baseline training."""
    training = config.setdefault("training", {})
    for key, value in COMMON_TRAINING_DEFAULTS.items():
        training.setdefault(key, value)
    patience = training.get("early_stopping_patience")
    if patience is None or str(patience).lower() in {"", "none", "null"}:
        training["early_stopping_patience"] = -1
    else:
        training["early_stopping_patience"] = int(patience)
    return config


def validate_config(config: dict[str, Any]) -> None:
    """Validate the baseline trainer config before training."""
    apply_config_defaults(config)
    missing: list[str] = []
    for section, required in REQUIRED_CONFIG_FIELDS.items():
        missing.extend(_missing_fields(config, section, required))
    if missing:
        raise ValueError("Missing required config fields: " + ", ".join(sorted(missing)))

    model = config["model"]
    training = config["training"]
    if str(training["stage"]) not in {"direction", "effect", "allele"}:
        raise ValueError("Baseline Gaussian trainer supports training.stage in {'direction', 'effect', 'allele'}.")
    if training["confidence_weight"] not in SUPPORTED_CONFIDENCE_WEIGHTS:
        raise ValueError("training.confidence_weight must be one of: none, neg_log_p, inverse_variance.")
    if int(model["conv_layers"]) <= 0 or int(model["conv_channels"]) <= 0:
        raise ValueError("model.conv_layers and model.conv_channels must be positive.")
    if int(model["kernel_size"]) <= 0 or int(model["kernel_size"]) % 2 == 0:
        raise ValueError("model.kernel_size must be a positive odd integer.")
    if float(model["sigma_min"]) <= 0:
        raise ValueError("model.sigma_min must be positive.")
    if model["sigma_max"] is not None and float(model["sigma_max"]) <= float(model["sigma_min"]):
        raise ValueError("model.sigma_max must be greater than model.sigma_min when defined.")
    if int(model["gene_hash_buckets"]) <= 0:
        raise ValueError("model.gene_hash_buckets must be positive.")
    if int(model["gene_embedding_dim"]) <= 0:
        raise ValueError("model.gene_embedding_dim must be positive.")
    if int(training["batch_size"]) <= 0 or int(training["epochs"]) <= 0:
        raise ValueError("training.batch_size and training.epochs must be positive.")
    if float(training["learning_rate"]) <= 0 or float(training["weight_decay"]) < 0:
        raise ValueError("training.learning_rate must be positive and weight_decay non-negative.")
    if float(training.get("lambda_effect", 1.0)) < 0 or float(training.get("lambda_sigma", 1.0)) < 0:
        raise ValueError("training.lambda_effect and training.lambda_sigma must be non-negative.")
    if float(training.get("measurement_se_floor", 1e-4)) <= 0:
        raise ValueError("training.measurement_se_floor must be positive.")
    search = config.get("search", {})
    if search.get("enabled", False):
        for field in ["method", "metric", "parameters"]:
            if field not in search:
                raise ValueError(f"Missing required search.{field} field when search.enabled=true.")
