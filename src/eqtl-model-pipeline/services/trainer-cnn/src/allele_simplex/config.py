"""Configuration loading utilities.

The project intentionally uses a small YAML configuration instead of a larger framework.
This keeps notebook, CLI, and sweep usage aligned while preserving reproducibility.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REQUIRED_CONFIG_FIELDS = {
    "root": ["seed", "device", "data", "model", "training"],
    "data": [
        "raw_dir",
        "processed_dir",
        "eqtl_url",
        "eqtl_archive_url",
        "reference_url",
        "eqtl_file",
        "reference_fasta_gz",
        "reference_fasta",
        "dataset_file",
        "window",
        "max_rows",
        "drop_ambiguous",
        "standardize_beta",
    ],
    "model": [
        "embedding_dim",
        "conv_channels",
        "conv_layers",
        "kernel_size",
        "dropout",
        "hidden_dim",
        "use_tss_distance",
        "use_maf",
        "use_effect_head",
        "use_uncertainty_head",
        "mixture_components",
        "allele_distribution_temperature",
        "allele_distribution_delta",
        "sigma_min",
        "sigma_max",
    ],
    "training": [
        "stage",
        "batch_size",
        "epochs",
        "weight_decay",
        "confidence_weight",
        "max_confidence_weight",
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

SUPPORTED_STAGES = {"direction", "allele", "effect"}
SUPPORTED_CONFIDENCE_WEIGHTS = {None, "none", "neg_log_p", "inverse_variance"}
COMMON_MODEL_DEFAULTS = {
    "use_gene_id_embedding": False,
    "gene_hash_buckets": 8192,
    "gene_embedding_dim": 32,
}
COMMON_TRAINING_DEFAULTS = {
    "lambda_allele": 0.0,
    "lambda_effect": 1.0,
    "lambda_direction": 1.0,
    "lambda_calibration": 0.1,
    "lambda_entropy": 0.01,
    "lambda_sigma": 0.0,
    "effect_loss": "mixture_nll",
    "direction_margin": 0.0,
    "measurement_se_floor": 1e-4,
    "focal_gamma": 0.0,
    "focal_alpha": None,
    "confidence_weight_alpha": 1.0,
    "monitor_mode": "min",
    "train_split": "train",
    "val_split": "val",
    "progress_interval": 50,
}
ALLELE_STAGE_DEFAULTS = {
    "allele_warmup_epochs": 0,
    "selection_beta_weight": 1.0,
    "selection_allele_weight": 0.0,
    "freeze_encoder_stage2": False,
    "freeze_direction_head_stage2": False,
    "stage2_learning_rate": None,
    "init_checkpoint": None,
    "stage1_checkpoint_path": None,
}


def load_config(path: str | Path = "configs/stage1_effect.yaml") -> dict[str, Any]:
    """Load a YAML config file and return a mutable dictionary."""
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a mapping in config file: {path}")
    return config


def deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `updates` into `base` and return `base`.

    This is used by Weights & Biases sweeps, where hyperparameters arrive as a flat
    dictionary or a nested config object.
    """
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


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
    """Fill optional training defaults without cluttering every YAML file."""
    model = config.setdefault("model", {})
    for key, value in COMMON_MODEL_DEFAULTS.items():
        model.setdefault(key, value)
    training = config.setdefault("training", {})
    for key, value in COMMON_TRAINING_DEFAULTS.items():
        training.setdefault(key, value)
    stage = str(training.get("stage", ""))
    training.setdefault("effect_only", stage == "direction")
    if stage == "direction":
        training.setdefault("stage1_monitor_metric", training.get("selection_metric", "val/loss_direction"))
        training.setdefault("selection_metric", "val/loss_direction")
    elif stage == "allele":
        for key, value in ALLELE_STAGE_DEFAULTS.items():
            training.setdefault(key, value)
        training.setdefault("stage2_monitor_metric", training.get("selection_metric", "val/selection_score"))
        training.setdefault("selection_metric", "val/selection_score")
    elif stage == "effect":
        for key, value in ALLELE_STAGE_DEFAULTS.items():
            training.setdefault(key, value)
        training.setdefault("stage3_monitor_metric", training.get("selection_metric", "val/loss"))
    patience = training.get("early_stopping_patience")
    if patience is None or str(patience).lower() in {"", "none", "null"}:
        training["early_stopping_patience"] = -1
    else:
        training["early_stopping_patience"] = int(patience)
    return config


def validate_config(config: dict[str, Any]) -> None:
    """Validate required fields and cross-field constraints before running training."""
    apply_config_defaults(config)
    missing: list[str] = []
    for section, required in REQUIRED_CONFIG_FIELDS.items():
        missing.extend(_missing_fields(config, section, required))
    if missing:
        raise ValueError("Missing required config fields: " + ", ".join(sorted(missing)))

    data = config["data"]
    model = config["model"]
    training = config["training"]
    stage = str(training["stage"])
    if stage not in SUPPORTED_STAGES:
        raise ValueError(f"Unsupported training.stage={stage!r}. Expected one of {sorted(SUPPORTED_STAGES)}.")
    if bool(training["effect_only"]) != (stage == "direction"):
        raise ValueError("training.effect_only must be true only when training.stage is 'direction'.")
    if stage == "direction" and "lambda_allele" in training and float(training["lambda_allele"]) != 0.0:
        raise ValueError("training.lambda_allele must be 0.0 for stage='direction'.")
    if training["confidence_weight"] not in SUPPORTED_CONFIDENCE_WEIGHTS:
        raise ValueError("training.confidence_weight must be one of: none, neg_log_p, inverse_variance.")
    if training["confidence_weight"] == "neg_log_p":
        max_confidence_weight = training.get("max_confidence_weight")
        if max_confidence_weight is not None and float(max_confidence_weight) <= 0:
            raise ValueError(
                "training.max_confidence_weight must be positive when confidence_weight='neg_log_p'. "
                "Use confidence_weight='none' to disable confidence weighting."
            )
    if training["monitor_mode"] not in {"min", "max"}:
        raise ValueError("training.monitor_mode must be either 'min' or 'max'.")
    if training["effect_loss"] not in {"mixture_nll", "huber", "weighted_mse", "se_scaled_mse"}:
        raise ValueError("training.effect_loss must be one of: mixture_nll, huber, weighted_mse, se_scaled_mse.")

    if data.get("split_strategy", "chromosome") == "chromosome":
        chromosome_sets = {
            "train_chromosomes": set(data.get("train_chromosomes", [])),
            "val_chromosomes": set(data.get("val_chromosomes", [])),
            "test_chromosomes": set(data.get("test_chromosomes", [])),
        }
        missing_chromosome_splits = [key for key, values in chromosome_sets.items() if not values]
        if missing_chromosome_splits:
            raise ValueError("Chromosome split requires: " + ", ".join(missing_chromosome_splits))
        overlaps = []
        names = list(chromosome_sets)
        for index, left in enumerate(names):
            for right in names[index + 1 :]:
                overlap = chromosome_sets[left] & chromosome_sets[right]
                if overlap:
                    overlaps.append(f"{left}/{right}: {sorted(overlap)}")
        if overlaps:
            raise ValueError("Chromosome splits must not overlap: " + "; ".join(overlaps))

    if int(data["window"]) <= 0:
        raise ValueError("data.window must be positive.")
    if int(model["conv_layers"]) <= 0 or int(model["conv_channels"]) <= 0:
        raise ValueError("model.conv_layers and model.conv_channels must be positive.")
    if int(model["kernel_size"]) <= 0 or int(model["kernel_size"]) % 2 == 0:
        raise ValueError("model.kernel_size must be a positive odd integer.")
    if int(model.get("mixture_components", 3)) <= 0:
        raise ValueError("model.mixture_components must be positive.")
    if float(model["allele_distribution_temperature"]) <= 0:
        raise ValueError("model.allele_distribution_temperature must be positive.")
    if float(model["allele_distribution_delta"]) <= 0:
        raise ValueError("model.allele_distribution_delta must be positive.")
    if float(model["sigma_min"]) <= 0:
        raise ValueError("model.sigma_min must be positive.")
    if model["sigma_max"] is not None and float(model["sigma_max"]) <= float(model["sigma_min"]):
        raise ValueError("model.sigma_max must be greater than model.sigma_min when defined.")
    if int(model.get("gene_hash_buckets", 8192)) <= 0:
        raise ValueError("model.gene_hash_buckets must be positive.")
    if int(model.get("gene_embedding_dim", 32)) <= 0:
        raise ValueError("model.gene_embedding_dim must be positive.")
    if int(training["batch_size"]) <= 0 or int(training["epochs"]) <= 0:
        raise ValueError("training.batch_size and training.epochs must be positive.")
    if int(training.get("progress_interval", 50)) <= 0:
        raise ValueError("training.progress_interval must be positive.")
    if float(training.get("measurement_se_floor", 1e-4)) < 0:
        raise ValueError("training.measurement_se_floor must be non-negative.")
    if float(training.get("confidence_weight_alpha", 1.0)) < 0:
        raise ValueError("training.confidence_weight_alpha must be non-negative.")
    for key in ["lambda_effect", "lambda_direction", "lambda_calibration", "lambda_entropy"]:
        if float(training.get(key, 0.0)) < 0:
            raise ValueError(f"training.{key} must be non-negative.")
    if stage == "direction" and "learning_rate" not in training:
        raise ValueError("training.learning_rate is required for stage='direction'.")
    if stage == "allele" and not (
        "learning_rate" in training or "stage2_learning_rate" in training
    ):
        raise ValueError("training.stage2_learning_rate or training.learning_rate is required for stage='allele'.")
    if stage == "effect" and "learning_rate" not in training:
        raise ValueError("training.learning_rate is required for stage='effect'.")

    search = config.get("search", {})
    if search.get("enabled", False):
        for field in ["method", "metric", "parameters"]:
            if field not in search:
                raise ValueError(f"Missing required search.{field} field when search.enabled=true.")
        metric = search["metric"]
        if "name" not in metric or "goal" not in metric:
            raise ValueError("search.metric must define name and goal.")
        if metric["goal"] not in {"minimize", "maximize"}:
            raise ValueError("search.metric.goal must be 'minimize' or 'maximize'.")
        for name, spec in search["parameters"].items():
            if not isinstance(spec, dict):
                raise ValueError(f"search.parameters.{name} must be a mapping.")
            has_values = "values" in spec
            has_range = "min" in spec and "max" in spec
            if not has_values and not has_range:
                raise ValueError(f"search.parameters.{name} must define either values or min/max.")


def resolve_project_paths(config: dict[str, Any], project_root: str | Path) -> dict[str, Any]:
    """Resolve configured project-local paths against `project_root`.

    Notebooks can run with either the repository root or `notebooks/` as the current
    working directory. Converting path-like config values to absolute paths avoids
    subtle file-not-found errors in download, preprocessing, training, and evaluation.
    """
    root = Path(project_root).resolve()
    path_keys = {
        "raw_dir",
        "processed_dir",
        "eqtl_archive_file",
        "eqtl_file",
        "reference_fasta_gz",
        "reference_fasta",
        "ccre_bed_file",
        "dataset_file",
    }
    for key in path_keys:
        value = config.get("data", {}).get(key)
        if value and not Path(value).is_absolute():
            config["data"][key] = str(root / value)
    output_dir = config.get("training", {}).get("output_dir")
    if output_dir and not Path(output_dir).is_absolute():
        config["training"]["output_dir"] = str(root / output_dir)
    return config
