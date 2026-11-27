"""Train the conditional allele simplex model."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from allele_simplex.config import load_config, validate_config
from allele_simplex.data.dataset import EQTLWindowDataset, collate_eqtl_batch
from allele_simplex.diagnostics import batch_diagnostic_frames, save_validation_diagnostics
from allele_simplex.losses import total_loss
from allele_simplex.metrics import finalize_metrics, merge_metric_sums, regression_and_allele_metrics
from allele_simplex.model import ConditionalAlleleSimplexModel
from allele_simplex.utils import ensure_dir, resolve_device, save_json, seed_everything


def forward_model(
    model: torch.nn.Module,
    batch: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Forward one batch using only the model inputs described by the report."""
    stage = resolve_stage(config["training"])
    data = config["data"]
    return model(
        batch["ref_sequence"],
        batch["alt_sequence"],
        batch["ref_idx"],
        batch["alt_abs_idx"],
        tss_distance_feat=batch["tss_distance_feat"],
        maf_feat=batch["maf_feat"],
        gene_hash_idx=batch["gene_hash_idx"],
        condition_idx=batch["condition_idx"] if stage in {"allele", "effect"} else None,
        alt_idx=batch["alt_idx"],
        beta_mean=float(data.get("train_beta_mean", 0.0)),
        beta_std=float(data.get("train_beta_std", 1.0)),
    )


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Move tensor values to the selected accelerator while leaving metadata on CPU."""
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


def resolve_stage(training_config: dict[str, Any]) -> str:
    """Resolve and normalize the configured training stage."""
    if bool(training_config.get("effect_only", False)):
        return "direction"
    return str(training_config["stage"])


def make_loader(config: dict[str, Any], split: str | list[str], shuffle: bool) -> DataLoader:
    """Create a DataLoader for one dataset split."""
    data_config = config["data"]
    training_config = config["training"]
    dataset = EQTLWindowDataset(
        data_config["dataset_file"],
        split=split,
        confidence_weight=training_config["confidence_weight"],
        max_confidence_weight=training_config["max_confidence_weight"],
        confidence_weight_alpha=float(training_config.get("confidence_weight_alpha", 1.0)),
        standardize_beta=bool(data_config.get("standardize_beta", False)),
        beta_mean=float(data_config.get("train_beta_mean", 0.0)),
        beta_std=float(data_config.get("train_beta_std", 1.0)),
        tss_distance_mean=float(data_config.get("train_tss_distance_mean", 0.0)),
        tss_distance_std=float(data_config.get("train_tss_distance_std", 1.0)),
        maf_mean=float(data_config.get("train_maf_mean", 0.0)),
        maf_std=float(data_config.get("train_maf_std", 1.0)),
        gene_hash_buckets=int(config["model"].get("gene_hash_buckets", 8192)),
    )
    return DataLoader(
        dataset,
        batch_size=int(training_config["batch_size"]),
        shuffle=shuffle,
        num_workers=int(training_config["num_workers"]),
        collate_fn=collate_eqtl_batch,
        pin_memory=False,
    )


def build_model_from_config(config: dict[str, Any]) -> ConditionalAlleleSimplexModel:
    """Instantiate the model from the YAML model section."""
    model_kwargs = dict(config["model"])
    if bool(model_kwargs.get("use_gene_id_embedding", False)):
        print(
            "gene_id embedding enabled: "
            f"buckets={int(model_kwargs['gene_hash_buckets'])} dim={int(model_kwargs['gene_embedding_dim'])}",
            flush=True,
        )
    return ConditionalAlleleSimplexModel(**model_kwargs)


def freeze_stage2_modules(model: ConditionalAlleleSimplexModel, config: dict[str, Any]) -> None:
    """Optionally freeze stable Stage 1 components during allele or joint fine-tuning."""
    training = config["training"]
    if resolve_stage(training) not in {"allele", "effect"}:
        return
    if bool(training.get("freeze_encoder_stage2", False)):
        for module in [model.sequence_encoder, model.pair_mlp]:
            for parameter in module.parameters():
                parameter.requires_grad = False
    if bool(training.get("freeze_direction_head_stage2", False)):
        for module in [model.rho_head, model.mu_head, model.raw_tau_head]:
            for parameter in module.parameters():
                parameter.requires_grad = False


def count_parameters(model: torch.nn.Module) -> dict[str, float]:
    """Count trainable and frozen parameters for logging."""
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    frozen = sum(parameter.numel() for parameter in model.parameters() if not parameter.requires_grad)
    return {"model/num_trainable_params": float(trainable), "model/num_frozen_params": float(frozen)}


def prepare_beta_standardization(config: dict[str, Any], train_split: str | list[str]) -> None:
    """Compute beta normalization statistics from the training rows only."""
    data_config = config["data"]
    if not bool(data_config.get("standardize_beta", False)):
        data_config["train_beta_mean"] = 0.0
        data_config["train_beta_std"] = 1.0
        return
    splits = [train_split] if isinstance(train_split, str) else list(train_split)
    frame = pd.read_parquet(data_config["dataset_file"], columns=["beta", "split"])
    train_beta = frame.loc[frame["split"].isin(splits), "beta"].astype(float)
    if train_beta.empty:
        raise ValueError(f"Cannot standardize beta: no rows for train_split={splits!r}.")
    beta_std = float(train_beta.std(ddof=0))
    if beta_std <= 0:
        raise ValueError("Cannot standardize beta: training beta standard deviation is zero.")
    data_config["train_beta_mean"] = float(train_beta.mean())
    data_config["train_beta_std"] = beta_std


def prepare_train_baseline_stats(config: dict[str, Any], train_split: str | list[str]) -> dict[str, Any]:
    """Compute train-only beta summary stats for saved diagnostics."""
    data_config = config["data"]
    splits = [train_split] if isinstance(train_split, str) else list(train_split)
    frame = pd.read_parquet(data_config["dataset_file"], columns=["beta", "split"])
    train_beta = frame.loc[frame["split"].isin(splits), "beta"].astype(float)
    if train_beta.empty:
        raise ValueError(f"Cannot compute train baseline stats: no rows for split={splits!r}.")
    beta_std = float(train_beta.std(ddof=0))
    stats = {
        "beta_mean": float(train_beta.mean()),
        "beta_median": float(train_beta.median()),
        "beta_std": beta_std if beta_std > 0 else 1.0,
    }
    data_config["train_beta_median"] = stats["beta_median"]
    return stats


def prepare_tss_standardization(config: dict[str, Any], train_split: str | list[str]) -> None:
    """Compute train-only normalization stats for signed log TSS distance."""
    data_config = config["data"]
    splits = [train_split] if isinstance(train_split, str) else list(train_split)
    frame = pd.read_parquet(data_config["dataset_file"], columns=["tss_distance", "split"])
    train_tss = frame.loc[frame["split"].isin(splits), "tss_distance"].astype(float)
    if train_tss.empty:
        data_config["train_tss_distance_mean"] = 0.0
        data_config["train_tss_distance_std"] = 1.0
        return
    signed_log_tss = train_tss.map(
        lambda value: float((1.0 if value >= 0 else -1.0) * math.log1p(abs(value)))
    )
    std = float(signed_log_tss.std(ddof=0))
    data_config["train_tss_distance_mean"] = float(signed_log_tss.mean())
    data_config["train_tss_distance_std"] = std if std > 0 else 1.0


def prepare_covariate_standardization(config: dict[str, Any], train_split: str | list[str]) -> None:
    """Compute train-only normalization stats for scalar deployment covariates."""
    data_config = config["data"]
    splits = [train_split] if isinstance(train_split, str) else list(train_split)
    frame = pd.read_parquet(data_config["dataset_file"], columns=["maf", "split"])
    train_frame = frame.loc[frame["split"].isin(splits)].copy()
    if train_frame.empty:
        data_config["train_maf_mean"] = 0.0
        data_config["train_maf_std"] = 1.0
        return
    maf = train_frame["maf"].astype(float)
    data_config["train_maf_mean"] = float(maf.mean())
    data_config["train_maf_std"] = float(maf.std(ddof=0)) or 1.0


def build_optimizer_from_config(model: torch.nn.Module, config: dict[str, Any]) -> torch.optim.Optimizer:
    """Build AdamW with stage-aware learning rate and trainable parameters only."""
    training = config["training"]
    stage = resolve_stage(training)
    learning_rate = training.get("learning_rate")
    if stage in {"allele", "effect"} and training.get("stage2_learning_rate") is not None:
        learning_rate = training["stage2_learning_rate"]
    if learning_rate is None:
        raise ValueError("No learning rate configured for optimizer.")
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("No trainable model parameters remain after applying freeze settings.")
    return torch.optim.AdamW(parameters, lr=float(learning_rate), weight_decay=float(training["weight_decay"]))


def effective_allele_lambda(config: dict[str, Any], epoch: int) -> float:
    """Linearly warm up the allele loss coefficient over the first N epochs."""
    if resolve_stage(config["training"]) == "direction":
        return 0.0
    target = float(config["training"].get("lambda_allele", 0.0))
    warmup_epochs = int(config["training"].get("allele_warmup_epochs", 0) or 0)
    if warmup_epochs <= 0:
        return target
    return target * min(1.0, epoch / float(warmup_epochs))


def selection_score(metrics: dict[str, float], config: dict[str, Any], prefix: str = "val") -> float:
    """Compute the configured beta/allele composite score for one metric prefix."""
    metric_name = config["training"].get("selection_metric", f"{prefix}/loss_direction")
    if metric_name in metrics:
        return float(metrics[metric_name])
    beta_weight = float(config["training"].get("selection_beta_weight", 1.0))
    allele_weight = float(config["training"].get("selection_allele_weight", 0.0))
    beta_metric_name = config["training"].get("selection_beta_metric", f"{prefix}/loss_direction")
    beta_value = float(metrics[beta_metric_name])
    allele_value = float(metrics.get(f"{prefix}/allele_loss", 0.0))
    return beta_weight * beta_value + allele_weight * allele_value


def monitor_metric_for_stage(training_config: dict[str, Any]) -> str:
    """Return the configured early-stopping monitor for the active stage."""
    stage = resolve_stage(training_config)
    if stage == "direction":
        return str(training_config.get("stage1_monitor_metric", "val/loss_direction"))
    if stage == "allele":
        return str(training_config.get("stage2_monitor_metric", "val/selection_score"))
    return str(training_config.get("stage3_monitor_metric", "val/loss"))


def checkpoint_path_for_stage(training_config: dict[str, Any]) -> Path:
    """Return the canonical best-checkpoint path for the active stage."""
    checkpoint_dir = Path(training_config["checkpoint_dir"])
    stage = resolve_stage(training_config)
    filename = {"direction": "stage1_best.pt", "allele": "stage2_best.pt", "effect": "stage3_best.pt"}[stage]
    return ensure_dir(checkpoint_dir) / filename


def last_checkpoint_path_for_stage(training_config: dict[str, Any]) -> Path:
    """Return the canonical last-checkpoint path for the active stage."""
    checkpoint_dir = Path(training_config["checkpoint_dir"])
    stage = resolve_stage(training_config)
    filename = {"direction": "stage1_last.pt", "allele": "stage2_last.pt", "effect": "stage3_last.pt"}[stage]
    return ensure_dir(checkpoint_dir) / filename


def load_initial_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str | None,
    device: torch.device,
) -> None:
    """Initialize model weights from a previous training stage, when configured."""
    if not checkpoint_path:
        return
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    print(f"Loaded initial model weights from {checkpoint_path}")


def is_improved(current: float, best: float, min_delta: float, mode: str) -> bool:
    """Return true when the selected monitor improves enough to reset patience."""
    if mode == "max":
        return current > best + min_delta
    return current < best - min_delta


def learning_rate(optimizer: torch.optim.Optimizer) -> float:
    """Read the first optimizer group learning rate for logging."""
    return float(optimizer.param_groups[0]["lr"])


def _mean_loss_terms(loss_sums: dict[str, float], n: float, prefix: str) -> dict[str, float]:
    denominator = max(n, 1.0)
    return {f"{prefix}/{key}": value / denominator for key, value in loss_sums.items()}


def _metric(metrics: dict[str, float], key: str) -> float | None:
    value = metrics.get(key)
    return float(value) if value is not None else None


def lightweight_progress_metrics(
    loss_sums: dict[str, float],
    metric_sums: dict[str, Any],
    stage: str,
) -> dict[str, str]:
    """Compute cheap progress metrics for tqdm progress bars."""
    n = max(float(metric_sums.get("n", 0.0)), 1.0)
    output: dict[str, str] = {}
    if "loss_direction" in loss_sums:
        output["loss_dir"] = f"{loss_sums['loss_direction'] / n:.3f}"
    if float(metric_sums.get("effect_n", 0.0)) > 0 and "rmse_original_sum" in metric_sums:
        output["rmse"] = f"{(metric_sums['rmse_original_sum'] / n) ** 0.5:.4f}"
    if float(metric_sums.get("effect_n", 0.0)) > 0 and "mae_original_sum" in metric_sums:
        output["mae"] = f"{metric_sums['mae_original_sum'] / n:.4f}"
    if "direction_correct_sum" in metric_sums:
        denom = max(float(metric_sums.get("direction_n", 0.0)), 1.0)
        output["dir_acc"] = f"{metric_sums['direction_correct_sum'] / denom:.3f}"
    if stage != "direction":
        if "allele_loss_sum" in metric_sums:
            output["allele"] = f"{metric_sums['allele_loss_sum'] / n:.3f}"
        if "allele_correct_sum" in metric_sums:
            output["argmax"] = f"{metric_sums['allele_correct_sum'] / n:.3f}"
    return output


def compact_epoch_summary(
    metrics: dict[str, float],
    config: dict[str, Any],
    monitor_metric: str,
    current_metric: float,
    best_metric: float,
) -> str:
    """Build a concise end-of-epoch summary."""
    stage = resolve_stage(config["training"])
    epoch = int(metrics.get("epoch", 0.0))
    lr = metrics.get("learning_rate", float("nan"))
    parts = [f"Epoch {epoch:03d}", f"lr={lr:.2e}"]

    def split_summary(prefix: str) -> str | None:
        if f"{prefix}/loss_direction" not in metrics:
            return None
        keys: list[tuple[str, str, str]] = [
            (f"{prefix}/loss_direction", "loss_dir", ".3f"),
            (f"{prefix}/beta_rmse_original", "rmse", ".4f"),
            (f"{prefix}/beta_mae_original", "mae", ".4f"),
            (f"{prefix}/direction_accuracy", "dir_acc", ".3f"),
            (f"{prefix}/direction_balanced_accuracy", "bal_acc", ".3f"),
            (f"{prefix}/direction_auroc", "auroc", ".3f"),
            (f"{prefix}/direction_brier", "brier", ".3f"),
            (f"{prefix}/candidate_direction_std", "cand_dir_std", ".4f"),
            (f"{prefix}/mu_beta_pearson", "pearson", ".3f"),
            (f"{prefix}/mu_beta_spearman", "spearman", ".3f"),
        ]
        if stage != "direction":
            keys.extend(
                [
                    (f"{prefix}/allele_loss", "allele", ".3f"),
                    (f"{prefix}/argmax_acc", "argmax", ".3f"),
                    (f"{prefix}/posterior_entropy", "entropy", ".3f"),
                    (f"{prefix}/selection_score", "score", ".3f"),
                ]
            )
        values = []
        for key, label, fmt in keys:
            value = _metric(metrics, key)
            if value is not None:
                values.append(f"{label}={format(value, fmt)}")
        return f"{prefix}: " + " ".join(values)

    for prefix in ("train", "val"):
        summary = split_summary(prefix)
        if summary:
            parts.append(summary)
    wait = int(metrics.get("early_stopping/epochs_without_improvement", 0.0))
    best_epoch = int(metrics.get("early_stopping/best_epoch", 0.0))
    parts.append(
        f"monitor: {monitor_metric}={current_metric:.4f} best={best_metric:.4f} "
        f"best_epoch={best_epoch} wait={wait}"
    )
    return " | ".join(parts)


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    config: dict[str, Any],
    epoch: int,
) -> dict[str, float]:
    """Run one training epoch and return normalized metrics."""
    training = config["training"]
    stage = resolve_stage(training)
    model.train()
    lambda_allele = effective_allele_lambda(config, epoch)
    loss_sums: dict[str, float] = {}
    metric_sums: dict[str, Any] = {}
    progress_interval = int(training.get("progress_interval", 50))
    iterator = tqdm(loader, desc=f"Epoch {epoch}/{training['epochs']} {stage}", leave=True, mininterval=1.0)
    total_batches = len(loader)
    for step, raw_batch in enumerate(iterator, start=1):
        batch = move_batch_to_device(raw_batch, device)
        optimizer.zero_grad(set_to_none=True)
        outputs = forward_model(model, batch, config)
        loss, terms = total_loss(
            model,
            outputs,
            batch,
            lambda_allele=lambda_allele,
            lambda_sigma=float(training.get("lambda_sigma", 0.0)),
            effect_loss=str(training.get("effect_loss", "mixture_nll")),
            stage=stage,
            direction_margin=float(training.get("direction_margin", 0.0)),
            lambda_effect=float(training.get("lambda_effect", 1.0)),
            lambda_direction=float(training.get("lambda_direction", 1.0)),
            lambda_calibration=float(training.get("lambda_calibration", 0.1)),
            lambda_entropy=float(training.get("lambda_entropy", 0.01)),
            measurement_se_floor=float(training.get("measurement_se_floor", 1e-4)),
        )
        if not bool(loss.requires_grad):
            raise RuntimeError("Training loss is detached: loss.requires_grad is false.")
        loss.backward()
        grad_clip = training.get("grad_clip_norm")
        if grad_clip is not None and float(grad_clip) > 0:
            torch.nn.utils.clip_grad_norm_(
                [parameter for parameter in model.parameters() if parameter.requires_grad],
                float(grad_clip),
            )
        optimizer.step()

        batch_n = float(batch["beta"].shape[0])
        for key, value in terms.items():
            loss_sums[key] = loss_sums.get(key, 0.0) + float(value.detach().cpu()) * batch_n
        merge_metric_sums(metric_sums, regression_and_allele_metrics(outputs, batch))
        if step % progress_interval == 0 or step == total_batches:
            iterator.set_postfix(lightweight_progress_metrics(loss_sums, metric_sums, stage))

    metrics = {
        "epoch": float(epoch),
        "learning_rate": learning_rate(optimizer),
        "train/effective_lambda_allele": lambda_allele,
        **_mean_loss_terms(loss_sums, metric_sums.get("n", 1.0), "train"),
        **finalize_metrics(metric_sums, "train"),
    }
    metrics["train/selection_score"] = selection_score(metrics, config, prefix="train")
    return metrics


def validate(
    model: torch.nn.Module,
    loader: DataLoader | None,
    device: torch.device,
    config: dict[str, Any],
    prefix: str = "val",
    epoch: int | None = None,
) -> dict[str, float]:
    """Run a no-grad validation pass and return normalized metrics."""
    if loader is None:
        return {}
    training = config["training"]
    stage = resolve_stage(training)
    model.eval()
    loss_sums: dict[str, float] = {}
    metric_sums: dict[str, Any] = {}
    diagnostic_rows: list[pd.DataFrame] = []
    diagnostic_candidates: list[pd.DataFrame] = []
    with torch.no_grad():
        progress_interval = int(training.get("progress_interval", 50))
        iterator = tqdm(loader, desc=f"Evaluating {prefix}", leave=False, mininterval=1.0)
        total_batches = len(loader)
        for step, raw_batch in enumerate(iterator, start=1):
            batch = move_batch_to_device(raw_batch, device)
            outputs = forward_model(model, batch, config)
            _, terms = total_loss(
                model,
                outputs,
                batch,
                lambda_allele=float(training.get("lambda_allele", 0.0)),
                lambda_sigma=float(training.get("lambda_sigma", 0.0)),
                effect_loss=str(training.get("effect_loss", "mixture_nll")),
                stage=stage,
                direction_margin=float(training.get("direction_margin", 0.0)),
                lambda_effect=float(training.get("lambda_effect", 1.0)),
                lambda_direction=float(training.get("lambda_direction", 1.0)),
                lambda_calibration=float(training.get("lambda_calibration", 0.1)),
                lambda_entropy=float(training.get("lambda_entropy", 0.01)),
                measurement_se_floor=float(training.get("measurement_se_floor", 1e-4)),
            )
            batch_n = float(batch["beta"].shape[0])
            for key, value in terms.items():
                loss_sums[key] = loss_sums.get(key, 0.0) + float(value.detach().cpu()) * batch_n
            merge_metric_sums(metric_sums, regression_and_allele_metrics(outputs, batch))
            rows, candidates = batch_diagnostic_frames(outputs, batch)
            diagnostic_rows.append(rows)
            diagnostic_candidates.append(candidates)
            if step % progress_interval == 0 or step == total_batches:
                iterator.set_postfix(lightweight_progress_metrics(loss_sums, metric_sums, stage))
    metrics = {
        **_mean_loss_terms(loss_sums, metric_sums.get("n", 1.0), prefix),
        **finalize_metrics(metric_sums, prefix),
    }
    metrics[f"{prefix}/selection_score"] = selection_score(metrics, config, prefix=prefix)
    if epoch is not None and diagnostic_rows:
        diagnostics = save_validation_diagnostics(
            pd.concat(diagnostic_rows, ignore_index=True),
            pd.concat(diagnostic_candidates, ignore_index=True),
            train_stats=config["data"]["train_baseline_stats"],
            output_dir=config["training"]["output_dir"],
            epoch=epoch,
            prefix=prefix,
        )
        metrics.update(diagnostics)
    return metrics


def save_best_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
    epoch: int,
    best_metric: float,
    best_epoch: int,
    monitor_metric: str,
    path: Path,
    history: list[dict[str, float]],
) -> None:
    """Persist the best model checkpoint with enough metadata for evaluation."""
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "epoch": epoch,
            "train_beta_mean": config["data"].get("train_beta_mean", 0.0),
            "train_beta_std": config["data"].get("train_beta_std", 1.0),
            "best_metric": best_metric,
            "best_epoch": best_epoch,
            "monitor_metric": monitor_metric,
            "metric_history": history,
        },
        path,
    )


def train(config: dict[str, Any]) -> dict[str, Any]:
    """Train a model from a loaded configuration dictionary."""
    validate_config(config)
    seed_everything(int(config["seed"]))
    device = resolve_device(config["device"])
    print(f"Resolved training device: {device}", flush=True)
    training = config["training"]
    output_dir = ensure_dir(training["output_dir"])
    stage = resolve_stage(training)

    train_split = training.get("train_split", "train")
    prepare_beta_standardization(config, train_split)
    prepare_tss_standardization(config, train_split)
    prepare_covariate_standardization(config, train_split)
    config["data"]["train_baseline_stats"] = prepare_train_baseline_stats(config, train_split)

    train_loader = make_loader(config, train_split, shuffle=True)
    val_split = training.get("val_split", "val")
    val_loader = make_loader(config, val_split, shuffle=False) if val_split else None

    model = build_model_from_config(config).to(device)
    init_checkpoint = training.get("stage1_checkpoint_path") or training.get("init_checkpoint")
    if stage in {"allele", "effect"} and not init_checkpoint:
        previous = "stage1_best.pt" if stage == "allele" else "stage2_best.pt"
        raise FileNotFoundError(
            f"training.stage={stage!r} requires a previous-stage checkpoint ({previous}). "
            "Run the previous stage first or set training.stage1_checkpoint_path/init_checkpoint explicitly."
        )
    if init_checkpoint and not Path(init_checkpoint).exists():
        raise FileNotFoundError(
            f"Configured initial checkpoint does not exist: {init_checkpoint}. "
            "Run the previous stage first or update the checkpoint path."
        )
    load_initial_checkpoint(model, init_checkpoint, device)
    freeze_stage2_modules(model, config)
    optimizer = build_optimizer_from_config(model, config)
    parameter_metrics = count_parameters(model)
    print(parameter_metrics)

    wandb = None
    own_wandb_run = False
    if bool(training["use_wandb"]):
        import wandb as wandb_module

        wandb = wandb_module
        if wandb.run is None:
            wandb.init(
                project=training["wandb_project"],
                entity=training.get("wandb_entity"),
                tags=training.get("wandb_tags"),
                name=training.get("wandb_run_name"),
                config=config,
            )
            own_wandb_run = True
        else:
            wandb.config.update(config, allow_val_change=True)

    monitor_mode = str(training.get("monitor_mode", "min"))
    best_metric = float("inf") if monitor_mode == "min" else -float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    early_stopped = False
    best_path = checkpoint_path_for_stage(training)
    last_path = last_checkpoint_path_for_stage(training)
    monitor_metric = monitor_metric_for_stage(training)
    actual_monitor_metric = monitor_metric
    history: list[dict[str, float]] = []

    for epoch in range(1, int(training["epochs"]) + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, device, config, epoch)
        val_metrics = validate(model, val_loader, device, config, prefix="val", epoch=epoch)
        epoch_metrics = {
            **parameter_metrics,
            **train_metrics,
            **val_metrics,
        }

        if monitor_metric in epoch_metrics:
            current_metric = float(epoch_metrics[monitor_metric])
            actual_monitor_metric = monitor_metric
        elif val_loader is None:
            current_metric = float(epoch_metrics["train/loss"])
            actual_monitor_metric = "train/loss"
            print(f"Monitor metric {monitor_metric!r} is unavailable without validation; using 'train/loss'.")
        else:
            raise KeyError(f"Monitor metric {monitor_metric!r} was not found in epoch metrics.")

        stop_training = False
        history.append(epoch_metrics)
        improved = False
        if is_improved(current_metric, best_metric, float(training["early_stopping_min_delta"]), monitor_mode):
            best_metric = current_metric
            best_epoch = epoch
            epochs_without_improvement = 0
            improved = True
        else:
            epochs_without_improvement += 1
            patience = int(training["early_stopping_patience"])
            if val_loader is not None and patience >= 0 and epochs_without_improvement >= patience:
                early_stopped = True
                print(
                    f"Early stopping at epoch {epoch}: {monitor_metric} did not improve "
                    f"by at least {training['early_stopping_min_delta']} for {patience} epochs."
                )
                stop_training = True

        epoch_metrics["early_stopping/current_metric"] = current_metric
        epoch_metrics["early_stopping/best_metric"] = best_metric
        epoch_metrics["early_stopping/epochs_without_improvement"] = float(epochs_without_improvement)
        epoch_metrics["early_stopping/best_epoch"] = float(best_epoch)
        if improved:
            save_best_checkpoint(model, optimizer, config, epoch, best_metric, best_epoch, monitor_metric, best_path, history)
        save_best_checkpoint(model, optimizer, config, epoch, best_metric, best_epoch, monitor_metric, last_path, history)
        print(compact_epoch_summary(epoch_metrics, config, actual_monitor_metric, current_metric, best_metric))
        if wandb is not None:
            wandb.log(epoch_metrics, step=epoch)
        if stop_training:
            break

    print(f"Best epoch: {best_epoch} | {actual_monitor_metric}: {best_metric:.6f} | checkpoint: {best_path}")
    result = {
        "history": history,
        "best_checkpoint": str(best_path),
        "best_epoch": best_epoch,
        "best_metric": best_metric,
        "monitor_metric": monitor_metric,
        "actual_monitor_metric": actual_monitor_metric,
        "early_stopped": early_stopped,
    }
    save_json(result, output_dir / "history.json")
    if wandb is not None and own_wandb_run:
        wandb.finish()
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/stage1_effect.yaml")
    parser.add_argument("--early-stopping-patience", type=int)
    parser.add_argument("--early-stopping-min-delta", type=float)
    parser.add_argument("--stage1-monitor-metric")
    parser.add_argument("--stage2-monitor-metric")
    parser.add_argument("--stage3-monitor-metric")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    cli_updates = {
        "early_stopping_patience": args.early_stopping_patience,
        "early_stopping_min_delta": args.early_stopping_min_delta,
        "stage1_monitor_metric": args.stage1_monitor_metric,
        "stage2_monitor_metric": args.stage2_monitor_metric,
        "stage3_monitor_metric": args.stage3_monitor_metric,
    }
    for key, value in cli_updates.items():
        if value is not None:
            config["training"][key] = value
    train(config)


if __name__ == "__main__":
    main()
