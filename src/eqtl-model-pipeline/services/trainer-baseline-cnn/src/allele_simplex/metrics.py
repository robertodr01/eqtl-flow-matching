"""Metrics and prediction exports for staged conditional eQTL training."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from allele_simplex.constants import IDX_TO_BASE, admissible_alternatives
from allele_simplex.losses import direction_targets, gather_observed


def _safe_metric(fn, *args, default: float = math.nan, **kwargs) -> float:
    try:
        return float(fn(*args, **kwargs))
    except ValueError:
        return default


def _has_variation(values: np.ndarray, atol: float = 1e-12) -> bool:
    return values.size > 1 and np.isfinite(values).all() and float(np.nanstd(values)) > atol


def batch_predictions(outputs: dict[str, torch.Tensor], batch: dict) -> pd.DataFrame:
    """Convert model outputs for a batch into a tabular prediction frame."""
    posterior = outputs.get("posterior")
    posterior_np = posterior.detach().cpu().numpy() if posterior is not None else None
    p_up = outputs["p_up_candidates"].detach().cpu().numpy()
    p_down = outputs["p_down_candidates"].detach().cpu().numpy()
    mu = outputs.get("mu_original", outputs["mu"]).detach().cpu().numpy()
    target_idx = batch["alt_idx"].detach().cpu().numpy()
    beta = batch.get("beta_original", batch["beta"]).detach().cpu().numpy()
    rows = []
    for i, variant_id in enumerate(batch["variant_id"]):
        ref = batch["ref"][i]
        alternatives = admissible_alternatives(ref)
        predicted_idx = int(np.argmax(posterior_np[i])) if posterior_np is not None else int(np.argmax(p_up[i]))
        row = {
            "variant_id": variant_id,
            "gene_id": batch["gene_id"][i],
            "ref": ref,
            "observed_alt": batch["alt"][i],
            "condition": batch["condition"][i],
            "beta": float(beta[i]),
            "predicted_alt": alternatives[predicted_idx],
            "target_rank": int((-posterior_np[i]).argsort().tolist().index(int(target_idx[i])) + 1)
            if posterior_np is not None
            else math.nan,
            "target_probability": float(posterior_np[i, target_idx[i]]) if posterior_np is not None else math.nan,
        }
        for j, alt in enumerate(alternatives):
            row[f"p_up_{alt}"] = float(p_up[i, j])
            row[f"p_down_{alt}"] = float(p_down[i, j])
            row[f"posterior_{alt}"] = float(posterior_np[i, j]) if posterior_np is not None else math.nan
            row[f"mu_{alt}"] = float(mu[i, j])
        for base in IDX_TO_BASE.values():
            row.setdefault(f"p_up_{base}", math.nan)
            row.setdefault(f"p_down_{base}", math.nan)
            row.setdefault(f"posterior_{base}", math.nan)
            row.setdefault(f"mu_{base}", math.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def regression_and_allele_metrics(outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> dict[str, float]:
    """Compute additive batch metric sums."""
    beta_original = batch.get("beta_original", batch["beta"])
    labels, mask = direction_targets(beta_original, margin=0.0)
    probabilities = outputs["observed_p_up"].clamp(1e-8, 1.0 - 1e-8)
    predictions = (probabilities >= 0.5).float()
    candidate_direction_std = outputs["p_up_candidates"].std(dim=-1, unbiased=False)

    effect_enabled = bool(outputs.get("effect_head_enabled", False))
    if effect_enabled:
        observed_mu = outputs.get("observed_mu_original", outputs["observed_mu"])
        errors_original = observed_mu - beta_original
        rmse_original_sum = float((errors_original**2).sum().detach().cpu())
        mae_original_sum = float(errors_original.abs().sum().detach().cpu())
        mu_original_values = observed_mu.detach().cpu().float().numpy()
    else:
        rmse_original_sum = 0.0
        mae_original_sum = 0.0
        mu_original_values = np.array([], dtype=np.float32)

    metrics = {
        "n": float(batch["beta"].shape[0]),
        "direction_n": float(mask.sum().detach().cpu()),
        "direction_correct_sum": float(((predictions == labels) & mask).sum().detach().cpu()),
        "direction_positive_sum": float((labels[mask] == 1).sum().detach().cpu()) if bool(mask.any()) else 0.0,
        "direction_probability_values": probabilities[mask].detach().cpu().float().numpy(),
        "direction_label_values": labels[mask].detach().cpu().float().numpy(),
        "brier_sum": float(((probabilities[mask] - labels[mask]) ** 2).sum().detach().cpu()) if bool(mask.any()) else 0.0,
        "effect_n": float(batch["beta"].shape[0]) if effect_enabled else 0.0,
        "rmse_original_sum": rmse_original_sum,
        "mae_original_sum": mae_original_sum,
        "mu_original_values": mu_original_values,
        "beta_original_values": beta_original.detach().cpu().float().numpy(),
        "candidate_direction_std_sum": float(candidate_direction_std.sum().detach().cpu()),
        "candidate_direction_std_n": float(candidate_direction_std.shape[0]),
    }
    posterior = outputs.get("posterior")
    if posterior is not None:
        posterior = posterior.clamp_min(1e-8)
        target_prob = gather_observed(posterior, batch["alt_idx"])
        top2 = posterior.topk(k=2, dim=-1).indices
        posterior_entropy = -(posterior * posterior.log()).sum(dim=-1)
        metrics.update(
            {
                "allele_n": float(batch["beta"].shape[0]),
                "allele_correct_sum": float((posterior.argmax(dim=-1) == batch["alt_idx"]).sum().detach().cpu()),
                "allele_top2_sum": float((top2 == batch["alt_idx"].view(-1, 1)).any(dim=-1).sum().detach().cpu()),
                "allele_loss_sum": float((-torch.log(target_prob)).sum().detach().cpu()),
                "posterior_entropy_sum": float(posterior_entropy.sum().detach().cpu()),
            }
        )
    return metrics


def finalize_metrics(accumulator: dict[str, float], prefix: str) -> dict[str, float]:
    """Normalize accumulated metric sums."""
    n = max(accumulator.get("n", 0.0), 1.0)
    direction_n = max(accumulator.get("direction_n", 0.0), 1.0)
    effect_n = max(accumulator.get("effect_n", 0.0), 1.0)
    allele_n = max(accumulator.get("allele_n", 0.0), 1.0)
    candidate_direction_n = max(accumulator.get("candidate_direction_std_n", 0.0), 1.0)
    probabilities = np.concatenate(accumulator.get("direction_probability_values", [np.array([], dtype=np.float32)]))
    labels = np.concatenate(accumulator.get("direction_label_values", [np.array([], dtype=np.float32)]))
    hard = (probabilities >= 0.5).astype(np.float32)
    mu_values = np.concatenate(accumulator.get("mu_original_values", [np.array([], dtype=np.float32)]))
    beta_values = np.concatenate(accumulator.get("beta_original_values", [np.array([], dtype=np.float32)]))
    if _has_variation(mu_values) and _has_variation(beta_values):
        pearson = float(np.corrcoef(mu_values, beta_values)[0, 1])
        spearman = float(pd.Series(mu_values).rank().corr(pd.Series(beta_values).rank(), method="pearson"))
    else:
        pearson = spearman = math.nan
    metrics = {
        f"{prefix}/direction_accuracy": accumulator["direction_correct_sum"] / direction_n,
        f"{prefix}/direction_balanced_accuracy": _safe_metric(balanced_accuracy_score, labels, hard),
        f"{prefix}/direction_macro_f1": _safe_metric(f1_score, labels, hard, average="macro", zero_division=0),
        f"{prefix}/direction_precision_up": _safe_metric(precision_score, labels, hard, zero_division=0),
        f"{prefix}/direction_recall_up": _safe_metric(recall_score, labels, hard, zero_division=0),
        f"{prefix}/direction_auroc": _safe_metric(roc_auc_score, labels, probabilities),
        f"{prefix}/direction_auprc": _safe_metric(average_precision_score, labels, probabilities),
        f"{prefix}/direction_brier": accumulator["brier_sum"] / direction_n,
        f"{prefix}/direction_positive_rate": accumulator["direction_positive_sum"] / direction_n,
    }
    metrics[f"{prefix}/candidate_direction_std"] = accumulator["candidate_direction_std_sum"] / candidate_direction_n
    if accumulator.get("effect_n", 0.0) > 0:
        metrics.update(
            {
                f"{prefix}/beta_rmse": math.sqrt(accumulator["rmse_original_sum"] / effect_n),
                f"{prefix}/beta_mae": accumulator["mae_original_sum"] / effect_n,
                f"{prefix}/beta_rmse_original": math.sqrt(accumulator["rmse_original_sum"] / effect_n),
                f"{prefix}/beta_mae_original": accumulator["mae_original_sum"] / effect_n,
                f"{prefix}/mu_beta_pearson": pearson,
                f"{prefix}/mu_beta_spearman": spearman,
            }
        )
    if accumulator.get("allele_n", 0.0) > 0:
        metrics.update(
            {
                f"{prefix}/argmax_acc": accumulator["allele_correct_sum"] / allele_n,
                f"{prefix}/top2_acc": accumulator["allele_top2_sum"] / allele_n,
                f"{prefix}/allele_loss": accumulator["allele_loss_sum"] / allele_n,
                f"{prefix}/posterior_entropy": accumulator["posterior_entropy_sum"] / allele_n,
            }
        )
    return metrics


def merge_metric_sums(accumulator: dict, update: dict) -> dict:
    """Add batch metric sums into a mutable accumulator."""
    array_keys = {
        "direction_probability_values",
        "direction_label_values",
        "mu_original_values",
        "beta_original_values",
    }
    for key, value in update.items():
        if key in array_keys:
            accumulator.setdefault(key, []).append(value)
        else:
            accumulator[key] = accumulator.get(key, 0.0) + value
    return accumulator
