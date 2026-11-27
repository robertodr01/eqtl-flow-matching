"""Validation diagnostics for staged direction and allele selection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from allele_simplex.constants import IDX_TO_BASE
from allele_simplex.losses import gather_observed
from allele_simplex.utils import ensure_dir, save_json


def batch_diagnostic_frames(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert one evaluated batch into observed-row and candidate diagnostics."""
    alt_idx = batch["alt_idx"].detach().cpu()
    beta = batch.get("beta_original", batch["beta"]).detach().cpu().float().numpy()
    p_up = outputs["observed_p_up"].detach().cpu().float().numpy()
    direction_label = (beta > 0).astype(np.int8)
    direction_pred = (p_up >= 0.5).astype(np.int8)
    candidate_indices = outputs["alt_indices"].detach().cpu().numpy()
    candidate_p_up = outputs["p_up_candidates"].detach().cpu().float().numpy()
    posterior_tensor = outputs.get("posterior")
    if posterior_tensor is not None:
        target_probability = gather_observed(posterior_tensor, batch["alt_idx"]).detach().cpu().float().numpy()
        posterior = posterior_tensor.detach().cpu().float().numpy()
        allele_correct = posterior.argmax(axis=1) == alt_idx.numpy()
    else:
        target_probability = np.full(len(beta), np.nan, dtype=np.float32)
        posterior = np.full_like(candidate_p_up, np.nan, dtype=np.float32)
        allele_correct = np.zeros(len(beta), dtype=bool)

    rows = pd.DataFrame(
        {
            "variant_id": batch["variant_id"],
            "gene_id": batch["gene_id"],
            "ref": batch["ref"],
            "alt": batch["alt"],
            "condition": batch["condition"],
            "alt_idx": alt_idx.numpy(),
            "beta": beta,
            "direction_label": direction_label,
            "p_up": p_up,
            "direction_pred": direction_pred,
            "direction_correct": direction_pred == direction_label,
            "target_probability": target_probability,
            "allele_correct": allele_correct,
            "candidate_direction_std": candidate_p_up.std(axis=1),
        }
    )

    candidate_rows = []
    for row_index, variant_id in enumerate(batch["variant_id"]):
        for candidate_index in range(candidate_p_up.shape[1]):
            candidate_rows.append(
                {
                    "variant_id": variant_id,
                    "gene_id": batch["gene_id"][row_index],
                    "ref": batch["ref"][row_index],
                    "observed_alt": batch["alt"][row_index],
                    "candidate_alt": IDX_TO_BASE[int(candidate_indices[row_index, candidate_index])],
                    "candidate_index": candidate_index,
                    "is_observed_alt": int(candidate_index == int(alt_idx[row_index])),
                    "p_up": float(candidate_p_up[row_index, candidate_index]),
                    "posterior": float(posterior[row_index, candidate_index]),
                }
            )
    return rows, pd.DataFrame(candidate_rows)


def save_validation_diagnostics(
    rows: pd.DataFrame,
    candidate_rows: pd.DataFrame,
    train_stats: dict[str, Any],
    output_dir: str | Path,
    epoch: int,
    prefix: str,
) -> dict[str, float]:
    """Persist compact diagnostics and return scalar values for logging."""
    diagnostics_dir = ensure_dir(Path(output_dir) / "diagnostics" / prefix)
    suffix = f"epoch_{epoch:03d}"
    by_condition = (
        rows.groupby("condition", observed=True)
        .agg(
            n=("beta", "size"),
            frac_up=("direction_label", "mean"),
            direction_accuracy=("direction_correct", "mean"),
            allele_accuracy=("allele_correct", "mean"),
            target_probability_mean=("target_probability", "mean"),
            candidate_direction_std_mean=("candidate_direction_std", "mean"),
        )
        .reset_index()
    )
    by_alt = (
        candidate_rows.groupby("candidate_alt", observed=True)
        .agg(
            n=("p_up", "size"),
            p_up_mean=("p_up", "mean"),
            posterior_mean=("posterior", "mean"),
            observed_alt_fraction=("is_observed_alt", "mean"),
        )
        .reset_index()
    )
    by_condition.to_csv(diagnostics_dir / f"{suffix}_conditions.csv", index=False)
    by_alt.to_csv(diagnostics_dir / f"{suffix}_candidate_alt_summary.csv", index=False)

    frac_up = float(rows["direction_label"].mean())
    majority = max(frac_up, 1.0 - frac_up)
    scalar_metrics = {
        f"{prefix}/baseline_majority_direction_accuracy": majority,
        f"{prefix}/diag_target_probability_mean": float(rows["target_probability"].mean()),
        f"{prefix}/diag_candidate_direction_std_mean": float(rows["candidate_direction_std"].mean()),
        f"{prefix}/diag_direction_up_fraction": frac_up,
    }
    save_json(
        {
            "epoch": epoch,
            "prefix": prefix,
            "metrics": scalar_metrics,
            "train_stats": train_stats,
        },
        diagnostics_dir / f"{suffix}_summary.json",
    )
    return scalar_metrics
