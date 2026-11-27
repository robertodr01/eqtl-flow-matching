"""Losses for the direct Gaussian baseline formulation."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def gather_observed(values: torch.Tensor, alt_idx: torch.Tensor) -> torch.Tensor:
    """Select the observed candidate allele column from a ``[batch, 3]`` tensor."""
    return values.gather(dim=1, index=alt_idx.view(-1, 1)).squeeze(1)


def direction_targets(beta_original: torch.Tensor, margin: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return hard diagnostic direction labels plus a non-ambiguous mask."""
    labels = (beta_original > float(margin)).float()
    mask = beta_original.abs() > float(margin)
    return labels, mask


def total_loss(
    model,
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    lambda_allele: float,
    lambda_denoise: float = 0.0,
    lambda_sigma: float = 1.0,
    effect_loss_name: str = "baseline_gaussian",
    effect_loss: str | None = None,
    stage: str = "direction",
    direction_margin: float = 0.0,
    focal_gamma: float = 0.0,
    focal_alpha: float | None = None,
    lambda_effect: float = 1.0,
    lambda_direction: float = 0.0,
    lambda_calibration: float = 0.0,
    lambda_entropy: float = 0.0,
    measurement_se_floor: float = 1e-4,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the staged baseline objective from ``Baseline formulation (1).pdf``.

    Stage 1 optimizes only the sign of the observed effect. Stage 2 then starts
    from the Stage 1 checkpoint and optimizes the direct Gaussian ``mu/sigma``
    objective from the paper.
    """
    del model, lambda_allele, lambda_denoise, effect_loss_name, effect_loss
    del focal_gamma, focal_alpha, lambda_calibration, lambda_entropy
    if stage not in {"direction", "effect", "allele"}:
        raise ValueError("Baseline Gaussian trainer supports training.stage in {'direction', 'effect', 'allele'}.")

    eps = float(measurement_se_floor)
    target = batch["beta"]
    target_sigma = batch["beta_se"].clamp_min(eps)
    predicted_mu = outputs["observed_mu"]
    predicted_sigma = outputs["observed_sigma"].clamp_min(eps)

    # Eq. 5: mean regression weighted by the fixed experimental variance.
    loss_mu_per_row = (target - predicted_mu).square() / (2.0 * (target_sigma.square() + eps))
    loss_mu = loss_mu_per_row.mean()

    # Eq. 6: uncertainty calibration in log space.
    loss_sigma = F.smooth_l1_loss(
        torch.log(predicted_sigma + eps),
        torch.log(target_sigma + eps),
        reduction="mean",
    )

    labels, hard_mask = direction_targets(batch["beta_original"], direction_margin)
    direction_logits = outputs["direction_logit"].view(-1)
    if direction_logits.shape != labels.shape:
        raise ValueError(
            f"direction logits/labels shape mismatch: {tuple(direction_logits.shape)} != {tuple(labels.shape)}"
        )
    if not torch.isfinite(direction_logits).all() or not torch.isfinite(labels).all():
        raise ValueError("Non-finite baseline direction logits or labels.")
    direction_ce = F.binary_cross_entropy_with_logits(direction_logits, labels, reduction="none")
    loss_direction = direction_ce[hard_mask].mean() if bool(hard_mask.any()) else direction_ce.mean()
    probabilities = torch.sigmoid(direction_logits).clamp(1e-6, 1.0 - 1e-6)
    loss_calibration = (probabilities[hard_mask] - labels[hard_mask]).square().mean() if bool(hard_mask.any()) else probabilities.square().mean()

    if stage == "direction":
        loss = float(lambda_direction) * loss_direction
    else:
        loss = float(lambda_effect) * loss_mu + float(lambda_sigma) * loss_sigma
    terms = {
        "loss": loss,
        "loss_mu": loss_mu,
        "loss_sigma": loss_sigma,
        "loss_measurement_nll": loss_mu,
        "loss_direction": loss_direction,
        "loss_calibration": loss_calibration,
        "loss_entropy": loss * 0.0,
        "loss_allele": loss * 0.0,
        "loss_sigma_reg": loss_sigma,
        "direction_nonambiguous_fraction": hard_mask.float().mean(),
    }
    return loss, terms
