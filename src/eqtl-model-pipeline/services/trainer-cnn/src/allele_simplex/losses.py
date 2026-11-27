"""Losses for the supervised measurement-aware mixture formulation."""

from __future__ import annotations

import math

import torch

LOG_2PI = math.log(2.0 * math.pi)
SQRT_2 = math.sqrt(2.0)


def gather_observed(values: torch.Tensor, alt_idx: torch.Tensor) -> torch.Tensor:
    """Select the observed candidate allele column from a ``[batch, 3]`` tensor."""
    return values.gather(dim=1, index=alt_idx.view(-1, 1)).squeeze(1)


def direction_targets(beta_original: torch.Tensor, margin: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return hard diagnostic direction labels plus a non-ambiguous mask."""
    labels = (beta_original > float(margin)).float()
    mask = beta_original.abs() > float(margin)
    return labels, mask


def _normal_cdf(value: torch.Tensor) -> torch.Tensor:
    """Evaluate the standard normal CDF without depending on SciPy at training time."""
    return 0.5 * (1.0 + torch.erf(value / SQRT_2))


def soft_direction_labels(
    beta_original: torch.Tensor,
    beta_se_original: torch.Tensor,
    margin: float,
    se_floor: float,
) -> torch.Tensor:
    """Build Eq. 9-11 uncertainty-aware up/down/ambiguous labels on the biological scale."""
    scale = beta_se_original.clamp_min(float(se_floor))
    y_up = _normal_cdf((beta_original - float(margin)) / scale)
    y_down = _normal_cdf((-beta_original - float(margin)) / scale)
    y_zero = (1.0 - y_up - y_down).clamp_min(0.0)
    labels = torch.stack([y_up, y_down, y_zero], dim=-1).clamp_min(0.0)
    return labels / labels.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def mixture_measurement_nll(
    rho: torch.Tensor,
    mu: torch.Tensor,
    tau: torch.Tensor,
    beta: torch.Tensor,
    beta_se: torch.Tensor,
    measurement_se_floor: float,
) -> torch.Tensor:
    """Compute Eq. 7 with log-sum-exp and return per-row negative log likelihood."""
    # Measurement uncertainty is added only at the observation level, not to latent tau.
    observation_var = tau.square() + beta_se.view(-1, 1).square() + float(measurement_se_floor) ** 2
    log_component = -0.5 * (
        LOG_2PI
        + torch.log(observation_var.clamp_min(1e-12))
        + (beta.view(-1, 1) - mu).square() / observation_var.clamp_min(1e-12)
    )
    log_mix = torch.log(rho.clamp_min(1e-8)) + log_component
    return -torch.logsumexp(log_mix, dim=-1)


def mixture_direction_probabilities(outputs: dict[str, torch.Tensor]) -> torch.Tensor:
    """Pack model-implied ``q_up``, ``q_down`` and ``q0`` into a normalized distribution."""
    q_up = outputs["observed_p_up"].clamp_min(1e-8)
    q_down = outputs["observed_p_down"].clamp_min(1e-8)
    q_zero = (1.0 - q_up - q_down).clamp_min(1e-8)
    probs = torch.stack([q_up, q_down, q_zero], dim=-1)
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def weighted_mean(values: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
    """Average per-row values with stabilized precision weights when supplied."""
    if weights is None:
        return values.mean()
    weights = weights.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1e-8)


def allele_posterior_nll(posterior: torch.Tensor, alt_idx: torch.Tensor) -> torch.Tensor:
    """Negative log posterior of the observed alternative allele for stage-two evaluation."""
    probability = gather_observed(posterior.clamp_min(1e-8), alt_idx)
    return -torch.log(probability)


def gaussian_nll(mu: torch.Tensor, sigma: torch.Tensor, alt_idx: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """Compatibility helper used by older metric code."""
    observed_mu = gather_observed(mu, alt_idx)
    observed_sigma = gather_observed(sigma, alt_idx).clamp_min(1e-8)
    return torch.log(observed_sigma) + ((beta - observed_mu) ** 2) / (2.0 * observed_sigma**2)


def total_loss(
    model,
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    lambda_allele: float,
    lambda_denoise: float = 0.0,
    lambda_sigma: float = 0.0,
    effect_loss_name: str = "mixture_nll",
    effect_loss: str | None = None,
    stage: str = "direction",
    direction_margin: float = 0.0,
    focal_gamma: float = 0.0,
    focal_alpha: float | None = None,
    lambda_effect: float = 1.0,
    lambda_direction: float = 1.0,
    lambda_calibration: float = 0.1,
    lambda_entropy: float = 0.01,
    measurement_se_floor: float = 1e-4,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute Eq. 18 with stage-compatible allele fine-tuning.

    Legacy arguments are kept so existing CLI, W&B sweep, and checkpoint code do not break.
    """
    del model, lambda_denoise, effect_loss_name, effect_loss, focal_gamma, focal_alpha

    # Eq. 19: likelihood of the observed noisy beta summary after convolving latent and measurement variance.
    measurement_nll = mixture_measurement_nll(
        outputs["observed_rho"],
        outputs["observed_mu_components"],
        outputs["observed_tau_components"],
        batch["beta"],
        batch["beta_se"],
        measurement_se_floor,
    )
    loss_measurement = weighted_mean(measurement_nll, batch["weight"])

    # Eq. 9-11 and Eq. 20: soft direction supervision preserves uncertainty near zero.
    labels = soft_direction_labels(
        batch["beta_original"],
        batch["beta_se_original"],
        direction_margin,
        measurement_se_floor,
    )
    probabilities = mixture_direction_probabilities(outputs)
    direction_ce = -(labels * torch.log(probabilities.clamp_min(1e-8))).sum(dim=-1)
    loss_direction = direction_ce.mean()

    # Eq. 21: Brier calibration keeps probabilities numerically calibrated, not just ranked.
    loss_calibration = (probabilities - labels).square().sum(dim=-1).mean()

    # Eq. 22: maximize entropy of mixture gates by adding negative entropy to the minimized loss.
    rho = outputs["observed_rho"].clamp_min(1e-8)
    entropy = -(rho * rho.log()).sum(dim=-1).mean()
    loss_entropy = -entropy

    # Eq. 26: optional observed-allele NLL teaches the generator to rank the observed mutation.
    if "posterior" in outputs:
        allele = allele_posterior_nll(outputs["posterior"], batch["alt_idx"])
        loss_allele = weighted_mean(allele, batch["weight"])
    else:
        loss_allele = loss_measurement * 0.0

    # This regularizer is retained as a harmless compatibility hook for old configs.
    sigma_reg = outputs["observed_raw_tau"].square().mean() if "observed_raw_tau" in outputs else loss_measurement * 0.0

    loss = (
        float(lambda_effect) * loss_measurement
        + float(lambda_direction) * loss_direction
        + float(lambda_calibration) * loss_calibration
        + float(lambda_entropy) * loss_entropy
        + float(lambda_sigma) * sigma_reg
    )
    if stage in {"allele", "effect"}:
        loss = loss + float(lambda_allele) * loss_allele
    elif stage != "direction":
        raise ValueError(f"Unknown training stage: {stage}")

    _, hard_mask = direction_targets(batch["beta_original"], direction_margin)
    terms = {
        "loss": loss,
        "loss_measurement_nll": loss_measurement,
        "loss_direction": loss_direction,
        "loss_calibration": loss_calibration,
        "loss_entropy": loss_entropy,
        "loss_allele": loss_allele,
        "loss_sigma_reg": sigma_reg,
        "mixture_entropy": entropy,
        "direction_nonambiguous_fraction": hard_mask.float().mean(),
    }
    return loss, terms
