"""Measurement-aware mixture model for conditional eQTL allele generation.

The implementation follows ``conditional_eqtl_report.pdf``:

1. encode the reference and candidate alternative sequence windows with a shared encoder;
2. predict a conditional Gaussian mixture over the latent effect beta;
3. derive calibrated up/down probabilities and expected directional magnitudes from the mixture;
4. convert candidate utilities into the entropy-regularized allele distribution from Eq. 26.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from allele_simplex.constants import BASE_TO_IDX

SQRT_2 = math.sqrt(2.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def alternative_indices(ref_idx: torch.Tensor) -> torch.Tensor:
    """Return absolute allele indices with shape ``[batch, 3]`` excluding each reference."""
    bases = torch.arange(4, device=ref_idx.device).view(1, 4).expand(ref_idx.shape[0], 4)
    return bases[bases != ref_idx.view(-1, 1)].view(ref_idx.shape[0], 3)


def _normal_cdf(value: torch.Tensor) -> torch.Tensor:
    """Evaluate the standard normal CDF using ``erf`` for CUDA, MPS, and CPU support."""
    return 0.5 * (1.0 + torch.erf(value / SQRT_2))


def _normal_pdf(value: torch.Tensor) -> torch.Tensor:
    """Evaluate the standard normal density for closed-form margin utilities."""
    return INV_SQRT_2PI * torch.exp(-0.5 * value.square())


class SequenceEncoder(nn.Module):
    """Compact BERT-like DNA encoder used as ``g_phi`` for both sequence windows."""

    def __init__(
        self,
        channels: int = 128,
        layers: int = 4,
        kernel_size: int = 9,
        dropout: float = 0.15,
        input_channels: int = 4,
    ) -> None:
        super().__init__()
        del input_channels
        nhead = max(1, min(8, channels // 32))
        while channels % nhead != 0 and nhead > 1:
            nhead -= 1
        self.token_embedding = nn.Embedding(len(BASE_TO_IDX), channels)
        self.input_norm = nn.LayerNorm(channels)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=channels,
            nhead=nhead,
            dim_feedforward=max(channels * 4, 128),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.network = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.output_dim = channels

    def _sinusoidal_position(self, length: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Create deterministic positional features so the variant center remains identifiable."""
        position = torch.arange(length, device=device, dtype=dtype).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.output_dim, 2, device=device, dtype=dtype)
            * (-math.log(10000.0) / max(self.output_dim, 1))
        )
        encoding = torch.zeros(length, self.output_dim, device=device, dtype=dtype)
        encoding[:, 0::2] = torch.sin(position * div_term)
        if self.output_dim > 1:
            encoding[:, 1::2] = torch.cos(position * div_term[: encoding[:, 1::2].shape[1]])
        return encoding

    def forward_map(self, sequence: torch.Tensor) -> torch.Tensor:
        """Return per-position hidden states for center-locus feature extraction."""
        # Convert one-hot A/C/G/T channels to token IDs before transformer encoding.
        tokens = sequence.argmax(dim=1)
        hidden = self.token_embedding(tokens)
        hidden = self.input_norm(hidden + self._sinusoidal_position(sequence.shape[-1], sequence.device, hidden.dtype))
        return self.network(hidden).transpose(1, 2)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        """Return one pooled representation per sequence window."""
        return self.pool(self.forward_map(sequence)).squeeze(-1)


class StagedConditionalEQTLModel(nn.Module):
    """Paired-sequence encoder plus supervised measurement-aware mixture head."""

    def __init__(
        self,
        embedding_dim: int = 16,
        conv_channels: int = 128,
        conv_layers: int = 4,
        kernel_size: int = 9,
        dropout: float = 0.15,
        hidden_dim: int = 256,
        mixture_components: int = 3,
        direction_margin: float = 0.0,
        use_tss_distance: bool = True,
        use_maf: bool = True,
        use_effect_head: bool = True,
        use_uncertainty_head: bool = True,
        allele_distribution_temperature: float = 1.0,
        allele_distribution_delta: float = 1e-6,
        allele_utility_probability_power: float = 1.0,
        allele_utility_magnitude_power: float = 0.0,
        sigma_min: float = 1e-4,
        sigma_max: float | None = None,
        use_gene_id_embedding: bool = False,
        gene_hash_buckets: int = 8192,
        gene_embedding_dim: int = 32,
        **_: object,
    ) -> None:
        super().__init__()
        self.sequence_encoder = SequenceEncoder(conv_channels, conv_layers, kernel_size, dropout)
        self.ref_embedding = nn.Embedding(len(BASE_TO_IDX), embedding_dim)
        self.alt_embedding = nn.Embedding(len(BASE_TO_IDX), embedding_dim)
        self.mixture_components = int(mixture_components)
        if self.mixture_components <= 0:
            raise ValueError("mixture_components must be positive.")
        self.direction_margin = float(direction_margin)
        self.use_tss_distance = bool(use_tss_distance)
        self.use_maf = bool(use_maf)
        self.use_effect_head = bool(use_effect_head)
        self.use_uncertainty_head = bool(use_uncertainty_head)
        self.allele_distribution_temperature = float(allele_distribution_temperature)
        self.allele_distribution_delta = float(allele_distribution_delta)
        self.allele_utility_probability_power = float(allele_utility_probability_power)
        self.allele_utility_magnitude_power = float(allele_utility_magnitude_power)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max) if sigma_max is not None else None
        self.use_gene_id_embedding = bool(use_gene_id_embedding)
        self.gene_hash_buckets = int(gene_hash_buckets)
        self.gene_embedding_dim = int(gene_embedding_dim)
        self.gene_embedding = (
            nn.Embedding(self.gene_hash_buckets, self.gene_embedding_dim) if self.use_gene_id_embedding else None
        )

        covariate_dim = sum(
            [
                1 if self.use_tss_distance else 0,
                1 if self.use_maf else 0,
            ]
        )
        pair_dim = self.sequence_encoder.output_dim * 6 + embedding_dim * 2 + covariate_dim
        if self.use_gene_id_embedding:
            pair_dim += self.gene_embedding_dim
        self.pair_mlp = nn.Sequential(
            nn.Linear(pair_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.rho_head = nn.Linear(hidden_dim, self.mixture_components)
        self.mu_head = nn.Linear(hidden_dim, self.mixture_components)
        self.raw_tau_head = nn.Linear(hidden_dim, self.mixture_components)
        self._initialize_mixture_biases()

    def _initialize_mixture_biases(self) -> None:
        """Start K=3 near zero/positive/negative regimes to reduce early label switching."""
        with torch.no_grad():
            self.rho_head.bias.zero_()
            self.mu_head.bias.zero_()
            if self.mixture_components >= 3:
                self.mu_head.bias[0] = 0.0
                self.mu_head.bias[1] = 0.1
                self.mu_head.bias[2] = -0.1

    @staticmethod
    def _mutate_center(ref_sequence: torch.Tensor, alt_abs_idx: torch.Tensor) -> torch.Tensor:
        """Build candidate windows by replacing only the variant-position base."""
        mutated = ref_sequence.clone()
        center = mutated.shape[-1] // 2
        mutated[:, :, center] = 0.0
        mutated[torch.arange(mutated.shape[0], device=mutated.device), alt_abs_idx, center] = 1.0
        return mutated

    def _pair_features(
        self,
        ref_sequence: torch.Tensor,
        alt_sequence: torch.Tensor,
        ref_idx: torch.Tensor,
        alt_abs_idx: torch.Tensor,
        tss_distance_feat: torch.Tensor | None = None,
        maf_feat: torch.Tensor | None = None,
        gene_hash_idx: torch.Tensor | None = None,
        precomputed_ref_map: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Create Eq. 16 pair features from sequence encodings, allele embeddings, and covariates."""
        # Encode reference and alternative with the same network to make effects comparable.
        ref_hidden_map = precomputed_ref_map if precomputed_ref_map is not None else self.sequence_encoder.forward_map(ref_sequence)
        alt_hidden_map = self.sequence_encoder.forward_map(alt_sequence)
        center = ref_hidden_map.shape[-1] // 2

        # Use both global window summaries and center-locus states because the mutation is localized.
        ref_hidden = self.sequence_encoder.pool(ref_hidden_map).squeeze(-1)
        alt_hidden = self.sequence_encoder.pool(alt_hidden_map).squeeze(-1)
        ref_center = ref_hidden_map[:, :, center]
        alt_center = alt_hidden_map[:, :, center]
        allele_features = torch.cat([self.ref_embedding(ref_idx), self.alt_embedding(alt_abs_idx)], dim=-1)

        features = [
            ref_hidden,
            alt_hidden,
            alt_hidden - ref_hidden,
            ref_center,
            alt_center,
            alt_center - ref_center,
            allele_features,
        ]
        if self.use_tss_distance:
            if tss_distance_feat is None:
                raise ValueError("tss_distance_feat is required when use_tss_distance=true.")
            features.append(tss_distance_feat.view(-1, 1))
        if self.use_maf:
            if maf_feat is None:
                raise ValueError("maf_feat is required when use_maf=true.")
            features.append(maf_feat.view(-1, 1))
        if self.use_gene_id_embedding:
            if self.gene_embedding is None or gene_hash_idx is None:
                raise ValueError("gene_hash_idx is required when use_gene_id_embedding=true.")
            features.append(self.gene_embedding(gene_hash_idx.view(-1)))
        return torch.cat(features, dim=-1)

    def _mixture_from_hidden(self, hidden: torch.Tensor) -> dict[str, torch.Tensor]:
        """Map pair hidden states to mixture weights, latent means, and latent scales."""
        # rho parameterizes the latent regime gate from Eq. 3.
        component_logits = self.rho_head(hidden)
        rho = torch.softmax(component_logits, dim=-1)

        # mu and tau parameterize the latent effect distribution from Eq. 5.
        mu = self.mu_head(hidden)
        raw_tau = self.raw_tau_head(hidden)
        tau = self.sigma_min + F.softplus(raw_tau)
        if self.sigma_max is not None:
            tau = tau.clamp(min=self.sigma_min, max=self.sigma_max)
        return {"component_logits": component_logits, "rho": rho, "mu_components": mu, "tau_components": tau, "raw_tau": raw_tau}

    def _direction_from_mixture(
        self,
        rho: torch.Tensor,
        mu: torch.Tensor,
        tau: torch.Tensor,
        upper_threshold: torch.Tensor | float,
        lower_threshold: torch.Tensor | float,
    ) -> dict[str, torch.Tensor]:
        """Derive Eq. 12-13 probabilities and Eq. 24 expected positive magnitudes."""
        upper = torch.as_tensor(upper_threshold, device=mu.device, dtype=mu.dtype)
        lower = torch.as_tensor(lower_threshold, device=mu.device, dtype=mu.dtype)
        while upper.ndim < mu.ndim:
            upper = upper.unsqueeze(-1)
        while lower.ndim < mu.ndim:
            lower = lower.unsqueeze(-1)

        # Direction probabilities integrate over latent beta instead of thresholding a point estimate.
        z_up = (mu - upper) / tau.clamp_min(1e-8)
        z_down = (lower - mu) / tau.clamp_min(1e-8)
        p_up_components = _normal_cdf(z_up)
        p_down_components = _normal_cdf(z_down)
        q_up = (rho * p_up_components).sum(dim=-1)
        q_down = (rho * p_down_components).sum(dim=-1)

        # Expected margin utility has a closed form for each Gaussian component.
        m_up_components = (mu - upper) * _normal_cdf(z_up) + tau * _normal_pdf(z_up)
        m_down_components = (lower - mu) * _normal_cdf(z_down) + tau * _normal_pdf(z_down)
        m_up = (rho * m_up_components).sum(dim=-1).clamp_min(0.0)
        m_down = (rho * m_down_components).sum(dim=-1).clamp_min(0.0)
        return {"q_up": q_up, "q_down": q_down, "m_up": m_up, "m_down": m_down}

    def pair_outputs(
        self,
        ref_sequence: torch.Tensor,
        alt_sequence: torch.Tensor,
        ref_idx: torch.Tensor,
        alt_abs_idx: torch.Tensor,
        tss_distance_feat: torch.Tensor | None = None,
        maf_feat: torch.Tensor | None = None,
        gene_hash_idx: torch.Tensor | None = None,
        upper_threshold: torch.Tensor | float | None = None,
        lower_threshold: torch.Tensor | float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return mixture and direction quantities for the observed alternative allele."""
        features = self._pair_features(
            ref_sequence,
            alt_sequence,
            ref_idx,
            alt_abs_idx,
            tss_distance_feat,
            maf_feat,
            gene_hash_idx,
        )
        hidden = self.pair_mlp(features)
        mixture = self._mixture_from_hidden(hidden)
        direction = self._direction_from_mixture(
            mixture["rho"],
            mixture["mu_components"],
            mixture["tau_components"],
            self.direction_margin if upper_threshold is None else upper_threshold,
            -self.direction_margin if lower_threshold is None else lower_threshold,
        )
        # The mixture mean is retained for regression-style diagnostics only.
        mu_mean = (mixture["rho"] * mixture["mu_components"]).sum(dim=-1)
        tau_mean = (mixture["rho"] * mixture["tau_components"]).sum(dim=-1)
        return {**mixture, **direction, "mu": mu_mean, "sigma": tau_mean}

    def candidate_outputs(
        self,
        ref_sequence: torch.Tensor,
        ref_idx: torch.Tensor,
        tss_distance_feat: torch.Tensor | None = None,
        maf_feat: torch.Tensor | None = None,
        gene_hash_idx: torch.Tensor | None = None,
        upper_threshold: torch.Tensor | float | None = None,
        lower_threshold: torch.Tensor | float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Enumerate all three admissible alternatives and score each with the mixture head."""
        batch_size, _, length = ref_sequence.shape
        alt_indices = alternative_indices(ref_idx)
        flat_alt = alt_indices.reshape(-1)
        flat_ref_sequence = ref_sequence.unsqueeze(1).expand(batch_size, 3, 4, length).reshape(batch_size * 3, 4, length)
        flat_alt_sequence = self._mutate_center(flat_ref_sequence, flat_alt)
        flat_ref_idx = ref_idx.unsqueeze(1).expand(batch_size, 3).reshape(-1)

        # Deployment-available covariates are copied to each candidate allele for the same locus.
        flat_tss_distance_feat = (
            tss_distance_feat.unsqueeze(1).expand(batch_size, 3).reshape(-1) if tss_distance_feat is not None else None
        )
        flat_maf_feat = maf_feat.unsqueeze(1).expand(batch_size, 3).reshape(-1) if maf_feat is not None else None
        flat_gene_hash_idx = (
            gene_hash_idx.unsqueeze(1).expand(batch_size, 3).reshape(-1) if gene_hash_idx is not None else None
        )

        # Compute the reference map once, then broadcast it to candidate rows.
        ref_hidden_map = self.sequence_encoder.forward_map(ref_sequence)
        flat_ref_hidden_map = ref_hidden_map.unsqueeze(1).expand(batch_size, 3, -1, -1).reshape(
            batch_size * 3,
            ref_hidden_map.shape[1],
            ref_hidden_map.shape[2],
        )
        features = self._pair_features(
            flat_ref_sequence,
            flat_alt_sequence,
            flat_ref_idx,
            flat_alt,
            flat_tss_distance_feat,
            flat_maf_feat,
            flat_gene_hash_idx,
            precomputed_ref_map=flat_ref_hidden_map,
        )
        hidden = self.pair_mlp(features)
        mixture = self._mixture_from_hidden(hidden)

        candidate_upper = self.direction_margin if upper_threshold is None else upper_threshold
        candidate_lower = -self.direction_margin if lower_threshold is None else lower_threshold
        if isinstance(candidate_upper, torch.Tensor):
            if candidate_upper.ndim == 0:
                candidate_upper = candidate_upper.expand(batch_size * 3)
            else:
                candidate_upper = candidate_upper.view(-1, 1).expand(batch_size, 3).reshape(-1)
        if isinstance(candidate_lower, torch.Tensor):
            if candidate_lower.ndim == 0:
                candidate_lower = candidate_lower.expand(batch_size * 3)
            else:
                candidate_lower = candidate_lower.view(-1, 1).expand(batch_size, 3).reshape(-1)
        direction = self._direction_from_mixture(
            mixture["rho"],
            mixture["mu_components"],
            mixture["tau_components"],
            candidate_upper,
            candidate_lower,
        )
        mu_mean = (mixture["rho"] * mixture["mu_components"]).sum(dim=-1)
        tau_mean = (mixture["rho"] * mixture["tau_components"]).sum(dim=-1)

        # Restore candidate tensors to [batch, 3, ...] for losses, metrics, and inference.
        return {
            "alt_indices": alt_indices,
            "rho": mixture["rho"].view(batch_size, 3, self.mixture_components),
            "mu_components": mixture["mu_components"].view(batch_size, 3, self.mixture_components),
            "tau_components": mixture["tau_components"].view(batch_size, 3, self.mixture_components),
            "raw_tau": mixture["raw_tau"].view(batch_size, 3, self.mixture_components),
            "component_logits": mixture["component_logits"].view(batch_size, 3, self.mixture_components),
            "p_up_candidates": direction["q_up"].view(batch_size, 3),
            "p_down_candidates": direction["q_down"].view(batch_size, 3),
            "m_up_candidates": direction["m_up"].view(batch_size, 3),
            "m_down_candidates": direction["m_down"].view(batch_size, 3),
            "mu": mu_mean.view(batch_size, 3),
            "sigma": tau_mean.view(batch_size, 3),
        }

    def conditional_distribution(
        self,
        p_up_candidates: torch.Tensor,
        p_down_candidates: torch.Tensor,
        m_up_candidates: torch.Tensor,
        m_down_candidates: torch.Tensor,
        condition_idx: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Convert candidate evidence into Eq. 26 entropy-regularized allele probabilities."""
        condition_is_up = condition_idx.view(-1, 1).bool()
        probability = torch.where(condition_is_up, p_up_candidates, p_down_candidates)
        magnitude = torch.where(condition_is_up, m_up_candidates, m_down_candidates)
        probability = probability.clamp_min(self.allele_distribution_delta)
        magnitude = magnitude.clamp_min(self.allele_distribution_delta)
        utility = probability.pow(self.allele_utility_probability_power) * magnitude.pow(self.allele_utility_magnitude_power)
        posterior = torch.softmax(
            torch.log(utility.clamp_min(self.allele_distribution_delta))
            / max(self.allele_distribution_temperature, 1e-6),
            dim=-1,
        )
        return {"condition_evidence": probability, "condition_magnitude": magnitude, "posterior": posterior}

    def forward(
        self,
        ref_sequence: torch.Tensor,
        alt_sequence: torch.Tensor,
        ref_idx: torch.Tensor,
        alt_abs_idx: torch.Tensor,
        tss_distance_feat: torch.Tensor | None = None,
        maf_feat: torch.Tensor | None = None,
        gene_hash_idx: torch.Tensor | None = None,
        condition_idx: torch.Tensor | None = None,
        alt_idx: torch.Tensor | None = None,
        beta_mean: torch.Tensor | float | None = None,
        beta_std: torch.Tensor | float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run observed-pair scoring and candidate enumeration for one training batch."""
        # Convert biological thresholds to the standardized beta scale when needed.
        upper_threshold: torch.Tensor | float = self.direction_margin
        lower_threshold: torch.Tensor | float = -self.direction_margin
        if beta_mean is not None and beta_std is not None:
            mean = torch.as_tensor(beta_mean, device=ref_sequence.device, dtype=ref_sequence.dtype)
            std = torch.as_tensor(beta_std, device=ref_sequence.device, dtype=ref_sequence.dtype).clamp_min(1e-8)
            gamma = torch.as_tensor(self.direction_margin, device=ref_sequence.device, dtype=ref_sequence.dtype)
            upper_threshold = (gamma - mean) / std
            lower_threshold = (-gamma - mean) / std

        candidates = self.candidate_outputs(
            ref_sequence,
            ref_idx,
            tss_distance_feat,
            maf_feat,
            gene_hash_idx,
            upper_threshold=upper_threshold,
            lower_threshold=lower_threshold,
        )
        outputs: dict[str, torch.Tensor | bool] = {
            **candidates,
            "effect_head_enabled": True,
            "uncertainty_head_enabled": True,
        }

        # Gather the observed alternative from the enumerated candidate set for Eq. 7 and Eq. 19.
        if alt_idx is not None:
            gather_index = alt_idx.view(-1, 1)
            gather_component = alt_idx.view(-1, 1, 1).expand(-1, 1, self.mixture_components)
            outputs["observed_rho"] = outputs["rho"].gather(1, gather_component).squeeze(1)
            outputs["observed_mu_components"] = outputs["mu_components"].gather(1, gather_component).squeeze(1)
            outputs["observed_tau_components"] = outputs["tau_components"].gather(1, gather_component).squeeze(1)
            outputs["observed_raw_tau"] = outputs["raw_tau"].gather(1, gather_component).squeeze(1)
            outputs["observed_p_up"] = outputs["p_up_candidates"].gather(1, gather_index).squeeze(1)
            outputs["observed_p_down"] = outputs["p_down_candidates"].gather(1, gather_index).squeeze(1)
            outputs["observed_m_up"] = outputs["m_up_candidates"].gather(1, gather_index).squeeze(1)
            outputs["observed_m_down"] = outputs["m_down_candidates"].gather(1, gather_index).squeeze(1)
            outputs["observed_mu"] = outputs["mu"].gather(1, gather_index).squeeze(1)
            outputs["observed_sigma"] = outputs["sigma"].gather(1, gather_index).squeeze(1)
        else:
            observed = self.pair_outputs(
                ref_sequence,
                alt_sequence,
                ref_idx,
                alt_abs_idx,
                tss_distance_feat,
                maf_feat,
                gene_hash_idx,
                upper_threshold=upper_threshold,
                lower_threshold=lower_threshold,
            )
            outputs["observed_rho"] = observed["rho"]
            outputs["observed_mu_components"] = observed["mu_components"]
            outputs["observed_tau_components"] = observed["tau_components"]
            outputs["observed_raw_tau"] = observed["raw_tau"]
            outputs["observed_p_up"] = observed["q_up"]
            outputs["observed_p_down"] = observed["q_down"]
            outputs["observed_m_up"] = observed["m_up"]
            outputs["observed_m_down"] = observed["m_down"]
            outputs["observed_mu"] = observed["mu"]
            outputs["observed_sigma"] = observed["sigma"]

        # Expose a compatibility logit for older progress/diagnostic code.
        outputs["observed_direction_logit"] = torch.logit(outputs["observed_p_up"].clamp(1e-6, 1.0 - 1e-6))
        outputs["direction_logit"] = outputs["observed_direction_logit"]
        if condition_idx is not None:
            outputs.update(
                self.conditional_distribution(
                    outputs["p_up_candidates"],
                    outputs["p_down_candidates"],
                    outputs["m_up_candidates"],
                    outputs["m_down_candidates"],
                    condition_idx,
                )
            )

        # Convert latent-effect diagnostics back to the original beta scale for reports.
        if beta_mean is not None and beta_std is not None:
            mean = torch.as_tensor(beta_mean, device=outputs["observed_mu"].device, dtype=outputs["observed_mu"].dtype)
            std = torch.as_tensor(beta_std, device=outputs["observed_mu"].device, dtype=outputs["observed_mu"].dtype).clamp_min(1e-8)
            outputs["observed_mu_original"] = outputs["observed_mu"] * std + mean
            outputs["mu_original"] = outputs["mu"] * std.view(-1, 1) + mean.view(-1, 1)
            outputs["sigma_original"] = outputs["sigma"] * std.view(-1, 1)
        else:
            outputs["observed_mu_original"] = outputs["observed_mu"]
            outputs["mu_original"] = outputs["mu"]
            outputs["sigma_original"] = outputs["sigma"]
        return outputs


ConditionalAlleleSimplexModel = StagedConditionalEQTLModel
