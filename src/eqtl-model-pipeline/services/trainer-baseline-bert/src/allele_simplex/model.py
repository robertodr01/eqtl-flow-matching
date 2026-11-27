"""Transformer baseline Gaussian model from ``Baseline formulation (1).pdf``."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from allele_simplex.constants import BASE_TO_IDX

SQRT_2 = math.sqrt(2.0)


def alternative_indices(ref_idx: torch.Tensor) -> torch.Tensor:
    """Return absolute allele indices with shape ``[batch, 3]`` excluding each reference."""
    bases = torch.arange(4, device=ref_idx.device).view(1, 4).expand(ref_idx.shape[0], 4)
    return bases[bases != ref_idx.view(-1, 1)].view(ref_idx.shape[0], 3)


def _normal_cdf(value: torch.Tensor) -> torch.Tensor:
    """Evaluate the standard normal CDF on CUDA, MPS, and CPU."""
    return 0.5 * (1.0 + torch.erf(value / SQRT_2))


class SequenceEncoder(nn.Module):
    """Compact BERT-like DNA encoder for sequence windows."""

    def __init__(
        self,
        channels: int = 128,
        layers: int = 4,
        kernel_size: int = 9,
        dropout: float = 0.15,
        input_channels: int = 4,
    ) -> None:
        super().__init__()
        del kernel_size, input_channels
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
        """Return per-position hidden states."""
        tokens = sequence.argmax(dim=1)
        hidden = self.token_embedding(tokens)
        hidden = self.input_norm(hidden + self._sinusoidal_position(sequence.shape[-1], sequence.device, hidden.dtype))
        return self.network(hidden).transpose(1, 2)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        """Return one pooled representation per sequence window."""
        return self.pool(self.forward_map(sequence)).squeeze(-1)


class BaselineGaussianEQTLModel(nn.Module):
    """Direct ``mu``/``sigma`` predictor plus Gaussian condition posterior."""

    def __init__(
        self,
        embedding_dim: int = 16,
        conv_channels: int = 128,
        conv_layers: int = 4,
        kernel_size: int = 9,
        dropout: float = 0.15,
        hidden_dim: int = 256,
        sigma_min: float = 1e-4,
        sigma_max: float | None = None,
        use_gene_id_embedding: bool = True,
        gene_hash_buckets: int = 4096,
        gene_embedding_dim: int = 16,
        **_: object,
    ) -> None:
        super().__init__()
        self.sequence_encoder = SequenceEncoder(conv_channels, conv_layers, kernel_size, dropout)
        self.ref_embedding = nn.Embedding(len(BASE_TO_IDX), embedding_dim)
        self.alt_embedding = nn.Embedding(len(BASE_TO_IDX), embedding_dim)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max) if sigma_max is not None else None
        self.use_gene_id_embedding = bool(use_gene_id_embedding)
        self.gene_hash_buckets = int(gene_hash_buckets)
        self.gene_embedding_dim = int(gene_embedding_dim)
        self.gene_embedding = (
            nn.Embedding(self.gene_hash_buckets, self.gene_embedding_dim) if self.use_gene_id_embedding else None
        )
        pair_dim = self.sequence_encoder.output_dim * 6 + embedding_dim * 2
        if self.use_gene_id_embedding:
            pair_dim += self.gene_embedding_dim
        self.pair_mlp = nn.Sequential(
            nn.Linear(pair_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.mu_head = nn.Linear(hidden_dim, 1)
        self.raw_sigma_head = nn.Linear(hidden_dim, 1)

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
        gene_hash_idx: torch.Tensor | None = None,
        precomputed_ref_map: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Create pair features from sequence encodings, alleles, and gene context."""
        ref_hidden_map = precomputed_ref_map if precomputed_ref_map is not None else self.sequence_encoder.forward_map(ref_sequence)
        alt_hidden_map = self.sequence_encoder.forward_map(alt_sequence)
        center = ref_hidden_map.shape[-1] // 2
        ref_hidden = self.sequence_encoder.pool(ref_hidden_map).squeeze(-1)
        alt_hidden = self.sequence_encoder.pool(alt_hidden_map).squeeze(-1)
        ref_center = ref_hidden_map[:, :, center]
        alt_center = alt_hidden_map[:, :, center]
        features = [
            ref_hidden,
            alt_hidden,
            alt_hidden - ref_hidden,
            ref_center,
            alt_center,
            alt_center - ref_center,
            torch.cat([self.ref_embedding(ref_idx), self.alt_embedding(alt_abs_idx)], dim=-1),
        ]
        if self.use_gene_id_embedding:
            if self.gene_embedding is None or gene_hash_idx is None:
                raise ValueError("gene_hash_idx is required when use_gene_id_embedding=true.")
            features.append(self.gene_embedding(gene_hash_idx.view(-1)))
        return torch.cat(features, dim=-1)

    def _gaussian_from_features(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        """Predict direct Gaussian parameters for beta."""
        hidden = self.pair_mlp(features)
        mu = self.mu_head(hidden).squeeze(-1)
        raw_sigma = self.raw_sigma_head(hidden).squeeze(-1)
        sigma = self.sigma_min + F.softplus(raw_sigma)
        if self.sigma_max is not None:
            sigma = sigma.clamp(min=self.sigma_min, max=self.sigma_max)
        return {"mu": mu, "sigma": sigma, "raw_sigma": raw_sigma}

    @staticmethod
    def _condition_probabilities(mu: torch.Tensor, sigma: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute Eq. 10-11 condition probabilities from the Gaussian predictor."""
        ratio = mu / sigma.clamp_min(1e-8)
        return {"p_up": _normal_cdf(ratio), "p_down": _normal_cdf(-ratio)}

    def pair_outputs(
        self,
        ref_sequence: torch.Tensor,
        alt_sequence: torch.Tensor,
        ref_idx: torch.Tensor,
        alt_abs_idx: torch.Tensor,
        gene_hash_idx: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return Gaussian and direction quantities for the observed alternative."""
        features = self._pair_features(ref_sequence, alt_sequence, ref_idx, alt_abs_idx, gene_hash_idx)
        gaussian = self._gaussian_from_features(features)
        direction = self._condition_probabilities(gaussian["mu"], gaussian["sigma"])
        return {**gaussian, **direction}

    def candidate_outputs(
        self,
        ref_sequence: torch.Tensor,
        ref_idx: torch.Tensor,
        gene_hash_idx: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Enumerate all admissible alternatives and score each candidate allele."""
        batch_size, _, length = ref_sequence.shape
        alt_indices = alternative_indices(ref_idx)
        flat_alt = alt_indices.reshape(-1)
        flat_ref_sequence = ref_sequence.unsqueeze(1).expand(batch_size, 3, 4, length).reshape(batch_size * 3, 4, length)
        flat_alt_sequence = self._mutate_center(flat_ref_sequence, flat_alt)
        flat_ref_idx = ref_idx.unsqueeze(1).expand(batch_size, 3).reshape(-1)
        flat_gene_hash_idx = (
            gene_hash_idx.unsqueeze(1).expand(batch_size, 3).reshape(-1) if gene_hash_idx is not None else None
        )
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
            flat_gene_hash_idx,
            precomputed_ref_map=flat_ref_hidden_map,
        )
        gaussian = self._gaussian_from_features(features)
        direction = self._condition_probabilities(gaussian["mu"], gaussian["sigma"])
        return {
            "alt_indices": alt_indices,
            "mu": gaussian["mu"].view(batch_size, 3),
            "sigma": gaussian["sigma"].view(batch_size, 3),
            "raw_sigma": gaussian["raw_sigma"].view(batch_size, 3),
            "p_up_candidates": direction["p_up"].view(batch_size, 3),
            "p_down_candidates": direction["p_down"].view(batch_size, 3),
        }

    @staticmethod
    def conditional_distribution(
        p_up_candidates: torch.Tensor,
        p_down_candidates: torch.Tensor,
        condition_idx: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute Eq. 12 posterior over alleles under the requested condition."""
        condition_is_up = condition_idx.view(-1, 1).bool()
        evidence = torch.where(condition_is_up, p_up_candidates, p_down_candidates).clamp_min(1e-8)
        posterior = evidence / evidence.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return {"condition_evidence": evidence, "posterior": posterior}

    def forward(
        self,
        ref_sequence: torch.Tensor,
        alt_sequence: torch.Tensor,
        ref_idx: torch.Tensor,
        alt_abs_idx: torch.Tensor,
        gene_hash_idx: torch.Tensor | None = None,
        condition_idx: torch.Tensor | None = None,
        alt_idx: torch.Tensor | None = None,
        beta_mean: torch.Tensor | float | None = None,
        beta_std: torch.Tensor | float | None = None,
        **_: object,
    ) -> dict[str, torch.Tensor]:
        """Run observed-pair scoring and candidate enumeration for one batch."""
        candidates = self.candidate_outputs(ref_sequence, ref_idx, gene_hash_idx)
        outputs: dict[str, torch.Tensor | bool] = {
            **candidates,
            "effect_head_enabled": True,
            "uncertainty_head_enabled": True,
        }
        if alt_idx is not None:
            gather_index = alt_idx.view(-1, 1)
            outputs["observed_mu"] = outputs["mu"].gather(1, gather_index).squeeze(1)
            outputs["observed_sigma"] = outputs["sigma"].gather(1, gather_index).squeeze(1)
            outputs["observed_raw_sigma"] = outputs["raw_sigma"].gather(1, gather_index).squeeze(1)
            outputs["observed_p_up"] = outputs["p_up_candidates"].gather(1, gather_index).squeeze(1)
            outputs["observed_p_down"] = outputs["p_down_candidates"].gather(1, gather_index).squeeze(1)
        else:
            observed = self.pair_outputs(ref_sequence, alt_sequence, ref_idx, alt_abs_idx, gene_hash_idx)
            outputs["observed_mu"] = observed["mu"]
            outputs["observed_sigma"] = observed["sigma"]
            outputs["observed_raw_sigma"] = observed["raw_sigma"]
            outputs["observed_p_up"] = observed["p_up"]
            outputs["observed_p_down"] = observed["p_down"]
        outputs["direction_logit"] = torch.logit(outputs["observed_p_up"].clamp(1e-6, 1.0 - 1e-6))
        if condition_idx is not None:
            outputs.update(self.conditional_distribution(outputs["p_up_candidates"], outputs["p_down_candidates"], condition_idx))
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


ConditionalAlleleSimplexModel = BaselineGaussianEQTLModel
