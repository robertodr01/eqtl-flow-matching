"""PyTorch dataset and collation for sequence-window eQTL examples."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from allele_simplex.constants import BASE_TO_IDX, CONDITION_TO_IDX

DATASET_COLUMNS = [
    "variant_id",
    "gene_id",
    "ref",
    "alt",
    "alt_idx",
    "ref_seq",
    "alt_seq",
    "tss_distance",
    "maf",
    "beta",
    "slope_se",
    "effective_slope_se",
    "condition",
    "neg_log_p",
    "split",
]

REQUIRED_STAGED_COLUMNS = {"ref_seq", "alt_seq", "effective_slope_se"}


def stable_gene_hash_index(gene_id: str, buckets: int) -> int:
    """Map a gene identifier to a deterministic embedding bucket."""
    digest = hashlib.sha1(gene_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) % buckets


def one_hot_sequence(sequence: str) -> np.ndarray:
    """Convert an A/C/G/T string into a float32 array with shape [4, length]."""
    encoded = np.zeros((4, len(sequence)), dtype=np.float32)
    for position, base in enumerate(sequence):
        encoded[BASE_TO_IDX[base], position] = 1.0
    return encoded

@dataclass(frozen=True)
class DatasetStats:
    """Basic dataset metadata needed to instantiate the model safely."""

    sequence_length: int
    rows: int


class EQTLWindowDataset(Dataset):
    """Dataset of observed GTEx variant-gene effects with real reference windows."""

    def __init__(
        self,
        parquet_path: str | Path,
        split: str | Sequence[str],
        confidence_weight: str = "inverse_variance",
        max_confidence_weight: float | None = 20.0,
        confidence_weight_alpha: float = 1.0,
        standardize_beta: bool = False,
        beta_mean: float = 0.0,
        beta_std: float = 1.0,
        tss_distance_mean: float = 0.0,
        tss_distance_std: float = 1.0,
        maf_mean: float = 0.0,
        maf_std: float = 1.0,
        gene_hash_buckets: int = 8192,
    ) -> None:
        self.parquet_path = Path(parquet_path)
        available_columns = set(pq.read_schema(self.parquet_path).names)
        missing_staged_columns = sorted(REQUIRED_STAGED_COLUMNS - available_columns)
        if missing_staged_columns:
            raise ValueError(
                f"Prepared dataset is missing staged trainer columns {missing_staged_columns}. "
                "Regenerate it through scripts/run_pipeline.py prep using configs/prep/eda.yaml."
            )
        columns = [column for column in DATASET_COLUMNS if column in available_columns]
        self.frame = pd.read_parquet(self.parquet_path, columns=columns)
        splits = [split] if isinstance(split, str) else list(split)
        self.frame = self.frame.loc[self.frame["split"].isin(splits)].reset_index(drop=True)
        if self.frame.empty:
            raise ValueError(f"No rows for split={splits!r} in {self.parquet_path}.")
        self.confidence_weight = confidence_weight
        self.max_confidence_weight = max_confidence_weight
        self.confidence_weight_alpha = float(confidence_weight_alpha)
        self.standardize_beta = bool(standardize_beta)
        self.beta_mean = float(beta_mean)
        self.beta_std = max(float(beta_std), 1e-8)
        self.tss_distance_mean = float(tss_distance_mean)
        self.tss_distance_std = max(float(tss_distance_std), 1e-8)
        self.maf_mean = float(maf_mean)
        self.maf_std = max(float(maf_std), 1e-8)
        self.gene_hash_buckets = int(gene_hash_buckets)
        self.sequence_length = len(self.frame.loc[0, "ref_seq"])

    def __len__(self) -> int:
        return len(self.frame)

    @property
    def stats(self) -> DatasetStats:
        return DatasetStats(sequence_length=self.sequence_length, rows=len(self))

    def __getitem__(self, index: int) -> dict:
        row = self.frame.iloc[index]
        beta_original = float(row["beta"])
        beta = (beta_original - self.beta_mean) / self.beta_std if self.standardize_beta else beta_original
        raw_beta_se = float(row["slope_se"])
        effective_beta_se = (
            float(row["effective_slope_se"])
            if "effective_slope_se" in row and pd.notna(row["effective_slope_se"])
            else raw_beta_se
        )
        beta_se = effective_beta_se / self.beta_std if self.standardize_beta else effective_beta_se
        tss_distance = float(row["tss_distance"]) if "tss_distance" in row and pd.notna(row["tss_distance"]) else 0.0
        tss_distance_log = float(np.sign(tss_distance) * np.log1p(abs(tss_distance)))
        tss_distance_feat = (tss_distance_log - self.tss_distance_mean) / self.tss_distance_std
        maf = float(row["maf"]) if "maf" in row and pd.notna(row["maf"]) else 0.0
        maf_feat = (maf - self.maf_mean) / self.maf_std
        ref_sequence = row["ref_seq"] if "ref_seq" in row and pd.notna(row["ref_seq"]) else row["sequence"]
        alt_sequence = row["alt_seq"] if "alt_seq" in row and pd.notna(row["alt_seq"]) else ref_sequence
        weight = 1.0
        if self.confidence_weight in (None, "none"):
            weight = 1.0
        elif self.confidence_weight == "neg_log_p":
            weight = float(row["neg_log_p"])
            if self.max_confidence_weight is not None:
                weight = min(weight, float(self.max_confidence_weight))
        elif self.confidence_weight == "inverse_variance":
            weight = (1.0 / (effective_beta_se**2 + 1e-8)) ** self.confidence_weight_alpha
            if self.max_confidence_weight is not None:
                weight = min(weight, float(self.max_confidence_weight))
        else:
            raise ValueError(f"Unsupported confidence_weight: {self.confidence_weight}")
        return {
            "ref_sequence": one_hot_sequence(ref_sequence),
            "alt_sequence": one_hot_sequence(alt_sequence),
            "ref_idx": BASE_TO_IDX[row["ref"]],
            "alt_abs_idx": BASE_TO_IDX[row["alt"]],
            "alt_idx": int(row["alt_idx"]),
            "condition_idx": CONDITION_TO_IDX[row["condition"]],
            "tss_distance_feat": float(tss_distance_feat),
            "maf_feat": float(maf_feat),
            "beta": float(beta),
            "beta_original": beta_original,
            "beta_se": float(beta_se),
            "beta_se_original": raw_beta_se,
            "weight": float(weight),
            "gene_hash_idx": stable_gene_hash_index(str(row["gene_id"]), self.gene_hash_buckets),
            "variant_id": row["variant_id"],
            "gene_id": row["gene_id"],
            "ref": row["ref"],
            "alt": row["alt"],
            "condition": row["condition"],
        }


def collate_eqtl_batch(items: list[dict]) -> dict:
    """Collate examples while preserving identifiers for evaluation exports."""
    tensor_keys = {
        "ref_sequence": torch.float32,
        "alt_sequence": torch.float32,
        "ref_idx": torch.long,
        "alt_abs_idx": torch.long,
        "alt_idx": torch.long,
        "condition_idx": torch.long,
        "tss_distance_feat": torch.float32,
        "maf_feat": torch.float32,
        "beta": torch.float32,
        "beta_original": torch.float32,
        "beta_se": torch.float32,
        "beta_se_original": torch.float32,
        "weight": torch.float32,
        "gene_hash_idx": torch.long,
    }
    batch: dict = {}
    for key, dtype in tensor_keys.items():
        values = [item[key] for item in items]
        batch[key] = torch.as_tensor(
            np.stack(values) if key in {"ref_sequence", "alt_sequence"} else values,
            dtype=dtype,
        )
    for key in ["variant_id", "gene_id", "ref", "alt", "condition"]:
        batch[key] = [item[key] for item in items]
    return batch
