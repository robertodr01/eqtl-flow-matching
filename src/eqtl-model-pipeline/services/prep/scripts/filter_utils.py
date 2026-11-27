from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from prep_common import top_weight_share


def include_chromosome_filter(eqtl: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Optionally restrict dataset generation to explicitly selected chromosomes."""
    include_chromosomes = config["data"].get("include_chromosomes")
    if not include_chromosomes:
        return eqtl
    allowed = {str(chrom) for chrom in include_chromosomes}
    filtered = eqtl.loc[eqtl["chrom"].isin(allowed)].copy()
    print(f"Rows after include_chromosomes filtering ({sorted(allowed)}): {len(filtered):,}", flush=True)
    return filtered


def normalize_ccre_value(value: object) -> str:
    return str(value).strip().lower()


def matches_ccre_filter(value: object, allowed_values: set[str]) -> bool:
    if pd.isna(value):
        return False
    normalized = normalize_ccre_value(value)
    if not normalized:
        return False
    if normalized in allowed_values:
        return True
    tokens = [token.strip().lower() for token in re.split(r"[;,|]", str(value)) if token.strip()]
    return any(token in allowed_values for token in tokens)


def filter_to_ccre_overlaps(eqtl: pd.DataFrame, ccre_bed_file: str | None) -> pd.DataFrame:
    """Keep variants overlapping cCRE intervals when a BED file is configured."""
    if not ccre_bed_file:
        return eqtl
    ccre_path = Path(ccre_bed_file)
    if not ccre_path.exists():
        raise FileNotFoundError(f"Configured cCRE BED file does not exist: {ccre_path}")
    ccre = pd.read_csv(
        ccre_path,
        sep="\t",
        header=None,
        usecols=[0, 1, 2],
        names=["chrom", "start", "end"],
    )
    kept_indices: list[np.ndarray] = []
    for chrom, variants in eqtl.groupby("chrom", sort=False):
        intervals = ccre.loc[ccre["chrom"] == chrom, ["start", "end"]].sort_values("start")
        if intervals.empty:
            continue
        starts = intervals["start"].to_numpy()
        ends = np.maximum.accumulate(intervals["end"].to_numpy())
        positions0 = variants["pos"].to_numpy(dtype=np.int64) - 1
        rightmost = np.searchsorted(starts, positions0, side="right") - 1
        valid = rightmost >= 0
        overlap = np.zeros(len(variants), dtype=bool)
        overlap[valid] = positions0[valid] < ends[rightmost[valid]]
        kept_indices.append(variants.index.to_numpy()[overlap])
    if not kept_indices:
        return eqtl.iloc[0:0].copy()
    return eqtl.loc[np.concatenate(kept_indices)].copy()


def filter_multi_alt_sequences(dataset: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    alt_seq_counts = dataset.groupby("sequence", observed=True)["alt_seq"].nunique()
    conflicting_sequences = alt_seq_counts[alt_seq_counts > 1].index
    if len(conflicting_sequences) == 0:
        return dataset, 0
    filtered = dataset.loc[~dataset["sequence"].isin(conflicting_sequences)].copy()
    dropped_rows = len(dataset) - len(filtered)
    return filtered, dropped_rows


def compute_soft_cleaning_thresholds(dataset: pd.DataFrame) -> dict[str, float]:
    """Compute global thresholds for the soft-cleaning diagnostics."""
    abs_beta = dataset["beta"].abs()
    iv_weight = 1.0 / (dataset["slope_se"].clip(lower=1e-8) ** 2)
    influence_proxy = abs_beta * iv_weight
    return {
        "maf_lt_0p02": 0.02,
        "ma_count_lt_50": 50.0,
        "slope_se_p01": float(dataset["slope_se"].quantile(0.01)),
        "abs_beta_p995": float(abs_beta.quantile(0.995)),
        "influence_proxy_p995": float(influence_proxy.quantile(0.995)),
    }


def add_soft_cleaning_columns(dataset: pd.DataFrame, thresholds: dict[str, float]) -> pd.DataFrame:
    """Add lightweight diagnostic columns without dropping rows."""
    prepared = dataset.copy()
    prepared["beta_sign"] = np.where(prepared["beta"] > 0, "up", "down")
    prepared["abs_beta"] = prepared["beta"].abs()
    prepared["substitution"] = prepared["ref"].astype(str) + ">" + prepared["alt"].astype(str)
    prepared["iv_weight"] = 1.0 / (prepared["slope_se"].clip(lower=1e-8) ** 2)
    prepared["influence_proxy"] = prepared["abs_beta"] * prepared["iv_weight"]
    clean_flags = {
        "flag_rare_allele": prepared["maf"] < thresholds["maf_lt_0p02"],
        "flag_low_allele_count": prepared["ma_count"] < thresholds["ma_count_lt_50"],
        "flag_tiny_slope_se": prepared["slope_se"] < thresholds["slope_se_p01"],
        "flag_extreme_abs_beta": prepared["abs_beta"] > thresholds["abs_beta_p995"],
        "flag_high_influence": prepared["influence_proxy"] > thresholds["influence_proxy_p995"],
    }
    for name, mask in clean_flags.items():
        prepared[name] = mask.astype(np.int8)
    prepared["risk_flag_count"] = sum(mask.astype(np.int8) for mask in clean_flags.values())
    prepared["is_quarantine_candidate"] = (
        (prepared["risk_flag_count"] >= 3)
        | ((prepared["maf"] < thresholds["maf_lt_0p02"]) & (prepared["abs_beta"] > thresholds["abs_beta_p995"]))
    ).astype(np.int8)
    prepared["effective_slope_se"] = prepared["slope_se"].clip(lower=thresholds["slope_se_p01"])
    prepared["effective_iv_weight"] = 1.0 / (prepared["effective_slope_se"] ** 2)
    prepared["cleaning_strategy"] = np.where(
        prepared["is_quarantine_candidate"].astype(bool),
        "quarantine_candidate",
        "keep_for_main_training",
    )
    return prepared


def summarize_soft_cleaning(
    *,
    thresholds: dict[str, float],
    raw_weights: pd.Series,
    prepared_weights: pd.Series,
    quarantine_fraction: float,
) -> dict[str, float]:
    """Extend threshold metadata with aggregate cleaning diagnostics."""
    return {
        **thresholds,
        "raw_weight_top_1pct_share": top_weight_share(raw_weights, 0.01),
        "prepared_weight_top_1pct_share": top_weight_share(prepared_weights, 0.01),
        "quarantine_fraction": quarantine_fraction,
    }
