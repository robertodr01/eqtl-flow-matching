from __future__ import annotations

import numpy as np
import pandas as pd

SPLIT_ORDER = ("train", "val", "test")


def chromosome_split_name(chrom: str, config: dict) -> str | None:
    data = config["data"]
    if chrom in data["train_chromosomes"]:
        return "train"
    if chrom in data["val_chromosomes"]:
        return "val"
    if chrom in data["test_chromosomes"]:
        return "test"
    return None


def validate_random_split_fractions(fractions: dict[str, float]) -> dict[str, float]:
    normalized = {str(name): float(value) for name, value in fractions.items()}
    missing = [name for name in SPLIT_ORDER if name not in normalized]
    extra = sorted(set(normalized).difference(SPLIT_ORDER))
    if missing or extra:
        raise ValueError(
            "Random split fractions must define exactly train/val/test. "
            f"Missing={missing or '[]'} extra={extra or '[]'}."
        )
    total = sum(normalized[name] for name in SPLIT_ORDER)
    if not np.isfinite(total) or abs(total - 1.0) > 1e-6:
        raise ValueError(f"Random split fractions must sum to 1.0, got {total}.")
    if any(normalized[name] <= 0.0 for name in SPLIT_ORDER):
        raise ValueError(f"Random split fractions must all be > 0, got {normalized}.")
    return normalized


def assign_random_splits(eqtl: pd.DataFrame, *, seed: int, fractions: dict[str, float]) -> pd.Series:
    """Assign a stratified row-level random split using beta sign as the stratum."""
    normalized = validate_random_split_fractions(fractions)
    rng = np.random.default_rng(seed)
    split_series = pd.Series(index=eqtl.index, dtype="object")
    sign = np.where(eqtl["slope"].to_numpy(dtype=np.float64) > 0.0, "up", "down")
    strata = pd.Series(sign, index=eqtl.index)

    for _, group_index in strata.groupby(strata, sort=False).groups.items():
        group_index = np.asarray(group_index)
        permuted = group_index[rng.permutation(len(group_index))]
        n_rows = len(permuted)
        cumulative = np.cumsum([normalized["train"], normalized["val"]], dtype=np.float64)
        train_end = int(round(cumulative[0] * n_rows))
        val_end = int(round(cumulative[1] * n_rows))
        train_end = min(max(train_end, 0), n_rows)
        val_end = min(max(val_end, train_end), n_rows)
        split_series.loc[permuted[:train_end]] = "train"
        split_series.loc[permuted[train_end:val_end]] = "val"
        split_series.loc[permuted[val_end:]] = "test"

    if split_series.isna().any():
        raise RuntimeError("Random split assignment left some rows without a split label.")
    return split_series


def assign_splits(eqtl: pd.DataFrame, config: dict) -> pd.Series:
    data = config["data"]
    split_strategy = str(data.get("split_strategy", "chromosome")).strip().lower()
    if split_strategy == "chromosome":
        return eqtl["chrom"].map(lambda chrom: chromosome_split_name(chrom, config))
    if split_strategy == "random":
        seed = int(data.get("random_split_seed", config.get("eda", {}).get("random_split_seed", 1337)))
        fractions = data.get("random_split_fractions", {"train": 0.8, "val": 0.1, "test": 0.1})
        return assign_random_splits(eqtl, seed=seed, fractions=fractions)
    raise ValueError(f"Unsupported split_strategy {split_strategy!r}. Expected 'chromosome' or 'random'.")
