"""Preprocess GTEx Whole Blood eQTL rows into sequence-window training examples."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pyfaidx import Fasta
from tqdm import tqdm

from allele_simplex.config import load_config, resolve_project_paths
from allele_simplex.constants import BASE_TO_IDX, alt_index_for_ref
from allele_simplex.utils import ensure_dir


def top_weight_share(weights: pd.Series, fraction: float) -> float:
    """Return the fraction of total weight carried by the top rows."""
    values = weights.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=np.float64)
    if len(values) == 0:
        return float("nan")
    values = np.sort(values)[::-1]
    n = max(1, int(len(values) * fraction))
    total = values.sum()
    if total <= 0:
        return 0.0
    return float(values[:n].sum() / total)


def add_soft_cleaning_columns(dataset: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Add the conservative EDA-driven preparation columns used by training.

    The repository EDA concluded that the most useful cleaning step is not row deletion
    but flooring extreme `slope_se` values to keep inverse-variance weighting stable.
    The full set of columns is kept here so the training pipeline and the EDA describe
    the same prepared dataset.
    """
    prepared = dataset.copy()
    prepared["beta_sign"] = np.where(prepared["beta"] > 0, "up", "down")
    prepared["abs_beta"] = prepared["beta"].abs()
    prepared["substitution"] = prepared["ref"].astype(str) + ">" + prepared["alt"].astype(str)
    prepared["iv_weight"] = 1.0 / (prepared["slope_se"].clip(lower=1e-8) ** 2)
    prepared["influence_proxy"] = prepared["abs_beta"] * prepared["iv_weight"]

    thresholds = {
        "maf_lt_0p02": 0.02,
        "ma_count_lt_50": 50.0,
        "slope_se_p01": float(prepared["slope_se"].quantile(0.01)),
        "abs_beta_p995": float(prepared["abs_beta"].quantile(0.995)),
        "influence_proxy_p995": float(prepared["influence_proxy"].quantile(0.995)),
    }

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
        | (
            (prepared["maf"] < thresholds["maf_lt_0p02"])
            & (prepared["abs_beta"] > thresholds["abs_beta_p995"])
        )
    ).astype(np.int8)
    prepared["effective_slope_se"] = prepared["slope_se"].clip(lower=thresholds["slope_se_p01"])
    prepared["effective_iv_weight"] = 1.0 / (prepared["effective_slope_se"] ** 2)
    prepared["cleaning_strategy"] = np.where(
        prepared["is_quarantine_candidate"].astype(bool),
        "quarantine_candidate",
        "keep_for_main_training",
    )
    thresholds["raw_weight_top_1pct_share"] = top_weight_share(prepared["iv_weight"], 0.01)
    thresholds["prepared_weight_top_1pct_share"] = top_weight_share(prepared["effective_iv_weight"], 0.01)
    thresholds["quarantine_fraction"] = float(prepared["is_quarantine_candidate"].mean())
    return prepared, thresholds


def parse_gtex_variant_id(variant_id: str) -> tuple[str, int, str, str, str]:
    """Parse GTEx v8 variant IDs such as `chr1_12345_A_G_b38`.

    GTEx v8 uses GRCh38 coordinates. Positions are one-based, which matches FASTA
    biological notation. pyfaidx slicing below converts to zero-based half-open indices.
    """
    fields = variant_id.split("_")
    if len(fields) < 5:
        raise ValueError(f"Cannot parse GTEx variant_id: {variant_id!r}")
    chrom, pos, ref, alt, build = fields[0], fields[1], fields[2], fields[3], fields[4]
    return chrom, int(pos), ref.upper(), alt.upper(), build


def split_name(chrom: str, config: dict) -> str | None:
    """Assign a chromosome to train/val/test, returning None for excluded chromosomes."""
    data_config = config["data"]
    if chrom in data_config["train_chromosomes"]:
        return "train"
    if chrom in data_config["val_chromosomes"]:
        return "val"
    if chrom in data_config["test_chromosomes"]:
        return "test"
    return None


def filter_to_ccre_overlaps(eqtl: pd.DataFrame, ccre_bed_file: str | None) -> pd.DataFrame:
    """Keep variants overlapping cCRE intervals when a BED file is configured.

    The uploaded notebook used PyRanges for this join. This implementation avoids adding a
    heavy dependency by doing a chromosome-wise interval lookup with pandas and numpy.
    """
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


def safe_fetch_window(fasta: Fasta, chrom: str, pos_1based: int, half_window: int) -> str | None:
    """Fetch a centered FASTA window or return None when it would cross contig boundaries."""
    if chrom not in fasta:
        return None
    start0 = pos_1based - 1 - half_window
    end0 = pos_1based + half_window
    if start0 < 0 or end0 > len(fasta[chrom]):
        return None
    return str(fasta[chrom][start0:end0]).upper()


def preprocess(config_path: str | Path) -> Path:
    """Create the Parquet dataset consumed by the PyTorch pipeline."""
    config_path = Path(config_path)
    config = resolve_project_paths(load_config(config_path), config_path.resolve().parent.parent)
    data_config = config["data"]
    half_window = int(data_config["window"])
    expected_length = 2 * half_window + 1
    ensure_dir(data_config["processed_dir"])

    use_columns = [
        "variant_id",
        "gene_id",
        "tss_distance",
        "ma_samples",
        "ma_count",
        "maf",
        "pval_nominal",
        "slope",
        "slope_se",
    ]
    max_rows = data_config.get("max_rows")
    eqtl = pd.read_csv(
        data_config["eqtl_file"],
        sep="\t",
        usecols=lambda col: col in use_columns,
        nrows=max_rows,
    )

    parsed = eqtl["variant_id"].map(parse_gtex_variant_id)
    parsed_df = pd.DataFrame(
        parsed.tolist(), columns=["chrom", "pos", "ref", "alt", "build"], index=eqtl.index
    )
    eqtl = pd.concat([eqtl, parsed_df], axis=1)

    is_snv = (
        eqtl["ref"].str.len().eq(1)
        & eqtl["alt"].str.len().eq(1)
        & eqtl["ref"].isin(BASE_TO_IDX)
        & eqtl["alt"].isin(BASE_TO_IDX)
        & eqtl["ref"].ne(eqtl["alt"])
    )
    eqtl = eqtl.loc[is_snv].copy()
    eqtl = filter_to_ccre_overlaps(eqtl, data_config.get("ccre_bed_file"))
    eqtl["split"] = eqtl["chrom"].map(lambda chrom: split_name(chrom, config))
    eqtl = eqtl.dropna(subset=["split"])

    fasta = Fasta(data_config["reference_fasta"], rebuild=True, sequence_always_upper=True)
    rows: list[dict] = []
    dropped_ref_mismatch = 0
    dropped_ambiguous = 0
    dropped_boundary = 0

    for row in tqdm(eqtl.itertuples(index=False), total=len(eqtl), desc="Extracting windows"):
        sequence = safe_fetch_window(fasta, row.chrom, int(row.pos), half_window)
        if sequence is None or len(sequence) != expected_length:
            dropped_boundary += 1
            continue
        center_base = sequence[half_window]
        if center_base != row.ref:
            dropped_ref_mismatch += 1
            continue
        if data_config.get("drop_ambiguous", True) and any(base not in BASE_TO_IDX for base in sequence):
            dropped_ambiguous += 1
            continue
        beta = float(row.slope)
        if beta == 0.0 or not np.isfinite(beta):
            continue
        alt_sequence = sequence[:half_window] + row.alt + sequence[half_window + 1 :]
        p_value = float(row.pval_nominal)
        p_value = max(p_value, np.finfo(np.float64).tiny)
        rows.append(
            {
                "variant_id": row.variant_id,
                "gene_id": row.gene_id,
                "chrom": row.chrom,
                "pos": int(row.pos),
                "ref": row.ref,
                "alt": row.alt,
                "alt_idx": alt_index_for_ref(row.ref, row.alt),
                "ref_seq": sequence,
                "alt_seq": alt_sequence,
                "sequence": sequence,
                "beta": beta,
                "condition": "up" if beta > 0 else "down",
                "pval": p_value,
                "neg_log_p": float(-np.log(p_value)),
                "slope_se": float(row.slope_se),
                "maf": float(row.maf),
                "ma_count": int(row.ma_count),
                "ma_samples": int(row.ma_samples),
                "tss_distance": int(row.tss_distance),
                "split": row.split,
            }
        )

    dataset = pd.DataFrame(rows)
    if dataset.empty:
        raise RuntimeError("Preprocessing produced no rows. Check paths, FASTA build, and filters.")
    dataset, cleaning_summary = add_soft_cleaning_columns(dataset)

    output_path = Path(data_config["dataset_file"])
    dataset.to_parquet(output_path, index=False)

    summary = {
        "rows": len(dataset),
        "train_rows": int((dataset["split"] == "train").sum()),
        "val_rows": int((dataset["split"] == "val").sum()),
        "test_rows": int((dataset["split"] == "test").sum()),
        "window_length": expected_length,
        "dropped_ref_mismatch": dropped_ref_mismatch,
        "dropped_ambiguous": dropped_ambiguous,
        "dropped_boundary": dropped_boundary,
        **cleaning_summary,
    }
    pd.Series(summary).to_json(output_path.with_suffix(".summary.json"), indent=2)
    print(summary)
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/stage1_effect.yaml")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    preprocess(args.config)


if __name__ == "__main__":
    main()
