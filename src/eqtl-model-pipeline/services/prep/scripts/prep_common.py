from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}


def resolve_path(project_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        force=True,
    )


def parse_gtex_variant_id(variant_id: str) -> tuple[str, int, str, str, str]:
    fields = variant_id.split("_")
    if len(fields) < 5:
        raise ValueError(f"Cannot parse GTEx variant_id: {variant_id!r}")
    chrom, pos, ref, alt, build = fields[0], fields[1], fields[2], fields[3], fields[4]
    return chrom, int(pos), ref.upper(), alt.upper(), build


def resolve_join_columns(data: dict) -> list[str]:
    """Resolve the columns used to join eQTL rows with fine-mapping tables."""
    join_columns = data.get("fine_map_join_columns")
    if join_columns:
        return [str(column) for column in join_columns]
    join_column = data.get("fine_map_join_column")
    return [str(join_column)] if join_column else ["variant_id", "gene_id"]


def alt_index_for_ref(ref: str, alt: str) -> int:
    """Map the alternate allele to its index among the 3 non-reference bases."""
    candidates = [base for base in "ACGT" if base != ref]
    return candidates.index(alt)


def safe_fetch_window(fasta, chrom: str, pos_1based: int, half_window: int) -> str | None:
    if chrom not in fasta:
        return None
    start0 = pos_1based - 1 - half_window
    end0 = pos_1based + half_window
    if start0 < 0 or end0 > len(fasta[chrom]):
        return None
    return str(fasta[chrom][start0:end0]).upper()


def top_weight_share(weights: pd.Series, fraction: float) -> float:
    values = weights.replace([float("inf"), float("-inf")], pd.NA).dropna().to_numpy(dtype="float64")
    if len(values) == 0:
        return float("nan")
    values.sort()
    values = values[::-1]
    n = max(1, int(len(values) * fraction))
    total = values.sum()
    return float(values[:n].sum() / total) if total > 0 else 0.0
