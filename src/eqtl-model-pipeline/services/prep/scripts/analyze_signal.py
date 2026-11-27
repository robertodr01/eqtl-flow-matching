from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config_utils import resolve_config

SUPPORTED_FINEMAP_CHOICES = ("none", "caviar", "caveman", "dapg", "intersect", "api", "local", "tar")


def resolve_path(project_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def flank_sequence(sequence: str, flank_size: int) -> str:
    center = len(sequence) // 2
    left = sequence[max(0, center - flank_size) : center]
    right = sequence[center + 1 : center + 1 + flank_size]
    return left + right


def log2_odds_ratio(pos_hits: int, pos_total: int, neg_hits: int, neg_total: int) -> float:
    pos_miss = max(pos_total - pos_hits, 0)
    neg_miss = max(neg_total - neg_hits, 0)
    odds = ((pos_hits + 0.5) / (pos_miss + 0.5)) / ((neg_hits + 0.5) / (neg_miss + 0.5))
    return float(math.log2(odds))


def compile_motifs(motif_config: dict[str, str]) -> dict[str, re.Pattern[str]]:
    return {name: re.compile(pattern) for name, pattern in motif_config.items()}


def motif_enrichment(frame: pd.DataFrame, motifs: dict[str, re.Pattern[str]], positive_label: str, negative_label: str) -> pd.DataFrame:
    positive = frame.loc[frame["condition"] == positive_label].copy()
    negative = frame.loc[frame["condition"] == negative_label].copy()
    rows: list[dict[str, float | str | int]] = []
    for name, pattern in motifs.items():
        pos_hits = int(positive["analysis_sequence"].map(lambda seq: bool(pattern.search(seq))).sum())
        neg_hits = int(negative["analysis_sequence"].map(lambda seq: bool(pattern.search(seq))).sum())
        rows.append(
            {
                "motif": name,
                "pattern": pattern.pattern,
                "positive_hits": pos_hits,
                "negative_hits": neg_hits,
                "positive_rate": float(pos_hits / max(len(positive), 1)),
                "negative_rate": float(neg_hits / max(len(negative), 1)),
                "log2_odds_ratio": log2_odds_ratio(pos_hits, len(positive), neg_hits, len(negative)),
            }
        )
    return pd.DataFrame(rows).sort_values("log2_odds_ratio", ascending=False)


def kmer_enrichment(
    frame: pd.DataFrame,
    kmer_sizes: list[int],
    min_kmer_count: int,
    positive_label: str,
    negative_label: str,
) -> pd.DataFrame:
    positive = frame.loc[frame["condition"] == positive_label, "analysis_sequence"]
    negative = frame.loc[frame["condition"] == negative_label, "analysis_sequence"]
    rows: list[dict[str, float | str | int]] = []

    for k in kmer_sizes:
        pos_counter: Counter[str] = Counter()
        neg_counter: Counter[str] = Counter()
        for sequence in positive:
            kmers = {
                sequence[index : index + k]
                for index in range(0, max(len(sequence) - k + 1, 0))
                if "N" not in sequence[index : index + k]
            }
            pos_counter.update(kmers)
        for sequence in negative:
            kmers = {
                sequence[index : index + k]
                for index in range(0, max(len(sequence) - k + 1, 0))
                if "N" not in sequence[index : index + k]
            }
            neg_counter.update(kmers)

        all_kmers = set(pos_counter) | set(neg_counter)
        for kmer in all_kmers:
            pos_hits = int(pos_counter.get(kmer, 0))
            neg_hits = int(neg_counter.get(kmer, 0))
            total_hits = pos_hits + neg_hits
            if total_hits < min_kmer_count:
                continue
            rows.append(
                {
                    "k": k,
                    "kmer": kmer,
                    "positive_hits": pos_hits,
                    "negative_hits": neg_hits,
                    "positive_rate": float(pos_hits / max(len(positive), 1)),
                    "negative_rate": float(neg_hits / max(len(negative), 1)),
                    "log2_odds_ratio": log2_odds_ratio(pos_hits, len(positive), neg_hits, len(negative)),
                    "total_hits": total_hits,
                }
            )

    return pd.DataFrame(rows).sort_values(["log2_odds_ratio", "total_hits"], ascending=[False, False])


def save_barplot(frame: pd.DataFrame, label_column: str, value_column: str, title: str, output_path: Path) -> None:
    if frame.empty:
        return
    plt.figure(figsize=(10, 5))
    plt.bar(frame[label_column], frame[value_column], color="#1f77b4")
    plt.xticks(rotation=35, ha="right")
    plt.ylabel(value_column)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze recurrent sequence context in prepared eQTL datasets.")
    parser.add_argument("--config", default="../../configs/prep/eda.yaml")
    parser.add_argument("--split", choices=["chromosome", "random"], help="Split strategy to resolve from the prep config.")
    parser.add_argument("--finemap", choices=list(SUPPORTED_FINEMAP_CHOICES), help="Fine-mapping source to resolve from the prep config.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    config = resolve_config(project_root / args.config, split=args.split, finemap=args.finemap)
    data = config["data"]
    analysis = config.get("analysis", {})

    dataset_path = resolve_path(project_root, data["dataset_file"])
    frame = pd.read_parquet(dataset_path)
    sequence_column = str(analysis.get("sequence_column", "ref_seq"))
    flank_size = int(analysis.get("flank_size", 30))
    kmer_sizes = [int(value) for value in analysis.get("kmer_sizes", [4, 5, 6])]
    min_kmer_count = int(analysis.get("min_kmer_count", 25))
    top_kmers = int(analysis.get("top_kmers", 20))
    positive_label = str(analysis.get("positive_label", "up"))
    negative_label = str(analysis.get("negative_label", "down"))
    motifs = compile_motifs({str(name): str(pattern) for name, pattern in analysis.get("motifs", {}).items()})

    required_columns = {sequence_column, "condition", "variant_id"}
    missing_columns = required_columns - set(frame.columns)
    if missing_columns:
        raise KeyError(f"Prepared dataset is missing columns required for signal analysis: {sorted(missing_columns)}")

    signal_frame = frame.loc[frame["condition"].isin([positive_label, negative_label]), ["variant_id", "condition", sequence_column]].copy()
    signal_frame["analysis_sequence"] = signal_frame[sequence_column].map(lambda sequence: flank_sequence(str(sequence), flank_size))
    signal_frame = signal_frame.loc[signal_frame["analysis_sequence"].str.len() > 0].reset_index(drop=True)
    if signal_frame.empty:
        raise RuntimeError("No rows available for signal analysis after extracting flanking sequences.")

    motif_table = motif_enrichment(signal_frame, motifs, positive_label, negative_label) if motifs else pd.DataFrame()
    kmer_table = kmer_enrichment(signal_frame, kmer_sizes, min_kmer_count, positive_label, negative_label)
    top_positive_kmers = kmer_table.loc[kmer_table["log2_odds_ratio"] > 0].head(top_kmers).copy()

    output_dir = ensure_dir(resolve_path(project_root, analysis.get("output_dir", "/workspace/artifacts/results/prep_signal")))
    signal_frame[["variant_id", "condition", "analysis_sequence"]].to_csv(output_dir / "flanking_sequences.csv", index=False)
    motif_table.to_csv(output_dir / "motif_enrichment.csv", index=False)
    kmer_table.to_csv(output_dir / "kmer_enrichment.csv", index=False)

    save_barplot(
        top_positive_kmers,
        "kmer",
        "log2_odds_ratio",
        "Positive-set enriched flanking k-mers",
        output_dir / "positive_kmer_enrichment.png",
    )
    save_barplot(
        motif_table,
        "motif",
        "log2_odds_ratio",
        "Motif enrichment in positive vs negative eQTL flanks",
        output_dir / "motif_enrichment.png",
    )

    summary = {
        "dataset_path": str(dataset_path),
        "rows_analyzed": int(len(signal_frame)),
        "positive_rows": int((signal_frame["condition"] == positive_label).sum()),
        "negative_rows": int((signal_frame["condition"] == negative_label).sum()),
        "sequence_column": sequence_column,
        "flank_size": flank_size,
        "kmer_sizes": kmer_sizes,
        "min_kmer_count": min_kmer_count,
        "top_positive_kmers": top_positive_kmers.head(10).to_dict(orient="records"),
        "motif_hits": motif_table.to_dict(orient="records"),
    }
    summary_path = output_dir / "signal_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
