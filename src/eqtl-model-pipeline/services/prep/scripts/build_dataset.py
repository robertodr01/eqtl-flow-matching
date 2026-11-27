from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pyfaidx import Fasta
from tqdm_loggable.auto import tqdm

from config_utils import resolve_config
from filter_utils import (
    add_soft_cleaning_columns,
    compute_soft_cleaning_thresholds,
    filter_to_ccre_overlaps,
    include_chromosome_filter,
    matches_ccre_filter,
    normalize_ccre_value,
    summarize_soft_cleaning,
)
from finemap_utils import apply_fine_map_filter
from prep_common import (
    BASE_TO_IDX,
    alt_index_for_ref,
    configure_logging,
    ensure_dir,
    parse_gtex_variant_id,
    resolve_join_columns,
    resolve_path,
    safe_fetch_window,
)
from split_utils import assign_splits, validate_random_split_fractions

SUPPORTED_FINEMAP_CHOICES = ("none", "caviar", "caveman", "dapg", "intersect", "api", "local", "tar")
EXTRACTION_CHUNK_SIZE = 2048


def load_eqtl_frame(eqtl_file: Path, *, use_columns: list[str], max_rows: int | None) -> pd.DataFrame:
    """Load the raw Whole Blood eQTL table with only the columns needed downstream."""
    return pd.read_csv(
        eqtl_file,
        sep="\t",
        usecols=lambda col: col in use_columns,
        nrows=max_rows,
    )


def add_variant_coordinates(eqtl: pd.DataFrame) -> pd.DataFrame:
    """Expand GTEx variant IDs into genomic coordinates and allele columns."""
    parsed_df = pd.DataFrame(
        eqtl["variant_id"].map(parse_gtex_variant_id).tolist(),
        columns=["chrom", "pos", "ref", "alt", "build"],
        index=eqtl.index,
    )
    return pd.concat([eqtl, parsed_df], axis=1)


def keep_valid_snvs(eqtl: pd.DataFrame) -> pd.DataFrame:
    """Keep only simple single-nucleotide substitutions."""
    is_snv = (
        eqtl["ref"].str.len().eq(1)
        & eqtl["alt"].str.len().eq(1)
        & eqtl["ref"].isin(BASE_TO_IDX)
        & eqtl["alt"].isin(BASE_TO_IDX)
        & eqtl["ref"].ne(eqtl["alt"])
    )
    return eqtl.loc[is_snv].copy()


def apply_ccre_filter(
    eqtl: pd.DataFrame,
    *,
    enabled: bool,
    bed_file: str | None,
    column: str | None,
    values: list[object],
) -> tuple[pd.DataFrame, str]:
    """Apply either BED-based or column-based cCRE filtering."""
    if not enabled:
        return eqtl, "disabled"

    if bed_file:
        filtered = filter_to_ccre_overlaps(eqtl, bed_file)
        print(f"Rows after CCre BED overlap filtering ({bed_file}): {len(filtered):,}", flush=True)
        return filtered, "bed_overlap"

    if not column:
        raise ValueError("CCre filtering is enabled but neither data.ccre_bed_file nor data.ccre_filter_column is set.")

    if values:
        allowed_values = {normalize_ccre_value(value) for value in values}
        mask = eqtl[column].map(lambda value: matches_ccre_filter(value, allowed_values))
        mode = "match_values"
    else:
        mask = eqtl[column].notna() & eqtl[column].astype(str).str.strip().ne("")
        mode = "non_empty"
    filtered = eqtl.loc[mask].copy()
    print(f"Rows after CCre filtering ({column}, mode={mode}): {len(filtered):,}", flush=True)
    return filtered, mode


def stable_sequence_hash(sequence: str) -> str:
    """Stable compact digest used for duplicate-sequence filtering across chunks."""
    return hashlib.blake2b(sequence.encode("ascii"), digest_size=16).hexdigest()


def build_dataset_record(
    row,
    *,
    sequence: str,
    half_window: int,
    fine_map_output_columns: list[str],
    include_ccre_column_in_output: bool,
    ccre_filter_column: str | None,
) -> dict[str, object]:
    alt_sequence = sequence[:half_window] + row.alt + sequence[half_window + 1 :]
    p_value = max(float(row.pval_nominal), np.finfo(np.float64).tiny)
    record = {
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
        "sequence_hash": stable_sequence_hash(sequence),
        "alt_seq_hash": stable_sequence_hash(alt_sequence),
        "beta": float(row.slope),
        "condition": "up" if float(row.slope) > 0 else "down",
        "pval": p_value,
        "neg_log_p": float(-np.log(p_value)),
        "slope_se": float(row.slope_se),
        "maf": float(row.maf),
        "ma_count": int(row.ma_count),
        "ma_samples": int(row.ma_samples),
        "tss_distance": int(row.tss_distance),
        "split": row.split,
        **{column: getattr(row, column) for column in fine_map_output_columns},
        **({ccre_filter_column: getattr(row, ccre_filter_column)} if include_ccre_column_in_output and ccre_filter_column else {}),
    }
    return record


def write_parquet_chunk(
    frame: pd.DataFrame,
    *,
    writer: pq.ParquetWriter | None,
    output_path: Path,
    compression: str,
) -> pq.ParquetWriter:
    table = pa.Table.from_pandas(frame, preserve_index=False)
    if writer is None:
        writer = pq.ParquetWriter(output_path, table.schema, compression=compression)
    writer.write_table(table)
    return writer


def extract_dataset_rows_to_parquet(
    eqtl: pd.DataFrame,
    *,
    fasta: Fasta,
    half_window: int,
    expected_length: int,
    drop_ambiguous: bool,
    fine_map_output_columns: list[str],
    include_ccre_column_in_output: bool,
    ccre_filter_column: str | None,
    output_path: Path,
    compression: str,
    chunk_size: int,
) -> tuple[int, dict[str, int]]:
    """Extract sequence windows and stream intermediate rows to parquet."""
    rows_buffer: list[dict[str, object]] = []
    writer: pq.ParquetWriter | None = None
    total_written = 0
    dropped_ref_mismatch = 0
    dropped_ambiguous = 0
    dropped_boundary = 0

    total_rows = len(eqtl)
    print(f"Extracting sequence windows from FASTA for {total_rows:,} rows", flush=True)
    try:
        for raw_row in tqdm(
            eqtl.itertuples(index=False),
            total=total_rows,
            desc="Extracting windows",
            file=sys.stderr,
            dynamic_ncols=True,
            miniters=1,
        ):
            sequence = safe_fetch_window(fasta, raw_row.chrom, int(raw_row.pos), half_window)
            if sequence is None or len(sequence) != expected_length:
                dropped_boundary += 1
                continue
            if sequence[half_window] != raw_row.ref:
                dropped_ref_mismatch += 1
                continue
            if drop_ambiguous and any(base not in BASE_TO_IDX for base in sequence):
                dropped_ambiguous += 1
                continue

            beta = float(raw_row.slope)
            if beta == 0.0 or not np.isfinite(beta):
                continue

            rows_buffer.append(
                build_dataset_record(
                    raw_row,
                    sequence=sequence,
                    half_window=half_window,
                    fine_map_output_columns=fine_map_output_columns,
                    include_ccre_column_in_output=include_ccre_column_in_output,
                    ccre_filter_column=ccre_filter_column,
                )
            )
            if len(rows_buffer) >= chunk_size:
                chunk = pd.DataFrame(rows_buffer)
                writer = write_parquet_chunk(chunk, writer=writer, output_path=output_path, compression=compression)
                total_written += len(chunk)
                rows_buffer.clear()

        if rows_buffer:
            chunk = pd.DataFrame(rows_buffer)
            writer = write_parquet_chunk(chunk, writer=writer, output_path=output_path, compression=compression)
            total_written += len(chunk)
    finally:
        if writer is not None:
            writer.close()

    diagnostics = {
        "dropped_ref_mismatch": dropped_ref_mismatch,
        "dropped_ambiguous": dropped_ambiguous,
        "dropped_boundary": dropped_boundary,
    }
    return total_written, diagnostics


def collect_conflicting_sequence_hashes(parquet_path: Path, *, chunk_size: int) -> set[str]:
    """Detect sequences that map to more than one alternate sequence across the dataset."""
    first_alt_by_sequence: dict[str, str] = {}
    conflicting_sequences: set[str] = set()
    parquet_file = pq.ParquetFile(parquet_path)
    for batch in parquet_file.iter_batches(batch_size=chunk_size, columns=["sequence_hash", "alt_seq_hash"]):
        batch_frame = batch.to_pandas()
        for sequence_hash, alt_seq_hash in zip(batch_frame["sequence_hash"], batch_frame["alt_seq_hash"]):
            if sequence_hash in conflicting_sequences:
                continue
            first_alt = first_alt_by_sequence.get(sequence_hash)
            if first_alt is None:
                first_alt_by_sequence[sequence_hash] = alt_seq_hash
            elif first_alt != alt_seq_hash:
                conflicting_sequences.add(sequence_hash)
    return conflicting_sequences


def stage_filtered_dataset(
    raw_parquet_path: Path,
    *,
    filtered_parquet_path: Path,
    compression: str,
    chunk_size: int,
    conflicting_sequence_hashes: set[str],
) -> tuple[int, int, pd.DataFrame]:
    """Apply cross-chunk multi-alt filtering and collect numeric data for global thresholds."""
    writer: pq.ParquetWriter | None = None
    filtered_rows = 0
    dropped_rows = 0
    numeric_frames: list[pd.DataFrame] = []
    parquet_file = pq.ParquetFile(raw_parquet_path)
    try:
        for batch in parquet_file.iter_batches(batch_size=chunk_size):
            frame = batch.to_pandas()
            if conflicting_sequence_hashes:
                keep_mask = ~frame["sequence_hash"].isin(conflicting_sequence_hashes)
                dropped_rows += int((~keep_mask).sum())
                frame = frame.loc[keep_mask].copy()
            if frame.empty:
                continue
            numeric_frames.append(frame.loc[:, ["beta", "slope_se", "maf", "ma_count"]].copy())
            frame = frame.drop(columns=["sequence_hash", "alt_seq_hash"])
            writer = write_parquet_chunk(frame, writer=writer, output_path=filtered_parquet_path, compression=compression)
            filtered_rows += len(frame)
    finally:
        if writer is not None:
            writer.close()
    if not numeric_frames:
        return 0, dropped_rows, pd.DataFrame(columns=["beta", "slope_se", "maf", "ma_count"])
    return filtered_rows, dropped_rows, pd.concat(numeric_frames, ignore_index=True)


def finalize_dataset(
    filtered_parquet_path: Path,
    *,
    output_path: Path,
    compression: str,
    chunk_size: int,
    thresholds: dict[str, float],
) -> tuple[int, dict[str, int], dict[str, float]]:
    """Apply soft-cleaning columns in chunks and write the final dataset."""
    writer: pq.ParquetWriter | None = None
    row_count = 0
    split_counts = {"train": 0, "val": 0, "test": 0}
    quarantine_rows = 0
    raw_weight_chunks: list[np.ndarray] = []
    prepared_weight_chunks: list[np.ndarray] = []
    parquet_file = pq.ParquetFile(filtered_parquet_path)
    try:
        for batch in parquet_file.iter_batches(batch_size=chunk_size):
            frame = batch.to_pandas()
            prepared = add_soft_cleaning_columns(frame, thresholds)
            writer = write_parquet_chunk(prepared, writer=writer, output_path=output_path, compression=compression)
            row_count += len(prepared)
            split_sizes = prepared["split"].value_counts()
            for split_name in split_counts:
                split_counts[split_name] += int(split_sizes.get(split_name, 0))
            quarantine_rows += int(prepared["is_quarantine_candidate"].sum())
            raw_weight_chunks.append(prepared["iv_weight"].to_numpy(dtype=np.float64, copy=False))
            prepared_weight_chunks.append(prepared["effective_iv_weight"].to_numpy(dtype=np.float64, copy=False))
    finally:
        if writer is not None:
            writer.close()

    cleaning_summary = summarize_soft_cleaning(
        thresholds=thresholds,
        raw_weights=pd.Series(np.concatenate(raw_weight_chunks) if raw_weight_chunks else np.array([], dtype=np.float64)),
        prepared_weights=pd.Series(
            np.concatenate(prepared_weight_chunks) if prepared_weight_chunks else np.array([], dtype=np.float64)
        ),
        quarantine_fraction=(float(quarantine_rows) / float(row_count)) if row_count else float("nan"),
    )
    return row_count, split_counts, cleaning_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the merged Whole Blood SNV sequence dataset.")
    parser.add_argument("--config", default="../../configs/prep/eda.yaml")
    parser.add_argument("--split", choices=["chromosome", "random"], help="Split strategy to resolve from the prep config.")
    parser.add_argument("--finemap", choices=list(SUPPORTED_FINEMAP_CHOICES), help="Fine-mapping source to resolve from the prep config.")
    args = parser.parse_args()
    configure_logging()

    project_root = Path(__file__).resolve().parents[1]
    config = resolve_config(project_root / args.config, split=args.split, finemap=args.finemap)
    data = config["data"]
    meta = config.get("meta", {})

    half_window = int(data["window"])
    expected_length = 2 * half_window + 1
    split_strategy = str(data.get("split_strategy", "chromosome")).strip().lower()
    ccre_filter_enabled = bool(data.get("ccre_filter_enabled", False))
    ccre_bed_file = data.get("ccre_bed_file")
    ccre_filter_column = data.get("ccre_filter_column")
    ccre_filter_values = data.get("ccre_filter_values", [])
    parquet_compression = str(data.get("parquet_compression", "zstd"))
    chunk_size = int(data.get("extract_chunk_size", EXTRACTION_CHUNK_SIZE))

    processed_dir = resolve_path(project_root, data["processed_dir"])
    ensure_dir(processed_dir)
    print(
        "Resolved prep configuration: "
        f"split={meta.get('split', split_strategy)} finemap={meta.get('finemap', data.get('fine_map_source', 'none'))} "
        f"dataset={data['dataset_file']}",
        flush=True,
    )

    # High-level prep order:
    # 1. load the raw Whole Blood eQTL table
    # 2. optionally restrict chromosomes
    # 3. apply fine-mapping selection
    # 4. keep only valid SNVs
    # 5. optionally require cCRE overlap
    # 6. assign split labels
    # 7. extract sequence windows to a temporary parquet
    # 8. apply cross-chunk multi-alt filtering
    # 9. compute global cleaning thresholds
    # 10. add cleaning columns in a final chunked write
    eqtl_file = resolve_path(project_root, data["eqtl_file"])
    print(f"Reading eQTL table from {eqtl_file}", flush=True)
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
    if ccre_filter_enabled and not ccre_bed_file and ccre_filter_column:
        use_columns.append(ccre_filter_column)

    eqtl = load_eqtl_frame(eqtl_file, use_columns=use_columns, max_rows=data.get("max_rows"))
    if ccre_filter_enabled and not ccre_bed_file and ccre_filter_column not in eqtl.columns:
        raise KeyError(f"Configured CCre filter column {ccre_filter_column!r} was not found in {eqtl_file.name}.")

    include_ccre_column_in_output = bool(ccre_filter_enabled and not ccre_bed_file and ccre_filter_column)
    eqtl = add_variant_coordinates(eqtl)
    eqtl = include_chromosome_filter(eqtl, config)
    eqtl, fine_map_summary = apply_fine_map_filter(eqtl, config, project_root)
    eqtl = keep_valid_snvs(eqtl)
    eqtl, ccre_filter_mode = apply_ccre_filter(
        eqtl,
        enabled=ccre_filter_enabled,
        bed_file=ccre_bed_file,
        column=ccre_filter_column,
        values=ccre_filter_values,
    )

    eqtl["split"] = assign_splits(eqtl, config)
    eqtl = eqtl.dropna(subset=["split"])
    print(f"Rows after SNV + split filtering ({split_strategy}): {len(eqtl):,}", flush=True)

    join_columns = set(resolve_join_columns(data))
    fine_map_output_columns = [
        column
        for column in [str(column) for column in data.get("fine_map_output_columns", [])]
        if column not in join_columns and column in eqtl.columns
    ]

    output_path = resolve_path(project_root, data["dataset_file"])
    ensure_dir(output_path.parent)

    fasta = Fasta(resolve_path(project_root, data["reference_fasta"]), rebuild=True, sequence_always_upper=True)
    with tempfile.TemporaryDirectory(dir=processed_dir, prefix="build_dataset_") as temp_dir_name:
        temp_dir = Path(temp_dir_name)
        raw_extracted_path = temp_dir / "extracted.parquet"
        filtered_path = temp_dir / "filtered.parquet"

        extracted_rows, extraction_summary = extract_dataset_rows_to_parquet(
            eqtl,
            fasta=fasta,
            half_window=half_window,
            expected_length=expected_length,
            drop_ambiguous=bool(data.get("drop_ambiguous", True)),
            fine_map_output_columns=fine_map_output_columns,
            include_ccre_column_in_output=include_ccre_column_in_output,
            ccre_filter_column=ccre_filter_column,
            output_path=raw_extracted_path,
            compression=parquet_compression,
            chunk_size=chunk_size,
        )
        if extracted_rows == 0:
            raise RuntimeError("No rows survived preprocessing.")

        drop_multi_alt_sequences = bool(data.get("drop_multi_alt_sequences", True))
        conflicting_sequence_hashes = (
            collect_conflicting_sequence_hashes(raw_extracted_path, chunk_size=chunk_size) if drop_multi_alt_sequences else set()
        )
        if drop_multi_alt_sequences:
            print(
                f"Detected {len(conflicting_sequence_hashes):,} conflicting reference-sequence groups before final write",
                flush=True,
            )
        filtered_rows, dropped_multi_alt_sequence_rows, threshold_frame = stage_filtered_dataset(
            raw_extracted_path,
            filtered_parquet_path=filtered_path,
            compression=parquet_compression,
            chunk_size=chunk_size,
            conflicting_sequence_hashes=conflicting_sequence_hashes,
        )
        if filtered_rows == 0:
            raise RuntimeError("No rows survived preprocessing after dropping sequences with multiple alternate alleles.")

        cleaning_thresholds = compute_soft_cleaning_thresholds(threshold_frame)
        final_rows, split_counts, cleaning_summary = finalize_dataset(
            filtered_path,
            output_path=output_path,
            compression=parquet_compression,
            chunk_size=chunk_size,
            thresholds=cleaning_thresholds,
        )

    print(f"Wrote processed dataset to {output_path}", flush=True)

    summary = {
        "rows": final_rows,
        "resolved_split": meta.get("split", split_strategy),
        "resolved_finemap": meta.get("finemap", data.get("fine_map_source", "none")),
        "split_strategy": split_strategy,
        "train_rows": split_counts["train"],
        "val_rows": split_counts["val"],
        "test_rows": split_counts["test"],
        "window_length": expected_length,
        "parquet_compression": parquet_compression,
        "include_chromosomes": data.get("include_chromosomes"),
        **extraction_summary,
        "dropped_multi_alt_sequence_rows": dropped_multi_alt_sequence_rows,
        "drop_multi_alt_sequences": drop_multi_alt_sequences,
        "ccre_filter_enabled": ccre_filter_enabled,
        "ccre_bed_file": ccre_bed_file,
        "ccre_filter_mode": ccre_filter_mode,
        "ccre_filter_column": ccre_filter_column,
        "ccre_filter_values": ccre_filter_values,
        "random_split_seed": (
            int(data.get("random_split_seed", config.get("eda", {}).get("random_split_seed", 1337)))
            if split_strategy == "random"
            else None
        ),
        "random_split_fractions": (
            validate_random_split_fractions(data.get("random_split_fractions", {"train": 0.8, "val": 0.1, "test": 0.1}))
            if split_strategy == "random"
            else None
        ),
        **fine_map_summary,
        **cleaning_summary,
    }
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
