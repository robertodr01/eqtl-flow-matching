from __future__ import annotations

import re
import sys
import tarfile
from pathlib import Path

import pandas as pd
import requests
from tqdm_loggable.auto import tqdm

from prep_common import ensure_dir, resolve_join_columns, resolve_path

# Common column-name normalization shared by GTEx exports and API responses.
DEFAULT_FINE_MAP_ALIAS_MAP = {
    "variantId": "variant_id",
    "gencodeId": "gene_id",
    "tissueSiteDetailId": "tissue_site_detail_id",
    "geneSymbol": "gene_symbol",
    "TISSUE": "tissue",
    "GENE": "gene_id",
    "eQTL": "variant_id",
    "Probability": "probability",
}


def normalize_gtex_variant_id(value: object) -> object:
    """Normalize GTEx variant IDs to the `_b38` form used by the eQTL table."""
    if pd.isna(value):
        return value
    text = str(value).strip()
    if not text:
        return text
    if re.fullmatch(r"chr[^_]+_[0-9]+_[ACGT]+_[ACGT]+", text):
        return f"{text}_b38"
    return text


def download_file(url: str, output_path: Path, chunk_size: int = 1024 * 1024) -> Path:
    ensure_dir(output_path.parent)
    if output_path.exists() and output_path.stat().st_size > 0:
        print(f"Keeping existing file: {output_path}", flush=True)
        return output_path
    print(f"Downloading {url} -> {output_path}", flush=True)
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with output_path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    handle.write(chunk)
    return output_path


def extract_member_from_tar(archive_path: Path, member_pattern: str | list[str], output_path: Path) -> Path:
    """Extract one member from a GTEx tarball."""
    ensure_dir(output_path.parent)
    if output_path.exists() and output_path.stat().st_size > 0:
        print(f"Keeping existing extracted file: {output_path}", flush=True)
        return output_path
    pattern_fragments = [str(fragment) for fragment in member_pattern] if isinstance(member_pattern, list) else [str(member_pattern)]
    print(f"Extracting fine-mapping member matching {pattern_fragments!r} from {archive_path}", flush=True)
    with tarfile.open(archive_path, mode="r") as archive:
        member = next(
            (candidate for candidate in archive.getmembers() if all(fragment in candidate.name for fragment in pattern_fragments)),
            None,
        )
        if member is None:
            raise FileNotFoundError(f"Could not find a tar member containing {pattern_fragments!r} in {archive_path}")
        source = archive.extractfile(member)
        if source is None:
            raise FileNotFoundError(f"Could not extract {member.name} from {archive_path}")
        with output_path.open("wb") as target:
            target.write(source.read())
    return output_path


def fetch_gtex_fine_map_api(
    eqtl: pd.DataFrame,
    output_path: Path,
    *,
    api_url: str,
    dataset_id: str,
    tissue_site_detail_id: str,
    items_per_page: int,
    request_mode: str,
    max_pairs: int | None,
) -> Path:
    """Cache GTEx fine-mapping API responses locally."""
    ensure_dir(output_path.parent)
    if output_path.exists() and output_path.stat().st_size > 0:
        print(f"Keeping existing GTEx API fine-mapping cache: {output_path}", flush=True)
        return output_path

    rows: list[dict[str, object]] = []
    request_mode = str(request_mode).strip().lower()

    if request_mode == "pair":
        pairs = eqtl[["gene_id", "variant_id"]].dropna().drop_duplicates().reset_index(drop=True)
        if max_pairs is not None:
            pairs = pairs.head(int(max_pairs)).copy()
        print(
            f"Fetching GTEx fine-mapping API for {len(pairs):,} variant-gene pairs in {tissue_site_detail_id} ({dataset_id})",
            flush=True,
        )
        for row in tqdm(pairs.itertuples(index=False), total=len(pairs), desc="GTEx fine-mapping API", file=sys.stderr, dynamic_ncols=True, miniters=1):
            response = requests.get(
                api_url,
                params={
                    "gencodeId": str(row.gene_id),
                    "variantId": str(row.variant_id),
                    "datasetId": dataset_id,
                    "tissueSiteDetailId": tissue_site_detail_id,
                    "page": 0,
                    "itemsPerPage": items_per_page,
                },
                timeout=60,
            )
            response.raise_for_status()
            payload = response.json()
            rows.extend(payload.get("data", []))
    else:
        genes = sorted({str(gene_id) for gene_id in eqtl["gene_id"].dropna().unique()})
        print(f"Fetching GTEx fine-mapping API for {len(genes):,} genes in {tissue_site_detail_id} ({dataset_id})", flush=True)
        for gene_id in tqdm(genes, total=len(genes), desc="GTEx fine-mapping API", file=sys.stderr, dynamic_ncols=True, miniters=1):
            page = 0
            while True:
                response = requests.get(
                    api_url,
                    params={
                        "gencodeId": gene_id,
                        "datasetId": dataset_id,
                        "tissueSiteDetailId": tissue_site_detail_id,
                        "page": page,
                        "itemsPerPage": items_per_page,
                    },
                    timeout=60,
                )
                response.raise_for_status()
                payload = response.json()
                batch_rows = payload.get("data", [])
                rows.extend(batch_rows)
                paging = payload.get("paging_info", {})
                number_of_pages = int(paging.get("numberOfPages", 0))
                if page + 1 >= max(number_of_pages, 1):
                    break
                page += 1

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError(
            "GTEx fine-mapping API returned no rows. "
            "Check tissueSiteDetailId, datasetId, or gene_id format in the input eQTL file."
        )
    frame.to_csv(output_path, index=False)
    return output_path


def lookup_gtex_open_access_file_url(project_id: str, display_name: str) -> str | None:
    response = requests.get(
        "https://gtexportal.org/api/v2/dataset/openAccessFilesMetadata",
        params={"project_id": project_id},
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()

    def walk(node: object) -> str | None:
        if isinstance(node, dict):
            if node.get("displayName") == display_name and isinstance(node.get("url"), str):
                return str(node["url"])
            for value in node.values():
                resolved = walk(value)
                if resolved is not None:
                    return resolved
        elif isinstance(node, list):
            for item in node:
                resolved = walk(item)
                if resolved is not None:
                    return resolved
        return None

    return walk(payload.get("data", []))


def load_fine_map_frame(
    fine_map_path: Path,
    requested_columns: set[str],
    *,
    alias_map: dict[str, str],
    keep_column: str | None,
    keep_values: list[object],
    pip_column: str | None,
    min_pip: float | None,
    chunksize: int,
) -> pd.DataFrame:
    """Load and pre-filter one fine-mapping table."""
    reverse_alias_map = {target_name: source_name for source_name, target_name in alias_map.items()}
    requested_columns = set(requested_columns)
    requested_columns |= {reverse_alias_map[column] for column in list(requested_columns) if column in reverse_alias_map}

    reader = pd.read_csv(
        fine_map_path,
        sep=None,
        engine="python",
        compression="infer",
        usecols=lambda col: col in requested_columns,
        chunksize=chunksize,
    )
    chunks = [reader] if not isinstance(reader, pd.io.parsers.TextFileReader) else reader

    normalized_keep_values = {str(value) for value in keep_values}
    filtered_chunks: list[pd.DataFrame] = []
    for chunk in chunks:
        for source_name, target_name in alias_map.items():
            if source_name in chunk.columns and target_name not in chunk.columns:
                chunk = chunk.rename(columns={source_name: target_name})

        mask = pd.Series(True, index=chunk.index)
        if keep_column:
            if normalized_keep_values:
                mask &= chunk[str(keep_column)].astype(str).isin(normalized_keep_values)
            else:
                mask &= chunk[str(keep_column)].notna()
        if pip_column and min_pip is not None:
            pip_values = pd.to_numeric(chunk[str(pip_column)], errors="coerce")
            mask &= pip_values >= float(min_pip)
        filtered_chunk = chunk.loc[mask].copy()
        if not filtered_chunk.empty:
            filtered_chunks.append(filtered_chunk)

    if not filtered_chunks:
        return pd.DataFrame(columns=sorted(requested_columns))
    return pd.concat(filtered_chunks, ignore_index=True)


def method_settings(data: dict, method_name: str) -> dict:
    registry = data.get("fine_map_registry", {})
    if method_name not in registry:
        raise KeyError(f"Fine-mapping method {method_name!r} is not configured in data.fine_map_registry.")
    settings = dict(registry[method_name])
    settings.setdefault("alias_map", {})
    settings["method_name"] = method_name
    return settings


def resolve_single_fine_map_path(eqtl: pd.DataFrame, config: dict, project_root: Path, method_name: str) -> tuple[Path, dict[str, object], dict]:
    """Resolve the local prepared file for one fine-mapping method."""
    data = config["data"]
    settings = method_settings(data, method_name)
    source = str(settings.get("source", "local") or "local").strip().lower()

    if source == "local":
        fine_map_file = settings.get("file")
        if not fine_map_file:
            raise ValueError(f"fine_map_registry.{method_name}.file is required when source=local.")
        return resolve_path(project_root, fine_map_file), {"source": source, "method": method_name}, settings

    if source == "official_tar":
        archive_url = settings.get("archive_url")
        archive_file = settings.get("archive_file")
        member_pattern = settings.get("member_pattern")
        metadata_project_id = str(settings.get("metadata_project_id", "adult-gtex"))
        prepared_file = settings.get("file")
        if not archive_url or not archive_file or not member_pattern:
            raise ValueError(f"fine_map_registry.{method_name} requires archive_url, archive_file, and member_pattern.")
        archive_path = resolve_path(project_root, archive_file)
        prepared_path = resolve_path(project_root, prepared_file) if prepared_file else archive_path.parent / f"{method_name}.fine_map.tsv.gz"
        try:
            download_file(str(archive_url), archive_path)
        except requests.HTTPError as exc:
            status_code = exc.response.status_code if exc.response is not None else None
            if status_code == 404:
                display_name = Path(str(archive_url)).name
                resolved_url = lookup_gtex_open_access_file_url(metadata_project_id, display_name)
                if resolved_url is None:
                    raise RuntimeError(
                        "The configured official GTEx fine-mapping tar URL returned 404, and the GTEx metadata API "
                        f"did not return a replacement URL for {display_name!r} in project {metadata_project_id!r}."
                    ) from exc
                print(f"Configured fine-mapping URL for {method_name} returned 404. Resolved replacement from GTEx metadata: {resolved_url}", flush=True)
                download_file(str(resolved_url), archive_path)
                archive_url = resolved_url
            else:
                raise
        extract_member_from_tar(archive_path, member_pattern, prepared_path)
        return prepared_path, {
            "source": source,
            "method": method_name,
            "archive_url": archive_url,
            "metadata_project_id": metadata_project_id,
        }, settings

    if source == "api":
        prepared_file = settings.get("file")
        api_url = settings.get("api_url")
        dataset_id = settings.get("api_dataset_id", "gtex_v8")
        tissue_site_detail_id = settings.get("api_tissue_site_detail_id", "Whole_Blood")
        items_per_page = int(settings.get("api_items_per_page", 10000))
        request_mode = str(settings.get("api_request_mode", "pair"))
        max_pairs = settings.get("api_max_pairs")
        if not api_url:
            raise ValueError(f"fine_map_registry.{method_name}.api_url is required when source=api.")
        prepared_path = (
            resolve_path(project_root, prepared_file)
            if prepared_file
            else resolve_path(project_root, f"data/raw/{str(tissue_site_detail_id).lower()}_{str(dataset_id).lower()}_{method_name}.csv")
        )
        fetch_gtex_fine_map_api(
            eqtl,
            prepared_path,
            api_url=str(api_url),
            dataset_id=str(dataset_id),
            tissue_site_detail_id=str(tissue_site_detail_id),
            items_per_page=items_per_page,
            request_mode=request_mode,
            max_pairs=int(max_pairs) if max_pairs is not None else None,
        )
        return prepared_path, {
            "source": source,
            "method": method_name,
            "api_url": api_url,
            "api_dataset_id": dataset_id,
            "api_tissue_site_detail_id": tissue_site_detail_id,
            "api_request_mode": request_mode,
            "api_max_pairs": int(max_pairs) if max_pairs is not None else None,
        }, settings

    raise ValueError(f"Unsupported fine_map_registry.{method_name}.source {source!r}.")


def load_single_fine_map_frame(
    eqtl: pd.DataFrame,
    config: dict,
    project_root: Path,
    method_name: str,
    join_columns: list[str],
    output_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Load one fine-mapping method into a normalized DataFrame."""
    data = config["data"]
    fine_map_chunksize = int(data.get("fine_map_chunksize", 250000))
    fine_map_path, source_summary, settings = resolve_single_fine_map_path(eqtl, config, project_root, method_name)
    keep_column = settings.get("keep_column")
    keep_values = settings.get("keep_values") or []
    pip_column = settings.get("pip_column")
    min_pip = settings.get("min_pip")
    alias_map = dict(DEFAULT_FINE_MAP_ALIAS_MAP)
    alias_map.update({str(source): str(target) for source, target in settings.get("alias_map", {}).items()})

    requested_columns = set(join_columns)
    requested_columns |= set(str(column) for column in settings.get("output_columns", []))
    if output_columns:
        requested_columns |= set(output_columns)
    if keep_column:
        requested_columns.add(str(keep_column))
    if pip_column:
        requested_columns.add(str(pip_column))

    fine_map = load_fine_map_frame(
        fine_map_path,
        requested_columns,
        alias_map=alias_map,
        keep_column=str(keep_column) if keep_column else None,
        keep_values=list(keep_values),
        pip_column=str(pip_column) if pip_column else None,
        min_pip=float(min_pip) if min_pip is not None else None,
        chunksize=fine_map_chunksize,
    )
    if "variant_id" in fine_map.columns:
        fine_map["variant_id"] = fine_map["variant_id"].map(normalize_gtex_variant_id)
    missing_join = [column for column in join_columns if column not in fine_map.columns]
    if missing_join:
        raise KeyError(f"Fine-mapping file {fine_map_path} is missing join columns {missing_join!r}.")
    if fine_map.duplicated(subset=join_columns).any():
        if pip_column and str(pip_column) in fine_map.columns:
            fine_map[str(pip_column)] = pd.to_numeric(fine_map[str(pip_column)], errors="coerce")
            fine_map = fine_map.sort_values(str(pip_column), ascending=False)
        fine_map = fine_map.drop_duplicates(subset=join_columns, keep="first").copy()
    summary = {
        "method": method_name,
        "fine_map_file": str(fine_map_path),
        "fine_map_keep_column": keep_column,
        "fine_map_keep_values": list(keep_values),
        "fine_map_pip_column": pip_column,
        "fine_map_min_pip": float(min_pip) if min_pip is not None else None,
        "fine_map_rows_loaded": int(len(fine_map)),
        **source_summary,
    }
    return fine_map, summary


def apply_intersection_fine_map_filter(eqtl: pd.DataFrame, config: dict, project_root: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    """Keep only variant-gene pairs supported by multiple fine-mapping methods."""
    data = config["data"]
    join_columns = resolve_join_columns(data)
    methods = [str(method) for method in data.get("fine_map_intersection_methods", ["caviar", "caveman", "dapg"])]
    min_methods = int(data.get("fine_map_intersection_min_methods", len(methods)))
    if min_methods > len(methods):
        raise ValueError("fine_map_intersection_min_methods cannot exceed the number of configured methods.")

    per_method_frames: list[pd.DataFrame] = []
    per_method_summary: dict[str, object] = {}
    for method_name in methods:
        frame, summary = load_single_fine_map_frame(eqtl, config, project_root, method_name, join_columns)
        per_method_summary[method_name] = summary
        pip_column = str(summary.get("fine_map_pip_column") or "pip")
        if pip_column not in frame.columns:
            raise KeyError(f"Intersection method {method_name!r} does not provide a PIP column.")
        renamed = frame[join_columns + [pip_column]].copy()
        renamed = renamed.rename(columns={pip_column: f"pip_{method_name}"})
        per_method_frames.append(renamed)

    merged = per_method_frames[0]
    for frame in per_method_frames[1:]:
        merged = merged.merge(frame, on=join_columns, how="inner")

    pip_columns = [f"pip_{method_name}" for method_name in methods]
    merged["finemap_method_count"] = merged[pip_columns].notna().astype(int).sum(axis=1)
    merged["finemap_methods"] = ",".join(methods)
    merged = merged.loc[merged["finemap_method_count"] >= min_methods].copy()

    filtered = eqtl.merge(merged, on=join_columns, how="inner")
    summary = {
        "fine_map_enabled": True,
        "fine_map_source": "intersect",
        "fine_map_join_columns": join_columns,
        "fine_map_intersection_methods": methods,
        "fine_map_intersection_min_methods": min_methods,
        "fine_map_rows_before_filter": int(len(eqtl)),
        "fine_map_rows_after_filter": int(len(filtered)),
        "fine_map_method_summaries": per_method_summary,
    }
    return filtered, summary


def apply_fine_map_filter(eqtl: pd.DataFrame, config: dict, project_root: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    """Apply the configured fine-mapping mode before sequence extraction."""
    data = config["data"]
    source = str(data.get("fine_map_source", "none") or "none").strip().lower()
    join_columns = resolve_join_columns(data)
    if source == "none":
        return eqtl, {"fine_map_enabled": False, "fine_map_source": "none"}
    if source == "intersect":
        return apply_intersection_fine_map_filter(eqtl, config, project_root)

    fine_map, source_summary = load_single_fine_map_frame(eqtl, config, project_root, source, join_columns)
    merged = eqtl.merge(fine_map, on=join_columns, how="left", suffixes=("", "_fine_map"))
    mask = pd.Series(True, index=merged.index)
    pip_column = source_summary.get("fine_map_pip_column")
    if pip_column:
        mask &= pd.to_numeric(merged[str(pip_column)], errors="coerce").notna()
    filtered = merged.loc[mask].copy()
    summary = {
        "fine_map_enabled": True,
        "fine_map_source": source,
        "fine_map_join_columns": join_columns,
        "fine_map_rows_before_filter": int(len(merged)),
        "fine_map_rows_after_filter": int(len(filtered)),
        **source_summary,
    }
    return filtered, summary
