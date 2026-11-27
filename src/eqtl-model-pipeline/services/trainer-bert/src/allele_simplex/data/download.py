"""Download GTEx Whole Blood eQTL associations and a GRCh38 reference FASTA."""

from __future__ import annotations

import argparse
import gzip
import shutil
import tarfile
from pathlib import Path

import requests
from tqdm import tqdm

from allele_simplex.config import load_config, resolve_project_paths
from allele_simplex.utils import ensure_dir


def download_file(url: str, output_path: str | Path, chunk_size: int = 1024 * 1024) -> Path:
    """Download a URL to disk with streaming and a progress bar.

    Existing non-empty files are kept to make interrupted notebook workflows idempotent.
    """
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    if output_path.exists() and output_path.stat().st_size > 0:
        print(f"Keeping existing file: {output_path}")
        return output_path

    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        with output_path.open("wb") as handle:
            with tqdm(total=total, unit="B", unit_scale=True, desc=output_path.name) as progress:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if chunk:
                        handle.write(chunk)
                        progress.update(len(chunk))
    return output_path


def gunzip_file(input_path: str | Path, output_path: str | Path) -> Path:
    """Decompress a gzip file once, preserving the compressed original."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    if output_path.exists() and output_path.stat().st_size > 0:
        print(f"Keeping existing decompressed file: {output_path}")
        return output_path
    with gzip.open(input_path, "rb") as source, output_path.open("wb") as target:
        shutil.copyfileobj(source, target)
    return output_path


def extract_member_from_tar(archive_path: str | Path, member_suffix: str, output_path: str | Path) -> Path:
    """Extract the GTEx tissue file from the official eQTL tar archive.

    GTEx v8 often exposes the complete `GTEx_Analysis_v8_eQTL.tar` archive rather
    than stable direct URLs for each tissue. We keep the downstream filename stable
    by extracting the matching member into the configured `eqtl_file` path.
    """
    archive_path = Path(archive_path)
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    if output_path.exists() and output_path.stat().st_size > 0:
        print(f"Keeping existing extracted file: {output_path}")
        return output_path

    with tarfile.open(archive_path, mode="r") as archive:
        member = next(
            (candidate for candidate in archive.getmembers() if candidate.name.endswith(member_suffix)),
            None,
        )
        if member is None:
            raise FileNotFoundError(f"Could not find *{member_suffix} inside {archive_path}")
        source = archive.extractfile(member)
        if source is None:
            raise FileNotFoundError(f"Could not extract {member.name} from {archive_path}")
        with output_path.open("wb") as target:
            shutil.copyfileobj(source, target)
    return output_path


def download_eqtl_file(data_config: dict) -> Path:
    """Download the configured eQTL file, falling back to the official GTEx tar archive."""
    try:
        return download_file(data_config["eqtl_url"], data_config["eqtl_file"])
    except requests.HTTPError as exc:
        status_code = exc.response.status_code if exc.response is not None else None
        if status_code != 404 or not data_config.get("eqtl_archive_url"):
            raise
        print("Direct GTEx tissue URL returned 404; downloading official GTEx eQTL archive.")
        archive_path = download_file(data_config["eqtl_archive_url"], data_config["eqtl_archive_file"])
        return extract_member_from_tar(
            archive_path,
            Path(data_config["eqtl_file"]).name,
            data_config["eqtl_file"],
        )


def download_all(config_path: str | Path) -> None:
    """Download all raw inputs declared in the YAML config."""
    config_path = Path(config_path)
    config = resolve_project_paths(load_config(config_path), config_path.resolve().parent.parent)
    data_config = config["data"]
    ensure_dir(data_config["raw_dir"])
    download_eqtl_file(data_config)
    download_file(data_config["reference_url"], data_config["reference_fasta_gz"])
    gunzip_file(data_config["reference_fasta_gz"], data_config["reference_fasta"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/baseline.yaml")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    download_all(args.config)


if __name__ == "__main__":
    main()
