from __future__ import annotations

import argparse
import gzip
import logging
import shutil
import sys
import tarfile
from pathlib import Path

import requests
from tqdm_loggable.auto import tqdm

from config_utils import resolve_config

SUPPORTED_FINEMAP_CHOICES = ("none", "caviar", "caveman", "dapg", "intersect", "api", "local", "tar")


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


def download_file(url: str, output_path: Path, chunk_size: int = 1024 * 1024) -> Path:
    ensure_dir(output_path.parent)
    if output_path.exists() and output_path.stat().st_size > 0:
        print(f"Keeping existing file: {output_path}", flush=True)
        return output_path
    print(f"Downloading {url} -> {output_path}", flush=True)
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        with output_path.open("wb") as handle:
            with tqdm(
                total=total,
                unit="B",
                unit_scale=True,
                desc=output_path.name,
                file=sys.stderr,
                dynamic_ncols=True,
                miniters=1,
            ) as progress:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if chunk:
                        handle.write(chunk)
                        progress.update(len(chunk))
    print(f"Completed download for {output_path.name}", flush=True)
    return output_path


def delete_if_exists(path: Path) -> None:
    if path.exists():
        path.unlink()


def extract_member_from_tar(archive_path: Path, member_suffix: str, output_path: Path) -> Path:
    ensure_dir(output_path.parent)
    if output_path.exists() and output_path.stat().st_size > 0:
        print(f"Keeping existing extracted file: {output_path}", flush=True)
        return output_path
    print(f"Extracting *{member_suffix} from {archive_path}", flush=True)
    with tarfile.open(archive_path, mode="r") as archive:
        member = next((candidate for candidate in archive.getmembers() if candidate.name.endswith(member_suffix)), None)
        if member is None:
            raise FileNotFoundError(f"Could not find *{member_suffix} inside {archive_path}")
        source = archive.extractfile(member)
        if source is None:
            raise FileNotFoundError(f"Could not extract {member.name} from {archive_path}")
        with output_path.open("wb") as target:
            shutil.copyfileobj(source, target)
    print(f"Completed extraction to {output_path}", flush=True)
    return output_path


def gunzip_file(input_path: Path, output_path: Path) -> Path:
    ensure_dir(output_path.parent)
    if output_path.exists() and output_path.stat().st_size > 0:
        print(f"Keeping existing decompressed file: {output_path}", flush=True)
        return output_path
    print(f"Decompressing {input_path} -> {output_path}", flush=True)
    with gzip.open(input_path, "rb") as source, output_path.open("wb") as target:
        shutil.copyfileobj(source, target)
    print(f"Completed decompression to {output_path}", flush=True)
    return output_path


def download_optional_ccre_bed(data: dict, project_root: Path) -> None:
    ccre_url = data.get("ccre_url")
    ccre_bed_gz = data.get("ccre_bed_gz")
    ccre_bed_file = data.get("ccre_bed_file")
    if not ccre_url or not ccre_bed_gz or not ccre_bed_file:
        print("Skipping cCRE download because ccre_url/ccre_bed_gz/ccre_bed_file are not fully configured.", flush=True)
        return
    ccre_gz_path = resolve_path(project_root, ccre_bed_gz)
    ccre_bed_path = resolve_path(project_root, ccre_bed_file)
    download_file(ccre_url, ccre_gz_path)
    gunzip_file(ccre_gz_path, ccre_bed_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download GTEx Whole Blood and GRCh38 FASTA.")
    parser.add_argument("--config", default="../../configs/prep/eda.yaml")
    parser.add_argument("--split", choices=["chromosome", "random"], help="Split strategy to resolve from the prep config.")
    parser.add_argument("--finemap", choices=list(SUPPORTED_FINEMAP_CHOICES), help="Fine-mapping source to resolve from the prep config.")
    args = parser.parse_args()
    configure_logging()

    project_root = Path(__file__).resolve().parents[1]
    config = resolve_config(project_root / args.config, split=args.split, finemap=args.finemap)
    data = config["data"]

    raw_dir = resolve_path(project_root, data["raw_dir"])
    ensure_dir(raw_dir)

    eqtl_file = resolve_path(project_root, data["eqtl_file"])
    archive_file = resolve_path(project_root, data["eqtl_archive_file"])
    try:
        download_file(data["eqtl_url"], eqtl_file)
    except requests.HTTPError as exc:
        status_code = exc.response.status_code if exc.response is not None else None
        if status_code != 404:
            raise
        print("Direct GTEx URL returned 404, falling back to GTEx archive.", flush=True)
        download_file(data["eqtl_archive_url"], archive_file)
        try:
            extract_member_from_tar(archive_file, eqtl_file.name, eqtl_file)
        except tarfile.ReadError:
            print("Existing GTEx archive is incomplete or corrupted. Re-downloading it from scratch.", flush=True)
            delete_if_exists(archive_file)
            delete_if_exists(eqtl_file)
            download_file(data["eqtl_archive_url"], archive_file)
            extract_member_from_tar(archive_file, eqtl_file.name, eqtl_file)

    fasta_gz = resolve_path(project_root, data["reference_fasta_gz"])
    fasta = resolve_path(project_root, data["reference_fasta"])
    download_file(data["reference_url"], fasta_gz)
    gunzip_file(fasta_gz, fasta)
    download_optional_ccre_bed(data, project_root)
    print("Download completed.", flush=True)


if __name__ == "__main__":
    main()
