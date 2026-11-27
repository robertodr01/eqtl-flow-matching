"""Run single-locus inference from a trained checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from pyfaidx import Fasta

from allele_simplex.constants import BASE_TO_IDX, CONDITION_TO_IDX, admissible_alternatives
from allele_simplex.data.dataset import one_hot_sequence, stable_gene_hash_index
from allele_simplex.data.preprocess import safe_fetch_window
from allele_simplex.model import ConditionalAlleleSimplexModel
from allele_simplex.utils import resolve_device


def infer_locus(
    checkpoint_path: str | Path,
    chrom: str,
    pos: int,
    condition: str,
    gene_id: str | None = None,
    reference_fasta: str | Path | None = None,
) -> pd.DataFrame:
    """Predict allele posterior for one GRCh38 locus and desired regulatory condition."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint["config"]
    data_config = config["data"]
    half_window = int(data_config["window"])
    fasta_path = Path(reference_fasta or data_config["reference_fasta"])
    fasta = Fasta(fasta_path, rebuild=True, sequence_always_upper=True)
    sequence = safe_fetch_window(fasta, chrom, int(pos), half_window)
    if sequence is None:
        raise ValueError(f"Could not fetch a full window for {chrom}:{pos}")
    ref = sequence[half_window]
    if ref not in BASE_TO_IDX:
        raise ValueError(f"Reference base at {chrom}:{pos} is ambiguous: {ref!r}")

    device = resolve_device(config.get("device", "auto"))
    model = ConditionalAlleleSimplexModel(**config["model"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    batch_sequence = torch.as_tensor(one_hot_sequence(sequence)[None, ...], dtype=torch.float32, device=device)
    ref_idx = torch.tensor([BASE_TO_IDX[ref]], dtype=torch.long, device=device)
    condition_idx = torch.tensor([CONDITION_TO_IDX[condition]], dtype=torch.long, device=device)
    # The observed alternative is unused for candidate inference; provide a valid placeholder.
    alt_abs_idx = torch.tensor([BASE_TO_IDX[admissible_alternatives(ref)[0]]], dtype=torch.long, device=device)
    tss_distance_feat = torch.zeros(1, dtype=torch.float32, device=device)
    maf_feat = torch.zeros(1, dtype=torch.float32, device=device)
    gene_hash_idx = None
    if bool(config["model"].get("use_gene_id_embedding", False)):
        if not gene_id:
            raise ValueError("gene_id is required for inference when use_gene_id_embedding=true.")
        gene_hash_idx = torch.tensor(
            [stable_gene_hash_index(gene_id, int(config["model"].get("gene_hash_buckets", 8192)))],
            dtype=torch.long,
            device=device,
        )
    with torch.no_grad():
        outputs = model(
            batch_sequence,
            batch_sequence,
            ref_idx,
            alt_abs_idx,
            tss_distance_feat=tss_distance_feat,
            maf_feat=maf_feat,
            gene_hash_idx=gene_hash_idx,
            condition_idx=condition_idx,
        )

    alternatives = admissible_alternatives(ref)
    posterior = outputs["posterior"][0].detach().cpu().numpy()
    mu = outputs.get("mu_original", outputs["mu"])[0].detach().cpu().numpy()
    sigma = outputs.get("sigma_original", outputs["sigma"])[0].detach().cpu().numpy()
    result = pd.DataFrame(
        {
            "chrom": chrom,
            "pos": int(pos),
            "ref": ref,
            "condition": condition,
            "alt": alternatives,
            "mu": mu,
            "sigma": sigma,
            "p_up": outputs["p_up_candidates"][0].detach().cpu().numpy(),
            "p_down": outputs["p_down_candidates"][0].detach().cpu().numpy(),
            "posterior": posterior,
        }
    ).sort_values("posterior", ascending=False)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--chrom", required=True)
    parser.add_argument("--pos", required=True, type=int)
    parser.add_argument("--condition", required=True, choices=["up", "down"])
    parser.add_argument("--gene-id", help="Required when the checkpoint uses gene_id embeddings.")
    parser.add_argument("--reference-fasta")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    print(
        infer_locus(
            args.checkpoint,
            args.chrom,
            args.pos,
            args.condition,
            gene_id=args.gene_id,
            reference_fasta=args.reference_fasta,
        ).to_string(index=False)
    )


if __name__ == "__main__":
    main()
