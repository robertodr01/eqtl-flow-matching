"""Evaluate a trained checkpoint and export per-example predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from allele_simplex.data.dataset import EQTLWindowDataset, collate_eqtl_batch
from allele_simplex.metrics import (
    batch_predictions,
    finalize_metrics,
    merge_metric_sums,
    regression_and_allele_metrics,
)
from allele_simplex.model import ConditionalAlleleSimplexModel
from allele_simplex.train import forward_model, move_batch_to_device
from allele_simplex.utils import ensure_dir, resolve_device, save_json


def evaluate_checkpoint(checkpoint_path: str | Path, split: str = "test") -> dict[str, float]:
    """Load a checkpoint, evaluate one split, and export CSV predictions."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint["config"]
    config["data"]["train_beta_mean"] = float(checkpoint.get("train_beta_mean", config["data"].get("train_beta_mean", 0.0)))
    config["data"]["train_beta_std"] = float(checkpoint.get("train_beta_std", config["data"].get("train_beta_std", 1.0)))
    device = resolve_device(config.get("device", "auto"))
    model = ConditionalAlleleSimplexModel(**config["model"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dataset = EQTLWindowDataset(
        config["data"]["dataset_file"],
        split=split,
        confidence_weight=config["training"].get("confidence_weight", "none"),
        max_confidence_weight=config["training"].get("max_confidence_weight", 10.0),
        confidence_weight_alpha=float(config["training"].get("confidence_weight_alpha", 1.0)),
        standardize_beta=bool(config["data"].get("standardize_beta", False)),
        beta_mean=float(config["data"].get("train_beta_mean", 0.0)),
        beta_std=float(config["data"].get("train_beta_std", 1.0)),
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["training"].get("num_workers", 0)),
        collate_fn=collate_eqtl_batch,
    )

    accumulator: dict[str, float] = {}
    prediction_frames = []
    with torch.no_grad():
        stage = str(config["training"]["stage"])
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            outputs = forward_model(model, batch, stage)
            merge_metric_sums(accumulator, regression_and_allele_metrics(outputs, batch))
            cpu_batch = {key: value.detach().cpu() if isinstance(value, torch.Tensor) else value for key, value in batch.items()}
            prediction_frames.append(batch_predictions(outputs, cpu_batch))

    metrics = finalize_metrics(accumulator, split)
    output_dir = ensure_dir(Path(config["training"]["output_dir"]) / "evaluation")
    pd.concat(prediction_frames, ignore_index=True).to_csv(output_dir / f"{split}_predictions.csv", index=False)
    save_json(metrics, output_dir / f"{split}_metrics.json")
    print(metrics)
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    return parser


def main() -> None:
    args = build_parser().parse_args()
    evaluate_checkpoint(args.checkpoint, args.split)


if __name__ == "__main__":
    main()
