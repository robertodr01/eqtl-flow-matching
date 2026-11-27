from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_model_input(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError(
            "Model inputs must use LABEL=/path/to/test_predictions.csv format."
        )
    label, raw_path = value.split("=", 1)
    path = Path(raw_path).expanduser().resolve()
    if not path.exists():
        raise argparse.ArgumentTypeError(f"Predictions file does not exist: {path}")
    if not label.strip():
        raise argparse.ArgumentTypeError("Model label cannot be empty.")
    return label.strip(), path


def observed_mu(row: pd.Series) -> float:
    column = f"mu_{row['observed_alt']}"
    value = row.get(column, math.nan)
    return float(value) if pd.notna(value) else math.nan


def observed_direction_probability(row: pd.Series) -> float:
    column = f"p_up_{row['observed_alt']}" if float(row["beta"]) >= 0.0 else f"p_down_{row['observed_alt']}"
    value = row.get(column, math.nan)
    return float(value) if pd.notna(value) else math.nan


def sign_prediction(row: pd.Series) -> float:
    p_up = row.get(f"p_up_{row['observed_alt']}", math.nan)
    p_down = row.get(f"p_down_{row['observed_alt']}", math.nan)
    if pd.isna(p_up) or pd.isna(p_down):
        return math.nan
    return 1.0 if float(p_up) >= float(p_down) else -1.0


def compute_summary(label: str, predictions_path: Path) -> dict[str, float | str]:
    frame = pd.read_csv(predictions_path)
    if frame.empty:
        raise ValueError(f"Predictions file is empty: {predictions_path}")

    frame = frame.copy()
    frame["observed_mu"] = frame.apply(observed_mu, axis=1)
    frame["observed_direction_probability"] = frame.apply(observed_direction_probability, axis=1)
    frame["predicted_sign"] = frame.apply(sign_prediction, axis=1)
    frame["true_sign"] = np.where(frame["beta"] >= 0.0, 1.0, -1.0)

    sign_mask = frame["predicted_sign"].notna()
    effect_mask = frame["observed_mu"].notna()
    prob_mask = frame["target_probability"].notna()
    direction_prob_mask = frame["observed_direction_probability"].notna()

    effect_errors = frame.loc[effect_mask, "observed_mu"] - frame.loc[effect_mask, "beta"]
    target_probabilities = frame.loc[prob_mask, "target_probability"].clip(lower=1e-8, upper=1.0)
    observed_direction_probabilities = frame.loc[direction_prob_mask, "observed_direction_probability"].clip(
        lower=1e-8,
        upper=1.0,
    )

    return {
        "model": label,
        "rows": int(len(frame)),
        "sign_accuracy": float(
            (frame.loc[sign_mask, "predicted_sign"] == frame.loc[sign_mask, "true_sign"]).mean()
        )
        if bool(sign_mask.any())
        else math.nan,
        "effect_size_mae": float(effect_errors.abs().mean()) if bool(effect_mask.any()) else math.nan,
        "effect_size_rmse": float(np.sqrt(np.mean(np.square(effect_errors)))) if bool(effect_mask.any()) else math.nan,
        "observed_allele_probability_mean": float(target_probabilities.mean()) if bool(prob_mask.any()) else math.nan,
        "observed_allele_nll": float((-np.log(target_probabilities)).mean()) if bool(prob_mask.any()) else math.nan,
        "observed_direction_probability_mean": float(observed_direction_probabilities.mean())
        if bool(direction_prob_mask.any())
        else math.nan,
    }


def plot_metric(summary: pd.DataFrame, metric: str, ylabel: str, output_path: Path) -> None:
    plot_frame = summary[["model", metric]].dropna().sort_values(metric, ascending=False)
    if plot_frame.empty:
        return
    plt.figure(figsize=(8, 4.5))
    plt.bar(plot_frame["model"], plot_frame[metric], color="#1f77b4")
    plt.ylabel(ylabel)
    plt.xlabel("Model")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build summary tables and comparison plots for model evaluation outputs."
    )
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        type=parse_model_input,
        help="Model input in LABEL=/path/to/test_predictions.csv format. Repeat for multiple models.",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/results/model_evaluation",
        help="Directory where summary tables and plots will be written.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = [compute_summary(label, path) for label, path in args.model]
    summary = pd.DataFrame(rows).sort_values("model").reset_index(drop=True)
    summary_csv = output_dir / "model_metric_summary.csv"
    summary_json = output_dir / "model_metric_summary.json"
    summary.to_csv(summary_csv, index=False)
    summary_json.write_text(json.dumps(summary.to_dict(orient="records"), indent=2), encoding="utf-8")

    plot_metric(summary, "sign_accuracy", "Sign Accuracy", output_dir / "sign_accuracy.png")
    plot_metric(summary, "effect_size_mae", "Effect Size MAE", output_dir / "effect_size_mae.png")
    plot_metric(
        summary,
        "observed_allele_probability_mean",
        "Observed Allele Probability",
        output_dir / "observed_allele_probability_mean.png",
    )

    print(summary.to_string(index=False))
    print(f"\nSaved summary to {summary_csv}")


if __name__ == "__main__":
    main()
