from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from allele_simplex.config import set_by_dot_path
from allele_simplex.train import train as train_allele_simplex


def map_workspace_path(value: str | Path) -> Path:
    """Map container /workspace paths to the local repo when running on host."""
    path = Path(value)
    workspace_root = os.environ.get("PIPELINE_WORKSPACE_ROOT")
    if workspace_root and str(path).startswith("/workspace"):
        return Path(workspace_root) / str(path).removeprefix("/workspace").lstrip("/")
    return path


def load_yaml(path: str | Path) -> dict[str, Any]:
    with map_workspace_path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a mapping in YAML file: {path}")
    return payload


def load_json(path: str | Path) -> dict[str, Any]:
    """Load a JSON object from disk."""
    with map_workspace_path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON mapping in file: {path}")
    return payload


def load_model_registry_entry(pipeline_config: dict[str, Any], model_name: str) -> dict[str, Any]:
    model_registry = pipeline_config["models"]
    if model_name not in model_registry:
        available = ", ".join(sorted(model_registry))
        raise KeyError(f"Model {model_name!r} is not registered in pipeline config. Available: {available}")
    model_entry = copy.deepcopy(model_registry[model_name])
    model_entry["config"] = load_yaml(model_entry["config_path"])
    return model_entry


def localize_pipeline_paths(pipeline_config: dict[str, Any]) -> dict[str, Any]:
    """Translate /workspace paths when the trainer is invoked with --runtime host."""
    if os.environ.get("PIPELINE_RUNTIME") != "host":
        return pipeline_config
    localized = copy.deepcopy(pipeline_config)
    sections = {
        "prep": ["config_path", "dataset_ready_marker"],
        "data": ["dataset_path", "summary_path"],
        "outputs": ["root_dir", "model_dir", "results_dir", "cache_dir"],
    }
    for section, keys in sections.items():
        for key in keys:
            value = localized.get(section, {}).get(key)
            if value:
                localized[section][key] = str(map_workspace_path(value))
    for model_entry in localized.get("models", {}).values():
        if model_entry.get("config_path"):
            model_entry["config_path"] = str(map_workspace_path(model_entry["config_path"]))
    return localized


def checkpoint_metadata_candidates(checkpoint_path: str | Path) -> list[Path]:
    """Return possible metadata files associated with a previous-stage checkpoint."""
    checkpoint = map_workspace_path(checkpoint_path)
    timestamp_dir = checkpoint.parents[1]
    model_dir = checkpoint.parents[2]
    artifacts_dir = checkpoint.parents[4]
    results_dir = artifacts_dir / "results" / model_dir.name / timestamp_dir.name
    return [results_dir / "run_summary.json", results_dir / "run_manifest.json"]


def load_model_config_from_checkpoint(checkpoint_path: str | Path) -> dict[str, Any] | None:
    """Load the exact model config embedded in a previous-stage checkpoint."""
    checkpoint = torch.load(map_workspace_path(checkpoint_path), map_location="cpu")
    embedded = checkpoint.get("config", {})
    if isinstance(embedded, dict):
        model_config = embedded.get("model")
        if isinstance(model_config, dict) and model_config:
            return model_config
    return None


def synchronize_model_config_from_checkpoint(native_config: dict[str, Any]) -> None:
    """Replace the current model block with the exact Stage 1 architecture metadata."""
    training = native_config["training"]
    stage = str(training.get("stage", ""))
    if stage not in {"allele", "effect"}:
        return
    checkpoint = training.get("stage1_checkpoint_path") or training.get("init_checkpoint")
    if not checkpoint:
        return
    embedded_model_config = load_model_config_from_checkpoint(checkpoint)
    if embedded_model_config is not None:
        native_config["model"] = copy.deepcopy(embedded_model_config)
        training["resolved_model_config_from_checkpoint"] = str(map_workspace_path(checkpoint))
        training["resolved_model_config_source"] = "checkpoint.config.model"
        return
    for candidate in checkpoint_metadata_candidates(checkpoint):
        if not candidate.exists():
            continue
        metadata = load_json(candidate)
        source_config = metadata.get("native_config", metadata)
        model_config = source_config.get("model")
        if not isinstance(model_config, dict) or not model_config:
            continue
        native_config["model"] = copy.deepcopy(model_config)
        training["resolved_model_config_from_checkpoint"] = str(candidate)
        training["resolved_model_config_source"] = "run_metadata"
        return
    raise FileNotFoundError(
        "Could not recover Stage 1 model architecture metadata for checkpoint "
        f"{checkpoint}. Expected run_summary.json or run_manifest.json next to the originating run."
    )


def build_native_training_config(
    pipeline_config: dict[str, Any],
    model_name: str,
    timestamp: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    model_entry = load_model_registry_entry(pipeline_config, model_name)
    model_config = model_entry["config"]
    prep_config = load_yaml(pipeline_config["prep"]["config_path"])

    dataset_path = Path(pipeline_config["data"]["dataset_path"])
    if not dataset_path.exists():
        raise FileNotFoundError(f"Prepared dataset not found: {dataset_path}")

    stage_name = str(model_config.get("runtime", {}).get("stage_name", model_config["training"]["stage"]))
    run_name = str(pipeline_config["pipeline"]["run_name"])
    results_root = Path(pipeline_config["outputs"]["results_dir"]) / model_name / timestamp
    model_root = Path(pipeline_config["outputs"]["model_dir"]) / model_name / timestamp
    output_dir = results_root / stage_name
    checkpoint_dir = model_root / "checkpoints"

    native_config: dict[str, Any] = {
        "seed": int(pipeline_config["pipeline"]["seed"]),
        "device": model_config.get("runtime", {}).get("device", "auto"),
        "data": copy.deepcopy(prep_config["data"]),
        "model": copy.deepcopy(model_config["model"]),
        "training": copy.deepcopy(model_config["training"]),
    }
    native_config["data"]["dataset_file"] = str(dataset_path)
    native_config["data"]["standardize_beta"] = bool(model_config.get("data", {}).get("standardize_beta", True))
    native_config["training"]["output_dir"] = str(output_dir)
    native_config["training"]["checkpoint_dir"] = str(checkpoint_dir)
    native_config["training"]["use_wandb"] = bool(pipeline_config["tracking"]["wandb_enabled"])
    native_config["training"]["wandb_project"] = pipeline_config["tracking"]["project"]
    tracking_entity = pipeline_config["tracking"].get("entity")
    native_config["training"]["wandb_entity"] = tracking_entity if tracking_entity else None
    native_config["training"]["wandb_tags"] = list(pipeline_config["tracking"].get("tags", []))
    native_config["training"]["wandb_run_name"] = f"{run_name}-{model_name}-{stage_name}-{timestamp}"
    if "search" in model_config:
        native_config["search"] = copy.deepcopy(model_config["search"])

    resolve_stage_checkpoint_defaults(pipeline_config, model_name, native_config)
    synchronize_model_config_from_checkpoint(native_config)

    manifest = {
        "run_name": run_name,
        "timestamp": timestamp,
        "model": model_name,
        "service": model_entry["service"],
        "model_family": model_entry["model_family"],
        "stage_name": stage_name,
        "dataset_path": str(dataset_path),
        "results_dir": str(results_root),
        "output_dir": str(output_dir),
        "checkpoint_dir": str(checkpoint_dir),
        "tracking": pipeline_config["tracking"],
        "native_config": native_config,
    }
    return native_config, manifest


def latest_checkpoint(model_dir: Path, model_name: str, checkpoint_name: str) -> str | None:
    """Return the newest checkpoint for a registered model key, if present."""
    candidates = sorted(
        (model_dir / model_name).glob(f"*/checkpoints/{checkpoint_name}"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return str(candidates[0]) if candidates else None


def previous_stage_candidates(model_name: str, stage: str) -> tuple[list[str], str] | None:
    """Return model keys and checkpoint filename for the previous stage, if any."""
    if stage in {"allele", "effect"}:
        base = model_name.removesuffix("_stage2")
        base = base.removesuffix("_stage3")
        return [base, f"{base}_stage1"], "stage1_best.pt"
    return None


def resolve_stage_checkpoint_defaults(
    pipeline_config: dict[str, Any],
    model_name: str,
    native_config: dict[str, Any],
) -> None:
    """Default Stage 2/3 initialization to the latest completed previous stage."""
    training = native_config["training"]
    stage = str(training.get("stage", ""))
    if training.get("stage1_checkpoint_path") or training.get("init_checkpoint"):
        return
    model_dir = Path(pipeline_config["outputs"]["model_dir"])
    previous = previous_stage_candidates(model_name, stage)
    if previous is None:
        return
    candidates, checkpoint_name = previous
    for candidate in candidates:
        checkpoint = latest_checkpoint(model_dir, candidate, checkpoint_name)
        if checkpoint:
            target_key = "stage1_checkpoint_path" if stage == "allele" else "init_checkpoint"
            training[target_key] = checkpoint
            return


def ensure_dirs(paths: list[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def preflight_initial_checkpoint(config: dict[str, Any]) -> None:
    """Fail before W&B sweep creation when a staged run lacks its prerequisite checkpoint."""
    training = config["training"]
    stage = str(training.get("stage", ""))
    checkpoint = training.get("stage1_checkpoint_path") or training.get("init_checkpoint")
    if stage not in {"allele", "effect"}:
        return
    expected = "stage1_best.pt"
    if not checkpoint:
        raise FileNotFoundError(
            f"training.stage={stage!r} requires previous-stage checkpoint {expected}. "
            "Run the previous stage first or set the checkpoint path explicitly."
        )
    if not Path(checkpoint).exists():
        raise FileNotFoundError(f"Configured previous-stage checkpoint does not exist: {checkpoint}")


def apply_wandb_sweep_overrides(config: dict[str, Any], wandb_config: dict[str, Any]) -> dict[str, Any]:
    """Apply W&B sweep parameters encoded as dotted config paths."""
    updated = copy.deepcopy(config)
    for key, value in dict(wandb_config).items():
        if "." in key:
            set_by_dot_path(updated, key, value)
    return updated


def run_wandb_sweep(
    native_config: dict[str, Any],
    manifest: dict[str, Any],
    count: int | None,
    *,
    resume: bool = False,
    sweep_id: str | None = None,
) -> dict[str, Any]:
    """Create or resume a W&B Bayesian sweep from the model YAML search block."""
    search = native_config.get("search", {})
    if not search.get("enabled", False):
        raise ValueError("Cannot run sweep: native config has search.enabled=false.")
    import wandb

    training = native_config["training"]
    active_sweep_id = sweep_id
    if resume:
        if not active_sweep_id:
            raise ValueError("resume=True requires an existing sweep_id.")
    else:
        sweep_config = {
            "method": search.get("method", "bayes"),
            "metric": search["metric"],
            "parameters": search["parameters"],
        }
        active_sweep_id = wandb.sweep(
            sweep=sweep_config,
            project=training["wandb_project"],
            entity=training.get("wandb_entity"),
        )
    results: list[dict[str, Any]] = []

    def train_trial() -> None:
        with wandb.init(
            project=training["wandb_project"],
            entity=training.get("wandb_entity"),
            tags=training.get("wandb_tags"),
            name=training.get("wandb_run_name"),
        ):
            trial_config = apply_wandb_sweep_overrides(native_config, wandb.config)
            result = train_allele_simplex(trial_config)
            results.append(result)

    try:
        wandb.agent(
            active_sweep_id,
            function=train_trial,
            entity=training.get("wandb_entity"),
            project=training["wandb_project"],
            count=count,
        )
    except Exception as exc:
        if resume:
            raise RuntimeError(
                "Failed to resume W&B sweep agent. "
                f"Verify that sweep_id={active_sweep_id!r} exists under "
                f"entity={training.get('wandb_entity')!r} project={training['wandb_project']!r}."
            ) from exc
        raise
    return {
        "sweep_id": active_sweep_id,
        "resumed": resume,
        "trial_results": results,
        "manifest": manifest,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the baseline Gaussian BERT trainer inside the model container.")
    parser.add_argument("--config", required=True, help="Path to the shared pipeline config.")
    parser.add_argument("--model", default="baseline_bert", help="Model key declared in configs/pipeline.yaml.")
    parser.add_argument("--sweep", action="store_true", help="Run the configured W&B Bayesian sweep instead of one training run.")
    parser.add_argument("--sweep-count", type=int, default=None, help="Maximum number of W&B sweep trials for this agent.")
    parser.add_argument("--resume", action="store_true", help="Resume an existing W&B sweep instead of creating a new one.")
    parser.add_argument("--sweep-id", type=str, default=None, help="Existing W&B sweep id to resume.")
    args = parser.parse_args()

    pipeline_config = localize_pipeline_paths(load_yaml(args.config))
    active_model = os.environ.get("PIPELINE_ACTIVE_MODEL", args.model)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    native_config, manifest = build_native_training_config(
        pipeline_config,
        active_model,
        timestamp,
    )
    preflight_initial_checkpoint(native_config)
    ensure_dirs([Path(manifest["results_dir"]), Path(manifest["output_dir"]), Path(manifest["checkpoint_dir"])])
    manifest_path = Path(manifest["results_dir"]) / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    run_sweep = args.sweep or os.environ.get("PIPELINE_RUN_SWEEP", "").lower() in {"1", "true", "yes"}
    resume_sweep = args.resume or os.environ.get("PIPELINE_RESUME_SWEEP", "").lower() in {"1", "true", "yes"}
    sweep_count = args.sweep_count
    if sweep_count is None and os.environ.get("PIPELINE_SWEEP_COUNT"):
        sweep_count = int(os.environ["PIPELINE_SWEEP_COUNT"])
    sweep_id = args.sweep_id or os.environ.get("PIPELINE_SWEEP_ID")
    if resume_sweep and not run_sweep:
        raise ValueError("Sweep resume requires sweep mode.")
    if resume_sweep and not sweep_id:
        raise ValueError("Sweep resume requires a sweep id.")
    if run_sweep:
        result = run_wandb_sweep(
            native_config,
            manifest,
            sweep_count,
            resume=resume_sweep,
            sweep_id=sweep_id,
        )
    else:
        result = train_allele_simplex(native_config)
    summary = {**manifest, "training_result": result}
    summary_path = Path(manifest["results_dir"]) / "run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
