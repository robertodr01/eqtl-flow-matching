from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise SystemExit("PyYAML is required on the host to run scripts/run_pipeline.py") from exc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PIPELINE_CONFIG = PROJECT_ROOT / "configs" / "pipeline.yaml"
REQUIRED_MODEL_FIELDS = ("service", "config_path", "model_family")
SUPPORTED_FINEMAP_CHOICES = ("none", "caviar", "caveman", "dapg", "intersect", "api", "local", "tar")


def load_yaml_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise SystemExit(f"Expected a YAML mapping in {path}")
    return payload


def deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def resolve_prep_runtime_config(prep_config: dict, *, split: str | None = None, finemap: str | None = None) -> dict:
    variants = prep_config.get("variants", {})
    split_variants = variants.get("split", {})
    finemap_variants = variants.get("finemap", {})
    effective_split = split or str(prep_config.get("defaults", {}).get("split", "chromosome"))
    effective_finemap = ({"tar": "caviar"}.get(finemap, finemap) if finemap else None) or str(prep_config.get("defaults", {}).get("finemap", "none"))
    if effective_split not in split_variants:
        raise SystemExit(f"Unknown prep split {effective_split!r}. Available: {sorted(split_variants)}")
    if effective_finemap not in finemap_variants:
        raise SystemExit(f"Unknown prep finemap {effective_finemap!r}. Available: {sorted(finemap_variants)}")

    resolved = {key: value for key, value in prep_config.items() if key not in {"defaults", "variants"}}
    split_variant = split_variants[effective_split]
    finemap_variant = finemap_variants[effective_finemap]
    resolved = deep_merge(resolved, split_variant.get("config", {}))
    resolved = deep_merge(resolved, finemap_variant.get("config", {}))
    dataset_suffix = f"{split_variant.get('dataset_suffix', '')}{finemap_variant.get('dataset_suffix', '')}"
    analysis_suffix = f"{split_variant.get('analysis_suffix', '')}{finemap_variant.get('analysis_suffix', '')}"
    if "data" in resolved and "dataset_file_template" in resolved["data"]:
        template = resolved["data"].pop("dataset_file_template")
        resolved["data"]["dataset_file"] = str(template).format(dataset_suffix=dataset_suffix)
    if "analysis" in resolved and "output_dir_template" in resolved["analysis"]:
        template = resolved["analysis"].pop("output_dir_template")
        resolved["analysis"]["output_dir"] = str(template).format(analysis_suffix=analysis_suffix)
    resolved.setdefault("meta", {})
    resolved["meta"].update({"split": effective_split, "finemap": effective_finemap})
    return resolved


def validate_model_registry(config: dict, source: Path) -> dict[str, dict]:
    models = config.get("models")
    if not isinstance(models, dict) or not models:
        raise SystemExit(f"{source} must define a non-empty 'models' mapping.")

    for model_name, model_entry in models.items():
        if not isinstance(model_entry, dict):
            raise SystemExit(f"Model entry {model_name!r} in {source} must be a mapping.")
        missing = [field for field in REQUIRED_MODEL_FIELDS if not model_entry.get(field)]
        if missing:
            missing_fields = ", ".join(missing)
            raise SystemExit(f"Model entry {model_name!r} in {source} is missing required fields: {missing_fields}")
    return models


def load_runtime_config() -> tuple[dict, dict[str, dict]]:
    pipeline_config = load_yaml_config(PIPELINE_CONFIG)
    model_registry = validate_model_registry(pipeline_config, PIPELINE_CONFIG)
    return pipeline_config, model_registry


def run_compose(args: list[str], *, env: dict[str, str] | None = None) -> None:
    cmd = ["docker", "compose", *args]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True, env=env)


def workspace_path(value: str) -> str:
    return value.replace("/workspace", str(PROJECT_ROOT), 1) if value.startswith("/workspace") else value


def resolve_prep_config_path(config: dict, prep_config_override: str | None = None) -> Path:
    if prep_config_override:
        candidate = Path(prep_config_override)
        return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
    return Path(workspace_path(config["prep"]["config_path"]))


def ensure_prep(
    config: dict,
    *,
    prep_config_override: str | None = None,
    prep_split: str | None = None,
    prep_finemap: str | None = None,
) -> None:
    effective_prep_split = prep_split or config.get("prep", {}).get("split")
    effective_prep_finemap = prep_finemap or config.get("prep", {}).get("finemap")
    marker = Path(config["prep"]["dataset_ready_marker"].replace("/workspace", str(PROJECT_ROOT)))
    prep_config_path = resolve_prep_config_path(config, prep_config_override)
    prep_config = resolve_prep_runtime_config(
        load_yaml_config(prep_config_path),
        split=effective_prep_split,
        finemap=effective_prep_finemap,
    )
    dataset = Path(workspace_path(prep_config["data"]["dataset_file"]))
    if dataset.exists() and (marker.exists() or prep_config_override):
        print(f"Prep artifacts already present: {dataset}", flush=True)
        return
    prep_service = config["prep"]["service"]
    env = os.environ.copy()
    env["PIPELINE_PREP_CONFIG"] = (
        prep_config_override if prep_config_override and prep_config_override.startswith("/workspace")
        else str(prep_config_path).replace(str(PROJECT_ROOT), "/workspace", 1)
    )
    if effective_prep_split:
        env["PIPELINE_PREP_SPLIT"] = effective_prep_split
    if effective_prep_finemap:
        env["PIPELINE_PREP_FINEMAP"] = effective_prep_finemap
    run_compose(["run", "--build", "--rm", prep_service], env=env)


def train_model(
    model_registry: dict[str, dict],
    model_name: str,
    *,
    runtime: str = "docker",
    sweep: bool = False,
    sweep_count: int | None = None,
    resume: bool = False,
    sweep_id: str | None = None,
) -> None:
    if model_name not in model_registry:
        available = ", ".join(sorted(model_registry))
        raise SystemExit(f"Unknown model {model_name!r}. Available: {available}")

    env = os.environ.copy()
    env["PIPELINE_ACTIVE_MODEL"] = model_name
    env["PIPELINE_RUNTIME"] = runtime
    env["PIPELINE_WORKSPACE_ROOT"] = str(PROJECT_ROOT)
    if sweep:
        env["PIPELINE_RUN_SWEEP"] = "true"
    if sweep_count is not None:
        env["PIPELINE_SWEEP_COUNT"] = str(sweep_count)
    if resume:
        env["PIPELINE_RESUME_SWEEP"] = "true"
    if sweep_id:
        env["PIPELINE_SWEEP_ID"] = sweep_id

    if runtime == "docker":
        service = model_registry[model_name]["service"]
        cmd = ["docker", "compose", "run", "--rm", service]
    elif runtime == "host":
        config_path = Path(workspace_path(model_registry[model_name]["config_path"]))
        service_name = str(model_registry[model_name]["service"])
        service_dir = service_name.replace("_", "-")
        trainer_dir = PROJECT_ROOT / "services" / service_dir
        if not config_path.exists():
            raise SystemExit(f"Model config does not exist on host: {config_path}")
        if not (trainer_dir / "train.py").exists():
            raise SystemExit(f"Trainer service {service_name!r} does not have a host train.py at {trainer_dir}")
        env["PYTHONPATH"] = str(trainer_dir / "src") + os.pathsep + env.get("PYTHONPATH", "")
        cmd = [
            sys.executable,
            "-u",
            str(trainer_dir / "train.py"),
            "--config",
            str(PIPELINE_CONFIG),
            "--model",
            model_name,
        ]
    else:
        raise SystemExit(f"Unsupported runtime {runtime!r}. Expected 'docker' or 'host'.")

    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True, env=env)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run prep/train stages for the eQTL multi-container pipeline.")
    parser.add_argument("command", choices=["prep", "train", "all"])
    parser.add_argument("--model", help="Override pipeline.default_model for the current run")
    parser.add_argument("--prep-config", help="Override the prep YAML, e.g. configs/prep/eda.yaml")
    parser.add_argument("--split", choices=["chromosome", "random"], help="Prep split strategy.")
    parser.add_argument("--finemap", choices=list(SUPPORTED_FINEMAP_CHOICES), help="Prep fine-mapping source.")
    parser.add_argument("--runtime", choices=["docker", "host"], default="docker", help="Run training in Docker or directly on the host.")
    parser.add_argument("--sweep", action="store_true", help="Run the selected model's W&B Bayesian sweep.")
    parser.add_argument("--sweep-count", type=int, help="Maximum number of W&B sweep trials for this trainer agent.")
    parser.add_argument("--resume", action="store_true", help="Resume an existing W&B sweep instead of creating a new one.")
    parser.add_argument("--sweep-id", help="Existing W&B sweep id to resume, e.g. 2ktkpv96.")
    args = parser.parse_args()

    if args.resume and not args.sweep:
        raise SystemExit("--resume requires --sweep.")
    if args.sweep_id and not args.sweep:
        raise SystemExit("--sweep-id requires --sweep.")
    if args.resume and not args.sweep_id:
        raise SystemExit("--resume requires --sweep-id.")

    pipeline_config, model_registry = load_runtime_config()
    model_name = args.model or pipeline_config["pipeline"]["default_model"]

    if args.command in {"prep", "all"}:
        ensure_prep(
            pipeline_config,
            prep_config_override=args.prep_config,
            prep_split=args.split,
            prep_finemap=args.finemap,
        )
    if args.command in {"train", "all"}:
        train_model(
            model_registry,
            model_name,
            runtime=args.runtime,
            sweep=args.sweep,
            sweep_count=args.sweep_count,
            resume=args.resume,
            sweep_id=args.sweep_id,
        )


if __name__ == "__main__":
    main()
