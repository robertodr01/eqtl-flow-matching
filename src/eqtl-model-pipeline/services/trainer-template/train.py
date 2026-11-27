from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a mapping in YAML file: {path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Template trainer entrypoint.")
    parser.add_argument("--config", required=True, help="Path to the shared pipeline config.")
    parser.add_argument("--model", default="__MODEL_KEY__", help="Model key declared in configs/pipeline.yaml.")
    args = parser.parse_args()

    pipeline_config = load_yaml(args.config)
    active_model = os.environ.get("PIPELINE_ACTIVE_MODEL", args.model)
    model_entry = pipeline_config["models"][active_model]
    model_config = load_yaml(model_entry["config_path"])

    payload = {
        "message": "Replace this template trainer with real training logic.",
        "model": active_model,
        "service": model_entry["service"],
        "model_family": model_entry["model_family"],
        "model_config": model_config,
    }
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
