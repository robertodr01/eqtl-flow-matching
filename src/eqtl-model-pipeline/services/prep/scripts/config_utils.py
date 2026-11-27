from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml

# Backward-compatible CLI alias:
# `--finemap tar` still resolves to the explicit GTEx CAVIAR method.
FINEMAP_ALIASES = {
    "tar": "caviar",
}


def _deep_merge(base: dict, override: dict) -> dict:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_yaml(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return payload


def normalize_finemap_choice(value: str | None) -> str | None:
    """Normalize CLI/config aliases to the canonical fine-mapping method name."""
    if value is None:
        return None
    normalized = str(value).strip().lower()
    return FINEMAP_ALIASES.get(normalized, normalized)


def resolve_config(path: str | Path, *, split: str | None = None, finemap: str | None = None) -> dict:
    """Resolve the base prep YAML plus one split variant and one fine-mapping variant.

    The prep config is organized on two orthogonal axes:
    - split: chromosome holdout vs random split
    - finemap: none / one method / intersection of methods

    This helper merges the selected variants into one concrete runtime config
    and materializes the final dataset/signal-analysis output paths.
    """
    payload = load_yaml(path)
    variants = payload.get("variants", {})
    split_variants = variants.get("split", {})
    finemap_variants = variants.get("finemap", {})

    effective_split = split or str(payload.get("defaults", {}).get("split", "chromosome"))
    effective_finemap = normalize_finemap_choice(finemap) or str(payload.get("defaults", {}).get("finemap", "none"))

    if effective_split not in split_variants:
        raise KeyError(f"Unknown prep split {effective_split!r}. Available: {sorted(split_variants)}")
    if effective_finemap not in finemap_variants:
        raise KeyError(f"Unknown prep finemap {effective_finemap!r}. Available: {sorted(finemap_variants)}")

    base_config = {key: value for key, value in payload.items() if key not in {"defaults", "variants"}}
    split_variant = split_variants[effective_split]
    finemap_variant = finemap_variants[effective_finemap]

    resolved = _deep_merge(base_config, split_variant.get("config", {}))
    resolved = _deep_merge(resolved, finemap_variant.get("config", {}))

    dataset_suffix = f"{split_variant.get('dataset_suffix', '')}{finemap_variant.get('dataset_suffix', '')}"
    analysis_suffix = f"{split_variant.get('analysis_suffix', '')}{finemap_variant.get('analysis_suffix', '')}"

    data = resolved.setdefault("data", {})
    analysis = resolved.setdefault("analysis", {})
    dataset_template = data.pop("dataset_file_template", None)
    if dataset_template:
        data["dataset_file"] = str(dataset_template).format(dataset_suffix=dataset_suffix)
    output_template = analysis.pop("output_dir_template", None)
    if output_template:
        analysis["output_dir"] = str(output_template).format(analysis_suffix=analysis_suffix)

    resolved.setdefault("meta", {})
    resolved["meta"].update(
        {
            "config_path": str(path),
            "split": effective_split,
            "finemap": effective_finemap,
            "dataset_suffix": dataset_suffix,
            "analysis_suffix": analysis_suffix,
        }
    )
    return resolved
