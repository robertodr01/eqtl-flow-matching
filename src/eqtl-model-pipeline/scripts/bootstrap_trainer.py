from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_SERVICE_DIR = PROJECT_ROOT / "services" / "trainer-template"
TEMPLATE_CONFIG_PATH = PROJECT_ROOT / "configs" / "models" / "template.yaml"


def slug_to_package_name(model_key: str) -> str:
    package = re.sub(r"[^a-zA-Z0-9]+", "_", model_key).strip("_").lower()
    if not package:
        raise ValueError("Could not derive a valid package name from model key.")
    return f"{package}_trainer"


def replace_text(path: Path, replacements: dict[str, str]) -> None:
    content = path.read_text(encoding="utf-8")
    for source, target in replacements.items():
        content = content.replace(source, target)
    path.write_text(content, encoding="utf-8")


def iter_text_files(root: Path) -> list[Path]:
    return [path for path in root.rglob("*") if path.is_file()]


def bootstrap(model_key: str, model_family: str | None) -> tuple[Path, Path]:
    if not TEMPLATE_SERVICE_DIR.exists():
        raise FileNotFoundError(f"Missing template service directory: {TEMPLATE_SERVICE_DIR}")
    if not TEMPLATE_CONFIG_PATH.exists():
        raise FileNotFoundError(f"Missing template config file: {TEMPLATE_CONFIG_PATH}")

    service_name = f"trainer-{model_key}"
    compose_service_name = f"trainer_{model_key.replace('-', '_')}"
    package_name = slug_to_package_name(model_key)
    family_name = model_family or model_key

    destination_service_dir = PROJECT_ROOT / "services" / service_name
    destination_config_path = PROJECT_ROOT / "configs" / "models" / f"{model_key}.yaml"
    if destination_service_dir.exists():
        raise FileExistsError(f"Destination already exists: {destination_service_dir}")
    if destination_config_path.exists():
        raise FileExistsError(f"Destination already exists: {destination_config_path}")

    shutil.copytree(TEMPLATE_SERVICE_DIR, destination_service_dir)
    shutil.copy2(TEMPLATE_CONFIG_PATH, destination_config_path)

    template_package_dir = destination_service_dir / "src" / "model_package_template"
    destination_package_dir = destination_service_dir / "src" / package_name
    template_package_dir.rename(destination_package_dir)

    replacements = {
        "__MODEL_KEY__": model_key,
        "__SERVICE_NAME__": compose_service_name,
        "__MODEL_FAMILY__": family_name,
        "model_package_template": package_name,
    }
    for path in iter_text_files(destination_service_dir):
        replace_text(path, replacements)
    replace_text(destination_config_path, replacements)
    return destination_service_dir, destination_config_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap a new trainer service from services/trainer-template.")
    parser.add_argument("--model-key", required=True, help="Model key used in configs/pipeline.yaml, e.g. transformer.")
    parser.add_argument("--model-family", help="Optional stable family label for manifests and tooling.")
    args = parser.parse_args()

    service_dir, config_path = bootstrap(args.model_key, args.model_family)
    compose_service_name = f"trainer_{args.model_key.replace('-', '_')}"
    family_name = args.model_family or args.model_key
    print(f"Created service template at {service_dir}")
    print(f"Created model config at {config_path}")
    print("Next steps:")
    print(f"1. Register '{args.model_key}' in configs/pipeline.yaml")
    print("   Suggested pipeline.yaml entry:")
    print("   models:")
    print(f"     {args.model_key}:")
    print(f"       service: {compose_service_name}")
    print(f"       model_family: {family_name}")
    print(f"       config_path: /workspace/configs/models/{args.model_key}.yaml")
    print(f"2. Add a Docker Compose service for '{compose_service_name}'")
    print("   Suggested docker-compose.yml entry:")
    print(f"   {compose_service_name}:")
    print("     build:")
    print(f"       context: ./services/trainer-{args.model_key}")
    print("       dockerfile: Dockerfile")
    print("     volumes:")
    print("       - ./configs:/workspace/configs")
    print("       - ./data:/workspace/data")
    print("       - ./artifacts:/workspace/artifacts")
    print(f"       - ./services/trainer-{args.model_key}:/workspace/services/trainer-{args.model_key}")
    print(f"     working_dir: /workspace/services/trainer-{args.model_key}")
    print('     profiles: ["trainers"]')
    print(f"3. Replace the template logic inside {service_dir / 'train.py'}")
    print(f"4. Add the real dependencies to {service_dir / 'requirements.txt'}")


if __name__ == "__main__":
    main()
