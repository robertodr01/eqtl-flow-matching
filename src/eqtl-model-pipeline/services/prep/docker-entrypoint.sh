#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/workspace/services/prep"
cd "$ROOT_DIR"

PREP_CONFIG="${PIPELINE_PREP_CONFIG:-/workspace/configs/prep/eda.yaml}"
PREP_SPLIT="${PIPELINE_PREP_SPLIT:-random}"
PREP_FINEMAP="${PIPELINE_PREP_FINEMAP:-none}"
TARGET_DATASET="$(
  python - <<'PY'
from pathlib import Path
import os
import sys

sys.path.insert(0, str(Path("/workspace/services/prep/scripts")))
from config_utils import resolve_config

config = resolve_config(
    os.environ.get("PIPELINE_PREP_CONFIG", "/workspace/configs/prep/eda.yaml"),
    split=os.environ.get("PIPELINE_PREP_SPLIT"),
    finemap=os.environ.get("PIPELINE_PREP_FINEMAP"),
)
print(config["data"]["dataset_file"])
PY
)"

if [ ! -f "$TARGET_DATASET" ]; then
  echo "Processed dataset not found at $TARGET_DATASET. Starting download + build pipeline in background..."
  TQDM_LOGGABLE_FORCE=logging bash run_all.sh &
else
  echo "Processed dataset already present at $TARGET_DATASET. Skipping data build."
  touch /workspace/data/processed/PREPARED_READY
fi

exec jupyter lab \
  --ip=0.0.0.0 \
  --port=8888 \
  --no-browser \
  --allow-root \
  --NotebookApp.token= \
  --NotebookApp.password=
