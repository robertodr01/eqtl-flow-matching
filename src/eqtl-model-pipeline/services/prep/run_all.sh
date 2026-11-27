#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PREP_CONFIG="${PIPELINE_PREP_CONFIG:-/workspace/configs/prep/eda.yaml}"
PREP_SPLIT="${PIPELINE_PREP_SPLIT:-}"
PREP_FINEMAP="${PIPELINE_PREP_FINEMAP:-}"
RESOLVE_ARGS=()
if [[ -n "$PREP_SPLIT" ]]; then
  RESOLVE_ARGS+=(--split "$PREP_SPLIT")
fi
if [[ -n "$PREP_FINEMAP" ]]; then
  RESOLVE_ARGS+=(--finemap "$PREP_FINEMAP")
fi

python -u scripts/download_data.py --config "$PREP_CONFIG" "${RESOLVE_ARGS[@]}"
python -u scripts/build_dataset.py --config "$PREP_CONFIG" "${RESOLVE_ARGS[@]}"
python -u scripts/analyze_signal.py --config "$PREP_CONFIG" "${RESOLVE_ARGS[@]}"
touch /workspace/data/processed/PREPARED_READY

echo "Dataset ready using config $PREP_CONFIG${PREP_SPLIT:+ split=$PREP_SPLIT}${PREP_FINEMAP:+ finemap=$PREP_FINEMAP}"
