#!/bin/bash
# Run Track A layered Cocoon reference baselines across Purdue (n=2..40) and F10 (k=4,6,8).
# Requires Python 3 with z3-solver installed.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
OUT_PATH="${1:-${REPO_ROOT}/results/cocoon/baselines.json}"

export OMP_NUM_THREADS=1
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

mkdir -p "$(dirname "${OUT_PATH}")"

echo "[e4-baselines] Running Cocoon layered reference sweep -> ${OUT_PATH}"
python3 -m experiments.cocoon.baseline.cocoon_layered_ref \
  --sweep \
  --purdue-scales 2,4,8,12,16,20,24,32,36,40 \
  --f10-scales 4,6,8 \
  --backend z3 \
  --require-z3 \
  --out "${OUT_PATH}"

echo "[e4-baselines] Completed cleanly: ${OUT_PATH}"
