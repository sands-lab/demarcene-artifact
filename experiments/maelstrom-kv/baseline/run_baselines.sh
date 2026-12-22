#!/bin/bash
# Build etcd-raft-kv baseline + harness binaries and evaluate on the 10-seed Tier-1 suite.
# Requires Go 1.22+ and Python 3.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${EXP_DIR}/../.." && pwd)"

export PATH="${HOME}/opt/go/bin:${HOME}/.local/bin:${PATH}"
export GOMODCACHE="${GOMODCACHE:-${HOME}/opt/gomodcache}"

BIN_DIR="${EXP_DIR}/bin"
mkdir -p "${BIN_DIR}" "${REPO_ROOT}/results/maelstrom-kv"

if [ ! -x "${BIN_DIR}/fault-proxy" ]; then
  echo "[baseline] Building fault-proxy..."
  (cd "${EXP_DIR}/harness/fault-proxy" && go mod tidy && go build -o "${BIN_DIR}/fault-proxy" .)
fi

if [ ! -x "${BIN_DIR}/porcupine-check" ]; then
  echo "[baseline] Building porcupine-check..."
  (cd "${EXP_DIR}/harness/porcupine-check" && go mod tidy && go build -o "${BIN_DIR}/porcupine-check" .)
fi

if [ ! -x "${BIN_DIR}/baseline-etcd-raft" ]; then
  echo "[baseline] Building etcd-raft-kv baseline..."
  (cd "${EXP_DIR}/baseline/etcd-raft-kv" && go mod tidy && go build -o "${BIN_DIR}/baseline-etcd-raft" .)
fi

echo "[baseline] Running 10-seed held-out Tier-1 evaluation on etcd-raft-kv..."
cd "${REPO_ROOT}"
python3 "${EXP_DIR}/oracles/tier1_heldout.py" \
  --binary "${BIN_DIR}/baseline-etcd-raft" \
  --label "etcd-raft-v3.6.0" \
  --out "${REPO_ROOT}/results/maelstrom-kv/baselines.json"

echo "[baseline] Saved baseline report to ${REPO_ROOT}/results/maelstrom-kv/baselines.json"
