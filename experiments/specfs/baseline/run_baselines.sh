#!/usr/bin/env bash
# Build and benchmark all E1 Track A baselines on Linux under
# the EXACT SAME locked FUSE mount flags (oracles/mount_flags.sh):
#   1. tmpfs / local NVMe ceiling (native kernel VFS, zero FUSE IPC)
#   2. null_fuse ceiling (raw /dev/fuse dispatch ceiling)
#   3. SYSSPEC-Base (SJTU-IPADS/specfs base generated C FS)
#   4. SYSSPEC-Ext4 (SJTU-IPADS/specfs evolved Ext4-patch variant if built)
#
# Writes unified JSON output to: results/specfs/baselines.json
# Requires a Linux host with /dev/fuse and libfuse3-dev.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${EXP_DIR}/../.." && pwd)"

# shellcheck source=../oracles/mount_flags.sh
source "${EXP_DIR}/oracles/mount_flags.sh"

THIRD_PARTY="${REPO_ROOT}/third_party"
SPECFS_REPO="${THIRD_PARTY}/specfs"
OUT_JSON="${REPO_ROOT}/results/specfs/baselines.json"
ARMS=("i_meta" "i_io" "i_general")

if [ -n "${WHATLIVES_SCRATCH:-}" ]; then
  SCRATCH="${WHATLIVES_SCRATCH}/baselines-$$"
else
  SCRATCH="${TMPDIR:-/tmp}/demarcene-baselines-$$"
fi
mkdir -p "${SCRATCH}" "${THIRD_PARTY}" "$(dirname "${OUT_JSON}")"

cleanup() {
  local rc=$?
  specfs_unmount "${SCRATCH}/mnt"
  rm -rf "${SCRATCH}" || true
  exit "${rc}"
}
trap cleanup EXIT INT TERM

echo "[run_baselines] host=$(hostname) locked_flags=${SPECFS_LOCKED_FUSE_FLAGS_STR}"
echo "[run_baselines] scratch=${SCRATCH}"

# 1. Build null_fuse ceiling binary
echo "[run_baselines] Building baseline/null_fuse..."
make -C "${SCRIPT_DIR}" clean all

# 2. Ensure SJTU-IPADS/specfs is cloned under third_party/specfs
if [ ! -d "${SPECFS_REPO}" ]; then
  echo "[run_baselines] Cloning SJTU-IPADS/specfs into ${SPECFS_REPO}..."
  git clone --depth 1 https://github.com/SJTU-IPADS/specfs.git "${SPECFS_REPO}"
fi
SPECFS_SHA="$(git -C "${SPECFS_REPO}" rev-parse HEAD 2>/dev/null || echo unknown)"
echo "[run_baselines] SJTU-IPADS/specfs HEAD=${SPECFS_SHA}"

# Attempt to build SYSSPEC-Base and SYSSPEC-Ext4 binaries if Makefiles exist
SYSSPEC_BASE_BIN=""
SYSSPEC_EXT4_BIN=""

for candidate_dir in \
  "${SPECFS_REPO}/sysspec/genfs" \
  "${SPECFS_REPO}/genfs" \
  "${SPECFS_REPO}/src"; do
  if [ -f "${candidate_dir}/Makefile" ]; then
    echo "[run_baselines] Building SYSSPEC-Base in ${candidate_dir}..."
    if make -C "${candidate_dir}" -j4; then
      # Locate produced executable (first non-script executable in directory)
      SYSSPEC_BASE_BIN="$(find "${candidate_dir}" -maxdepth 2 -type f -executable ! -name '*.sh' ! -name '*.py' | head -n 1 || true)"
      [ -n "${SYSSPEC_BASE_BIN}" ] && break
    fi
  fi
done

for ext4_dir in \
  "${SPECFS_REPO}/sysspec/evolvefs" \
  "${SPECFS_REPO}/evolvefs"; do
  if [ -f "${ext4_dir}/Makefile" ]; then
    echo "[run_baselines] Building SYSSPEC-Ext4 in ${ext4_dir}..."
    if make -C "${ext4_dir}" -j4; then
      SYSSPEC_EXT4_BIN="$(find "${ext4_dir}" -maxdepth 2 -type f -executable ! -name '*.sh' ! -name '*.py' | head -n 1 || true)"
      [ -n "${SYSSPEC_EXT4_BIN}" ] && break
    fi
  fi
done

# 3. Benchmark all systems across all arms via the unified tier0_smoke.py harness
BENCH_TMP="${SCRATCH}/results"
mkdir -p "${BENCH_TMP}"

run_bench_json() {
  local sys_name="$1"
  local mode="$2"
  local target="$3"
  local arm="$4"
  local out_file="${BENCH_TMP}/${sys_name}_${arm}.json"

  echo "[run_baselines] Benchmarking system=${sys_name} arm=${arm}..."
  if [ "${mode}" = "raw" ]; then
    python3 "${EXP_DIR}/oracles/tier0_smoke.py" \
      --raw-dir "${target}" \
      --arm "${arm}" \
      --scratch "${SCRATCH}" \
      --bench-only \
      --json > "${out_file}" || true
  else
    python3 "${EXP_DIR}/oracles/tier0_smoke.py" \
      --bin "${target}" \
      --arm "${arm}" \
      --scratch "${SCRATCH}" \
      --bench-only \
      --json > "${out_file}" || true
  fi
}

# Native tmpfs / local scratch ceiling directory
TMPFS_DIR="/dev/shm/demarcene-tmpfs-bench-${USER}-$$"
if mkdir -p "${TMPFS_DIR}" 2>/dev/null; then
  TMPFS_TARGET="${TMPFS_DIR}"
else
  TMPFS_TARGET="${SCRATCH}/raw_nvme"
  mkdir -p "${TMPFS_TARGET}"
fi

for arm in "${ARMS[@]}"; do
  run_bench_json "tmpfs" "raw" "${TMPFS_TARGET}" "${arm}"
  run_bench_json "null_fuse" "bin" "${SCRIPT_DIR}/null_fuse" "${arm}"
  if [ -n "${SYSSPEC_BASE_BIN}" ] && [ -x "${SYSSPEC_BASE_BIN}" ]; then
    run_bench_json "sysspec_base" "bin" "${SYSSPEC_BASE_BIN}" "${arm}"
  fi
  if [ -n "${SYSSPEC_EXT4_BIN}" ] && [ -x "${SYSSPEC_EXT4_BIN}" ]; then
    run_bench_json "sysspec_ext4" "bin" "${SYSSPEC_EXT4_BIN}" "${arm}"
  fi
done

rm -rf "${TMPFS_DIR}" 2>/dev/null || true

# 4. Aggregate into results/specfs/baselines.json
python3 - "${BENCH_TMP}" "${OUT_JSON}" "${SPECFS_SHA}" "${SPECFS_LOCKED_FUSE_FLAGS_STR}" "${SYSSPEC_BASE_BIN}" "${SYSSPEC_EXT4_BIN}" <<'PYEOF'
import json
import socket
import sys
import time
from pathlib import Path

bench_dir = Path(sys.argv[1])
out_json = Path(sys.argv[2])
specfs_sha = sys.argv[3]
mount_flags = sys.argv[4]
base_bin = sys.argv[5]
ext4_bin = sys.argv[6]

systems = {}
for path in sorted(bench_dir.glob("*.json")):
    stem = path.stem
    parts = stem.split("_i_", 1)
    if len(parts) != 2:
        continue
    sys_key = parts[0]
    arm = "i_" + parts[1]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        continue
    m = data.get("metrics") or {}
    systems.setdefault(sys_key, {"arms": {}})["arms"][arm] = {
        "passed": bool(data.get("passed", False)),
        "throughput": m.get("throughput"),
        "p99_us": m.get("p99_us"),
        "mount_flags": m.get("mount_flags", mount_flags),
        "bench_details": m.get("bench_details", {}),
    }

payload = {
    "schema_version": "1.0",
    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "host": socket.gethostname(),
    "locked_mount_flags": mount_flags,
    "specfs_repo_sha": specfs_sha,
    "binaries": {
        "sysspec_base": base_bin or None,
        "sysspec_ext4": ext4_bin or None,
    },
    "systems": systems,
}

out_json.parent.mkdir(parents=True, exist_ok=True)
out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(f"[run_baselines] Wrote {out_json} with systems={sorted(systems.keys())}")
PYEOF
