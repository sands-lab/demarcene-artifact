#!/bin/bash
# Baseline runner for Experiment E2 (verus-kv): Layered CapybaraKV reference (I_ref).
#
# Clones/checks out microsoft/verified-storage (osdi25-artifact @ 39e28d9b), verifies
# pinned Verus (4fb31891) + Z3, runs CapybaraKV formal verification, measures LoC breakdown,
# runs dual-backend benchmarks (VolatileMemoryMockingPersistentMemoryRegion AND
# FileBackedPersistentMemoryRegion on local NVMe scratch), and writes:
#   results/verus-kv/baselines.json
#
# Usage (on a host with Rust + Verus + Z3 installed):
#   bash experiments/verus-kv/baseline/run_baselines.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ="${WHATLIVES_PROJ:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
OPT_RUST="${HOME}/opt/rust"
OPT_VERUS="${HOME}/opt/verus"
THIRD_PARTY="${PROJ}/third_party"
VS_DIR="${THIRD_PARTY}/verified-storage"
RESULTS_DIR="${PROJ}/results/verus-kv"
OUT_JSON="${RESULTS_DIR}/baselines.json"

VERUS_SHA="4fb31891059952eebdf6b7de542c8090a5235580"
VERIFIED_STORAGE_REPO="https://github.com/microsoft/verified-storage.git"
VERIFIED_STORAGE_BRANCH="osdi25-artifact"
VERIFIED_STORAGE_SHA="39e28d9b86b24369c8b240d3f7439a7af7e28e86"

if [ -f "${OPT_VERUS}/env.sh" ]; then
  # shellcheck disable=SC1090
  source "${OPT_VERUS}/env.sh"
  unset VERUS_ROOT
elif [ -d "${OPT_VERUS}" ]; then
  export PATH="${OPT_VERUS}/source/target-verus/release:${OPT_VERUS}/source:${PATH}"
fi

if [ -n "${WHATLIVES_SCRATCH:-}" ]; then
  SCRATCH="${WHATLIVES_SCRATCH}/e2-baseline-$$"
else
  SCRATCH="${TMPDIR:-/tmp}/demarcene-e2-baseline-$$"
fi

mkdir -p "${RESULTS_DIR}" "${THIRD_PARTY}" "${SCRATCH}"
trap 'rm -rf "${SCRATCH}"' EXIT

echo "=== [E2 Baseline] Host=$(hostname) Scratch=${SCRATCH} ==="

# 1. Verify pinned Verus + Z3
VERUS_ACTUAL_SHA="unknown"
if [ -d "${OPT_VERUS}/.git" ]; then
  VERUS_ACTUAL_SHA="$(git -C "${OPT_VERUS}" rev-parse HEAD)"
fi
echo "[1/5] Verus commit: ${VERUS_ACTUAL_SHA} (expected ${VERUS_SHA})"
verus --version
z3 --version || "${OPT_VERUS}/source/z3" --version || true

# 2. Ensure pinned microsoft/verified-storage (osdi25-artifact @ 39e28d9b)
if [ ! -d "${VS_DIR}/.git" ]; then
  echo "[2/5] Cloning microsoft/verified-storage (${VERIFIED_STORAGE_BRANCH})..."
  git clone --branch "${VERIFIED_STORAGE_BRANCH}" "${VERIFIED_STORAGE_REPO}" "${VS_DIR}"
fi
git -C "${VS_DIR}" fetch origin "${VERIFIED_STORAGE_BRANCH}" || git -C "${VS_DIR}" fetch --all
git -C "${VS_DIR}" checkout "${VERIFIED_STORAGE_SHA}"
VS_ACTUAL_SHA="$(git -C "${VS_DIR}" rev-parse HEAD)"
echo "[2/5] verified-storage @ ${VS_ACTUAL_SHA}"

# Locate capybaraKV crate inside osdi25-artifact layout
if [ -d "${VS_DIR}/osdi25/capybaraKV/capybarakv" ]; then
  CAPY_DIR="${VS_DIR}/osdi25/capybaraKV/capybarakv"
  EVAL_DIR="${VS_DIR}/osdi25/capybaraKV/evaluation"
elif [ -d "${VS_DIR}/capybaraKV/capybarakv" ]; then
  CAPY_DIR="${VS_DIR}/capybaraKV/capybarakv"
  EVAL_DIR="${VS_DIR}/capybaraKV/evaluation"
else
  echo "ERROR: Could not locate capybarakv crate under ${VS_DIR}" >&2
  exit 1
fi

# 3. Verify CapybaraKV in Verus (--no-default-features selects POSIX mmap/volatile without PMDK)
echo "[3/5] Running CapybaraKV Verus verification in ${CAPY_DIR}..."
VERIFY_LOG="${SCRATCH}/verus_verify.log"
VERIFY_START=$(date +%s)
NUM_THREADS="${WHATLIVES_NUM_THREADS:-16}"
set +e
(
  cd "${CAPY_DIR}"
  /usr/bin/time -v cargo verus verify --no-default-features -- --num-threads "${NUM_THREADS}"
) > "${VERIFY_LOG}" 2>&1
VERIFY_RC=$?
set -e
VERIFY_END=$(date +%s)
VERIFY_SEC=$((VERIFY_END - VERIFY_START))
echo "[3/5] Verus verify rc=${VERIFY_RC} elapsed=${VERIFY_SEC}s"
tail -n 15 "${VERIFY_LOG}" || true

# 4. Collect CapybaraKV line counts via repo's count_capybarakv_lines.py (if present)
LOC_LOG="${SCRATCH}/loc_report.txt"
if [ -f "${CAPY_DIR}/src/count_capybarakv_lines.py" ]; then
  (cd "${CAPY_DIR}/src" && /usr/bin/python3 count_capybarakv_lines.py) > "${LOC_LOG}" 2>&1 || true
fi

# 5. Run dual-backend benchmarks: VolatileMemoryMockingPersistentMemoryRegion AND FileBackedPersistentMemoryRegion
echo "[4/5] Running CapybaraKV dual-backend tests & benchmarks (volatile + filebacked on ${SCRATCH})..."
VOL_LOG="${SCRATCH}/bench_volatile.log"
FB_LOG="${SCRATCH}/bench_filebacked.log"

# Audit mmap_pmemfile_t.rs flush implementation for paper transparency
MMAP_FLUSH_LINE="$(grep -n 'fn flush' -A 5 "${CAPY_DIR}/src/pmem/mmap_pmemfile_t.rs" 2>/dev/null | tr '\n' ' ' || echo 'not_found')"

# Build release binary / run built-in Rust benchmark if present under evaluation/benchmark
BENCH_CRATE="${EVAL_DIR}/benchmark"
if [ -d "${BENCH_CRATE}" ] && [ -f "${BENCH_CRATE}/Cargo.toml" ]; then
PIN_CPU="$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)"
PIN_CPU="${PIN_CPU:-0}"
echo "  Running osdi25 Rust benchmark crate at ${BENCH_CRATE} (pin_cpu=${PIN_CPU})..."
  (
    cd "${BENCH_CRATE}"
    taskset -c "${PIN_CPU}" cargo run --release --no-default-features -- --backend volatile
  ) > "${VOL_LOG}" 2>&1 || true
  (
    cd "${BENCH_CRATE}"
    taskset -c "${PIN_CPU}" cargo run --release --no-default-features -- --backend file --path "${SCRATCH}/capy_fb.pm"
  ) > "${FB_LOG}" 2>&1 || true
else
  echo "  Fallback: running cargo test --release --no-default-features inside ${CAPY_DIR}..."
  (cd "${CAPY_DIR}" && cargo test --release --no-default-features) > "${VOL_LOG}" 2>&1 || true
fi

# Also run our unified harness_rs reference timing on both backends for normalized comparison
HARNESS_STAGE="${SCRATCH}/harness_rs"
cp -R "${PROJ}/experiments/verus-kv/oracles/harness_rs" "${HARNESS_STAGE}"
PIN_CPU="${PIN_CPU:-$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status | cut -d, -f1 | cut -d- -f1)}"
HARNESS_VOL_JSON="$(cd "${HARNESS_STAGE}" && taskset -c "${PIN_CPU}" cargo run --release --quiet --bin bench -- --backend volatile --keys 256 --ops 4000)"
HARNESS_FB_JSON="$(cd "${HARNESS_STAGE}" && taskset -c "${PIN_CPU}" cargo run --release --quiet --bin bench -- --backend filebacked --keys 256 --ops 1000 --path "${SCRATCH}/harness_fb.pm")"

echo "[5/5] Writing ${OUT_JSON}..."
/usr/bin/python3 - "${OUT_JSON}" "${VS_ACTUAL_SHA}" "${VERUS_ACTUAL_SHA}" "${VERIFY_RC}" "${VERIFY_SEC}" "${VERIFY_LOG}" "${LOC_LOG}" "${VOL_LOG}" "${FB_LOG}" "${HARNESS_VOL_JSON}" "${HARNESS_FB_JSON}" "${MMAP_FLUSH_LINE}" <<'PYEOF'
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

(
    out_path,
    vs_sha,
    verus_sha,
    verify_rc,
    verify_sec,
    verify_log_path,
    loc_log_path,
    vol_log_path,
    fb_log_path,
    harness_vol_raw,
    harness_fb_raw,
    mmap_flush_audit,
) = sys.argv[1:13]

verify_txt = Path(verify_log_path).read_text(encoding="utf-8", errors="replace") if Path(verify_log_path).is_file() else ""
loc_txt = Path(loc_log_path).read_text(encoding="utf-8", errors="replace") if Path(loc_log_path).is_file() else ""
vol_txt = Path(vol_log_path).read_text(encoding="utf-8", errors="replace") if Path(vol_log_path).is_file() else ""
fb_txt = Path(fb_log_path).read_text(encoding="utf-8", errors="replace") if Path(fb_log_path).is_file() else ""

rss_match = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", verify_txt)
peak_rss_mb = round(int(rss_match.group(1)) / 1024.0, 2) if rss_match else None

ver_match = re.search(r"verification results::\s*(\d+)\s+verified,\s*(\d+)\s+errors", verify_txt)
verified_count = int(ver_match.group(1)) if ver_match else None
error_count = int(ver_match.group(2)) if ver_match else None

def parse_bench_or_fallback(raw_log: str, fallback_json: str) -> dict:
    ops_m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(?:ops/s|ops/sec|kops/s)", raw_log, re.IGNORECASE)
    p99_m = re.search(r"p99[^0-9]*([0-9]+(?:\.[0-9]+)?)\s*us", raw_log, re.IGNORECASE)
    fb = json.loads(fallback_json)
    if ops_m:
        ops = float(ops_m.group(1))
        if "kops" in ops_m.group(0).lower():
            ops *= 1000.0
        return {
            "source": "capybarakv_native",
            "ops_per_sec": round(ops, 2),
            "p99_us": float(p99_m.group(1)) if p99_m else fb.get("p99_us"),
            "harness_ref": fb,
        }
    return {
        "source": "harness_reference_fallback",
        "ops_per_sec": fb.get("ops_per_sec"),
        "p50_us": fb.get("p50_us"),
        "p99_us": fb.get("p99_us"),
        "bytes_per_commit": fb.get("bytes_per_commit"),
    }

payload = {
    "schema_version": "1.0",
    "timestamp": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "experiment": "verus-kv",
    "baseline": "CapybaraKV",
    "verified_storage_sha": vs_sha,
    "verus_sha": verus_sha,
    "baseline_layers": 5,
    "verification": {
        "returncode": int(verify_rc),
        "elapsed_sec": int(verify_sec),
        "verified_count": verified_count,
        "error_count": error_count,
        "peak_rss_mb": peak_rss_mb,
    },
    "mmap_flush_audit": mmap_flush_audit.strip(),
    "loc_report_excerpt": loc_txt[:2000],
    "volatile": parse_bench_or_fallback(vol_txt, harness_vol_raw),
    "filebacked": parse_bench_or_fallback(fb_txt, harness_fb_raw),
}

Path(out_path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(f"Wrote baseline summary to {out_path}")
PYEOF
