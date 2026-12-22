#!/usr/bin/env bash
# Single-command deterministic verification script for `demarcene-artifact`.
# Requires NO LLM API key and NO root privileges.
#
# Verifies:
#   1. All 6 `.dmc` boundary contracts via `demarca check` + `demarca compile`
#      and checks canonical IR SHA-256 digests (including E7 `d8b42203...`).
#   2. `common` synthesis harness, tamper-guard, and telemetry unit tests.
#   3. E1 (SpecFS) static confinement auditor & adapter unit tests (+ /dev/fuse detection).
#   4. E2 (Verus-KV) static auditor & adapter tests + Rust crash-replay/adversarial suite.
#   5. E3 (Maelstrom-KV) Go static auditor & adapter unit tests.
#   6. E4 (Cocoon) Python confinement auditor, topologies, and verifier unit tests (+ Z3 check).
#   7. E5 (NetCompose) `demarca`-compiled boundary tests, archived synthesized interiors, & `go test`.
#   8. E6 (DelBox / OmegaBox) `demarca`-compiled boundary tests, Rust stub build, & harness tests.
#   9. E7 (InNetAllReduce) `demarca` + confinement auditor + Rust simulator (`runner_bin`) baselines
#      & synthesized interior compilation check.
#  10. Cross-domain result aggregation (`common/eval/aggregate.py`) over `results/`.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1

TMP_WORK="$(mktemp -d "${TMPDIR:-/tmp}/demarcene-verify.XXXXXX")"
trap 'rm -rf "${TMP_WORK}"' EXIT
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-${TMP_WORK}/cargo-target}"

PASS_COUNT=0
FAIL_COUNT=0
SKIP_COUNT=0
SUMMARY_ROWS=()

record_result() {
  local name="$1"
  local status="$2"
  local detail="$3"
  SUMMARY_ROWS+=("$(printf "%-38s | %-6s | %s" "${name}" "${status}" "${detail}")")
  case "${status}" in
    PASS) PASS_COUNT=$((PASS_COUNT + 1)) ;;
    FAIL) FAIL_COUNT=$((FAIL_COUNT + 1)) ;;
    SKIP) SKIP_COUNT=$((SKIP_COUNT + 1)) ;;
  esac
}

run_step() {
  local name="$1"
  shift
  local log_file="${TMP_WORK}/$(echo "${name}" | tr ' /():' '_____').log"
  echo ">>> [${name}]"
  if "$@" >"${log_file}" 2>&1; then
    record_result "${name}" "PASS" "ok"
    echo "    PASS"
  else
    local rc=$?
    record_result "${name}" "FAIL" "exit ${rc} (see output above)"
    echo "    FAIL (exit ${rc}):"
    tail -n 40 "${log_file}" | sed 's/^/      /'
  fi
}

echo "========================================================================"
echo " demarcene-artifact — Deterministic Verification Suite (No LLM API Key)"
echo "========================================================================"
echo "Repo root : ${REPO_ROOT}"
echo "OS / Arch : $(uname -s) / $(uname -m)"
echo "Python    : $(python3 --version 2>&1 || echo missing)"
echo "Rust      : $(rustc --version 2>&1 || echo missing)"
echo "Go        : $(go version 2>&1 || echo missing)"
echo "demarca   : $(command -v demarca || echo missing)"
echo "FUSE dev  : $([ -e /dev/fuse ] && echo '/dev/fuse present' || echo 'absent (Linux FUSE live tests skipped)')"
echo "------------------------------------------------------------------------"

# 1. Verify all 6 `.dmc` boundary contracts with `demarca`
check_dmc_contracts() {
  local exe
  exe="$(command -v demarca || true)"
  if [ -z "${exe}" ]; then
    echo "demarca binary not found on PATH. Install via:"
    echo "  cargo install --git https://github.com/demarca-lang/demarca --tag v0.2.0 --locked"
    return 1
  fi

  local specs=(
    "experiments/net-compose/spec/b1_survivable.dmc|experiments/net-compose/spec/grounding.toml|SurvivableDataPlane|04662f5f"
    "experiments/net-compose/spec/b2_unified.dmc|experiments/net-compose/spec/grounding.toml|SelfStabilizingDomain|0d0419bb"
    "experiments/net-compose/spec/b3_interdomain.dmc|experiments/net-compose/spec/grounding.toml|ExtensibleInterDomain|236a26a6"
    "experiments/omegabox/spec/delbox.dmc|experiments/omegabox/spec/grounding_delbox.toml|DelBox|a2de0195"
    "experiments/omegabox/spec/omegabox.dmc|experiments/omegabox/spec/grounding_omegabox.toml|OmegaBox|77ee7e56"
    "experiments/innet-allreduce/spec/innet_allreduce.dmc|experiments/innet-allreduce/spec/grounding.toml|InNetAllReduce|d8b42203"
  )

  for entry in "${specs[@]}"; do
    IFS='|' read -r dmc grd target expected_prefix <<< "${entry}"
    local inc_dir
    inc_dir="$(dirname "${dmc}")"
    local out_json="${TMP_WORK}/${target}.compiled.json"
    "${exe}" check "${dmc}" -I "${inc_dir}" --grounding "${grd}" --target "${target}"
    "${exe}" compile "${dmc}" -I "${inc_dir}" --grounding "${grd}" --target "${target}" -o "${out_json}"
    python3 - "${out_json}" "${expected_prefix}" "${target}" <<'PY'
import json, sys
ir = json.load(open(sys.argv[1], encoding="utf-8"))
sha = ir.get("canonical_sha256", "")
expected = sys.argv[2]
target = sys.argv[3]
assert sha.startswith(expected), f"{target}: expected sha prefix {expected}, got {sha}"
print(f"  {target}: canonical_sha256={sha}")
PY
  done
}
run_step "Contracts: demarca check+compile (6)" check_dmc_contracts

# 2. Common harness & guard tests
run_step "Common: harness & tamper-guard tests" \
  python3 -m unittest discover -s common/tests -v

# 3. E1 SpecFS (static confinement auditor & adapter tests)
run_step "E1 SpecFS: static audit & adapter" \
  python3 -m unittest discover -s experiments/specfs/tests -v

# 4. E2 Verus-KV (Python tests + Rust crash-replay & adversarial suite)
run_step "E2 Verus-KV: static audit & adapter" \
  python3 -m unittest discover -s experiments/verus-kv/tests -v

run_step "E2 Verus-KV: Rust crash-replay tests" \
  cargo test --manifest-path experiments/verus-kv/oracles/harness_rs/Cargo.toml

# 5. E3 Maelstrom-KV (Go static auditor & adapter tests)
run_step "E3 Maelstrom-KV: audit & adapter" \
  python3 -m unittest discover -s experiments/maelstrom-kv/tests -v

# 6. E4 Cocoon (Python confinement auditor, topologies, verifier tests + optional Z3 sweep)
run_step "E4 Cocoon: audit & verifier tests" \
  python3 -m unittest discover -s experiments/cocoon/tests -v

if python3 -c "import z3" >/dev/null 2>&1; then
  run_step "E4 Cocoon: Z3 layered baseline (F10)" \
    python3 -m experiments.cocoon.baseline.cocoon_layered_ref \
      --sweep --purdue-scales 2 --f10-scales 4 --backend z3 --require-z3 \
      --out "${TMP_WORK}/e4_z3_smoke.json"
else
  echo ">>> [E4 Cocoon: Z3 layered baseline (F10)]"
  echo "    SKIP (z3-solver not installed in this Python env; installed in Dockerfile)"
  record_result "E4 Cocoon: Z3 layered baseline (F10)" "SKIP" "z3-solver not installed locally"
fi

# 7. E5 NetCompose (demarca compiled boundary + archived best_opt interiors + Go simulator tests)
run_step "E5 NetCompose: compiled + snapshots" \
  python3 -m unittest discover -s experiments/net-compose/tests -v

run_step "E5 NetCompose: Go simulator tests" \
  bash -c 'cd experiments/net-compose/sim && go test ./... -v'

# 8. E6 DelBox / OmegaBox (demarca compiled boundary + Rust stub + harness tests)
run_step "E6 OmegaBox: compiled + harness tests" \
  python3 -m unittest discover -s experiments/omegabox/tests -v

# 9. E7 InNetAllReduce (pytest suite if available + Rust simulator baselines + synthesized check)
if python3 -m pytest --version >/dev/null 2>&1; then
  run_step "E7 InNetAllReduce: pytest suite" \
    python3 -m pytest -q experiments/innet-allreduce/tests/test_innet_allreduce.py
else
  echo ">>> [E7 InNetAllReduce: pytest suite]"
  echo "    SKIP (pytest not installed in this Python env; installed in Dockerfile)"
  record_result "E7 InNetAllReduce: pytest suite" "SKIP" "pytest not installed locally"
fi

check_e7_simulator() {
  # Verify static confinement auditor on all archived synthesized interiors
  python3 - <<'PY'
import pathlib, tempfile, shutil, sys
sys.path.insert(0, "experiments/innet-allreduce")
from oracles.audit_interior import audit_workspace
synth_dir = pathlib.Path("experiments/innet-allreduce/harness/synthesized/src")
snaps = sorted(p for p in synth_dir.glob("e7_*.rs"))
assert len(snaps) == 10, f"Expected 10 synthesized E7 snapshots, found {len(snaps)}"
for snap in snaps:
    with tempfile.TemporaryDirectory() as td:
        ws = pathlib.Path(td)
        (ws / "src").mkdir()
        shutil.copy2(snap, ws / "src" / "lib.rs")
        res = audit_workspace(ws)
        assert res.passed, f"{snap.name} failed static audit: {res.violations}"
print(f"All {len(snaps)} E7 synthesized interiors passed pure-Rust confinement audit.")
PY

  # Build and run locked Rust simulator baselines under Tier-0 (standard & HCA-aware models)
  cargo run --release --manifest-path experiments/innet-allreduce/harness/Cargo.toml \
    --bin runner_bin -- --mode baseline --baseline all --tier 0 --json \
    > "${TMP_WORK}/e7_baselines_tier0.json"

  python3 - "${TMP_WORK}/e7_baselines_tier0.json" <<'PY'
import json, sys
reports = json.load(open(sys.argv[1], encoding="utf-8"))
names = [r["interior_name"] for r in reports]
assert len(reports) == 5, f"Expected 5 baselines, got {names}"
for r in reports:
    assert r["passed"], f"Baseline {r['interior_name']} failed Tier-0"
    print(f"  baseline {r['interior_name']:<18} PASS  primary={r['metrics']['primary_metric']:.4f}")
PY

  # Verify `e7_hca_aware_warm_opt` compiles & passes Tier-0 under HCA-aware model (E'')
  local tmp_harness="${TMP_WORK}/e7_harness_eval"
  mkdir -p "${tmp_harness}"
  cp -R experiments/innet-allreduce/harness/Cargo.toml \
        experiments/innet-allreduce/harness/Cargo.lock \
        experiments/innet-allreduce/harness/perimeter \
        experiments/innet-allreduce/harness/baselines \
        experiments/innet-allreduce/harness/candidate \
        experiments/innet-allreduce/harness/runner_bin \
        "${tmp_harness}/"
  cp experiments/innet-allreduce/harness/synthesized/src/e7_hca_aware_warm_opt.rs \
     "${tmp_harness}/candidate/src/lib.rs"
  cargo run --release --manifest-path "${tmp_harness}/Cargo.toml" \
    --bin runner_bin -- --mode tier0 --hca-model --json \
    > "${TMP_WORK}/e7_hca_warm_tier0.json"
  python3 - "${TMP_WORK}/e7_hca_warm_tier0.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
assert r["passed"], f"e7_hca_aware_warm_opt failed Tier-0 under HCA model: {r}"
print(f"  synthesized e7_hca_aware_warm_opt (E'') PASS  primary={r['metrics']['primary_metric']:.4f}")
PY
}
run_step "E7 InNetAllReduce: sim + synth audit" check_e7_simulator

# 10. Results table aggregation & JSON integrity
check_results_aggregate() {
  python3 -m common.eval.aggregate --results-dir results \
    --md-out "${TMP_WORK}/summary.md" \
    --tex-out "${TMP_WORK}/summary.tex" \
    --csv-out "${TMP_WORK}/summary.csv" >/dev/null
  test -s "${TMP_WORK}/summary.md"
  test -s "${TMP_WORK}/summary.csv"
  echo "Regenerated summary.md ($(wc -l < "${TMP_WORK}/summary.md") lines) and summary.csv cleanly."
}
run_step "Results: aggregate.py regeneration" check_results_aggregate

echo ""
echo "========================================================================"
echo " Verification Summary"
echo "========================================================================"
printf "%-38s | %-6s | %s\n" "Check" "Status" "Detail"
echo "---------------------------------------+--------+-----------------------"
for row in "${SUMMARY_ROWS[@]}"; do
  echo "${row}"
done
echo "---------------------------------------+--------+-----------------------"
echo "Total: ${PASS_COUNT} PASS, ${FAIL_COUNT} FAIL, ${SKIP_COUNT} SKIP"
if [ ! -e /dev/fuse ]; then
  echo "Note: /dev/fuse not present — live FUSE mounts (E1 SpecFS, E6 OmegaBox) require Linux + /dev/fuse."
fi
echo "Note: E7 live 100 Gbps RDMA cluster benchmarks require libibverbs + ConnectX-5/RoCE v2 NICs."
echo "========================================================================"

[ "${FAIL_COUNT}" -eq 0 ]
