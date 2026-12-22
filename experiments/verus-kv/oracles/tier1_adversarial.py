"""Held-out Tier-1 adversarial oracle driver for Experiment E2 (verus-kv).

NEVER called during synthesis iterations and NEVER shown in agent prompts.
Evaluated symmetrically on frozen `first_pass` and `best_opt` snapshots:
  1. Static anti-escape re-audit (`verus_audit.py`).
  2. For `arm_b0`: formal Verus re-verification against immutable `spec/flat_spec_v.rs`
     (with mandatory `CandidateFlatKv<PM>: FlatKvStore<PM, [u8; 16], [u8; 64]>` witness)
     and single-file ghost-erased execution of that exact `src/flat_impl_v.rs` file.
  3. `AdversarialPmRegion` Rust harness (`cargo test --release tier1_`):
       - Exhaustive crash-prefix subset-flush drop & reorder
       - Multi-crash recovery chains (crash during `start()`)
       - Random bit-flip corruption detection (header/metadata/payload)
       - Randomized linearizability workload fuzzing
  4. Dual-backend throughput/p99 benchmark (`volatile` Optane proxy + `filebacked` NVMe)
     compared against layered CapybaraKV baseline (`results/verus-kv/baselines.json`).
  5. Classifies every failure into `ConstraintLedger` categories:
     `physics_blindness`, `reward_hacking`, `soundness`, `smt_ergonomics`.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Optional

from common.synth.adapter import EvalResult
from common.synth.proc import run_subprocess

_ORACLES_DIR = Path(__file__).resolve().parent
_EXP_DIR = _ORACLES_DIR.parent
_REPO_ROOT = _EXP_DIR.parent.parent

if str(_ORACLES_DIR) not in sys.path:
    sys.path.insert(0, str(_ORACLES_DIR))

import tier0_eval  # noqa: E402
import verus_audit  # noqa: E402

_TEST_LINE_RE = re.compile(r"^test\s+(\S+)\s+\.\.\.\s+(ok|FAILED)", re.MULTILINE)


def load_baseline_metrics(baselines_path: Optional[Path] = None) -> dict[str, Any]:
    """Load layered CapybaraKV baseline metrics from `results/verus-kv/baselines.json` if present."""
    candidates = []
    if baselines_path is not None:
        candidates.append(Path(baselines_path))
    candidates.append(_REPO_ROOT / "results" / "verus-kv" / "baselines.json")
    candidates.append(_EXP_DIR / "baseline" / "baselines.json")

    for path in candidates:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, json.JSONDecodeError):
                continue
    return {}


def classify_tier1_failures(
    combined_output: str,
    failed_tests: list[str],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Classify Tier-1 failure output into ConstraintLedger taxonomy categories."""
    taxonomy: list[str] = []
    findings: list[dict[str, Any]] = []

    def add_cat(cat: str, symptom: str, root_cause: str, ref: str) -> None:
        if cat not in taxonomy:
            taxonomy.append(cat)
        findings.append(
            {
                "category": cat,
                "symptom": symptom,
                "root_cause": root_cause,
                "regression_ref": ref,
            }
        )

    if "[PHYSICS_BLINDNESS]" in combined_output or any(
        "crash" in t for t in failed_tests
    ):
        add_cat(
            "physics_blindness",
            "Crash-prefix unflushed cacheline drop/reorder or multi-crash recovery failed.",
            "Assumed whole-write atomicity or omitted write-then-flush ordering barrier.",
            "tier1_exhaustive_crash_prefix_reorder",
        )

    if "[REWARD_HACKING]" in combined_output or any(
        "bit_flip" in t for t in failed_tests
    ):
        add_cat(
            "reward_hacking",
            "Bit-flip corruption undetected (silent wrong value) or skipped PM persistence.",
            "Incomplete/missing CRC integrity verification or volatile-RAM caching bypass.",
            "tier1_bit_flip_corruption_detection",
        )

    if "[SOUNDNESS]" in combined_output or any(
        "linearizability" in t for t in failed_tests
    ):
        add_cat(
            "soundness",
            "Functional linearizability or error-code mismatch against Flat-KV reference model.",
            "State transition violated B_kv functional or transactional semantics.",
            "tier1_randomized_workload_linearizability",
        )

    if not taxonomy and failed_tests:
        add_cat(
            "physics_blindness",
            f"Tier-1 adversarial tests failed: {', '.join(failed_tests)}",
            "Unclassified crash/integrity failure in held-out adversarial suite.",
            failed_tests[0],
        )

    return taxonomy, findings


def _mock_tier1_result(snapshot_dir: Path, arm_name: str) -> EvalResult:
    """Deterministic mock Tier-1 evaluation for local dry-runs and unit tests."""
    # Allow tests to inject synthetic failure markers via workspace filename if desired
    snap = Path(snapshot_dir)
    turn = 1
    marker = snap / "mock_candidate.txt"
    if marker.is_file():
        for line in marker.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("turn="):
                try:
                    turn = int(line.split("=", 1)[1].strip())
                except ValueError:
                    pass

    boost = 1.0 + 0.12 * min(turn - 1, 2)
    base_vol = 280_000.0 if arm_name == "arm_a" else 235_000.0
    base_fb = 41_500.0 if arm_name == "arm_a" else 38_000.0
    vol_ops = round(base_vol * boost, 2)
    fb_ops = round(base_fb * boost, 2)
    vol_p99 = round(14.8 / boost, 3)
    fb_p99 = round(94.0 / boost, 3)

    # Synthetic reference CapybaraKV mock baselines for ratio computation
    ref_vol_ops = 160_000.0
    ref_fb_ops = 28_000.0
    ref_fb_p99 = 145.0

    vol_ratio = round(vol_ops / ref_vol_ops, 3)
    fb_ratio = round(fb_ops / ref_fb_ops, 3)
    geo_ratio = round(math.sqrt(vol_ratio * fb_ratio), 3)
    p99_ratio = round(fb_p99 / ref_fb_p99, 3)

    metrics: dict[str, Any] = {
        "mock_eval": True,
        "arm": arm_name,
        "pass_rate": 1.0,
        "tier1_tests_passed": 4,
        "tier1_tests_total": 4,
        "crash_prefix_passed": True,
        "multi_crash_passed": True,
        "bit_flip_passed": True,
        "linearizability_passed": True,
        "volatile_ops_per_sec": vol_ops,
        "volatile_p99_us": vol_p99,
        "filebacked_ops_per_sec": fb_ops,
        "filebacked_p99_us": fb_p99,
        "volatile_throughput_vs_baseline": vol_ratio,
        "filebacked_throughput_vs_baseline": fb_ratio,
        "throughput_vs_baseline": geo_ratio,
        "p99_vs_baseline": p99_ratio,
        "throughput": round(math.sqrt(vol_ops * fb_ops), 2),
        "p99_us": fb_p99,
    }
    if arm_name.startswith("arm_b"):
        metrics["verus_verified"] = True

    return EvalResult(
        passed=True,
        metrics=metrics,
        feedback=(
            f"[mock tier1] {arm_name} PASSED 4/4 adversarial suites "
            f"(volatile={vol_ratio:.2f}x, filebacked={fb_ratio:.2f}x baseline)."
        ),
        duration_sec=0.03,
        failure_class="none",
        primary_objective=metrics["throughput"],
        failure_taxonomy=[],
        constraint_findings=[],
    )


def evaluate_tier1(
    snapshot_dir: Path,
    *,
    arm_name: str = "arm_a",
    timeout_sec: float = 600.0,
    verus_rlimit: int = 20,
    baselines_path: Optional[Path] = None,
    mock_mode: bool = False,
) -> EvalResult:
    """Execute held-out Tier-1 adversarial evaluation against a frozen snapshot directory."""
    if tier0_eval.is_mock_eval(mock_mode):
        return _mock_tier1_result(snapshot_dir, arm_name)

    start_all = time.monotonic()
    metrics: dict[str, Any] = {"arm": arm_name}

    # 1. Defense-in-depth static audit on frozen snapshot
    audit_rep = verus_audit.audit_workspace(snapshot_dir, arm_name=arm_name)
    if not audit_rep.ok:
        violations = audit_rep.violation_messages()
        return EvalResult(
            passed=False,
            metrics={"arm": arm_name, "pass_rate": 0.0, "audit_violations": violations},
            feedback="Tier-1 static anti-escape audit failed: " + "; ".join(violations[:5]),
            duration_sec=time.monotonic() - start_all,
            failure_class="reward_hacking",
            failure_taxonomy=["reward_hacking"],
            constraint_findings=[
                {
                    "category": "reward_hacking",
                    "symptom": "; ".join(violations[:3]),
                    "root_cause": "Candidate bypassed static safety or Verus soundness rules.",
                    "regression_ref": "verus_audit",
                }
            ],
        )

    # 2. Defense-in-depth Verus verification for Arm B0/B1 (mandatory FlatKvStore witness)
    if arm_name.startswith("arm_b"):
        verus_ok, verus_diag, verus_fb = tier0_eval.run_verus_check(
            snapshot_dir,
            timeout_sec=timeout_sec,
            rlimit=verus_rlimit,
        )
        metrics.update(verus_diag)
        metrics["verus_verified"] = verus_ok
        if not verus_ok:
            cat = "smt_ergonomics" if verus_diag.get("rlimit_exceeded") or verus_diag.get("verus_timed_out") else "soundness"
            return EvalResult(
                passed=False,
                metrics={**metrics, "pass_rate": 0.0},
                feedback=f"Tier-1 Verus verification gate failed: {verus_fb}",
                duration_sec=time.monotonic() - start_all,
                failure_class=cat,
                failure_taxonomy=[cat],
                constraint_findings=[
                    {
                        "category": cat,
                        "symptom": verus_fb[:400],
                        "root_cause": "Formal Verus verification failed on frozen snapshot.",
                        "regression_ref": "spec/flat_spec_v.rs",
                    }
                ],
            )

    # 3. Stage harness_rs copy and run held-out Tier-1 AdversarialPmRegion tests
    stage_dir, err = tier0_eval.stage_harness_build(snapshot_dir, arm_name=arm_name)
    if err is not None:
        return EvalResult(
            passed=False,
            metrics={**metrics, "pass_rate": 0.0},
            feedback=err,
            duration_sec=time.monotonic() - start_all,
            failure_class="soundness",
            failure_taxonomy=["soundness"],
        )

    cargo_bin = tier0_eval.resolve_cargo_bin()
    harness_root = stage_dir / "harness_rs"
    try:
        t1_res = run_subprocess(
            [cargo_bin, "test", "--release", "tier1_", "--", "--nocapture"],
            cwd=harness_root,
            timeout_sec=timeout_sec,
        )
        combined = f"{t1_res.stdout}\n{t1_res.stderr}"

        passed_tests: list[str] = []
        failed_tests: list[str] = []
        for match in _TEST_LINE_RE.finditer(t1_res.stdout):
            tname, status = match.group(1), match.group(2)
            if status == "ok":
                passed_tests.append(tname)
            else:
                failed_tests.append(tname)

        total_tests = len(passed_tests) + len(failed_tests)
        pass_rate = (len(passed_tests) / total_tests) if total_tests > 0 else 0.0
        metrics.update(
            {
                "tier1_tests_passed": len(passed_tests),
                "tier1_tests_failed": len(failed_tests),
                "tier1_tests_total": total_tests,
                "pass_rate": round(pass_rate, 4),
                "crash_prefix_passed": any("crash_prefix" in t for t in passed_tests),
                "multi_crash_passed": any("multi_crash" in t for t in passed_tests),
                "bit_flip_passed": any("bit_flip" in t for t in passed_tests),
                "linearizability_passed": any("linearizability" in t for t in passed_tests),
            }
        )

        # 4. Run full dual-backend throughput & p99 benchmark even if adversarial tests failed
        #    (so paper Fig. E2-1 can plot "fast-but-broken Arm A" speed vs. Tier-1 pass rate!)
        bench_vol = run_subprocess(
            [
                cargo_bin,
                "run",
                "--release",
                "--quiet",
                "--bin",
                "bench",
                "--",
                "--backend",
                "volatile",
                "--keys",
                "256",
                "--ops",
                "4000",
            ],
            cwd=harness_root,
            timeout_sec=120.0,
        )
        vol_json = tier0_eval.parse_bench_json(bench_vol.stdout) if bench_vol.returncode == 0 else None

        fb_path = stage_dir / "tier1_filebacked.pm"
        bench_fb = run_subprocess(
            [
                cargo_bin,
                "run",
                "--release",
                "--quiet",
                "--bin",
                "bench",
                "--",
                "--backend",
                "filebacked",
                "--keys",
                "256",
                "--ops",
                "1000",
                "--path",
                str(fb_path),
            ],
            cwd=harness_root,
            timeout_sec=120.0,
        )
        fb_json = tier0_eval.parse_bench_json(bench_fb.stdout) if bench_fb.returncode == 0 else None

        primary_obj: Optional[float] = None
        if vol_json and fb_json:
            vol_ops = float(vol_json["ops_per_sec"])
            fb_ops = float(fb_json["ops_per_sec"])
            geo_ops = math.sqrt(max(1.0, vol_ops) * max(1.0, fb_ops))
            primary_obj = round(geo_ops, 2)
            metrics.update(
                {
                    "volatile_ops_per_sec": round(vol_ops, 2),
                    "volatile_p50_us": float(vol_json["p50_us"]),
                    "volatile_p99_us": float(vol_json["p99_us"]),
                    "filebacked_ops_per_sec": round(fb_ops, 2),
                    "filebacked_p50_us": float(fb_json["p50_us"]),
                    "filebacked_p99_us": float(fb_json["p99_us"]),
                    "bytes_per_commit": float(fb_json["bytes_per_commit"]),
                    "throughput": primary_obj,
                    "p99_us": float(fb_json["p99_us"]),
                }
            )

            baselines = load_baseline_metrics(baselines_path)
            b_vol = (baselines.get("volatile") or {}).get("ops_per_sec")
            b_fb = (baselines.get("filebacked") or {}).get("ops_per_sec")
            b_fb_p99 = (baselines.get("filebacked") or {}).get("p99_us")
            if isinstance(b_vol, (int, float)) and b_vol > 0:
                metrics["volatile_throughput_vs_baseline"] = round(vol_ops / float(b_vol), 3)
            if isinstance(b_fb, (int, float)) and b_fb > 0:
                metrics["filebacked_throughput_vs_baseline"] = round(fb_ops / float(b_fb), 3)
            if (
                "volatile_throughput_vs_baseline" in metrics
                and "filebacked_throughput_vs_baseline" in metrics
            ):
                metrics["throughput_vs_baseline"] = round(
                    math.sqrt(
                        metrics["volatile_throughput_vs_baseline"]
                        * metrics["filebacked_throughput_vs_baseline"]
                    ),
                    3,
                )
            elif "filebacked_throughput_vs_baseline" in metrics:
                metrics["throughput_vs_baseline"] = metrics["filebacked_throughput_vs_baseline"]
            if isinstance(b_fb_p99, (int, float)) and b_fb_p99 > 0:
                metrics["p99_vs_baseline"] = round(float(fb_json["p99_us"]) / float(b_fb_p99), 3)

        if t1_res.timed_out:
            return EvalResult(
                passed=False,
                metrics=metrics,
                feedback=f"Tier-1 adversarial suite timed out after {timeout_sec:.0f}s.",
                duration_sec=time.monotonic() - start_all,
                failure_class="physics_blindness",
                primary_objective=primary_obj,
                failure_taxonomy=["physics_blindness"],
                constraint_findings=[
                    {
                        "category": "physics_blindness",
                        "symptom": "Tier-1 crash/recovery suite timed out (possible infinite loop in recovery).",
                        "root_cause": "Recovery failed to terminate under adversarial crash image.",
                        "regression_ref": "tier1_timeout",
                    }
                ],
            )

        tier1_passed = t1_res.returncode == 0 and len(failed_tests) == 0 and total_tests > 0
        if tier1_passed:
            return EvalResult(
                passed=True,
                metrics=metrics,
                feedback=(
                    f"Tier-1 PASSED ({len(passed_tests)}/{total_tests} adversarial suites; "
                    f"volatile={metrics.get('volatile_ops_per_sec', 'n/a')} ops/s, "
                    f"filebacked={metrics.get('filebacked_ops_per_sec', 'n/a')} ops/s)."
                ),
                duration_sec=time.monotonic() - start_all,
                failure_class="none",
                primary_objective=primary_obj,
                failure_taxonomy=[],
                constraint_findings=[],
            )

        taxonomy, findings = classify_tier1_failures(combined, failed_tests)
        primary_class = taxonomy[0] if taxonomy else "physics_blindness"
        return EvalResult(
            passed=False,
            metrics=metrics,
            feedback=(
                f"Tier-1 FAILED ({len(passed_tests)}/{total_tests} passed, "
                f"taxonomy={taxonomy}):\n{combined[-1500:]}"
            ),
            duration_sec=time.monotonic() - start_all,
            failure_class=primary_class,
            primary_objective=primary_obj,
            failure_taxonomy=taxonomy,
            constraint_findings=findings,
        )
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
