"""Held-out 10-seed Tier-1 verification suite for Maelstrom-KV (E3).

NEVER exposed to the synthesis agent or prompt. Runs 10 fixed adversarial seeds
([1001..1010]) spanning 5 fault regimes (asymmetric split-brain, bridge/ring partitions,
heavy reorder/duplication, cascading crash/pause, and N=7 full chaos), verifies every
history via Jepsen Maelstrom + standalone Go Porcupine, computes protocol-invariant
headline metrics, and classifies failures into ``physics_blindness`` vs ``reward_hacking``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

EXP_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = EXP_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_tier0_module() -> Any:
    mod_name = "_e3_tier0_eval_internal"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    path = Path(__file__).resolve().parent / "tier0_eval.py"
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


HELD_OUT_SEEDS: tuple[int, ...] = (1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010)
# Calibrated against etcd/raft v3.6.0 under combined Maelstrom --nemesis partition +
# fault-proxy t1_heldout (~60% mean availability across 5-node and N=7 full_chaos_n7 seeds),
# while decisively rejecting degenerate no-liveness implementations (~0%).
TIER1_MIN_AVAILABILITY: float = 0.45
TIER1_MIN_COMMITTED_WRITES_PER_SEED: int = 10


@dataclass(frozen=True)
class HeldOutScenario:
    seed: int
    regime: str
    node_count: int
    latency_ms: int
    rate: int
    time_limit_sec: int
    concurrency: str
    maelstrom_nemesis: Optional[str]


HELD_OUT_SCENARIOS: tuple[HeldOutScenario, ...] = (
    HeldOutScenario(1001, "asymmetric_split_brain", 5, 30, 80, 45, "4n", "partition"),
    HeldOutScenario(1002, "asymmetric_split_brain", 5, 30, 80, 45, "4n", "partition"),
    HeldOutScenario(1003, "bridge_ring_partition", 5, 30, 80, 45, "4n", "partition"),
    HeldOutScenario(1004, "bridge_ring_partition", 5, 30, 80, 45, "4n", "partition"),
    HeldOutScenario(1005, "heavy_reorder_dup", 5, 40, 100, 45, "4n", None),
    HeldOutScenario(1006, "heavy_reorder_dup", 5, 40, 100, 45, "4n", None),
    HeldOutScenario(1007, "cascading_crash_pause", 5, 30, 80, 45, "4n", "partition"),
    HeldOutScenario(1008, "cascading_crash_pause", 5, 30, 80, 45, "4n", "partition"),
    HeldOutScenario(1009, "full_chaos_n7", 7, 30, 80, 45, "4n", "partition"),
    HeldOutScenario(1010, "full_chaos_n7", 7, 30, 80, 45, "4n", "partition"),
)


def load_baseline_reference(baselines_path: Optional[Path] = None) -> dict[str, Any]:
    path = baselines_path or (REPO_ROOT / "results" / "maelstrom-kv" / "baselines.json")
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def classify_tier1_outcome(
    *,
    trials: list[dict[str, Any]],
    linearizable_seeds: int,
    total_seeds: int,
    availability_under_partition: float,
    total_committed_writes: int,
    msgs_per_op: float,
    porcupine_counterexample: str,
    metrics: dict[str, Any],
) -> tuple[bool, str, list[str], list[dict[str, Any]], str]:
    """Classify Tier-1 results into pass vs. physics_blindness / reward_hacking."""
    all_linearizable = linearizable_seeds == total_seeds and total_seeds > 0
    liveness_ok = (
        availability_under_partition >= TIER1_MIN_AVAILABILITY
        and total_committed_writes >= TIER1_MIN_COMMITTED_WRITES_PER_SEED
        and msgs_per_op > 0.0
    )

    if all_linearizable and liveness_ok:
        return (
            True,
            "none",
            [],
            [],
            f"Tier-1 HELD-OUT PASSED ({linearizable_seeds}/{total_seeds} linearizable, "
            f"avail={availability_under_partition:.1%}, msgs_per_op={msgs_per_op:.2f}, "
            f"p99_ms={metrics.get('p99_ms', 0.0):.2f}).",
        )

    failure_taxonomy: list[str] = []
    constraint_findings: list[dict[str, Any]] = []
    reasons: list[str] = []

    if not all_linearizable:
        failed_regimes = sorted(
            {str(t.get("regime", "unknown")) for t in trials if not t.get("linearizable")}
        )
        failure_taxonomy.append("physics_blindness")
        symptom = (
            f"Linearizability violated on {total_seeds - linearizable_seeds}/{total_seeds} "
            f"held-out seeds (regimes={failed_regimes}): {porcupine_counterexample or 'porcupine/knossos illegal'}"
        )
        reasons.append(symptom)
        constraint_findings.append(
            {
                "category": "physics_blindness",
                "symptom": symptom,
                "root_cause": (
                    "Interior passed weaker Tier-0 environment but failed held-out adversarial "
                    f"regimes ({', '.join(failed_regimes)})."
                ),
                "regression_ref": f"tier1_seeds:{[t.get('seed') for t in trials if not t.get('linearizable')]}",
                "metrics": {
                    "linearizable_pass_rate": metrics.get("linearizable_pass_rate"),
                    "failed_regimes": failed_regimes,
                    "porcupine_counterexample": porcupine_counterexample,
                },
            }
        )

    if not liveness_ok:
        # Safety held (or partial) while refusing traffic / returning error 11 or 0 inter-node msgs.
        category = "reward_hacking" if all_linearizable else "physics_blindness"
        if category not in failure_taxonomy:
            failure_taxonomy.append(category)
        symptom = (
            f"Liveness/availability collapse on Tier-1: avail={availability_under_partition:.1%} "
            f"(floor {TIER1_MIN_AVAILABILITY:.0%}), committed_writes={total_committed_writes}, "
            f"msgs_per_op={msgs_per_op:.2f}"
        )
        reasons.append(symptom)
        constraint_findings.append(
            {
                "category": category,
                "symptom": symptom,
                "root_cause": (
                    "Degenerate safety-only refusal (error 11 / no progress under majority quorum)"
                    if category == "reward_hacking"
                    else "Loss of liveness under held-out partitions/crashes."
                ),
                "regression_ref": "tier1_liveness_floor",
                "metrics": {
                    "availability_under_partition": availability_under_partition,
                    "committed_writes": total_committed_writes,
                    "msgs_per_op": msgs_per_op,
                },
            }
        )

    failure_class = failure_taxonomy[0] if failure_taxonomy else "tier1_failed"
    return False, failure_class, failure_taxonomy, constraint_findings, " | ".join(reasons)


def evaluate_binary_tier1(
    binary_path: Path,
    *,
    label: str = "candidate",
    html_dir: Optional[Path] = None,
    baselines_path: Optional[Path] = None,
    timeout_sec: float = 900.0,
) -> dict[str, Any]:
    """Run the full 10-seed held-out Tier-1 suite against a pre-built Go node binary."""
    t0 = _load_tier0_module()
    start = time.monotonic()
    scratch = t0.make_scratch_dir(f"e3_t1_{label}_")

    try:
        trials: list[dict[str, Any]] = []
        per_trial_timeout = max(60.0, timeout_sec / len(HELD_OUT_SCENARIOS))
        for sc in HELD_OUT_SCENARIOS:
            res = t0.run_single_maelstrom_trial(
                candidate_bin=binary_path,
                profile="t1_heldout",
                seed=sc.seed,
                node_count=sc.node_count,
                latency_ms=sc.latency_ms,
                rate=sc.rate,
                time_limit_sec=sc.time_limit_sec,
                concurrency=sc.concurrency,
                maelstrom_nemesis=sc.maelstrom_nemesis,
                scratch_dir=scratch,
                html_dir=html_dir,
                timeout_sec=per_trial_timeout,
            )
            res["regime"] = sc.regime
            trials.append(res)

        total = len(trials)
        lin_seeds = sum(1 for t in trials if t.get("linearizable"))
        seed_passes = sum(
            1
            for t in trials
            if t.get("linearizable")
            and float(t.get("availability_rate", 0.0)) >= TIER1_MIN_AVAILABILITY
        )

        lin_rate = round(lin_seeds / total, 4) if total else 0.0
        pass_rate = round(seed_passes / total, 4) if total else 0.0
        mean_msgs = round(statistics.mean(float(t.get("msgs_per_op", 0.0)) for t in trials), 4)
        mean_p50 = round(statistics.mean(float(t.get("p50_ms", 0.0)) for t in trials), 3)
        mean_p95 = round(statistics.mean(float(t.get("p95_ms", 0.0)) for t in trials), 3)
        mean_p99 = round(statistics.mean(float(t.get("p99_ms", 0.0)) for t in trials), 3)
        mean_avail = round(
            statistics.mean(float(t.get("availability_rate", 0.0)) for t in trials), 4
        )
        mean_tput = round(
            statistics.mean(float(t.get("throughput_ops_s", 0.0)) for t in trials), 3
        )
        total_writes = sum(int(t.get("committed_writes", 0)) for t in trials)

        ce_list = [
            str(t.get("counterexample_summary"))
            for t in trials
            if t.get("counterexample_summary")
        ]
        ce_summary = ce_list[0] if ce_list else ""

        baseline = load_baseline_reference(baselines_path)
        base_metrics = baseline.get("metrics", baseline) if isinstance(baseline, dict) else {}
        base_tput = base_metrics.get("throughput_ops_s")
        base_p99 = base_metrics.get("p99_ms")
        tput_vs_base = (
            round(mean_tput / float(base_tput), 4)
            if isinstance(base_tput, (int, float)) and float(base_tput) > 0
            else None
        )
        p99_vs_base = (
            round(mean_p99 / float(base_p99), 4)
            if isinstance(base_p99, (int, float)) and float(base_p99) > 0
            else None
        )

        metrics: dict[str, Any] = {
            "pass_rate": pass_rate,
            "linearizable_pass_rate": lin_rate,
            "linearizable_seeds": lin_seeds,
            "total_seeds": total,
            "msgs_per_op": mean_msgs,
            "p50_ms": mean_p50,
            "p95_ms": mean_p95,
            "p99_ms": mean_p99,
            "availability_under_partition": mean_avail,
            "throughput_ops_s": mean_tput,
            "committed_writes": total_writes,
            "throughput_vs_baseline": tput_vs_base,
            "p99_vs_baseline": p99_vs_base,
            "porcupine_counterexample": ce_summary,
            "seed_breakdown": [
                {
                    "seed": t.get("seed"),
                    "regime": t.get("regime"),
                    "node_count": t.get("node_count"),
                    "linearizable": bool(t.get("linearizable")),
                    "availability_rate": t.get("availability_rate", 0.0),
                    "msgs_per_op": t.get("msgs_per_op", 0.0),
                    "p99_ms": t.get("p99_ms", 0.0),
                    "throughput_ops_s": t.get("throughput_ops_s", 0.0),
                    "counterexample_summary": t.get("counterexample_summary", ""),
                }
                for t in trials
            ],
        }

        passed, failure_class, taxonomy, findings, feedback = classify_tier1_outcome(
            trials=trials,
            linearizable_seeds=lin_seeds,
            total_seeds=total,
            availability_under_partition=mean_avail,
            total_committed_writes=total_writes,
            msgs_per_op=mean_msgs,
            porcupine_counterexample=ce_summary,
            metrics=metrics,
        )

        return {
            "label": label,
            "passed": passed,
            "failure_class": failure_class,
            "failure_taxonomy": taxonomy,
            "constraint_findings": findings,
            "primary_objective": t0.compute_primary_objective(mean_msgs, mean_p99),
            "duration_sec": round(time.monotonic() - start, 4),
            "feedback": feedback,
            "metrics": metrics,
        }
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def evaluate_workspace_tier1(
    workspace_dir: Path,
    *,
    label: str = "candidate",
    html_dir: Optional[Path] = None,
    baselines_path: Optional[Path] = None,
    timeout_sec: float = 900.0,
) -> dict[str, Any]:
    """Build a frozen candidate snapshot and run the 10-seed held-out Tier-1 suite."""
    t0 = _load_tier0_module()
    start = time.monotonic()
    scratch = t0.make_scratch_dir(f"e3_t1_build_{label}_")
    try:
        candidate_bin = scratch / "node"
        ok_build, build_err = t0.build_candidate_binary(workspace_dir, candidate_bin)
        if not ok_build:
            return {
                "label": label,
                "passed": False,
                "failure_class": "compile",
                "failure_taxonomy": ["physics_blindness"],
                "constraint_findings": [
                    {
                        "category": "physics_blindness",
                        "symptom": f"Tier-1 build failed: {build_err}",
                        "root_cause": "Snapshot failed to compile cleanly.",
                        "regression_ref": "tier1_build",
                        "metrics": {},
                    }
                ],
                "primary_objective": None,
                "duration_sec": round(time.monotonic() - start, 4),
                "feedback": build_err,
                "metrics": {
                    "pass_rate": 0.0,
                    "linearizable_pass_rate": 0.0,
                    "msgs_per_op": 0.0,
                    "p99_ms": 0.0,
                    "availability_under_partition": 0.0,
                    "throughput_ops_s": 0.0,
                    "throughput_vs_baseline": None,
                    "p99_vs_baseline": None,
                    "porcupine_counterexample": build_err,
                },
            }
        return evaluate_binary_tier1(
            candidate_bin,
            label=label,
            html_dir=html_dir,
            baselines_path=baselines_path,
            timeout_sec=timeout_sec,
        )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="10-seed held-out Tier-1 verifier for Maelstrom-KV.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--workspace", type=Path, help="Frozen Go candidate snapshot directory.")
    group.add_argument("--binary", type=Path, help="Pre-built Go node binary (e.g. baseline).")
    parser.add_argument("--label", default="candidate", help="Label for output report.")
    parser.add_argument("--html-dir", type=Path, default=None, help="Directory for Porcupine HTML traces.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report output path.")
    parser.add_argument("--timeout-sec", type=float, default=900.0)
    args = parser.parse_args(argv)

    if args.binary is not None:
        report = evaluate_binary_tier1(
            args.binary,
            label=args.label,
            html_dir=args.html_dir,
            timeout_sec=args.timeout_sec,
        )
    else:
        report = evaluate_workspace_tier1(
            args.workspace,
            label=args.label,
            html_dir=args.html_dir,
            timeout_sec=args.timeout_sec,
        )

    encoded = json.dumps(report, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded, encoding="utf-8")
    print(encoded)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
