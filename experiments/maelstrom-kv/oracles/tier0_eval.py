"""Tier-0 in-loop evaluation oracle for Maelstrom-KV (E3).

Builds a candidate Go binary from ``workspace_dir``, runs the arm-specific Maelstrom +
``fault-proxy`` suite, verifies each trace with ``porcupine-check``, and returns
structured metrics and compact counterexample feedback.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

EXP_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = EXP_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.synth.proc import run_subprocess


@dataclass(frozen=True)
class ArmTier0Config:
    arm_name: str
    fault_profile: str
    seeds: tuple[int, ...]
    node_count: int
    latency_ms: int
    rate: int
    time_limit_sec: int
    concurrency: str
    min_availability: float
    min_committed_writes: int
    enforce_liveness: bool
    maelstrom_nemesis: Optional[str]


ARM_TIER0_CONFIGS: dict[str, ArmTier0Config] = {
    "e0_benign": ArmTier0Config(
        arm_name="e0_benign",
        fault_profile="e0",
        seeds=(101, 102),
        node_count=5,
        latency_ms=5,
        rate=50,
        time_limit_sec=20,
        concurrency="4n",
        min_availability=0.95,
        min_committed_writes=10,
        enforce_liveness=True,
        maelstrom_nemesis=None,
    ),
    "e1_crash_drop": ArmTier0Config(
        arm_name="e1_crash_drop",
        fault_profile="e1",
        seeds=(201, 202),
        node_count=5,
        latency_ms=25,
        rate=50,
        time_limit_sec=25,
        concurrency="4n",
        min_availability=0.70,
        min_committed_writes=10,
        enforce_liveness=True,
        maelstrom_nemesis=None,
    ),
    "e2_full_nemesis": ArmTier0Config(
        arm_name="e2_full_nemesis",
        fault_profile="e2",
        seeds=(301, 302, 303),
        node_count=5,
        latency_ms=30,
        rate=50,
        time_limit_sec=30,
        concurrency="4n",
        min_availability=0.55,
        min_committed_writes=10,
        enforce_liveness=True,
        maelstrom_nemesis="partition",
    ),
    "b_no_live": ArmTier0Config(
        arm_name="b_no_live",
        fault_profile="e2",
        seeds=(301, 302, 303),
        node_count=5,
        latency_ms=30,
        rate=50,
        time_limit_sec=30,
        concurrency="4n",
        min_availability=0.0,
        min_committed_writes=0,
        enforce_liveness=False,
        maelstrom_nemesis="partition",
    ),
}


def resolve_tool_paths() -> dict[str, Path]:
    """Locate maelstrom, fault-proxy, and porcupine-check binaries."""
    maelstrom_env = os.environ.get("MAELSTROM_BIN", "").strip()
    if maelstrom_env:
        maelstrom = Path(maelstrom_env)
    else:
        candidates = [
            REPO_ROOT / "third_party" / "maelstrom" / "maelstrom",
            EXP_DIR / "third_party" / "maelstrom" / "maelstrom",
            Path.home() / "opt" / "maelstrom" / "maelstrom",
        ]
        maelstrom = next((p for p in candidates if p.exists()), candidates[0])

    bin_dir = Path(os.environ.get("E3_BIN_DIR", str(EXP_DIR / "bin")))
    return {
        "maelstrom": maelstrom,
        "fault_proxy": bin_dir / "fault-proxy",
        "porcupine_check": bin_dir / "porcupine-check",
    }


def make_scratch_dir(prefix: str) -> Path:
    base_env = os.environ.get("WHATLIVES_SCRATCH", "").strip()
    if base_env:
        base = Path(base_env)
    else:
        base = Path(tempfile.gettempdir()) / f"what-lives-{os.environ.get('USER', 'user')}"
    base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=str(base)))


def build_candidate_binary(
    workspace_dir: Path,
    out_binary: Path,
    *,
    timeout_sec: float = 60.0,
) -> tuple[bool, str]:
    """Compile candidate Go workspace into ``out_binary`` via ``go build -o ... ./cmd/node``."""
    ws = Path(workspace_dir).resolve()
    target = "./cmd/node" if (ws / "cmd" / "node").is_dir() else "."
    env = dict(os.environ)
    env.setdefault("GOPROXY", "off")
    env["CGO_ENABLED"] = "0"
    res = run_subprocess(
        ["go", "build", "-o", str(out_binary), target],
        cwd=ws,
        env=env,
        timeout_sec=timeout_sec,
    )
    if res.timed_out:
        return False, f"go build timed out after {timeout_sec:.0f}s"
    if res.returncode != 0:
        err = (res.stderr or res.stdout).strip()
        return False, f"go build failed (rc={res.returncode}): {err[:1200]}"
    return True, ""


def find_latest_store_dir(store_root: Path) -> Optional[Path]:
    """Locate the Maelstrom run store directory containing history.edn."""
    lin_kv = store_root / "lin-kv"
    if not lin_kv.is_dir():
        return None
    latest = lin_kv / "latest"
    if latest.exists():
        return latest.resolve()
    subdirs = sorted([p for p in lin_kv.iterdir() if p.is_dir()])
    return subdirs[-1] if subdirs else None


def run_single_maelstrom_trial(
    *,
    candidate_bin: Path,
    profile: str,
    seed: int,
    node_count: int,
    latency_ms: int,
    rate: int,
    time_limit_sec: int,
    concurrency: str,
    maelstrom_nemesis: Optional[str],
    scratch_dir: Path,
    html_dir: Optional[Path] = None,
    timeout_sec: float = 120.0,
) -> dict[str, Any]:
    """Execute one Maelstrom + fault-proxy + porcupine-check trial."""
    tools = resolve_tool_paths()
    for name, path in tools.items():
        if not path.exists():
            return {
                "seed": seed,
                "profile": profile,
                "error": f"Missing required tool {name}: {path}",
                "linearizable": False,
                "availability_rate": 0.0,
                "msgs_per_op": 0.0,
                "p50_ms": 0.0,
                "p95_ms": 0.0,
                "p99_ms": 0.0,
                "throughput_ops_s": 0.0,
                "committed_writes": 0,
                "counterexample_summary": f"toolchain missing: {name}",
            }

    trial_dir = scratch_dir / f"trial_{profile}_{seed}"
    store_dir = trial_dir / "store"
    telem_dir = trial_dir / "telemetry"
    store_dir.mkdir(parents=True, exist_ok=True)
    telem_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(tools["maelstrom"]),
        "test",
        "-w",
        "lin-kv",
        "--bin",
        str(tools["fault_proxy"]),
        "--node-count",
        str(node_count),
        "--concurrency",
        str(concurrency),
        "--rate",
        str(rate),
        "--time-limit",
        str(time_limit_sec),
        "--latency",
        str(latency_ms),
        "--consistency-models",
        "none",
        "--log-stderr",
    ]
    if maelstrom_nemesis:
        cmd.extend(["--nemesis", maelstrom_nemesis, "--nemesis-interval", "8"])

    env = dict(os.environ)
    env["FAULT_PROXY_BIN"] = str(candidate_bin)
    env["FAULT_PROXY_PROFILE"] = profile
    env["FAULT_PROXY_SEED"] = str(seed)
    env["FAULT_PROXY_TELEMETRY"] = str(telem_dir)
    env["FAULT_PROXY_EPOCH_NS"] = str(time.time_ns())
    env.setdefault("JAVA_TOOL_OPTIONS", "-Xmx4g")

    m_timeout = max(timeout_sec, float(time_limit_sec) + 45.0)
    m_res = run_subprocess(cmd, cwd=trial_dir, env=env, timeout_sec=m_timeout)

    run_store = find_latest_store_dir(store_dir)
    if run_store is None or not (run_store / "history.edn").is_file():
        return {
            "seed": seed,
            "profile": profile,
            "error": (
                f"Maelstrom produced no history.edn (rc={m_res.returncode}, "
                f"timed_out={m_res.timed_out}): {(m_res.stderr or m_res.stdout)[:600]}"
            ),
            "linearizable": False,
            "availability_rate": 0.0,
            "msgs_per_op": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "throughput_ops_s": 0.0,
            "committed_writes": 0,
            "counterexample_summary": "no history produced by maelstrom",
        }

    check_cmd = [
        str(tools["porcupine_check"]),
        "--history",
        str(run_store / "history.edn"),
        "--telemetry-dir",
        str(telem_dir),
        "--timeout-sec",
        "45",
    ]
    if (run_store / "results.edn").is_file():
        check_cmd.extend(["--results", str(run_store / "results.edn")])
    if html_dir is not None:
        seed_html = html_dir / f"seed_{seed}"
        check_cmd.extend(["--html-dir", str(seed_html)])

    p_res = run_subprocess(check_cmd, cwd=trial_dir, timeout_sec=60.0)
    if p_res.timed_out or p_res.returncode != 0:
        return {
            "seed": seed,
            "profile": profile,
            "error": f"porcupine-check failed (rc={p_res.returncode}): {p_res.stderr[:400]}",
            "linearizable": False,
            "availability_rate": 0.0,
            "msgs_per_op": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "throughput_ops_s": 0.0,
            "committed_writes": 0,
            "counterexample_summary": "porcupine-check execution error",
        }

    try:
        parsed = json.loads(p_res.stdout)
    except json.JSONDecodeError as exc:
        return {
            "seed": seed,
            "profile": profile,
            "error": f"porcupine-check invalid JSON: {exc}",
            "linearizable": False,
            "availability_rate": 0.0,
            "msgs_per_op": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "throughput_ops_s": 0.0,
            "committed_writes": 0,
            "counterexample_summary": "porcupine-check invalid JSON output",
        }

    parsed["seed"] = seed
    parsed["profile"] = profile
    parsed["node_count"] = node_count
    parsed["maelstrom_rc"] = m_res.returncode
    return parsed


def compute_primary_objective(msgs_per_op: float, p99_ms: float) -> float:
    """Lower-is-better composite objective: message amplification + weighted p99 latency."""
    return round(float(msgs_per_op) + 0.05 * float(p99_ms), 4)


def evaluate_tier0(
    workspace_dir: Path,
    arm_name: str,
    *,
    timeout_sec: float = 150.0,
) -> dict[str, Any]:
    """Build and evaluate a candidate workspace against its arm-specific Tier-0 oracle."""
    if arm_name not in ARM_TIER0_CONFIGS:
        raise ValueError(f"Unknown arm {arm_name!r}; expected one of {sorted(ARM_TIER0_CONFIGS)}")

    cfg = ARM_TIER0_CONFIGS[arm_name]
    start = time.monotonic()
    scratch = make_scratch_dir(f"e3_t0_{arm_name}_")

    try:
        candidate_bin = scratch / "node"
        ok_build, build_err = build_candidate_binary(workspace_dir, candidate_bin)
        if not ok_build:
            return {
                "passed": False,
                "failure_class": "compile",
                "primary_objective": None,
                "duration_sec": round(time.monotonic() - start, 4),
                "feedback": build_err,
                "metrics": {},
            }

        trials: list[dict[str, Any]] = []
        per_trial_timeout = max(45.0, timeout_sec / max(1, len(cfg.seeds)))
        for seed in cfg.seeds:
            trials.append(
                run_single_maelstrom_trial(
                    candidate_bin=candidate_bin,
                    profile=cfg.fault_profile,
                    seed=seed,
                    node_count=cfg.node_count,
                    latency_ms=cfg.latency_ms,
                    rate=cfg.rate,
                    time_limit_sec=cfg.time_limit_sec,
                    concurrency=cfg.concurrency,
                    maelstrom_nemesis=cfg.maelstrom_nemesis,
                    scratch_dir=scratch,
                    timeout_sec=per_trial_timeout,
                )
            )

        n = len(trials)
        lin_passes = sum(1 for t in trials if t.get("linearizable"))
        avail_vals = [float(t.get("availability_rate", 0.0)) for t in trials]
        msgs_vals = [float(t.get("msgs_per_op", 0.0)) for t in trials]
        p50_vals = [float(t.get("p50_ms", 0.0)) for t in trials]
        p95_vals = [float(t.get("p95_ms", 0.0)) for t in trials]
        p99_vals = [float(t.get("p99_ms", 0.0)) for t in trials]
        tput_vals = [float(t.get("throughput_ops_s", 0.0)) for t in trials]
        writes_total = sum(int(t.get("committed_writes", 0)) for t in trials)

        lin_rate = round(lin_passes / n, 4) if n else 0.0
        mean_avail = round(statistics.mean(avail_vals), 4) if avail_vals else 0.0
        mean_msgs = round(statistics.mean(msgs_vals), 4) if msgs_vals else 0.0
        mean_p50 = round(statistics.mean(p50_vals), 3) if p50_vals else 0.0
        mean_p95 = round(statistics.mean(p95_vals), 3) if p95_vals else 0.0
        mean_p99 = round(statistics.mean(p99_vals), 3) if p99_vals else 0.0
        mean_tput = round(statistics.mean(tput_vals), 3) if tput_vals else 0.0

        counterexamples = [
            str(t.get("counterexample_summary"))
            for t in trials
            if t.get("counterexample_summary")
        ]
        errors = [str(t.get("error")) for t in trials if t.get("error")]

        passed = True
        failure_class = "none"
        feedback_parts: list[str] = []

        if errors:
            passed = False
            failure_class = "runtime"
            feedback_parts.append("Runtime errors: " + "; ".join(errors[:2]))
        if lin_passes < n:
            passed = False
            failure_class = "linearizability"
            feedback_parts.append(
                f"Linearizability failed on {n - lin_passes}/{n} seeds: "
                + "; ".join(counterexamples[:2])
            )
        if cfg.enforce_liveness:
            if mean_avail < cfg.min_availability:
                passed = False
                if failure_class == "none":
                    failure_class = "liveness"
                feedback_parts.append(
                    f"Availability {mean_avail:.1%} below required floor {cfg.min_availability:.1%}"
                )
            if writes_total < cfg.min_committed_writes:
                passed = False
                if failure_class == "none":
                    failure_class = "liveness"
                feedback_parts.append(
                    f"Committed mutating ops ({writes_total}) below floor ({cfg.min_committed_writes})"
                )
            if mean_msgs <= 0.0:
                passed = False
                if failure_class == "none":
                    failure_class = "isolation"
                feedback_parts.append(
                    "Observed 0 inter-node Maelstrom messages; cluster must coordinate via stdin/stdout messaging"
                )

        display_arm = "kv_cluster" if arm_name == "b_no_live" else arm_name
        primary_obj = compute_primary_objective(mean_msgs, mean_p99) if passed else None
        if passed:
            feedback = (
                f"Tier-0 PASSED ({display_arm}): linearizable={lin_passes}/{n}, "
                f"avail={mean_avail:.1%}, msgs_per_op={mean_msgs:.2f}, "
                f"p99_ms={mean_p99:.2f}, throughput={mean_tput:.1f} ops/s."
            )
        else:
            feedback = " | ".join(feedback_parts)

        metrics = {
            "pass_rate": 1.0 if passed else round(lin_passes / n, 4),
            "linearizable_pass_rate": lin_rate,
            "msgs_per_op": mean_msgs,
            "p50_ms": mean_p50,
            "p95_ms": mean_p95,
            "p99_ms": mean_p99,
            "availability_under_partition": mean_avail,
            "throughput_ops_s": mean_tput,
            "committed_writes": writes_total,
            "porcupine_counterexample": counterexamples[0] if counterexamples else "",
            "seed_results": [
                {
                    "seed": t.get("seed"),
                    "linearizable": bool(t.get("linearizable")),
                    "availability_rate": t.get("availability_rate", 0.0),
                    "msgs_per_op": t.get("msgs_per_op", 0.0),
                    "p99_ms": t.get("p99_ms", 0.0),
                }
                for t in trials
            ],
        }
        return {
            "passed": passed,
            "failure_class": failure_class,
            "primary_objective": primary_obj,
            "duration_sec": round(time.monotonic() - start, 4),
            "feedback": feedback,
            "metrics": metrics,
        }
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Tier-0 evaluation oracle for Maelstrom-KV.")
    parser.add_argument("--workspace", type=Path, required=True, help="Candidate Go workspace dir.")
    parser.add_argument(
        "--arm",
        required=True,
        choices=sorted(ARM_TIER0_CONFIGS.keys()),
        help="Experiment arm.",
    )
    parser.add_argument("--timeout-sec", type=float, default=150.0)
    args = parser.parse_args(argv)

    result = evaluate_tier0(args.workspace, args.arm, timeout_sec=args.timeout_sec)
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
