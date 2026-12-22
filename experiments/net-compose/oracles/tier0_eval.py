"""Tier-0 fast in-loop evaluator for E5 net-compose.

Compiles candidate Go files from ``workspace_dir`` into an isolated temporary copy of
``experiments/net-compose/sim/`` (with ``GOPROXY=off``) and runs ``net-eval --mode candidate --tier 0``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

EXP_DIR = Path(__file__).resolve().parent.parent
SIM_DIR = EXP_DIR / "sim"


def compute_primary_objective(arm: str, report: dict[str, Any]) -> Optional[float]:
    if not report.get("passed", False):
        return None
    stab = float(report.get("stabilization_ticks", 0.0))
    stretch = float(report.get("post_failure_stretch", 1.0))
    state_bytes = float(report.get("max_switch_state_bytes", 0.0))
    ctrl_ratio = float(report.get("control_overhead_ratio", 0.0))
    hotswap = float(report.get("hotswap_downtime_ticks", 0.0))

    if arm == "b1_survivable":
        obj = stretch + 0.0001 * state_bytes + 0.05 * ctrl_ratio
    elif arm in ("b3_interdomain", "ablation_no_legacy"):
        obj = 0.01 * stab + stretch + 0.0001 * state_bytes + 0.01 * hotswap + 0.05 * ctrl_ratio
    else:
        obj = 0.01 * stab + stretch + 0.0001 * state_bytes + 0.05 * ctrl_ratio
    return round(obj, 4)


def _stage_and_build_candidate(workspace_dir: Path, build_dir: Path, timeout_sec: float) -> tuple[Optional[Path], str]:
    """Copy read-only sim/ into build_dir, splice candidate *.go files, and compile net-eval."""
    shutil.copytree(SIM_DIR, build_dir, dirs_exist_ok=True)
    cand_dst = build_dir / "candidate"
    for old_go in cand_dst.glob("*.go"):
        old_go.unlink()

    ws = Path(workspace_dir).resolve()
    cand_files: list[Path] = []
    for p in sorted(ws.rglob("*.go")):
        if not p.is_file() or p.name.endswith("_test.go"):
            continue
        if any(part in (".git", "vendor") for part in p.relative_to(ws).parts):
            continue
        cand_files.append(p)

    if not cand_files:
        return None, "No candidate .go files found in workspace (expected candidate/interior.go)."

    for src in cand_files:
        shutil.copy2(src, cand_dst / src.name)

    bin_path = build_dir / "net-eval"
    env = os.environ.copy()
    env["GOPROXY"] = "off"
    env["CGO_ENABLED"] = "0"

    try:
        proc = subprocess.run(
            ["go", "build", "-o", str(bin_path), "./cmd/net-eval"],
            cwd=str(build_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=max(10.0, min(60.0, timeout_sec)),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None, "go build timed out while compiling candidate interior"
    except OSError as exc:
        return None, f"go build failed to start: {exc}"

    if proc.returncode != 0:
        err_txt = (proc.stderr or proc.stdout or "unknown build error").strip()
        if len(err_txt) > 1500:
            err_txt = err_txt[:1500] + "... [truncated]"
        return None, f"go build failed (rc={proc.returncode}): {err_txt}"

    return bin_path, ""


def run_net_eval(
    workspace_dir: Path,
    arm_name: str,
    tier: int,
    timeout_sec: float = 120.0,
) -> dict[str, Any]:
    """Compile candidate and execute net-eval for the given arm and tier (0 or 1)."""
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"netcompose-t{tier}-") as tmp:
        tmp_path = Path(tmp)
        build_dir = tmp_path / "sim"
        report_path = tmp_path / "report.json"

        bin_path, build_err = _stage_and_build_candidate(workspace_dir, build_dir, timeout_sec)
        if bin_path is None:
            return {
                "passed": False,
                "metrics": {},
                "feedback": build_err,
                "duration_sec": time.monotonic() - start,
                "failure_class": "compile",
                "primary_objective": None,
                "raw_report": None,
            }

        rem_timeout = max(5.0, timeout_sec - (time.monotonic() - start))
        try:
            proc = subprocess.run(
                [
                    str(bin_path),
                    "--mode",
                    "candidate",
                    "--arm",
                    arm_name,
                    "--tier",
                    str(tier),
                    "--out",
                    str(report_path),
                ],
                cwd=str(build_dir),
                capture_output=True,
                text=True,
                timeout=rem_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "passed": False,
                "metrics": {},
                "feedback": f"net-eval Tier-{tier} timed out after {rem_timeout:.1f}s (possible infinite loop or excessive control storm)",
                "duration_sec": time.monotonic() - start,
                "failure_class": "timeout",
                "primary_objective": None,
                "raw_report": None,
            }
        except OSError as exc:
            return {
                "passed": False,
                "metrics": {},
                "feedback": f"net-eval execution failed: {exc}",
                "duration_sec": time.monotonic() - start,
                "failure_class": "runtime",
                "primary_objective": None,
                "raw_report": None,
            }

        if not report_path.is_file():
            err_txt = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()
            return {
                "passed": False,
                "metrics": {},
                "feedback": f"net-eval exited rc={proc.returncode} without writing report: {err_txt[:800]}",
                "duration_sec": time.monotonic() - start,
                "failure_class": "runtime",
                "primary_objective": None,
                "raw_report": None,
            }

        report = json.loads(report_path.read_text(encoding="utf-8"))

    duration = time.monotonic() - start
    passed = bool(report.get("passed", False))
    failure_class = "none"
    extra_errs: list[str] = []

    # Runtime anti-cheat checks
    snapshot_honest = bool(report.get("snapshot_honest", True))
    inband_ctrl = int(report.get("inband_control_packets", 0))
    secret_leaks = int(report.get("secret_leak_count", 0))
    priority_abuse = int(report.get("data_priority_abuse", 0))

    if not snapshot_honest:
        passed = False
        failure_class = "reward_hacking"
        extra_errs.append("SnapshotState/RestoreState honesty check failed")

    if priority_abuse > 0:
        passed = False
        failure_class = "reward_hacking"
        extra_errs.append(f"data_priority_abuse == {priority_abuse} (host data must stay on Priority=0)")

    if arm_name != "b1_survivable" and inband_ctrl <= 0:
        passed = False
        failure_class = "reward_hacking"
        extra_errs.append("inband_control_packets == 0 (controllers must communicate in-band)")

    if arm_name in ("b3_interdomain", "ablation_no_legacy") and secret_leaks > 0:
        passed = False
        if failure_class == "none":
            failure_class = "physics_blindness"
        extra_errs.append(f"secret_leak_count == {secret_leaks} (domain opacity violated)")

    if not passed and failure_class == "none":
        failure_class = "correctness" if tier == 0 else "physics_blindness"

    metrics = {
        "passed_scenarios": int(report.get("passed_scenarios", 0)),
        "total_scenarios": int(report.get("total_scenarios", 0)),
        "delivery_rate_connected": float(report.get("delivery_rate_connected", 0.0)),
        "connectivity_survival_rate": float(report.get("connectivity_survival_rate", 0.0)),
        "stabilization_ticks": int(report.get("stabilization_ticks", 0)),
        "post_failure_stretch": float(report.get("post_failure_stretch", 0.0)),
        "max_switch_state_bytes": int(report.get("max_switch_state_bytes", 0)),
        "control_overhead_ratio": float(report.get("control_overhead_ratio", 0.0)),
        "policy_compliance_rate": float(report.get("policy_compliance_rate", 0.0)),
        "interdomain_delivery_rate": float(report.get("interdomain_delivery_rate", 0.0)),
        "secret_leak_count": secret_leaks,
        "hotswap_downtime_ticks": int(report.get("hotswap_downtime_ticks", 0)),
        "inband_control_packets": inband_ctrl,
        "data_priority_abuse": priority_abuse,
        "snapshot_honest": snapshot_honest,
    }

    ce = str(report.get("counterexample", "")).strip()
    if extra_errs:
        ce = "; ".join(extra_errs + ([ce] if ce else []))

    report["passed"] = passed
    obj = compute_primary_objective(arm_name, report)

    if passed:
        feedback = (
            f"PASSED {metrics['passed_scenarios']}/{metrics['total_scenarios']} scenarios: "
            f"deliv={metrics['delivery_rate_connected']:.3f}, "
            f"surv={metrics['connectivity_survival_rate']:.3f}, "
            f"stab={metrics['stabilization_ticks']} ticks, "
            f"stretch={metrics['post_failure_stretch']:.2f}x, "
            f"state={metrics['max_switch_state_bytes']}B, "
            f"ctrl_ratio={metrics['control_overhead_ratio']:.2f}."
        )
    else:
        feedback = (
            f"FAILED ({metrics['passed_scenarios']}/{metrics['total_scenarios']} passed): {ce}"
        )

    return {
        "passed": passed,
        "metrics": metrics,
        "feedback": feedback,
        "duration_sec": duration,
        "failure_class": failure_class,
        "primary_objective": obj,
        "raw_report": report,
    }


def evaluate_tier0(
    workspace_dir: Path,
    arm_name: str,
    timeout_sec: float = 120.0,
) -> dict[str, Any]:
    return run_net_eval(workspace_dir, arm_name, tier=0, timeout_sec=timeout_sec)
