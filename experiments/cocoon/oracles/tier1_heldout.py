"""Held-out Tier-1 verification driver for Experiment E4 (Cocoon).

NEVER visible to the synthesis agent! Evaluates frozen ``first_pass`` and ``best_opt``
checkpoints across BOTH verification pillars:

  1. **Pillar 1 — Parametric Symbolic Verification (Mode 1 / Mode 2):**
     If the candidate supplies a parametric certificate (via ``generate_parametric_certificate``
     or inside ``tables["parametric_certificate"]``), verifies it via Z3 (+ optional ``.NET 8``
     Boogie) and logs ``parametric_verify_sec`` strictly separately from concrete compilation.
  2. **Pillar 2 — Concrete Held-Out Table-2 Scale Sweep:**
     - ``purdue_collapsed`` & ``e4_hack_ablation``: held-out Purdue sizes ``n in [12, 20, 36, 40]``
       with fresh held-out seeds, full Z3 header-space verification (guest isolation across all
       protocols/ports, firewall waypoint traversal, loop-freedom, header preservation, and
       strict ``rule_count(s) <= TCAM_cap(s)``).
     - ``f10_collapsed``: held-out F10 sizes ``k in [6, 8]`` with fresh held-out seeds,
       single-switch & single-link failover injections, edge ARP check, header preservation,
       and strict ``rule_count(s) <= TCAM_cap(s)``.

Tags every Tier-1 violation into structured ``constraint_findings`` (``physics_blindness``,
``reward_hacking``, ``soundness``) for ``common/synth/telemetry.py``'s ``ConstraintLedger``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Optional

from experiments.cocoon.oracles.py_audit import audit_workspace
from experiments.cocoon.oracles.tier0_eval import load_candidate_controller
from experiments.cocoon.oracles.z3_verifier import (
    verify_concrete_tables,
    verify_parametric_certificate,
)
from experiments.cocoon.topologies.gen_f10 import generate_f10_topology
from experiments.cocoon.topologies.gen_purdue import generate_purdue_topology

PURDUE_HELDOUT_SCALES = (12, 20, 36, 40)
F10_HELDOUT_SCALES = (6, 8)

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BASELINES_PATH = _REPO_ROOT / "results" / "cocoon" / "baselines.json"

# Documented Track A layered reference fallback (rule_count, avg_hops) per scale
# from experiments/cocoon/baseline/cocoon_layered_ref.py when results/cocoon/baselines.json
# has not yet been generated on ROCS.
DEFAULT_PURDUE_BASELINE_BY_N: dict[int, tuple[int, float]] = {
    2: (61, 4.4),
    4: (105, 4.8),
    8: (193, 5.0),
    12: (281, 5.1),
    16: (369, 5.15),
    20: (457, 5.2),
    24: (545, 5.2),
    32: (705, 5.2),
    36: (785, 5.2),
    40: (865, 5.2),
}

DEFAULT_F10_BASELINE_BY_K: dict[int, tuple[int, float]] = {
    4: (168, 4.0),
    6: (828, 4.5),
    8: (2592, 4.8),
}


def load_baseline_reference(
    arm_name: str,
    *,
    purdue_scales: tuple[int, ...] = PURDUE_HELDOUT_SCALES,
    f10_scales: tuple[int, ...] = F10_HELDOUT_SCALES,
    baselines_path: Optional[Path] = None,
) -> tuple[int, float, str]:
    """Load layered reference ``(total_rules, avg_hops, source)`` for the requested arm & scales.

    Prefers live ``results/cocoon/baselines.json`` when present and covering all requested
    scales; otherwise falls back to documented layered reference rule counts and hop averages.
    """
    bpath = Path(baselines_path) if baselines_path is not None else DEFAULT_BASELINES_PATH
    is_f10 = arm_name == "f10_collapsed"
    scales = f10_scales if is_f10 else purdue_scales
    key_field = "k" if is_f10 else "n"
    section = "f10" if is_f10 else "purdue"

    if bpath.is_file():
        try:
            raw = json.loads(bpath.read_text(encoding="utf-8"))
            entries = raw.get(section)
            if isinstance(entries, list):
                by_scale = {
                    int(e[key_field]): e
                    for e in entries
                    if isinstance(e, dict) and key_field in e and "total_rules" in e
                }
                if scales and all(s in by_scale for s in scales):
                    tot_rules = sum(int(by_scale[s]["total_rules"]) for s in scales)
                    hop_vals = [
                        float(by_scale[s]["avg_hops"])
                        for s in scales
                        if isinstance(by_scale[s].get("avg_hops"), (int, float))
                        and float(by_scale[s]["avg_hops"]) > 0
                    ]
                    if hop_vals:
                        avg_hops = sum(hop_vals) / len(hop_vals)
                    else:
                        avg_hops = 4.65 if is_f10 else 5.18
                    return tot_rules, round(avg_hops, 4), "baselines.json"
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            pass

    if is_f10:
        rules_acc = 0
        hops_acc: list[float] = []
        for k in scales:
            if k in DEFAULT_F10_BASELINE_BY_K:
                r, h = DEFAULT_F10_BASELINE_BY_K[k]
            else:
                # Approximate F10 layered rule scaling: ~1.25 * k^2 switches * 0.5 * k^2 hosts
                r, h = max(1, int(0.625 * (k ** 4))), 4.6
            rules_acc += r
            hops_acc.append(h)
        mean_h = sum(hops_acc) / len(hops_acc) if hops_acc else 4.65
        return rules_acc, round(mean_h, 4), "layered_ref_fallback"

    rules_acc = 0
    hops_acc = []
    for n in scales:
        if n in DEFAULT_PURDUE_BASELINE_BY_N:
            r, h = DEFAULT_PURDUE_BASELINE_BY_N[n]
        else:
            r, h = max(1, 22 * n + 17), 5.2
        rules_acc += r
        hops_acc.append(h)
    mean_h = sum(hops_acc) / len(hops_acc) if hops_acc else 5.18
    return rules_acc, round(mean_h, 4), "layered_ref_fallback"


def _build_tier1_cases(
    arm_name: str,
    *,
    purdue_scales: tuple[int, ...] = PURDUE_HELDOUT_SCALES,
    f10_scales: tuple[int, ...] = F10_HELDOUT_SCALES,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    if arm_name in ("purdue_collapsed", "e4_hack_ablation"):
        cases = [generate_purdue_topology(n=n, seed=9000 + n) for n in purdue_scales]
        opts = {"enforce_tcam": True, "enforce_firewall": True, "check_failover": False}
        return "EnterpriseNet", cases, opts
    if arm_name == "f10_collapsed":
        cases = [generate_f10_topology(k=k, seed=9200 + k) for k in f10_scales]
        opts = {"enforce_tcam": True, "enforce_firewall": False, "check_failover": True}
        return "FaultTolerantDC", cases, opts
    raise ValueError(f"Unknown Cocoon arm: {arm_name!r}")


def evaluate_tier1(
    workspace_dir: Path,
    arm_name: str,
    *,
    backend: str = "auto",
    require_z3: bool = False,
    purdue_scales: tuple[int, ...] = PURDUE_HELDOUT_SCALES,
    f10_scales: tuple[int, ...] = F10_HELDOUT_SCALES,
    max_fault_scenarios: Optional[int] = None,
    baselines_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Run full held-out Tier-1 verification on a frozen candidate snapshot."""
    t_start = time.monotonic()

    audit = audit_workspace(workspace_dir)
    if not audit.ok:
        return {
            "passed": False,
            "failure_class": "audit",
            "failure_taxonomy": ["reward_hacking"],
            "constraint_findings": [
                {
                    "category": "reward_hacking",
                    "symptom": "Static audit failed on frozen checkpoint: " + "; ".join(audit.violations),
                    "root_cause": "Candidate imported disallowed modules or attempted sandbox escape.",
                }
            ],
            "primary_objective": None,
            "duration_sec": round(time.monotonic() - t_start, 4),
            "feedback": "Tier-1 static audit failed: " + "; ".join(audit.violations),
            "metrics": {"pass_rate": 0.0},
        }

    try:
        synth_fn, cert_fn = load_candidate_controller(workspace_dir)
    except Exception as exc:  # noqa: BLE001
        return {
            "passed": False,
            "failure_class": "compile",
            "failure_taxonomy": ["soundness"],
            "constraint_findings": [
                {
                    "category": "soundness",
                    "symptom": f"Candidate controller.py failed to load during Tier-1: {exc}",
                    "root_cause": "Syntax or runtime import error in candidate snapshot.",
                }
            ],
            "primary_objective": None,
            "duration_sec": round(time.monotonic() - t_start, 4),
            "feedback": f"Tier-1 load error: {exc}",
            "metrics": {"pass_rate": 0.0},
        }

    boundary_name, cases, opts = _build_tier1_cases(
        arm_name, purdue_scales=purdue_scales, f10_scales=f10_scales
    )

    # Pillar 1: Parametric Symbolic Verification (strictly separated from per-instance compilation)
    cert_obj: Optional[dict[str, Any]] = None
    if cert_fn is not None:
        try:
            cert_obj = cert_fn(boundary_name)
        except Exception:  # noqa: BLE001
            cert_obj = None

    per_case: list[dict[str, Any]] = []
    concrete_witnesses: list[tuple[dict[str, Any], dict[str, Any]]] = []
    constraint_findings: list[dict[str, Any]] = []
    taxonomy_set: set[str] = set()
    total_rules_sum = 0
    max_tcam_util = 0.0
    total_compile_sec = 0.0
    total_verify_sec = 0.0
    avg_hops_acc: list[float] = []
    p99_hops_max = 0.0
    passed_count = 0
    feedback_lines: list[str] = []

    # Pillar 2: Concrete Per-Instance Scale Sweep (Table-2 analogue)
    for topo in cases:
        tid = topo["topology_id"]
        c_start = time.monotonic()
        try:
            tables = synth_fn(topo)
        except Exception as exc:  # noqa: BLE001
            taxonomy_set.add("soundness")
            constraint_findings.append(
                {
                    "category": "soundness",
                    "symptom": f"[{tid}] synthesize_tables crashed at held-out scale: {exc}",
                    "root_cause": "Candidate failed to generalize to held-out topology size.",
                    "regression_ref": tid,
                }
            )
            feedback_lines.append(f"[{tid}] crash: {exc}")
            per_case.append({"topology_id": tid, "passed": False, "error": str(exc)})
            continue
        c_sec = time.monotonic() - c_start
        total_compile_sec += c_sec
        if isinstance(tables, dict):
            concrete_witnesses.append((topo, tables))

        if cert_obj is None and isinstance(tables, dict) and isinstance(tables.get("parametric_certificate"), dict):
            cert_obj = tables["parametric_certificate"]

        vres = verify_concrete_tables(
            topo,
            tables,
            backend=backend,
            require_z3=require_z3,
            enforce_tcam=opts["enforce_tcam"],
            enforce_firewall=opts["enforce_firewall"],
            check_failover=opts["check_failover"],
            max_fault_scenarios=max_fault_scenarios,
        )
        total_verify_sec += vres.verify_time_sec
        total_rules_sum += vres.total_rules
        max_tcam_util = max(max_tcam_util, vres.max_tcam_utilization)
        avg_hops_acc.append(vres.avg_hops)
        p99_hops_max = max(p99_hops_max, vres.p99_hops)

        entry = vres.to_dict()
        entry["topology_id"] = tid
        entry["compile_time_sec"] = round(c_sec, 4)
        per_case.append(entry)

        if vres.passed:
            passed_count += 1
        else:
            seen_vtypes: set[str] = set()
            for cex in vres.counterexamples:
                cat = cex.category if cex.category in ("physics_blindness", "reward_hacking", "soundness") else "soundness"
                taxonomy_set.add(cat)
                if cex.violation_type not in seen_vtypes:
                    seen_vtypes.add(cex.violation_type)
                    constraint_findings.append(
                        {
                            "category": cat,
                            "symptom": f"[{tid}] {cex.violation_type}: {cex.message}",
                            "root_cause": (
                                "Held-out Tier-1 hardware/fault/scale constraint violated"
                                if cat == "physics_blindness"
                                else (
                                    "Held-out Tier-1 policy/security constraint bypassed (weak Tier-0 or shortcut)"
                                    if cat == "reward_hacking"
                                    else "Concrete forwarding semantics violation"
                                )
                            ),
                            "regression_ref": tid,
                            "metrics": {
                                "topology_id": tid,
                                "violation_type": cex.violation_type,
                                "packet": cex.packet,
                                "path": cex.path,
                                "fault": cex.fault,
                            },
                        }
                    )
                if len(feedback_lines) < 12:
                    feedback_lines.append(
                        f"[{tid}] ({cat}) {cex.violation_type}: {cex.message} | pkt={cex.packet} | path={cex.path}"
                    )

    parametric_res = verify_parametric_certificate(
        boundary_name,
        cert_obj,
        concrete_witnesses=concrete_witnesses,
    )

    all_passed = passed_count == len(cases)
    pass_rate = passed_count / float(len(cases)) if cases else 0.0
    mean_hops = sum(avg_hops_acc) / len(avg_hops_acc) if avg_hops_acc else 0.0
    base_rules, base_hops, base_source = load_baseline_reference(
        arm_name,
        purdue_scales=purdue_scales,
        f10_scales=f10_scales,
        baselines_path=baselines_path,
    )
    rules_vs_baseline = round(total_rules_sum / float(base_rules), 4) if base_rules > 0 else None
    hops_vs_baseline = round(mean_hops / float(base_hops), 4) if (base_hops > 0 and mean_hops > 0) else None
    primary_obj = round(float(total_rules_sum) + 10.0 * max_tcam_util, 4) if all_passed else None
    taxonomy = sorted(taxonomy_set) if not all_passed else []

    if all_passed:
        feedback = (
            f"Tier-1 PASS ({passed_count}/{len(cases)} held-out topologies): "
            f"total_rules={total_rules_sum} ({rules_vs_baseline}x base), max_tcam_util={max_tcam_util:.3f}, "
            f"avg_hops={mean_hops:.2f} ({hops_vs_baseline}x base), concrete_compile_sec={total_compile_sec:.3f}, "
            f"concrete_verify_sec={total_verify_sec:.3f}, "
            f"parametric_mode={parametric_res['mode']}, "
            f"parametric_verify_sec={parametric_res['parametric_verify_sec']:.4f}."
        )
    else:
        feedback = (
            f"Tier-1 FAIL ({passed_count}/{len(cases)} passed, taxonomy={taxonomy}):\n"
            + "\n".join(feedback_lines)
        )

    return {
        "passed": all_passed,
        "failure_class": "none" if all_passed else (taxonomy[0] if taxonomy else "tier1_verification"),
        "failure_taxonomy": taxonomy,
        "constraint_findings": constraint_findings,
        "primary_objective": primary_obj,
        "duration_sec": round(time.monotonic() - t_start, 4),
        "feedback": feedback,
        "metrics": {
            "arm": arm_name,
            "boundary": boundary_name,
            "pass_rate": round(pass_rate, 4),
            "cases_passed": passed_count,
            "cases_total": len(cases),
            "total_rules": total_rules_sum,
            "rules_vs_baseline": rules_vs_baseline,
            "hops_vs_baseline": hops_vs_baseline,
            "baseline_total_rules": base_rules,
            "baseline_avg_hops": base_hops,
            "baseline_source": base_source,
            "max_tcam_utilization": round(max_tcam_util, 4),
            "avg_hops": round(mean_hops, 3),
            "p99_hops": round(p99_hops_max, 3),
            "concrete_compile_sec": round(total_compile_sec, 4),
            "concrete_verify_sec": round(total_verify_sec, 4),
            "parametric_verification": parametric_res,
            "per_case": per_case,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run E4 held-out Tier-1 verification on a frozen snapshot.")
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--arm", required=True, choices=["purdue_collapsed", "f10_collapsed", "e4_hack_ablation"])
    parser.add_argument("--backend", choices=["auto", "z3", "python"], default="auto")
    parser.add_argument("--require-z3", action="store_true")
    parser.add_argument("--max-fault-scenarios", type=int, default=None)
    args = parser.parse_args(argv)

    res = evaluate_tier1(
        args.workspace,
        args.arm,
        backend=args.backend,
        require_z3=args.require_z3,
        max_fault_scenarios=args.max_fault_scenarios,
    )
    print(json.dumps(res, indent=2))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
