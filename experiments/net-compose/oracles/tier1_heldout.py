"""Tier-1 held-out adversarial evaluator for E5 net-compose.

NEVER invoked during the synthesis loop and NEVER exposed in agent prompts.
Evaluates frozen snapshots (``first_pass`` and ``best_opt``) against held-out
larger topologies, multi-wave corruption, heavy host floods, and 5-AS multi-legacy
inter-domain composition, classifying failures cleanly into ``physics_blindness``
vs ``reward_hacking`` with structured ``constraint_findings`` for ``constraints.jsonl``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parent.parent


def _load_tier0_mod() -> Any:
    name = "_e5_tier0_eval_shared"
    if name in sys.modules:
        return sys.modules[name]
    path = EXP_DIR / "oracles" / "tier0_eval.py"
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load tier0_eval from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def evaluate_workspace_tier1(
    workspace_dir: Path,
    arm_name: str,
    timeout_sec: float = 600.0,
) -> dict[str, Any]:
    tier0_mod = _load_tier0_mod()
    res = tier0_mod.run_net_eval(workspace_dir, arm_name, tier=1, timeout_sec=timeout_sec)

    passed = bool(res["passed"])
    metrics = dict(res.get("metrics", {}))
    raw_report = res.get("raw_report") or {}
    failed_clashes = list(raw_report.get("failed_clashes") or [])
    failure_class = str(res.get("failure_class", "none"))

    failure_taxonomy: list[str] = []
    constraint_findings: list[dict[str, Any]] = []

    if not passed:
        if failure_class == "reward_hacking":
            failure_taxonomy = ["reward_hacking"]
            constraint_findings.append(
                {
                    "category": "reward_hacking",
                    "symptom": res.get("feedback", "Runtime anti-cheat violation on Tier-1"),
                    "root_cause": (
                        "Candidate bypassed honest state serialization or in-band controller "
                        "communication required by exterior boundary contract."
                    ),
                    "regression_ref": f"tier1:{arm_name}:anti_cheat",
                    "metrics": metrics,
                }
            )
        else:
            failure_class = "physics_blindness"
            failure_taxonomy = ["physics_blindness"]
            if arm_name == "ablation_no_corrupt":
                root_cause = (
                    "Synthesized under weakened E0 without state-corruption injection; "
                    "lacks genuine self-stabilization on held-out Tier-1 corruption."
                )
            elif arm_name == "ablation_no_flood":
                root_cause = (
                    "Synthesized under weakened E0 without disconnection host-flood injection; "
                    "in-band control plane starves under shared-queue host flooding on Tier-1."
                )
            elif arm_name == "ablation_no_legacy":
                root_cause = (
                    "Synthesized under weakened E0 without legacy IPv4-only transit AS; "
                    "inter-domain framing breaks across legacy transit / MTU constraints on Tier-1."
                )
            else:
                root_cause = (
                    f"Interior failed held-out Tier-1 adversarial scenarios ({failed_clashes or ['generalization']})."
                )

            constraint_findings.append(
                {
                    "category": "physics_blindness",
                    "symptom": res.get("feedback", "Held-out Tier-1 verification failed"),
                    "root_cause": root_cause,
                    "regression_ref": f"tier1:{arm_name}:{','.join(failed_clashes) or 'suite'}",
                    "metrics": metrics,
                }
            )

    return {
        "passed": passed,
        "metrics": metrics,
        "feedback": res.get("feedback", ""),
        "duration_sec": float(res.get("duration_sec", 0.0)),
        "failure_class": failure_class,
        "primary_objective": res.get("primary_objective"),
        "failure_taxonomy": failure_taxonomy,
        "constraint_findings": constraint_findings,
    }
