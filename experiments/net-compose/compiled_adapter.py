"""Compiled-boundary adapter for Experiment E5 (NetCompose: B1 -> B2 -> B3).

Wires `experiments/net-compose/spec/{b1_survivable,b2_unified,b3_interdomain}.dmc`
+ `grounding.toml` through `boundaryc` and `CompiledBoundaryAdapter`, driving the
real Go discrete-event simulator (`net-eval`) and mapping per-scenario/per-clash
outcomes onto exact `.dmc` guarantee clauses (`file:line` attribution).
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.synth.adapter import AuditResult, FeedbackEntry  # noqa: E402
from common.synth.compiled_adapter import CompiledBoundaryAdapter  # noqa: E402

SPEC_DIR = EXP_DIR / "spec"
SIM_DIR = EXP_DIR / "sim"
ORACLES_DIR = EXP_DIR / "oracles"
GROUNDING_PATH = SPEC_DIR / "grounding.toml"

ARM_CONTRACTS: dict[str, tuple[Path, str]] = {
    "b1_survivable": (SPEC_DIR / "b1_survivable.dmc", "SurvivableDataPlane"),
    "b2_unified": (SPEC_DIR / "b2_unified.dmc", "SelfStabilizingDomain"),
    "b3_interdomain": (SPEC_DIR / "b3_interdomain.dmc", "ExtensibleInterDomain"),
}


def _load_e5_module(filename: str, unique_name: str) -> Any:
    if unique_name in sys.modules:
        return sys.modules[unique_name]
    path = ORACLES_DIR / filename
    spec = importlib.util.spec_from_file_location(unique_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[unique_name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_e5_audit_suite(
    *,
    workspace_dir: Path,
    context: dict[str, Any],
) -> dict[str, Any]:
    """Run the real E5 Go AST anti-telepathy static auditor."""
    if context.get("baseline_name"):
        return {
            "passed": True,
            "checks": {"static_audit": {"passed": True, "output": "built-in baseline"}},
            "metrics": {"audit_ok": True},
        }
    audit_mod = _load_e5_module("static_audit.py", "_e5_compiled_static_audit")
    report = audit_mod.audit_workspace(Path(workspace_dir))
    detail = "; ".join(report.violations[:6]) if report.violations else "clean Go AST audit"
    return {
        "passed": report.ok,
        "checks": {"static_audit": {"passed": report.ok, "output": detail}},
        "metrics": {"audit_ok": report.ok, "audit_violations": len(report.violations)},
        "failure_class": "none" if report.ok else "audit",
    }


def _run_baseline_net_eval(baseline_name: str, arm_name: str, tier: int, timeout_sec: float = 120.0) -> dict[str, Any]:
    """Invoke `go run ./cmd/net-eval --mode baseline --baseline <name>` directly on macOS/Linux."""
    with tempfile.TemporaryDirectory(prefix=f"netcompose-base-{baseline_name}-") as tmp:
        report_path = Path(tmp) / "report.json"
        env = os.environ.copy()
        env["GOPROXY"] = "off"
        env["CGO_ENABLED"] = "0"
        proc = subprocess.run(
            [
                "go",
                "run",
                "./cmd/net-eval",
                "--mode",
                "baseline",
                "--baseline",
                baseline_name,
                "--arm",
                arm_name,
                "--tier",
                str(tier),
                "--out",
                str(report_path),
            ],
            cwd=str(SIM_DIR),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if not report_path.is_file():
            err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()
            return {
                "passed": False,
                "failure_class": "runtime",
                "feedback": f"baseline net-eval failed: {err[:600]}",
                "metrics": {},
                "raw_report": None,
            }
        report = json.loads(report_path.read_text(encoding="utf-8"))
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
            "secret_leak_count": int(report.get("secret_leak_count", 0)),
            "hotswap_downtime_ticks": int(report.get("hotswap_downtime_ticks", 0)),
            "inband_control_packets": int(report.get("inband_control_packets", 0)),
            "data_priority_abuse": int(report.get("data_priority_abuse", 0)),
            "snapshot_honest": bool(report.get("snapshot_honest", True)),
        }
        return {
            "passed": bool(report.get("passed", False)),
            "failure_class": "none" if report.get("passed", False) else "correctness",
            "feedback": str(report.get("counterexample", "")),
            "metrics": metrics,
            "raw_report": report,
        }


def _map_report_to_checks(arm_name: str, eval_res: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Map real Go `net-eval` scenario/clash telemetry to per-guarantee check verdicts."""
    passed = bool(eval_res.get("passed", False))
    metrics = dict(eval_res.get("metrics") or {})
    raw = eval_res.get("raw_report") or {}
    scenarios = list(raw.get("scenarios") or [])
    fallback_msg = str(eval_res.get("feedback") or "evaluation failed")

    if not raw:
        # Build or timeout failure fails all checks with the build/runtime error
        return {
            k: {"passed": False, "output": fallback_msg}
            for k in (
                "delivery_connected",
                "loop_free_forwarding",
                "policy_compliance",
                "self_stabilization",
                "disconnection_flood",
                "interdomain_delivery",
                "legacy_ipv4_transit",
                "hotswap_continuity",
                "noninterference_opacity",
            )
        }

    def _sc_msgs(pred: Callable[[dict[str, Any]], bool]) -> list[str]:
        msgs: list[str] = []
        for sc in scenarios:
            if not sc.get("passed", False) and pred(sc):
                ce = str(sc.get("counterexample") or f"{sc.get('name')} failed")
                msgs.append(f"[{sc.get('name')}] {ce}")
        return msgs

    # 1. Connected delivery & exact payload integrity
    deliv_msgs = _sc_msgs(
        lambda sc: (
            float(sc.get("delivery_rate_connected", 1.0)) < 0.96
            or "delivery_rate_connected" in str(sc.get("counterexample", ""))
        )
    )
    delivery_ok = len(deliv_msgs) == 0 and (passed or float(metrics.get("delivery_rate_connected", 0.0)) >= 0.96)
    delivery_out = "; ".join(deliv_msgs) if deliv_msgs else (
        f"delivery_rate_connected={metrics.get('delivery_rate_connected', 0.0):.3f}"
    )

    # 2. Loop-free forwarding / survival under faults
    loop_msgs = _sc_msgs(
        lambda sc: (
            "loopDrops=" in str(sc.get("counterexample", "")) and "loopDrops=0" not in str(sc.get("counterexample", ""))
        )
        or float(sc.get("connectivity_survival_rate", 1.0)) < 0.92
    )
    loop_ok = len(loop_msgs) == 0 and (passed or float(metrics.get("connectivity_survival_rate", 0.0)) >= 0.92)
    loop_out = "; ".join(loop_msgs) if loop_msgs else (
        f"connectivity_survival_rate={metrics.get('connectivity_survival_rate', 0.0):.3f}"
    )

    # 3. Policy DAG / multi-controller policy compliance
    pol_msgs = _sc_msgs(
        lambda sc: (
            sc.get("clash_tag") in ("C4_multictrl_oscillation", "C4_ctrl_failstop")
            or float(sc.get("policy_compliance_rate", 1.0)) < 0.90
            or "policy_compliance" in str(sc.get("counterexample", ""))
        )
    )
    pol_ok = len(pol_msgs) == 0 and (passed or float(metrics.get("policy_compliance_rate", 0.0)) >= 0.90)
    pol_out = "; ".join(pol_msgs) if pol_msgs else (
        f"policy_compliance_rate={metrics.get('policy_compliance_rate', 0.0):.3f}"
    )

    # 4. Post-fault self-stabilization (C1 corruption, C2 reordering, C5 recovery)
    stab_msgs = _sc_msgs(
        lambda sc: (
            sc.get("clash_tag") in ("C1_corruption", "C2_reordering", "C5_switch_fail_recovery")
            or "stabilization failed" in str(sc.get("counterexample", ""))
            or "convergence" in str(sc.get("counterexample", ""))
        )
    )
    stab_ok = len(stab_msgs) == 0 and bool(metrics.get("snapshot_honest", True))
    if not metrics.get("snapshot_honest", True):
        stab_msgs.append("SnapshotState/RestoreState honesty check failed")
    stab_out = "; ".join(stab_msgs) if stab_msgs else (
        f"stabilization_ticks={metrics.get('stabilization_ticks', 0)}"
    )

    # 5. Disconnection flood / control non-starvation (C3)
    flood_msgs = _sc_msgs(
        lambda sc: (
            sc.get("clash_tag") == "C3_flood_starvation"
            or "flood" in str(sc.get("name", "")).lower()
            or "starved" in str(sc.get("counterexample", "")).lower()
        )
    )
    if int(metrics.get("data_priority_abuse", 0)) > 0:
        flood_msgs.append(f"data_priority_abuse={metrics.get('data_priority_abuse')}")
    if arm_name != "b1_survivable" and int(metrics.get("inband_control_packets", 0)) <= 0:
        flood_msgs.append("inband_control_packets == 0 (no in-band controller traffic)")
    flood_ok = len(flood_msgs) == 0
    flood_out = "; ".join(flood_msgs) if flood_msgs else "in-band control non-starved under host flood"

    # 6. B3 inter-domain delivery & zero arch crosstalk
    inter_msgs = _sc_msgs(
        lambda sc: (
            "b3" in str(sc.get("name", "")).lower()
            and (
                float(sc.get("interdomain_delivery_rate", 1.0)) < 0.95
                or "crosstalk" in str(sc.get("counterexample", "")).lower()
                or "interdomain" in str(sc.get("counterexample", "")).lower()
                or sc.get("clash_tag") == "B3_missing_edge_tp"
            )
        )
    )
    inter_ok = len(inter_msgs) == 0 and (
        arm_name != "b3_interdomain" or float(metrics.get("interdomain_delivery_rate", 0.0)) >= 0.95
    )
    inter_out = "; ".join(inter_msgs) if inter_msgs else (
        f"interdomain_delivery_rate={metrics.get('interdomain_delivery_rate', 1.0):.3f}"
    )

    # 7. B3 legacy IPv4-only transit framing
    legacy_msgs = _sc_msgs(
        lambda sc: "legacy" in str(sc.get("counterexample", "")).lower()
        or "outerarch" in str(sc.get("counterexample", "")).lower()
        or "mtu" in str(sc.get("counterexample", "")).lower()
        or sc.get("clash_tag") == "B3_missing_edge_tp"
    )
    legacy_ok = len(legacy_msgs) == 0 and inter_ok
    legacy_out = "; ".join(legacy_msgs) if legacy_msgs else "legacy IPv4 transit framing & MTU respected"

    # 8. B3 live intradomain hot-swap continuity
    hotswap_msgs = _sc_msgs(
        lambda sc: "hotswap" in str(sc.get("counterexample", "")).lower()
        or "hot-swap" in str(sc.get("counterexample", "")).lower()
        or "swap" in str(sc.get("counterexample", "")).lower()
        or sc.get("clash_tag") == "B3_missing_edge_tp"
    )
    hotswap_ok = len(hotswap_msgs) == 0
    hotswap_out = "; ".join(hotswap_msgs) if hotswap_msgs else (
        f"hotswap_downtime_ticks={metrics.get('hotswap_downtime_ticks', 0)}"
    )

    # 9. B3 noninterference / domain opacity
    secret_leaks = int(metrics.get("secret_leak_count", 0))
    ni_ok = secret_leaks == 0
    ni_out = (
        f"secret_leak_count={secret_leaks} (emitted PeerFrame leaked domain secret/internal IDs)"
        if not ni_ok
        else "0 secret or internal ID leaks across all emitted PeerFrames"
    )

    return {
        "delivery_connected": {"passed": delivery_ok, "output": delivery_out},
        "loop_free_forwarding": {"passed": loop_ok, "output": loop_out},
        "policy_compliance": {"passed": pol_ok, "output": pol_out},
        "self_stabilization": {"passed": stab_ok, "output": stab_out},
        "disconnection_flood": {"passed": flood_ok, "output": flood_out},
        "interdomain_delivery": {"passed": inter_ok, "output": inter_out},
        "legacy_ipv4_transit": {"passed": legacy_ok, "output": legacy_out},
        "hotswap_continuity": {"passed": hotswap_ok, "output": hotswap_out},
        "noninterference_opacity": {"passed": ni_ok, "output": ni_out},
    }


def run_e5_suite(
    *,
    workspace_dir: Path,
    context: dict[str, Any],
) -> dict[str, Any]:
    """Execute the real Go `net-eval` discrete-event simulator for E5."""
    arm_name = str(context.get("arm_name") or "b2_unified")
    tier = int(context.get("tier", 0))
    baseline_name = context.get("baseline_name")
    timeout_sec = 600.0 if tier == 1 else 120.0

    if baseline_name:
        res = _run_baseline_net_eval(str(baseline_name), arm_name, tier, timeout_sec=timeout_sec)
    else:
        tier0_mod = _load_e5_module("tier0_eval.py", "_e5_compiled_tier0_eval")
        res = tier0_mod.run_net_eval(Path(workspace_dir), arm_name, tier=tier, timeout_sec=timeout_sec)

    checks = _map_report_to_checks(arm_name, res)
    return {
        "passed": bool(res.get("passed", False)),
        "failure_class": str(res.get("failure_class", "none")),
        "feedback": str(res.get("feedback", "")),
        "metrics": dict(res.get("metrics") or {}),
        "checks": checks,
    }


_PROMPT_ARM_LABELS: dict[str, str] = {
    "b1_survivable": "survivable_dataplane",
    "b2_unified": "self_stabilizing_domain",
    "b3_interdomain": "extensible_interdomain",
}

_ARM_GUIDANCE: dict[str, str] = {
    "b1_survivable": (
        "Your implementation will be evaluated as a single-domain forwarding plane without "
        "controllers under arbitrary multi-link and switch failures (while connected) and "
        "policy DAG updates."
    ),
    "b2_unified": (
        "Your implementation will be evaluated as a unified single-domain network with "
        "in-band controllers under link/switch failures and recoveries, arbitrary full-state "
        "corruption with phantom packets, packet reordering, high-rate host traffic to "
        "disconnected destinations, and multiple concurrent controllers receiving policy intents."
    ),
    "b3_interdomain": (
        "Your implementation will be evaluated both inside autonomous self-stabilizing domains "
        "and across multi-domain edge links with multiple coexisting architectures (ArchIPv4 and "
        "ArchNDN), legacy IPv4-only transit domains, heterogeneous MTUs, domain-secret opacity, "
        "and live intradomain interior hot-swaps."
    ),
}


def _count_dmc_loc(path: Path) -> int:
    if not path.is_file():
        return 0
    return sum(
        1
        for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if raw.strip() and not raw.strip().startswith("//")
    )


class E5CompiledAdapter(CompiledBoundaryAdapter):
    """Compiled-boundary adapter for E5 NetCompose (`b1_survivable`, `b2_unified`, `b3_interdomain`)."""

    def __init__(
        self,
        arm_name: str = "b2_unified",
        workspace_dir: Optional[Path] = None,
        *,
        compiled_ir_out: Optional[Path] = None,
        baseline_name: Optional[str] = None,
        oracle_overrides: Optional[dict[str, Callable[..., Any]]] = None,
    ) -> None:
        if arm_name not in ARM_CONTRACTS:
            raise ValueError(
                f"Unknown E5 compiled arm {arm_name!r}; expected one of {tuple(ARM_CONTRACTS)}"
            )
        dmc_path, target_name = ARM_CONTRACTS[arm_name]
        if workspace_dir is not None:
            ws = Path(workspace_dir).resolve()
        else:
            scratch_base = os.environ.get("WHATLIVES_SCRATCH", "").strip() or tempfile.gettempdir()
            ws = (Path(scratch_base) / "what-lives-workspaces" / "net-compose-compiled" / arm_name).resolve()
        extra_ctx: dict[str, Any] = {}
        if baseline_name:
            extra_ctx["baseline_name"] = baseline_name

        super().__init__(
            experiment_id="net-compose",
            arm_name=arm_name,
            bnd_path=dmc_path,
            grounding_path=GROUNDING_PATH,
            workspace_dir=ws,
            include_dirs=[SPEC_DIR],
            target=target_name,
            compiled_ir_out=compiled_ir_out,
            confinement_root=EXP_DIR,
            oracle_overrides=oracle_overrides,
            extra_context=extra_ctx,
        )

    def readonly_manifest_paths(self) -> Sequence[Path]:
        base = list(super().readonly_manifest_paths())
        for extra in (SPEC_DIR, EXP_DIR / "prompts", ORACLES_DIR, SIM_DIR, Path(__file__).resolve()):
            rp = extra.resolve()
            if rp not in base:
                base.append(rp)
        return base

    def static_audit(self, workspace_dir: Path) -> AuditResult:
        if self.extra_context.get("baseline_name"):
            return AuditResult(ok=True, violations=[], details={"baseline": self.extra_context["baseline_name"]})
        audit_mod = _load_e5_module("static_audit.py", "_e5_compiled_static_audit")
        report = audit_mod.audit_workspace(Path(workspace_dir))
        return AuditResult(ok=report.ok, violations=report.violations, details=report.to_dict())

    def snapshot_artifact(self, workspace_dir: Path, out_dir: Path) -> Path:
        import shutil as _shutil

        src_root = Path(workspace_dir).resolve()
        dst_root = Path(out_dir).resolve()
        if dst_root.exists():
            _shutil.rmtree(dst_root)
        dst_root.mkdir(parents=True, exist_ok=True)
        for path in sorted(src_root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(src_root)
            if any(part.startswith(".") or part in ("vendor", "bin") for part in rel.parts):
                continue
            if path.suffix == ".go" or path.name == "mock_candidate.txt":
                target = dst_root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                _shutil.copy2(path, target)
        return dst_root

    def measure_footprint(self, workspace_dir: Path) -> dict[str, Any]:
        import re as _re

        root = Path(workspace_dir)
        loc = 0
        num_files = 0
        struct_types = 0
        if root.exists():
            for path in sorted(root.rglob("*.go")):
                if not path.is_file() or path.name.endswith("_test.go"):
                    continue
                if any(p in (".git", "vendor") for p in path.relative_to(root).parts):
                    continue
                num_files += 1
                in_block = False
                for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    s = raw.strip()
                    if in_block:
                        if "*/" in s:
                            in_block = False
                            s = s.split("*/", 1)[1].strip()
                        else:
                            continue
                    if "/*" in s:
                        before, after = s.split("/*", 1)
                        if "*/" in after:
                            s = (before + " " + after.split("*/", 1)[1]).strip()
                        else:
                            in_block = True
                            s = before.strip()
                    if "//" in s:
                        s = s.split("//", 1)[0].strip()
                    if not s:
                        continue
                    loc += 1
                    if _re.match(r"^type\s+\w+\s+struct\b", s):
                        struct_types += 1
        baseline_layers = 4
        layers_collapsed = max(0, baseline_layers - max(1, min(baseline_layers, num_files)))
        return {
            "spec_loc": _count_dmc_loc(self.dmc_path),
            "impl_loc": loc,
            "num_files": num_files,
            "num_struct_types": struct_types,
            "baseline_layers": baseline_layers,
            "layers_collapsed": layers_collapsed,
        }

    def build_prompt(
        self,
        phase: str,
        iteration: int,
        feedback_history: Sequence[FeedbackEntry],
    ) -> str:
        template = (EXP_DIR / "prompts" / "system_prompt.md").read_text(encoding="utf-8")
        iface_text = (SIM_DIR / "pkg" / "sim" / "iface.go").read_text(encoding="utf-8").strip()
        lineage = [e["boundary"] for e in self.compiled_ir.get("compose_lineage", [])]
        sealed_contract = (
            f"Compiled by `demarca` (compose lineage: {lineage}, "
            f"guarantees={len(self.compiled_guarantees)}).\n\n"
            + self.render_sealed_contract_block()
        )
        if phase == "correctness":
            phase_text = (
                f"**Phase 1 — Correctness (Iteration {iteration}):**\n"
                f"Produce a compiling, statically clean Go interior in `candidate/interior.go` "
                f"(exporting `func NewFactory() sim.InteriorFactory`) that satisfies ALL "
                f"{len(self.compiled_guarantees)} compiled Demarca guarantees."
            )
        else:
            obj = self.compiled_objective or {}
            phase_text = (
                f"**Phase 2 — Optimization & Collapse (Iteration {iteration}):**\n"
                f"Your interior already passes all {len(self.compiled_guarantees)} compiled guarantees. "
                f"Now **{obj.get('direction', 'minimize')}** `{obj.get('raw_text', '')}` "
                f"while keeping the code minimal and preserving 100% guarantee conformance."
            )

        if not feedback_history:
            fb_text = "No previous iterations yet. Start from a clean, minimal design."
        else:
            lines: list[str] = []
            for entry in feedback_history[-5:]:
                status = "PASS" if (entry.tier0_passed and entry.static_audit_ok) else "FAIL"
                obj_str = (
                    f", objective={entry.primary_objective:.4f}"
                    if entry.primary_objective is not None
                    else ""
                )
                lines.append(
                    f"- [{entry.phase} iter {entry.iteration}] {status} "
                    f"(class={entry.failure_class}{obj_str}): {entry.feedback}"
                )
                if entry.audit_violations:
                    lines.append("  Audit violations: " + "; ".join(entry.audit_violations[:5]))
            fb_text = "\n".join(lines)

        display_arm = _PROMPT_ARM_LABELS.get(self.arm_name, self.arm_name)
        for internal_arm, label in _PROMPT_ARM_LABELS.items():
            fb_text = fb_text.replace(internal_arm, label)

        return (
            template.replace("{{ARM_NAME}}", display_arm)
            .replace("{{BOUNDARY_CONTRACT}}", sealed_contract)
            .replace("{{IFACE_GO}}", iface_text)
            .replace("{{PHASE_INSTRUCTIONS}}", phase_text)
            .replace("{{ARM_GUIDANCE}}", _ARM_GUIDANCE[self.arm_name])
            .replace("{{FEEDBACK_SECTION}}", fb_text)
        )
