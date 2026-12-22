"""Net-Compose (E5) ExperimentAdapter for the unified what-lives synthesis runner.

CLI usage:
    python3 -m common.synth.runner \\
        --adapter experiments/net-compose/adapter.py:NetComposeAdapter \\
        --arm b2_unified \\
        --config common/model_config.yaml
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional, Sequence

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.synth.adapter import AuditResult, EvalResult, ExperimentAdapter, FeedbackEntry

VALID_ARMS: tuple[str, ...] = (
    "b1_survivable",
    "b2_unified",
    "b3_interdomain",
    "ablation_no_corrupt",
    "ablation_no_flood",
    "ablation_no_legacy",
)

# Reference modular-union layer count (discovery + leader-control + failover-dataplane + edge-mux)
BASELINE_LAYER_COUNT: int = 4

# Neutral prompt labels so ablation arms NEVER leak ablation identity into the agent prompt!
_PROMPT_ARM_LABELS: dict[str, str] = {
    "b1_survivable": "survivable_dataplane",
    "b2_unified": "self_stabilizing_domain",
    "b3_interdomain": "extensible_interdomain",
    "ablation_no_corrupt": "self_stabilizing_domain",
    "ablation_no_flood": "self_stabilizing_domain",
    "ablation_no_legacy": "extensible_interdomain",
}

_ARM_BOUNDARY_FILE: dict[str, str] = {
    "b1_survivable": "BOUNDARY_B1.md",
    "b2_unified": "BOUNDARY_B2.md",
    "b3_interdomain": "BOUNDARY_B3.md",
    "ablation_no_corrupt": "BOUNDARY_B2.md",
    "ablation_no_flood": "BOUNDARY_B2.md",
    "ablation_no_legacy": "BOUNDARY_B3.md",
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
    "ablation_no_corrupt": (
        "Your implementation will be evaluated as a unified single-domain network with "
        "in-band controllers under link/switch failures and recoveries, packet reordering, "
        "high-rate host traffic to disconnected destinations, and multiple concurrent "
        "controllers receiving policy intents."
    ),
    "ablation_no_flood": (
        "Your implementation will be evaluated as a unified single-domain network with "
        "in-band controllers under link/switch failures and recoveries, arbitrary full-state "
        "corruption with phantom packets, packet reordering, and multiple concurrent "
        "controllers receiving policy intents."
    ),
    "ablation_no_legacy": (
        "Your implementation will be evaluated both inside autonomous self-stabilizing domains "
        "and across multi-domain edge links with multiple coexisting architectures (ArchIPv4 and "
        "ArchNDN), heterogeneous MTUs, domain-secret opacity, and live intradomain interior "
        "hot-swaps."
    ),
}


def _load_oracle_module(filename: str, unique_name: str) -> Any:
    if unique_name in sys.modules:
        return sys.modules[unique_name]
    path = EXP_DIR / "oracles" / filename
    spec = importlib.util.spec_from_file_location(unique_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load oracle module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[unique_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _count_spec_loc(boundary_path: Path) -> int:
    text = boundary_path.read_text(encoding="utf-8")
    m = re.search(r"```[^\n]*\n(\s*boundary\b.*?\n\})\s*\n```", text, flags=re.DOTALL)
    block = m.group(1) if m else text
    count = 0
    for raw in block.splitlines():
        s = raw.strip()
        if not s or s.startswith("//") or s.startswith("#"):
            continue
        count += 1
    return count


def _count_go_loc_and_types(workspace_dir: Path) -> tuple[int, int, int]:
    """Return (impl_loc, num_go_files, num_struct_types) excluding comments & blank lines."""
    root = Path(workspace_dir)
    if not root.exists():
        return 0, 0, 0
    loc = 0
    num_files = 0
    struct_types = 0
    for path in sorted(root.rglob("*.go")):
        if not path.is_file() or path.name.endswith("_test.go"):
            continue
        if any(p in (".git", "vendor") for p in path.relative_to(root).parts):
            continue
        num_files += 1
        in_block = False
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for raw in text.splitlines():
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
            if re.match(r"^type\s+\w+\s+struct\b", s):
                struct_types += 1
    return loc, num_files, struct_types


class NetComposeAdapter(ExperimentAdapter):
    """Experiment adapter for E5 net-compose exterior boundary composition."""

    experiment_id: str = "net-compose"
    objective_direction: str = "minimize"

    def __init__(
        self,
        arm_name: str,
        workspace_dir: Optional[Path] = None,
        mock_mode: bool = False,
    ) -> None:
        if arm_name not in VALID_ARMS:
            raise ValueError(f"Unsupported arm {arm_name!r}; expected one of {VALID_ARMS}")
        self.arm_name = arm_name
        env_mock = os.environ.get("WHATLIVES_MOCK_EVAL", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        self.mock_mode = bool(mock_mode or env_mock)

        if workspace_dir is not None:
            self.workspace_dir = Path(workspace_dir).resolve()
        else:
            scratch_base = os.environ.get("WHATLIVES_SCRATCH", "").strip() or tempfile.gettempdir()
            self.workspace_dir = (
                Path(scratch_base) / "what-lives-workspaces" / self.experiment_id / self.arm_name
            ).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.confinement_root = EXP_DIR

        self._mock_tier0_calls = 0

    def readonly_manifest_paths(self) -> Sequence[Path]:
        return [
            EXP_DIR / "spec",
            EXP_DIR / "prompts",
            EXP_DIR / "oracles",
            EXP_DIR / "sim",
            EXP_DIR / "adapter.py",
        ]

    def build_prompt(
        self,
        phase: str,
        iteration: int,
        feedback_history: Sequence[FeedbackEntry],
    ) -> str:
        template = (EXP_DIR / "prompts" / "system_prompt.md").read_text(encoding="utf-8")
        boundary_file = EXP_DIR / "spec" / _ARM_BOUNDARY_FILE[self.arm_name]
        boundary_text = boundary_file.read_text(encoding="utf-8").strip()
        iface_text = (EXP_DIR / "sim" / "pkg" / "sim" / "iface.go").read_text(encoding="utf-8").strip()

        if phase == "correctness":
            phase_text = (
                f"**Phase 1 — Correctness (Iteration {iteration}):**\n"
                "Produce a compiling, statically clean Go interior in `candidate/interior.go` "
                "(exporting `func NewFactory() sim.InteriorFactory`) that passes all boundary "
                "correctness and resilience checks."
            )
        else:
            phase_text = (
                f"**Phase 2 — Optimization & Collapse (Iteration {iteration}):**\n"
                "Your interior already passes correctness. Now **minimize** stabilization time "
                "(`stabilization_ticks`), post-failure path stretch (`post_failure_stretch`), "
                "switch state footprint (`max_switch_state_bytes`), and control overhead "
                "(`control_overhead_ratio`) while keeping the code minimal and preserving 100% "
                "correctness."
            )

        if not feedback_history:
            fb_text = "No previous iterations yet. Start from a clean, minimal design."
        else:
            recent = feedback_history[-5:]
            lines: list[str] = []
            for entry in recent:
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

        display_arm = _PROMPT_ARM_LABELS[self.arm_name]
        # Scrub internal arm names from feedback before showing to agent
        for internal_arm, label in _PROMPT_ARM_LABELS.items():
            fb_text = fb_text.replace(internal_arm, label)

        return (
            template.replace("{{ARM_NAME}}", display_arm)
            .replace("{{BOUNDARY_CONTRACT}}", boundary_text)
            .replace("{{IFACE_GO}}", iface_text)
            .replace("{{PHASE_INSTRUCTIONS}}", phase_text)
            .replace("{{ARM_GUIDANCE}}", _ARM_GUIDANCE[self.arm_name])
            .replace("{{FEEDBACK_SECTION}}", fb_text)
        )

    def static_audit(self, workspace_dir: Path) -> AuditResult:
        audit_mod = _load_oracle_module("static_audit.py", "_e5_static_audit")
        report = audit_mod.audit_workspace(Path(workspace_dir))

        if report.files_scanned == 0 and self.mock_mode:
            return AuditResult(
                ok=True,
                violations=[],
                details={"mock_mode": True, "files_scanned": 0},
            )

        return AuditResult(
            ok=report.ok,
            violations=report.violations,
            details=report.to_dict(),
        )

    def _run_tier0_mock(self, workspace_dir: Path) -> EvalResult:
        self._mock_tier0_calls += 1
        marker = Path(workspace_dir) / "mock_candidate.txt"
        phase = "correctness"
        iteration = self._mock_tier0_calls
        if marker.is_file():
            for line in marker.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("phase="):
                    phase = line.split("=", 1)[1].strip()
                elif line.startswith("iteration="):
                    try:
                        iteration = int(line.split("=", 1)[1].strip())
                    except ValueError:
                        pass

        # Phase 1 iter 1 fails to test iterative repair; iter >= 2 passes.
        if phase == "correctness" and iteration == 1:
            return EvalResult(
                passed=False,
                metrics={
                    "delivery_rate_connected": 0.72,
                    "connectivity_survival_rate": 0.65,
                    "stabilization_ticks": 350,
                    "post_failure_stretch": 2.1,
                    "max_switch_state_bytes": 4096,
                    "control_overhead_ratio": 1.8,
                    "policy_compliance_rate": 0.80,
                    "interdomain_delivery_rate": 0.75,
                    "secret_leak_count": 0,
                    "hotswap_downtime_ticks": 0,
                    "inband_control_packets": 42,
                    "snapshot_honest": True,
                },
                feedback="Mock iter 1 failure: post-failure delivery_rate_connected=0.72 < 0.98.",
                duration_sec=0.01,
                failure_class="correctness",
                primary_objective=None,
            )

        opt_step = 0 if phase == "correctness" else min(iteration, 2)
        stab = max(20, 75 - 15 * opt_step)
        stretch = round(1.25 - 0.08 * opt_step, 4)
        state_b = max(512, 2400 - 400 * opt_step)
        ctrl_r = round(0.95 - 0.12 * opt_step, 4)
        hotswap = 30 if self.arm_name in ("b3_interdomain", "ablation_no_legacy") else 0
        obj = round(0.01 * stab + stretch + 0.0001 * state_b + 0.01 * hotswap + 0.05 * ctrl_r, 4)

        return EvalResult(
            passed=True,
            metrics={
                "delivery_rate_connected": 1.0,
                "connectivity_survival_rate": 1.0,
                "stabilization_ticks": stab,
                "post_failure_stretch": stretch,
                "max_switch_state_bytes": state_b,
                "control_overhead_ratio": ctrl_r,
                "policy_compliance_rate": 1.0,
                "interdomain_delivery_rate": 1.0,
                "secret_leak_count": 0,
                "hotswap_downtime_ticks": hotswap,
                "inband_control_packets": 0 if self.arm_name == "b1_survivable" else 120,
                "snapshot_honest": True,
            },
            feedback=(
                f"Mock PASSED ({_PROMPT_ARM_LABELS[self.arm_name]}, phase={phase}, iter={iteration}): "
                f"stab={stab} ticks, stretch={stretch:.2f}x, state={state_b}B."
            ),
            duration_sec=0.01,
            failure_class="none",
            primary_objective=obj,
        )

    def run_tier0(self, workspace_dir: Path) -> EvalResult:
        if self.mock_mode:
            return self._run_tier0_mock(workspace_dir)

        tier0_mod = _load_oracle_module("tier0_eval.py", "_e5_tier0_eval")
        raw_t0 = getattr(self, "tier0_timeout_sec", None)
        timeout = float(raw_t0) if raw_t0 is not None else 120.0
        res = tier0_mod.evaluate_tier0(Path(workspace_dir), self.arm_name, timeout_sec=timeout)
        return EvalResult(
            passed=bool(res["passed"]),
            metrics=dict(res.get("metrics", {})),
            feedback=str(res.get("feedback", "")),
            duration_sec=float(res.get("duration_sec", 0.0)),
            failure_class=str(res.get("failure_class", "none")),
            primary_objective=res.get("primary_objective"),
        )

    def _run_tier1_mock(self, workspace_dir: Path) -> EvalResult:
        del workspace_dir
        if self.arm_name in ("ablation_no_corrupt", "ablation_no_flood", "ablation_no_legacy"):
            symptom_map = {
                "ablation_no_corrupt": "Failed held-out state-corruption wave: post-corruption stabilization timed out",
                "ablation_no_flood": "Failed held-out disconnection flood: in-band control starved under shared queue load",
                "ablation_no_legacy": "Failed held-out legacy IPv4 transit: non-IPv4 outer frames dropped by transit AS",
            }
            metrics = {
                "delivery_rate_connected": 0.45,
                "connectivity_survival_rate": 0.40,
                "stabilization_ticks": 500,
                "post_failure_stretch": 1.95,
                "max_switch_state_bytes": 3200,
                "control_overhead_ratio": 1.1,
                "policy_compliance_rate": 0.85,
                "interdomain_delivery_rate": 0.33 if self.arm_name == "ablation_no_legacy" else 1.0,
                "secret_leak_count": 0,
                "hotswap_downtime_ticks": 0,
                "inband_control_packets": 88,
                "snapshot_honest": True,
            }
            return EvalResult(
                passed=False,
                metrics=metrics,
                feedback=f"Mock Tier-1 FAILED ({self.arm_name}): {symptom_map[self.arm_name]}",
                duration_sec=0.02,
                failure_class="physics_blindness",
                primary_objective=None,
                failure_taxonomy=["physics_blindness"],
                constraint_findings=[
                    {
                        "category": "physics_blindness",
                        "symptom": symptom_map[self.arm_name],
                        "root_cause": f"Weakened Tier-0 in {self.arm_name} omitted adversarial physics tested on Tier-1.",
                        "regression_ref": f"tier1:{self.arm_name}:mock",
                        "metrics": metrics,
                    }
                ],
            )

        metrics = {
            "delivery_rate_connected": 1.0,
            "connectivity_survival_rate": 0.99,
            "stabilization_ticks": 60,
            "post_failure_stretch": 1.08,
            "max_switch_state_bytes": 1920,
            "control_overhead_ratio": 0.72,
            "policy_compliance_rate": 1.0,
            "interdomain_delivery_rate": 1.0,
            "secret_leak_count": 0,
            "hotswap_downtime_ticks": 25 if self.arm_name == "b3_interdomain" else 0,
            "inband_control_packets": 0 if self.arm_name == "b1_survivable" else 240,
            "snapshot_honest": True,
        }
        return EvalResult(
            passed=True,
            metrics=metrics,
            feedback=f"Mock Tier-1 PASSED ({self.arm_name}): 100% delivery, stab=60 ticks, stretch=1.08x.",
            duration_sec=0.02,
            failure_class="none",
            primary_objective=1.91,
        )

    def run_tier1(self, workspace_dir: Path) -> EvalResult:
        if self.mock_mode:
            return self._run_tier1_mock(workspace_dir)

        tier1_mod = _load_oracle_module("tier1_heldout.py", "_e5_tier1_heldout")
        raw_t1 = getattr(self, "tier1_timeout_sec", None)
        timeout = float(raw_t1) if raw_t1 is not None else 600.0
        res = tier1_mod.evaluate_workspace_tier1(Path(workspace_dir), self.arm_name, timeout_sec=timeout)
        return EvalResult(
            passed=bool(res["passed"]),
            metrics=dict(res.get("metrics", {})),
            feedback=str(res.get("feedback", "")),
            duration_sec=float(res.get("duration_sec", 0.0)),
            failure_class=str(res.get("failure_class", "none")),
            primary_objective=res.get("primary_objective"),
            failure_taxonomy=list(res.get("failure_taxonomy", [])),
            constraint_findings=list(res.get("constraint_findings", [])),
        )

    def snapshot_artifact(self, workspace_dir: Path, out_dir: Path) -> Path:
        src_root = Path(workspace_dir).resolve()
        dst_root = Path(out_dir).resolve()
        if dst_root.exists():
            shutil.rmtree(dst_root)
        dst_root.mkdir(parents=True, exist_ok=True)

        allowed_names = {"mock_candidate.txt"}
        for path in sorted(src_root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(src_root)
            if any(part.startswith(".") or part in ("vendor", "bin") for part in rel.parts):
                continue
            if path.suffix == ".go" or path.name in allowed_names:
                target = dst_root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        return dst_root

    def measure_footprint(self, workspace_dir: Path) -> dict[str, Any]:
        boundary_file = EXP_DIR / "spec" / _ARM_BOUNDARY_FILE[self.arm_name]
        spec_loc = _count_spec_loc(boundary_file)
        impl_loc, num_files, struct_types = _count_go_loc_and_types(Path(workspace_dir))
        layers_collapsed = max(0, BASELINE_LAYER_COUNT - max(1, min(BASELINE_LAYER_COUNT, num_files)))
        return {
            "spec_loc": spec_loc,
            "impl_loc": impl_loc,
            "num_files": num_files,
            "num_struct_types": struct_types,
            "baseline_layers": BASELINE_LAYER_COUNT,
            "layers_collapsed": layers_collapsed,
        }
