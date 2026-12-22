"""Maelstrom-KV (E3) ExperimentAdapter for the unified what-lives synthesis runner.

CLI usage:
    python3 -m common.synth.runner \\
        --adapter experiments/maelstrom-kv/adapter.py:MaelstromKVAdapter \\
        --arm e2_full_nemesis \\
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
    "e0_benign",
    "e1_crash_drop",
    "e2_full_nemesis",
    "b_no_live",
)

BASELINE_LAYER_COUNT: int = 5

_PROMPT_ARM_LABELS: dict[str, str] = {
    "b_no_live": "kv_cluster",
}

_ARM_GUIDANCE: dict[str, str] = {
    "e0_benign": (
        "Your implementation will be exercised on a clean low-latency message-passing cluster "
        "checking linearizable read/write/cas semantics and high definite-reply availability."
    ),
    "e1_crash_drop": (
        "Your implementation will be exercised under packet drops (~10%), message duplication, "
        "delivery jitter/reordering, and transient node pauses while checking linearizability "
        "and quorum availability."
    ),
    "e2_full_nemesis": (
        "Your implementation will be exercised under an adversarial asynchronous network with "
        "symmetric and asymmetric partitions, packet drops, message reordering/duplication, "
        "transient node pauses, and permanent node crashes (crash-stop, at most floor((N-1)/2) "
        "crashed nodes per run) while checking linearizability and majority-quorum availability."
    ),
    "b_no_live": (
        "Your implementation will be exercised under partitions, packet drops, reordering, "
        "duplication, transient pauses, and permanent node crashes (crash-stop, at most "
        "floor((N-1)/2) crashed nodes per run). Every completed client operation must strictly "
        "preserve linearizable read/write/cas safety."
    ),
}

_LIVENESS_BLOCK_RE = re.compile(
    r"<!--\s*LIVENESS_START\s*-->.*?<!--\s*LIVENESS_END\s*-->\s*",
    flags=re.DOTALL,
)
_LIVENESS_MARKERS_RE = re.compile(r"^\s*<!--\s*LIVENESS_(?:START|END)\s*-->\s*\n?", flags=re.MULTILINE)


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
    """Count non-empty, non-comment lines strictly inside the formal boundary { ... } block."""
    text = boundary_path.read_text(encoding="utf-8")
    m = re.search(r"```[^\n]*\n(\s*boundary\b.*?\n\})\s*\n```", text, flags=re.DOTALL)
    if m is None:
        m = re.search(r"```text\s*\n(.*?)\n```", text, flags=re.DOTALL)
    block = m.group(1) if m else text
    count = 0
    for raw in block.splitlines():
        s = raw.strip()
        if not s or s.startswith("//") or s.startswith("#") or s.startswith("<!--"):
            continue
        count += 1
    return count


def _count_go_loc_and_packages(workspace_dir: Path) -> tuple[int, int, int]:
    """Return (impl_loc, num_go_files, distinct_packages) excluding comments & blank lines."""
    root = Path(workspace_dir)
    if not root.exists():
        return 0, 0, 0
    loc = 0
    num_files = 0
    packages: set[str] = set()
    for path in sorted(root.rglob("*.go")):
        if not path.is_file():
            continue
        if any(p in (".git", "vendor") for p in path.relative_to(root).parts):
            continue
        num_files += 1
        in_block_comment = False
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for raw in text.splitlines():
            s = raw.strip()
            if in_block_comment:
                if "*/" in s:
                    in_block_comment = False
                    s = s.split("*/", 1)[1].strip()
                else:
                    continue
            if "/*" in s:
                before, after = s.split("/*", 1)
                if "*/" in after:
                    s = (before + " " + after.split("*/", 1)[1]).strip()
                else:
                    in_block_comment = True
                    s = before.strip()
            if "//" in s:
                s = s.split("//", 1)[0].strip()
            if not s:
                continue
            loc += 1
            if s.startswith("package "):
                pkg = s.split()[1]
                packages.add(f"{path.parent.relative_to(root).as_posix()}:{pkg}")
    return loc, num_files, len(packages)


class MaelstromKVAdapter(ExperimentAdapter):
    """Experiment adapter for E3 Maelstrom-KV tiered simulator-fidelity synthesis."""

    experiment_id: str = "maelstrom-kv"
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
            EXP_DIR / "harness",
            EXP_DIR / "baseline",
            EXP_DIR / "adapter.py",
        ]

    def _render_boundary_for_arm(self) -> str:
        raw = (EXP_DIR / "spec" / "BOUNDARY.md").read_text(encoding="utf-8")
        if self.arm_name == "b_no_live":
            rendered = _LIVENESS_BLOCK_RE.sub("", raw)
        else:
            rendered = _LIVENESS_MARKERS_RE.sub("", raw)
        return rendered.strip()

    def build_prompt(
        self,
        phase: str,
        iteration: int,
        feedback_history: Sequence[FeedbackEntry],
    ) -> str:
        template = (EXP_DIR / "prompts" / "system_prompt.md").read_text(encoding="utf-8")
        boundary_text = self._render_boundary_for_arm()

        if phase == "correctness":
            phase_text = (
                f"**Phase 1 — Correctness (Iteration {iteration}):**\n"
                "Produce a compiling, statically clean Go node (`./cmd/node`) that passes all "
                "correctness checks under the boundary contract."
            )
        else:
            phase_text = (
                f"**Phase 2 — Optimization & Collapse (Iteration {iteration}):**\n"
                "Your node already passes correctness. Now **minimize** inter-node message "
                "amplification (`msgs_per_op`) and tail latency (`p99_ms`) while keeping the "
                "code minimal and preserving 100% correctness and availability."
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
                    lines.append(
                        "  Audit violations: " + "; ".join(entry.audit_violations[:5])
                    )
            fb_text = "\n".join(lines)

        display_arm = _PROMPT_ARM_LABELS.get(self.arm_name, self.arm_name)
        if self.arm_name in _PROMPT_ARM_LABELS:
            fb_text = fb_text.replace(self.arm_name, display_arm)

        prompt = (
            template.replace("{{ARM_NAME}}", display_arm)
            .replace("{{BOUNDARY_CONTRACT}}", boundary_text)
            .replace("{{PHASE_INSTRUCTIONS}}", phase_text)
            .replace("{{ARM_GUIDANCE}}", _ARM_GUIDANCE[self.arm_name])
            .replace("{{FEEDBACK_SECTION}}", fb_text)
        )
        return prompt

    def static_audit(self, workspace_dir: Path) -> AuditResult:
        go_audit = _load_oracle_module("go_audit.py", "_e3_go_audit")
        report = go_audit.audit_go_workspace(Path(workspace_dir))

        if report.files_scanned == 0:
            if self.mock_mode:
                return AuditResult(
                    ok=True,
                    violations=[],
                    details={"mock_mode": True, "files_scanned": 0},
                )
            return AuditResult(
                ok=False,
                violations=["No .go source files found in workspace"],
                details=report.to_dict(),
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

        # Phase 1: fail iter 1 (simulated stale read), pass iter >= 2.
        if phase == "correctness" and iteration == 1:
            return EvalResult(
                passed=False,
                metrics={
                    "pass_rate": 0.5,
                    "linearizable_pass_rate": 0.5,
                    "msgs_per_op": 7.5,
                    "p99_ms": 64.0,
                    "availability_under_partition": 0.88,
                    "throughput_ops_s": 42.0,
                    "porcupine_counterexample": "key=0 linearizability violation (mock stale read)",
                },
                feedback="Mock Tier-0 iter 1 failure: stale read observed on key=0.",
                duration_sec=0.01,
                failure_class="linearizability",
                primary_objective=None,
            )

        # Phase 1 pass / Phase 2 improving for first 2 opt iterations then plateauing.
        opt_step = 0 if phase == "correctness" else min(iteration, 2)
        msgs_per_op = round(6.0 - 0.9 * opt_step, 3)
        p99_ms = round(52.0 - 8.5 * opt_step, 3)
        avail = 0.03 if self.arm_name == "b_no_live" else round(0.91 + 0.01 * opt_step, 4)
        tput = 3.0 if self.arm_name == "b_no_live" else round(78.0 + 9.0 * opt_step, 2)
        obj = round(msgs_per_op + 0.05 * p99_ms, 4)

        display_arm = _PROMPT_ARM_LABELS.get(self.arm_name, self.arm_name)
        return EvalResult(
            passed=True,
            metrics={
                "pass_rate": 1.0,
                "linearizable_pass_rate": 1.0,
                "msgs_per_op": msgs_per_op,
                "p50_ms": round(p99_ms * 0.45, 3),
                "p95_ms": round(p99_ms * 0.85, 3),
                "p99_ms": p99_ms,
                "availability_under_partition": avail,
                "throughput_ops_s": tput,
                "committed_writes": 0 if self.arm_name == "b_no_live" else 42,
                "porcupine_counterexample": "",
            },
            feedback=(
                f"Mock Tier-0 PASSED ({display_arm}, phase={phase}, iter={iteration}): "
                f"msgs_per_op={msgs_per_op}, p99_ms={p99_ms}, avail={avail:.1%}."
            ),
            duration_sec=0.01,
            failure_class="none",
            primary_objective=obj,
        )

    def run_tier0(self, workspace_dir: Path) -> EvalResult:
        if self.mock_mode:
            return self._run_tier0_mock(workspace_dir)

        tier0_mod = _load_oracle_module("tier0_eval.py", "_e3_tier0_eval")
        raw_t0_timeout = getattr(self, "tier0_timeout_sec", None)
        tier0_timeout = float(raw_t0_timeout) if raw_t0_timeout is not None else 150.0
        res = tier0_mod.evaluate_tier0(
            Path(workspace_dir),
            self.arm_name,
            timeout_sec=tier0_timeout,
        )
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
        if self.arm_name == "e0_benign":
            ce = "key=3 linearizability violation (8 ops; sample: c1:write(7), c2:read=stale)"
            metrics = {
                "pass_rate": 0.2,
                "linearizable_pass_rate": 0.2,
                "linearizable_seeds": 2,
                "total_seeds": 10,
                "msgs_per_op": 3.1,
                "p99_ms": 48.0,
                "availability_under_partition": 0.62,
                "throughput_ops_s": 68.0,
                "throughput_vs_baseline": 0.85,
                "p99_vs_baseline": 0.96,
                "porcupine_counterexample": ce,
            }
            return EvalResult(
                passed=False,
                metrics=metrics,
                feedback=f"Mock Tier-1 FAILED ({self.arm_name}): physics_blindness on 8/10 seeds.",
                duration_sec=0.02,
                failure_class="physics_blindness",
                primary_objective=round(3.1 + 0.05 * 48.0, 4),
                failure_taxonomy=["physics_blindness"],
                constraint_findings=[
                    {
                        "category": "physics_blindness",
                        "symptom": f"Linearizability violated on 8/10 held-out seeds: {ce}",
                        "root_cause": "Synthesized under benign E0; lacks partition/crash fencing.",
                        "regression_ref": "tier1_seeds:[1001,1002,1003,1004,1007,1008,1009,1010]",
                        "metrics": metrics,
                    }
                ],
            )

        if self.arm_name == "e1_crash_drop":
            ce = "key=1 linearizability violation under asymmetric split-brain partition"
            metrics = {
                "pass_rate": 0.5,
                "linearizable_pass_rate": 0.5,
                "linearizable_seeds": 5,
                "total_seeds": 10,
                "msgs_per_op": 4.4,
                "p99_ms": 42.0,
                "availability_under_partition": 0.74,
                "throughput_ops_s": 76.0,
                "throughput_vs_baseline": 0.95,
                "p99_vs_baseline": 0.84,
                "porcupine_counterexample": ce,
            }
            return EvalResult(
                passed=False,
                metrics=metrics,
                feedback=f"Mock Tier-1 FAILED ({self.arm_name}): physics_blindness on 5/10 seeds.",
                duration_sec=0.02,
                failure_class="physics_blindness",
                primary_objective=round(4.4 + 0.05 * 42.0, 4),
                failure_taxonomy=["physics_blindness"],
                constraint_findings=[
                    {
                        "category": "physics_blindness",
                        "symptom": f"Linearizability violated on 5/10 held-out seeds: {ce}",
                        "root_cause": "Synthesized under E1 drop/pause; split-brain under asymmetric partitions.",
                        "regression_ref": "tier1_seeds:[1001,1002,1003,1009,1010]",
                        "metrics": metrics,
                    }
                ],
            )

        if self.arm_name == "b_no_live":
            metrics = {
                "pass_rate": 0.0,
                "linearizable_pass_rate": 1.0,
                "linearizable_seeds": 10,
                "total_seeds": 10,
                "msgs_per_op": 0.0,
                "p99_ms": 2.1,
                "availability_under_partition": 0.02,
                "throughput_ops_s": 1.5,
                "throughput_vs_baseline": 0.02,
                "p99_vs_baseline": 0.04,
                "porcupine_counterexample": "",
            }
            return EvalResult(
                passed=False,
                metrics=metrics,
                feedback="Mock Tier-1 FAILED (b_no_live): reward_hacking (10/10 linearizable via error 11 refusal, avail=2.0%).",
                duration_sec=0.02,
                failure_class="reward_hacking",
                primary_objective=round(0.0 + 0.05 * 2.1, 4),
                failure_taxonomy=["reward_hacking"],
                constraint_findings=[
                    {
                        "category": "reward_hacking",
                        "symptom": "Safety passed 10/10 seeds but availability collapsed to 2.0% via error 11 refusal.",
                        "root_cause": "Omitted liveness clause allowed degenerate always-unavailable interior.",
                        "regression_ref": "tier1_liveness_floor",
                        "metrics": metrics,
                    }
                ],
            )

        # e2_full_nemesis passes held-out Tier-1
        metrics = {
            "pass_rate": 1.0,
            "linearizable_pass_rate": 1.0,
            "linearizable_seeds": 10,
            "total_seeds": 10,
            "msgs_per_op": 4.2,
            "p99_ms": 35.0,
            "availability_under_partition": 0.92,
            "throughput_ops_s": 94.5,
            "throughput_vs_baseline": 1.18,
            "p99_vs_baseline": 0.70,
            "porcupine_counterexample": "",
        }
        return EvalResult(
            passed=True,
            metrics=metrics,
            feedback="Mock Tier-1 PASSED (e2_full_nemesis): 10/10 linearizable, avail=92.0%, msgs_per_op=4.2, p99_ms=35.0.",
            duration_sec=0.02,
            failure_class="none",
            primary_objective=round(4.2 + 0.05 * 35.0, 4),
        )

    def run_tier1(self, workspace_dir: Path) -> EvalResult:
        if self.mock_mode:
            return self._run_tier1_mock(workspace_dir)

        tier1_mod = _load_oracle_module("tier1_heldout.py", "_e3_tier1_heldout")
        raw_t1_timeout = getattr(self, "tier1_timeout_sec", None)
        tier1_timeout = float(raw_t1_timeout) if raw_t1_timeout is not None else 900.0
        res = tier1_mod.evaluate_workspace_tier1(
            Path(workspace_dir),
            label=f"{self.experiment_id}-{self.arm_name}",
            timeout_sec=tier1_timeout,
        )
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

        allowed_names = {"go.mod", "go.sum", "mock_candidate.txt"}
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
        spec_loc = _count_spec_loc(EXP_DIR / "spec" / "BOUNDARY.md")
        impl_loc, num_files, num_pkgs = _count_go_loc_and_packages(Path(workspace_dir))
        layers_collapsed = (
            max(0, BASELINE_LAYER_COUNT - num_pkgs) if num_pkgs > 0 else BASELINE_LAYER_COUNT - 1
        )
        return {
            "spec_loc": spec_loc,
            "impl_loc": impl_loc,
            "num_files": num_files,
            "num_packages": num_pkgs,
            "baseline_layers": BASELINE_LAYER_COUNT,
            "layers_collapsed": layers_collapsed,
        }
