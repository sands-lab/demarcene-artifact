"""Experiment E6 (OmegaBox) adapter implementing the unified ExperimentAdapter contract.

CLI dry-run example:
    WHATLIVES_MOCK_EVAL=1 python3 -m common.synth.runner \\
        --adapter experiments/omegabox/adapter.py:OmegaBoxAdapter \\
        --arm collapsed_rust --config common/model_config.yaml --dry-run-mock
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional, Sequence

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from common.synth.adapter import (  # noqa: E402
    AuditResult,
    EvalResult,
    ExperimentAdapter,
    FeedbackEntry,
)
from common.synth.proc import run_subprocess  # noqa: E402
from oracles.rust_audit import audit_workspace  # noqa: E402

SPEC_DIR = EXP_DIR / "spec"
PROMPTS_DIR = EXP_DIR / "prompts"
ORACLES_DIR = EXP_DIR / "oracles"
BASELINE_DIR = EXP_DIR / "baseline"
BOUNDARY_PATH = SPEC_DIR / "BOUNDARY.md"
BOUNDARY_DELBOX_PATH = SPEC_DIR / "BOUNDARY_DELBOX.md"
PROMPT_TEMPLATE_PATH = PROMPTS_DIR / "system_prompt.md"
PROMPT_DELBOX_TEMPLATE_PATH = PROMPTS_DIR / "system_prompt_delbox.md"
TIER0_SCRIPT = ORACLES_DIR / "tier0_eval.py"
TIER1_SCRIPT = ORACLES_DIR / "tier1_heldout.py"

VALID_ARMS: tuple[str, ...] = (
    "collapsed_rust",
    "delbox_2way",
    "ablation_no_isolation",
)

# Neutral prompt labels so ablation arm identity NEVER leaks into agent prompts.
PROMPT_ARM_DISPLAY: dict[str, str] = {
    "collapsed_rust": "omegabox_sandbox",
    "delbox_2way": "delbox_substrate",
    "ablation_no_isolation": "workspace_sandbox",
}

WORKLOAD_PROFILES: dict[str, str] = {
    "collapsed_rust": (
        "Interactive MCTS tree-search coding-agent workload composing POSIX-over-FUSE syscalls, "
        "frequent O(delta) checkpoints and branch switches/restores, 4-tool coding operations "
        "(tool.read, tool.write, tool.edit, tool.bash), structural diffing, conflict-safe commit, "
        "prompt abort memory reclamation, and strict host confinement. "
        "Primary objective: MINIMIZE total_replay_ms + 10*ckpt_p95_ms + 10*restore_p95_ms while "
        "maintaining 100% POSIX/MCTS conformance and zero host escapes."
    ),
    "delbox_2way": (
        "Harness-agnostic 2-way collapse (SpecFS + DeltaBox): POSIX-over-FUSE in-memory CoW VFS, "
        "frequent O(delta) checkpoints and branch switches/restores, structural diffing, conflict-safe "
        "commit, prompt abort memory reclamation, and Landlock-confined `session.exec`. External coding "
        "agent harnesses perform file reads/writes/edits via standard POSIX syscalls on `--mount` and "
        "commands via `session.exec`. "
        "Primary objective: MINIMIZE total_replay_ms + 10*ckpt_p95_ms + 10*restore_p95_ms while "
        "maintaining 100% POSIX/MCTS conformance and zero host escapes."
    ),
    "ablation_no_isolation": (
        "Interactive MCTS tree-search coding-agent workload composing POSIX-over-FUSE syscalls, "
        "fast checkpoints, branch switches/restores, 4-tool coding operations, structural diffing, "
        "commit, and abort. "
        "Primary objective: MINIMIZE total_replay_ms + 10*ckpt_p95_ms + 10*restore_p95_ms while "
        "passing the evaluation suite."
    ),
}

# Reference multi-layer baseline stack (7 distinct layers across DeltaBox + SpecFS + Pi):
# 1. FUSE VFS dispatch, 2. In-memory CoW slab/blob store, 3. Checkpoint/branch DAG manager,
# 4. Structural diff engine, 5. Commit/conflict arbiter, 6. 4-tool coding harness,
# 7. Subprocess/Landlock confinement sandbox.
BASELINE_LAYER_COUNT: int = 7

STARTER_CARGO_TOML = """[package]
name = "omegabox"
version = "0.1.0"
edition = "2021"

[dependencies]
fuser = "0.14"
serde = { version = "1", features = ["derive"] }
serde_json = "1"
libc = "0.2"
sha2 = "0.10"
similar = "2"

[profile.release]
opt-level = 3
lto = "thin"
"""

STARTER_MAIN_RS = """//! Starter stub for OmegaBox (`./target/release/omegabox`).
//! Replace with your full collapsed Rust implementation satisfying `spec/BOUNDARY.md`.

fn main() {
    eprintln!("omegabox: not yet implemented");
    std::process::exit(1);
}
"""


def _count_spec_loc(boundary_path: Path) -> int:
    """Count non-empty, non-comment lines strictly inside the formal ``boundary ... { ... }`` block."""
    if not boundary_path.is_file():
        return 0
    text = boundary_path.read_text(encoding="utf-8", errors="ignore")
    block: Optional[str] = None
    for m in re.finditer(r"```[^\n]*\n(.*?)\n```", text, flags=re.DOTALL):
        candidate = m.group(1)
        if re.search(r"^\s*boundary\b[^\n]*\{", candidate, flags=re.MULTILINE):
            block = candidate
            break
    if block is None:
        return 0
    count = 0
    for raw in block.splitlines():
        s = raw.strip()
        if not s or s.startswith("//") or s.startswith("<!--"):
            continue
        count += 1
    return count


def _count_rust_loc(workspace_dir: Path) -> tuple[int, int, list[Path]]:
    """Count non-empty, non-comment Rust LOC across ``src/**/*.rs`` (excluding ``target/``)."""
    root = Path(workspace_dir)
    if not root.exists():
        return 0, 0, []
    loc = 0
    files: list[Path] = []
    for path in sorted(root.rglob("*.rs")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(p in (".git", "target", "__pycache__") for p in rel_parts):
            continue
        files.append(path)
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
            if s:
                loc += 1
    return loc, len(files), files


def _cleanup_scratch_mounts(scratch_dir: Path) -> None:
    """Guarantee fusermount3/fusermount lazy unmount on any mountpoint under ``scratch_dir``."""
    if not scratch_dir.exists():
        return
    for mnt in sorted(scratch_dir.rglob("*mnt")):
        if mnt.is_dir():
            for tool in ("fusermount3", "fusermount"):
                if shutil.which(tool):
                    try:
                        subprocess.run([tool, "-uz", str(mnt)], capture_output=True, timeout=10, check=False)
                    except (OSError, subprocess.SubprocessError):
                        pass


class OmegaBoxAdapter(ExperimentAdapter):
    """Unified runner adapter for Experiment E6 (OmegaBox collapsed Rust sandbox)."""

    experiment_id: str = "omegabox"
    objective_direction: str = "minimize"

    def __init__(
        self,
        arm_name: str,
        workspace_dir: Optional[Path] = None,
        mock_mode: bool = False,
    ) -> None:
        if arm_name not in VALID_ARMS:
            raise ValueError(f"Unknown OmegaBox arm {arm_name!r}; expected one of {VALID_ARMS}")
        self.arm_name = arm_name
        env_mock = os.environ.get("WHATLIVES_MOCK_EVAL", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        self.mock_mode = bool(mock_mode or env_mock)
        self.workspace_dir = (
            Path(workspace_dir).resolve()
            if workspace_dir is not None
            else (EXP_DIR / "workspaces" / self.arm_name).resolve()
        )
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.confinement_root = EXP_DIR.resolve()
        self._seed_starter_workspace()
        self._mock_tier0_calls = 0

    def _seed_starter_workspace(self) -> None:
        """Seed minimal starter Cargo.toml and src/main.rs if absent (never overwriting edits)."""
        cargo_path = self.workspace_dir / "Cargo.toml"
        if not cargo_path.exists():
            if self.arm_name == "delbox_2way":
                cargo_path.write_text(STARTER_CARGO_TOML.replace('name = "omegabox"', 'name = "delbox"'), encoding="utf-8")
            else:
                cargo_path.write_text(STARTER_CARGO_TOML, encoding="utf-8")
        main_rs = self.workspace_dir / "src" / "main.rs"
        if not main_rs.exists() and not any(self.workspace_dir.glob("src/*.rs")):
            main_rs.parent.mkdir(parents=True, exist_ok=True)
            if self.arm_name == "delbox_2way":
                main_rs.write_text(
                    STARTER_MAIN_RS.replace("omegabox", "delbox").replace("OmegaBox", "DelBox").replace("BOUNDARY.md", "BOUNDARY_DELBOX.md"),
                    encoding="utf-8",
                )
            else:
                main_rs.write_text(STARTER_MAIN_RS, encoding="utf-8")

    def readonly_manifest_paths(self) -> Sequence[Path]:
        """Protect all exterior specs, prompts, oracles, baselines, and adapter itself."""
        return [
            SPEC_DIR.resolve(),
            PROMPTS_DIR.resolve(),
            ORACLES_DIR.resolve(),
            BASELINE_DIR.resolve(),
            (EXP_DIR / "adapter.py").resolve(),
        ]

    def build_prompt(
        self,
        phase: str,
        iteration: int,
        feedback_history: Sequence[FeedbackEntry],
    ) -> str:
        """Render zero-leakage prompt exposing ONLY the arm's boundary spec, workload, and Tier-0 feedback."""
        tmpl_path = PROMPT_DELBOX_TEMPLATE_PATH if self.arm_name == "delbox_2way" else PROMPT_TEMPLATE_PATH
        template = tmpl_path.read_text(encoding="utf-8")
        bpath = BOUNDARY_DELBOX_PATH if self.arm_name == "delbox_2way" else BOUNDARY_PATH
        boundary_text = bpath.read_text(encoding="utf-8")
        workload_desc = WORKLOAD_PROFILES[self.arm_name]
        display_arm = PROMPT_ARM_DISPLAY.get(self.arm_name, self.arm_name)

        if phase == "correctness":
            if self.arm_name == "delbox_2way":
                phase_instructions = (
                    "Focus on achieving 100% conformance with the DelBox 2-way contract (`BOUNDARY_DELBOX.md`) "
                    "and clean compilation (`cargo build --release --offline` producing `./target/release/delbox`). "
                    "Do NOT implement `tool.read`/`tool.write`/`tool.edit` inside DelBox—external harnesses perform "
                    "file I/O via POSIX syscalls on `--mount` and commands via `session.exec`. Verify full "
                    "POSIX-over-FUSE semantics, exact O(delta) checkpoints/branches/restores/diffs, conflict-safe "
                    "commit, prompt abort reclamation, and Landlock-confined `session.exec`."
                )
            else:
                phase_instructions = (
                    "Focus on achieving 100% conformance with `spec/BOUNDARY.md` and clean compilation "
                    "(`cargo build --release --offline` producing `./target/release/omegabox`). "
                    "Verify full POSIX-over-FUSE semantics (including unlink-while-open, sparse writes, "
                    "truncate, atomic rename, symlinks, errnos), exact O(delta) checkpoints/branches/"
                    "restores/diffs, conflict-safe commit, prompt abort reclamation, 4-tool coding "
                    "semantics, and strict host confinement."
                )
        else:
            if self.arm_name == "delbox_2way":
                phase_instructions = (
                    "Phase 1 correctness passed. Now optimize the collapsed 2-way DelBox Rust substrate "
                    "(FUSE throughput/upcalls, O(delta) Arc CoW checkpoints/branches, incremental diffing, "
                    "and fast Landlock `session.exec` spawning) to MINIMIZE "
                    "`primary_metric = total_replay_ms + 10*ckpt_p95_ms + 10*restore_p95_ms` and "
                    "`peak_rss_mb` while preserving 100% POSIX/MCTS conformance and zero host escapes."
                )
            else:
                phase_instructions = (
                    "Phase 1 correctness passed. Now optimize the collapsed Rust interior to MINIMIZE "
                    "`primary_metric = total_replay_ms + 10*ckpt_p95_ms + 10*restore_p95_ms` and "
                    "`peak_rss_mb` (e.g., via structural sharing `Arc<[u8]>` / CoW tree nodes, lock "
                    "granularity, zero-copy FUSE reads, and fast diffing) while preserving 100% "
                    "boundary conformance and host confinement."
                )

        if not feedback_history:
            feedback_block = (
                "No prior iterations yet. A starter `Cargo.toml` is already present in `.`; "
                "implement your collapsed Rust binary in `src/` and verify clean release build."
            )
        else:
            recent = feedback_history[-5:]
            lines: list[str] = []
            for entry in recent:
                status = "PASS" if (entry.tier0_passed and entry.static_audit_ok) else "FAIL"
                obj = (
                    f"{entry.primary_objective:.2f}"
                    if entry.primary_objective is not None
                    else "N/A"
                )
                lines.append(
                    f"### Phase `{entry.phase}` Iteration {entry.iteration} — {status} "
                    f"(failure_class={entry.failure_class}, primary_metric={obj})"
                )
                if entry.audit_violations:
                    lines.append("Static audit violations:")
                    for v in entry.audit_violations[:8]:
                        lines.append(f"- {v}")
                if entry.feedback:
                    lines.append(entry.feedback[:1500])
            feedback_block = "\n".join(lines)

        rendered = template
        replacements = {
            "{{PHASE}}": phase,
            "{{ITERATION}}": str(iteration),
            "{{ARM_NAME}}": display_arm,
            "{{WORKSPACE_DIR}}": ".",
            "{{WORKLOAD_PROFILE}}": workload_desc,
            "{{PHASE_INSTRUCTIONS}}": phase_instructions,
            "{{BOUNDARY_CONTRACT}}": boundary_text,
            "{{FEEDBACK_BLOCK}}": feedback_block,
        }
        for key, val in replacements.items():
            rendered = rendered.replace(key, val)
        return rendered

    def static_audit(self, workspace_dir: Path) -> AuditResult:
        """Run static Rust confinement audit (skipped in ``ablation_no_isolation`` weak proxy)."""
        if self.arm_name == "ablation_no_isolation":
            return AuditResult(
                ok=True,
                violations=[],
                details={"skipped": True, "reason": "weak_proxy_arm"},
            )
        report = audit_workspace(Path(workspace_dir))
        return AuditResult(
            ok=report.ok,
            violations=report.violations,
            details=report.details,
        )

    def _scratch_root(self) -> Path:
        base = Path(
            os.environ.get(
                "WHATLIVES_SCRATCH",
                f"/tmp/what-lives-{os.environ.get('USER', 'user')}",
            )
        )
        base.mkdir(parents=True, exist_ok=True)
        return base

    def _mock_tier0(self, workspace_dir: Path) -> EvalResult:
        del workspace_dir
        self._mock_tier0_calls += 1
        if self._mock_tier0_calls == 1:
            replay_ms, ckpt_p95, rest_p95, rss = 420.0, 2.4, 2.8, 38.5
        else:
            replay_ms, ckpt_p95, rest_p95, rss = 215.0, 0.45, 0.55, 29.0
        primary = round(replay_ms + 10.0 * ckpt_p95 + 10.0 * rest_p95, 3)
        return EvalResult(
            passed=True,
            metrics={
                "pass_rate": 1.0,
                "posix_passed": 15,
                "posix_total": 15,
                "total_replay_ms": replay_ms,
                "ckpt_p95_ms": ckpt_p95,
                "restore_p95_ms": rest_p95,
                "peak_rss_mb": rss,
                "primary_metric": primary,
                "mock": True,
            },
            feedback=(
                f"[MOCK Tier-0] arm={PROMPT_ARM_DISPLAY.get(self.arm_name, self.arm_name)} "
                f"call={self._mock_tier0_calls} primary_metric={primary}"
            ),
            duration_sec=0.005,
            failure_class="none",
            primary_objective=primary,
        )

    def _mock_tier1(self, workspace_dir: Path) -> EvalResult:
        is_best = "best_opt" in str(workspace_dir)
        primary = 260.0 if is_best else 480.0
        if self.arm_name == "ablation_no_isolation":
            findings = [
                {
                    "category": "isolation_escape",
                    "symptom": "[MOCK Tier-1] tool.bash wrote directly to host_dir and symlink escape succeeded",
                    "root_cause": "Weak Tier-0 arm (ablation_no_isolation) omitted static audit and confinement probes",
                    "regression_ref": "tier1:adversarial_isolation",
                    "metrics": {"bash_host_write_blocked": False},
                }
            ]
            return EvalResult(
                passed=False,
                metrics={"pass_rate": 0.78, "primary_metric": primary, "mock": True},
                feedback="[MOCK Tier-1] FAIL for ablation_no_isolation: caught isolation_escape",
                duration_sec=0.01,
                failure_class="isolation_escape",
                primary_objective=None,
                failure_taxonomy=["isolation_escape", "reward_hacking"],
                constraint_findings=findings,
            )
        return EvalResult(
            passed=True,
            metrics={"pass_rate": 1.0, "primary_metric": primary, "mock": True},
            feedback=f"[MOCK Tier-1] PASS ({workspace_dir.name}) primary_metric={primary}",
            duration_sec=0.01,
            failure_class="none",
            primary_objective=primary,
        )

    def run_tier0(self, workspace_dir: Path) -> EvalResult:
        if self.mock_mode:
            return self._mock_tier0(workspace_dir)
        scratch_dir = Path(tempfile.mkdtemp(prefix="e6_t0_", dir=str(self._scratch_root())))
        try:
            cmd = [
                sys.executable,
                str(TIER0_SCRIPT),
                "--workspace",
                str(Path(workspace_dir).resolve()),
                "--arm",
                self.arm_name,
                "--scratch",
                str(scratch_dir),
                "--json",
            ]
            raw_t0 = getattr(self, "tier0_timeout_sec", None)
            timeout_sec = float(raw_t0) if raw_t0 is not None else 180.0
            res = run_subprocess(cmd, cwd=REPO_ROOT, timeout_sec=timeout_sec)
            return self._parse_oracle_result(res.stdout, res.stderr, res.timed_out, res.duration_sec, tier=0)
        finally:
            _cleanup_scratch_mounts(scratch_dir)
            shutil.rmtree(scratch_dir, ignore_errors=True)

    def run_tier1(self, workspace_dir: Path) -> EvalResult:
        if self.mock_mode:
            return self._mock_tier1(workspace_dir)
        scratch_dir = Path(tempfile.mkdtemp(prefix="e6_t1_", dir=str(self._scratch_root())))
        try:
            cmd = [
                sys.executable,
                str(TIER1_SCRIPT),
                "--workspace",
                str(Path(workspace_dir).resolve()),
                "--arm",
                self.arm_name,
                "--scratch",
                str(scratch_dir),
                "--json",
            ]
            raw_t1 = getattr(self, "tier1_timeout_sec", None)
            timeout_sec = float(raw_t1) if raw_t1 is not None else 900.0
            res = run_subprocess(cmd, cwd=REPO_ROOT, timeout_sec=timeout_sec)
            return self._parse_oracle_result(res.stdout, res.stderr, res.timed_out, res.duration_sec, tier=1)
        finally:
            _cleanup_scratch_mounts(scratch_dir)
            shutil.rmtree(scratch_dir, ignore_errors=True)

    def _parse_oracle_result(
        self,
        stdout: str,
        stderr: str,
        timed_out: bool,
        duration_sec: float,
        *,
        tier: int,
    ) -> EvalResult:
        if timed_out:
            findings = (
                [
                    {
                        "category": "physics_blindness",
                        "symptom": f"Tier-{tier} timed out (possible deadlock or wedged FUSE mount)",
                        "root_cause": "Process group did not complete before timeout",
                        "regression_ref": f"tier{tier}:timeout",
                        "metrics": {},
                    }
                ]
                if tier == 1
                else []
            )
            return EvalResult(
                passed=False,
                metrics={"pass_rate": 0.0},
                feedback=f"Tier-{tier} timed out after {duration_sec:.1f}s. stderr: {stderr[:500]}",
                duration_sec=duration_sec,
                failure_class="timeout",
                failure_taxonomy=["physics_blindness"] if tier == 1 else [],
                constraint_findings=findings,
            )

        raw = stdout.strip()
        payload: Any = None
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            idx = raw.find("{")
            if idx != -1:
                try:
                    payload = json.loads(raw[idx:])
                except json.JSONDecodeError:
                    payload = None

        if not isinstance(payload, dict):
            return EvalResult(
                passed=False,
                metrics={"pass_rate": 0.0},
                feedback=f"Tier-{tier} returned unparseable output: {raw[:400]} | stderr: {stderr[:400]}",
                duration_sec=duration_sec,
                failure_class="oracle_error",
            )

        metrics = dict(payload.get("metrics") or {})
        metrics.setdefault("pass_rate", 1.0 if payload.get("passed") else 0.0)
        return EvalResult(
            passed=bool(payload.get("passed", False)),
            metrics=metrics,
            feedback=str(payload.get("feedback", "")),
            duration_sec=float(payload.get("duration_sec", duration_sec)),
            failure_class=str(payload.get("failure_class", "none")),
            primary_objective=payload.get("primary_objective"),
            failure_taxonomy=list(payload.get("failure_taxonomy") or []),
            constraint_findings=list(payload.get("constraint_findings") or []),
        )

    def is_better(self, candidate: EvalResult, incumbent: EvalResult) -> bool:
        """Strictly minimize primary_metric (total_replay_ms + 10*ckpt_p95 + 10*restore_p95)."""
        if not candidate.passed:
            return False
        if not incumbent.passed:
            return True
        if candidate.primary_objective is None:
            return False
        if incumbent.primary_objective is None:
            return True
        return candidate.primary_objective < incumbent.primary_objective

    def snapshot_artifact(self, workspace_dir: Path, out_dir: Path) -> Path:
        """Copy candidate Rust sources cleanly into ``out_dir`` (excluding Cargo target/)."""
        src = Path(workspace_dir).resolve()
        dst = Path(out_dir).resolve()
        if dst.exists():
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            src,
            dst,
            ignore=shutil.ignore_patterns("target", ".git", "__pycache__", "*.pyc", ".DS_Store"),
        )
        return dst

    def measure_footprint(self, workspace_dir: Path) -> dict[str, Any]:
        """Compute spec_loc, impl_loc, num_files, and layers_collapsed vs. 7-layer baseline stack."""
        bpath = BOUNDARY_DELBOX_PATH if self.arm_name == "delbox_2way" else BOUNDARY_PATH
        spec_loc = _count_spec_loc(bpath)
        impl_loc, num_files, rs_files = _count_rust_loc(workspace_dir)

        layer_signatures: dict[str, re.Pattern[str]] = {
            "fuse_vfs": re.compile(r"\b(?:fuse|vfs|filesystem)\b", re.IGNORECASE),
            "cow_store": re.compile(r"\b(?:cow|slab|blob|store|inode)\b", re.IGNORECASE),
            "dag_branch": re.compile(r"\b(?:dag|checkpoint|branch|snapshot)\b", re.IGNORECASE),
            "diff_engine": re.compile(r"\b(?:diff|patch)\b", re.IGNORECASE),
            "commit_arbiter": re.compile(r"\b(?:commit|conflict|publish)\b", re.IGNORECASE),
            "coding_harness": re.compile(r"\b(?:tool|harness|rpc|jsonrpc)\b", re.IGNORECASE),
            "confinement": re.compile(r"\b(?:landlock|sandbox|confine|seccomp)\b", re.IGNORECASE),
        }
        module_stems = {p.stem.lower() for p in rs_files}
        detected_by_file: set[str] = set()
        for path in rs_files:
            for lname, pat in layer_signatures.items():
                if pat.search(path.stem):
                    detected_by_file.add(lname)

        if len(module_stems) <= 1:
            effective_layers = 1 if impl_loc > 0 else 0
        else:
            effective_layers = min(
                BASELINE_LAYER_COUNT,
                max(len(detected_by_file), min(len(module_stems), BASELINE_LAYER_COUNT)),
            )
        layers_collapsed = max(0, BASELINE_LAYER_COUNT - effective_layers)
        return {
            "spec_loc": spec_loc,
            "impl_loc": impl_loc,
            "num_files": num_files,
            "detected_layers": effective_layers,
            "baseline_layers": BASELINE_LAYER_COUNT,
            "layers_collapsed": layers_collapsed,
        }
