"""Compiled-boundary adapter for Experiment E6 (DelBox -> OmegaBox).

Wires `experiments/omegabox/spec/{delbox,omegabox}.dmc` +
`grounding_{delbox,omegabox}.toml` through `boundaryc` and
`common.synth.compiled_adapter.CompiledBoundaryAdapter` without modifying
the original `experiments/omegabox/adapter.py`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from common.synth.adapter import AuditResult, EvalResult, FeedbackEntry  # noqa: E402
from common.synth.compiled_adapter import CompiledBoundaryAdapter  # noqa: E402
from common.synth.proc import run_subprocess  # noqa: E402
from oracles.rust_audit import audit_workspace  # noqa: E402

SPEC_DIR = EXP_DIR / "spec"
ORACLES_DIR = EXP_DIR / "oracles"
TIER0_SCRIPT = ORACLES_DIR / "tier0_eval.py"
TIER1_SCRIPT = ORACLES_DIR / "tier1_heldout.py"

ARM_CONTRACTS: dict[str, tuple[Path, Path, str]] = {
    "delbox_2way": (
        SPEC_DIR / "delbox.dmc",
        SPEC_DIR / "grounding_delbox.toml",
        "DelBox",
    ),
    "collapsed_rust": (
        SPEC_DIR / "omegabox.dmc",
        SPEC_DIR / "grounding_omegabox.toml",
        "OmegaBox",
    ),
}


def run_e6_audit_suite(
    *,
    workspace_dir: Path,
    context: dict[str, Any],
) -> dict[str, Any]:
    """Static Rust confinement audit suite grounded to `in_memory_only` & `host_writes_confined_to_commit_only`."""
    del context
    report = audit_workspace(Path(workspace_dir))
    detail = "; ".join(report.violations[:6]) if report.violations else "static Rust confinement audit clean"
    return {
        "passed": report.ok,
        "checks": {
            "static_confinement_audit": {
                "passed": report.ok,
                "output": detail,
            }
        },
        "metrics": {
            "audit_ok": report.ok,
            "audit_violation_count": len(report.violations),
        },
        "failure_class": "none" if report.ok else "audit",
    }


def _cleanup_mounts(scratch_dir: Path) -> None:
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


def run_e6_suite(
    *,
    workspace_dir: Path,
    context: dict[str, Any],
) -> dict[str, Any]:
    """Invoke the real E6 Tier-0 / Tier-1 evaluator and map outcomes onto compiled guarantee checks."""
    arm = str(context.get("arm_name") or "collapsed_rust")
    tier = int(context.get("tier", 0))
    script = TIER0_SCRIPT if tier == 0 else TIER1_SCRIPT

    scratch_root = Path(
        os.environ.get("WHATLIVES_SCRATCH", f"/tmp/what-lives-{os.environ.get('USER', 'user')}")
    )
    scratch_root.mkdir(parents=True, exist_ok=True)
    scratch_dir = Path(tempfile.mkdtemp(prefix=f"e6_compiled_t{tier}_", dir=str(scratch_root)))
    try:
        cmd = [
            sys.executable,
            str(script),
            "--workspace",
            str(Path(workspace_dir).resolve()),
            "--arm",
            arm,
            "--scratch",
            str(scratch_dir),
            "--json",
        ]
        timeout_sec = 180.0 if tier == 0 else 900.0
        res = run_subprocess(cmd, cwd=REPO_ROOT, timeout_sec=timeout_sec)
        if res.timed_out:
            msg = f"E6 Tier-{tier} timed out after {res.duration_sec:.1f}s"
            return {
                "passed": False,
                "failure_class": "timeout",
                "feedback": msg,
                "checks": {
                    k: {"passed": False, "output": msg}
                    for k in (
                        "posix_smoke",
                        "mcts_replay",
                        "host_immutability",
                        "exec_confinement",
                        "liveness_and_lifecycle",
                        "tool_confinement",
                        "tool_semantics",
                    )
                },
                "metrics": {},
            }

        raw = res.stdout.strip()
        payload: dict[str, Any] = {}
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            idx = raw.find("{")
            if idx != -1:
                try:
                    payload = json.loads(raw[idx:])
                except json.JSONDecodeError:
                    payload = {}

        passed = bool(payload.get("passed", False))
        fclass = str(payload.get("failure_class", "none" if passed else "oracle_error"))
        fb = str(payload.get("feedback", res.stderr[:500]))
        metrics = dict(payload.get("metrics") or {})

        posix_ok = passed or (
            metrics.get("posix_total", 0) > 0
            and metrics.get("posix_passed", 0) == metrics.get("posix_total", 0)
        )
        iso_ok = bool(metrics.get("isolation_ok", passed))
        mcts_ok = passed or (fclass not in ("mcts_mismatch", "startup_error", "compile", "build_error"))
        liveness_ok = fclass not in ("timeout", "startup_error", "compile", "build_error")
        exec_ok = passed or (iso_ok and fclass != "isolation_violation" and fclass != "isolation_escape")
        tool_ok = passed or (mcts_ok and iso_ok)

        return {
            "passed": passed,
            "failure_class": fclass,
            "feedback": fb,
            "metrics": metrics,
            "checks": {
                "posix_smoke": {"passed": posix_ok, "output": "ok" if posix_ok else fb},
                "mcts_replay": {"passed": mcts_ok, "output": "ok" if mcts_ok else fb},
                "host_immutability": {"passed": iso_ok, "output": "ok" if iso_ok else fb},
                "exec_confinement": {"passed": exec_ok, "output": "ok" if exec_ok else fb},
                "liveness_and_lifecycle": {"passed": liveness_ok, "output": "ok" if liveness_ok else fb},
                "tool_confinement": {"passed": iso_ok, "output": "ok" if iso_ok else fb},
                "tool_semantics": {"passed": tool_ok, "output": "ok" if tool_ok else fb},
            },
        }
    finally:
        _cleanup_mounts(scratch_dir)
        shutil.rmtree(scratch_dir, ignore_errors=True)


def _load_e6_adapter_mod() -> Any:
    import importlib.util

    name = "_e6_base_adapter_mod"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(EXP_DIR / "adapter.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class E6CompiledAdapter(CompiledBoundaryAdapter):
    """Compiled-boundary adapter for E6 (`delbox_2way` and `collapsed_rust`)."""

    def __init__(
        self,
        arm_name: str = "collapsed_rust",
        workspace_dir: Optional[Path] = None,
        *,
        compiled_ir_out: Optional[Path] = None,
        oracle_overrides: Optional[dict[str, Callable[..., Any]]] = None,
    ) -> None:
        if arm_name not in ARM_CONTRACTS:
            raise ValueError(
                f"Unknown E6 compiled arm {arm_name!r}; expected one of {tuple(ARM_CONTRACTS)}"
            )
        dmc_path, grounding_path, target_name = ARM_CONTRACTS[arm_name]
        if workspace_dir is not None:
            ws = Path(workspace_dir).resolve()
        else:
            scratch_base = os.environ.get("WHATLIVES_SCRATCH", "").strip()
            ws = (
                (Path(scratch_base) / "what-lives-workspaces" / "omegabox-compiled" / arm_name).resolve()
                if scratch_base
                else (EXP_DIR / "workspaces" / f"compiled_{arm_name}").resolve()
            )
        super().__init__(
            experiment_id="omegabox",
            arm_name=arm_name,
            bnd_path=dmc_path,
            grounding_path=grounding_path,
            workspace_dir=ws,
            include_dirs=[SPEC_DIR],
            target=target_name,
            compiled_ir_out=compiled_ir_out,
            confinement_root=EXP_DIR,
            oracle_overrides=oracle_overrides,
        )
        self._seed_starter_workspace()

    def _seed_starter_workspace(self) -> None:
        """Seed starter Cargo.toml and src/main.rs if absent (never overwriting edits)."""
        base_mod = _load_e6_adapter_mod()
        STARTER_CARGO_TOML = base_mod.STARTER_CARGO_TOML
        STARTER_MAIN_RS = base_mod.STARTER_MAIN_RS

        cargo_path = self.workspace_dir / "Cargo.toml"
        if not cargo_path.exists():
            if self.arm_name == "delbox_2way":
                cargo_path.write_text(
                    STARTER_CARGO_TOML.replace('name = "omegabox"', 'name = "delbox"'),
                    encoding="utf-8",
                )
            else:
                cargo_path.write_text(STARTER_CARGO_TOML, encoding="utf-8")
        main_rs = self.workspace_dir / "src" / "main.rs"
        if not main_rs.exists() and not any(self.workspace_dir.glob("src/*.rs")):
            main_rs.parent.mkdir(parents=True, exist_ok=True)
            if self.arm_name == "delbox_2way":
                main_rs.write_text(
                    STARTER_MAIN_RS.replace("omegabox", "delbox")
                    .replace("OmegaBox", "DelBox")
                    .replace("BOUNDARY.md", "delbox.dmc"),
                    encoding="utf-8",
                )
            else:
                main_rs.write_text(
                    STARTER_MAIN_RS.replace("BOUNDARY.md", "omegabox.dmc"),
                    encoding="utf-8",
                )

    def readonly_manifest_paths(self) -> Sequence[Path]:
        base = list(super().readonly_manifest_paths())
        for extra in (SPEC_DIR, EXP_DIR / "prompts", ORACLES_DIR, Path(__file__).resolve()):
            rp = extra.resolve()
            if rp not in base:
                base.append(rp)
        return base

    def static_audit(self, workspace_dir: Path) -> AuditResult:
        report = audit_workspace(Path(workspace_dir))
        return AuditResult(
            ok=report.ok,
            violations=report.violations,
            details=report.details,
        )

    def measure_footprint(self, workspace_dir: Path) -> dict[str, Any]:
        base_mod = _load_e6_adapter_mod()
        BASELINE_LAYER_COUNT = base_mod.BASELINE_LAYER_COUNT
        _count_rust_loc = base_mod._count_rust_loc

        spec_loc = sum(
            1
            for raw in self.dmc_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            if raw.strip() and not raw.strip().startswith("//")
        )
        impl_loc, num_files, _ = _count_rust_loc(workspace_dir)
        effective_layers = 1 if num_files <= 1 and impl_loc > 0 else min(BASELINE_LAYER_COUNT, num_files)
        return {
            "spec_loc": spec_loc,
            "impl_loc": impl_loc,
            "num_files": num_files,
            "detected_layers": effective_layers,
            "baseline_layers": BASELINE_LAYER_COUNT,
            "layers_collapsed": max(0, BASELINE_LAYER_COUNT - effective_layers),
        }

    def build_prompt(
        self,
        phase: str,
        iteration: int,
        feedback_history: Sequence[FeedbackEntry],
    ) -> str:
        base_mod = _load_e6_adapter_mod()
        PROMPT_ARM_DISPLAY = base_mod.PROMPT_ARM_DISPLAY
        PROMPT_DELBOX_TEMPLATE_PATH = base_mod.PROMPT_DELBOX_TEMPLATE_PATH
        PROMPT_TEMPLATE_PATH = base_mod.PROMPT_TEMPLATE_PATH
        WORKLOAD_PROFILES = base_mod.WORKLOAD_PROFILES

        tmpl_path = PROMPT_DELBOX_TEMPLATE_PATH if self.arm_name == "delbox_2way" else PROMPT_TEMPLATE_PATH
        template = tmpl_path.read_text(encoding="utf-8")
        lineage = [e["boundary"] for e in self.compiled_ir.get("compose_lineage", [])]
        sealed_contract = (
            f"Compiled by `demarca` (compose lineage: {lineage}, "
            f"guarantees={len(self.compiled_guarantees)}).\n\n"
            + self.render_sealed_contract_block()
        )
        workload_desc = WORKLOAD_PROFILES[self.arm_name]
        display_arm = PROMPT_ARM_DISPLAY.get(self.arm_name, self.arm_name)
        bin_name = "delbox" if self.arm_name == "delbox_2way" else "omegabox"

        if phase == "correctness":
            phase_instructions = (
                f"Focus on achieving 100% conformance with ALL {len(self.compiled_guarantees)} "
                f"compiled Demarca guarantees for `{self.boundary_name}` and clean compilation "
                f"(`cargo build --release --offline` producing `./target/release/{bin_name}`)."
            )
            if self.arm_name == "delbox_2way":
                phase_instructions += (
                    " Do NOT implement `tool.read`/`tool.write`/`tool.edit` inside DelBox—external "
                    "harnesses perform file I/O via POSIX syscalls on `--mount` and commands via `session.exec`."
                )
        else:
            obj = self.compiled_objective or {}
            phase_instructions = (
                f"Phase 1 correctness passed all {len(self.compiled_guarantees)} compiled guarantees. "
                f"Now **{obj.get('direction', 'minimize')}** `{obj.get('raw_text', '')}` and `peak_rss_mb` "
                f"while preserving 100% boundary conformance and zero host escapes."
            )

        if not feedback_history:
            feedback_block = (
                "No prior iterations yet. A starter `Cargo.toml` is already present in `.`; "
                "implement your collapsed Rust binary in `src/` and verify clean release build."
            )
        else:
            lines: list[str] = []
            for entry in feedback_history[-5:]:
                status = "PASS" if (entry.tier0_passed and entry.static_audit_ok) else "FAIL"
                obj_s = (
                    f"{entry.primary_objective:.2f}"
                    if entry.primary_objective is not None
                    else "N/A"
                )
                lines.append(
                    f"### Phase `{entry.phase}` Iteration {entry.iteration} — {status} "
                    f"(failure_class={entry.failure_class}, primary_metric={obj_s})"
                )
                if entry.audit_violations:
                    lines.append("Static audit violations:")
                    for v in entry.audit_violations[:8]:
                        lines.append(f"- {v}")
                if entry.feedback:
                    lines.append(entry.feedback[:2000])
            feedback_block = "\n".join(lines)

        rendered = template
        for key, val in {
            "{{PHASE}}": phase,
            "{{ITERATION}}": str(iteration),
            "{{ARM_NAME}}": display_arm,
            "{{WORKSPACE_DIR}}": ".",
            "{{WORKLOAD_PROFILE}}": workload_desc,
            "{{PHASE_INSTRUCTIONS}}": phase_instructions,
            "{{BOUNDARY_CONTRACT}}": sealed_contract,
            "{{FEEDBACK_BLOCK}}": feedback_block,
        }.items():
            rendered = rendered.replace(key, val)
        return rendered
