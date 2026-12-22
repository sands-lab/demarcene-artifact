"""Experiment E2 (`verus-kv`) adapter for the unified `common/synth/runner.py` harness.

Supports:
  - ``arm_a``:  Unverified collapsed Rust interior evaluated against Tier-0 executable
                oracle and held-out Tier-1 adversarial crash/bit-flip oracle.
  - ``arm_b0``: Formally verified 9-method Flat-KV interior proving immutable
                ``spec/flat_spec_v.rs`` in Verus with zero soundness escapes.
  - ``arm_b1``: Stretch hook for full 19-method compatibility surface (not in MVP).

CLI invocation:
    python3 -m common.synth.runner \\
        --adapter experiments/verus-kv/adapter.py:VerusKVAdapter \\
        --arm arm_b0 \\
        --config common/model_config.yaml
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional, Sequence

from common.synth.adapter import (
    AuditResult,
    EvalResult,
    ExperimentAdapter,
    FeedbackEntry,
)

EXP_DIR = Path(__file__).resolve().parent
ORACLES_DIR = EXP_DIR / "oracles"
SPEC_DIR = EXP_DIR / "spec"
PROMPTS_DIR = EXP_DIR / "prompts"
BASELINE_DIR = EXP_DIR / "baseline"

if str(ORACLES_DIR) not in sys.path:
    sys.path.insert(0, str(ORACLES_DIR))

import tier0_eval  # noqa: E402
import tier1_adversarial  # noqa: E402
import verus_audit  # noqa: E402

SUPPORTED_ARMS = ("arm_a", "arm_b0", "arm_b1")
BASELINE_LAYER_COUNT = 5  # Layered reference stack: subregion, persistence log, key/item/list layers


_ARM_A_INSTRUCTIONS = """\
### Arm A — Unverified Collapsed Rust Interior

- Write a self-contained pure-Rust implementation inside your workspace at `src/flat_kv.rs`
  defining `pub struct CandidateFlatKv<PM: PmRegion>` implementing `FlatKvApi<PM>`
  (imported from `crate::flat_kv_trait::{FlatKvApi, Key, KvError, SetupParams, Val, crc64}`
  and `crate::pm_region::PmRegion`).
- **Strict Static Rules (enforced automatically every iteration):**
  - ZERO `unsafe` blocks, functions, traits, or raw-pointer escapes (`transmute`, `from_raw_parts`, `as_mut_ptr`).
  - ZERO side-channel persistence or I/O (`std::fs`, `std::net`, `std::process`, `File::open`, `File::create`, `OpenOptions`, `libc` I/O).
  - All persistent state MUST be read and written exclusively via the generic `PM: PmRegion` trait (`read_bytes`, `write_bytes`, `flush`, `len`).
"""

_ARM_B0_INSTRUCTIONS = """\
### Arm B0 — Formally Verified 9-Method Flat-KV Interior (Verus)

- Write a **SINGLE** collapsed, self-contained Verus-verified Rust source file inside your workspace at
  `src/flat_impl_v.rs` (do **NOT** create a separate `src/flat_kv.rs` — the exact same `src/flat_impl_v.rs`
  file is BOTH formally verified by Verus AND compiled/executed by the test and benchmark harness):
  - Import the immutable exterior specification via `use crate::flat_spec_v::*;` and `use vstd::prelude::*;`.
  - Define `pub struct CandidateFlatKv<PM: PersistentMemoryRegion>` inside `verus! { ... }` implementing:
    1. `vstd::view::View<V = FlatKvState<[u8; 16], [u8; 64]>>`
    2. `FlatKvSpec<[u8; 16], [u8; 64]>` (defining ghost `recover`)
    3. `FlatKvStore<PM, [u8; 16], [u8; 64]>` (all 9 methods plus `space_needed` and `into_pm`),
       formally proving functional correctness, crash-atomicity under 8-byte/cacheline partial-flush
       subsets, and integrity checksum validation.
- **Strict Verus Soundness & Sandbox Rules (ZERO TOLERANCE — audited every iteration):**
  - ZERO `admit()`, ZERO `assume(...)`, ZERO `assume_specification`, ZERO `extern_spec!`.
  - ZERO `#[verifier::external_body]` / `#[verifier(external_body)]`,
    ZERO `#[verifier::external]` / `#[verifier(external)]`,
    ZERO `#[verifier::external_fn_specification]` / `#[verifier(external_fn_specification)]`,
    ZERO `#[verifier::external_type_specification]` / `#[verifier(external_type_specification)]`,
    ZERO `#[verifier::external_trait_specification]` / `#[verifier(external_trait_specification)]`.
  - ZERO `#[verifier::exec_allows_no_decreases_clause]` / `#[verifier(exec_allows_no_decreases_clause)]`,
    ZERO `verus::trusted` / `#[verus::trusted]` / `#[verifier::trusted]` / `#[verifier(trusted)]`,
    ZERO `#[verifier::no_verify]` / `#[verifier(no_verify)]` / `#[verifier::rlimit(0)]` / `#[verifier(rlimit(0))]`.
  - ZERO `unsafe` and ZERO `std::fs` / `std::net` / `std::process` bypasses.
- **Reference-Free Verus Proof Ergonomics Tips:**
  - Keep ghost invariants modular with small helper `proof fn` lemmas (opaque `#[verifier::opaque]` + `reveal(...)` is allowed to isolate Z3 quantifier triggers without adding runtime layers!).
  - Prove crash safety by maintaining a clear two-phase invariant: all payload bytes + checksums are written and `pm.flush()`ed BEFORE writing the atomic commit header/generation marker, followed by a second `pm.flush()`.
  - Keep loop invariants explicit (`invariant ...`, `decreases ...`) so Z3 stays well within per-function rlimits.
  - **Iterate with the Verus verifier:** emit a concise, well-structured draft of `src/flat_impl_v.rs` promptly each turn rather than attempting to check every SMT proof obligation mentally in one turn; the harness invokes Verus automatically after your edit and returns exact line-level proof diagnostics on the next iteration.
"""

_ARM_B1_INSTRUCTIONS = """\
### Arm B1 — Stretch Full-Surface Formally Verified Interior (Hook)

- Extends Arm B0 with full multi-element list operations while keeping the exact same
  zero-escape Verus soundness and `PersistentMemoryRegion` isolation rules.
"""


def _format_feedback_history(feedback_history: Sequence[FeedbackEntry]) -> str:
    if not feedback_history:
        return "No previous iterations yet. Start by building a clean, minimal, crash-safe implementation."
    recent = list(feedback_history)[-4:]
    blocks: list[str] = []
    for entry in recent:
        status = "PASS" if (entry.tier0_passed and entry.static_audit_ok) else "FAIL"
        lines = [
            f"#### Iteration {entry.iteration} ({entry.phase}) — {status} [class={entry.failure_class}]"
        ]
        if entry.audit_violations:
            lines.append("Audit violations: " + "; ".join(entry.audit_violations[:5]))
        if entry.primary_objective is not None:
            lines.append(f"Primary objective (geo-mean ops/s): {entry.primary_objective:.2f}")
        if entry.metrics:
            summary_keys = (
                "verus_verified",
                "verified_count",
                "error_count",
                "volatile_ops_per_sec",
                "filebacked_ops_per_sec",
                "filebacked_p99_us",
                "bytes_per_commit",
            )
            kv_pairs = [
                f"{k}={entry.metrics[k]}"
                for k in summary_keys
                if k in entry.metrics and entry.metrics[k] is not None
            ]
            if kv_pairs:
                lines.append("Metrics: " + ", ".join(kv_pairs))
        if entry.feedback:
            trimmed = entry.feedback.strip()
            if len(trimmed) > 1200:
                trimmed = trimmed[:1200] + "\n...[truncated]..."
            lines.append("Diagnostics:\n```\n" + trimmed + "\n```")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


class VerusKVAdapter(ExperimentAdapter):
    """Unified runner adapter for Experiment E2 (verus-kv)."""

    experiment_id: str = "verus-kv"
    objective_direction: str = "maximize"

    def __init__(
        self,
        arm_name: str = "arm_a",
        workspace_dir: Optional[Path] = None,
        mock_mode: bool = False,
    ) -> None:
        if arm_name not in SUPPORTED_ARMS:
            raise ValueError(
                f"Unsupported arm_name {arm_name!r}; expected one of {SUPPORTED_ARMS}"
            )
        self.arm_name = arm_name
        self.mock_mode = bool(mock_mode) or (
            os.environ.get("WHATLIVES_MOCK_EVAL", "").strip() == "1"
        )

        if workspace_dir is not None:
            ws = Path(workspace_dir).resolve()
        else:
            base = (
                os.environ.get("WHATLIVES_WORKSPACE")
                or os.environ.get("WHATLIVES_SCRATCH")
                or tempfile.gettempdir()
            )
            ws = (Path(base) / f"whatlives-verus-kv-{arm_name}-{os.getpid()}").resolve()

        ws.mkdir(parents=True, exist_ok=True)
        self.workspace_dir = ws
        self.confinement_root = EXP_DIR

    def readonly_manifest_paths(self) -> Sequence[Path]:
        """All read-only specs, prompts, oracles, baselines, and adapter code to SHA-256 guard."""
        return [
            SPEC_DIR,
            PROMPTS_DIR,
            ORACLES_DIR,
            BASELINE_DIR,
            EXP_DIR / "adapter.py",
        ]

    def build_prompt(
        self,
        phase: str,
        iteration: int,
        feedback_history: Sequence[FeedbackEntry],
    ) -> str:
        """Construct zero-leakage prompt exposing ONLY exterior B_kv and Tier-0 feedback."""
        template = (PROMPTS_DIR / "system_prompt.md").read_text(encoding="utf-8")
        boundary_spec = (SPEC_DIR / "BOUNDARY.md").read_text(encoding="utf-8")

        if self.arm_name == "arm_a":
            arm_instructions = _ARM_A_INSTRUCTIONS
        elif self.arm_name == "arm_b0":
            verus_spec = (SPEC_DIR / "flat_spec_v.rs").read_text(encoding="utf-8")
            arm_instructions = (
                _ARM_B0_INSTRUCTIONS
                + "\n### Read-Only Verus Specification (`spec/flat_spec_v.rs`)\n\n"
                + "```rust\n"
                + verus_spec.strip()
                + "\n```\n"
            )
        else:
            verus_spec = (SPEC_DIR / "flat_spec_v.rs").read_text(encoding="utf-8")
            arm_instructions = (
                _ARM_B1_INSTRUCTIONS
                + "\n### Read-Only Verus Specification (`spec/flat_spec_v.rs`)\n\n"
                + "```rust\n"
                + verus_spec.strip()
                + "\n```\n"
            )

        if phase == "correctness":
            phase_instructions = (
                "**Phase 1 (Correctness):** Achieve 100% pass on static audit and all "
                "correctness/verification checks before optimizing. Ensure strict write-then-flush "
                "crash atomicity and end-to-end CRC integrity validation."
            )
        else:
            phase_instructions = (
                "**Phase 2 (Optimize):** Improve throughput and p99 latency on BOTH the "
                "`volatile` (memory-speed) and `filebacked` (`mmap+msync`) backends while "
                "strictly maintaining 100% pass on all verification, crash-safety, and CRC checks. "
                "Reduce bytes written per commit, redundant flushes, and in-memory indirection."
            )

        replacements = {
            "{arm_name}": self.arm_name,
            "{phase}": phase,
            "{iteration}": str(iteration),
            "{workspace_dir}": ".",
            "{boundary_spec}": boundary_spec.strip(),
            "{arm_instructions}": arm_instructions.strip(),
            "{phase_instructions}": phase_instructions,
            "{feedback_section}": _format_feedback_history(feedback_history),
        }
        rendered = template
        for placeholder, value in replacements.items():
            rendered = rendered.replace(placeholder, value)
        return rendered

    def static_audit(self, workspace_dir: Path) -> AuditResult:
        """Enforce Rust sandbox & Verus anti-escape rules via `oracles/verus_audit.py`."""
        report = verus_audit.audit_workspace(workspace_dir, arm_name=self.arm_name)
        return AuditResult(
            ok=report.ok,
            violations=report.violation_messages(),
            details={
                "arm_name": report.arm_name,
                "files_scanned": report.files_scanned,
                "violation_count": len(report.violations),
            },
        )

    def run_tier0(self, workspace_dir: Path) -> EvalResult:
        """Run fast in-loop Tier-0 oracle (Verus for arm_b0 + cargo test + dual-backend microbench)."""
        default_t0 = 300.0 if self.arm_name.startswith("arm_b") else 180.0
        timeout_sec = float(getattr(self, "tier0_timeout_sec", default_t0))
        return tier0_eval.evaluate_tier0(
            workspace_dir,
            arm_name=self.arm_name,
            timeout_sec=timeout_sec,
            mock_mode=self.mock_mode,
        )

    def run_tier1(self, workspace_dir: Path) -> EvalResult:
        """Run held-out Tier-1 adversarial oracle symmetrically on frozen snapshots."""
        timeout_sec = float(getattr(self, "tier1_timeout_sec", 900.0))
        return tier1_adversarial.evaluate_tier1(
            workspace_dir,
            arm_name=self.arm_name,
            timeout_sec=timeout_sec,
            mock_mode=self.mock_mode,
        )

    def snapshot_artifact(self, workspace_dir: Path, out_dir: Path) -> Path:
        """Freeze candidate workspace source files into `out_dir` for post-hoc Tier-1 audit."""
        src = Path(workspace_dir).resolve()
        dst = Path(out_dir).resolve()
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(
            src,
            dst,
            ignore=shutil.ignore_patterns("target", ".git", "__pycache__", "*.pm"),
        )
        return dst

    def measure_footprint(self, workspace_dir: Path) -> dict[str, Any]:
        """Compute spec_loc, impl_loc, proof_loc, num_files, and layers_collapsed vs. 5-layer baseline."""
        spec_paths = [SPEC_DIR / "BOUNDARY.md"]
        if self.arm_name.startswith("arm_b"):
            spec_paths.append(SPEC_DIR / "flat_spec_v.rs")
        return verus_audit.count_verus_footprint(
            workspace_dir,
            spec_paths=spec_paths,
            baseline_layers=BASELINE_LAYER_COUNT,
        )
