"""Compiled-boundary adapter for Experiment E7 (InNetAllReduce).

Wires `experiments/innet-allreduce/spec/innet_allreduce.dmc` + `spec/grounding.toml`
through `demarca` and `common.synth.compiled_adapter.CompiledBoundaryAdapter`,
compiling the agent's Rust `candidate` crate against the locked `perimeter` +
`runner_bin` Cargo workspace (`cargo build --release --offline`), running Tier-0
and Tier-1 evaluations, and attributing every failure back to exact `.dmc`
guarantee clauses (`G1`–`G4`, `file:line`).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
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
from common.synth.proc import run_subprocess  # noqa: E402

SPEC_DIR = EXP_DIR / "spec"
HARNESS_DIR = EXP_DIR / "harness"
ORACLES_DIR = EXP_DIR / "oracles"
PROMPTS_DIR = EXP_DIR / "prompts"
DMC_PATH = SPEC_DIR / "innet_allreduce.dmc"
GROUNDING_PATH = SPEC_DIR / "grounding.toml"

VALID_ARMS: frozenset[str] = frozenset(
    {"standard", "lossless_only", "cpu_aware", "hca_aware", "hca_aware_15us"}
)

_PROMPT_ARM_LABELS: dict[str, str] = {
    "standard": "innet_allreduce",
    "lossless_only": "innet_allreduce_clean_fabric",
    "cpu_aware": "innet_allreduce_cpu_aware",
    "hca_aware": "innet_allreduce_hca_aware",
    "hca_aware_15us": "innet_allreduce_hca_aware_15us",
}

_ARM_BASE_RTT_US: dict[str, int] = {
    "standard": 300,
    "lossless_only": 300,
    "cpu_aware": 300,
    "hca_aware": 300,
    "hca_aware_15us": 15,
}

_ARM_GUIDANCE: dict[str, str] = {
    "standard": (
        "Evaluation runs on mixed dense and sparse tensors across 10 Gbps and 100 Gbps "
        "fabrics with realistic 0.5%–1.0% UDP packet loss, reordering, duplication, "
        "lossless RDMA-RC with per-WQE doorbell tax, TCP cwnd backoff under loss, "
        "multi-epoch stragglers, and a strict tamper-proof 4 MiB aggregator memory cap."
    ),
    "lossless_only": (
        "Evaluation runs on mixed dense and sparse tensors across 10 Gbps and 100 Gbps "
        "fabrics with lossless RDMA-RC (with per-WQE doorbell tax), UDP datagrams, TCP "
        "streams, multi-epoch execution, and a strict tamper-proof 4 MiB aggregator memory cap."
    ),
    "cpu_aware": (
        "Evaluation runs on mixed dense and sparse tensors across 10 Gbps and 100 Gbps "
        "fabrics with realistic 0.5%–1.0% UDP packet loss, reordering, duplication, "
        "lossless RDMA-RC with per-WQE doorbell tax, TCP cwnd backoff under loss, "
        "real measured per-node host CPU callback latency serialized onto each node's "
        "virtual clock (so all callback compute directly advances each node's clock "
        "alongside NIC transfer time), multi-epoch stragglers, and a strict tamper-proof "
        "4 MiB aggregator memory cap."
    ),
    "hca_aware": (
        "Evaluation runs on mixed dense and sparse tensors across 10 Gbps and 100 Gbps "
        "fabrics with realistic 0.5%–1.0% UDP packet loss, reordering, duplication, "
        "TCP cwnd backoff under loss, real measured per-node host CPU callback latency "
        "serialized onto each node's virtual clock with dual-socket NUMA/PCIe memory-bus "
        "contention during concurrent NIC DMA, finite per-QP RDMA-RC Send/Recv queue depths "
        "(TX_DEPTH=64, RX_DEPTH=128 WQEs per QP, ~256 KiB max hardware WQE chunk, and ~4 MiB "
        "shared NIC ingress headroom per node while a receiver's CPU is busy; exceeding TX "
        "depth blocks the sender until a CQE completes, and overrunning a busy receiver's "
        "RX ring or ingress buffer triggers multi-millisecond RoCE v2 RNR NAK retry backoff), "
        "multi-epoch stragglers, and a strict tamper-proof 4 MiB aggregator memory cap."
    ),
    "hca_aware_15us": (
        "Evaluation runs on mixed dense and sparse tensors across 10 Gbps and 100 Gbps "
        "fabrics with ConnectX-5 RoCE v2 hardware physics (base fabric RTT 15 us), "
        "realistic 0.5%–1.0% UDP packet loss, reordering, duplication, "
        "TCP cwnd backoff under loss, real measured per-node host CPU callback latency "
        "serialized onto each node's virtual clock with dual-socket NUMA/PCIe memory-bus "
        "contention during concurrent NIC DMA, finite per-QP RDMA-RC Send/Recv queue depths "
        "(TX_DEPTH=64, RX_DEPTH=128 WQEs per QP, ~256 KiB max hardware WQE chunk, and ~4 MiB "
        "shared NIC ingress headroom per node while a receiver's CPU is busy; exceeding TX "
        "depth blocks the sender until a CQE completes, and overrunning a busy receiver's "
        "RX ring or ingress buffer triggers multi-millisecond RoCE v2 RNR NAK retry backoff), "
        "multi-epoch stragglers, and a strict tamper-proof 4 MiB aggregator memory cap."
    ),
}


def _load_audit_module() -> Any:
    unique_name = "_e7_compiled_audit_interior"
    if unique_name in sys.modules:
        return sys.modules[unique_name]
    path = ORACLES_DIR / "audit_interior.py"
    spec = importlib.util.spec_from_file_location(unique_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[unique_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _scratch_root() -> Path:
    base = os.environ.get("WHATLIVES_SCRATCH", "").strip()
    if base:
        root = Path(base).resolve() / "what-lives-e7"
    else:
        root = Path(tempfile.gettempdir()).resolve() / f"what-lives-e7-{os.environ.get('USER', 'user')}"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _sync_locked_harness(build_dir: Path, workspace_dir: Optional[Path]) -> None:
    """Populate `build_dir` with locked Cargo workspace + candidate `src/` from `workspace_dir`."""
    build_dir.mkdir(parents=True, exist_ok=True)

    def _copy_if_changed(src: Path, dst: Path) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        src_bytes = src.read_bytes()
        if dst.is_file() and dst.read_bytes() == src_bytes:
            return
        dst.write_bytes(src_bytes)

    # 1. Sync locked Cargo.toml + locked crates (perimeter, baselines, runner_bin) + locked candidate/Cargo.toml
    _copy_if_changed(HARNESS_DIR / "Cargo.toml", build_dir / "Cargo.toml")
    _copy_if_changed(
        HARNESS_DIR / "candidate" / "Cargo.toml",
        build_dir / "candidate" / "Cargo.toml",
    )
    for crate_name in ("perimeter", "baselines", "runner_bin"):
        src_crate = HARNESS_DIR / crate_name
        dst_crate = build_dir / crate_name
        expected_rel: set[Path] = set()
        for src_file in sorted(src_crate.rglob("*")):
            if not src_file.is_file():
                continue
            rel = src_file.relative_to(src_crate)
            if any(p in ("target", ".git") for p in rel.parts):
                continue
            expected_rel.add(rel)
            _copy_if_changed(src_file, dst_crate / rel)
        if dst_crate.is_dir():
            for existing in sorted(dst_crate.rglob("*")):
                if existing.is_file() and existing.relative_to(dst_crate) not in expected_rel:
                    existing.unlink()

    # 2. Sync candidate/src/*.rs from workspace_dir (or locked starter if baseline mode)
    cand_dst = build_dir / "candidate" / "src"
    if cand_dst.exists():
        shutil.rmtree(cand_dst)
    cand_dst.mkdir(parents=True, exist_ok=True)

    if workspace_dir is not None:
        cand_src = Path(workspace_dir).resolve() / "candidate" / "src"
        if not cand_src.is_dir():
            cand_src = Path(workspace_dir).resolve() / "src"
        if cand_src.is_dir():
            for rs_file in sorted(cand_src.rglob("*.rs")):
                if rs_file.is_file():
                    rel = rs_file.relative_to(cand_src)
                    dst = cand_dst / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(rs_file, dst)
    else:
        shutil.copy2(
            HARNESS_DIR / "candidate" / "src" / "lib.rs",
            cand_dst / "lib.rs",
        )


def _build_runner_binary(
    workspace_dir: Optional[Path],
    *,
    timeout_sec: float = 120.0,
) -> tuple[Optional[Path], str]:
    """Build `runner_bin` (`cargo build --release --offline`) with persistent target cache."""
    scratch = _scratch_root()
    ws_key = (
        hashlib.sha256(str(Path(workspace_dir).resolve()).encode("utf-8")).hexdigest()[:12]
        if workspace_dir is not None
        else "locked_baseline"
    )
    build_dir = scratch / f"build_{ws_key}"
    target_dir = scratch / "cargo_target"
    target_dir.mkdir(parents=True, exist_ok=True)

    _sync_locked_harness(build_dir, workspace_dir)

    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(target_dir)

    proc = run_subprocess(
        ["cargo", "build", "--release", "--offline", "--bin", "runner_bin"],
        cwd=build_dir,
        env=env,
        timeout_sec=timeout_sec,
    )
    if proc.timed_out:
        return None, f"cargo build timed out after {proc.duration_sec:.1f}s"
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"cargo build failed (rc={proc.returncode})").strip()
        return None, err[:3000]

    bin_path = target_dir / "release" / "runner_bin"
    if not bin_path.is_file():
        return None, f"runner_bin binary missing after build at {bin_path}"
    return bin_path, ""


def run_e7_audit_suite(
    *,
    workspace_dir: Path,
    context: dict[str, Any],
) -> dict[str, Any]:
    """Static pure-Rust confinement audit grounded to `static_confinement_clean`."""
    if context.get("baseline_name"):
        return {
            "passed": True,
            "checks": {
                "static_confinement_audit": {
                    "passed": True,
                    "output": "locked built-in baseline",
                }
            },
            "metrics": {"audit_ok": True, "audit_violations": 0},
            "failure_class": "none",
        }
    audit_mod = _load_audit_module()
    report = audit_mod.audit_workspace(Path(workspace_dir))
    detail = (
        "; ".join(report.violations[:8])
        if report.violations
        else "static pure-Rust confinement audit clean"
    )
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
            "audit_violations": len(report.violations),
        },
        "failure_class": "none" if report.ok else "audit",
    }


def _failed_suite_payload(msg: str, failure_class: str) -> dict[str, Any]:
    return {
        "passed": False,
        "failure_class": failure_class,
        "feedback": msg,
        "metrics": {},
        "checks": {
            "build_and_submit": {"passed": False, "output": msg},
            "numerical_accuracy": {"passed": False, "output": msg},
            "loss_resilient_liveness": {"passed": False, "output": msg},
            "agg_memory_budget": {"passed": False, "output": msg},
            "multi_epoch_isolation": {"passed": False, "output": msg},
        },
    }


def run_e7_suite(
    *,
    workspace_dir: Path,
    context: dict[str, Any],
) -> dict[str, Any]:
    """Build and execute the Rust `runner_bin` Tier-0 / Tier-1 simulator suite."""
    arm_name = str(context.get("arm_name") or "standard")
    tier = int(context.get("tier", 0))
    baseline_name = context.get("baseline_name")

    # Enforce static confinement BEFORE compiling/running untrusted candidate code!
    if not baseline_name:
        audit_res = run_e7_audit_suite(workspace_dir=workspace_dir, context=context)
        if not audit_res.get("passed", False):
            msg = audit_res["checks"]["static_confinement_audit"]["output"]
            return _failed_suite_payload(f"static audit blocked build: {msg}", "audit")

    build_timeout = 120.0
    bin_path, build_err = _build_runner_binary(
        None if baseline_name else Path(workspace_dir),
        timeout_sec=build_timeout,
    )
    if bin_path is None:
        return _failed_suite_payload(f"Rust compile failed:\n{build_err}", "compile")

    cmd = [str(bin_path), "--json"]
    if baseline_name:
        cmd.extend(["--mode", "baseline", "--baseline", str(baseline_name), "--tier", str(tier)])
    else:
        cmd.extend(["--mode", "tier1" if tier == 1 else "tier0"])
    if tier == 0 and arm_name == "lossless_only":
        cmd.append("--lossless-only")
    if arm_name == "cpu_aware":
        cmd.append("--cpu-model")
    elif arm_name == "hca_aware":
        cmd.append("--hca-model")
    elif arm_name == "hca_aware_15us":
        cmd.extend(["--hca-model", "--base-rtt-us", "15"])

    timeout_sec = 300.0 if tier == 1 else 90.0
    proc = run_subprocess(cmd, cwd=HARNESS_DIR, timeout_sec=timeout_sec)
    if proc.timed_out:
        return _failed_suite_payload(
            f"runner_bin Tier-{tier} timed out after {proc.duration_sec:.1f}s",
            "timeout",
        )

    raw = proc.stdout.strip()
    payload: Optional[dict[str, Any]] = None
    if raw:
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
        err = (proc.stderr or proc.stdout or f"exit_code={proc.returncode}").strip()
        return _failed_suite_payload(f"runner_bin runtime error: {err[:1000]}", "runtime")

    checks = dict(payload.get("checks") or {})
    metrics = dict(payload.get("metrics") or {})
    scenarios = list(payload.get("scenarios") or [])
    passed = bool(payload.get("passed", False))

    # Build concise per-scenario physics telemetry summary (baseline-free!)
    if scenarios:
        metrics["scenarios"] = scenarios
        metrics["scenarios_total"] = len(scenarios)
        metrics["scenarios_passed"] = sum(
            1
            for sc in scenarios
            if sc.get("numerical_ok")
            and sc.get("liveness_ok")
            and sc.get("agg_budget_ok")
            and sc.get("multi_epoch_ok")
        )

    failure_class = "none"
    if not passed:
        if not (checks.get("loss_resilient_liveness") or {}).get("passed", True):
            failure_class = "liveness"
        elif not (checks.get("agg_memory_budget") or {}).get("passed", True):
            failure_class = "memory_budget"
        elif not (checks.get("multi_epoch_isolation") or {}).get("passed", True):
            failure_class = "multi_epoch"
        else:
            failure_class = "correctness"

    return {
        "passed": passed,
        "failure_class": failure_class,
        "metrics": metrics,
        "checks": checks,
    }


def _count_rust_loc(workspace_dir: Path) -> tuple[int, int]:
    cand_src = Path(workspace_dir) / "candidate" / "src"
    if not cand_src.is_dir():
        cand_src = Path(workspace_dir) / "src"
    if not cand_src.is_dir():
        return 0, 0
    loc = 0
    num_files = 0
    for path in sorted(cand_src.rglob("*.rs")):
        if not path.is_file():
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
            if s:
                loc += 1
    return loc, num_files


def _extract_perimeter_api() -> str:
    """Return the public trait & type definitions from locked `perimeter/src/lib.rs`."""
    raw = (HARNESS_DIR / "perimeter" / "src" / "lib.rs").read_text(encoding="utf-8")
    # Strip internal pub mod lines so the prompt stays focused on the public API
    lines = [
        ln
        for ln in raw.splitlines()
        if not re.match(r"^\s*pub\s+mod\s+(mem_tracker|sim_fabric|scenarios|boundary_stub)\s*;", ln)
    ]
    return "\n".join(lines).strip()


class E7CompiledAdapter(CompiledBoundaryAdapter):
    """Compiled-boundary adapter for Experiment E7 (`InNetAllReduce`)."""

    def __init__(
        self,
        arm_name: str = "standard",
        workspace_dir: Optional[Path] = None,
        *,
        compiled_ir_out: Optional[Path] = None,
        baseline_name: Optional[str] = None,
        oracle_overrides: Optional[dict[str, Callable[..., Any]]] = None,
    ) -> None:
        if arm_name not in VALID_ARMS:
            raise ValueError(
                f"Unknown E7 arm {arm_name!r}; expected one of {sorted(VALID_ARMS)}"
            )
        if workspace_dir is not None:
            ws = Path(workspace_dir).resolve()
        else:
            scratch_base = os.environ.get("WHATLIVES_SCRATCH", "").strip() or tempfile.gettempdir()
            ws = (
                Path(scratch_base)
                / "what-lives-workspaces"
                / "innet-allreduce-compiled"
                / arm_name
            ).resolve()

        extra_ctx: dict[str, Any] = {}
        if baseline_name:
            extra_ctx["baseline_name"] = baseline_name

        super().__init__(
            experiment_id="innet-allreduce",
            arm_name=arm_name,
            bnd_path=DMC_PATH,
            grounding_path=GROUNDING_PATH,
            workspace_dir=ws,
            include_dirs=[SPEC_DIR],
            target="InNetAllReduce",
            compiled_ir_out=compiled_ir_out,
            confinement_root=EXP_DIR,
            oracle_overrides=oracle_overrides,
            extra_context=extra_ctx,
        )
        self._seed_starter_workspace()

    def _seed_starter_workspace(self) -> None:
        """Seed starter `candidate/src/lib.rs` if absent (never overwriting agent edits)."""
        dst = self.workspace_dir / "candidate" / "src" / "lib.rs"
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(HARNESS_DIR / "candidate" / "src" / "lib.rs", dst)

    def readonly_manifest_paths(self) -> Sequence[Path]:
        base = list(super().readonly_manifest_paths())
        for extra in (
            SPEC_DIR,
            PROMPTS_DIR,
            ORACLES_DIR,
            HARNESS_DIR / "Cargo.toml",
            HARNESS_DIR / "perimeter",
            HARNESS_DIR / "baselines",
            HARNESS_DIR / "runner_bin",
            HARNESS_DIR / "candidate" / "Cargo.toml",
            Path(__file__).resolve(),
        ):
            rp = extra.resolve()
            if rp not in base:
                base.append(rp)
        return base

    def static_audit(self, workspace_dir: Path) -> AuditResult:
        if self.extra_context.get("baseline_name"):
            return AuditResult(
                ok=True,
                violations=[],
                details={"baseline": self.extra_context["baseline_name"]},
            )
        audit_mod = _load_audit_module()
        report = audit_mod.audit_workspace(Path(workspace_dir))
        return AuditResult(
            ok=report.ok,
            violations=report.violations,
            details=report.to_dict(),
        )

    def snapshot_artifact(self, workspace_dir: Path, out_dir: Path) -> Path:
        src_root = Path(workspace_dir).resolve()
        dst_root = Path(out_dir).resolve()
        if dst_root.exists():
            shutil.rmtree(dst_root)
        dst_root.mkdir(parents=True, exist_ok=True)
        for path in sorted(src_root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(src_root)
            if any(part.startswith(".") or part == "target" for part in rel.parts):
                continue
            if path.suffix == ".rs" or path.name == "mock_candidate.txt":
                target = dst_root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        return dst_root

    def measure_footprint(self, workspace_dir: Path) -> dict[str, Any]:
        spec_loc = sum(
            1
            for raw in self.dmc_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            if raw.strip() and not raw.strip().startswith("//")
        )
        impl_loc, num_files = _count_rust_loc(workspace_dir)
        return {
            "spec_loc": spec_loc,
            "impl_loc": impl_loc,
            "num_files": num_files,
        }

    def evaluate_compiled(self, workspace_dir: Path, *, tier: int = 0):
        res = super().evaluate_compiled(workspace_dir, tier=tier)
        # Enrich PASS feedback with baseline-free per-scenario physics breakdown so Phase 2
        # knows exactly where completion time, wire volume, transport mix, and agg RAM go!
        if res.passed:
            m = res.metrics
            scenarios = m.get("scenarios") or []
            lines = [
                res.feedback,
                f"  Composite objective={res.primary_objective:.4f} "
                f"(norm_completion_ms={m.get('norm_completion_ms', 0.0):.4f}, "
                f"wire_bytes_ratio={m.get('wire_bytes_ratio', 0.0):.4f}, "
                f"agg_max_peak_bytes={m.get('agg_max_peak_bytes', 0)}, "
                f"transport_wire_bytes=udp:{m.get('udp_wire_bytes', 0)}/"
                f"rdma:{m.get('rdma_wire_bytes', 0)}/tcp:{m.get('tcp_wire_bytes', 0)}).",
            ]
            for sc in scenarios:
                if self.arm_name in ("hca_aware", "hca_aware_15us"):
                    cpu_part = (
                        f", cpu_sum_w={sc.get('worker_cpu_ms', 0.0):.2f}ms/agg={sc.get('agg_cpu_ms', 0.0):.2f}ms"
                        f", hca_tx_stall={sc.get('rdma_tx_stall_ms', 0.0):.2f}ms({sc.get('rdma_tx_full_events', 0)})"
                        f", hca_rnr_stall={sc.get('rdma_rnr_stall_ms', 0.0):.2f}ms({sc.get('rdma_rnr_events', 0)})"
                    )
                elif self.arm_name == "cpu_aware":
                    cpu_part = (
                        f", cpu_sum_w={sc.get('worker_cpu_ms', 0.0):.2f}ms/agg={sc.get('agg_cpu_ms', 0.0):.2f}ms"
                    )
                else:
                    cpu_part = ""
                lines.append(
                    f"    - {sc['name']}: {sc['completion_ms']:.3f} ms "
                    f"(norm={sc['norm_completion_ms']:.3f}x), "
                    f"wire_ratio={sc['wire_bytes_ratio']:.3f}x, "
                    f"agg_peak={sc['agg_max_peak_bytes']} B{cpu_part}"
                )
            res.feedback = "\n".join(lines)
        return res

    def build_prompt(
        self,
        phase: str,
        iteration: int,
        feedback_history: Sequence[FeedbackEntry],
    ) -> str:
        template = (PROMPTS_DIR / "system_prompt.md").read_text(encoding="utf-8")
        perimeter_api = _extract_perimeter_api()
        sealed_contract = (
            f"Compiled by `demarca` (guarantees={len(self.compiled_guarantees)}).\n\n"
            + self.render_sealed_contract_block()
        )
        if phase == "correctness":
            phase_text = (
                f"**Phase 1 — Correctness (Iteration {iteration}):**\n"
                f"Produce a compiling, statically clean pure-Rust interior in `candidate/src/lib.rs` "
                f"(implementing `perimeter::InNetAllReduceInterior`) that satisfies ALL "
                f"{len(self.compiled_guarantees)} compiled Demarca guarantees (`G1`–`G4`)."
            )
        else:
            obj = self.compiled_objective or {}
            phase_text = (
                f"**Phase 2 — Optimization (Iteration {iteration}):**\n"
                f"Your interior already passes all {len(self.compiled_guarantees)} compiled guarantees. "
                f"Now **{obj.get('direction', 'minimize')}** `{obj.get('raw_text', '')}` across the mixed "
                f"dense and sparse workload suite while preserving 100% conformance with `G1`–`G4` "
                f"(including the strict 4 MiB aggregator memory cap and loss resilience)."
            )

        if not feedback_history:
            fb_text = (
                "No prior iterations yet. A starter stub is present at `candidate/src/lib.rs`; "
                "replace it with your collective interior implementation."
            )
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
                    f"### [{entry.phase} iter {entry.iteration}] {status} "
                    f"(class={entry.failure_class}{obj_str})"
                )
                if entry.audit_violations:
                    lines.append("Static audit violations:")
                    for v in entry.audit_violations[:8]:
                        lines.append(f"- {v}")
                if entry.feedback:
                    lines.append(entry.feedback[:2500])
            fb_text = "\n".join(lines)

        display_arm = _PROMPT_ARM_LABELS.get(self.arm_name, self.arm_name)
        base_rtt_us = _ARM_BASE_RTT_US.get(self.arm_name, 300)
        return (
            template.replace("{{ARM_NAME}}", display_arm)
            .replace("{{BASE_RTT_US}}", str(base_rtt_us))
            .replace("{{BOUNDARY_CONTRACT}}", sealed_contract)
            .replace("{{PERIMETER_API}}", perimeter_api)
            .replace("{{PHASE_INSTRUCTIONS}}", phase_text)
            .replace("{{ARM_GUIDANCE}}", _ARM_GUIDANCE[self.arm_name])
            .replace("{{FEEDBACK_SECTION}}", fb_text)
        )
