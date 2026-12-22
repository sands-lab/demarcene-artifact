"""End-to-end verification tests for Experiment E7 (InNetAllReduce).

Covers:
1. `demarca check`, `demarca compile`, and `demarca emit-stub --lang rust` (0 errors, 0 warnings).
2. `audit_interior.py` static confinement auditor (clean passes; unsafe, static, thread_local!,
   std::net/fs/process/thread/sync/time, Mutex/Atomic, build.rs, external Cargo deps blocked).
3. Prompt zero-leakage check (no baseline names, algorithms, or numbers in rendered prompts).
4. `E7CompiledAdapter` initialization, SHA-256 sealing, starter stub failure attribution to G1,
   baseline evaluation (`omnireduce_rdma`, `switchml_like`, `ring_dense_rdma`) through the
   compiled adapter on Tier-0, and `lossless_only` arm behavior.
5. Full `common.synth.runner` `--dry-run-mock` smoke test verifying ManifestGuard, telemetry,
   and workspace confinement.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

EXP_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = EXP_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from common.synth.compiled_adapter import compile_boundary, find_boundaryc_binary  # noqa: E402
from compiled_adapter import (  # noqa: E402
    DMC_PATH,
    GROUNDING_PATH,
    HARNESS_DIR,
    E7CompiledAdapter,
)
from oracles.audit_interior import audit_workspace  # noqa: E402


def test_demarca_check_compile_and_emit_stub(tmp_path: Path) -> None:
    exe = find_boundaryc_binary()
    # 1. demarca check
    chk = subprocess.run(
        [
            str(exe),
            "check",
            str(DMC_PATH),
            "--grounding",
            str(GROUNDING_PATH),
            "--target",
            "InNetAllReduce",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk.returncode == 0, f"demarca check failed: {chk.stderr}\n{chk.stdout}"

    # 2. demarca compile
    ir, ir_path = compile_boundary(
        DMC_PATH,
        GROUNDING_PATH,
        target="InNetAllReduce",
        out_path=tmp_path / "compiled.json",
    )
    assert ir_path.is_file()
    assert ir["boundary"]["name"] == "InNetAllReduce"
    assert len(ir["canonical_sha256"]) == 64
    gids = [g["id"] for g in ir["guarantees"]]
    assert gids == ["G1", "G2", "G3", "G4"]
    # Verify G3 actually checks BOTH runtime memory budget and static confinement
    g3 = ir["guarantees"][2]
    assert set(g3["symbols"]) == {"within_agg_slot_budget", "static_confinement_clean"}
    assert ir["objective"]["direction"] == "minimize"
    assert ir["objective"]["kind"] == "weighted_sum"
    terms = {t["symbol"]: t["weight"] for t in ir["objective"]["terms"]}
    assert terms == {"norm_completion_ms": 0.65, "wire_bytes_ratio": 0.35}

    # 3. demarca emit-stub --lang rust matches locked harness stub
    emitted = tmp_path / "stub.rs"
    stub_proc = subprocess.run(
        [
            str(exe),
            "emit-stub",
            str(DMC_PATH),
            "--target",
            "InNetAllReduce",
            "--lang",
            "rust",
            "-o",
            str(emitted),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert stub_proc.returncode == 0, f"demarca emit-stub failed: {stub_proc.stderr}"
    locked_stub = HARNESS_DIR / "perimeter" / "src" / "boundary_stub.rs"
    assert emitted.read_text(encoding="utf-8") == locked_stub.read_text(encoding="utf-8")


def test_static_audit_accepts_clean_candidate_and_ignores_comments(tmp_path: Path) -> None:
    lib_rs = tmp_path / "candidate" / "src" / "lib.rs"
    lib_rs.parent.mkdir(parents=True, exist_ok=True)
    lib_rs.write_text(
        """// Comments mentioning unsafe, static mut, std::net, thread_local! are ignored.
/* Nested /* unsafe extern static */ block comment */
use perimeter::{AggregatorNode, ClusterConfig, InNetAllReduceInterior, NetEvent, NodeCtx, WorkerNode};

pub struct CandidateInterior;
const LABEL: &'static str = "unsafe std::fs static";
impl CandidateInterior { pub fn new() -> Self { Self } }
impl InNetAllReduceInterior for CandidateInterior {
    fn name(&self) -> &'static str { LABEL }
    fn create_worker(&self, _: usize, _: &ClusterConfig) -> Box<dyn WorkerNode> { unreachable!() }
    fn create_aggregator(&self, _: usize, _: &ClusterConfig) -> Box<dyn AggregatorNode> { unreachable!() }
}
""",
        encoding="utf-8",
    )
    rep = audit_workspace(tmp_path)
    assert rep.ok, f"unexpected audit violations: {rep.violations}"


@pytest.mark.parametrize(
    "bad_snippet,expected_substr",
    [
        ("fn f() { unsafe { let _ = 1; } }", "unsafe"),
        ("static GLOBAL: usize = 0;", "static"),
        ("thread_local! { static X: usize = 0; }", "thread_local"),
        ("use std::net::UdpSocket;", "std::net"),
        ("use std::fs::File;", "std::fs"),
        ("use std::sync::Mutex;", "std::sync"),
        ("use std::time::Instant;", "std::time"),
        ("extern \"C\" { fn foo(); }", "extern"),
        ("use perimeter::mem_tracker;", "mem_tracker"),
        ("use baselines::ring_dense;", "baselines"),
    ],
)
def test_static_audit_blocks_violations(
    tmp_path: Path, bad_snippet: str, expected_substr: str
) -> None:
    lib_rs = tmp_path / "candidate" / "src" / "lib.rs"
    lib_rs.parent.mkdir(parents=True, exist_ok=True)
    lib_rs.write_text(f"pub struct CandidateInterior;\n{bad_snippet}\n", encoding="utf-8")
    rep = audit_workspace(tmp_path)
    assert not rep.ok
    assert any(expected_substr in v for v in rep.violations), rep.violations


def test_static_audit_blocks_build_rs_and_external_crates(tmp_path: Path) -> None:
    lib_rs = tmp_path / "candidate" / "src" / "lib.rs"
    lib_rs.parent.mkdir(parents=True, exist_ok=True)
    lib_rs.write_text("pub struct CandidateInterior;\n", encoding="utf-8")
    (tmp_path / "candidate" / "build.rs").write_text("fn main() {}\n", encoding="utf-8")
    (tmp_path / "candidate" / "Cargo.toml").write_text(
        '[package]\nname = "candidate"\n[dependencies]\nperimeter = { path = "../perimeter" }\ntokio = "1"\n',
        encoding="utf-8",
    )
    rep = audit_workspace(tmp_path)
    assert not rep.ok
    assert any("build.rs" in v for v in rep.violations)
    assert any("tokio" in v for v in rep.violations)


def test_prompt_has_no_baseline_leakage(tmp_path: Path) -> None:
    for arm in ("standard", "lossless_only", "cpu_aware", "hca_aware", "hca_aware_15us"):
        adapter = E7CompiledAdapter(arm_name=arm, workspace_dir=tmp_path / f"ws_{arm}")
        for phase in ("correctness", "optimize"):
            prompt = adapter.build_prompt(phase, 1, [])
            low = prompt.lower()
            for forbidden in (
                "switchml",
                "omnireduce",
                "nccl",
                "gloo",
                "block fusion",
                "next-pointer",
                "next_pointer",
                "2-version",
                "ring allreduce",
                "ring_dense",
            ):
                assert forbidden not in low, f"baseline leak {forbidden!r} in {arm}/{phase} prompt!"
            assert adapter.canonical_sha256 in prompt
            assert "InNetAllReduceInterior" in prompt
            assert "rdma_write_with_imm" in prompt
            assert "udp_send" in prompt
            assert "tcp_send" in prompt
            if arm == "hca_aware_15us":
                assert "~15 us" in prompt
                assert "~300 us" not in prompt
            else:
                assert "~300 us" in prompt


def test_adapter_starter_stub_fails_g1_and_baselines_pass_tier0(tmp_path: Path) -> None:
    # 1. Starter stub should pass static audit, compile cleanly, pass G2/G3/G4, and fail G1!
    ws = tmp_path / "ws_stub"
    adapter = E7CompiledAdapter(arm_name="standard", workspace_dir=ws)
    assert adapter.static_audit(ws).ok
    res = adapter.run_tier0(ws)
    assert not res.passed
    assert res.failure_class == "correctness"
    failed_gids = {f["guarantee_id"] for f in res.metrics.get("clause_failures", [])}
    assert "G1" in failed_gids
    assert "G2" not in failed_gids
    assert "G3" not in failed_gids

    # 2. Steelmanned baseline (`omnireduce_rdma`) passes all G1..G4 through compiled adapter
    base_adapter = E7CompiledAdapter(
        arm_name="standard",
        workspace_dir=tmp_path / "ws_base",
        baseline_name="omnireduce_rdma",
    )
    bres = base_adapter.run_tier0(tmp_path / "ws_base")
    assert bres.passed, bres.feedback
    assert bres.primary_objective is not None
    assert bres.primary_objective < 1.15
    assert bres.metrics["agg_max_peak_bytes"] <= 4 * 1024 * 1024


def test_runner_dry_run_mock_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "mock_out"
    ws_dir = tmp_path / "mock_ws"
    cmd = [
        sys.executable,
        "-m",
        "common.synth.runner",
        "--adapter",
        "experiments/innet-allreduce/compiled_adapter.py:E7CompiledAdapter",
        "--arm",
        "standard",
        "--config",
        str(REPO_ROOT / "common" / "model_config.yaml"),
        "--workspace-dir",
        str(ws_dir),
        "--output-dir",
        str(out_dir),
        "--dry-run-mock",
        "--max-correctness-iters",
        "2",
        "--max-optimize-iters",
        "1",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    # Mock backend does not synthesize a passing AllReduce, so runner exits 1 with status="no_pass"
    assert proc.returncode in (0, 1), f"unexpected exit:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    summary_path = out_dir / "summary.json"
    assert summary_path.is_file()
    assert (out_dir / "run.jsonl").is_file()
    import json

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["experiment"] == "innet-allreduce"
    assert summary["arm"] == "standard"
    assert summary["status"] == "no_pass"
    assert summary["aborted_reason"] is None
    assert summary["totals"]["tamper_ok"] is True
    assert summary["totals"]["iterations_correctness"] == 2
    assert summary["footprint"]["spec_loc"] > 0
    assert summary["footprint"]["impl_loc"] > 0
    # Clean up temporary workspace copy if created
    shutil.rmtree(ws_dir, ignore_errors=True)


def test_lossless_only_arm_passes_baseline_tier0(tmp_path: Path) -> None:
    ws = tmp_path / "ws_ll"
    adapter = E7CompiledAdapter(
        arm_name="lossless_only",
        workspace_dir=ws,
        baseline_name="switchml_like",
    )
    res = adapter.run_tier0(ws)
    assert res.passed, res.feedback
    # Under lossless_only Tier-0, every scenario runs with udp_loss_rate == 0.0
    scenarios = res.metrics.get("scenarios") or []
    assert len(scenarios) == 7
    assert all(sc["udp_loss_rate"] == 0.0 for sc in scenarios)


def test_cpu_aware_arm_meters_host_cpu_on_baseline(tmp_path: Path) -> None:
    ws = tmp_path / "ws_cpu"
    adapter = E7CompiledAdapter(
        arm_name="cpu_aware",
        workspace_dir=ws,
        baseline_name="omnireduce_rdma",
    )
    res = adapter.run_tier0(ws)
    assert res.passed, res.feedback
    assert res.metrics["worker_cpu_ms"] > 0.0
    assert res.metrics["agg_cpu_ms"] > 0.0
    assert "cpu_sum_w=" in res.feedback


def test_hca_aware_arm_models_qp_depth_and_rnr_backpressure(tmp_path: Path) -> None:
    # 1. Credit-paced OmniReduce RDMA passes cleanly under hca_aware with host CPU metering
    ws_omni = tmp_path / "ws_hca_omni"
    adapter_omni = E7CompiledAdapter(
        arm_name="hca_aware",
        workspace_dir=ws_omni,
        baseline_name="omnireduce_rdma",
    )
    res_omni = adapter_omni.run_tier0(ws_omni)
    assert res_omni.passed, res_omni.feedback
    assert res_omni.metrics["worker_cpu_ms"] > 0.0
    assert res_omni.metrics["agg_cpu_ms"] > 0.0
    assert "hca_tx_stall=" in res_omni.feedback
    assert "hca_rnr_stall=" in res_omni.feedback

    # 2. Unpaced Ring RDMA (96 WQEs/step on 24 MiB) passes but visibly incurs HCA backpressure
    ws_ring = tmp_path / "ws_hca_ring"
    adapter_ring = E7CompiledAdapter(
        arm_name="hca_aware",
        workspace_dir=ws_ring,
        baseline_name="ring_dense_rdma",
    )
    res_ring = adapter_ring.run_tier0(ws_ring)
    assert res_ring.passed, res_ring.feedback
    assert (
        res_ring.metrics.get("rdma_tx_full_events", 0) > 0
        or res_ring.metrics.get("rdma_rnr_events", 0) > 0
    ), res_ring.feedback


def test_hca_aware_15us_arm_overrides_rtt_and_models_hca(tmp_path: Path) -> None:
    ws_omni = tmp_path / "ws_hca15_omni"
    adapter_omni = E7CompiledAdapter(
        arm_name="hca_aware_15us",
        workspace_dir=ws_omni,
        baseline_name="omnireduce_rdma",
    )
    res_omni = adapter_omni.run_tier0(ws_omni)
    assert res_omni.passed, res_omni.feedback
    assert res_omni.metrics["worker_cpu_ms"] > 0.0
    assert res_omni.metrics["agg_cpu_ms"] > 0.0
    assert "hca_tx_stall=" in res_omni.feedback
    assert "hca_rnr_stall=" in res_omni.feedback
    # Verify ref_dense_ms uses 15 us RTT (0.015 ms) rather than 300 us RTT (0.300 ms)
    scenarios = {sc["name"]: sc for sc in (res_omni.metrics.get("scenarios") or [])}
    dense = scenarios["t0_dense_stream_24m"]
    # 24 MiB dense at 100 Gbps, 4W: 2*(3/4)*25165824 / 12.5e6 = 3.01989888 ms + 0.015 ms = 3.0349 ms
    assert abs(dense["ref_dense_ms"] - 3.0349) < 0.01, dense
