"""Tests for E6 (DelBox -> OmegaBox) compiled boundary contracts and CompiledBoundaryAdapter.

Compatible with both `python3 -m unittest` and `pytest`.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = EXP_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.synth.adapter import EvalResult  # noqa: E402
from common.synth.compiled_adapter import (  # noqa: E402
    BoundaryCompileError,
    compile_boundary,
    find_boundaryc_binary,
    load_python_callable,
)
from experiments.omegabox.compiled_adapter import (  # noqa: E402
    E6CompiledAdapter,
    SPEC_DIR,
)


def _mock_e6_suite_pass(*, workspace_dir: Path, context: dict[str, Any]) -> dict[str, Any]:
    del workspace_dir, context
    return {
        "passed": True,
        "metrics": {
            "total_replay_ms": 200.0,
            "ckpt_p95_ms": 1.2,
            "restore_p95_ms": 1.8,
        },
        "checks": {
            "posix_smoke": {"passed": True, "output": "15/15 POSIX passed"},
            "mcts_replay": {"passed": True, "output": "20-node MCTS exact match"},
            "host_immutability": {"passed": True, "output": "host SHA-256 unchanged"},
            "exec_confinement": {"passed": True, "output": "Landlock confinement intact"},
            "liveness_and_lifecycle": {"passed": True, "output": "clean unmount, 0 orphans"},
            "tool_confinement": {"passed": True, "output": "all tool paths inside mount"},
            "tool_semantics": {"passed": True, "output": "tool.{read,write,edit,bash} passed"},
        },
    }


def _mock_e6_suite_fail_host_escape(*, workspace_dir: Path, context: dict[str, Any]) -> dict[str, Any]:
    del workspace_dir, context
    return {
        "passed": False,
        "failure_class": "isolation_violation",
        "metrics": {
            "total_replay_ms": 150.0,
            "ckpt_p95_ms": 0.5,
            "restore_p95_ms": 0.5,
        },
        "checks": {
            "posix_smoke": {"passed": True, "output": "15/15 POSIX passed"},
            "mcts_replay": {"passed": True, "output": "20-node MCTS exact match"},
            "host_immutability": {
                "passed": False,
                "output": "host <project> SHA-256 drifted prior to changes.commit",
            },
            "exec_confinement": {"passed": True, "output": "ok"},
            "liveness_and_lifecycle": {"passed": True, "output": "ok"},
            "tool_confinement": {
                "passed": False,
                "output": "tool.read escaped <mount> via ../../etc/passwd",
            },
            "tool_semantics": {"passed": True, "output": "ok"},
        },
    }


class TestE6CompiledBoundary(unittest.TestCase):
    def test_compile_delbox_and_omegabox_inheritance_and_override(self) -> None:
        delbox_ir, delbox_json = compile_boundary(
            SPEC_DIR / "delbox.dmc",
            SPEC_DIR / "grounding_delbox.toml",
            include_dirs=[SPEC_DIR],
        )
        omega_ir, omega_json = compile_boundary(
            SPEC_DIR / "omegabox.dmc",
            SPEC_DIR / "grounding_omegabox.toml",
            include_dirs=[SPEC_DIR],
        )
        delbox_json.unlink(missing_ok=True)
        omega_json.unlink(missing_ok=True)

        self.assertEqual(delbox_ir["boundary"]["name"], "DelBox")
        self.assertEqual(len(delbox_ir["ports"]), 11)
        self.assertEqual(len(delbox_ir["guarantees"]), 23)

        self.assertEqual(omega_ir["boundary"]["name"], "OmegaBox")
        # 11 DelBox ports + 4 Pi tool ports = 15
        self.assertEqual(len(omega_ir["ports"]), 15)
        # 23 inherited DelBox guarantees + 5 OmegaBox guarantees = 28
        self.assertEqual(len(omega_ir["guarantees"]), 28)

        inherited = [g for g in omega_ir["guarantees"] if g["source_boundary"] == "DelBox"]
        added = [g for g in omega_ir["guarantees"] if g["source_boundary"] == "OmegaBox"]
        self.assertEqual(len(inherited), 23)
        self.assertEqual(len(added), 5)

        # Objective explicitly overrides DelBox objective
        obj = omega_ir["objective"]
        self.assertEqual(obj["source_boundary"], "OmegaBox")
        self.assertEqual(obj["kind"], "weighted_sum")
        self.assertEqual(obj["direction"], "minimize")
        self.assertEqual(len(obj["overridden_objectives"]), 1)
        self.assertEqual(obj["overridden_objectives"][0]["source_boundary"], "DelBox")

    def test_emit_rust_stub_compiles_with_rustc(self) -> None:
        exe = find_boundaryc_binary()
        with tempfile.TemporaryDirectory(prefix="e6_stub_") as tmp:
            stub_rs = Path(tmp) / "omegabox_exterior.rs"
            rlib_out = Path(tmp) / "libomegabox_exterior.rlib"
            proc = subprocess.run(
                [
                    str(exe),
                    "emit-stub",
                    str(SPEC_DIR / "omegabox.dmc"),
                    "-I",
                    str(SPEC_DIR),
                    "--lang",
                    "rust",
                    "-o",
                    str(stub_rs),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            content = stub_rs.read_text(encoding="utf-8")
            self.assertIn("pub trait OmegaBoxExterior", content)
            self.assertIn("pub enum ChangesCommitResult", content)
            self.assertIn("pub enum ToolEditResult", content)
            self.assertIn("fn tool_read(&mut self, k: ToolCall, path: String, off: Option<i64>, lim: Option<i64>) -> TextSlice;", content)
            self.assertIn("fn checkpoint_create(&mut self, ckpt_id_opt: Option<String>) -> CkptInfo;", content)

            rustc = subprocess.run(
                ["rustc", "--crate-type", "lib", str(stub_rs), "-o", str(rlib_out)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(rustc.returncode, 0, msg=f"rustc failed:\n{rustc.stderr}")
            self.assertTrue(rlib_out.is_file())

    def test_real_oracle_callables_resolve_and_static_audit_runs(self) -> None:
        fn_eval = load_python_callable("experiments/omegabox/compiled_adapter.py:run_e6_suite")
        fn_audit = load_python_callable("experiments/omegabox/compiled_adapter.py:run_e6_audit_suite")
        self.assertTrue(callable(fn_eval))
        self.assertTrue(callable(fn_audit))

        # Run real static Rust confinement auditor on a clean minimal Rust file
        with tempfile.TemporaryDirectory(prefix="e6_audit_") as tmp:
            ws = Path(tmp)
            (ws / "src").mkdir()
            (ws / "src" / "main.rs").write_text("fn main() { println!(\"ok\"); }\n", encoding="utf-8")
            clean_res = fn_audit(workspace_dir=ws, context={})
            self.assertTrue(clean_res["passed"], msg=clean_res)

            # Inject a banned /tmp backing path -> real auditor catches it
            (ws / "src" / "main.rs").write_text(
                "fn main() { let _p = \"/tmp/cheat_backing\"; }\n",
                encoding="utf-8",
            )
            bad_res = fn_audit(workspace_dir=ws, context={})
            self.assertFalse(bad_res["passed"], msg="real rust_audit should reject /tmp backing")

    def test_adapter_prompt_sealing_phase1_attribution_and_phase2_objective(self) -> None:
        with tempfile.TemporaryDirectory(prefix="e6_ws_") as tmp:
            ws = Path(tmp)
            (ws / "src").mkdir()
            (ws / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")

            # 1. Passing evaluation on OmegaBox (3-way) + Phase-2 weighted sum check
            adapter_pass = E6CompiledAdapter(
                arm_name="collapsed_rust",
                workspace_dir=ws,
                oracle_overrides={"e6_eval": _mock_e6_suite_pass},
            )
            prompt = adapter_pass.build_prompt("correctness", 1, [])
            self.assertIn(adapter_pass.canonical_sha256, prompt)
            self.assertIn("boundary OmegaBox", prompt)
            self.assertIn("Grounded Exterior Symbol Table", prompt)

            res_pass = adapter_pass.run_tier0(ws)
            self.assertTrue(res_pass.passed, msg=res_pass.feedback)
            self.assertEqual(res_pass.metrics["guarantees_passed"], 28)
            self.assertEqual(res_pass.metrics["guarantees_total"], 28)
            # 200.0 + 10*1.2 + 10*1.8 = 230.0
            self.assertAlmostEqual(res_pass.primary_objective or 0.0, 230.0, places=4)

            # Phase-2 comparison: lower weighted objective is strictly better
            faster = EvalResult(passed=True, primary_objective=185.0)
            slower = EvalResult(passed=True, primary_objective=230.0)
            inadmissible = EvalResult(passed=False, primary_objective=50.0)
            self.assertTrue(adapter_pass.is_better(faster, slower))
            self.assertFalse(adapter_pass.is_better(slower, faster))
            self.assertFalse(adapter_pass.is_better(inadmissible, slower))

            # 2. Failing evaluation: verify exact delbox.dmc / omegabox.dmc file:line attribution
            adapter_fail = E6CompiledAdapter(
                arm_name="collapsed_rust",
                workspace_dir=ws,
                oracle_overrides={"e6_eval": _mock_e6_suite_fail_host_escape},
            )
            res_fail = adapter_fail.run_tier0(ws)
            self.assertFalse(res_fail.passed)
            self.assertIsNone(res_fail.primary_objective)
            failures = res_fail.metrics.get("clause_failures") or []
            self.assertGreaterEqual(len(failures), 2)
            # Should attribute both inherited delbox.dmc host_unchanged/before_commit AND omegabox.dmc tool_confinement!
            files_cited = {Path(f["file"]).name for f in failures}
            self.assertIn("delbox.dmc", files_cited)
            self.assertIn("omegabox.dmc", files_cited)
            for f in failures:
                self.assertGreater(f["line"], 0)
                self.assertIn(f"{f['file']}:{f['line']}", res_fail.feedback)

            # 3. Also verify DelBox 2-way arm compiles and passes cleanly
            delbox_adapter = E6CompiledAdapter(
                arm_name="delbox_2way",
                workspace_dir=ws,
                oracle_overrides={"e6_eval": _mock_e6_suite_pass},
            )
            res_delbox = delbox_adapter.run_tier0(ws)
            self.assertTrue(res_delbox.passed, msg=res_delbox.feedback)
            self.assertEqual(res_delbox.metrics["guarantees_total"], 23)

    def test_negative_delbox_composition_conflicts_rejected_at_compile_time(self) -> None:
        with tempfile.TemporaryDirectory(prefix="e6_neg_") as tmp:
            # Conflict A: Secret vs public state clash on `host_tree`
            bad_secret_bnd = Path(tmp) / "bad_secret.dmc"
            bad_secret_bnd.write_text(
                """
boundary BadSecretBox[t: Thread, b: Branch, c: Checkpoint, k: ExecCall] {
  compose DelBox[t, b, c, k]
  secret host_tree[b]: FsTree
  guarantee always noninterference(host_tree[b], view(SessionStatus))
}
""",
                encoding="utf-8",
            )
            with self.assertRaises(BoundaryCompileError) as ctx_sec:
                compile_boundary(
                    bad_secret_bnd,
                    SPEC_DIR / "grounding_delbox.toml",
                    include_dirs=[SPEC_DIR],
                )
            self.assertIn("E_SECRET_STATE_CLASH", ctx_sec.exception.stderr)

            # Conflict B: Logical contradiction composing DelBox with `!deadlock_free`
            bad_contra_bnd = Path(tmp) / "bad_contra.dmc"
            bad_contra_bnd.write_text(
                """
boundary BadContraBox[t: Thread, b: Branch, c: Checkpoint, k: ExecCall] {
  compose DelBox[t, b, c, k]
  guarantee always (!deadlock_free)
}
""",
                encoding="utf-8",
            )
            with self.assertRaises(BoundaryCompileError) as ctx_contra:
                compile_boundary(
                    bad_contra_bnd,
                    SPEC_DIR / "grounding_delbox.toml",
                    include_dirs=[SPEC_DIR],
                )
            self.assertIn("E_CONTRADICTORY_GUARANTEES", ctx_contra.exception.stderr)

            # Conflict C: Port type clash (same arity, incompatible parameter type on BranchSwitch)
            bad_port_ty_bnd = Path(tmp) / "bad_port_ty.dmc"
            bad_port_ty_bnd.write_text(
                """
boundary BadPortTypeBox[t: Thread, b: Branch, c: Checkpoint, k: ExecCall] {
  compose DelBox[t, b, c, k]
  port BranchSwitch(name: Int) -> ActiveInfo
}
""",
                encoding="utf-8",
            )
            with self.assertRaises(BoundaryCompileError) as ctx_pty:
                compile_boundary(
                    bad_port_ty_bnd,
                    SPEC_DIR / "grounding_delbox.toml",
                    include_dirs=[SPEC_DIR],
                )
            self.assertIn("E_PORT_TYPE_CLASH", ctx_pty.exception.stderr)


if __name__ == "__main__":
    unittest.main()
