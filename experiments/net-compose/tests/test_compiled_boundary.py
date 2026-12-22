"""LIVE end-to-end tests for E5 (NetCompose: B1 -> B2 -> B3) compiled boundaries.

Runs the REAL Go discrete-event simulator (`net-eval`) through `E5CompiledAdapter`
on passing interiors (`modular_union` + archived `best_opt` snapshots) and the
failing naive baseline (`ren_over_ddc_naive`), verifying exact `.dmc` `file:line`
clause attribution and Phase-2 compiled objective scoring.

Compatible with both `python3 -m unittest` and `pytest`.
"""

from __future__ import annotations

import importlib.util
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

from common.synth.compiled_adapter import (  # noqa: E402
    BoundaryCompileError,
    compile_boundary,
    find_boundaryc_binary,
)


def _load_e5_compiled_adapter_mod() -> Any:
    name = "_e5_compiled_adapter_test_mod"
    if name in sys.modules:
        return sys.modules[name]
    path = EXP_DIR / "compiled_adapter.py"
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


E5_MOD = _load_e5_compiled_adapter_mod()
E5CompiledAdapter = E5_MOD.E5CompiledAdapter
SPEC_DIR = E5_MOD.SPEC_DIR
GROUNDING_PATH = E5_MOD.GROUNDING_PATH


class TestE5CompiledBoundaryLive(unittest.TestCase):
    def test_compile_b1_b2_b3_hierarchy_and_indexed_expansion(self) -> None:
        ir1, p1 = compile_boundary(SPEC_DIR / "b1_survivable.dmc", GROUNDING_PATH, include_dirs=[SPEC_DIR])
        ir2, p2 = compile_boundary(SPEC_DIR / "b2_unified.dmc", GROUNDING_PATH, include_dirs=[SPEC_DIR])
        ir3, p3 = compile_boundary(SPEC_DIR / "b3_interdomain.dmc", GROUNDING_PATH, include_dirs=[SPEC_DIR])
        for p in (p1, p2, p3):
            p.unlink(missing_ok=True)

        # B1: 4 ports, 3 guarantees
        self.assertEqual(ir1["boundary"]["name"], "SurvivableDataPlane")
        self.assertEqual(len(ir1["ports"]), 4)
        self.assertEqual(len(ir1["guarantees"]), 3)

        # B2 composes B1: 4 + 3 = 7 ports, 3 + 4 = 7 guarantees, overrides B1 objective
        self.assertEqual(ir2["boundary"]["name"], "SelfStabilizingDomain")
        self.assertEqual(len(ir2["ports"]), 7)
        self.assertEqual(len(ir2["guarantees"]), 7)
        self.assertEqual(ir2["objective"]["source_boundary"], "SelfStabilizingDomain")
        self.assertEqual(len(ir2["objective"]["overridden_objectives"]), 1)
        self.assertEqual(ir2["objective"]["overridden_objectives"][0]["source_boundary"], "SurvivableDataPlane")

        # B3 indexed-composes SelfStabilizingDomain[dom] for dom in CapableDomains (as1, as3)
        self.assertEqual(ir3["boundary"]["name"], "ExtensibleInterDomain")
        self.assertEqual(len(ir3["ports"]), 12)
        self.assertEqual(len(ir3["secrets"]), 3)
        # 2 expanded instances * 7 B2 guarantees + 6 B3 guarantees = 20
        self.assertEqual(len(ir3["guarantees"]), 20)
        as1_g = [g for g in ir3["guarantees"] if g.get("instance") == "SelfStabilizingDomain[dom=as1]"]
        as3_g = [g for g in ir3["guarantees"] if g.get("instance") == "SelfStabilizingDomain[dom=as3]"]
        self.assertEqual(len(as1_g), 7)
        self.assertEqual(len(as3_g), 7)
        ni_g = [g for g in ir3["guarantees"] if g["kind"] == "noninterference"]
        self.assertEqual(len(ni_g), 3)

    def test_emit_go_stub_compiles_with_go_vet_and_build(self) -> None:
        exe = find_boundaryc_binary()
        with tempfile.TemporaryDirectory(prefix="e5_go_stub_") as tmp:
            tmp_dir = Path(tmp)
            (tmp_dir / "go.mod").write_text("module stubcheck\n\ngo 1.21\n", encoding="utf-8")
            out_go = tmp_dir / "extensible_interdomain.go"
            proc = subprocess.run(
                [
                    str(exe),
                    "emit-stub",
                    str(SPEC_DIR / "b3_interdomain.dmc"),
                    "-I",
                    str(SPEC_DIR),
                    "--lang",
                    "go",
                    "-o",
                    str(out_go),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            src = out_go.read_text(encoding="utf-8")
            self.assertIn("type ExtensibleInterDomainExterior interface", src)
            self.assertIn("BootstrapHost(tp EdgeTP, h Host) BootstrapInfo", src)
            self.assertIn("CtrlLiveView(c Ctrl) ControllerView", src)
            self.assertIn("OnHostSend(tp EdgeTP, pkt_id int64, h Host, a Arch, dst_dom Domain, dst_h Host, payload []byte) []EdgeAction", src)
            # Secrets must NOT be exposed in the exterior interface
            self.assertNotIn("ObserveDomainSecret", src)

            vet = subprocess.run(["go", "vet", "./..."], cwd=str(tmp_dir), capture_output=True, text=True, check=False)
            self.assertEqual(vet.returncode, 0, msg=f"go vet failed:\n{vet.stderr}")
            bld = subprocess.run(["go", "build", "./..."], cwd=str(tmp_dir), capture_output=True, text=True, check=False)
            self.assertEqual(bld.returncode, 0, msg=f"go build failed:\n{bld.stderr}")

    def test_live_e5_passing_modular_union_and_failing_ren_over_ddc_naive(self) -> None:
        # 1. Passing reference interior: modular_union on B2
        adapter_pass = E5CompiledAdapter(arm_name="b2_unified", baseline_name="modular_union")
        prompt = adapter_pass.build_prompt("correctness", 1, [])
        self.assertIn(adapter_pass.canonical_sha256, prompt)
        self.assertIn("boundary SelfStabilizingDomain", prompt)

        res_pass = adapter_pass.run_tier0(adapter_pass.workspace_dir)
        self.assertTrue(res_pass.passed, msg=res_pass.feedback)
        self.assertEqual(res_pass.metrics["guarantees_passed"], 7)
        self.assertEqual(res_pass.metrics["guarantees_total"], 7)
        self.assertIsNotNone(res_pass.primary_objective)
        self.assertGreater(res_pass.primary_objective or 0.0, 0.0)
        self.assertEqual(len(res_pass.metrics.get("objective_vector") or []), 4)

        # 2. Failing naive baseline: ren_over_ddc_naive on B2
        adapter_fail = E5CompiledAdapter(arm_name="b2_unified", baseline_name="ren_over_ddc_naive")
        res_fail = adapter_fail.run_tier0(adapter_fail.workspace_dir)
        self.assertFalse(res_fail.passed)
        self.assertIsNone(res_fail.primary_objective)

        failures = res_fail.metrics.get("clause_failures") or []
        self.assertGreaterEqual(len(failures), 4, msg=res_fail.feedback)
        files_cited = {Path(f["file"]).name for f in failures}
        # Attributed across BOTH composed b1_survivable.dmc and enclosing b2_unified.dmc!
        self.assertIn("b1_survivable.dmc", files_cited)
        self.assertIn("b2_unified.dmc", files_cited)
        for f in failures:
            self.assertGreater(f["line"], 0)
            self.assertIn(f"{f['file']}:{f['line']}", res_fail.feedback)

        # Verify Phase-2 comparison rejects inadmissible failing candidate
        self.assertFalse(adapter_pass.is_better(res_fail, res_pass))
        self.assertTrue(adapter_pass.is_better(res_pass, res_fail))

    def test_live_e5_archived_synthesized_best_opt_interiors_b2_and_b3(self) -> None:
        b2_snap = REPO_ROOT / "results" / "net-compose" / "b2_unified" / "snapshots" / "best_opt"
        b3_snap = REPO_ROOT / "results" / "net-compose" / "b3_interdomain" / "snapshots" / "best_opt"

        if b2_snap.is_dir():
            adapter_b2 = E5CompiledAdapter(arm_name="b2_unified", workspace_dir=b2_snap)
            audit_b2 = adapter_b2.static_audit(b2_snap)
            self.assertTrue(audit_b2.ok, msg=audit_b2.violations)
            res_b2 = adapter_b2.run_tier0(b2_snap)
            self.assertTrue(res_b2.passed, msg=res_b2.feedback)
            self.assertIsNotNone(res_b2.primary_objective)

            # Synthesized best_opt should strictly beat modular_union on compiled Phase-2 objective!
            mod_res = E5CompiledAdapter(arm_name="b2_unified", baseline_name="modular_union").run_tier0(b2_snap)
            self.assertTrue(mod_res.passed)
            self.assertTrue(
                adapter_b2.is_better(res_b2, mod_res),
                msg=f"expected best_opt ({res_b2.primary_objective}) < modular_union ({mod_res.primary_objective})",
            )

        if b3_snap.is_dir():
            adapter_b3 = E5CompiledAdapter(arm_name="b3_interdomain", workspace_dir=b3_snap)
            audit_b3 = adapter_b3.static_audit(b3_snap)
            self.assertTrue(audit_b3.ok, msg=audit_b3.violations)
            res_b3 = adapter_b3.run_tier0(b3_snap)
            self.assertTrue(res_b3.passed, msg=res_b3.feedback)
            self.assertEqual(res_b3.metrics["guarantees_passed"], 20)
            self.assertEqual(res_b3.metrics["guarantees_total"], 20)
            self.assertIsNotNone(res_b3.primary_objective)

    def test_negative_e5_compile_time_conflicts_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="e5_neg_") as tmp:
            # Conflict A: Inter-domain confidentiality clash (exposing B3's `secret domain_secret[dom]` as public `state`)
            bad_conf = Path(tmp) / "leaky_interdomain.dmc"
            bad_conf.write_text(
                """
boundary LeakyInterDomain[dom: Domain, tp: EdgeTP, s: Switch, c: Ctrl, e: Link, d: Dest, h: Host, a: Arch, p: PeerLink] {
  compose ExtensibleInterDomain[dom, tp, s, c, e, d, h, a, p]
  state domain_secret[dom]: Bytes
  guarantee always (legacy_hosts_receive_unmodified_ipv4)
}
""",
                encoding="utf-8",
            )
            with self.assertRaises(BoundaryCompileError) as ctx1:
                compile_boundary(bad_conf, GROUNDING_PATH, include_dirs=[SPEC_DIR])
            self.assertIn("E_SECRET_STATE_CLASH", ctx1.exception.stderr)

            # Conflict B: Contradictory routing SLA guarantee when composing B1
            bad_route = Path(tmp) / "contra_route.dmc"
            bad_route.write_text(
                """
boundary ContraRoute[s: Switch, e: Link, d: Dest] {
  compose SurvivableDataPlane[s, e, d]
  assume quiescent_after(t) and phys_connected_all(d)
  guarantee always (!loop_free_forwarding(d))
}
""",
                encoding="utf-8",
            )
            exe = find_boundaryc_binary()
            proc = subprocess.run(
                [str(exe), "check", str(bad_route), "-I", str(SPEC_DIR)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("E_CONTRADICTORY_GUARANTEES", proc.stderr)

            # Conflict C: Port type clash (same name & arity on Send, mismatched payload type)
            bad_port_ty = Path(tmp) / "port_ty_clash.dmc"
            bad_port_ty.write_text(
                """
boundary BadPortTypeNet[s: Switch, e: Link, d: Dest] {
  compose SurvivableDataPlane[s, e, d]
  port Send(s: Switch, d: Dest, pkt: Bytes)
}
""",
                encoding="utf-8",
            )
            with self.assertRaises(BoundaryCompileError) as ctx3:
                compile_boundary(bad_port_ty, GROUNDING_PATH, include_dirs=[SPEC_DIR])
            self.assertIn("E_PORT_TYPE_CLASH", ctx3.exception.stderr)


if __name__ == "__main__":
    unittest.main()
