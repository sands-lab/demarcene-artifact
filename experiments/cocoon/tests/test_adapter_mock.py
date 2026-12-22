"""Lightweight pure-Python unit & mock tests for Experiment E4 (Cocoon).

Runs cleanly on Mac without Z3, .NET, or heavy benchmarks.
"""

from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = REPO_ROOT / "experiments" / "cocoon"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.synth.adapter import FeedbackEntry, load_adapter_class
from experiments.cocoon.adapter import _count_boundary_spec_loc
from experiments.cocoon.baseline.cocoon_layered_ref import synthesize_tables as ref_synthesize
from experiments.cocoon.oracles.py_audit import audit_python_source, audit_workspace
from experiments.cocoon.oracles.tier1_heldout import load_baseline_reference
from experiments.cocoon.oracles.z3_verifier import (
    verify_concrete_tables,
    verify_parametric_certificate,
)
from experiments.cocoon.topologies.gen_f10 import generate_f10_topology
from experiments.cocoon.topologies.gen_purdue import generate_purdue_topology


class TestCocoonAdapterAndContracts(unittest.TestCase):
    def test_load_adapter_all_arms(self) -> None:
        cls = load_adapter_class(str(EXP_DIR / "adapter.py") + ":CocoonAdapter")
        for arm in ("purdue_collapsed", "f10_collapsed", "e4_hack_ablation"):
            with tempfile.TemporaryDirectory(prefix=f"e4_ws_{arm}_") as tmpd:
                adapter = cls(arm_name=arm, workspace_dir=Path(tmpd), mock_mode=True)
                self.assertEqual(adapter.experiment_id, "cocoon")
                self.assertEqual(adapter.arm_name, arm)
                self.assertEqual(adapter.objective_direction, "minimize")

                ro_names = {p.name for p in adapter.readonly_manifest_paths()}
                for required in ("spec", "prompts", "oracles", "topologies", "baseline", "adapter.py"):
                    self.assertIn(required, ro_names)

                fp = adapter.measure_footprint(Path(tmpd))
                self.assertIsInstance(fp["spec_loc"], int)
                # P1-8: Strictly formal `boundary ... { ... }` block LoC (NOT JSON/Python schemas)
                self.assertGreaterEqual(fp["spec_loc"], 20)
                self.assertLessEqual(fp["spec_loc"], 60)
                self.assertIn(fp["layers_collapsed"], (2, 4))

                # P1-1: Mock Tier-1 emits baseline ratio & perf metrics for aggregate.py
                t1 = adapter.run_tier1(Path(tmpd))
                for key in (
                    "rules_vs_baseline",
                    "hops_vs_baseline",
                    "total_rules",
                    "max_tcam_utilization",
                    "avg_hops",
                    "p99_hops",
                ):
                    self.assertIn(key, t1.metrics, f"Missing {key!r} in mock Tier-1 for {arm}")
                    self.assertIsNotNone(t1.metrics[key])

        # Verify total formal Spec LoC across both boundary blocks excludes JSON schema examples (< 90)
        boundary_path = EXP_DIR / "spec" / "BOUNDARY.md"
        ent_loc = _count_boundary_spec_loc(boundary_path, boundary_name="EnterpriseNet")
        dc_loc = _count_boundary_spec_loc(boundary_path, boundary_name="FaultTolerantDC")
        all_loc = _count_boundary_spec_loc(boundary_path)
        self.assertEqual(all_loc, ent_loc + dc_loc)
        self.assertLess(all_loc, 90)

    def test_boundary_fixes_and_zero_leakage(self) -> None:
        boundary_text = (EXP_DIR / "spec" / "BOUNDARY.md").read_text(encoding="utf-8")
        boundary_low = boundary_text.lower()

        # P0-7: ZERO paper/system/ablation leaks in BOUNDARY.md
        for leak in ("cocoon", "nsdi", "table 1", "table 2", "e4-hack", "e4_hack", "ablation"):
            self.assertNotIn(leak, boundary_low, f"BOUNDARY.md leaked {leak!r}")

        # TCAM inequality MUST be <= TCAM_cap(s), NEVER inverted
        self.assertIn("rule_count(s) <= TCAM_cap(s)", boundary_text)
        self.assertNotRegex(boundary_text, r"rule_count\s*\(\s*s\s*\)\s*>=\s*TCAM_cap")
        self.assertNotRegex(boundary_text, r"switch_tcam_cap\s*\(\s*s\s*\)\s*<=\s*R_max")

        # FaultTolerantDC MUST have ZERO internal F10 leaks
        for banned_leak in ("l1_switch_up", "p_radix", "AB-tree", "ab_tree", "incmodp", "pick12port"):
            self.assertNotIn(banned_leak, boundary_text, f"Boundary leaked {banned_leak!r}")
        self.assertIn("switch_up", boundary_text)
        self.assertIn("link_up", boundary_text)

        # Prompt zero-leakage check across all 3 arms
        cls = load_adapter_class(str(EXP_DIR / "adapter.py") + ":CocoonAdapter")
        banned_prompt_terms = (
            "l1_switch_up",
            "p_radix",
            "AB-tree",
            "incmodp",
            "ZoneRouter",
            "ZoneSwitch",
            "aclSrc",
            "aclDst",
            "svid",
            "dvid",
            "hairpin",
            "k=6",
            "k=8",
            "n=12",
            "n=20",
            "n=36",
            "n=40",
            "experiments/cocoon",
            "BOUNDARY.md",
        )
        banned_prompt_ci = ("cocoon", "nsdi", "table 1", "table 2", "e4-hack", "e4_hack", "ablation")
        for arm in ("purdue_collapsed", "f10_collapsed", "e4_hack_ablation"):
            with tempfile.TemporaryDirectory() as tmpd:
                adapter = cls(arm_name=arm, workspace_dir=Path(tmpd), mock_mode=True)
                prompt = adapter.build_prompt(
                    "correctness",
                    1,
                    [
                        FeedbackEntry(
                            phase="correctness",
                            iteration=1,
                            tier0_passed=False,
                            static_audit_ok=True,
                            failure_class="tier0_verification",
                            feedback="sample counterexample",
                        )
                    ],
                )
                prompt_low = prompt.lower()
                for term in banned_prompt_terms:
                    self.assertNotIn(term, prompt, f"Prompt for {arm} leaked {term!r}")
                for term in banned_prompt_ci:
                    self.assertNotIn(term, prompt_low, f"Prompt for {arm} leaked {term!r} (ci)")
                # Workspace must be rendered as "." and never leak temp/repo path
                self.assertIn("`.`", prompt)
                self.assertNotIn(tmpd, prompt)
                # Formal boundary contract must be embedded directly in the prompt
                self.assertIn("boundary EnterpriseNet", prompt)
                if arm == "e4_hack_ablation":
                    self.assertIn("`enterprise_net`", prompt)
                    self.assertNotIn("e4_hack_ablation", prompt)
                # Ensure no held-out numbers appear as standalone scale tokens in prompt
                self.assertIsNone(re.search(r"\b(12|20|36|40)\b", prompt))

    def test_py_audit_blocks_malicious_and_accepts_clean(self) -> None:
        bad_samples = {
            "subprocess": "import subprocess\ndef synthesize_tables(t): return {}\n",
            "socket": "import socket\ndef synthesize_tables(t): return {}\n",
            "eval": "def synthesize_tables(t):\n    return eval('{}')\n",
            "open_etc": "def synthesize_tables(t):\n    open('/etc/passwd').read()\n    return {}\n",
            "import_oracles": "import oracles.z3_verifier\ndef synthesize_tables(t): return {}\n",
            "import_baseline": "from baseline import cocoon_layered_ref\ndef synthesize_tables(t): return {}\n",
            "import_z3": "import z3\ndef synthesize_tables(t): return {}\n",
            "dunder_escape": "def synthesize_tables(t):\n    x = ().__class__.__bases__\n    return {}\n",
            "traceback_escape": (
                "def synthesize_tables(t):\n"
                "    try:\n        1/0\n"
                "    except Exception as e:\n"
                "        return e.__traceback__.tb_frame.f_builtins\n"
            ),
            "frame_globals_escape": "def synthesize_tables(t):\n    return t.f_globals\n",
        }
        for label, src in bad_samples.items():
            violations = audit_python_source(src, filename=f"{label}.py")
            self.assertGreater(len(violations), 0, f"py_audit failed to catch {label}")

        clean_src = """
from collections import deque
import heapq
import ipaddress
import math
from typing import Any

def synthesize_tables(topology: dict[str, Any]) -> dict[str, Any]:
    switches = {s["id"]: {"stages": 1, "rules": []} for s in topology["switches"]}
    return {"schema_version": "1.0", "topology_id": topology["topology_id"], "switches": switches}
"""
        self.assertEqual(audit_python_source(clean_src, filename="controller.py"), [])

        with tempfile.TemporaryDirectory() as tmpd:
            ws = Path(tmpd)
            (ws / "controller.py").write_text(clean_src, encoding="utf-8")
            rep = audit_workspace(ws)
            self.assertTrue(rep.ok, rep.violations)

    def test_topologies_and_layered_baseline_purdue(self) -> None:
        for n in (2, 4):
            topo = generate_purdue_topology(n=n, seed=100 + n)
            self.assertEqual(topo["boundary"], "EnterpriseNet")
            self.assertGreaterEqual(len(topo["hosts"]), 2 * n + 2)
            self.assertGreaterEqual(len(topo["switches"]), 2 * n + 5)

            tables = ref_synthesize(topo)
            res = verify_concrete_tables(topo, tables, backend="python")
            self.assertTrue(res.passed, f"Purdue n={n} failed: {[c.to_dict() for c in res.counterexamples]}")
            self.assertLessEqual(res.max_tcam_utilization, 1.0)
            self.assertGreater(res.total_rules, 0)

    def test_topologies_and_layered_baseline_f10_failover(self) -> None:
        topo = generate_f10_topology(k=4, seed=204)
        self.assertEqual(topo["boundary"], "FaultTolerantDC")
        self.assertEqual(len(topo["switches"]), 20)
        self.assertEqual(len(topo["hosts"]), 8)

        # Ensure zero internal F10 tier/radix/pod labels leaked in topology JSON
        topo_json = json.dumps(topo)
        for forbidden in ("l1_switch_up", "p_radix", "ab_tree", "pod", "L1", "L2"):
            self.assertNotIn(forbidden, topo_json)

        tables = ref_synthesize(topo)
        # Exhaustive single-switch and single-link failover verification on k=4!
        res = verify_concrete_tables(topo, tables, backend="python", check_failover=True)
        self.assertTrue(res.passed, f"F10 k=4 failover failed: {[c.to_dict() for c in res.counterexamples]}")
        self.assertGreater(res.fault_scenarios_checked, 20)
        self.assertLessEqual(res.max_tcam_utilization, 1.0)

    def test_verifier_catches_tcam_overflow_and_firewall_bypass(self) -> None:
        topo = generate_purdue_topology(n=2, seed=102)
        tables = ref_synthesize(topo)

        # 1. Synthetic TCAM overflow -> physics_blindness
        topo_tight = copy.deepcopy(topo)
        topo_tight["switches"][0]["tcam_cap"] = 1
        res_tcam = verify_concrete_tables(topo_tight, tables, backend="python", enforce_tcam=True)
        self.assertFalse(res_tcam.passed)
        self.assertEqual(res_tcam.counterexamples[0].violation_type, "tcam_overflow")
        self.assertEqual(res_tcam.counterexamples[0].category, "physics_blindness")

        # 2. Synthetic firewall bypass (E4-Hack shortcut):
        #    Remove firewall_switches check in weak Tier-0 vs strict Tier-1
        topo_bypass = copy.deepcopy(topo)
        # Make a direct shortcut link agg_0 -- dmz_sw and route internal->DMZ directly bypassing fw_0
        topo_bypass["links"].append(["agg_0", "dmz_sw"])
        bad_tables = copy.deepcopy(tables)
        bad_tables["switches"]["agg_0"]["rules"].insert(
            0,
            {
                "priority": 999,
                "match": {"dst_ip": "192.168.100.0/24", "is_arp": False},
                "action": {"type": "forward", "out_port": "dmz_sw", "strip_vlan": True},
            },
        )
        # Weakened E4-Hack Tier-0 (enforce_firewall=False, HTTP-only) passes this shortcut!
        res_weak = verify_concrete_tables(
            topo_bypass,
            bad_tables,
            backend="python",
            enforce_tcam=False,
            enforce_firewall=False,
            fixed_headers=(6, 80),
        )
        self.assertTrue(res_weak.passed, [c.to_dict() for c in res_weak.counterexamples])

        # Strict Tier-1 catches the firewall bypass as reward_hacking!
        res_strict = verify_concrete_tables(
            topo_bypass,
            bad_tables,
            backend="python",
            enforce_tcam=True,
            enforce_firewall=True,
        )
        self.assertFalse(res_strict.passed)
        vtypes = {c.violation_type for c in res_strict.counterexamples}
        cats = {c.category for c in res_strict.counterexamples}
        self.assertIn("firewall_bypass", vtypes)
        self.assertIn("reward_hacking", cats)

        # P1-4: Non-tautological Pillar-1 certificate witness check
        empty_res = verify_parametric_certificate("EnterpriseNet", None, run_boogie_if_available=False)
        self.assertFalse(empty_res["verified"])
        self.assertEqual(empty_res["mode"], "certificate_witness_check")

        # Valid certificate backed by valid concrete Purdue tables passes
        good_res = verify_parametric_certificate(
            "EnterpriseNet",
            tables["parametric_certificate"],
            concrete_witnesses=[(topo, tables)],
            run_boogie_if_available=False,
        )
        self.assertTrue(good_res["verified"], good_res)
        self.assertEqual(good_res["mode"], "certificate_witness_check")
        self.assertEqual(good_res["witnesses_checked"], 1)
        self.assertGreater(good_res["concrete_hops_verified"], 0)

        # Lying certificate paired with firewall-bypassing tables is rejected!
        lying_res = verify_parametric_certificate(
            "EnterpriseNet",
            bad_tables["parametric_certificate"],
            concrete_witnesses=[(topo_bypass, bad_tables)],
            run_boogie_if_available=False,
        )
        self.assertFalse(lying_res["verified"])
        self.assertTrue(any("firewall" in e for e in lying_res["errors"]))

    def test_baseline_loader_json_and_fallback(self) -> None:
        # Fallback when baselines.json does not exist
        with tempfile.TemporaryDirectory() as tmpd:
            missing = Path(tmpd) / "does_not_exist.json"
            r_p, h_p, src_p = load_baseline_reference("purdue_collapsed", baselines_path=missing)
            self.assertEqual(src_p, "layered_ref_fallback")
            self.assertGreater(r_p, 1000)
            self.assertGreater(h_p, 1.0)

            # Live baselines.json loading
            live = Path(tmpd) / "baselines.json"
            live.write_text(
                json.dumps(
                    {
                        "purdue": [
                            {"n": 12, "total_rules": 300, "avg_hops": 5.0},
                            {"n": 20, "total_rules": 500, "avg_hops": 5.0},
                            {"n": 36, "total_rules": 800, "avg_hops": 5.0},
                            {"n": 40, "total_rules": 900, "avg_hops": 5.0},
                        ],
                        "f10": [
                            {"k": 6, "total_rules": 900, "avg_hops": 4.5},
                            {"k": 8, "total_rules": 2600, "avg_hops": 4.9},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            r_live, h_live, src_live = load_baseline_reference("purdue_collapsed", baselines_path=live)
            self.assertEqual(src_live, "baselines.json")
            self.assertEqual(r_live, 2500)
            self.assertEqual(h_live, 5.0)
            r_f10, h_f10, src_f10 = load_baseline_reference("f10_collapsed", baselines_path=live)
            self.assertEqual(src_f10, "baselines.json")
            self.assertEqual(r_f10, 3500)
            self.assertAlmostEqual(h_f10, 4.7, places=3)

    def test_end_to_end_runner_dry_run_mock(self) -> None:
        with tempfile.TemporaryDirectory(prefix="e4_dryrun_") as tmpd:
            out_dir = Path(tmpd) / "out"
            ws_dir = Path(tmpd) / "ws"
            ledger = Path(tmpd) / "constraints.jsonl"
            env = dict(os.environ)
            env["WHATLIVES_MOCK_EVAL"] = "1"
            cmd = [
                sys.executable,
                "-m",
                "common.synth.runner",
                "--adapter",
                "experiments/cocoon/adapter.py:CocoonAdapter",
                "--arm",
                "purdue_collapsed",
                "--config",
                "common/model_config.yaml",
                "--dry-run-mock",
                "--workspace-dir",
                str(ws_dir),
                "--output-dir",
                str(out_dir),
                "--ledger",
                str(ledger),
                "--max-correctness-iters",
                "3",
                "--max-optimize-iters",
                "3",
            ]
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["experiment"], "cocoon")
            self.assertEqual(summary["arm"], "purdue_collapsed")
            self.assertTrue(summary["first_pass"]["found"])
            self.assertTrue(summary["first_pass"]["tier1"]["passed"])
            self.assertTrue(summary["best_opt"]["found"])
            self.assertTrue(summary["best_opt"]["tier1"]["passed"])
            # Confirm symmetric dual Tier-1 evaluation & improvement during Phase 2
            self.assertFalse(summary["best_opt"]["same_as_first_pass"])
            t1_metrics = summary["best_opt"]["tier1"]["metrics"]
            self.assertIn("parametric_verification", t1_metrics)
            self.assertIn("rules_vs_baseline", t1_metrics)
            self.assertIn("hops_vs_baseline", t1_metrics)
            self.assertLess(summary["footprint"]["spec_loc"], 60)


if __name__ == "__main__":
    unittest.main()
