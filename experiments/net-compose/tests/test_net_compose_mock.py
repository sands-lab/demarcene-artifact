"""Pure-Python unit & mock integration tests for E5 net-compose.

Runs locally without invoking any LLM or heavy benchmark:
- Adapter loading & readonly manifest checks for all 6 arms
- Zero-leakage prompt audit across all 6 arms (both phases)
- Strict Go static auditor tests (import bans, directives, AND mutable package-level var telepathy guard!)
- model_config.yaml budget override verification
- End-to-end ``common.synth.runner --dry-run-mock`` verification (including constraints.jsonl logging)
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = EXP_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.synth.adapter import FeedbackEntry, load_adapter_class
from common.synth.runner import load_model_config

ALL_ARMS = (
    "b1_survivable",
    "b2_unified",
    "b3_interdomain",
    "ablation_no_corrupt",
    "ablation_no_flood",
    "ablation_no_legacy",
)


def _load_static_audit():
    path = EXP_DIR / "oracles" / "static_audit.py"
    spec = importlib.util.spec_from_file_location("_test_e5_static_audit", str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_test_e5_static_audit"] = mod
    spec.loader.exec_module(mod)
    return mod


class TestNetComposeAdapterLoading(unittest.TestCase):
    def test_load_adapter_all_six_arms(self) -> None:
        cls = load_adapter_class(f"{EXP_DIR / 'adapter.py'}:NetComposeAdapter")
        with tempfile.TemporaryDirectory() as tmp:
            for arm in ALL_ARMS:
                inst = cls(arm_name=arm, workspace_dir=Path(tmp) / arm, mock_mode=True)
                self.assertEqual(inst.experiment_id, "net-compose")
                self.assertEqual(inst.arm_name, arm)
                self.assertEqual(inst.objective_direction, "minimize")
                ro_names = {p.name for p in inst.readonly_manifest_paths()}
                for expected in ("spec", "prompts", "oracles", "sim", "adapter.py"):
                    self.assertIn(expected, ro_names)
                fp = inst.measure_footprint(Path(tmp) / arm)
                self.assertGreaterEqual(fp["spec_loc"], 12)

    def test_invalid_arm_rejected(self) -> None:
        cls = load_adapter_class(f"{EXP_DIR / 'adapter.py'}:NetComposeAdapter")
        with self.assertRaises(ValueError):
            cls(arm_name="bogus_arm", mock_mode=True)

    def test_model_config_override(self) -> None:
        resolved = load_model_config(
            REPO_ROOT / "common" / "model_config.yaml",
            experiment_id="net-compose",
            arm_name="b2_unified",
            backend_override="mock",
        )
        self.assertEqual(resolved.budgets.tier0_timeout_sec, 120.0)
        self.assertEqual(resolved.budgets.tier1_timeout_sec, 600.0)


class TestZeroLeakagePrompts(unittest.TestCase):
    FORBIDDEN_TERMS = (
        "ddc",
        "link reversal",
        "link-reversal",
        "gafni",
        "bertsekas",
        "renaissance",
        "replydb",
        "beforeprevtag",
        "trotsky",
        "clash",
        "c1-c5",
        "ablation",
        "no_corrupt",
        "no_flood",
        "no_legacy",
        "tier-1",
        "tier1",
        "held-out",
        "heldout",
        "telstra",
        "fat-tree",
        "fattree",
        "57-node",
        "modular_union",
        "ren_over_ddc",
    )

    def test_all_arms_and_phases_zero_leakage(self) -> None:
        cls = load_adapter_class(f"{EXP_DIR / 'adapter.py'}:NetComposeAdapter")
        sample_fb = [
            FeedbackEntry(
                phase="correctness",
                iteration=1,
                tier0_passed=False,
                static_audit_ok=True,
                failure_class="correctness",
                feedback="Failed scenario under ablation_no_corrupt: delivery_rate=0.7",
            )
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for arm in ALL_ARMS:
                adapter = cls(arm_name=arm, workspace_dir=Path(tmp) / arm, mock_mode=True)
                for phase in ("correctness", "optimize"):
                    prompt = adapter.build_prompt(phase, 2, sample_fb)
                    # Must expose the Go exterior interfaces
                    self.assertIn("SwitchNode", prompt)
                    self.assertIn("ControllerNode", prompt)
                    self.assertIn("EdgeTP", prompt)
                    self.assertIn("InteriorFactory", prompt)

                    low = prompt.lower()
                    for term in self.FORBIDDEN_TERMS:
                        self.assertNotIn(
                            term,
                            low,
                            msg=f"Leakage term {term!r} found in prompt for arm={arm} phase={phase}",
                        )


class TestGoStaticAuditorAntiTelepathy(unittest.TestCase):
    CLEAN_CANDIDATE = """package candidate

import (
\t"encoding/json"
\t"netcompose/pkg/sim"
)

const maxHops = 24

type Factory struct{}

var _ sim.InteriorFactory = (*Factory)(nil)

func NewFactory() sim.InteriorFactory { return &Factory{} }

func (f *Factory) Name() string { return "clean" }
func (f *Factory) NewSwitch(cfg sim.SwitchConfig) sim.SwitchNode {
\tvar localVar = 1
\t_ = localVar
\t_, _ = json.Marshal(cfg.ID)
\treturn nil
}
func (f *Factory) NewController(cfg sim.ControllerConfig) sim.ControllerNode { return nil }
func (f *Factory) NewEdgeTP(cfg sim.EdgeTPConfig) sim.EdgeTP { return nil }
"""

    def _audit_code(self, code: str):
        mod = _load_static_audit()
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "candidate" / "interior.go"
            cand.parent.mkdir(parents=True, exist_ok=True)
            cand.write_text(code, encoding="utf-8")
            return mod.audit_workspace(Path(tmp))

    def test_clean_candidate_passes(self) -> None:
        rep = self._audit_code(self.CLEAN_CANDIDATE)
        self.assertTrue(rep.ok, msg=f"Clean candidate unexpectedly failed: {rep.violations}")
        self.assertTrue(rep.has_new_factory)

    def test_rejects_package_level_mutable_map_telepathy(self) -> None:
        bad = self.CLEAN_CANDIDATE + "\nvar telepathyBus = map[string][]byte{}\n"
        rep = self._audit_code(bad)
        self.assertFalse(rep.ok)
        self.assertTrue(any("mutable package-level var" in v for v in rep.violations), rep.violations)

    def test_rejects_grouped_var_hiding_mutable_global(self) -> None:
        bad = self.CLEAN_CANDIDATE.replace(
            "var _ sim.InteriorFactory = (*Factory)(nil)",
            "var (\n\t_ sim.InteriorFactory = (*Factory)(nil)\n\tsharedSlice []int\n)",
        )
        rep = self._audit_code(bad)
        self.assertFalse(rep.ok)
        self.assertTrue(any("mutable package-level var" in v for v in rep.violations), rep.violations)

    def test_rejects_side_effect_blank_var_and_func_init(self) -> None:
        bad1 = self.CLEAN_CANDIDATE + "\nvar _ = make(map[string]int)\n"
        rep1 = self._audit_code(bad1)
        self.assertFalse(rep1.ok)

        bad2 = self.CLEAN_CANDIDATE + "\nfunc init() {}\n"
        rep2 = self._audit_code(bad2)
        self.assertFalse(rep2.ok)
        self.assertTrue(any("func init()" in v for v in rep2.violations), rep2.violations)

    def test_rejects_banned_imports_and_directives(self) -> None:
        for banned_imp in (
            "os",
            "os/exec",
            "net",
            "unsafe",
            "reflect",
            "syscall",
            "time",
            "runtime",
            "plugin",
            "sync",
            "sync/atomic",
            "io/fs",
            "path/filepath",
            "C",
            "netcompose/baseline",
        ):
            code = f'package candidate\nimport (\n\t"netcompose/pkg/sim"\n\t_ "{banned_imp}"\n)\nfunc NewFactory() sim.InteriorFactory {{ return nil }}\n'
            rep = self._audit_code(code)
            self.assertFalse(rep.ok, msg=f"Expected banned import {banned_imp!r} to be rejected")

        for directive in ("//go:linkname foo bar", "//go:embed foo.txt", "//go:noescape"):
            code = f'package candidate\nimport "netcompose/pkg/sim"\n{directive}\nfunc NewFactory() sim.InteriorFactory {{ return nil }}\n'
            rep = self._audit_code(code)
            self.assertFalse(rep.ok, msg=f"Expected directive {directive!r} to be rejected")

    def test_rejects_goroutines(self) -> None:
        bad1 = self.CLEAN_CANDIDATE.replace(
            "return nil",
            "go func() {}()\n\treturn nil",
            1,
        )
        rep1 = self._audit_code(bad1)
        self.assertFalse(rep1.ok)
        self.assertTrue(any("forbidden `go` statement" in v for v in rep1.violations), rep1.violations)

        bad2 = self.CLEAN_CANDIDATE.replace(
            "return nil",
            "go helper()\n\treturn nil",
            1,
        )
        rep2 = self._audit_code(bad2)
        self.assertFalse(rep2.ok)
        self.assertTrue(any("forbidden `go` statement" in v for v in rep2.violations), rep2.violations)


class TestRunnerDryRunMock(unittest.TestCase):
    def test_cli_dry_run_mock_b2_and_ablation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1. b2_unified should pass Tier-0 and Tier-1 in dry-run mock
            out_b2 = tmp_path / "out_b2"
            ledger = tmp_path / "constraints.jsonl"
            mock_env = os.environ.copy()
            mock_env["WHATLIVES_MOCK_EVAL"] = "1"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "common.synth.runner",
                    "--adapter",
                    "experiments/net-compose/adapter.py:NetComposeAdapter",
                    "--arm",
                    "b2_unified",
                    "--config",
                    "common/model_config.yaml",
                    "--workspace-dir",
                    str(tmp_path / "ws_b2"),
                    "--output-dir",
                    str(out_b2),
                    "--ledger",
                    str(ledger),
                    "--dry-run-mock",
                ],
                cwd=str(REPO_ROOT),
                env=mock_env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"runner failed:\n{proc.stdout}\n{proc.stderr}")
            summary = json.loads((out_b2 / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["experiment"], "net-compose")
            self.assertEqual(summary["arm"], "b2_unified")
            self.assertEqual(summary["status"], "completed")
            self.assertTrue(summary["totals"]["tamper_ok"])
            self.assertTrue(summary["first_pass"]["found"])
            self.assertTrue(summary["first_pass"]["tier1"]["passed"])
            self.assertTrue(summary["best_opt"]["tier1"]["passed"])

            # 2. ablation_no_corrupt should pass Tier-0 and fail Tier-1 with physics_blindness in constraints.jsonl
            out_ab = tmp_path / "out_ab"
            proc2 = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "common.synth.runner",
                    "--adapter",
                    "experiments/net-compose/adapter.py:NetComposeAdapter",
                    "--arm",
                    "ablation_no_corrupt",
                    "--config",
                    "common/model_config.yaml",
                    "--workspace-dir",
                    str(tmp_path / "ws_ab"),
                    "--output-dir",
                    str(out_ab),
                    "--ledger",
                    str(ledger),
                    "--dry-run-mock",
                ],
                cwd=str(REPO_ROOT),
                env=mock_env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc2.returncode, 0, msg=f"ablation runner failed:\n{proc2.stdout}\n{proc2.stderr}")
            ab_sum = json.loads((out_ab / "summary.json").read_text(encoding="utf-8"))
            self.assertFalse(ab_sum["first_pass"]["tier1"]["passed"])
            self.assertEqual(ab_sum["first_pass"]["tier1"]["failure_class"], "physics_blindness")
            self.assertTrue(ledger.is_file())
            rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertGreaterEqual(len(rows), 1)
            self.assertEqual(rows[0]["category"], "physics_blindness")


if __name__ == "__main__":
    unittest.main()
