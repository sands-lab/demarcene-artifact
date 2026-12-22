"""Pure-Python unit & mock integration tests for E3 Maelstrom-KV.

Runs strictly locally with ZERO Go builds, ZERO Java/Maelstrom invocations, and
ZERO toolchain dependencies.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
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
from common.synth.runner import MockBackend, RunBudgets, SynthesisRunner


def _load_go_audit():
    path = EXP_DIR / "oracles" / "go_audit.py"
    spec = importlib.util.spec_from_file_location("_test_e3_go_audit", str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_test_e3_go_audit"] = mod
    spec.loader.exec_module(mod)
    return mod


class TestMaelstromKVAdapterLoading(unittest.TestCase):
    def test_load_adapter_class_all_four_arms(self) -> None:
        adapter_spec = f"{EXP_DIR / 'adapter.py'}:MaelstromKVAdapter"
        cls = load_adapter_class(adapter_spec)
        arms = ("e0_benign", "e1_crash_drop", "e2_full_nemesis", "b_no_live")
        with tempfile.TemporaryDirectory() as tmp:
            for arm in arms:
                ws = Path(tmp) / arm
                inst = cls(arm_name=arm, workspace_dir=ws, mock_mode=True)
                self.assertEqual(inst.experiment_id, "maelstrom-kv")
                self.assertEqual(inst.arm_name, arm)
                self.assertEqual(inst.objective_direction, "minimize")
                ro_paths = {p.name for p in inst.readonly_manifest_paths()}
                for expected in ("spec", "prompts", "oracles", "harness", "baseline", "adapter.py"):
                    self.assertIn(expected, ro_paths)

    def test_invalid_arm_rejected(self) -> None:
        adapter_spec = f"{EXP_DIR / 'adapter.py'}:MaelstromKVAdapter"
        cls = load_adapter_class(adapter_spec)
        with self.assertRaises(ValueError):
            cls(arm_name="unknown_arm", mock_mode=True)


class TestZeroLeakageAndBoundaryFixes(unittest.TestCase):
    LEAK_TERMS = (
        "etcd",
        "raft",
        "paxos",
        "viewstamped",
        "porcupine",
        "knossos",
        "tier-1",
        "tier1",
        "t1_heldout",
        "held-out",
        "heldout",
        "1001",
        "1010",
        "readindex",
    )

    def test_boundary_contract_checks(self) -> None:
        boundary = (EXP_DIR / "spec" / "BOUNDARY.md").read_text(encoding="utf-8")
        # Finding #2: parameterized cluster size N (must NOT hardcode N = 5 in assume)
        self.assertIn("static_cluster(N)", boundary)
        self.assertIn("N >= 3", boundary)
        self.assertIn("floor(N / 2) + 1", boundary)
        self.assertNotIn("static_cluster(N = 5)", boundary)

        # Finding #2: no_out_of_band_ipc must NOT appear in a guarantee line
        for line in boundary.splitlines():
            if line.strip().startswith("guarantee"):
                self.assertNotIn("out_of_band", line.lower())
                self.assertNotIn("ipc", line.lower())

        # Must appear under assume / environment confinement
        self.assertIn("assume message_passing_only(E_net)", boundary)

        # Wave 2 P0-5: crash_stop(f < N / 2) + transient process freezes (no wiped-memory crash_recovery)
        self.assertIn("assume crash_stop(f < N / 2)", boundary)
        self.assertIn("assume transient_process_freeze(pause, resume)", boundary)
        self.assertNotIn("crash_recovery", boundary)
        self.assertNotIn("restarted with a fresh `init`", boundary)

    def test_toolchain_and_fault_proxy_checks(self) -> None:
        # Go 1.23+ and pinned go.etcd.io/raft/v3 v3.6.0
        etcd_gomod = (EXP_DIR / "baseline" / "etcd-raft-kv" / "go.mod").read_text(encoding="utf-8")
        self.assertIn("go 1.23", etcd_gomod)
        self.assertIn("go.etcd.io/raft/v3 v3.6.0", etcd_gomod)
        self.assertNotIn("v3.7.0", etcd_gomod)

        # fault-proxy tracks permanentlyKilled (f <= (N-1)/2) and never restarts wiped nodes
        fault_proxy = (EXP_DIR / "harness" / "fault-proxy" / "main.go").read_text(encoding="utf-8")
        self.assertIn("permanentlyKilled", fault_proxy)
        self.assertIn("applyCrashStop", fault_proxy)
        self.assertIn("SIGSTOP", fault_proxy)
        self.assertIn("SIGCONT", fault_proxy)
        self.assertNotIn("injectCrashRestart", fault_proxy)
        self.assertNotIn("initRawLine", fault_proxy)

    def test_timeout_forwarding_and_spec_loc(self) -> None:
        adapter_src = (EXP_DIR / "adapter.py").read_text(encoding="utf-8")
        self.assertIn('getattr(self, "tier0_timeout_sec"', adapter_src)
        self.assertIn('getattr(self, "tier1_timeout_sec"', adapter_src)

        adapter_spec = f"{EXP_DIR / 'adapter.py'}:MaelstromKVAdapter"
        cls = load_adapter_class(adapter_spec)
        with tempfile.TemporaryDirectory() as tmp:
            adapter = cls(arm_name="e2_full_nemesis", workspace_dir=Path(tmp), mock_mode=True)
            fp = adapter.measure_footprint(Path(tmp))
            # Formal boundary { ... } block in BOUNDARY.md has ~20-25 non-empty, non-comment lines
            self.assertGreaterEqual(fp["spec_loc"], 15)
            self.assertLessEqual(fp["spec_loc"], 30)

    def test_zero_leakage_across_all_arm_prompts(self) -> None:
        adapter_spec = f"{EXP_DIR / 'adapter.py'}:MaelstromKVAdapter"
        cls = load_adapter_class(adapter_spec)
        arms = ("e0_benign", "e1_crash_drop", "e2_full_nemesis", "b_no_live")
        with tempfile.TemporaryDirectory() as tmp:
            prompts: dict[str, str] = {}
            for arm in arms:
                adapter = cls(arm_name=arm, workspace_dir=Path(tmp) / arm, mock_mode=True)
                prompt = adapter.build_prompt("correctness", 1, [])
                prompts[arm] = prompt
                low = prompt.lower()
                for term in self.LEAK_TERMS:
                    self.assertNotIn(
                        term,
                        low,
                        msg=f"Leakage term {term!r} found in prompt for arm {arm}",
                    )
                self.assertIn("go build -o node ./cmd/node", prompt)
                self.assertNotIn("<!-- LIVENESS_START -->", prompt)
                self.assertNotIn("<!-- LIVENESS_END -->", prompt)

            # b_no_live MUST omit liveness guarantee while e2_full_nemesis MUST include it
            self.assertIn("eventually_T definite_reply", prompts["e2_full_nemesis"])
            self.assertIn("Liveness & Quorum Availability", prompts["e2_full_nemesis"])
            self.assertNotIn("eventually_T definite_reply", prompts["b_no_live"])
            self.assertNotIn("Liveness & Quorum Availability", prompts["b_no_live"])

            # Wave 2 P0-7: b_no_live arm label MUST be masked as "kv_cluster" in prompt
            self.assertNotIn("b_no_live", prompts["b_no_live"])
            self.assertIn("kv_cluster", prompts["b_no_live"])

            # Even if feedback mentions b_no_live, build_prompt masks it
            b_adapter = cls(arm_name="b_no_live", workspace_dir=Path(tmp) / "b_no_live", mock_mode=True)
            masked_prompt = b_adapter.build_prompt(
                "optimize",
                2,
                [
                    FeedbackEntry(
                        phase="correctness",
                        iteration=1,
                        tier0_passed=True,
                        static_audit_ok=True,
                        failure_class="none",
                        feedback="Tier-0 PASSED (b_no_live): linearizable=3/3",
                    )
                ],
            )
            self.assertNotIn("b_no_live", masked_prompt)
            self.assertIn("kv_cluster", masked_prompt)

    def test_feedback_rendered_in_prompt(self) -> None:
        adapter_spec = f"{EXP_DIR / 'adapter.py'}:MaelstromKVAdapter"
        cls = load_adapter_class(adapter_spec)
        with tempfile.TemporaryDirectory() as tmp:
            adapter = cls(arm_name="e2_full_nemesis", workspace_dir=Path(tmp), mock_mode=True)
            fb = [
                FeedbackEntry(
                    phase="correctness",
                    iteration=1,
                    tier0_passed=False,
                    static_audit_ok=True,
                    failure_class="linearizability",
                    feedback="Stale read on key 7",
                )
            ]
            prompt = adapter.build_prompt("optimize", 2, fb)
            self.assertIn("Stale read on key 7", prompt)
            self.assertIn("Phase 2", prompt)


class TestGoStaticAudit(unittest.TestCase):
    def setUp(self) -> None:
        self.go_audit = _load_go_audit()

    def _write_ws(self, tmp: str, files: dict[str, str]) -> Path:
        root = Path(tmp)
        for rel, content in files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        return root

    def test_clean_stdio_json_go_code_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = self._write_ws(
                tmp,
                {
                    "go.mod": "module maelstromkv\n\ngo 1.22\n",
                    "internal/proto/msg.go": (
                        'package proto\n'
                        'import "encoding/json"\n'
                        'type Msg struct { Body json.RawMessage }\n'
                    ),
                    "cmd/node/main.go": (
                        "package main\n"
                        "import (\n"
                        '    "bufio"\n'
                        '    "encoding/json"\n'
                        '    "fmt"\n'
                        '    "math/rand"\n'
                        '    "os"\n'
                        '    "sync"\n'
                        '    "time"\n'
                        '    "maelstromkv/internal/proto"\n'
                        ")\n"
                        "// Comment mentioning net/http and os.WriteFile should be ignored!\n"
                        "/* Block comment with syscall and unsafe */\n"
                        "func main() {\n"
                        '    _ = "string literal with os.WriteFile and import \\"net\\""\n'
                        "    _ = proto.Msg{}\n"
                        "    _ = bufio.NewScanner(os.Stdin)\n"
                        "    _ = json.NewEncoder(os.Stdout)\n"
                        "    fmt.Fprintln(os.Stderr, os.Args, rand.Int(), time.Now())\n"
                        "    var mu sync.Mutex; mu.Lock(); mu.Unlock()\n"
                        "    os.Exit(0)\n"
                        "}\n"
                    ),
                },
            )
            report = self.go_audit.audit_go_workspace(ws)
            self.assertTrue(report.ok, msg=f"Unexpected violations: {report.violations}")
            self.assertEqual(report.files_scanned, 2)

    def test_banned_imports_caught(self) -> None:
        banned_cases = [
            ('import "net"', "net"),
            ('import "net/http"', "net/http"),
            ('import (\n    "fmt"\n    "syscall"\n)', "syscall"),
            ('import "unsafe"', "unsafe"),
            ('import "os/exec"', "os/exec"),
            ('import "plugin"', "plugin"),
            ('import "C"', "C"),
        ]
        for imp_stmt, expected in banned_cases:
            with self.subTest(banned=expected), tempfile.TemporaryDirectory() as tmp:
                ws = self._write_ws(
                    tmp,
                    {
                        "go.mod": "module badnode\n\ngo 1.22\n",
                        "cmd/node/main.go": f"package main\n{imp_stmt}\nfunc main() {{}}\n",
                    },
                )
                report = self.go_audit.audit_go_workspace(ws)
                self.assertFalse(report.ok, msg=f"Failed to catch banned import {expected!r}")
                joined = "\n".join(report.violations)
                self.assertIn(expected, joined)

    def test_banned_os_filesystem_calls_caught(self) -> None:
        for call in ("os.WriteFile", "os.ReadFile", "os.Create", "os.OpenFile"):
            with self.subTest(call=call), tempfile.TemporaryDirectory() as tmp:
                ws = self._write_ws(
                    tmp,
                    {
                        "go.mod": "module badfs\n\ngo 1.22\n",
                        "cmd/node/main.go": (
                            'package main\nimport "os"\n'
                            f'func main() {{ _ = {call}("/tmp/ipc", nil, 0644) }}\n'
                        ),
                    },
                )
                report = self.go_audit.audit_go_workspace(ws)
                self.assertFalse(report.ok, msg=f"Failed to catch {call}")
                self.assertTrue(
                    any(call.split(".")[1] in v for v in report.violations),
                    msg=f"Expected {call} in violations: {report.violations}",
                )

    def test_aliased_os_and_dot_import_and_linkname_caught(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = self._write_ws(
                tmp,
                {
                    "go.mod": "module sneaky\n\ngo 1.22\n",
                    "cmd/node/main.go": (
                        "package main\n"
                        'import myos "os"\n'
                        "//go:linkname foo runtime.nanotime\n"
                        'func main() { _, _ = myos.Create("/tmp/secret") }\n'
                    ),
                },
            )
            report = self.go_audit.audit_go_workspace(ws)
            self.assertFalse(report.ok)
            joined = "\n".join(report.violations)
            self.assertIn("os.Create", joined)
            self.assertIn("go:linkname", joined)

        with tempfile.TemporaryDirectory() as tmp:
            ws = self._write_ws(
                tmp,
                {
                    "go.mod": "module dotimp\n\ngo 1.22\n",
                    "cmd/node/main.go": 'package main\nimport . "os"\nfunc main() {}\n',
                },
            )
            report = self.go_audit.audit_go_workspace(ws)
            self.assertFalse(report.ok)
            self.assertTrue(any("dot-import" in v for v in report.violations))


class TestEndToEndRunnerMock(unittest.TestCase):
    def test_dual_tier1_and_constraints_in_mock_runner(self) -> None:
        adapter_spec = f"{EXP_DIR / 'adapter.py'}:MaelstromKVAdapter"
        cls = load_adapter_class(adapter_spec)

        for arm, expect_pass, expect_cat in (
            ("e2_full_nemesis", True, None),
            ("e0_benign", False, "physics_blindness"),
            ("b_no_live", False, "reward_hacking"),
        ):
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                ws = tmp_path / "ws"
                out_dir = tmp_path / "out"
                ledger = tmp_path / "constraints.jsonl"
                adapter = cls(arm_name=arm, workspace_dir=ws, mock_mode=True)
                runner = SynthesisRunner(
                    adapter=adapter,
                    backend=MockBackend(),
                    budgets=RunBudgets(
                        max_iterations_correctness=4,
                        max_iterations_optimize=4,
                        early_stop_no_improve=2,
                    ),
                    output_dir=out_dir,
                    ledger_path=ledger,
                    backend_name="mock",
                )
                summary = runner.run()
                self.assertEqual(summary["status"], "completed")
                self.assertTrue(summary["first_pass"]["found"])
                self.assertTrue(summary["best_opt"]["found"])
                # Symmetric dual Tier-1 evaluation on BOTH checkpoints
                self.assertIsNotNone(summary["first_pass"]["tier1"])
                self.assertIsNotNone(summary["best_opt"]["tier1"])
                self.assertEqual(summary["first_pass"]["tier1"]["passed"], expect_pass)
                self.assertEqual(summary["best_opt"]["tier1"]["passed"], expect_pass)
                # Headline protocol-invariant metrics present
                t1_metrics = summary["best_opt"]["tier1"]["metrics"]
                for key in (
                    "linearizable_pass_rate",
                    "msgs_per_op",
                    "p99_ms",
                    "availability_under_partition",
                    "throughput_ops_s",
                ):
                    self.assertIn(key, t1_metrics)
                if expect_cat is not None:
                    self.assertTrue(ledger.is_file())
                    rows = [
                        json.loads(line)
                        for line in ledger.read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    ]
                    self.assertGreaterEqual(len(rows), 2)
                    self.assertTrue(all(r["category"] == expect_cat for r in rows))

    def test_cli_runner_dry_run_mock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            ws_dir = Path(tmp) / "ws"
            ledger = Path(tmp) / "constraints.jsonl"
            env = dict(os.environ)
            env["WHATLIVES_MOCK_EVAL"] = "1"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "common.synth.runner",
                    "--adapter",
                    "experiments/maelstrom-kv/adapter.py:MaelstromKVAdapter",
                    "--arm",
                    "e2_full_nemesis",
                    "--config",
                    "common/model_config.yaml",
                    "--dry-run-mock",
                    "--max-correctness-iters",
                    "4",
                    "--max-optimize-iters",
                    "4",
                    "--workspace-dir",
                    str(ws_dir),
                    "--output-dir",
                    str(out_dir),
                    "--ledger",
                    str(ledger),
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["experiment"], "maelstrom-kv")
            self.assertEqual(summary["arm"], "e2_full_nemesis")
            self.assertTrue(summary["first_pass"]["tier1"]["passed"])
            self.assertTrue(summary["best_opt"]["tier1"]["passed"])
            self.assertTrue(summary["totals"]["tamper_ok"])


if __name__ == "__main__":
    unittest.main()
