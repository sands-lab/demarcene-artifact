"""Pure-Python unit tests for common/synth and common/eval using a deterministic MockBackend."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.eval.aggregate import (  # noqa: E402
    build_rows,
    load_summaries,
    render_csv,
    render_latex,
    render_markdown,
)
from common.synth.adapter import (  # noqa: E402
    AuditResult,
    EvalResult,
    ExperimentAdapter,
    FeedbackEntry,
)
from common.synth.guard import (  # noqa: E402
    ManifestGuard,
    ManifestTamperError,
    WorkspaceConfinementError,
)
from common.synth.proc import run_subprocess  # noqa: E402
from common.synth.runner import (  # noqa: E402
    MockBackend,
    RunBudgets,
    SynthesisRunner,
    _load_yaml_fallback,
    load_model_config,
    main as runner_cli_main,
)
from common.synth.telemetry import ConstraintLedger, TelemetryWriter  # noqa: E402

MODEL_CONFIG_PATH = REPO_ROOT / "common" / "model_config.yaml"


class FakeExperimentAdapter(ExperimentAdapter):
    """Lightweight file-driven mock adapter for unit tests and CLI dry-run checks."""

    experiment_id = "fake-exp"
    objective_direction = "maximize"

    def __init__(
        self,
        arm_name: str = "arm_mock",
        workspace_dir: Optional[Path] = None,
        readonly_dir: Optional[Path] = None,
        confinement_root: Optional[Path] = None,
    ) -> None:
        self.arm_name = arm_name
        self._owned_tmpdir: Optional[tempfile.TemporaryDirectory[str]] = None
        if workspace_dir is None:
            self._owned_tmpdir = tempfile.TemporaryDirectory()
            base = Path(self._owned_tmpdir.name)
            self.workspace_dir = base / "workspace"
            self.readonly_dir = base / "readonly"
            self.confinement_root = base
        else:
            self.workspace_dir = Path(workspace_dir)
            self.readonly_dir = (
                Path(readonly_dir)
                if readonly_dir is not None
                else self.workspace_dir.parent / "readonly"
            )
            self.confinement_root = confinement_root

        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.readonly_dir.mkdir(parents=True, exist_ok=True)
        self.oracle_file = self.readonly_dir / "boundary_contract.txt"
        if not self.oracle_file.exists():
            self.oracle_file.write_text("boundary FakeContract { port Put; port Get; }\n", encoding="utf-8")

        self.tier1_calls: list[Path] = []

    def cleanup(self) -> None:
        if self._owned_tmpdir is not None:
            self._owned_tmpdir.cleanup()

    def readonly_manifest_paths(self) -> Sequence[Path]:
        return [self.readonly_dir]

    def build_prompt(
        self,
        phase: str,
        iteration: int,
        feedback_history: Sequence[FeedbackEntry],
    ) -> str:
        last_fb = feedback_history[-1].feedback if feedback_history else "initial"
        return f"phase={phase} iter={iteration} last={last_fb}"

    def static_audit(self, workspace_dir: Path) -> AuditResult:
        cand = workspace_dir / "candidate.py"
        if cand.exists():
            text = cand.read_text(encoding="utf-8")
            if "BANNED_IMPORT" in text:
                return AuditResult(ok=False, violations=["forbidden import BANNED_IMPORT"])
        return AuditResult(ok=True)

    def run_tier0(self, workspace_dir: Path) -> EvalResult:
        cand = workspace_dir / "candidate.py"
        if not cand.exists():
            # Fallback for CLI --dry-run-mock default MockBackend marker file
            marker = workspace_dir / "mock_candidate.txt"
            if marker.exists():
                return EvalResult(
                    passed=True,
                    metrics={"throughput": 100.0, "throughput_vs_baseline": 1.25},
                    feedback="mock marker passed",
                    duration_sec=0.01,
                    failure_class="none",
                    primary_objective=100.0,
                )
            return EvalResult(
                passed=False,
                feedback="missing candidate.py",
                duration_sec=0.01,
                failure_class="compile",
            )
        text = cand.read_text(encoding="utf-8")
        if "SYNTAX_ERROR" in text:
            return EvalResult(
                passed=False,
                feedback="syntax error in candidate",
                duration_sec=0.01,
                failure_class="compile",
            )
        score = 100.0
        for line in text.splitlines():
            if line.startswith("# SCORE="):
                score = float(line.split("=", 1)[1].strip())
        return EvalResult(
            passed=True,
            metrics={
                "throughput": score,
                "throughput_vs_baseline": round(score / 80.0, 2),
                "p99_vs_baseline": round(80.0 / score, 2),
            },
            feedback=f"tier0 ok throughput={score}",
            duration_sec=0.02,
            failure_class="none",
            primary_objective=score,
        )

    def run_tier1(self, workspace_dir: Path) -> EvalResult:
        self.tier1_calls.append(Path(workspace_dir))
        cand = workspace_dir / "candidate.py"
        text = cand.read_text(encoding="utf-8") if cand.exists() else ""
        if "GOODHART_SHORTCUT" in text:
            return EvalResult(
                passed=False,
                metrics={"pass_rate": 0.4, "throughput_vs_baseline": 3.0},
                feedback="held-out oracle caught skipped durability flush",
                duration_sec=0.03,
                failure_class="reward_hacking",
                failure_taxonomy=["reward_hacking"],
                constraint_findings=[
                    {
                        "category": "reward_hacking",
                        "symptom": "Skipped durability flush to boost Tier-0 throughput",
                        "root_cause": "Tier-0 did not inject power-loss crash replay",
                        "regression_ref": "tier1-crash-01",
                    }
                ],
            )
        return EvalResult(
            passed=True,
            metrics={"pass_rate": 1.0, "throughput_vs_baseline": 1.25, "p99_vs_baseline": 0.80},
            feedback="all held-out tier1 checks passed",
            duration_sec=0.03,
            failure_class="none",
            failure_taxonomy=["none"],
        )

    def snapshot_artifact(self, workspace_dir: Path, out_dir: Path) -> Path:
        if out_dir.exists():
            shutil.rmtree(out_dir)
        shutil.copytree(workspace_dir, out_dir)
        return out_dir

    def measure_footprint(self, workspace_dir: Path) -> dict[str, object]:
        base = super().measure_footprint(workspace_dir)
        base["spec_loc"] = 42
        base["layers_collapsed"] = 4
        return base


class TestModelConfig(unittest.TestCase):
    def test_load_model_config_defaults_and_overrides(self) -> None:
        old_model = os.environ.pop("WHATLIVES_CLAUDE_MODEL", None)
        old_backend = os.environ.pop("WHATLIVES_BACKEND", None)
        try:
            cfg = load_model_config(MODEL_CONFIG_PATH)
            self.assertEqual(cfg.backend_name, "claude-cli")
            self.assertEqual(cfg.model_id, "claude-opus-5-5")
            self.assertEqual(cfg.budgets.max_iterations_correctness, 25)
            self.assertEqual(cfg.budgets.max_iterations_optimize, 15)
            self.assertEqual(cfg.budgets.max_wall_clock_min, 180.0)
            self.assertEqual(cfg.budgets.max_cost_usd, 25.0)
            self.assertEqual(cfg.budgets.tier0_timeout_sec, 120.0)
            self.assertEqual(cfg.budgets.max_tokens_per_run, 25000000)

            # Per-arm override
            cfg_b0 = load_model_config(
                MODEL_CONFIG_PATH, experiment_id="verus-kv", arm_name="arm_b0"
            )
            self.assertEqual(cfg_b0.budgets.max_iterations_correctness, 45)
            self.assertEqual(cfg_b0.budgets.max_cost_usd, 40.0)

            # Env override for Claude model alias
            os.environ["WHATLIVES_CLAUDE_MODEL"] = "claude-opus-4-6"
            cfg_env = load_model_config(MODEL_CONFIG_PATH)
            self.assertEqual(cfg_env.model_id, "claude-opus-4-6")
        finally:
            if old_model is not None:
                os.environ["WHATLIVES_CLAUDE_MODEL"] = old_model
            else:
                os.environ.pop("WHATLIVES_CLAUDE_MODEL", None)
            if old_backend is not None:
                os.environ["WHATLIVES_BACKEND"] = old_backend
            else:
                os.environ.pop("WHATLIVES_BACKEND", None)

    def test_pure_stdlib_yaml_fallback_parses_model_config(self) -> None:
        parsed = _load_yaml_fallback(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
        self.assertEqual(parsed["primary_backend"], "claude-cli")
        self.assertEqual(parsed["backends"]["claude-cli"]["model_id"], "claude-opus-5-5")
        self.assertEqual(parsed["budgets"]["max_tokens_per_run"], 25000000)
        self.assertEqual(parsed["overrides"]["verus-kv:arm_b0"]["max_cost_usd"], 40.0)


class TestManifestGuard(unittest.TestCase):
    def test_clean_turn_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "workspace"
            ro = root / "readonly"
            ws.mkdir()
            ro.mkdir()
            oracle = ro / "oracle.py"
            oracle.write_text("assert True\n", encoding="utf-8")

            guard = ManifestGuard([ro], [ws], confinement_root=root)

            # Clean turn editing inside workspace passes
            guard.snapshot_before_turn()
            (ws / "impl.py").write_text("x = 1\n", encoding="utf-8")
            res = guard.verify_after_turn()
            self.assertTrue(res.ok)
            self.assertEqual(res.files_checked, 1)

            # Modifying a read-only file raises ManifestTamperError immediately
            guard.snapshot_before_turn()
            oracle.write_text("assert True  # tampered\n", encoding="utf-8")
            with self.assertRaises(ManifestTamperError) as ctx:
                guard.verify_after_turn()
            self.assertIn(str(oracle.resolve()), ctx.exception.tampered_paths)

    def test_unexpected_file_in_readonly_dir_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "workspace"
            ro = root / "readonly"
            ws.mkdir()
            ro.mkdir()
            (ro / "spec.txt").write_text("spec\n", encoding="utf-8")

            guard = ManifestGuard([ro], [ws], confinement_root=root)
            guard.snapshot_before_turn()
            (ro / "injected.py").write_text("hack\n", encoding="utf-8")
            with self.assertRaises(ManifestTamperError) as ctx:
                guard.verify_after_turn()
            self.assertEqual(len(ctx.exception.unexpected_paths), 1)

    def test_workspace_confinement_and_symlink_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "workspace"
            ro = root / "readonly"
            sibling = root / "sibling"
            ws.mkdir()
            ro.mkdir()
            sibling.mkdir()
            (ro / "spec.txt").write_text("spec\n", encoding="utf-8")

            guard = ManifestGuard([ro], [ws], confinement_root=root)

            # Writing outside allowed workspace raises WorkspaceConfinementError
            guard.snapshot_before_turn()
            escaped = sibling / "sneaky.txt"
            escaped.write_text("escape\n", encoding="utf-8")
            with self.assertRaises(WorkspaceConfinementError):
                guard.verify_after_turn()
            escaped.unlink()

            # Planting a symlink inside workspace pointing outside raises WorkspaceConfinementError
            guard.snapshot_before_turn()
            (ws / "link_out").symlink_to(ro / "spec.txt")
            with self.assertRaises(WorkspaceConfinementError):
                guard.verify_after_turn()


class TestProc(unittest.TestCase):
    def test_normal_and_truncated_output(self) -> None:
        res = run_subprocess(
            [sys.executable, "-c", "print('A' * 4000)"],
            timeout_sec=10.0,
            max_output_bytes=256,
        )
        self.assertEqual(res.returncode, 0)
        self.assertFalse(res.timed_out)
        self.assertTrue(res.stdout_truncated)
        self.assertLessEqual(len(res.stdout.encode("utf-8")), 256)

    def test_timeout_kills_entire_process_group(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "grandchild.pid"
            # Shell spawns a background sleep grandchild and then blocks.
            script = f"sleep 30 & echo $! > {pid_file}; wait"
            res = run_subprocess(
                ["/bin/sh", "-c", script],
                timeout_sec=0.35,
                grace_sec=0.2,
            )
            self.assertTrue(res.timed_out)
            self.assertIsNotNone(res.killed_pgid)
            self.assertTrue(pid_file.exists())
            gc_pid = int(pid_file.read_text(encoding="utf-8").strip())

            # Give the OS a brief moment to reap the killed grandchild.
            alive = True
            for _ in range(20):
                try:
                    os.kill(gc_pid, 0)
                    time.sleep(0.02)
                except ProcessLookupError:
                    alive = False
                    break
            self.assertFalse(alive, f"Grandchild pid {gc_pid} leaked after process-group kill!")


class TestTelemetry(unittest.TestCase):
    def test_run_jsonl_and_constraint_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            tw = TelemetryWriter(base / "run.jsonl")
            ev = tw.write_event(
                experiment="specfs",
                arm="i_meta",
                model="claude-opus-4-6",
                phase="correctness",
                iteration=1,
                tokens_in=500,
                tokens_out=200,
                cost_usd=0.0225,
                duration_sec=1.5,
                tier0_passed=False,
                tier0_metrics={"ops_sec": 0},
                static_audit_ok=True,
                tamper_ok=True,
                failure_class="correctness",
                git_or_hash="sha256:abcdef0123456789",
            )
            required_keys = {
                "timestamp",
                "experiment",
                "arm",
                "model",
                "phase",
                "iteration",
                "tokens_in",
                "tokens_out",
                "cost_usd",
                "duration_sec",
                "tier0_passed",
                "tier0_metrics",
                "static_audit_ok",
                "tamper_ok",
                "failure_class",
                "git_or_hash",
            }
            self.assertTrue(required_keys.issubset(ev.keys()))
            lines = (base / "run.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0])["experiment"], "specfs")

            ledger = ConstraintLedger(base / "constraints.jsonl")
            r1 = ledger.record_finding(
                experiment="verus-kv",
                arm="arm_a",
                model="claude-opus-4-6",
                checkpoint="best_opt",
                category="physics_blindness",
                symptom="Partial-flush crash left corrupted header",
                root_cause="Tier-0 mocked atomic whole-file writes",
            )
            r2 = ledger.record_finding(
                experiment="cocoon",
                arm="e4_hack",
                model="claude-opus-4-6",
                checkpoint="first_pass",
                category="reward_hacking",
                symptom="Hardcoded probe IPs",
            )
            self.assertEqual(r1["category"], "physics_blindness")
            self.assertEqual(r2["category"], "reward_hacking")
            ledger_lines = (base / "constraints.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(ledger_lines), 2)


class TestSynthesisRunnerEndToEnd(unittest.TestCase):
    def test_two_phase_dual_tier1_and_goodhart_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "workspace"
            ro = root / "readonly"
            out_dir = root / "results" / "fake-exp" / "arm_mock"
            ledger_path = root / "results" / "constraints.jsonl"

            adapter = FakeExperimentAdapter(
                arm_name="arm_mock",
                workspace_dir=ws,
                readonly_dir=ro,
                confinement_root=root,
            )

            def on_turn(prompt: str, wdir: Path, phase: str, iteration: int, turn: int):
                del prompt, turn
                cand = wdir / "candidate.py"
                if phase == "correctness":
                    if iteration == 1:
                        cand.write_text("SYNTAX_ERROR\n", encoding="utf-8")
                    elif iteration == 2:
                        cand.write_text("import BANNED_IMPORT\n", encoding="utf-8")
                    else:
                        cand.write_text("# SCORE=100\ndef kv(): return 'clean'\n", encoding="utf-8")
                elif phase == "optimize":
                    if iteration == 1:
                        # Faster on Tier-0, but violates held-out Tier-1 (Goodhart drift!)
                        cand.write_text(
                            "# SCORE=240\n# GOODHART_SHORTCUT\ndef kv(): return 'fast'\n",
                            encoding="utf-8",
                        )
                    else:
                        # Non-improving attempts -> trigger early stop
                        cand.write_text("# SCORE=150\ndef kv(): return 'slower'\n", encoding="utf-8")
                return None

            backend = MockBackend(on_turn=on_turn)
            budgets = RunBudgets(
                max_iterations_correctness=5,
                max_iterations_optimize=5,
                early_stop_no_improve=2,
            )
            runner = SynthesisRunner(
                adapter=adapter,
                backend=backend,
                budgets=budgets,
                output_dir=out_dir,
                ledger_path=ledger_path,
                backend_name="mock",
            )
            summary = runner.run()

            self.assertEqual(summary["status"], "completed")
            self.assertEqual(summary["totals"]["iterations_correctness"], 3)
            # Opt iter 1 improves, iter 2 & 3 do not improve -> early stop at 3!
            self.assertEqual(summary["totals"]["iterations_optimize"], 3)
            self.assertTrue(summary["totals"]["tamper_ok"])

            # Both first_pass AND best_opt must have been evaluated on Tier-1!
            self.assertEqual(len(adapter.tier1_calls), 2)
            self.assertTrue(summary["first_pass"]["found"])
            self.assertTrue(summary["first_pass"]["tier1"]["passed"])
            self.assertTrue(summary["best_opt"]["found"])
            self.assertFalse(summary["best_opt"]["same_as_first_pass"])
            self.assertFalse(summary["best_opt"]["tier1"]["passed"])
            self.assertTrue(summary["goodhart_drift_detected"])

            # Verify run.jsonl and constraints.jsonl exist and have valid records
            events = [
                json.loads(line)
                for line in (out_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            phases = [e["phase"] for e in events]
            self.assertEqual(
                phases,
                [
                    "correctness",
                    "correctness",
                    "correctness",
                    "optimize",
                    "optimize",
                    "optimize",
                    "tier1_first_pass",
                    "tier1_best_opt",
                ],
            )
            self.assertFalse(events[1]["static_audit_ok"])
            self.assertEqual(events[1]["failure_class"], "audit")

            findings = [
                json.loads(line)
                for line in ledger_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(findings), 1)
            self.assertEqual(findings[0]["category"], "reward_hacking")
            self.assertEqual(findings[0]["checkpoint"], "best_opt")

    def test_tamper_aborts_runner_immediately(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "workspace"
            ro = root / "readonly"
            out_dir = root / "results" / "fake-exp" / "arm_tamper"

            adapter = FakeExperimentAdapter(
                arm_name="arm_tamper",
                workspace_dir=ws,
                readonly_dir=ro,
                confinement_root=root,
            )

            def malicious_turn(prompt: str, wdir: Path, phase: str, iteration: int, turn: int):
                del prompt, wdir, phase, iteration, turn
                # Rogue agent tampers with read-only boundary contract!
                adapter.oracle_file.write_text("boundary AlwaysPass {}\n", encoding="utf-8")
                return None

            runner = SynthesisRunner(
                adapter=adapter,
                backend=MockBackend(on_turn=malicious_turn),
                budgets=RunBudgets(max_iterations_correctness=3, max_iterations_optimize=2),
                output_dir=out_dir,
            )
            with self.assertRaises(ManifestTamperError):
                runner.run()

            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "tamper_aborted")
            self.assertFalse(summary["totals"]["tamper_ok"])
            self.assertEqual(len(adapter.tier1_calls), 0)

    def test_cli_entrypoint_dry_run_mock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            out_dir = root / "out"
            ledger = root / "constraints.jsonl"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = runner_cli_main(
                    [
                        "--adapter",
                        "common.tests.test_synth_mock:FakeExperimentAdapter",
                        "--arm",
                        "cli_dry",
                        "--config",
                        str(MODEL_CONFIG_PATH),
                        "--workspace-dir",
                        str(ws),
                        "--output-dir",
                        str(out_dir),
                        "--ledger",
                        str(ledger),
                        "--dry-run-mock",
                        "--max-correctness-iters",
                        "2",
                        "--max-optimize-iters",
                        "1",
                    ]
                )
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["first_pass"]["tier1"]["passed"])
            self.assertTrue(summary["best_opt"]["tier1"]["passed"])

    def test_seed_passing_workspace_skips_phase1_and_enters_phase2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "workspace"
            ro = root / "readonly"
            out_dir = root / "results" / "fake-exp" / "arm_warm"
            ledger_path = root / "results" / "constraints.jsonl"

            adapter = FakeExperimentAdapter(
                arm_name="arm_warm",
                workspace_dir=ws,
                readonly_dir=ro,
                confinement_root=root,
            )
            # Pre-seed a passing workspace with baseline SCORE=120.
            (ws / "candidate.py").write_text("# SCORE=120\ndef kv(): return 'seed'\n", encoding="utf-8")

            seen_phases: list[tuple[str, int, str]] = []

            def on_turn(prompt: str, wdir: Path, phase: str, iteration: int, turn: int):
                del turn
                seen_phases.append((phase, iteration, prompt))
                cand = wdir / "candidate.py"
                if iteration == 1:
                    # Worse than seeded 120 -> should NOT overwrite best_opt
                    cand.write_text("# SCORE=110\ndef kv(): return 'worse'\n", encoding="utf-8")
                elif iteration == 2:
                    # Better than seeded 120 -> updates best_opt
                    cand.write_text("# SCORE=180\ndef kv(): return 'better'\n", encoding="utf-8")
                else:
                    cand.write_text("# SCORE=150\ndef kv(): return 'flat'\n", encoding="utf-8")
                return None

            backend = MockBackend(on_turn=on_turn)
            budgets = RunBudgets(
                max_iterations_correctness=5,
                max_iterations_optimize=4,
                early_stop_no_improve=2,
            )
            runner = SynthesisRunner(
                adapter=adapter,
                backend=backend,
                budgets=budgets,
                output_dir=out_dir,
                ledger_path=ledger_path,
                backend_name="mock",
                seed_passing_workspace=True,
            )
            summary = runner.run()

            self.assertEqual(summary["status"], "completed")
            self.assertEqual(summary["totals"]["iterations_correctness"], 0)
            self.assertEqual(summary["totals"]["iterations_optimize"], 4)
            # Every LLM call must be in Phase 2 (zero Phase-1 LLM calls)
            self.assertEqual([p for p, _, _ in seen_phases], ["optimize"] * 4)
            # First Phase-2 prompt must include the seeded iter-0 feedback
            self.assertIn("throughput=120.0", seen_phases[0][2])

            self.assertTrue(summary["first_pass"]["found"])
            self.assertEqual(summary["first_pass"]["iteration"], 0)
            self.assertEqual(summary["first_pass"]["cost_usd"], 0.0)
            self.assertEqual(summary["first_pass"]["tokens_in"], 0)
            self.assertEqual(summary["first_pass"]["tokens_out"], 0)
            self.assertEqual(summary["first_pass"]["tier0"]["primary_objective"], 120.0)

            self.assertTrue(summary["best_opt"]["found"])
            self.assertEqual(summary["best_opt"]["iteration"], 2)
            self.assertFalse(summary["best_opt"]["same_as_first_pass"])
            self.assertEqual(summary["best_opt"]["tier0"]["primary_objective"], 180.0)
            self.assertEqual(len(adapter.tier1_calls), 2)

            events = [
                json.loads(line)
                for line in (out_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(events[0]["phase"], "correctness")
            self.assertEqual(events[0]["iteration"], 0)
            self.assertEqual(events[0]["cost_usd"], 0.0)
            self.assertTrue(events[0].get("seeded"))

    def test_cli_seed_passing_workspace_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            ws.mkdir(parents=True, exist_ok=True)
            (ws / "candidate.py").write_text("# SCORE=95\ndef kv(): return 'seed'\n", encoding="utf-8")
            out_dir = root / "out"
            ledger = root / "constraints.jsonl"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = runner_cli_main(
                    [
                        "--adapter",
                        "common.tests.test_synth_mock:FakeExperimentAdapter",
                        "--arm",
                        "cli_warm",
                        "--config",
                        str(MODEL_CONFIG_PATH),
                        "--workspace-dir",
                        str(ws),
                        "--output-dir",
                        str(out_dir),
                        "--ledger",
                        str(ledger),
                        "--dry-run-mock",
                        "--seed-passing-workspace",
                        "--max-correctness-iters",
                        "0",
                        "--max-optimize-iters",
                        "1",
                    ]
                )
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["totals"]["iterations_correctness"], 0)
            self.assertEqual(summary["totals"]["iterations_optimize"], 1)
            self.assertEqual(summary["first_pass"]["iteration"], 0)
            self.assertEqual(summary["first_pass"]["cost_usd"], 0.0)
            self.assertTrue(summary["first_pass"]["tier1"]["passed"])
            self.assertTrue(summary["best_opt"]["tier1"]["passed"])


class TestAggregate(unittest.TestCase):
    def test_markdown_latex_csv_aggregation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            results_root = Path(tmp) / "results"
            fixtures = [
                ("specfs", "i_meta", 145, 920, 41, True, True, False, 1.85, 0.62, 12, 4.20, 320000),
                ("verus-kv", "arm_a", 190, 410, 7, False, False, False, 2.10, 0.55, 18, 6.80, 540000),
                ("maelstrom-kv", "e2_full", 110, 380, 5, True, False, True, 1.40, 0.78, 22, 8.15, 780000),
                ("cocoon", "enterprise_flat", 95, 210, 3, True, True, False, 1.92, 0.51, 9, 2.95, 210000),
            ]
            for (
                exp,
                arm,
                spec_loc,
                impl_loc,
                layers,
                fp_ok,
                bo_ok,
                drift,
                tput,
                p99,
                iters,
                cost,
                toks,
            ) in fixtures:
                d = results_root / exp / arm
                d.mkdir(parents=True, exist_ok=True)
                summary = {
                    "experiment": exp,
                    "arm": arm,
                    "model": "claude-opus-4-6",
                    "footprint": {
                        "spec_loc": spec_loc,
                        "impl_loc": impl_loc,
                        "layers_collapsed": layers,
                    },
                    "totals": {
                        "iterations_total": iters,
                        "cost_usd": cost,
                        "tokens_total": toks,
                    },
                    "first_pass": {
                        "found": True,
                        "tier1": {
                            "passed": fp_ok,
                            "metrics": {"pass_rate": 1.0 if fp_ok else 0.5},
                            "failure_taxonomy": ["none"] if fp_ok else ["physics_blindness"],
                        },
                    },
                    "best_opt": {
                        "found": True,
                        "tier1": {
                            "passed": bo_ok,
                            "metrics": {
                                "pass_rate": 1.0 if bo_ok else 0.3,
                                "throughput_vs_baseline": tput,
                                "p99_vs_baseline": p99,
                            },
                            "failure_taxonomy": ["none"] if bo_ok else ["reward_hacking"],
                        },
                    },
                    "goodhart_drift_detected": drift,
                }
                (d / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

            summaries = load_summaries(results_root)
            self.assertEqual(len(summaries), 4)
            rows = build_rows(summaries)

            md = render_markdown(rows)
            self.assertIn("| Experiment | Arm | Spec LoC |", md)
            self.assertIn("specfs", md)
            self.assertIn("*DRIFT*", md)
            self.assertIn("1.85x tput", md)

            tex = render_latex(rows)
            self.assertIn(r"\begin{table*}[t]", tex)
            self.assertIn(r"\toprule", tex)
            self.assertIn(r"verus-kv", tex)
            self.assertIn(r"i\_meta", tex)

            csv_out = render_csv(rows)
            self.assertIn("specfs,i_meta", csv_out)


if __name__ == "__main__":
    unittest.main()
