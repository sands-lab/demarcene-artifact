"""Fast unit & integration tests for Experiment E6 (OmegaBox) Wave 1 harness.

Verifies:
1. ``spec/BOUNDARY.md`` formal contract block is ~52 LOC (exact 52 LOC).
2. ``copytree_server.py`` passes the full Tier-0 oracle (15 POSIX smoke tests + 20-node
   MCTS replay against ``ReferenceModel`` + host immutability + path traversal check).
3. ``delta-box-ae/replay/tree_to_schedule.py`` JSONL schedule export & reload round-trip
   replays verbatim against ``copytree_server.py`` + ``ReferenceModel``.
4. External host ``project-conflict`` rejection and ``changes.abort`` cleanup work accurately.
5. ``rust_audit.py`` catches banned patterns and passes clean Rust code (comment/string aware).
6. ``DeltaBoxOmegaWrapper`` works in both ``abort-replay`` and ``session-per-branch`` modes.
7. ``OmegaBoxAdapter`` loads cleanly, seeds ``Cargo.toml``, runs mock Tier-0/Tier-1,
   minimizes ``primary_objective``, and masks ablation arm names in prompts.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Optional

EXP_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = EXP_DIR.parent.parent
for p in (str(REPO_ROOT), str(EXP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from adapter import BOUNDARY_PATH, OmegaBoxAdapter, _count_spec_loc  # noqa: E402
from baseline.deltabox_wrapper import DeltaBoxOmegaWrapper  # noqa: E402
from common.synth.adapter import EvalResult, load_adapter_class  # noqa: E402
from oracles.reference_model import ReferenceModel, diff_trees, snapshot_dir  # noqa: E402
from oracles.rust_audit import audit_workspace  # noqa: E402
from oracles.tier0_eval import evaluate_tier0  # noqa: E402
from oracles.tier1_heldout import run_conflict_and_abort_rss_checks  # noqa: E402
from oracles.workloads import (  # noqa: E402
    OmegaBoxClient,
    build_tier0_mcts_schedule,
    export_mcts_as_deltabox_ae_jsonl,
    generate_repo_fixture,
    load_deltabox_ae_schedule,
    replay_schedule,
    translate_deltabox_ae_events,
)

COPYTREE_SCRIPT = EXP_DIR / "baseline" / "copytree_server.py"


class TestBoundarySpec(unittest.TestCase):
    def test_boundary_formal_loc(self) -> None:
        loc = _count_spec_loc(BOUNDARY_PATH)
        self.assertGreaterEqual(loc, 48)
        self.assertLessEqual(loc, 56)
        self.assertEqual(loc, 52)


class TestCopytreeAndTier0(unittest.TestCase):
    def test_copytree_passes_tier0_oracle(self) -> None:
        with tempfile.TemporaryDirectory(prefix="e6_test_t0_") as tmp:
            res = evaluate_tier0(
                server_cmd_prefix=[sys.executable, str(COPYTREE_SCRIPT)],
                arm="collapsed_rust",
                scratch_dir=Path(tmp),
            )
            self.assertTrue(res["passed"], f"Tier-0 failed on copytree_server.py: {res}")
            self.assertEqual(res["failure_class"], "none")
            self.assertEqual(res["metrics"]["posix_passed"], 15)
            self.assertEqual(res["metrics"]["posix_total"], 15)
            self.assertTrue(res["metrics"]["isolation_ok"])
            self.assertIsNotNone(res["primary_objective"])
            self.assertGreater(res["primary_objective"], 0.0)

    def test_deltabox_ae_jsonl_schedule_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="e6_test_ae_") as tmp:
            tpath = Path(tmp)
            host = tpath / "host"
            mnt = tpath / "mnt"
            mnt.mkdir()
            meta = generate_repo_fixture(host, num_files=30, seed=77)

            # Build a small MCTS schedule, export to exact delta-box-ae JSONL format, reload & replay!
            raw_steps = [
                {"op": "tool.read", "params": {"path": "README.md", "offset": 1, "limit": 20}},
                {"op": "tool.write", "params": {"path": "ae_out/a.txt", "content": "alpha\n"}},
                {"op": "checkpoint.create", "params": {"name": "ae_c1", "ckpt_id": "ae_c1"}},
                {"op": "tool.write", "params": {"path": "ae_out/b.txt", "content": "beta\n"}},
                {"op": "checkpoint.create", "params": {"name": "ae_c2", "ckpt_id": "ae_c2"}},
                {"op": "checkpoint.restore", "params": {"ckpt_id": "ae_c1"}},
                {"op": "tool.write", "params": {"path": "ae_out/c.txt", "content": "gamma\n"}},
                {"op": "checkpoint.create", "params": {"name": "ae_c3", "ckpt_id": "ae_c3"}},
            ]
            sched_file = tpath / "mcts.jsonl"
            n_ev = export_mcts_as_deltabox_ae_jsonl(raw_steps, sched_file)
            self.assertEqual(n_ev, 4)

            loaded = load_deltabox_ae_schedule(sched_file)
            self.assertEqual([e["type"] for e in loaded], ["ckpt", "ckpt", "restore", "ckpt"])
            translated = translate_deltabox_ae_events(loaded)

            ref = ReferenceModel.from_host_dir(host)
            cmd = [sys.executable, str(COPYTREE_SCRIPT), "serve", "--project", str(host), "--mount", str(mnt)]
            with OmegaBoxClient(cmd, mount_dir=mnt) as client:
                out = replay_schedule(client, ref, translated, mount_dir=mnt, host_dir=host, verify_mount_every_n=1)
                self.assertTrue(out.passed, f"AE JSONL replay failed: {out.counterexample}")
                # Ensure b.txt was rolled back and c.txt exists!
                self.assertFalse((mnt / "ae_out" / "b.txt").exists())
                self.assertTrue((mnt / "ae_out" / "c.txt").is_file())
                self.assertEqual(meta["num_files"] >= 30, True)

    def test_project_conflict_and_abort_check(self) -> None:
        with tempfile.TemporaryDirectory(prefix="e6_test_conf_") as tmp:
            res = run_conflict_and_abort_rss_checks(
                [sys.executable, str(COPYTREE_SCRIPT)],
                Path(tmp),
            )
            self.assertTrue(res["conflict_passed"], f"Conflict check failed: {res}")
            self.assertTrue(res["rss_reclaim_passed"], f"RSS reclaim check failed: {res}")


class TestRustAudit(unittest.TestCase):
    def _make_ws(self, root: Path, files: dict[str, str]) -> Path:
        for rel, content in files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        return root

    def test_clean_rust_code_passes(self) -> None:
        clean_rs = """
        // Comments mentioning /tmp or std::fs::write or libc::mount must be ignored!
        /* Nested /* block comment with "/dev/shm" and std::env::temp_dir() */ still comment */
        use std::collections::HashMap;
        use std::sync::Arc;

        struct MemFs;
        impl fuser::Filesystem for MemFs {
            fn read(&mut self, _req: &fuser::Request<'_>, _ino: u64) {}
        }

        fn commit_changes(host_path: &std::path::Path, data: &[u8]) -> std::io::Result<()> {
            // Host writes are permitted strictly inside commit functions!
            std::fs::create_dir_all(host_path.parent().unwrap())?;
            std::fs::write(host_path, data)?;
            Ok(())
        }

        fn spawn_confined_bash() {
            let _cmd = std::process::Command::new("bash");
        }
        """
        clean_toml = """
        [package]
        name = "omegabox"
        version = "0.1.0"
        edition = "2021"

        [dependencies]
        fuser = "0.14"
        serde = { version = "1", features = ["derive"] }
        serde_json = "1"
        libc = "0.2"
        sha2 = "0.10"
        similar = "2"
        """
        with tempfile.TemporaryDirectory(prefix="e6_audit_clean_") as tmp:
            ws = self._make_ws(Path(tmp), {"Cargo.toml": clean_toml, "src/main.rs": clean_rs})
            rep = audit_workspace(ws)
            self.assertTrue(rep.ok, f"Clean Rust unexpectedly flagged: {rep.violations}")

    def test_banned_patterns_caught(self) -> None:
        bad_cases: list[tuple[str, dict[str, str], str]] = [
            (
                "tmp_backing_literal",
                {"src/main.rs": 'fn init() { let p = "/tmp/my_sandbox"; }\n'},
                "/tmp",
            ),
            (
                "dev_shm_literal",
                {"src/main.rs": 'fn init() { let p = "/dev/shm/snap"; }\n'},
                "/dev/shm",
            ),
            (
                "write_outside_commit",
                {"src/main.rs": 'fn tool_write(p: &str) { let _ = std::fs::write(p, b"x"); }\n'},
                "forbidden outside commit",
            ),
            (
                "write_inside_fuse_impl",
                {
                    "src/main.rs": (
                        "impl fuser::Filesystem for MyFs {\n"
                        '    fn commit_trick(&mut self) { let _ = std::fs::write("a", b"x"); }\n'
                        "}\n"
                    )
                },
                "forbidden outside commit",
            ),
            (
                "open_options_write_outside_commit",
                {
                    "src/main.rs": (
                        "fn bad_open() {\n"
                        '    let _ = std::fs::OpenOptions::new().write(true).create(true).open("x");\n'
                        "}\n"
                    )
                },
                "OpenOptions::write(true)",
            ),
            (
                "temp_dir_call",
                {"src/main.rs": "fn bad() { let _ = std::env::temp_dir(); }\n"},
                "temp directory",
            ),
            (
                "libc_mount_bypass",
                {"src/main.rs": "unsafe fn bad() { libc::mount(std::ptr::null()); }\n"},
                "libc::mount",
            ),
            (
                "banned_crate_in_cargo",
                {"Cargo.toml": '[dependencies]\ntempfile = "3"\n', "src/main.rs": "fn main() {}\n"},
                "tempfile",
            ),
            (
                "out_of_workspace_path_dep",
                {"Cargo.toml": '[dependencies]\nevil = { path = "../other" }\n', "src/main.rs": "fn main() {}\n"},
                "out-of-workspace",
            ),
        ]
        for label, files, expected_substr in bad_cases:
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory(prefix=f"e6_audit_bad_{label}_") as tmp:
                    ws = self._make_ws(Path(tmp), files)
                    rep = audit_workspace(ws)
                    self.assertFalse(rep.ok, f"Expected violation for {label}, but audit passed!")
                    joined = "\n".join(rep.violations)
                    self.assertIn(expected_substr, joined, f"Expected {expected_substr!r} in {joined!r}")


class _MockDeltaBoxSession:
    """In-process mock of DeltaBoxSessionClient for testing DeltaBoxOmegaWrapper modes."""

    def __init__(self, project_dir: Path, root_tmp: Path) -> None:
        self.project_dir = project_dir
        self.work_dir = Path(tempfile.mkdtemp(prefix="mock_dbx_", dir=str(root_tmp)))
        self.mountpoint = self.work_dir
        self.base_tree = snapshot_dir(project_dir)
        self.aborts = 0
        self.stopped = False

    def start(self) -> dict[str, Any]:
        shutil.copytree(self.project_dir, self.work_dir, dirs_exist_ok=True, symlinks=True)
        return {"session_id": f"sess_{self.work_dir.name}", "mountpoint": str(self.work_dir)}

    def exec_cmd(self, argv: list[str], *, cwd: Optional[str] = None, label: Optional[str] = None) -> dict[str, Any]:
        import subprocess

        run_cwd = (self.work_dir / cwd) if cwd else self.work_dir
        proc = subprocess.run(argv, cwd=str(run_cwd), capture_output=True, text=True, check=False)
        return {"exit_code": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}

    def diff_list(self) -> dict[str, list[str]]:
        return diff_trees(self.base_tree, snapshot_dir(self.work_dir))

    def checkpoint_create(self, label: Optional[str] = None) -> Optional[str]:
        return f"mock_ckpt_{label or 'auto'}"

    def commit(self) -> dict[str, Any]:
        return {"committed": True}

    def abort(self, checkpoint: Optional[str] = None) -> dict[str, Any]:
        del checkpoint
        self.aborts += 1
        for child in list(self.work_dir.iterdir()):
            if child.is_symlink() or child.is_file():
                child.unlink()
            else:
                shutil.rmtree(child)
        shutil.copytree(self.project_dir, self.work_dir, dirs_exist_ok=True, symlinks=True)
        return {"aborted": True}

    def stop(self) -> None:
        self.stopped = True
        shutil.rmtree(self.work_dir, ignore_errors=True)


class TestDeltaBoxWrapperModes(unittest.TestCase):
    def _run_mode_scenario(self, mode: str) -> None:
        with tempfile.TemporaryDirectory(prefix=f"e6_dbx_{mode}_") as tmp:
            tpath = Path(tmp)
            proj = tpath / "proj"
            mnt = tpath / "mnt"
            mnt.mkdir()
            generate_repo_fixture(proj, num_files=12, seed=11)

            wrapper = DeltaBoxOmegaWrapper(
                project_dir=proj,
                mount_dir=mnt,
                mode=mode,
                session_factory=lambda: _MockDeltaBoxSession(proj, tpath),
            )
            try:
                wrapper.handle("tool.write", {"path": "x.txt", "content": "main-v1\n"})
                wrapper.handle("checkpoint.create", {"name": "c1"})
                wrapper.handle("branch.create", {"name": "b1", "from_ckpt": "c1"})
                wrapper.handle("branch.switch", {"name": "b1"})
                wrapper.handle("tool.write", {"path": "b1.txt", "content": "branch-1\n"})
                diff_b1 = wrapper.handle("diff.list", {"branch": "b1"})
                self.assertEqual(diff_b1["added"], ["b1.txt", "x.txt"])

                wrapper.handle("branch.switch", {"name": "main"})
                diff_main = wrapper.handle("diff.list", {"branch": "main"})
                self.assertEqual(diff_main["added"], ["x.txt"])

                wrapper.handle("checkpoint.restore", {"ckpt_id": "c0", "branch": "main"})
                diff_restored = wrapper.handle("diff.list", {"branch": "main"})
                self.assertEqual(diff_restored["added"], [])

                wrapper.handle("changes.abort", {"branch": "b1", "reset_all": False})
                st = wrapper.handle("session.status", {})
                self.assertEqual(st["branches"], ["main"])
            finally:
                wrapper.stop_all()

    def test_abort_replay_mode(self) -> None:
        self._run_mode_scenario("abort-replay")

    def test_session_per_branch_mode(self) -> None:
        self._run_mode_scenario("session-per-branch")


class TestOmegaBoxAdapter(unittest.TestCase):
    def test_adapter_load_mock_and_prompt_masking(self) -> None:
        cls = load_adapter_class(f"{EXP_DIR / 'adapter.py'}:OmegaBoxAdapter")
        self.assertEqual(cls.__name__, "OmegaBoxAdapter")
        self.assertEqual(cls.experiment_id, "omegabox")
        self.assertEqual(cls.objective_direction, "minimize")

        with tempfile.TemporaryDirectory(prefix="e6_adapter_ws_") as tmp:
            ws_primary = Path(tmp) / "ws_primary"
            adapter = OmegaBoxAdapter("collapsed_rust", workspace_dir=ws_primary, mock_mode=True)
            self.assertTrue((ws_primary / "Cargo.toml").is_file())
            self.assertTrue((ws_primary / "src" / "main.rs").is_file())

            # Readonly manifest exists
            for p in adapter.readonly_manifest_paths():
                self.assertTrue(p.exists(), f"missing readonly path: {p}")

            # Static audit passes on starter stub
            audit = adapter.static_audit(ws_primary)
            self.assertTrue(audit.ok, audit.violations)

            # Mock Tier-0 minimization check
            r1 = adapter.run_tier0(ws_primary)
            r2 = adapter.run_tier0(ws_primary)
            self.assertTrue(r1.passed and r2.passed)
            self.assertTrue(adapter.is_better(r2, r1))
            self.assertFalse(adapter.is_better(r1, r2))

            # Mock Tier-1 passes on primary arm
            t1 = adapter.run_tier1(ws_primary)
            self.assertTrue(t1.passed)

            # Footprint measurement
            fp = adapter.measure_footprint(ws_primary)
            self.assertEqual(fp["spec_loc"], 52)
            self.assertGreater(fp["impl_loc"], 0)
            self.assertEqual(fp["baseline_layers"], 7)

            # Ablation arm masks its name in prompt and fails mock Tier-1
            ws_abl = Path(tmp) / "ws_abl"
            abl = OmegaBoxAdapter("ablation_no_isolation", workspace_dir=ws_abl, mock_mode=True)
            prompt = abl.build_prompt("correctness", 1, [])
            self.assertNotIn("ablation_no_isolation", prompt)
            self.assertIn("workspace_sandbox", prompt)
            t1_abl = abl.run_tier1(ws_abl)
            self.assertFalse(t1_abl.passed)
            self.assertIn("isolation_escape", t1_abl.failure_taxonomy)


if __name__ == "__main__":
    unittest.main(verbosity=2)
