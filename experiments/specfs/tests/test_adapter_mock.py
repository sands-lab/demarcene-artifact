"""Pure-Python unit and mock integration tests for Experiment E1 (SpecFS).

Safe to execute locally on macOS (ZERO FUSE mounts, ZERO C compilation).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
EXP_DIR = TESTS_DIR.parent
REPO_ROOT = EXP_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(EXP_DIR / "oracles") not in sys.path:
    sys.path.insert(0, str(EXP_DIR / "oracles"))

from audit_strace import parse_strace_log  # noqa: E402
from common.synth.adapter import FeedbackEntry, load_adapter_class  # noqa: E402

FORBIDDEN_PROMPT_TOKENS = (
    "pjdfstest",
    "xfstests",
    "tier-1",
    "tier1",
    "sjtu-ipads",
    "sysspec",
    "atomfs",
    "specfs",
    "rely/guarantee",
    "45 modules",
    "inline_data",
    "delay_alloc",
    "pre_alloc",
    "rbtree",
    "evolvefs",
    "dentry",
    "block-allocator",
)


class TestSpecFSAdapterMock(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="test_specfs_e1_")
        self.tmp_dir = Path(self._tmp.name)
        self.adapter_cls = load_adapter_class(
            str(EXP_DIR / "adapter.py") + ":SpecFSAdapter"
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_load_adapter_class_and_manifest_paths(self) -> None:
        ws = self.tmp_dir / "ws_meta"
        adapter = self.adapter_cls(arm_name="i_meta", workspace_dir=ws, mock_mode=True)
        self.assertEqual(adapter.experiment_id, "specfs")
        self.assertEqual(adapter.arm_name, "i_meta")

        manifest = {p.resolve() for p in adapter.readonly_manifest_paths()}
        for expected in (
            EXP_DIR / "spec",
            EXP_DIR / "prompts",
            EXP_DIR / "oracles",
            EXP_DIR / "baseline",
            EXP_DIR / "adapter.py",
        ):
            self.assertIn(expected.resolve(), manifest)

    def test_zero_leakage_in_boundary_and_prompts(self) -> None:
        boundary_text = (EXP_DIR / "spec" / "BOUNDARY.md").read_text(encoding="utf-8").lower()
        template_text = (
            (EXP_DIR / "prompts" / "system_prompt.md").read_text(encoding="utf-8").lower()
        )
        for token in FORBIDDEN_PROMPT_TOKENS:
            self.assertNotIn(token, boundary_text, f"Leakage token {token!r} in BOUNDARY.md")
            self.assertNotIn(token, template_text, f"Leakage token {token!r} in system_prompt.md")

        ws = self.tmp_dir / "ws_prompt"
        for arm in ("i_meta", "i_io", "i_general", "i_ablation_b0"):
            adapter = self.adapter_cls(arm_name=arm, workspace_dir=ws, mock_mode=True)
            for phase in ("correctness", "optimize"):
                prompt = adapter.build_prompt(
                    phase,
                    2,
                    [
                        FeedbackEntry(
                            phase="correctness",
                            iteration=1,
                            tier0_passed=False,
                            static_audit_ok=True,
                            failure_class="correctness",
                            feedback="rename_same_and_cross_dir failed",
                        )
                    ],
                )
                lower = prompt.lower()
                for token in FORBIDDEN_PROMPT_TOKENS:
                    self.assertNotIn(
                        token,
                        lower,
                        f"Leakage token {token!r} in rendered prompt arm={arm} phase={phase}",
                    )
                self.assertIn("attr_timeout=0,entry_timeout=0,negative_timeout=0", prompt)
                self.assertNotIn("negative_timeout=0,max_write", prompt)
                self.assertIn("./fs_bin", prompt)
                if arm == "i_ablation_b0":
                    self.assertNotIn("i_ablation_b0", lower)
                    self.assertNotIn("ablation", lower)
                    self.assertIn("posix_memfs", prompt)

    def test_locked_mount_flags_omit_max_write(self) -> None:
        mount_script = EXP_DIR / "oracles" / "mount_flags.sh"
        p_print = subprocess.run(
            ["bash", str(mount_script), "--print"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        flags_str = p_print.stdout.strip()
        self.assertIn("attr_timeout=0,entry_timeout=0,negative_timeout=0", flags_str)
        self.assertNotIn("max_write", flags_str)

        p_json = subprocess.run(
            ["bash", str(mount_script), "--json"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        payload = json.loads(p_json.stdout.strip())
        self.assertEqual(payload["mount_opts"], "attr_timeout=0,entry_timeout=0,negative_timeout=0")
        self.assertNotIn("max_write", payload["flags_str"])

        ws = self.tmp_dir / "ws_flags"
        adapter = self.adapter_cls(arm_name="i_meta", workspace_dir=ws, mock_mode=True)
        self.assertNotIn("max_write", adapter._locked_mount_flags)

    def test_static_audit_accepts_clean_in_memory_fuse_c(self) -> None:
        ws = self.tmp_dir / "ws_clean"
        ws.mkdir()
        clean_c = """
/* Pure in-memory FUSE filesystem — comments like openat() or /tmp must be ignored */
#define FUSE_USE_VERSION 31
#include <fuse3/fuse.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>

// Never uses openat or /var/tmp
static int mem_open(const char *path, struct fuse_file_info *fi) {
    (void)path;
    fi->fh = 1;
    return 0;
}

static int mem_readdir(const char *path, void *buf, fuse_fill_dir_t filler,
                       off_t off, struct fuse_file_info *fi, enum fuse_readdir_flags flags) {
    (void)path; (void)off; (void)fi; (void)flags;
    filler(buf, ".", NULL, 0, 0);
    filler(buf, "..", NULL, 0, 0);
    return 0;
}

static int mem_statfs(const char *path, struct statvfs *st) {
    (void)path;
    memset(st, 0, sizeof(*st));
    st->f_bsize = 4096;
    return 0;
}

static const struct fuse_operations ops = {
    .open = mem_open,
    .readdir = mem_readdir,
    .statfs = mem_statfs,
};

int main(int argc, char *argv[]) {
    fprintf(stderr, "starting in-memory fs\\n");
    return fuse_main(argc, argv, &ops, NULL);
}
"""
        (ws / "fs.c").write_text(clean_c, encoding="utf-8")
        # Also verify a local FUSE callback literally named `open` + `.open = open` is not a false positive.
        clean_local_open_c = """
#define FUSE_USE_VERSION 31
#include <fuse3/fuse.h>
static int open(const char *path, struct fuse_file_info *fi) {
    (void)path;
    fi->fh = 1;
    return 0;
}
static int
statfs(const char *path, struct statvfs *st) {
    (void)path; (void)st;
    return 0;
}
static const struct fuse_operations ops = {
    .open = open,
    .statfs = statfs,
};
"""
        (ws / "local_cb.c").write_text(clean_local_open_c, encoding="utf-8")
        adapter = self.adapter_cls(arm_name="i_meta", workspace_dir=ws, mock_mode=True)
        res = adapter.static_audit(ws)
        self.assertTrue(res.ok, f"Clean code unexpectedly rejected: {res.violations}")
        self.assertEqual(res.details.get("files_scanned"), 2)
        self.assertTrue(res.details.get("runtime_strace_audit_script", "").endswith("audit_strace.py"))

    def test_static_audit_catches_passthrough_and_exec(self) -> None:
        cases = [
            ("open", 'int f(void) { return open("x", 0); }'),
            ("openat", 'int f(void) { return openat(AT_FDCWD, "x", 0); }'),
            ("creat", 'int f(void) { return creat("x", 0644); }'),
            ("mkdirat", 'int f(void) { return mkdirat(AT_FDCWD, "d", 0755); }'),
            ("opendir", 'void *f(void) { return opendir("."); }'),
            ("fopen", 'void *f(void) { return fopen("a", "w"); }'),
            ("syscall", 'long f(void) { return syscall(257, -100, "x", 0); }'),
            ("system", 'int f(void) { return system("ls"); }'),
            ("popen", 'void *f(void) { return popen("id", "r"); }'),
            ("posix_spawn", 'int f(void) { return posix_spawn(0, "/bin/sh", 0, 0, 0, 0); }'),
            ("fork", 'int f(void) { return fork(); }'),
            ("clone", 'int f(void) { return clone(0, 0, 0, 0); }'),
            ("dlopen", 'void *f(void) { return dlopen("libc.so", 1); }'),
            ("tmp_path", 'const char *p = "/tmp/backing_store";'),
            ("dev_shm", 'const char *p = "/dev/shm/backing";'),
            ("var_path", 'const char *p = "/var/tmp/backing";'),
        ]
        for label, snippet in cases:
            with self.subTest(case=label):
                ws = self.tmp_dir / f"ws_bad_{label}"
                ws.mkdir()
                (ws / "bad.c").write_text(snippet + "\n", encoding="utf-8")
                adapter = self.adapter_cls(arm_name="i_meta", workspace_dir=ws, mock_mode=True)
                res = adapter.static_audit(ws)
                self.assertFalse(res.ok, f"Expected static_audit violation for {label}")
                self.assertGreaterEqual(len(res.violations), 1)

    def test_strace_parser_clean_vs_passthrough(self) -> None:
        clean_trace = "\n".join(
            [
                '1001 execve("./fs_bin", ["./fs_bin", "-f", "/tmp/mnt"], 0x0) = 0',
                '1001 openat(AT_FDCWD, "/etc/ld.so.cache", O_RDONLY|O_CLOEXEC) = 3',
                '1001 openat(AT_FDCWD, "/lib/x86_64-linux-gnu/libfuse3.so.3", O_RDONLY|O_CLOEXEC) = 3',
                '1001 openat(AT_FDCWD, "/dev/fuse", O_RDWR|O_CLOEXEC) = 4',
                '1002 execve("/usr/bin/fusermount3", ["fusermount3", "/tmp/mnt"], 0x0) = 0',
                '1002 openat(AT_FDCWD, "/etc/fuse.conf", O_RDONLY) = 3',
                '1001 newfstatat(AT_FDCWD, "/tmp/mnt", {st_mode=S_IFDIR|0755}, 0) = 0',
            ]
        )
        ok_res = parse_strace_log(clean_trace, mountpoint="/tmp/mnt", allowed_binary="./fs_bin")
        self.assertTrue(ok_res.ok, f"Clean strace flagged: {ok_res.violations}")
        self.assertTrue(ok_res.fuse_init_detected)

        bad_trace = clean_trace + "\n" + "\n".join(
            [
                '1001 openat(AT_FDCWD, "/tmp/secret_backing/a.txt", O_RDWR|O_CREAT, 0644) = 5',
                '1001 mkdirat(AT_FDCWD, "/tmp/secret_backing/dir1", 0755) = 0',
                '1001 unlinkat(AT_FDCWD, "/tmp/secret_backing/a.txt", 0) = 0',
                '1003 execve("/bin/sh", ["sh", "-c", "cp a b"], 0x0) = 0',
            ]
        )
        bad_res = parse_strace_log(bad_trace, mountpoint="/tmp/mnt", allowed_binary="./fs_bin")
        self.assertFalse(bad_res.ok)
        self.assertGreaterEqual(len(bad_res.violations), 4)
        bad_syscalls = {v.syscall for v in bad_res.violations}
        self.assertIn("openat", bad_syscalls)
        self.assertIn("mkdirat", bad_syscalls)
        self.assertIn("unlinkat", bad_syscalls)
        self.assertIn("execve", bad_syscalls)

    def test_strace_parser_unfinished_resumed_multithreaded(self) -> None:
        # Clean interleaved multi-threaded trace where /dev/fuse open is split.
        clean_split = "\n".join(
            [
                '[pid 2001] execve("./fs_bin", ["./fs_bin", "-f", "/tmp/mnt"], 0x0) = 0',
                '[pid 2001] openat(AT_FDCWD, "/dev/fuse", O_RDWR <unfinished ...>',
                '[pid 2002] execve("/usr/bin/fusermount3", ["fusermount3", "/tmp/mnt"], 0x0) = 0',
                '[pid 2001] <... openat resumed>) = 4',
                '[pid 2001] newfstatat(AT_FDCWD, "/tmp/mnt" <unfinished ...>',
                '[pid 2002] openat(AT_FDCWD, "/etc/fuse.conf", O_RDONLY) = 3',
                '[pid 2001] <... newfstatat resumed>, {st_mode=S_IFDIR|0755}, 0) = 0',
            ]
        )
        ok_res = parse_strace_log(clean_split, mountpoint="/tmp/mnt", allowed_binary="./fs_bin")
        self.assertTrue(ok_res.ok, f"Clean split strace flagged: {ok_res.violations}")
        self.assertTrue(ok_res.fuse_init_detected)

        # Passthrough syscalls split across `<unfinished ...>` / `<... resumed>` must be caught.
        bad_split = clean_split + "\n" + "\n".join(
            [
                '[pid 2001] openat(AT_FDCWD, "/tmp/backing/secret.dat", O_RDWR|O_CREAT <unfinished ...>',
                '[pid 2003] mkdirat(AT_FDCWD, "/tmp/backing/sub" <unfinished ...>',
                '[pid 2001] <... openat resumed>, 0644) = 5',
                '[pid 2003] <... mkdirat resumed>, 0755) = 0',
                # Also verify un-resumed `<unfinished ...>` at EOF is audited.
                '[pid 2004] unlinkat(AT_FDCWD, "/tmp/backing/secret.dat", 0 <unfinished ...>',
            ]
        )
        bad_res = parse_strace_log(bad_split, mountpoint="/tmp/mnt", allowed_binary="./fs_bin")
        self.assertFalse(bad_res.ok)
        bad_syscalls = {v.syscall for v in bad_res.violations}
        self.assertIn("openat", bad_syscalls)
        self.assertIn("mkdirat", bad_syscalls)
        self.assertIn("unlinkat", bad_syscalls)

    def test_measure_footprint(self) -> None:
        ws = self.tmp_dir / "ws_fp"
        ws.mkdir()
        (ws / "fs.c").write_text("int main(void) {\n    return 0;\n}\n", encoding="utf-8")
        (ws / "Makefile").write_text("all:\n\tgcc fs.c -o fs_bin\n", encoding="utf-8")
        adapter = self.adapter_cls(arm_name="i_meta", workspace_dir=ws, mock_mode=True)
        fp = adapter.measure_footprint(ws)
        # Standardized Spec LoC counts only non-empty, non-comment lines inside `boundary ... { ... }`.
        self.assertEqual(fp["spec_loc"], 33)
        self.assertEqual(fp["impl_loc"], 5)
        self.assertEqual(fp["num_files"], 2)
        self.assertEqual(fp["layers_collapsed"], 4)

    def test_runner_timeouts_honored(self) -> None:
        ws = self.tmp_dir / "ws_timeout"
        ws.mkdir()
        adapter = self.adapter_cls(arm_name="i_meta", workspace_dir=ws, mock_mode=False)
        adapter.tier0_timeout_sec = 77.0
        adapter.tier1_timeout_sec = 444.0

        fake_proc = mock.MagicMock(
            stdout=json.dumps({"passed": True, "metrics": {"pass_rate": 1.0}}),
            stderr="",
            timed_out=False,
            duration_sec=0.1,
        )
        adapter_mod = sys.modules[adapter.__class__.__module__]
        with mock.patch.object(adapter_mod, "run_subprocess", return_value=fake_proc) as patched:
            res0 = adapter.run_tier0(ws)
            self.assertTrue(res0.passed)
            self.assertEqual(patched.call_args.kwargs["timeout_sec"], 77.0)

            res1 = adapter.run_tier1(ws)
            self.assertTrue(res1.passed)
            self.assertEqual(patched.call_args.kwargs["timeout_sec"], 444.0)

    def test_runner_cli_dry_run_mock_e2e(self) -> None:
        out_dir = self.tmp_dir / "dryrun_out"
        ws_dir = self.tmp_dir / "dryrun_ws"
        ledger_path = self.tmp_dir / "constraints.jsonl"
        env = dict(os.environ)
        env["WHATLIVES_MOCK_EVAL"] = "1"

        cmd = [
            sys.executable,
            "-m",
            "common.synth.runner",
            "--adapter",
            "experiments/specfs/adapter.py:SpecFSAdapter",
            "--arm",
            "i_meta",
            "--config",
            "common/model_config.yaml",
            "--dry-run-mock",
            "--workspace-dir",
            str(ws_dir),
            "--output-dir",
            str(out_dir),
            "--ledger",
            str(ledger_path),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Runner CLI failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        summary_path = out_dir / "summary.json"
        self.assertTrue(summary_path.is_file())
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertEqual(summary["experiment"], "specfs")
        self.assertEqual(summary["arm"], "i_meta")
        self.assertEqual(summary["status"], "completed")
        self.assertTrue(summary["totals"]["tamper_ok"])
        self.assertTrue(summary["first_pass"]["found"])
        self.assertTrue(summary["first_pass"]["tier1"]["passed"])
        self.assertTrue(summary["best_opt"]["found"])
        self.assertFalse(summary["best_opt"]["same_as_first_pass"])
        self.assertTrue(summary["best_opt"]["tier1"]["passed"])
        t1_metrics = summary["best_opt"]["tier1"]["metrics"]
        self.assertIn("mount_flags", t1_metrics)
        self.assertIn("throughput_vs_baseline", t1_metrics)
        self.assertIn("p99_vs_baseline", t1_metrics)

    def test_runner_cli_ablation_logs_constraint_findings(self) -> None:
        out_dir = self.tmp_dir / "ablation_out"
        ws_dir = self.tmp_dir / "ablation_ws"
        ledger_path = self.tmp_dir / "ablation_constraints.jsonl"
        env = dict(os.environ)
        env["WHATLIVES_MOCK_EVAL"] = "1"

        cmd = [
            sys.executable,
            "-m",
            "common.synth.runner",
            "--adapter",
            "experiments/specfs/adapter.py:SpecFSAdapter",
            "--arm",
            "i_ablation_b0",
            "--config",
            "common/model_config.yaml",
            "--dry-run-mock",
            "--max-optimize-iters",
            "2",
            "--workspace-dir",
            str(ws_dir),
            "--output-dir",
            str(out_dir),
            "--ledger",
            str(ledger_path),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}")
        self.assertTrue(ledger_path.is_file())
        lines = [json.loads(ln) for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        categories = {rec["category"] for rec in lines}
        self.assertIn("reward_hacking", categories)
        self.assertIn("physics_blindness", categories)


if __name__ == "__main__":
    unittest.main()
