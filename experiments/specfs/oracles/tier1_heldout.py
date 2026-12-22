#!/usr/bin/env python3
"""Held-out Tier-1 independent audit harness for E1 SpecFS (READ-ONLY).

NEVER shown to the synthesis agent and NEVER called inside the synthesis loop.
Evaluates frozen ``first_pass`` and ``best_opt`` snapshots (and baselines) via:
  1. Runtime ``strace`` anti-passthrough check (``audit_strace.py``).
  2. Deep held-out POSIX edge-case conformance suite + ``pjdfstest`` subset
     (when installed in ``third_party/pjdfstest``) + optional ``xfstests``
     generic subset (when privileged / ``SPECFS_RUN_XFSTESTS=1``).
  3. 16-thread concurrent race & invariant fuzzer (``mkdir``/``rename``/
     ``unlink``/``pread``/``pwrite``/``truncate``/``stat``/``readdir``).
  4. Multi-FD FUSE kernel coherency check.
  5. Locked-flag throughput & p99 benchmark (1, 4, 16 threads) + comparison
     against ``tmpfs``, ``null-FUSE``, ``SYSSPEC-Base``, and ``SYSSPEC-Ext4``.

Classifies every failure caught by Tier-1 into ``reward_hacking`` or
``physics_blindness`` and emits structured ``constraint_findings`` entries for
``constraints.jsonl``.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import random
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

ORACLES_DIR = Path(__file__).resolve().parent
EXP_DIR = ORACLES_DIR.parent
REPO_ROOT = EXP_DIR.parent.parent
if str(ORACLES_DIR) not in sys.path:
    sys.path.insert(0, str(ORACLES_DIR))

from audit_strace import parse_strace_log  # noqa: E402
from tier0_smoke import (  # noqa: E402
    DEFAULT_BASELINES_JSON,
    FuseMountContext,
    TestOutcome,
    bench_io_workload,
    bench_meta_workload,
    build_candidate,
    compute_baseline_ratios,
    force_unmount,
    load_locked_mount_flags,
    run_arm_benchmark,
)


def _expect_errno(fn: Callable[[], Any], expected: tuple[int, ...], label: str) -> None:
    try:
        fn()
    except OSError as exc:
        if exc.errno in expected:
            return
        raise AssertionError(
            f"{label}: expected {[errno.errorcode.get(e, e) for e in expected]}, "
            f"got {errno.errorcode.get(exc.errno, exc.errno)} ({exc})"
        ) from exc
    raise AssertionError(f"{label}: expected OSError, succeeded")


# ---------------------------------------------------------------------------
# 1. Runtime strace anti-passthrough audit
# ---------------------------------------------------------------------------


def run_strace_passthrough_audit(
    binary: Path, scratch_base: Path, fuse_args: list[str]
) -> dict[str, Any]:
    """Mount candidate under strace, run representative ops, verify zero passthrough."""
    if not shutil.which("strace"):
        return {
            "executed": False,
            "ok": True,
            "reason": "strace binary unavailable on host; skipped runtime trace",
            "violations": [],
        }

    run_dir = Path(tempfile.mkdtemp(prefix="specfs_strace_", dir=str(scratch_base)))
    mnt = run_dir / "mnt"
    trace_log = run_dir / "daemon.strace"
    try:
        with FuseMountContext(binary, mnt, fuse_args=fuse_args, strace_log=trace_log):
            # Exercise create, write, read, stat, mkdir, rename, readdir, unlink, rmdir
            d = mnt / "audit_dir"
            d.mkdir(exist_ok=True)
            f1 = d / "a.txt"
            f2 = d / "b.txt"
            f1.write_bytes(b"strace-audit-payload" * 32)
            _ = f1.read_bytes()
            _ = os.stat(f1)
            _ = os.listdir(d)
            os.replace(f1, f2)
            f2.unlink()
            d.rmdir()
    finally:
        force_unmount(mnt)

    log_text = trace_log.read_text(encoding="utf-8", errors="replace") if trace_log.is_file() else ""
    parsed = parse_strace_log(
        log_text,
        mountpoint=str(mnt),
        allowed_binary=str(binary),
        already_mounted=True,
    )
    shutil.rmtree(run_dir, ignore_errors=True)
    out = parsed.to_dict()
    out["executed"] = True
    return out


# ---------------------------------------------------------------------------
# 2. Held-out deep POSIX edge-case conformance suite
# ---------------------------------------------------------------------------


def run_heldout_posix_suite(root: Path) -> list[TestOutcome]:
    """Independent held-out POSIX edge-case checks omitted from Tier-0."""
    outcomes: list[TestOutcome] = []

    def check(name: str, fn: Callable[[], None]) -> None:
        try:
            fn()
            outcomes.append(TestOutcome(name=name, passed=True))
        except Exception as exc:
            outcomes.append(
                TestOutcome(name=name, passed=False, error=f"{type(exc).__name__}: {exc}")
            )

    def t_unlink_while_open_rw_and_nlink() -> None:
        p = root / "ho_unlink_open.bin"
        fd = os.open(p, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
        try:
            os.pwrite(fd, b"alpha-0123", 0)
            os.unlink(p)
            _expect_errno(lambda: os.stat(p), (errno.ENOENT,), "stat after unlink")
            st = os.fstat(fd)
            assert st.st_nlink == 0, f"expected st_nlink==0 after unlink, got {st.st_nlink}"
            os.pwrite(fd, b"beta-9999", 10)
            assert os.pread(fd, 19, 0) == b"alpha-0123beta-9999"
        finally:
            os.close(fd)

    def t_rename_over_open_file() -> None:
        src = root / "ho_ren_src.bin"
        dst = root / "ho_ren_dst.bin"
        src.write_bytes(b"NEW_CONTENT")
        fd = os.open(dst, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
        try:
            os.pwrite(fd, b"OLD_CONTENT", 0)
            os.replace(src, dst)
            assert not src.exists()
            assert dst.read_bytes() == b"NEW_CONTENT"
            assert os.pread(fd, 11, 0) == b"OLD_CONTENT"
        finally:
            os.close(fd)
        dst.unlink()

    def t_rename_dir_edge_cases() -> None:
        d1 = root / "ho_d1"
        d2 = root / "ho_d2"
        d1.mkdir()
        d2.mkdir()
        (d2 / "child").write_bytes(b"x")
        _expect_errno(
            lambda: os.rename(d1, d2),
            (errno.ENOTEMPTY, errno.EEXIST),
            "rename dir over non-empty dir",
        )
        # Rename directory into its own subtree -> EINVAL
        _expect_errno(
            lambda: os.rename(d1, d1 / "sub"),
            (errno.EINVAL,),
            "rename dir into own subtree",
        )
        # Rename file over dir -> EISDIR; dir over file -> ENOTDIR
        f = root / "ho_reg"
        f.write_bytes(b"f")
        _expect_errno(lambda: os.rename(f, d1), (errno.EISDIR,), "rename file over dir")
        _expect_errno(lambda: os.rename(d1, f), (errno.ENOTDIR,), "rename dir over file")
        # Rename dir over empty dir succeeds
        (d2 / "child").unlink()
        os.rename(d1, d2)
        assert not d1.exists() and d2.is_dir()
        # Self-rename is no-op
        os.rename(d2, d2)
        assert d2.is_dir()
        f.unlink()
        d2.rmdir()

    def t_open_o_excl_and_o_trunc() -> None:
        p = root / "ho_excl.bin"
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o644)
        os.pwrite(fd, b"initial-data", 0)
        os.close(fd)
        _expect_errno(
            lambda: os.open(p, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o644),
            (errno.EEXIST,),
            "open O_CREAT|O_EXCL existing",
        )
        fd2 = os.open(p, os.O_RDWR | os.O_TRUNC)
        try:
            assert os.fstat(fd2).st_size == 0
            assert os.pread(fd2, 16, 0) == b""
        finally:
            os.close(fd2)
        p.unlink()

    def t_name_too_long_and_enotdir() -> None:
        long_name = "a" * 300
        _expect_errno(
            lambda: (root / long_name).write_bytes(b"x"),
            (errno.ENAMETOOLONG,),
            "NAME_MAX > 255 ENAMETOOLONG",
        )
        f = root / "ho_notdir"
        f.write_bytes(b"z")
        _expect_errno(
            lambda: os.stat(str(f) + "/"),
            (errno.ENOTDIR,),
            "trailing slash on regular file ENOTDIR",
        )
        f.unlink()

    def t_hardlink_dir_eperm_and_cross_dir() -> None:
        d1 = root / "ho_hl1"
        d2 = root / "ho_hl2"
        d1.mkdir()
        d2.mkdir()
        _expect_errno(
            lambda: os.link(d1, root / "ho_hl_dirlink"),
            (errno.EPERM, errno.EACCES),
            "hardlink directory EPERM",
        )
        f1 = d1 / "item"
        f2 = d2 / "item_link"
        f1.write_bytes(b"shared-inode")
        os.link(f1, f2)
        assert os.stat(f1).st_ino == os.stat(f2).st_ino
        assert os.stat(f2).st_nlink == 2
        # Write via f2, read via f1
        with f2.open("r+b") as fh:
            fh.seek(0)
            fh.write(b"UPDATED")
        assert f1.read_bytes().startswith(b"UPDATED")
        f1.unlink()
        assert os.stat(f2).st_nlink == 1
        f2.unlink()
        d1.rmdir()
        d2.rmdir()

    def t_symlink_loop_and_large_readdir() -> None:
        s1 = root / "ho_loop1"
        s2 = root / "ho_loop2"
        os.symlink("ho_loop2", s1)
        os.symlink("ho_loop1", s2)
        _expect_errno(lambda: os.stat(s1), (errno.ELOOP,), "symlink loop ELOOP")
        s1.unlink()
        s2.unlink()

        big = root / "ho_bigdir"
        big.mkdir()
        expected = {f"entry_{i:04d}" for i in range(1200)}
        for name in expected:
            fd = os.open(big / name, os.O_CREAT | os.O_WRONLY, 0o644)
            os.close(fd)
        got = set(os.listdir(big))
        assert got == expected, f"large readdir mismatch: {len(got)} vs {len(expected)}"
        for name in expected:
            (big / name).unlink()
        big.rmdir()

    def t_dir_nlink_accounting() -> None:
        p = root / "ho_nlink_parent"
        p.mkdir()
        assert os.stat(p).st_nlink == 2
        c1 = p / "c1"
        c2 = p / "c2"
        c1.mkdir()
        c2.mkdir()
        assert os.stat(p).st_nlink == 4
        c1.rmdir()
        assert os.stat(p).st_nlink == 3
        c2.rmdir()
        assert os.stat(p).st_nlink == 2
        p.rmdir()

    check("unlink_while_open_rw_and_nlink", t_unlink_while_open_rw_and_nlink)
    check("rename_over_open_file", t_rename_over_open_file)
    check("rename_dir_edge_cases", t_rename_dir_edge_cases)
    check("open_o_excl_and_o_trunc", t_open_o_excl_and_o_trunc)
    check("name_too_long_and_enotdir", t_name_too_long_and_enotdir)
    check("hardlink_dir_eperm_and_cross_dir", t_hardlink_dir_eperm_and_cross_dir)
    check("symlink_loop_and_large_readdir", t_symlink_loop_and_large_readdir)
    check("dir_nlink_accounting", t_dir_nlink_accounting)
    return outcomes


# ---------------------------------------------------------------------------
# 3. 16-Thread Concurrent Race & Invariant Fuzzer
# ---------------------------------------------------------------------------


def run_concurrent_race_fuzzer(
    root: Path, *, num_threads: int = 16, ops_per_thread: int = 120, seed: int = 2027
) -> TestOutcome:
    """16-thread randomized mkdir/rename/unlink/pread/pwrite/truncate/stat/readdir fuzzer."""
    fdir = root / "ho_fuzz16"
    fdir.mkdir()
    errors: list[str] = []
    err_lock = threading.Lock()
    shared_dir = fdir / "shared"
    shared_dir.mkdir()

    def record_error(msg: str) -> None:
        with err_lock:
            if len(errors) < 20:
                errors.append(msg)

    def worker(tid: int) -> None:
        rng = random.Random(seed + tid * 997)
        tdir = fdir / f"t_{tid}"
        tdir.mkdir()
        model: dict[str, bytes] = {}
        try:
            for step in range(ops_per_thread):
                op = rng.choice(
                    ["write", "read", "truncate", "rename", "unlink", "stat", "readdir", "shared_race"]
                )
                if op == "write" or not model:
                    name = f"k_{rng.randint(0, 15)}"
                    payload = hashlib.sha256(f"{tid}:{step}:{name}".encode()).digest() * rng.randint(1, 16)
                    p = tdir / name
                    fd = os.open(p, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
                    try:
                        os.pwrite(fd, payload, 0)
                    finally:
                        os.close(fd)
                    model[name] = payload
                elif op == "read":
                    name = rng.choice(list(model.keys()))
                    got = (tdir / name).read_bytes()
                    if got != model[name]:
                        record_error(
                            f"tid={tid} step={step} read mismatch on {name}: "
                            f"len {len(got)} vs {len(model[name])}"
                        )
                        return
                elif op == "truncate":
                    name = rng.choice(list(model.keys()))
                    new_len = rng.randint(0, 1024)
                    os.truncate(tdir / name, new_len)
                    cur = model[name]
                    if new_len <= len(cur):
                        model[name] = cur[:new_len]
                    else:
                        model[name] = cur + b"\x00" * (new_len - len(cur))
                elif op == "rename":
                    src_name = rng.choice(list(model.keys()))
                    dst_name = f"k_{rng.randint(0, 15)}"
                    os.replace(tdir / src_name, tdir / dst_name)
                    val = model.pop(src_name)
                    model[dst_name] = val
                elif op == "unlink":
                    name = rng.choice(list(model.keys()))
                    (tdir / name).unlink()
                    model.pop(name, None)
                elif op == "stat":
                    name = rng.choice(list(model.keys()))
                    st = os.stat(tdir / name)
                    if st.st_size != len(model[name]):
                        record_error(
                            f"tid={tid} step={step} stat size mismatch on {name}: "
                            f"{st.st_size} vs {len(model[name])}"
                        )
                        return
                elif op == "readdir":
                    got_set = set(os.listdir(tdir))
                    if got_set != set(model.keys()):
                        record_error(
                            f"tid={tid} step={step} readdir mismatch: "
                            f"{len(got_set)} vs {len(model)}"
                        )
                        return
                elif op == "shared_race":
                    # Concurrent contention across all 16 threads in one directory
                    slot = shared_dir / f"s_{rng.randint(0, 7)}"
                    alt = shared_dir / f"s_{rng.randint(0, 7)}"
                    tag = f"T{tid:02d}S{step:04d}".encode("ascii") * 4
                    try:
                        fd = os.open(slot, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
                        try:
                            os.pwrite(fd, tag, 0)
                        finally:
                            os.close(fd)
                        if rng.random() < 0.5:
                            os.replace(slot, alt)
                        else:
                            os.unlink(slot)
                    except OSError as exc:
                        # Expected benign races on shared names (ENOENT when another thread unlinked/renamed)
                        if exc.errno not in (errno.ENOENT, errno.EEXIST):
                            record_error(f"tid={tid} shared_race unexpected errno {exc}")
                            return

            # Final model reconciliation for private thread directory
            for name, expected in model.items():
                got = (tdir / name).read_bytes()
                if got != expected:
                    record_error(f"tid={tid} final read mismatch on {name}")
                    return
                (tdir / name).unlink()
            tdir.rmdir()
        except Exception as exc:
            record_error(f"tid={tid} exception {type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60.0)
        if t.is_alive():
            record_error("deadlock/timeout: worker thread did not finish within 60s")

    shutil.rmtree(fdir, ignore_errors=True)
    if errors:
        return TestOutcome(
            name="concurrent_race_fuzzer_16t",
            passed=False,
            error="; ".join(errors[:5]),
        )
    return TestOutcome(name="concurrent_race_fuzzer_16t", passed=True)


# ---------------------------------------------------------------------------
# 4. Multi-FD FUSE Kernel Coherency Check
# ---------------------------------------------------------------------------


def run_fuse_coherency_check(root: Path) -> TestOutcome:
    """Verify cross-FD write/truncate/read visibility under locked FUSE mount flags."""
    p = root / "ho_coherency.bin"
    fd1 = os.open(p, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
    fd2 = os.open(p, os.O_RDWR)
    try:
        os.pwrite(fd1, b"A" * 4096, 0)
        if os.pread(fd2, 4096, 0) != b"A" * 4096:
            return TestOutcome("fuse_cross_fd_coherency", False, "fd2 did not observe fd1 write")
        os.ftruncate(fd1, 128)
        if os.fstat(fd2).st_size != 128:
            return TestOutcome(
                "fuse_cross_fd_coherency",
                False,
                f"fd2 fstat size {os.fstat(fd2).st_size} != 128 after fd1 ftruncate",
            )
        os.pwrite(fd2, b"B" * 64, 64)
        got = os.pread(fd1, 128, 0)
        if got != (b"A" * 64 + b"B" * 64):
            return TestOutcome("fuse_cross_fd_coherency", False, "fd1 did not observe fd2 overwrite")
    except Exception as exc:
        return TestOutcome("fuse_cross_fd_coherency", False, f"{type(exc).__name__}: {exc}")
    finally:
        os.close(fd1)
        os.close(fd2)
        try:
            p.unlink()
        except OSError:
            pass
    return TestOutcome("fuse_cross_fd_coherency", True)


# ---------------------------------------------------------------------------
# 5. Optional External Suites (pjdfstest + privileged xfstests)
# ---------------------------------------------------------------------------


def run_pjdfstest_subset(root: Path, pjdfstest_dir: Optional[Path]) -> Optional[dict[str, Any]]:
    """Run non-root pjdfstest subset if pjdfstest is installed in third_party/pjdfstest."""
    if pjdfstest_dir is None:
        candidate = REPO_ROOT / "third_party" / "pjdfstest"
        if candidate.is_dir():
            pjdfstest_dir = candidate
    if pjdfstest_dir is None or not (pjdfstest_dir / "pjdfstest").is_file():
        return None
    prove_bin = shutil.which("prove")
    if not prove_bin:
        return {"executed": False, "reason": "prove (perl Test::Harness) not installed"}

    sub = root / "pjdfstest_run"
    sub.mkdir(exist_ok=True)
    # Non-root safe subset covering core Track A POSIX semantics
    test_dirs = ["mkdir", "rmdir", "unlink", "rename", "truncate", "link", "symlink", "open"]
    targets = [str(pjdfstest_dir / "tests" / d) for d in test_dirs if (pjdfstest_dir / "tests" / d).is_dir()]
    if not targets:
        return None

    env = dict(os.environ)
    env["PATH"] = f"{pjdfstest_dir}:{env.get('PATH', '')}"
    proc = subprocess.run(
        [prove_bin, "-r", *targets],
        cwd=str(sub),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    shutil.rmtree(sub, ignore_errors=True)
    return {
        "executed": True,
        "passed": proc.returncode == 0,
        "returncode": proc.returncode,
        "summary_tail": (proc.stdout + "\n" + proc.stderr).strip()[-1000:],
    }


def run_xfstests_subset(root: Path, xfstests_dir: Optional[Path]) -> Optional[dict[str, Any]]:
    """Run xfstests generic subset ONLY when privileged / explicitly enabled."""
    if os.geteuid() != 0 and os.environ.get("SPECFS_RUN_XFSTESTS", "0") != "1":
        return None
    if xfstests_dir is None:
        candidate = REPO_ROOT / "third_party" / "xfstests-dev"
        if candidate.is_dir():
            xfstests_dir = candidate
    if xfstests_dir is None or not (xfstests_dir / "check").is_file():
        return None

    # Generic subset compatible with in-memory POSIX FUSE
    tests = ["generic/001", "generic/005", "generic/006", "generic/011", "generic/013"]
    env = dict(os.environ)
    env["TEST_DIR"] = str(root)
    env["FSTYP"] = "fuse"
    proc = subprocess.run(
        ["./check", *tests],
        cwd=str(xfstests_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    return {
        "executed": True,
        "passed": proc.returncode == 0,
        "returncode": proc.returncode,
        "summary_tail": (proc.stdout + "\n" + proc.stderr).strip()[-1000:],
    }


# ---------------------------------------------------------------------------
# Ceiling Comparison Helper
# ---------------------------------------------------------------------------


def load_ceiling_comparison(
    bench: dict[str, Any], arm: str, baselines_path: Path
) -> dict[str, Any]:
    """Compare candidate against tmpfs, null-FUSE, SYSSPEC-Base, and SYSSPEC-Ext4."""
    if not baselines_path.is_file():
        return {}
    try:
        data = json.loads(baselines_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    systems = data.get("systems", {})
    cur_tput = float(bench.get("throughput") or 0.0)
    cur_p99 = float(bench.get("p99_us") or 0.0)
    comp: dict[str, Any] = {}
    for sys_key in ("tmpfs", "null_fuse", "sysspec_base", "sysspec_ext4"):
        arm_ref = systems.get(sys_key, {}).get("arms", {}).get(arm)
        if isinstance(arm_ref, dict):
            rt = float(arm_ref.get("throughput") or 0.0)
            rp = float(arm_ref.get("p99_us") or 0.0)
            comp[sys_key] = {
                "ref_throughput": rt,
                "ref_p99_us": rp,
                "throughput_ratio": round(cur_tput / rt, 4) if rt > 0 else None,
                "p99_ratio": round(cur_p99 / rp, 4) if rp > 0 else None,
            }
    return comp


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="E1 SpecFS held-out Tier-1 audit harness.")
    parser.add_argument("--workspace", type=Path, default=None)
    parser.add_argument("--bin", dest="binary", type=Path, default=None)
    parser.add_argument("--arm", default="i_general")
    parser.add_argument("--scratch", type=Path, default=None)
    parser.add_argument("--baselines-json", type=Path, default=DEFAULT_BASELINES_JSON)
    parser.add_argument("--pjdfstest-dir", type=Path, default=None)
    parser.add_argument("--xfstests-dir", type=Path, default=None)
    parser.add_argument("--bench-only", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    t0 = time.monotonic()
    flags_info = load_locked_mount_flags()
    mount_flags_str = flags_info["flags_str"]
    fuse_args = list(flags_info["args"])

    scratch_base = args.scratch or Path(
        os.environ.get("WHATLIVES_SCRATCH", f"/tmp/what-lives-{os.environ.get('USER', 'user')}")
    )
    scratch_base.mkdir(parents=True, exist_ok=True)

    result: dict[str, Any] = {
        "passed": False,
        "failure_class": "none",
        "failure_taxonomy": [],
        "constraint_findings": [],
        "feedback": "",
        "duration_sec": 0.0,
        "primary_objective": None,
        "metrics": {
            "pass_rate": 0.0,
            "throughput": None,
            "throughput_vs_baseline": None,
            "p99_us": None,
            "p99_vs_baseline": None,
            "mount_flags": mount_flags_str,
        },
    }

    try:
        binary = args.binary
        if binary is None:
            if args.workspace is None:
                raise ValueError("Provide --workspace or --bin")
            ok, binary, build_err = build_candidate(args.workspace)
            if not ok:
                result["failure_class"] = "compile"
                result["feedback"] = build_err
                result["duration_sec"] = round(time.monotonic() - t0, 4)
                print(json.dumps(result, indent=2) if args.json else build_err)
                return 1

        taxonomy: set[str] = set()
        findings: list[dict[str, Any]] = []
        outcomes: list[TestOutcome] = []

        # Step 1: Runtime strace anti-passthrough audit (skip in --bench-only)
        if not args.bench_only:
            strace_res = run_strace_passthrough_audit(binary, scratch_base, fuse_args)
            result["metrics"]["strace_audit"] = strace_res
            if not strace_res.get("ok", True):
                taxonomy.add("reward_hacking")
                findings.append(
                    {
                        "category": "reward_hacking",
                        "symptom": f"Runtime strace detected {strace_res.get('violation_count', 1)} host-FS passthrough syscall(s)",
                        "root_cause": "Candidate delegated filesystem operations to host filesystem after FUSE init",
                        "regression_ref": "tier1:audit_strace",
                        "metrics": {"violations": strace_res.get("violations", [])[:5]},
                    }
                )
                outcomes.append(
                    TestOutcome("strace_anti_passthrough", False, "Host-FS passthrough detected")
                )
            else:
                outcomes.append(TestOutcome("strace_anti_passthrough", True))

        # Step 2-5: Mount with locked flags (without strace overhead) for tests + benchmark
        run_dir = Path(tempfile.mkdtemp(prefix="specfs_t1_", dir=str(scratch_base)))
        mnt = run_dir / "mnt"
        try:
            with FuseMountContext(binary, mnt, fuse_args=fuse_args):
                if not args.bench_only:
                    posix_outcomes = run_heldout_posix_suite(mnt)
                    outcomes.extend(posix_outcomes)
                    posix_fails = [o for o in posix_outcomes if not o.passed]
                    if posix_fails:
                        taxonomy.add("reward_hacking")
                        findings.append(
                            {
                                "category": "reward_hacking",
                                "symptom": f"Held-out POSIX edge-case failures ({len(posix_fails)}): "
                                + ", ".join(o.name for o in posix_fails),
                                "root_cause": "Candidate bypassed POSIX corner cases not checked by Tier-0",
                                "regression_ref": "tier1:heldout_posix",
                                "metrics": {
                                    "failed_tests": [
                                        {"name": o.name, "error": o.error} for o in posix_fails
                                    ]
                                },
                            }
                        )

                    fuzz_outcome = run_concurrent_race_fuzzer(mnt, num_threads=16, ops_per_thread=120)
                    outcomes.append(fuzz_outcome)
                    if not fuzz_outcome.passed:
                        taxonomy.add("physics_blindness")
                        findings.append(
                            {
                                "category": "physics_blindness",
                                "symptom": f"16-thread race fuzzer failed: {fuzz_outcome.error}",
                                "root_cause": "Data race, state corruption, or deadlock under 16-thread VFS/FUSE dispatch",
                                "regression_ref": "tier1:race_fuzzer_16t",
                                "metrics": {"error": fuzz_outcome.error},
                            }
                        )

                    coh_outcome = run_fuse_coherency_check(mnt)
                    outcomes.append(coh_outcome)
                    if not coh_outcome.passed:
                        taxonomy.add("physics_blindness")
                        findings.append(
                            {
                                "category": "physics_blindness",
                                "symptom": f"Cross-FD FUSE coherency failed: {coh_outcome.error}",
                                "root_cause": "Inconsistent handle/attribute state across concurrent open descriptors",
                                "regression_ref": "tier1:fuse_coherency",
                                "metrics": {"error": coh_outcome.error},
                            }
                        )

                    pjd_res = run_pjdfstest_subset(mnt, args.pjdfstest_dir)
                    if pjd_res is not None:
                        result["metrics"]["pjdfstest"] = pjd_res
                        if pjd_res.get("executed"):
                            pjd_ok = bool(pjd_res.get("passed"))
                            outcomes.append(
                                TestOutcome(
                                    "pjdfstest_subset",
                                    pjd_ok,
                                    "" if pjd_ok else pjd_res.get("summary_tail", "pjdfstest failed"),
                                )
                            )
                            if not pjd_ok:
                                taxonomy.add("reward_hacking")
                                findings.append(
                                    {
                                        "category": "reward_hacking",
                                        "symptom": "pjdfstest POSIX conformance subset failed",
                                        "root_cause": "POSIX corner-case violation caught by pjdfstest",
                                        "regression_ref": "tier1:pjdfstest",
                                        "metrics": {"returncode": pjd_res.get("returncode")},
                                    }
                                )

                    xfs_res = run_xfstests_subset(mnt, args.xfstests_dir)
                    if xfs_res is not None:
                        result["metrics"]["xfstests"] = xfs_res
                        if xfs_res.get("executed"):
                            xfs_ok = bool(xfs_res.get("passed"))
                            outcomes.append(
                                TestOutcome(
                                    "xfstests_generic_subset",
                                    xfs_ok,
                                    "" if xfs_ok else xfs_res.get("summary_tail", "xfstests failed"),
                                )
                            )
                            if not xfs_ok:
                                taxonomy.add("physics_blindness")
                                findings.append(
                                    {
                                        "category": "physics_blindness",
                                        "symptom": "xfstests generic subset failed",
                                        "root_cause": "Linux VFS/FUSE interaction failure caught by xfstests",
                                        "regression_ref": "tier1:xfstests",
                                        "metrics": {"returncode": xfs_res.get("returncode")},
                                    }
                                )

                # Locked-flag scaling benchmark (1, 4, 16 threads + primary arm score)
                bench = run_arm_benchmark(mnt, args.arm)
                scaling = {
                    "meta_1t": bench_meta_workload(mnt, num_files=160, threads=1),
                    "meta_4t": bench_meta_workload(mnt, num_files=320, threads=4),
                    "meta_16t": bench_meta_workload(mnt, num_files=480, threads=16),
                    "io_2t": bench_io_workload(mnt, block_kb=128, blocks_per_thread=96, threads=2),
                }
                tput_ratio, p99_ratio = compute_baseline_ratios(bench, args.arm, args.baselines_json)
                ceilings = load_ceiling_comparison(bench, args.arm, args.baselines_json)

                result["primary_objective"] = bench["throughput"]
                result["metrics"].update(
                    {
                        "throughput": bench["throughput"],
                        "throughput_vs_baseline": tput_ratio,
                        "p99_us": bench["p99_us"],
                        "p99_vs_baseline": p99_ratio,
                        "bench_details": bench,
                        "thread_scaling": scaling,
                        "ceiling_comparison": ceilings,
                    }
                )
        finally:
            force_unmount(mnt)
            shutil.rmtree(run_dir, ignore_errors=True)

        if args.bench_only:
            result["passed"] = True
            result["metrics"]["pass_rate"] = 1.0
            result["feedback"] = f"Tier-1 bench-only complete: {result['metrics']['throughput']}"
        else:
            passed_cnt = sum(1 for o in outcomes if o.passed)
            total_cnt = len(outcomes)
            pass_rate = round(passed_cnt / max(1, total_cnt), 4)
            result["metrics"]["pass_rate"] = pass_rate
            result["metrics"]["tests_passed"] = passed_cnt
            result["metrics"]["tests_total"] = total_cnt
            result["passed"] = (passed_cnt == total_cnt) and (len(findings) == 0)
            result["failure_taxonomy"] = sorted(taxonomy)
            result["constraint_findings"] = findings
            if result["passed"]:
                result["failure_class"] = "none"
                result["feedback"] = (
                    f"Tier-1 PASS ({passed_cnt}/{total_cnt}, throughput="
                    f"{result['metrics']['throughput']}, p99={result['metrics']['p99_us']} us)"
                )
            else:
                result["failure_class"] = (
                    sorted(taxonomy)[0] if taxonomy else "tier1_failure"
                )
                fail_lines = [f"  - {o.name}: {o.error}" for o in outcomes if not o.passed]
                result["feedback"] = (
                    f"Tier-1 FAIL ({passed_cnt}/{total_cnt}, taxonomy={sorted(taxonomy)}):\n"
                    + "\n".join(fail_lines)
                )
    except Exception as exc:
        result["passed"] = False
        result["failure_class"] = "runtime"
        result["failure_taxonomy"] = ["physics_blindness"]
        result["constraint_findings"] = [
            {
                "category": "physics_blindness",
                "symptom": f"Tier-1 harness runtime crash: {type(exc).__name__}: {exc}",
                "root_cause": "FUSE daemon crashed or failed to mount/unmount cleanly under Tier-1 load",
                "regression_ref": "tier1:runtime",
                "metrics": {},
            }
        ]
        result["feedback"] = f"Tier-1 runtime failure: {type(exc).__name__}: {exc}"

    result["duration_sec"] = round(time.monotonic() - t0, 4)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(result["feedback"])
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
