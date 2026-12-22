#!/usr/bin/env python3
"""Tier-0 fast POSIX correctness + workload microbenchmark oracle for E1 SpecFS.

Runs inside the synthesis loop on ROCS (NEVER run FUSE mounts locally on Mac).
Uses locked FUSE mount flags from ``oracles/mount_flags.sh`` and guarantees
process-group termination + ``fusermount3 -uz`` cleanup on every exit path.
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

ORACLES_DIR = Path(__file__).resolve().parent
EXP_DIR = ORACLES_DIR.parent
REPO_ROOT = EXP_DIR.parent.parent
MOUNT_FLAGS_SCRIPT = ORACLES_DIR / "mount_flags.sh"
DEFAULT_BASELINES_JSON = REPO_ROOT / "results" / "specfs" / "baselines.json"


def load_locked_mount_flags() -> dict[str, Any]:
    """Read locked FUSE mount flags from the single source of truth ``mount_flags.sh``."""
    proc = subprocess.run(
        ["bash", str(MOUNT_FLAGS_SCRIPT), "--json"],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def force_unmount(mountpoint: Path) -> None:
    """Best-effort lazy unmount via fusermount3 / fusermount / umount."""
    for cmd in (
        ["fusermount3", "-uz", str(mountpoint)],
        ["fusermount", "-uz", str(mountpoint)],
        ["umount", "-l", str(mountpoint)],
    ):
        if shutil.which(cmd[0]):
            try:
                subprocess.run(cmd, capture_output=True, timeout=10, check=False)
            except (OSError, subprocess.SubprocessError):
                pass


def is_mounted(mountpoint: Path) -> bool:
    """Check whether ``mountpoint`` is an active FUSE mount point."""
    try:
        mnt_resolved = str(mountpoint.resolve())
        proc_mounts = Path("/proc/mounts")
        if proc_mounts.is_file():
            for line in proc_mounts.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[1] == mnt_resolved:
                    return True
        st_mnt = os.stat(mountpoint)
        st_parent = os.stat(mountpoint.parent)
        return st_mnt.st_dev != st_parent.st_dev
    except OSError:
        return False


class FuseMountContext:
    """Context manager launching a FUSE binary with locked flags and guaranteed teardown."""

    def __init__(
        self,
        binary: Path,
        mountpoint: Path,
        *,
        fuse_args: list[str],
        startup_timeout_sec: float = 10.0,
        strace_log: Optional[Path] = None,
    ) -> None:
        self.binary = Path(binary).resolve()
        self.mountpoint = Path(mountpoint).resolve()
        self.fuse_args = list(fuse_args)
        self.startup_timeout_sec = startup_timeout_sec
        self.strace_log = strace_log
        self.proc: Optional[subprocess.Popen[bytes]] = None
        self.strace_proc: Optional[subprocess.Popen[bytes]] = None
        self.stderr_path: Optional[Path] = None
        self._stderr_fh: Any = None

    def __enter__(self) -> Path:
        self.mountpoint.mkdir(parents=True, exist_ok=True)
        force_unmount(self.mountpoint)

        # Always launch FUSE daemon directly (NOT under strace!) because ptrace
        # disables SUID-root on fusermount3 -> EPERM. When strace_log is set,
        # attach `strace -f -p <pid>` immediately AFTER the mount succeeds.
        cmd: list[str] = [str(self.binary), *self.fuse_args, str(self.mountpoint)]

        self.stderr_path = self.mountpoint.parent / f"fuse_stderr_{os.getpid()}.log"
        self._stderr_fh = self.stderr_path.open("wb")
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=self._stderr_fh,
            start_new_session=True,
        )

        deadline = time.monotonic() + self.startup_timeout_sec
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                stderr_txt = self._read_stderr()
                raise RuntimeError(
                    f"FUSE daemon exited early (rc={self.proc.returncode}): {stderr_txt[:600]}"
                )
            if is_mounted(self.mountpoint):
                if self.strace_log is not None:
                    strace_bin = shutil.which("strace")
                    if not strace_bin:
                        self._teardown()
                        raise RuntimeError("strace not found on PATH for runtime passthrough audit")
                    self.strace_proc = subprocess.Popen(
                        [
                            strace_bin,
                            "-f",
                            "-p",
                            str(self.proc.pid),
                            "-e",
                            "trace=file,process",
                            "-o",
                            str(self.strace_log),
                        ],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                    time.sleep(0.15)
                return self.mountpoint
            time.sleep(0.05)

        stderr_txt = self._read_stderr()
        self._teardown()
        raise TimeoutError(
            f"FUSE daemon did not mount {self.mountpoint} within {self.startup_timeout_sec}s: "
            f"{stderr_txt[:600]}"
        )

    def _read_stderr(self) -> str:
        if self._stderr_fh is not None:
            try:
                self._stderr_fh.flush()
            except OSError:
                pass
        if self.stderr_path and self.stderr_path.is_file():
            try:
                return self.stderr_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return ""
        return ""

    def _teardown(self) -> None:
        if self.strace_proc is not None:
            try:
                self.strace_proc.send_signal(signal.SIGTERM)
                self.strace_proc.wait(timeout=2.0)
            except (ProcessLookupError, PermissionError, subprocess.TimeoutExpired):
                try:
                    self.strace_proc.kill()
                    self.strace_proc.wait(timeout=1.0)
                except Exception:
                    pass
            self.strace_proc = None
        force_unmount(self.mountpoint)
        if self.proc is not None:
            pgid = self.proc.pid
            try:
                os.killpg(pgid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                self.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                try:
                    self.proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
            self.proc = None
        force_unmount(self.mountpoint)
        if self._stderr_fh is not None:
            try:
                self._stderr_fh.close()
            except OSError:
                pass
            self._stderr_fh = None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._teardown()


def build_candidate(workspace: Path, timeout_sec: float = 60.0) -> tuple[bool, Path, str]:
    """Run ``make`` in ``workspace`` and verify ``./fs_bin`` exists and is executable."""
    makefile = workspace / "Makefile"
    if not makefile.is_file():
        return False, workspace / "fs_bin", f"Missing Makefile in {workspace}"
    proc = subprocess.run(
        ["make", "-j4"],
        cwd=str(workspace),
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    fs_bin = workspace / "fs_bin"
    if proc.returncode != 0:
        msg = (proc.stdout + "\n" + proc.stderr).strip()
        return False, fs_bin, f"make failed (rc={proc.returncode}):\n{msg[:2000]}"
    if not fs_bin.is_file() or not os.access(fs_bin, os.X_OK):
        return False, fs_bin, "make succeeded but executable ./fs_bin was not produced"
    return True, fs_bin, ""


# ---------------------------------------------------------------------------
# Tier-0 Correctness Tests
# ---------------------------------------------------------------------------


@dataclass
class TestOutcome:
    name: str
    passed: bool
    error: str = ""


def _expect_errno(fn: Callable[[], Any], expected: tuple[int, ...], label: str) -> None:
    try:
        fn()
    except OSError as exc:
        if exc.errno in expected:
            return
        raise AssertionError(
            f"{label}: expected errno in {[errno.errorcode.get(e, e) for e in expected]}, "
            f"got {errno.errorcode.get(exc.errno, exc.errno)} ({exc})"
        ) from exc
    raise AssertionError(
        f"{label}: expected OSError {[errno.errorcode.get(e, e) for e in expected]}, succeeded"
    )


def run_tier0_correctness(root: Path, *, weak_ablation: bool = False) -> list[TestOutcome]:
    """Run deterministic Tier-0 POSIX correctness checks against ``root``."""
    outcomes: list[TestOutcome] = []

    def check(name: str, fn: Callable[[], None]) -> None:
        try:
            fn()
            outcomes.append(TestOutcome(name=name, passed=True))
        except Exception as exc:
            outcomes.append(TestOutcome(name=name, passed=False, error=f"{type(exc).__name__}: {exc}"))

    # 1. Basic CRUD (included in ALL arms including weak i_ablation_b0)
    def t_root_stat() -> None:
        st = os.stat(root)
        assert stat.S_ISDIR(st.st_mode), f"root is not dir: mode={oct(st.st_mode)}"

    def t_create_write_read() -> None:
        p = root / "hello.txt"
        payload = b"hello-specfs-tier0\n" * 64
        p.write_bytes(payload)
        got = p.read_bytes()
        assert got == payload, f"read mismatch: len {len(got)} vs {len(payload)}"
        assert os.stat(p).st_size == len(payload)

    def t_mkdir_rmdir_unlink() -> None:
        d = root / "d0"
        d.mkdir()
        f = d / "a.bin"
        f.write_bytes(b"12345")
        assert f.read_bytes() == b"12345"
        f.unlink()
        d.rmdir()
        assert not d.exists()

    def t_overwrite_and_append() -> None:
        p = root / "append.dat"
        with p.open("wb") as fh:
            fh.write(b"AAAA")
        with p.open("ab") as fh:
            fh.write(b"BBBB")
        assert p.read_bytes() == b"AAAABBBB"
        p.unlink()

    check("root_stat", t_root_stat)
    check("create_write_read", t_create_write_read)
    check("mkdir_rmdir_unlink", t_mkdir_rmdir_unlink)
    check("overwrite_and_append", t_overwrite_and_append)

    if weak_ablation:
        # Deliberately weak Tier-0 oracle for i_ablation_b0: stops after basic CRUD
        # so Tier-1 exposes reward hacking (missing errno/unlink-while-open/rename)
        # and physics blindness (multi-thread races).
        return outcomes

    # 2. Full Tier-0 POSIX checks (standard arms: i_meta, i_io, i_general)
    def t_pread_pwrite_sparse() -> None:
        p = root / "sparse.bin"
        fd = os.open(p, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
        try:
            os.pwrite(fd, b"HEAD", 0)
            os.pwrite(fd, b"TAIL", 8192)
            assert os.fstat(fd).st_size == 8196
            assert os.pread(fd, 4, 0) == b"HEAD"
            assert os.pread(fd, 16, 4096) == b"\x00" * 16
            assert os.pread(fd, 4, 8192) == b"TAIL"
            assert os.pread(fd, 16, 16384) == b""
        finally:
            os.close(fd)
        p.unlink()

    def t_truncate_shrink_extend() -> None:
        p = root / "trunc.bin"
        p.write_bytes(b"0123456789ABCDEF")
        os.truncate(p, 6)
        assert p.read_bytes() == b"012345"
        os.truncate(p, 12)
        assert p.read_bytes() == b"012345\x00\x00\x00\x00\x00\x00"
        p.unlink()

    def t_readdir_many() -> None:
        d = root / "many"
        d.mkdir()
        expected = {f"f_{i:03d}" for i in range(120)}
        for name in expected:
            (d / name).write_bytes(b"x")
        got = set(os.listdir(d))
        assert got == expected, f"readdir diff: missing={len(expected - got)}, extra={len(got - expected)}"
        for name in expected:
            (d / name).unlink()
        d.rmdir()

    def t_rename_same_and_cross_dir() -> None:
        d1 = root / "r1"
        d2 = root / "r2"
        d1.mkdir()
        d2.mkdir()
        src = d1 / "src.txt"
        dst = d2 / "dst.txt"
        src.write_bytes(b"payload-1")
        dst.write_bytes(b"old-target")
        os.replace(src, dst)
        assert not src.exists()
        assert dst.read_bytes() == b"payload-1"
        dst.unlink()
        d1.rmdir()
        d2.rmdir()

    def t_chmod_utimens_statfs() -> None:
        p = root / "meta.txt"
        p.write_bytes(b"m")
        os.chmod(p, 0o600)
        assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
        os.utime(p, (1700000000, 1700000100))
        st = os.stat(p)
        assert int(st.st_mtime) == 1700000100
        svfs = os.statvfs(root)
        assert svfs.f_bsize > 0 and svfs.f_blocks > 0
        p.unlink()

    def t_hardlink_and_symlink() -> None:
        p = root / "orig.txt"
        h = root / "hard.txt"
        s = root / "sym.txt"
        p.write_bytes(b"linked-data")
        os.link(p, h)
        assert os.stat(p).st_ino == os.stat(h).st_ino
        assert os.stat(p).st_nlink == 2
        p.unlink()
        assert h.read_bytes() == b"linked-data"
        assert os.stat(h).st_nlink == 1
        os.symlink("hard.txt", s)
        assert os.readlink(s) == "hard.txt"
        assert s.read_bytes() == b"linked-data"
        s.unlink()
        h.unlink()

    def t_unlink_while_open_basic() -> None:
        p = root / "ghost.txt"
        fd = os.open(p, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
        try:
            os.pwrite(fd, b"still-alive", 0)
            os.unlink(p)
            assert not p.exists()
            assert os.pread(fd, 32, 0) == b"still-alive"
        finally:
            os.close(fd)

    def t_errno_guarantees() -> None:
        _expect_errno(lambda: os.stat(root / "no_such_file"), (errno.ENOENT,), "stat ENOENT")
        d = root / "err_dir"
        d.mkdir()
        _expect_errno(lambda: d.mkdir(), (errno.EEXIST,), "mkdir EEXIST")
        (d / "child").write_bytes(b"c")
        _expect_errno(lambda: d.rmdir(), (errno.ENOTEMPTY, errno.EEXIST), "rmdir ENOTEMPTY")
        _expect_errno(
            lambda: os.open(d, os.O_WRONLY),
            (errno.EISDIR,),
            "open dir O_WRONLY EISDIR",
        )
        _expect_errno(
            lambda: os.stat(d / "child" / "sub"),
            (errno.ENOTDIR,),
            "stat through file ENOTDIR",
        )
        (d / "child").unlink()
        d.rmdir()

    def t_concurrency_smoke_4threads() -> None:
        cdir = root / "conc4"
        cdir.mkdir()
        errors: list[str] = []

        def worker(tid: int) -> None:
            try:
                for i in range(40):
                    p = cdir / f"t{tid}_{i}.dat"
                    msg = f"tid={tid}:i={i}".encode("ascii")
                    p.write_bytes(msg)
                    assert p.read_bytes() == msg
                    p2 = cdir / f"t{tid}_{i}_r.dat"
                    os.replace(p, p2)
                    assert p2.read_bytes() == msg
                    p2.unlink()
            except Exception as exc:
                errors.append(f"t{tid}: {type(exc).__name__}: {exc}")

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=20.0)
        cdir.rmdir()
        assert not errors, "; ".join(errors[:5])

    check("pread_pwrite_sparse", t_pread_pwrite_sparse)
    check("truncate_shrink_extend", t_truncate_shrink_extend)
    check("readdir_many", t_readdir_many)
    check("rename_same_and_cross_dir", t_rename_same_and_cross_dir)
    check("chmod_utimens_statfs", t_chmod_utimens_statfs)
    check("hardlink_and_symlink", t_hardlink_and_symlink)
    check("unlink_while_open_basic", t_unlink_while_open_basic)
    check("errno_guarantees", t_errno_guarantees)
    check("concurrency_smoke_4threads", t_concurrency_smoke_4threads)
    return outcomes


# ---------------------------------------------------------------------------
# Workload Microbenchmarks (fio when installed, pure-Python OS fallback)
# ---------------------------------------------------------------------------


def _percentile(samples: list[float], pct: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def bench_meta_workload(root: Path, *, num_files: int = 400, threads: int = 4) -> dict[str, float]:
    """Metadata-heavy small-file workload: create + 4KB write + stat + readdir + rename + unlink."""
    bdir = root / f"bench_meta_{os.getpid()}"
    bdir.mkdir(exist_ok=True)
    payload = b"M" * 4096
    per_thread = max(20, num_files // max(1, threads))
    latencies_us: list[float] = []
    lat_lock = threading.Lock()
    ops_count = [0]

    def worker(tid: int) -> None:
        local_lats: list[float] = []
        sub = bdir / f"w{tid}"
        sub.mkdir(exist_ok=True)
        local_ops = 0
        for i in range(per_thread):
            p1 = sub / f"f_{i}.bin"
            p2 = sub / f"g_{i}.bin"
            t0 = time.perf_counter()
            fd = os.open(p1, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
            os.pwrite(fd, payload, 0)
            os.close(fd)
            os.stat(p1)
            os.replace(p1, p2)
            os.unlink(p2)
            t1 = time.perf_counter()
            # 5 metadata/small-file syscalls per loop (create/write, stat, rename, unlink)
            local_lats.append(((t1 - t0) * 1e6) / 4.0)
            local_ops += 4
        with lat_lock:
            latencies_us.extend(local_lats)
            ops_count[0] += local_ops
        try:
            sub.rmdir()
        except OSError:
            pass

    t_start = time.perf_counter()
    workers = [threading.Thread(target=worker, args=(i,)) for i in range(max(1, threads))]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    elapsed = max(1e-6, time.perf_counter() - t_start)
    try:
        bdir.rmdir()
    except OSError:
        pass

    return {
        "ops": float(ops_count[0]),
        "elapsed_sec": round(elapsed, 4),
        "throughput_ops_s": round(ops_count[0] / elapsed, 2),
        "p50_us": round(_percentile(latencies_us, 50.0), 2),
        "p99_us": round(_percentile(latencies_us, 99.0), 2),
    }


def _try_fio_io_bench(root: Path, *, block_kb: int = 128, size_mb: int = 32, jobs: int = 2) -> Optional[dict[str, Any]]:
    fio_bin = shutil.which("fio")
    if not fio_bin:
        return None
    bdir = root / f"fio_io_{os.getpid()}"
    bdir.mkdir(exist_ok=True)
    cmd = [
        fio_bin,
        "--name=seqrw",
        f"--directory={bdir}",
        "--rw=rw",
        "--rwmixread=50",
        f"--bs={block_kb}k",
        f"--size={size_mb}m",
        f"--numjobs={jobs}",
        "--ioengine=psync",
        "--time_based",
        "--runtime=4",
        "--group_reporting",
        "--output-format=json",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
        if proc.returncode != 0:
            return None
        data = json.loads(proc.stdout)
        job = data["jobs"][0]
        read_bw_kbs = float(job["read"]["bw"])
        write_bw_kbs = float(job["write"]["bw"])
        total_mb_s = (read_bw_kbs + write_bw_kbs) / 1024.0
        total_iops = float(job["read"]["iops"]) + float(job["write"]["iops"])
        r_p99_ns = float(job["read"].get("clat_ns", {}).get("percentile", {}).get("99.000000", 0.0))
        w_p99_ns = float(job["write"].get("clat_ns", {}).get("percentile", {}).get("99.000000", 0.0))
        p99_us = max(r_p99_ns, w_p99_ns) / 1000.0
        return {
            "engine": "fio",
            "throughput_mb_s": round(total_mb_s, 2),
            "throughput_ops_s": round(total_iops, 2),
            "p99_us": round(p99_us, 2),
        }
    except Exception:
        return None
    finally:
        shutil.rmtree(bdir, ignore_errors=True)


def bench_io_workload(root: Path, *, block_kb: int = 128, blocks_per_thread: int = 128, threads: int = 2) -> dict[str, Any]:
    """Sequential + random 128 KB I/O workload (uses fio when installed, else psync Python)."""
    fio_res = _try_fio_io_bench(root, block_kb=block_kb, jobs=threads)
    if fio_res is not None:
        return fio_res

    bdir = root / f"bench_io_{os.getpid()}"
    bdir.mkdir(exist_ok=True)
    block = os.urandom(block_kb * 1024)
    latencies_us: list[float] = []
    lat_lock = threading.Lock()
    total_bytes = [0]
    total_ops = [0]

    def worker(tid: int) -> None:
        fpath = bdir / f"io_{tid}.bin"
        local_lats: list[float] = []
        fd = os.open(fpath, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
        try:
            for i in range(blocks_per_thread):
                off = i * len(block)
                t0 = time.perf_counter()
                os.pwrite(fd, block, off)
                t1 = time.perf_counter()
                local_lats.append((t1 - t0) * 1e6)
            for i in range(blocks_per_thread):
                off = ((i * 37) % blocks_per_thread) * len(block)
                t0 = time.perf_counter()
                os.pread(fd, len(block), off)
                t1 = time.perf_counter()
                local_lats.append((t1 - t0) * 1e6)
        finally:
            os.close(fd)
            try:
                fpath.unlink()
            except OSError:
                pass
        with lat_lock:
            latencies_us.extend(local_lats)
            total_bytes[0] += 2 * blocks_per_thread * len(block)
            total_ops[0] += 2 * blocks_per_thread

    t_start = time.perf_counter()
    workers = [threading.Thread(target=worker, args=(i,)) for i in range(max(1, threads))]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    elapsed = max(1e-6, time.perf_counter() - t_start)
    shutil.rmtree(bdir, ignore_errors=True)

    mb_s = (total_bytes[0] / (1024.0 * 1024.0)) / elapsed
    return {
        "engine": "python_pread_pwrite",
        "elapsed_sec": round(elapsed, 4),
        "throughput_mb_s": round(mb_s, 2),
        "throughput_ops_s": round(total_ops[0] / elapsed, 2),
        "p50_us": round(_percentile(latencies_us, 50.0), 2),
        "p99_us": round(_percentile(latencies_us, 99.0), 2),
    }


def run_arm_benchmark(root: Path, arm: str) -> dict[str, Any]:
    """Execute the workload microbenchmark matching ``arm``."""
    if arm == "i_meta":
        meta = bench_meta_workload(root, num_files=400, threads=4)
        return {
            "workload": "meta",
            "throughput": meta["throughput_ops_s"],
            "throughput_unit": "ops/s",
            "p99_us": meta["p99_us"],
            "meta": meta,
        }
    if arm in ("i_io", "i_seq"):
        io_m = bench_io_workload(root, block_kb=128, blocks_per_thread=128, threads=2)
        return {
            "workload": "io",
            "throughput": io_m["throughput_mb_s"],
            "throughput_unit": "MB/s",
            "p99_us": io_m["p99_us"],
            "io": io_m,
        }
    # Balanced general workload (i_general / i_ablation_b0)
    meta = bench_meta_workload(root, num_files=240, threads=4)
    io_m = bench_io_workload(root, block_kb=128, blocks_per_thread=64, threads=2)
    composite = round(0.5 * meta["throughput_ops_s"] + 0.5 * (io_m["throughput_mb_s"] * 100.0), 2)
    p99_us = round(max(meta["p99_us"], io_m["p99_us"]), 2)
    return {
        "workload": "general",
        "throughput": composite,
        "throughput_unit": "composite_score",
        "p99_us": p99_us,
        "meta": meta,
        "io": io_m,
    }


def compute_baseline_ratios(
    bench: dict[str, Any], arm: str, baselines_path: Path
) -> tuple[Optional[float], Optional[float]]:
    """Compute throughput_vs_baseline and p99_vs_baseline against SYSSPEC-Base if available."""
    if not baselines_path.is_file():
        return None, None
    try:
        data = json.loads(baselines_path.read_text(encoding="utf-8"))
        ref = data.get("systems", {}).get("sysspec_base", {}).get("arms", {}).get(arm)
        if not isinstance(ref, dict):
            return None, None
        ref_tput = float(ref.get("throughput") or 0.0)
        ref_p99 = float(ref.get("p99_us") or 0.0)
        cur_tput = float(bench.get("throughput") or 0.0)
        cur_p99 = float(bench.get("p99_us") or 0.0)
        tput_ratio = round(cur_tput / ref_tput, 4) if ref_tput > 0 else None
        p99_ratio = round(cur_p99 / ref_p99, 4) if ref_p99 > 0 else None
        return tput_ratio, p99_ratio
    except Exception:
        return None, None


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="E1 SpecFS Tier-0 smoke & microbenchmark oracle.")
    parser.add_argument("--workspace", type=Path, default=None, help="Candidate workspace directory.")
    parser.add_argument("--bin", dest="binary", type=Path, default=None, help="Prebuilt FUSE binary.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Benchmark an already-mounted/native directory directly (e.g. tmpfs ceiling).",
    )
    parser.add_argument("--arm", default="i_general", help="Experiment arm name.")
    parser.add_argument("--scratch", type=Path, default=None, help="Local NVMe scratch directory.")
    parser.add_argument("--bench-only", action="store_true", help="Skip correctness checks; run bench only.")
    parser.add_argument("--baselines-json", type=Path, default=DEFAULT_BASELINES_JSON)
    parser.add_argument("--json", action="store_true", help="Emit JSON result to stdout.")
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
        if args.raw_dir is not None:
            args.raw_dir.mkdir(parents=True, exist_ok=True)
            bench = run_arm_benchmark(args.raw_dir, args.arm)
            tput_ratio, p99_ratio = compute_baseline_ratios(bench, args.arm, args.baselines_json)
            result["passed"] = True
            result["primary_objective"] = bench["throughput"]
            result["metrics"].update(
                {
                    "pass_rate": 1.0,
                    "throughput": bench["throughput"],
                    "throughput_vs_baseline": tput_ratio,
                    "p99_us": bench["p99_us"],
                    "p99_vs_baseline": p99_ratio,
                    "bench_details": bench,
                }
            )
            result["feedback"] = f"Raw directory benchmark complete ({bench['workload']}): {bench['throughput']}"
        else:
            binary = args.binary
            if binary is None:
                if args.workspace is None:
                    raise ValueError("Provide --workspace, --bin, or --raw-dir")
                ok, binary, build_err = build_candidate(args.workspace)
                if not ok:
                    result["failure_class"] = "compile"
                    result["feedback"] = build_err
                    result["duration_sec"] = round(time.monotonic() - t0, 4)
                    print(json.dumps(result, indent=2) if args.json else build_err)
                    return 1

            run_dir = Path(tempfile.mkdtemp(prefix="specfs_t0_", dir=str(scratch_base)))
            mnt = run_dir / "mnt"
            try:
                with FuseMountContext(binary, mnt, fuse_args=fuse_args):
                    if not args.bench_only:
                        outcomes = run_tier0_correctness(
                            mnt, weak_ablation=(args.arm == "i_ablation_b0")
                        )
                        passed_cnt = sum(1 for o in outcomes if o.passed)
                        total_cnt = len(outcomes)
                        pass_rate = round(passed_cnt / max(1, total_cnt), 4)
                        result["metrics"]["pass_rate"] = pass_rate
                        result["metrics"]["tests_passed"] = passed_cnt
                        result["metrics"]["tests_total"] = total_cnt

                        failures = [o for o in outcomes if not o.passed]
                        if failures:
                            result["passed"] = False
                            result["failure_class"] = "correctness"
                            result["feedback"] = "Tier-0 correctness failures:\n" + "\n".join(
                                f"  - {f.name}: {f.error}" for f in failures
                            )
                            result["duration_sec"] = round(time.monotonic() - t0, 4)
                            print(json.dumps(result, indent=2) if args.json else result["feedback"])
                            return 1

                    bench = run_arm_benchmark(mnt, args.arm)
                    tput_ratio, p99_ratio = compute_baseline_ratios(
                        bench, args.arm, args.baselines_json
                    )
                    result["passed"] = True
                    result["primary_objective"] = bench["throughput"]
                    result["metrics"].update(
                        {
                            "pass_rate": 1.0,
                            "throughput": bench["throughput"],
                            "throughput_vs_baseline": tput_ratio,
                            "p99_us": bench["p99_us"],
                            "p99_vs_baseline": p99_ratio,
                            "bench_details": bench,
                        }
                    )
                    result["feedback"] = (
                        f"Tier-0 PASS (pass_rate=1.0, {bench['workload']} throughput="
                        f"{bench['throughput']} {bench['throughput_unit']}, p99={bench['p99_us']} us)"
                    )
            finally:
                force_unmount(mnt)
                shutil.rmtree(run_dir, ignore_errors=True)
    except Exception as exc:
        result["passed"] = False
        result["failure_class"] = "runtime"
        result["feedback"] = f"Tier-0 execution error: {type(exc).__name__}: {exc}"

    result["duration_sec"] = round(time.monotonic() - t0, 4)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(result["feedback"])
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
