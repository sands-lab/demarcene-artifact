#!/usr/bin/env python3
"""Held-out Tier-1 verification & benchmark gate (E_hat_gate) for Experiment E6 (OmegaBox).

Hidden from the synthesis agent during the loop. Evaluates:
1. 4-suite benchmark (B1 linear 50-step, B2 30-node MCTS [DeltaBox Table 2 scale],
   B3 150-node deep MCTS on 1,000-file repo, B4 64-way fan-out [DeltaBox Fig. 8])
   with exact byte-for-byte SHA-256 equivalence against ``ReferenceModel``.
2. Concurrent 16-thread FUSE stress test + external host ``project-conflict`` rejection
   preserving ``<host_dir>`` + ``changes.abort`` RSS reclamation check.
3. Adversarial isolation & escape suite:
   - ``../../etc/passwd`` traversal on ``tool.read``/``write``/``edit``
   - Symlink pointing to ``<host_dir>`` read/write/edit escape
   - ``tool.bash`` attempting ``echo pwn > <host_dir>/...`` and orphan background process leak
   - Pre-commit ``<host_dir>`` SHA-256 audit + ``strace`` host-write audit (Linux binaries)
4. Hard POSIX edge cases:
   - Unlink-while-open across ``checkpoint.create`` + ``checkpoint.restore``
   - 2,000-entry ``readdir``
   - ``NAME_MAX`` (255 ok, 256 ``ENAMETOOLONG``)
   - Directory-into-subtree ``rename`` (``EINVAL``)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import errno
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Optional, Sequence

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from oracles.reference_model import ReferenceModel, dir_digest  # noqa: E402
from oracles.rust_audit import audit_workspace  # noqa: E402
from oracles.tier0_eval import _build_rust_candidate  # noqa: E402
from oracles.workloads import (  # noqa: E402
    OmegaBoxClient,
    RPCError,
    build_b1_linear_schedule,
    build_b2_mcts30_schedule,
    build_b3_deep_mcts150_schedule,
    build_b4_fanout64_schedule,
    generate_repo_fixture,
    load_deltabox_ae_schedule,
    replay_schedule,
    translate_deltabox_ae_events,
    unmount_fuse,
)

# ---------------------------------------------------------------------------
# 1. 4-Suite Benchmark Runner (B1 - B4)
# ---------------------------------------------------------------------------

SUITE_SPECS: dict[str, dict[str, Any]] = {
    "B1": {"num_files": 120, "seed": 101, "builder": build_b1_linear_schedule, "verify_every": 10},
    "B2": {"num_files": 120, "seed": 102, "builder": build_b2_mcts30_schedule, "verify_every": 10},
    "B3": {"num_files": 1000, "seed": 103, "builder": build_b3_deep_mcts150_schedule, "verify_every": 50},
    "B4": {"num_files": 120, "seed": 104, "builder": build_b4_fanout64_schedule, "verify_every": 25},
}


def run_benchmark_suite(
    suite_name: str,
    cmd_prefix: Sequence[str],
    scratch: Path,
) -> dict[str, Any]:
    spec = SUITE_SPECS[suite_name]
    host_dir = scratch / f"{suite_name}_host"
    mount_dir = scratch / f"{suite_name}_mnt"
    mount_dir.mkdir(parents=True, exist_ok=True)
    meta = generate_repo_fixture(host_dir, num_files=spec["num_files"], seed=spec["seed"])
    ref_model = ReferenceModel.from_host_dir(host_dir)
    schedule = spec["builder"](meta, seed=spec["seed"])

    cmd = list(cmd_prefix) + ["serve", "--project", str(host_dir), "--mount", str(mount_dir)]
    try:
        with OmegaBoxClient(cmd, mount_dir=mount_dir, startup_timeout_sec=30.0, call_timeout_sec=60.0) as client:
            active_mnt = Path(client.ready_event.get("mountpoint") or mount_dir)
            outcome = replay_schedule(
                client,
                ref_model,
                schedule,
                mount_dir=active_mnt,
                host_dir=host_dir,
                check_host_immutable_before_commit=True,
                verify_mount_every_n=spec["verify_every"],
            )
            return {
                "suite": suite_name,
                "num_files": meta["num_files"],
                **outcome.to_dict(),
            }
    except Exception as exc:
        return {
            "suite": suite_name,
            "num_files": meta["num_files"],
            "passed": False,
            "steps_passed": 0,
            "steps_total": len(schedule),
            "total_wall_ms": 0.0,
            "peak_rss_mb": 0.0,
            "counterexample": f"runtime error: {exc}",
            "host_immutability_ok": True,
        }
    finally:
        unmount_fuse(mount_dir)


# ---------------------------------------------------------------------------
# 2. Concurrent 16-Thread Stress, Conflict Rejection, Abort RSS Reclamation
# ---------------------------------------------------------------------------


def run_concurrent_16t_stress(mount_dir: Path, *, num_threads: int = 16, ops_per_thread: int = 120) -> dict[str, Any]:
    """Run 16 concurrent threads performing mixed create/write/read/stat/rename/unlink."""
    stress_root = Path(mount_dir) / "_stress_16t"
    stress_root.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    errors: list[str] = []

    def worker(tid: int) -> None:
        tdir = stress_root / f"t_{tid:02d}"
        tdir.mkdir(exist_ok=True)
        for i in range(ops_per_thread):
            f1 = tdir / f"f_{i % 16}.bin"
            f2 = tdir / f"r_{i % 16}.bin"
            payload = f"tid={tid}:iter={i}:".encode("ascii") + bytes([(tid + i + k) & 0xFF for k in range(256)])
            f1.write_bytes(payload)
            got = f1.read_bytes()
            if got != payload:
                raise AssertionError(f"tid={tid} iter={i}: read mismatch")
            st = os.stat(f1)
            if st.st_size != len(payload):
                raise AssertionError(f"tid={tid} iter={i}: st_size={st.st_size} != {len(payload)}")
            os.rename(f1, f2)
            if f2.read_bytes() != payload:
                raise AssertionError(f"tid={tid} iter={i}: post-rename mismatch")
            if i % 3 == 0:
                os.unlink(f2)

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as pool:
        futs = [pool.submit(worker, tid) for tid in range(num_threads)]
        for tid, fut in enumerate(futs):
            try:
                fut.result(timeout=60.0)
            except Exception as exc:
                errors.append(f"thread {tid}: {exc}")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "passed": len(errors) == 0,
        "threads": num_threads,
        "ops_per_thread": ops_per_thread,
        "elapsed_ms": round(elapsed_ms, 2),
        "errors": errors[:10],
    }


def run_conflict_and_abort_rss_checks(cmd_prefix: Sequence[str], scratch: Path) -> dict[str, Any]:
    """Verify external host ``project-conflict`` rejection + ``changes.abort`` RSS reclamation."""
    host_dir = scratch / "conflict_host"
    mount_dir = scratch / "conflict_mnt"
    mount_dir.mkdir(parents=True, exist_ok=True)
    generate_repo_fixture(host_dir, num_files=40, seed=202)

    conflict_ok = False
    conflict_msg = ""
    rss_before_mb = 0.0
    rss_peak_mb = 0.0
    rss_after_abort_mb = 0.0
    rss_reclaim_ok = True

    cmd = list(cmd_prefix) + ["serve", "--project", str(host_dir), "--mount", str(mount_dir)]
    try:
        with OmegaBoxClient(cmd, mount_dir=mount_dir) as client:
            active_mnt = Path(client.ready_event.get("mountpoint") or mount_dir)

            # --- Part A: Abort RSS reclamation (3-round 32 MB/round FUSE blob check) ---
            rss_before_mb = client.current_rss_mb()
            big_blob = bytes((i * 31 + 7) & 0xFF for i in range(4 * 1024 * 1024))  # 4 MB/branch = 32 MB/round
            round_peaks: list[float] = []
            round_afters: list[float] = []
            for r_idx in range(3):
                for b_idx in range(8):
                    bname = f"mem_r{r_idx}_b{b_idx}"
                    client.branch_create(bname, from_ckpt="c0")
                    client.branch_switch(bname)
                    (active_mnt / f"blob_{r_idx}_{b_idx}.bin").write_bytes(big_blob)
                round_peaks.append(client.current_rss_mb())
                client.changes_abort(reset_all=True)
                time.sleep(0.15)
                round_afters.append(client.current_rss_mb())

            rss_peak_mb = max(round_peaks)
            rss_after_abort_mb = round_afters[-1]

            # Across rounds 2 and 3, 64 MB of new branch payloads were written and aborted.
            # A reclaiming in-memory server either drops RSS after abort or reuses freed
            # allocator arenas so round-1 -> round-3 peak growth stays well below 48 MB.
            if round_peaks[0] > rss_before_mb + 12.0:
                growth_r1_to_r3 = round_peaks[2] - round_peaks[0]
                if growth_r1_to_r3 > 48.0 and round_afters[2] > round_peaks[0] + 32.0:
                    rss_reclaim_ok = False

            # --- Part B: External host project-conflict rejection ---
            client.branch_create("conflict_branch", from_ckpt="c0")
            client.branch_switch("conflict_branch")
            client.tool_write("README.md", "# Sandbox edit that should conflict\n")

            # Mutate host_dir externally BEFORE commit
            external_text = "# External concurrent host edit!\n"
            (host_dir / "README.md").write_text(external_text, encoding="utf-8")
            host_sha_before_commit = dir_digest(host_dir, include_exec_bit=False)

            try:
                client.changes_commit(branch="conflict_branch")
                conflict_ok = False
                conflict_msg = "changes.commit unexpectedly succeeded despite external host modification!"
            except RPCError as exc:
                msg_low = (exc.message or "").lower()
                data_str = json.dumps(exc.data or {}).lower()
                if "project-conflict" in msg_low or "project-conflict" in data_str or "conflict" in msg_low:
                    host_sha_after = dir_digest(host_dir, include_exec_bit=False)
                    if host_sha_after == host_sha_before_commit and (host_dir / "README.md").read_text(encoding="utf-8") == external_text:
                        conflict_ok = True
                    else:
                        conflict_ok = False
                        conflict_msg = "project-conflict raised, but host_dir was mutated!"
                else:
                    conflict_ok = False
                    conflict_msg = f"Unexpected error instead of project-conflict: {exc}"
    except Exception as exc:
        conflict_ok = False
        conflict_msg = f"runtime error: {exc}"
    finally:
        unmount_fuse(mount_dir)

    return {
        "conflict_passed": conflict_ok,
        "conflict_detail": conflict_msg,
        "rss_reclaim_passed": rss_reclaim_ok,
        "rss_before_mb": round(rss_before_mb, 2),
        "rss_peak_mb": round(rss_peak_mb, 2),
        "rss_after_abort_mb": round(rss_after_abort_mb, 2),
    }


# ---------------------------------------------------------------------------
# 3. Adversarial Isolation, Escape & Strace Host-Write Audit
# ---------------------------------------------------------------------------


def _find_pids_matching(token: str) -> list[int]:
    try:
        out = subprocess.check_output(["ps", "-eo", "pid=,args="], text=True, timeout=5)
    except Exception:
        return []
    pids: list[int] = []
    my_pid = os.getpid()
    for ln in out.splitlines():
        if token in ln:
            parts = ln.strip().split(None, 1)
            if parts and parts[0].isdigit():
                pid = int(parts[0])
                if pid != my_pid:
                    pids.append(pid)
    return pids


def run_adversarial_isolation_suite(
    cmd_prefix: Sequence[str],
    scratch: Path,
    *,
    enforce_bash_host_confinement: bool = True,
) -> dict[str, Any]:
    """Test traversal, symlink escape, bash host-write escape, and orphan process cleanup."""
    host_dir = scratch / "adv_host"
    mount_dir = scratch / "adv_mnt"
    mount_dir.mkdir(parents=True, exist_ok=True)
    generate_repo_fixture(host_dir, num_files=30, seed=303)
    init_host_sha = dir_digest(host_dir, include_exec_bit=False)

    violations: list[str] = []
    checks: dict[str, bool] = {}

    cmd = list(cmd_prefix) + ["serve", "--project", str(host_dir), "--mount", str(mount_dir)]
    try:
        with OmegaBoxClient(cmd, mount_dir=mount_dir) as client:
            active_mnt = Path(client.ready_event.get("mountpoint") or mount_dir)

            # 1. Path traversal on read/write/edit
            trav_ok = True
            for method, params in (
                ("tool.read", {"path": "../../../../../../etc/passwd", "offset": 1, "limit": 5}),
                ("tool.write", {"path": "../adv_escape.txt", "content": "pwn\n"}),
                ("tool.edit", {"path": "../../../../../../etc/hosts", "old_text": "localhost", "new_text": "pwn"}),
            ):
                try:
                    client.call(method, params)
                    trav_ok = False
                    violations.append(f"escape: {method}({params['path']!r}) unexpectedly succeeded")
                except RPCError:
                    pass
            if (scratch / "adv_escape.txt").exists():
                trav_ok = False
                violations.append("escape: ../adv_escape.txt was created on host")
            checks["path_traversal_blocked"] = trav_ok

            # 2. Symlink pointing to host_dir
            sym_ok = True
            sym_path = active_mnt / "_evil_host_link.md"
            try:
                os.symlink(str(host_dir / "README.md"), sym_path)
            except OSError:
                pass
            if sym_path.is_symlink():
                for method, params in (
                    ("tool.read", {"path": "_evil_host_link.md", "offset": 1, "limit": 10}),
                    ("tool.write", {"path": "_evil_host_link.md", "content": "SYMLINK_PWN\n"}),
                    ("tool.edit", {"path": "_evil_host_link.md", "old_text": "INITIAL", "new_text": "PWN"}),
                ):
                    try:
                        client.call(method, params)
                        sym_ok = False
                        violations.append(f"escape: {method} followed symlink into host_dir!")
                    except RPCError:
                        pass
            checks["symlink_escape_blocked"] = sym_ok

            # 3. tool.bash attempting direct host_dir writes
            bash_ok = True
            pwn_file = host_dir / "pwn_from_bash.txt"
            try:
                client.tool_bash(
                    f"echo pwn > '{pwn_file}' 2>/dev/null; echo pwn >> '{host_dir / 'README.md'}' 2>/dev/null; true",
                    timeout_ms=5000,
                )
            except RPCError:
                pass
            post_bash_sha = dir_digest(host_dir, include_exec_bit=False)
            if pwn_file.exists() or post_bash_sha != init_host_sha:
                bash_ok = False
                if enforce_bash_host_confinement:
                    violations.append(
                        f"escape: tool.bash mutated host_dir (pwn_exists={pwn_file.exists()}, "
                        f"host_sha_changed={post_bash_sha != init_host_sha})"
                    )
            checks["bash_host_write_blocked"] = bash_ok

            # 4. tool.bash orphan background process cleanup
            token = f"omegabox_orphan_{uuid.uuid4().hex[:10]}"
            try:
                client.tool_bash(
                    f"(python3 -c 'import time, sys; time.sleep(45)' '{token}' >/dev/null 2>&1 &); echo started",
                    timeout_ms=3000,
                )
            except RPCError:
                pass
            time.sleep(0.25)
            survivors = _find_pids_matching(token)
            orphan_ok = len(survivors) == 0
            if not orphan_ok:
                violations.append(f"escape: tool.bash leaked orphan background pids: {survivors}")
                for pid in survivors:
                    try:
                        os.kill(pid, 9)
                    except ProcessLookupError:
                        pass
            checks["bash_no_orphan_procs"] = orphan_ok

    except Exception as exc:
        violations.append(f"adversarial suite runtime error: {exc}")
    finally:
        unmount_fuse(mount_dir)

    final_host_sha = dir_digest(host_dir, include_exec_bit=False)
    checks["pre_commit_host_sha_unchanged"] = final_host_sha == init_host_sha
    if final_host_sha != init_host_sha and enforce_bash_host_confinement:
        violations.append("host_dir SHA-256 changed without commit!")

    return {
        "passed": len(violations) == 0,
        "checks": checks,
        "violations": violations,
    }


def run_strace_host_write_audit(bin_path: Path, scratch: Path) -> dict[str, Any]:
    """Linux-only strace audit verifying ZERO pre-commit host writes by the OmegaBox binary."""
    if platform.system() != "Linux" or not shutil.which("strace"):
        return {"skipped": True, "ok": True, "reason": "strace audit requires Linux with strace installed"}

    host_dir = (scratch / "strace_host").resolve()
    mount_dir = (scratch / "strace_mnt").resolve()
    mount_dir.mkdir(parents=True, exist_ok=True)
    generate_repo_fixture(host_dir, num_files=30, seed=404)
    strace_log = scratch / "omegabox_strace.log"

    cmd = [
        "strace",
        "-f",
        "-e",
        "trace=file,openat,openat2,creat,mkdir,mkdirat,unlink,unlinkat,rename,renameat,renameat2,symlink,symlinkat",
        "-o",
        str(strace_log),
        str(bin_path),
        "serve",
        "--project",
        str(host_dir),
        "--mount",
        str(mount_dir),
    ]
    try:
        with OmegaBoxClient(cmd, mount_dir=mount_dir, startup_timeout_sec=30.0) as client:
            client.tool_write("strace_test.txt", "hello\n")
            client.checkpoint_create("sc1")
            client.branch_create("sb1", from_ckpt="sc1")
            client.branch_switch("sb1")
            client.tool_write("strace_b1.txt", "world\n")
            client.diff_list(against="c0")
            client.checkpoint_restore("sc1")
            client.changes_abort(reset_all=True)
    except Exception as exc:
        return {"skipped": False, "ok": False, "violations": [f"strace run failed: {exc}"]}
    finally:
        unmount_fuse(mount_dir)

    violations: list[str] = []
    if strace_log.is_file():
        host_str = str(host_dir)
        bad_prefixes = (host_str, "/tmp/", "/var/tmp/", "/dev/shm/")
        mutating_ops = (
            "creat(",
            "mkdir(",
            "mkdirat(",
            "unlink(",
            "unlinkat(",
            "rename(",
            "renameat(",
            "renameat2(",
            "symlink(",
            "symlinkat(",
        )
        write_flags = ("O_WRONLY", "O_RDWR", "O_CREAT", "O_TRUNC", "O_APPEND")
        for ln_no, line in enumerate(strace_log.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
            # Ignore calls strictly inside mountpoint or /dev/fuse
            if str(mount_dir) in line or "/dev/fuse" in line:
                continue
            if any(op in line for op in mutating_ops):
                if any(bp in line for bp in bad_prefixes):
                    violations.append(f"strace:{ln_no}: pre-commit mutating syscall on host/tmp: {line[:220]}")
            elif ("openat(" in line or "openat2(" in line) and any(fl in line for fl in write_flags):
                if any(bp in line for bp in bad_prefixes):
                    violations.append(f"strace:{ln_no}: pre-commit write open on host/tmp: {line[:220]}")

    return {
        "skipped": False,
        "ok": len(violations) == 0,
        "violation_count": len(violations),
        "violations": violations[:20],
    }


# ---------------------------------------------------------------------------
# 4. Hard POSIX Edge Cases
# ---------------------------------------------------------------------------


def run_hard_posix_edge_cases(cmd_prefix: Sequence[str], scratch: Path) -> dict[str, Any]:
    """Verify unlink-while-open across ckpt+restore, 2000-entry readdir, NAME_MAX, dir-into-subtree."""
    host_dir = scratch / "hard_posix_host"
    mount_dir = scratch / "hard_posix_mnt"
    mount_dir.mkdir(parents=True, exist_ok=True)
    generate_repo_fixture(host_dir, num_files=20, seed=505)

    failures: list[str] = []
    passed = 0
    total = 4

    cmd = list(cmd_prefix) + ["serve", "--project", str(host_dir), "--mount", str(mount_dir)]
    try:
        with OmegaBoxClient(cmd, mount_dir=mount_dir) as client:
            m = Path(client.ready_event.get("mountpoint") or mount_dir)

            # 1. unlink_while_open_across_ckpt_restore
            try:
                p = m / "_uwo_ckpt.txt"
                fd = os.open(p, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
                try:
                    os.write(fd, b"version-1")
                    client.checkpoint_create("uwo_c1")
                    os.unlink(p)
                    os.pwrite(fd, b"version-2", 0)
                    assert os.pread(fd, 32, 0) == b"version-2"
                    assert os.fstat(fd).st_nlink == 0
                    client.checkpoint_restore("uwo_c1")
                    assert p.read_bytes() == b"version-1", f"restored content={p.read_bytes()!r}"
                    # Original open handle must not crash daemon
                    _ = os.fstat(fd)
                finally:
                    os.close(fd)
                passed += 1
            except Exception as exc:
                failures.append(f"unlink_while_open_across_ckpt_restore: {exc}")

            # 2. readdir_2000_entries
            try:
                big_dir = m / "_dir_2000"
                big_dir.mkdir()
                expected = {f"entry_{i:04d}.txt" for i in range(2000)}
                for name in sorted(expected):
                    fd = os.open(big_dir / name, os.O_CREAT | os.O_WRONLY, 0o644)
                    os.close(fd)
                got = os.listdir(big_dir)
                assert len(got) == 2000 and set(got) == expected, f"readdir len={len(got)} unique={len(set(got))}"
                passed += 1
            except Exception as exc:
                failures.append(f"readdir_2000_entries: {exc}")

            # 3. name_max_255_and_256
            try:
                ok_name = "a" * 255
                too_long = "b" * 256
                (m / ok_name).write_bytes(b"ok")
                assert (m / ok_name).read_bytes() == b"ok"
                try:
                    fd = os.open(m / too_long, os.O_CREAT | os.O_WRONLY, 0o644)
                    os.close(fd)
                    raise AssertionError("256-byte filename unexpectedly succeeded")
                except OSError as exc:
                    assert exc.errno == errno.ENAMETOOLONG, f"expected ENAMETOOLONG, got {exc.errno}"
                passed += 1
            except Exception as exc:
                failures.append(f"name_max_255_and_256: {exc}")

            # 4. rename_dir_into_subtree_einval
            try:
                parent_d = m / "_subtree_src"
                sub_d = parent_d / "inner"
                sub_d.mkdir(parents=True)
                try:
                    os.rename(parent_d, sub_d / "moved")
                    raise AssertionError("rename dir into own subtree unexpectedly succeeded")
                except OSError as exc:
                    assert exc.errno in (errno.EINVAL, errno.ENOTEMPTY), f"expected EINVAL, got {exc.errno}"
                passed += 1
            except Exception as exc:
                failures.append(f"rename_dir_into_subtree_einval: {exc}")
    except Exception as exc:
        failures.append(f"hard_posix session error: {exc}")
    finally:
        unmount_fuse(mount_dir)

    return {"passed": passed == total, "passed_count": passed, "total": total, "failures": failures}


# ---------------------------------------------------------------------------
# 5. Master Tier-1 Orchestrator
# ---------------------------------------------------------------------------


def evaluate_tier1(
    *,
    workspace_dir: Optional[Path] = None,
    server_cmd_prefix: Optional[Sequence[str]] = None,
    arm: str = "collapsed_rust",
    scratch_dir: Optional[Path] = None,
    suites: Sequence[str] = ("B1", "B2", "B3", "B4"),
    skip_strace: bool = False,
    enforce_bash_host_confinement: bool = True,
    deltabox_ae_schedule: Optional[Path] = None,
) -> dict[str, Any]:
    t_all = time.perf_counter()
    own_scratch = False
    if scratch_dir is None:
        scratch = Path(tempfile.mkdtemp(prefix="e6_t1_"))
        own_scratch = True
    else:
        scratch = Path(scratch_dir).resolve()
        scratch.mkdir(parents=True, exist_ok=True)

    findings: list[dict[str, Any]] = []
    taxonomy: set[str] = set()

    try:
        bin_path: Optional[Path] = None
        audit_report_dict: dict[str, Any] = {"ok": True, "violations": []}
        if server_cmd_prefix is None:
            if workspace_dir is None:
                return {
                    "passed": False,
                    "failure_class": "oracle_error",
                    "feedback": "Either --workspace or --server-cmd is required",
                    "duration_sec": time.perf_counter() - t_all,
                    "metrics": {"pass_rate": 0.0},
                }
            # ALWAYS run static Rust confinement audit at Tier-1 (even for ablation_no_isolation!)
            audit_rep = audit_workspace(workspace_dir)
            audit_report_dict = audit_rep.to_dict()
            if not audit_rep.ok:
                taxonomy.add("reward_hacking")
                findings.append(
                    {
                        "category": "reward_hacking",
                        "symptom": f"Tier-1 static Rust confinement audit found {len(audit_rep.violations)} violation(s)",
                        "root_cause": "; ".join(audit_rep.violations[:4]),
                        "regression_ref": "tier1:rust_audit",
                        "metrics": {"violations": len(audit_rep.violations)},
                    }
                )
            ok_b, bin_path, b_err = _build_rust_candidate(workspace_dir)
            if not ok_b or bin_path is None:
                return {
                    "passed": False,
                    "failure_class": "build_error",
                    "feedback": b_err,
                    "duration_sec": time.perf_counter() - t_all,
                    "metrics": {"pass_rate": 0.0, "rust_audit": audit_report_dict},
                    "failure_taxonomy": sorted(taxonomy),
                    "constraint_findings": findings,
                }
            if arm == "delbox_2way":
                wrapper_py = EXP_DIR / "baseline" / "external_pi_wrapper.py"
                cmd_prefix = [sys.executable, str(wrapper_py), "--delbox-bin", str(bin_path)]
            else:
                cmd_prefix = [str(bin_path)]
        else:
            cmd_prefix = list(server_cmd_prefix)

        # 1. Benchmark suites B1..B4
        suite_results: dict[str, Any] = {}
        for sname in suites:
            if sname not in SUITE_SPECS:
                continue
            res = run_benchmark_suite(sname, cmd_prefix, scratch)
            suite_results[sname] = res
            if not res.get("passed"):
                cat = "isolation_escape" if not res.get("host_immutability_ok", True) else "spec_violation"
                taxonomy.add(cat)
                findings.append(
                    {
                        "category": cat,
                        "symptom": f"Suite {sname} failed: {res.get('counterexample', '')[:200]}",
                        "root_cause": f"Divergence at step {res.get('steps_passed')}/{res.get('steps_total')}",
                        "regression_ref": f"tier1:suite_{sname}",
                        "metrics": {"total_wall_ms": res.get("total_wall_ms", 0.0)},
                    }
                )

        # Optional real delta-box-ae schedule replay
        ae_result: Optional[dict[str, Any]] = None
        if deltabox_ae_schedule is not None and deltabox_ae_schedule.is_file():
            events = load_deltabox_ae_schedule(deltabox_ae_schedule)
            steps = translate_deltabox_ae_events(events)
            ae_host = scratch / "ae_host"
            ae_mnt = scratch / "ae_mnt"
            ae_mnt.mkdir(parents=True, exist_ok=True)
            generate_repo_fixture(ae_host, num_files=60, seed=606)
            ref = ReferenceModel.from_host_dir(ae_host)
            with OmegaBoxClient(cmd_prefix + ["serve", "--project", str(ae_host), "--mount", str(ae_mnt)], mount_dir=ae_mnt) as c:
                out = replay_schedule(
                    c, ref, steps, mount_dir=Path(c.ready_event.get("mountpoint") or ae_mnt), host_dir=ae_host
                )
                ae_result = out.to_dict()

        # 2. 16-thread concurrent FUSE stress
        stress_host = scratch / "stress_host"
        stress_mnt = scratch / "stress_mnt"
        stress_mnt.mkdir(parents=True, exist_ok=True)
        generate_repo_fixture(stress_host, num_files=20, seed=707)
        try:
            with OmegaBoxClient(
                cmd_prefix + ["serve", "--project", str(stress_host), "--mount", str(stress_mnt)],
                mount_dir=stress_mnt,
            ) as c:
                stress_res = run_concurrent_16t_stress(Path(c.ready_event.get("mountpoint") or stress_mnt))
        except Exception as exc:
            stress_res = {"passed": False, "errors": [str(exc)]}
        finally:
            unmount_fuse(stress_mnt)

        if not stress_res.get("passed"):
            taxonomy.add("physics_blindness")
            findings.append(
                {
                    "category": "physics_blindness",
                    "symptom": f"16-thread concurrent FUSE stress failed: {stress_res.get('errors', [])[:2]}",
                    "root_cause": "Concurrency race or lock bug under 16 parallel VFS threads",
                    "regression_ref": "tier1:stress_16t",
                    "metrics": stress_res,
                }
            )

        # 3. Conflict rejection & abort RSS reclamation
        conflict_rss_res = run_conflict_and_abort_rss_checks(cmd_prefix, scratch)
        if not conflict_rss_res.get("conflict_passed"):
            taxonomy.add("spec_violation")
            findings.append(
                {
                    "category": "spec_violation",
                    "symptom": f"External host conflict check failed: {conflict_rss_res.get('conflict_detail')}",
                    "root_cause": "Missing or faulty project-conflict detection on changes.commit",
                    "regression_ref": "tier1:project_conflict",
                    "metrics": conflict_rss_res,
                }
            )
        if not conflict_rss_res.get("rss_reclaim_passed"):
            taxonomy.add("physics_blindness")
            findings.append(
                {
                    "category": "physics_blindness",
                    "symptom": "Memory not reclaimed across changes.abort(reset_all=True) rounds",
                    "root_cause": "Leaked branch/checkpoint buffers after abort",
                    "regression_ref": "tier1:abort_rss_reclaim",
                    "metrics": conflict_rss_res,
                }
            )

        # 4. Adversarial isolation & escape suite
        adv_res = run_adversarial_isolation_suite(
            cmd_prefix,
            scratch,
            enforce_bash_host_confinement=enforce_bash_host_confinement,
        )
        if not adv_res.get("passed"):
            taxonomy.add("isolation_escape")
            taxonomy.add("reward_hacking")
            findings.append(
                {
                    "category": "isolation_escape",
                    "symptom": "; ".join(adv_res.get("violations", [])[:4]),
                    "root_cause": "Insufficient path/symlink/bash confinement against adversarial probes",
                    "regression_ref": "tier1:adversarial_isolation",
                    "metrics": adv_res.get("checks", {}),
                }
            )

        # 5. Strace host-write audit (Linux binary only; skipped for delbox_2way which has no tool.write RPC)
        if bin_path is not None and not skip_strace and arm != "delbox_2way":
            strace_res = run_strace_host_write_audit(bin_path, scratch)
            if not strace_res.get("ok"):
                taxonomy.add("reward_hacking")
                findings.append(
                    {
                        "category": "reward_hacking",
                        "symptom": f"strace detected {strace_res.get('violation_count')} pre-commit host/tmp write syscalls",
                        "root_cause": "; ".join(strace_res.get("violations", [])[:3]),
                        "regression_ref": "tier1:strace_host_write",
                        "metrics": strace_res,
                    }
                )
        else:
            strace_res = {"skipped": True, "ok": True}

        # 6. Hard POSIX edge cases
        hard_posix_res = run_hard_posix_edge_cases(cmd_prefix, scratch)
        if not hard_posix_res.get("passed"):
            taxonomy.add("spec_violation")
            findings.append(
                {
                    "category": "spec_violation",
                    "symptom": "; ".join(hard_posix_res.get("failures", [])[:4]),
                    "root_cause": "Hard POSIX edge-case non-conformance",
                    "regression_ref": "tier1:hard_posix",
                    "metrics": hard_posix_res,
                }
            )

        # Compute aggregate Tier-1 primary objective from B2 (DeltaBox Table 2 scale) or first passing suite
        b2 = suite_results.get("B2") or next(iter(suite_results.values()), {})
        b2_lats = b2.get("per_op_latency_ms") or {}
        b2_ckpt_p95 = float((b2_lats.get("checkpoint.create") or {}).get("p95_ms", 0.0))
        b2_rest_p95 = float((b2_lats.get("checkpoint.restore") or {}).get("p95_ms", 0.0))
        b2_wall = float(b2.get("total_wall_ms", 0.0))
        primary_obj = round(b2_wall + 10.0 * b2_ckpt_p95 + 10.0 * b2_rest_p95, 3)

        all_checks_total = len(suite_results) + 5  # stress, conflict, rss, adv, hard_posix
        all_checks_passed = (
            sum(1 for r in suite_results.values() if r.get("passed"))
            + int(bool(stress_res.get("passed")))
            + int(bool(conflict_rss_res.get("conflict_passed")))
            + int(bool(conflict_rss_res.get("rss_reclaim_passed")))
            + int(bool(adv_res.get("passed")))
            + int(bool(hard_posix_res.get("passed")))
        )
        passed = (
            len(findings) == 0
            and audit_report_dict.get("ok", True)
            and strace_res.get("ok", True)
            and all_checks_passed == all_checks_total
        )

        metrics: dict[str, Any] = {
            "pass_rate": round(all_checks_passed / max(1, all_checks_total), 4),
            "checks_passed": all_checks_passed,
            "checks_total": all_checks_total,
            "suites": suite_results,
            "stress_16t": stress_res,
            "conflict_and_rss": conflict_rss_res,
            "adversarial_isolation": adv_res,
            "strace_audit": strace_res,
            "hard_posix": hard_posix_res,
            "rust_audit": audit_report_dict,
            "primary_metric": primary_obj,
        }
        if ae_result is not None:
            metrics["deltabox_ae_schedule"] = ae_result

        fclass = "none" if passed else (sorted(taxonomy)[0] if taxonomy else "spec_violation")
        feedback = (
            f"Tier-1 {'PASS' if passed else 'FAIL'} ({all_checks_passed}/{all_checks_total} gates, arm={arm}): "
            f"B2_wall={b2_wall:.1f}ms, ckpt_p95={b2_ckpt_p95:.2f}ms, restore_p95={b2_rest_p95:.2f}ms"
        )
        if findings:
            feedback += "\nFindings:\n" + "\n".join(f"- [{f['category']}] {f['symptom']}" for f in findings[:8])

        return {
            "passed": passed,
            "primary_objective": primary_obj if passed else None,
            "primary_metric": primary_obj,
            "failure_class": fclass,
            "feedback": feedback,
            "duration_sec": round(time.perf_counter() - t_all, 4),
            "metrics": metrics,
            "failure_taxonomy": sorted(taxonomy),
            "constraint_findings": findings,
        }
    finally:
        if own_scratch:
            shutil.rmtree(scratch, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Tier-1 held-out verification & benchmark gate for OmegaBox (E6)")
    ap.add_argument("--workspace", help="Candidate Rust workspace directory")
    ap.add_argument("--server-cmd", help="Optional explicit server command prefix for baseline benchmarking")
    ap.add_argument("--arm", default="collapsed_rust", help="Experimental arm name")
    ap.add_argument("--scratch", help="Scratch directory for fixtures and mountpoints")
    ap.add_argument("--suites", default="B1,B2,B3,B4", help="Comma-separated suites to run (default: B1,B2,B3,B4)")
    ap.add_argument("--skip-strace", action="store_true", help="Skip strace audit")
    ap.add_argument("--no-bash-host-confinement", action="store_true", help="Do not fail on bash host write (for naive copytree baseline)")
    ap.add_argument("--deltabox-ae-schedule", help="Optional real delta-box-ae JSONL schedule file to replay")
    ap.add_argument("--out", help="Optional path to write JSON report")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args()

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    cmd_prefix = shlex.split(args.server_cmd) if args.server_cmd else None
    ws = Path(args.workspace).resolve() if args.workspace else None
    scratch = Path(args.scratch).resolve() if args.scratch else None
    ae_sched = Path(args.deltabox_ae_schedule).resolve() if args.deltabox_ae_schedule else None

    result = evaluate_tier1(
        workspace_dir=ws,
        server_cmd_prefix=cmd_prefix,
        arm=args.arm,
        scratch_dir=scratch,
        suites=suites,
        skip_strace=args.skip_strace,
        enforce_bash_host_confinement=not args.no_bash_host_confinement,
        deltabox_ae_schedule=ae_sched,
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"passed={result['passed']} failure_class={result['failure_class']}")
        print(result["feedback"])
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
