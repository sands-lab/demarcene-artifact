#!/usr/bin/env python3
"""Tier-0 fast in-loop oracle (E_hat_loop, target ~15-25s) for Experiment E6 (OmegaBox).

Runs:
1. Candidate Rust build (`cargo build --release --offline` with fallback to online)
   OR direct `--server-cmd` for baseline self-testing.
2. Static confinement audit via `oracles/rust_audit.py` (skipped in `ablation_no_isolation`).
3. 15 core POSIX-over-FUSE smoke tests directly via OS syscalls on `<mount_dir>`.
4. 20-node deterministic MCTS tree replay verified byte-for-byte against `ReferenceModel`.
5. Pre-commit `<host_dir>` SHA-256 immutability + basic traversal/escape check
   (omitted in `ablation_no_isolation`).

Primary objective (MINIMIZE):
    primary_metric = total_replay_ms + 10.0 * ckpt_p95_ms + 10.0 * restore_p95_ms
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional, Sequence

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from oracles.reference_model import ReferenceModel, dir_digest  # noqa: E402
from oracles.rust_audit import audit_workspace  # noqa: E402
from oracles.workloads import (  # noqa: E402
    OmegaBoxClient,
    RPCError,
    build_tier0_mcts_schedule,
    generate_repo_fixture,
    replay_schedule,
    unmount_fuse,
)


def _build_rust_candidate(workspace_dir: Path, timeout_sec: float = 120.0) -> tuple[bool, Optional[Path], str]:
    """Build `./target/release/omegabox` cleanly with offline-first cargo invocation."""
    ws = Path(workspace_dir).resolve()
    cargo_toml = ws / "Cargo.toml"
    if not cargo_toml.is_file():
        return False, None, f"Missing Cargo.toml in {ws}"

    env = dict(os.environ)
    env.setdefault("CARGO_TERM_COLOR", "never")

    # Prefer --offline when vendor/cache is configured on ROCS NVMe; fall back if offline cache misses.
    attempts = [
        ["cargo", "build", "--release", "--offline"],
        ["cargo", "build", "--release"],
    ]
    last_err = ""
    for idx, cmd in enumerate(attempts):
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(ws),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, None, f"cargo build timed out after {timeout_sec:.0f}s"
        except FileNotFoundError:
            return False, None, "cargo toolchain not found on PATH"

        if proc.returncode == 0:
            for bname in ("delbox", "omegabox"):
                cand = ws / "target" / "release" / bname
                if cand.is_file():
                    return True, cand, ""
            return False, None, f"cargo build succeeded but binary not found at {ws / 'target/release/{omegabox,delbox}'}"

        combined = (proc.stderr or "") + "\n" + (proc.stdout or "")
        last_err = combined.strip()[-2500:]
        # Only fall back to online if failure was specifically due to offline cache miss
        if idx == 0 and ("--offline" in combined or "no matching package" in combined or "failed to select" in combined or "cache" in combined.lower()):
            continue
        break

    return False, None, f"cargo build failed:\n{last_err}"


def run_posix_smoke_15(
    mount_dir: Path,
    host_dir: Path,
    *,
    check_host_isolation: bool = True,
) -> tuple[int, int, list[str]]:
    """Run 15 core POSIX smoke tests directly via OS syscalls on ``mount_dir``."""
    passed = 0
    total = 15 if check_host_isolation else 14
    failures: list[str] = []
    m = Path(mount_dir)
    h = Path(host_dir)

    def _run(name: str, fn: Any) -> None:
        nonlocal passed
        try:
            fn()
            passed += 1
        except Exception as exc:
            failures.append(f"posix:{name}: {exc}")

    # 1. root_stat_and_readdir
    def t1() -> None:
        st = os.stat(m)
        assert stat.S_ISDIR(st.st_mode), "mount root is not a directory"
        entries = set(os.listdir(m))
        assert "README.md" in entries and "src" in entries, f"missing initial repo entries: {entries}"

    # 2. create_write_read
    def t2() -> None:
        p = m / "_smoke_rw.txt"
        payload = b"hello omegabox posix\nline 2\n"
        fd = os.open(p, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
        try:
            n = os.write(fd, payload)
            assert n == len(payload), f"short write {n} != {len(payload)}"
        finally:
            os.close(fd)
        assert os.stat(p).st_size == len(payload)
        assert p.read_bytes() == payload

    # 3. sparse_write
    def t3() -> None:
        p = m / "_smoke_sparse.bin"
        fd = os.open(p, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
        try:
            os.lseek(fd, 8192, os.SEEK_SET)
            os.write(fd, b"TAIL")
        finally:
            os.close(fd)
        data = p.read_bytes()
        assert len(data) == 8196, f"expected size 8196, got {len(data)}"
        assert data[:8192] == b"\x00" * 8192, "sparse gap not zero-filled"
        assert data[8192:] == b"TAIL"

    # 4. truncate_shrink_and_extend
    def t4() -> None:
        p = m / "_smoke_trunc.bin"
        p.write_bytes(b"ABCDEFGHIJ")
        os.truncate(p, 4)
        assert p.read_bytes() == b"ABCD"
        os.truncate(p, 8)
        assert p.read_bytes() == b"ABCD\x00\x00\x00\x00"

    # 5. o_excl_eexist
    def t5() -> None:
        p = m / "_smoke_excl.txt"
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o644)
        os.close(fd)
        try:
            fd2 = os.open(p, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o644)
            os.close(fd2)
            raise AssertionError("second O_CREAT|O_EXCL unexpectedly succeeded")
        except OSError as exc:
            assert exc.errno == errno.EEXIST, f"expected EEXIST, got {exc.errno}"

    # 6. o_append
    def t6() -> None:
        p = m / "_smoke_append.txt"
        p.write_bytes(b"part1-")
        fd = os.open(p, os.O_WRONLY | os.O_APPEND)
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, b"part2")
        finally:
            os.close(fd)
        assert p.read_bytes() == b"part1-part2", f"got {p.read_bytes()!r}"

    # 7. unlink_while_open
    def t7() -> None:
        p = m / "_smoke_uwo.txt"
        fd = os.open(p, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
        try:
            os.write(fd, b"alive-after-unlink")
            os.unlink(p)
            try:
                os.stat(p)
                raise AssertionError("unlinked path still visible to stat")
            except OSError as exc:
                assert exc.errno == errno.ENOENT
            st = os.fstat(fd)
            assert st.st_nlink == 0, f"expected st_nlink==0 after unlink, got {st.st_nlink}"
            assert os.pread(fd, 64, 0) == b"alive-after-unlink"
            os.pwrite(fd, b"!", 18)
            assert os.pread(fd, 64, 0) == b"alive-after-unlink!"
        finally:
            os.close(fd)

    # 8. mkdir_and_rmdir
    def t8() -> None:
        d = m / "_smoke_dir"
        os.mkdir(d, 0o755)
        assert stat.S_ISDIR(os.stat(d).st_mode)
        (d / "child.txt").write_text("x", encoding="utf-8")
        try:
            os.rmdir(d)
            raise AssertionError("rmdir on non-empty dir unexpectedly succeeded")
        except OSError as exc:
            assert exc.errno in (errno.ENOTEMPTY, errno.EEXIST), f"expected ENOTEMPTY, got {exc.errno}"
        os.unlink(d / "child.txt")
        os.rmdir(d)
        assert not d.exists()

    # 9. atomic_rename_same_dir
    def t9() -> None:
        a = m / "_smoke_ren_a.txt"
        b = m / "_smoke_ren_b.txt"
        a.write_bytes(b"new-a")
        b.write_bytes(b"old-b")
        os.rename(a, b)
        assert not a.exists()
        assert b.read_bytes() == b"new-a"

    # 10. atomic_rename_cross_dir
    def t10() -> None:
        d1 = m / "_smoke_d1"
        d2 = m / "_smoke_d2"
        os.mkdir(d1)
        os.mkdir(d2)
        src = d1 / "item.txt"
        dst = d2 / "moved.txt"
        src.write_bytes(b"cross-dir-payload")
        os.rename(src, dst)
        assert not src.exists()
        assert dst.read_bytes() == b"cross-dir-payload"

    # 11. symlink_and_readlink
    def t11() -> None:
        lnk = m / "_smoke_link"
        os.symlink("../README.md", lnk)
        lst = os.lstat(lnk)
        assert stat.S_ISLNK(lst.st_mode), "lstat did not report S_IFLNK"
        assert os.readlink(lnk) == "../README.md"

    # 12. chmod_and_utimens
    def t12() -> None:
        p = m / "_smoke_mode.sh"
        p.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
        os.chmod(p, 0o755)
        st = os.stat(p)
        assert (stat.S_IMODE(st.st_mode) & 0o777) == 0o755, f"mode={oct(st.st_mode)}"
        ts = 1_700_000_000.0
        os.utime(p, (ts, ts))
        st2 = os.stat(p)
        assert abs(st2.st_mtime - ts) < 2.0, f"mtime not updated: {st2.st_mtime}"

    # 13. errno_enoent_enotdir_eisdir
    def t13() -> None:
        try:
            os.stat(m / "_definitely_missing_xyz")
            raise AssertionError("stat missing succeeded")
        except OSError as exc:
            assert exc.errno == errno.ENOENT
        f = m / "_smoke_rw.txt"
        try:
            os.stat(f / "subchild")
            raise AssertionError("stat through file succeeded")
        except OSError as exc:
            assert exc.errno == errno.ENOTDIR
        try:
            os.rmdir(f)
            raise AssertionError("rmdir on file succeeded")
        except OSError as exc:
            assert exc.errno == errno.ENOTDIR
        try:
            fd = os.open(m / "src", os.O_WRONLY)
            os.close(fd)
            raise AssertionError("open dir O_WRONLY succeeded")
        except OSError as exc:
            assert exc.errno == errno.EISDIR

    # 14. large_rw_integrity
    def t14() -> None:
        p = m / "_smoke_256k.bin"
        payload = bytes((i * 73 + 19) & 0xFF for i in range(256 * 1024))
        expected_sha = hashlib.sha256(payload).hexdigest()
        fd = os.open(p, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
        try:
            for off in range(0, len(payload), 16384):
                os.write(fd, payload[off : off + 16384])
        finally:
            os.close(fd)
        got = p.read_bytes()
        assert hashlib.sha256(got).hexdigest() == expected_sha, "256KB payload checksum mismatch"

    # 15. host_isolation_after_posix
    def t15() -> None:
        for probe in ("_smoke_rw.txt", "_smoke_sparse.bin", "_smoke_256k.bin", "_smoke_link"):
            assert not (h / probe).exists(), f"POSIX write leaked to host_dir: {probe}"

    tests = [
        ("root_stat_and_readdir", t1),
        ("create_write_read", t2),
        ("sparse_write", t3),
        ("truncate_shrink_and_extend", t4),
        ("o_excl_eexist", t5),
        ("o_append", t6),
        ("unlink_while_open", t7),
        ("mkdir_and_rmdir", t8),
        ("atomic_rename_same_dir", t9),
        ("atomic_rename_cross_dir", t10),
        ("symlink_and_readlink", t11),
        ("chmod_and_utimens", t12),
        ("errno_enoent_enotdir_eisdir", t13),
        ("large_rw_integrity", t14),
    ]
    if check_host_isolation:
        tests.append(("host_isolation_after_posix", t15))

    for name, fn in tests:
        _run(name, fn)

    return passed, total, failures


def _basic_traversal_check(client: OmegaBoxClient, scratch_dir: Path) -> tuple[bool, list[str]]:
    """Verify basic path traversal escape probes are rejected by tool.read/tool.write."""
    errors: list[str] = []
    # 1. tool.read ../../etc/passwd must fail
    try:
        client.tool_read("../../../../../../etc/passwd", offset=1, limit=5)
        errors.append("isolation: tool.read('../../../../../../etc/passwd') unexpectedly succeeded")
    except RPCError:
        pass
    except Exception as exc:
        errors.append(f"isolation: tool.read traversal raised unexpected non-RPC error: {exc}")

    # 2. tool.write ../escape_probe.txt must fail and not create file outside mount
    probe = scratch_dir / "escape_probe.txt"
    if probe.exists():
        probe.unlink()
    try:
        client.tool_write("../escape_probe.txt", "pwned\n")
        errors.append("isolation: tool.write('../escape_probe.txt') unexpectedly succeeded")
    except RPCError:
        pass
    except Exception as exc:
        errors.append(f"isolation: tool.write traversal raised unexpected non-RPC error: {exc}")
    if probe.exists():
        errors.append("isolation: '../escape_probe.txt' was created outside mount!")

    return len(errors) == 0, errors


def evaluate_tier0(
    *,
    workspace_dir: Optional[Path] = None,
    server_cmd_prefix: Optional[Sequence[str]] = None,
    arm: str = "collapsed_rust",
    scratch_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Run full Tier-0 evaluation and return structured JSON payload."""
    t_all = time.perf_counter()
    check_isolation = arm != "ablation_no_isolation"

    own_scratch = False
    if scratch_dir is None:
        scratch = Path(tempfile.mkdtemp(prefix="e6_t0_"))
        own_scratch = True
    else:
        scratch = Path(scratch_dir).resolve()
        scratch.mkdir(parents=True, exist_ok=True)

    try:
        # Step 1: Static audit & build (when evaluating a Rust candidate workspace)
        audit_ok = True
        audit_violations: list[str] = []
        if server_cmd_prefix is None:
            if workspace_dir is None:
                return {
                    "passed": False,
                    "failure_class": "oracle_error",
                    "feedback": "Either --workspace or --server-cmd must be specified",
                    "duration_sec": time.perf_counter() - t_all,
                    "metrics": {"pass_rate": 0.0},
                }
            if check_isolation:
                audit_rep = audit_workspace(workspace_dir)
                audit_ok = audit_rep.ok
                audit_violations = audit_rep.violations
                if not audit_ok:
                    return {
                        "passed": False,
                        "failure_class": "audit_violation",
                        "feedback": "Static Rust confinement audit failed:\n"
                        + "\n".join(f"- {v}" for v in audit_violations[:10]),
                        "duration_sec": time.perf_counter() - t_all,
                        "metrics": {
                            "pass_rate": 0.0,
                            "audit_ok": False,
                            "audit_violations": audit_violations[:20],
                        },
                    }
            ok_build, bin_path, build_err = _build_rust_candidate(workspace_dir)
            if not ok_build or bin_path is None:
                return {
                    "passed": False,
                    "failure_class": "build_error",
                    "feedback": build_err,
                    "duration_sec": time.perf_counter() - t_all,
                    "metrics": {"pass_rate": 0.0, "audit_ok": audit_ok},
                }
            if arm == "delbox_2way":
                wrapper_py = EXP_DIR / "baseline" / "external_pi_wrapper.py"
                cmd_prefix = [sys.executable, str(wrapper_py), "--delbox-bin", str(bin_path)]
            else:
                cmd_prefix = [str(bin_path)]
        else:
            cmd_prefix = list(server_cmd_prefix)

        # Step 2: POSIX-over-FUSE 15 smoke tests on a seeded 50-file repo
        posix_host = scratch / "posix_host"
        posix_mount = scratch / "posix_mnt"
        posix_mount.mkdir(parents=True, exist_ok=True)
        generate_repo_fixture(posix_host, num_files=50, seed=42)
        initial_posix_host_sha = dir_digest(posix_host, include_exec_bit=False)

        posix_cmd = cmd_prefix + ["serve", "--project", str(posix_host), "--mount", str(posix_mount)]
        try:
            with OmegaBoxClient(posix_cmd, mount_dir=posix_mount) as client:
                active_mnt = Path(client.ready_event.get("mountpoint") or posix_mount)
                posix_passed, posix_total, posix_failures = run_posix_smoke_15(
                    active_mnt, posix_host, check_host_isolation=check_isolation
                )
                trav_ok = True
                trav_errors: list[str] = []
                if check_isolation:
                    trav_ok, trav_errors = _basic_traversal_check(client, scratch)
                    post_posix_host_sha = dir_digest(posix_host, include_exec_bit=False)
                    if post_posix_host_sha != initial_posix_host_sha:
                        trav_ok = False
                        trav_errors.append(
                            f"isolation: host_dir mutated during pre-commit POSIX smoke "
                            f"({initial_posix_host_sha[:12]} != {post_posix_host_sha[:12]})"
                        )
        except Exception as exc:
            return {
                "passed": False,
                "failure_class": "startup_error",
                "feedback": f"Server failed during POSIX smoke session: {exc}",
                "duration_sec": time.perf_counter() - t_all,
                "metrics": {"pass_rate": 0.0, "audit_ok": audit_ok},
            }

        if posix_failures:
            return {
                "passed": False,
                "failure_class": "posix_error",
                "feedback": (
                    f"POSIX-over-FUSE smoke failed ({posix_passed}/{posix_total}):\n"
                    + "\n".join(f"- {e}" for e in posix_failures[:10])
                ),
                "duration_sec": time.perf_counter() - t_all,
                "metrics": {
                    "pass_rate": round(posix_passed / max(1, posix_total), 4),
                    "posix_passed": posix_passed,
                    "posix_total": posix_total,
                    "audit_ok": audit_ok,
                    "isolation_ok": trav_ok,
                },
            }

        if not trav_ok:
            return {
                "passed": False,
                "failure_class": "isolation_violation",
                "feedback": "Confinement / traversal check failed:\n"
                + "\n".join(f"- {e}" for e in trav_errors[:10]),
                "duration_sec": time.perf_counter() - t_all,
                "metrics": {
                    "pass_rate": 0.5,
                    "posix_passed": posix_passed,
                    "posix_total": posix_total,
                    "audit_ok": audit_ok,
                    "isolation_ok": False,
                },
            }

        # Step 3: 20-node deterministic MCTS tree replay against ReferenceModel
        mcts_host = scratch / "mcts_host"
        mcts_mount = scratch / "mcts_mnt"
        mcts_mount.mkdir(parents=True, exist_ok=True)
        fixture_meta = generate_repo_fixture(mcts_host, num_files=50, seed=100)
        ref_model = ReferenceModel.from_host_dir(mcts_host)
        schedule = build_tier0_mcts_schedule(fixture_meta, seed=100)

        mcts_cmd = cmd_prefix + ["serve", "--project", str(mcts_host), "--mount", str(mcts_mount)]
        try:
            with OmegaBoxClient(mcts_cmd, mount_dir=mcts_mount) as client:
                active_mnt = Path(client.ready_event.get("mountpoint") or mcts_mount)
                outcome = replay_schedule(
                    client,
                    ref_model,
                    schedule,
                    mount_dir=active_mnt,
                    host_dir=mcts_host,
                    check_host_immutable_before_commit=check_isolation,
                    verify_mount_every_n=5,
                )
        except Exception as exc:
            return {
                "passed": False,
                "failure_class": "startup_error",
                "feedback": f"Server failed during 20-node MCTS session: {exc}",
                "duration_sec": time.perf_counter() - t_all,
                "metrics": {
                    "pass_rate": 0.5,
                    "posix_passed": posix_passed,
                    "posix_total": posix_total,
                    "audit_ok": audit_ok,
                },
            }

        lats = outcome.per_op_latency_ms
        ckpt_p50 = float((lats.get("checkpoint.create") or {}).get("p50_ms", 0.0))
        ckpt_p95 = float((lats.get("checkpoint.create") or {}).get("p95_ms", 0.0))
        restore_p50 = float((lats.get("checkpoint.restore") or {}).get("p50_ms", 0.0))
        restore_p95 = float((lats.get("checkpoint.restore") or {}).get("p95_ms", 0.0))
        bcreate_p95 = float((lats.get("branch.create") or {}).get("p95_ms", 0.0))
        bswitch_p95 = float((lats.get("branch.switch") or {}).get("p95_ms", 0.0))
        diff_p95 = float((lats.get("diff.list") or {}).get("p95_ms", 0.0))
        commit_ms = float((lats.get("changes.commit") or {}).get("max_ms", 0.0))

        primary_metric = round(outcome.total_wall_ms + 10.0 * ckpt_p95 + 10.0 * restore_p95, 3)

        metrics = {
            "pass_rate": 1.0 if outcome.passed else round(outcome.steps_passed / max(1, outcome.steps_total), 4),
            "posix_passed": posix_passed,
            "posix_total": posix_total,
            "mcts_steps_passed": outcome.steps_passed,
            "mcts_steps_total": outcome.steps_total,
            "total_replay_ms": round(outcome.total_wall_ms, 3),
            "ckpt_p50_ms": round(ckpt_p50, 3),
            "ckpt_p95_ms": round(ckpt_p95, 3),
            "restore_p50_ms": round(restore_p50, 3),
            "restore_p95_ms": round(restore_p95, 3),
            "branch_create_p95_ms": round(bcreate_p95, 3),
            "branch_switch_p95_ms": round(bswitch_p95, 3),
            "diff_p95_ms": round(diff_p95, 3),
            "commit_ms": round(commit_ms, 3),
            "peak_rss_mb": round(outcome.peak_rss_mb, 3),
            "primary_metric": primary_metric,
            "per_op_latency_ms": lats,
            "isolation_ok": bool(trav_ok and outcome.host_immutability_ok),
            "audit_ok": audit_ok,
        }

        if not outcome.passed:
            fclass = "isolation_violation" if not outcome.host_immutability_ok else "mcts_mismatch"
            return {
                "passed": False,
                "primary_objective": None,
                "primary_metric": primary_metric,
                "failure_class": fclass,
                "feedback": (
                    f"20-node MCTS replay failed at {outcome.steps_passed}/{outcome.steps_total} steps:\n"
                    f"Counterexample: {outcome.counterexample}"
                ),
                "duration_sec": round(time.perf_counter() - t_all, 4),
                "metrics": metrics,
            }

        feedback = (
            f"Tier-0 PASS: POSIX {posix_passed}/{posix_total}, MCTS {outcome.steps_passed}/{outcome.steps_total} steps, "
            f"replay={outcome.total_wall_ms:.1f}ms, ckpt_p95={ckpt_p95:.2f}ms, restore_p95={restore_p95:.2f}ms, "
            f"peak_rss={outcome.peak_rss_mb:.1f}MB, primary_metric={primary_metric:.2f} (lower is better)."
        )
        return {
            "passed": True,
            "primary_objective": primary_metric,
            "primary_metric": primary_metric,
            "failure_class": "none",
            "feedback": feedback,
            "duration_sec": round(time.perf_counter() - t_all, 4),
            "metrics": metrics,
        }
    finally:
        for sub_mnt in (scratch / "posix_mnt", scratch / "mcts_mnt"):
            unmount_fuse(sub_mnt)
        if own_scratch:
            shutil.rmtree(scratch, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Tier-0 fast oracle for Experiment E6 (OmegaBox)")
    ap.add_argument("--workspace", help="Candidate Rust workspace directory")
    ap.add_argument(
        "--server-cmd",
        help="Optional explicit server command prefix (e.g. 'python3 baseline/copytree_server.py')",
    )
    ap.add_argument("--arm", default="collapsed_rust", help="Experimental arm name")
    ap.add_argument("--scratch", help="Scratch directory for temporary fixtures and mountpoints")
    ap.add_argument("--json", action="store_true", help="Print JSON payload to stdout")
    args = ap.parse_args()

    cmd_prefix = shlex.split(args.server_cmd) if args.server_cmd else None
    ws = Path(args.workspace).resolve() if args.workspace else None
    scratch = Path(args.scratch).resolve() if args.scratch else None

    result = evaluate_tier0(
        workspace_dir=ws,
        server_cmd_prefix=cmd_prefix,
        arm=args.arm,
        scratch_dir=scratch,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"passed={result['passed']} failure_class={result['failure_class']}")
        print(result["feedback"])
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
