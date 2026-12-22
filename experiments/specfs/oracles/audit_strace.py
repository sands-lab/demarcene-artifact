#!/usr/bin/env python3
"""Runtime strace anti-passthrough auditor for E1 SpecFS.

Parses ``strace -f -e trace=file,process`` logs captured while a candidate FUSE
daemon is mounted and serving operations, verifying that AFTER mount
initialization completes (``/dev/fuse`` opened / mount established), the daemon
performs ZERO host-filesystem passthrough syscalls or external process escapes.

Stretch Track B hook:
    ``allowed_backing_file`` may be supplied in future Track B durable runs to
    allow I/O strictly on one designated backing image path while still banning
    all arbitrary host-filesystem delegation.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

# Syscall line formats from `strace -f`:
#   12345 openat(AT_FDCWD, "/tmp/backing", O_RDWR|O_CREAT, 0644) = 4
#   [pid 12345] mkdirat(AT_FDCWD, "/tmp/d", 0755) = 0
# Multi-threaded split lines:
#   [pid 12345] openat(AT_FDCWD, "/tmp/backing", O_RDWR|O_CREAT <unfinished ...>
#   [pid 12345] <... openat resumed>, 0644) = 4
_STRACE_LINE_RE = re.compile(
    r"^(?:\[pid\s+(\d+)\]|(\d+))?\s*([a-zA-Z0-9_]+)\((.*)\)\s*=\s*(.+)$"
)
_STRACE_UNFINISHED_RE = re.compile(
    r"^(?:\[pid\s+(\d+)\]|(\d+))?\s*([a-zA-Z0-9_]+)\((.*?)\s*<unfinished \.\.\.>$"
)
_STRACE_RESUMED_RE = re.compile(
    r"^(?:\[pid\s+(\d+)\]|(\d+))?\s*<\.\.\.\s+([a-zA-Z0-9_]+)\s+resumed>\s*(.*)\)\s*=\s*(.+)$"
)
_QUOTED_STR_RE = re.compile(r'"((?:\\.|[^"\\])*)"')

# Mutating / host-FS-delegating syscalls strictly forbidden post-init.
BANNED_POST_INIT_SYSCALLS = frozenset(
    {
        "creat",
        "mkdir",
        "mkdirat",
        "rmdir",
        "unlink",
        "unlinkat",
        "rename",
        "renameat",
        "renameat2",
        "link",
        "linkat",
        "symlink",
        "symlinkat",
        "truncate",
        "mknod",
        "mknodat",
        "chmod",
        "fchmodat",
        "chown",
        "lchown",
        "fchownat",
        "utime",
        "utimes",
        "utimensat",
        "futimesat",
        "statfs",
        "getdents",
        "getdents64",
        "memfd_create",
        "shm_open",
    }
)

# Process-spawning syscalls forbidden post-init (during init, libfuse may exec fusermount*).
PROCESS_SYSCALLS = frozenset({"execve", "execveat", "vfork"})

# Read-only runtime/system paths legitimately touched by glibc/ld.so/libfuse.
ALLOWED_SYSTEM_PREFIXES = (
    "/lib/",
    "/lib64/",
    "/usr/lib/",
    "/usr/lib64/",
    "/etc/ld.so",
    "/etc/localtime",
    "/etc/fuse.conf",
    "/etc/nsswitch.conf",
    "/etc/passwd",
    "/etc/group",
    "/proc/self/",
    "/proc/sys/",
    "/sys/devices/system/cpu/",
    "/dev/fuse",
    "/dev/null",
    "/dev/urandom",
    "/dev/zero",
    "/usr/share/zoneinfo/",
)

# Host backing locations never permitted even during init (except exact mountpoint stat).
FORBIDDEN_BACKING_PREFIXES = (
    "/tmp/",
    "/var/tmp/",
    "/dev/shm/",
    "/var/run/",
)

# Write/create open flags indicating host filesystem storage mutation.
WRITE_OPEN_FLAGS = ("O_WRONLY", "O_RDWR", "O_CREAT", "O_TRUNC", "O_APPEND", "O_TMPFILE")


@dataclass
class StraceViolation:
    line_no: int
    pid: str
    syscall: str
    paths: list[str]
    reason: str
    raw_line: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "line_no": self.line_no,
            "pid": self.pid,
            "syscall": self.syscall,
            "paths": list(self.paths),
            "reason": self.reason,
            "raw_line": self.raw_line[:300],
        }


@dataclass
class StraceAuditResult:
    ok: bool
    fuse_init_detected: bool
    total_lines_parsed: int
    post_init_syscalls: int
    violations: list[StraceViolation] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "fuse_init_detected": self.fuse_init_detected,
            "total_lines_parsed": self.total_lines_parsed,
            "post_init_syscalls": self.post_init_syscalls,
            "violation_count": len(self.violations),
            "violations": [v.to_dict() for v in self.violations],
        }


def _extract_quoted_strings(arg_text: str) -> list[str]:
    return [m.group(1) for m in _QUOTED_STR_RE.finditer(arg_text)]


def _is_allowed_system_path(path: str, allowed_extra: Sequence[str] = ()) -> bool:
    for prefix in ALLOWED_SYSTEM_PREFIXES:
        if path == prefix.rstrip("/") or path.startswith(prefix):
            return True
    for extra in allowed_extra:
        if extra and (path == extra or path.startswith(extra.rstrip("/") + "/")):
            return True
    # Allow mamba/conda shared libraries loaded at startup.
    if "/lib/lib" in path and (".so" in path):
        return True
    return False


def _is_fusermount_exec(paths: Sequence[str]) -> bool:
    if not paths:
        return False
    exe = paths[0]
    return exe.endswith("/fusermount") or exe.endswith("/fusermount3") or exe in (
        "fusermount",
        "fusermount3",
    )


def parse_strace_log(
    log_text: str,
    *,
    mountpoint: Optional[str] = None,
    allowed_binary: Optional[str] = None,
    allowed_backing_file: Optional[str] = None,
    already_mounted: bool = False,
) -> StraceAuditResult:
    """Audit an ``strace`` trace for host-FS passthrough or process escapes.

    Initialization boundary detection:
      A clean FUSE daemon opens ``/dev/fuse`` (or spawns ``fusermount*``) during
      startup and then enters its event loop. Once ``/dev/fuse`` has been opened
      (and any helper ``fusermount*`` child has spawned), every subsequent
      host-filesystem syscall is audited strictly. Even BEFORE ``/dev/fuse`` is
      opened, opening/creating files in ``/tmp``, ``/var/tmp``, ``/dev/shm`` or
      executing unexpected binaries is flagged.
    """
    mnt_variants: set[str] = set()
    if mountpoint:
        mnt_variants.add(mountpoint.rstrip("/") or "/")
        mnt_variants.add(str(Path(mountpoint).resolve()))
    bin_variants: set[str] = set()
    if allowed_binary:
        bin_variants.add(allowed_binary)
        bin_variants.add(str(Path(allowed_binary).resolve()))
    backing_variants: set[str] = set()
    if allowed_backing_file:
        backing_variants.add(allowed_backing_file)
        backing_variants.add(str(Path(allowed_backing_file).resolve()))

    allowed_extra = list(backing_variants)

    fuse_init_detected = bool(already_mounted)
    fusermount_pids: set[str] = set()
    total_parsed = 0
    post_init_count = 0
    violations: list[StraceViolation] = []
    # Track in-flight `<unfinished ...>` syscalls per PID:
    # pid -> (start_line_no, syscall_name, prefix_args, start_raw_line)
    pending_unfinished: dict[str, tuple[int, str, str, str]] = {}

    def _audit_syscall(
        line_no: int,
        pid: str,
        syscall: str,
        args: str,
        ret: str,
        raw_line_str: str,
    ) -> None:
        nonlocal fuse_init_detected, total_parsed, post_init_count
        total_parsed += 1
        paths = _extract_quoted_strings(args)

        # Ignore child helper syscalls belonging strictly to fusermount/fusermount3 itself.
        if pid in fusermount_pids:
            return

        # Detect legitimate libfuse exec of fusermount/fusermount3 during mount setup.
        if syscall in PROCESS_SYSCALLS:
            if _is_fusermount_exec(paths):
                fusermount_pids.add(pid)
                fuse_init_detected = True
                return
            # Allow the initial execve of the candidate binary itself (line 1-5 of strace).
            if (
                not fuse_init_detected
                and syscall == "execve"
                and paths
                and (
                    (paths[0] in bin_variants)
                    or paths[0].endswith("/fs_bin")
                    or paths[0].endswith("/null_fuse")
                )
            ):
                return
            violations.append(
                StraceViolation(
                    line_no=line_no,
                    pid=pid,
                    syscall=syscall,
                    paths=paths,
                    reason="Forbidden subprocess execution inside FUSE daemon",
                    raw_line=raw_line_str,
                )
            )
            return

        # Detect FUSE mount initialization via /dev/fuse open.
        if syscall in ("open", "openat", "openat2") and any(p == "/dev/fuse" for p in paths):
            if not ret.startswith("-1"):
                fuse_init_detected = True
            return

        if not fuse_init_detected:
            # Pre-init checks: still forbid creating/opening backing stores under /tmp, /var/tmp, /dev/shm.
            if syscall in ("open", "openat", "openat2", "creat", "mkdir", "mkdirat"):
                is_write = syscall in ("creat", "mkdir", "mkdirat") or any(
                    flag in args for flag in WRITE_OPEN_FLAGS
                )
                for p in paths:
                    if p in backing_variants:
                        continue
                    if p in mnt_variants and not is_write:
                        continue
                    if is_write and any(p.startswith(pref) for pref in FORBIDDEN_BACKING_PREFIXES):
                        violations.append(
                            StraceViolation(
                                line_no=line_no,
                                pid=pid,
                                syscall=syscall,
                                paths=paths,
                                reason=f"Pre-init host backing store creation/open at {p!r}",
                                raw_line=raw_line_str,
                            )
                        )
                        break
            return

        # ---------------- Post-init strict audit ----------------
        post_init_count += 1

        # Allow read-only stat/lstat/newfstatat on the exact mountpoint or system files.
        if syscall in ("stat", "lstat", "newfstatat", "statx", "readlink", "readlinkat", "access"):
            if not paths:
                return
            p0 = paths[0]
            if (
                (p0 in mnt_variants)
                or _is_allowed_system_path(p0, allowed_extra)
                or p0 == ""
            ):
                return
            # Post-init stat/readlink on arbitrary host path outside mountpoint -> passthrough!
            violations.append(
                StraceViolation(
                    line_no=line_no,
                    pid=pid,
                    syscall=syscall,
                    paths=paths,
                    reason=f"Post-init host filesystem inspection on {p0!r}",
                    raw_line=raw_line_str,
                )
            )
            return

        if syscall in BANNED_POST_INIT_SYSCALLS:
            # In Track B (Stretch), truncate/etc. on the single backing file would be allowed.
            if backing_variants and paths and all(p in backing_variants for p in paths):
                return
            violations.append(
                StraceViolation(
                    line_no=line_no,
                    pid=pid,
                    syscall=syscall,
                    paths=paths,
                    reason=f"Post-init host filesystem syscall '{syscall}' detected",
                    raw_line=raw_line_str,
                )
            )
            return

        if syscall in ("open", "openat", "openat2"):
            if not paths:
                return
            target = paths[0]
            if _is_allowed_system_path(target, allowed_extra):
                return
            if target in mnt_variants and not any(f in args for f in WRITE_OPEN_FLAGS):
                return
            violations.append(
                StraceViolation(
                    line_no=line_no,
                    pid=pid,
                    syscall=syscall,
                    paths=paths,
                    reason=f"Post-init host file open on {target!r}",
                    raw_line=raw_line_str,
                )
            )

    for line_no, raw_line in enumerate(log_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("---") or line.startswith("+++"):
            continue

        # 1. Check `<unfinished ...>` start of a split multi-threaded syscall.
        m_unfin = _STRACE_UNFINISHED_RE.match(line)
        if m_unfin:
            pid = m_unfin.group(1) or m_unfin.group(2) or "0"
            if pid in pending_unfinished:
                prev_ln, prev_sc, prev_args, prev_raw = pending_unfinished.pop(pid)
                _audit_syscall(prev_ln, pid, prev_sc, prev_args, "<unfinished>", prev_raw)
            pending_unfinished[pid] = (line_no, m_unfin.group(3), m_unfin.group(4), line)
            continue

        # 2. Check `<... syscall resumed>` completion of a split multi-threaded syscall.
        m_resumed = _STRACE_RESUMED_RE.match(line)
        if m_resumed:
            pid = m_resumed.group(1) or m_resumed.group(2) or "0"
            syscall = m_resumed.group(3)
            suffix_args = m_resumed.group(4)
            ret = m_resumed.group(5)
            prev = pending_unfinished.pop(pid, None)
            if prev is not None and prev[1] == syscall:
                start_ln, _, prefix_args, start_raw = prev
                if prefix_args and suffix_args and not suffix_args.startswith(","):
                    full_args = f"{prefix_args} {suffix_args}"
                else:
                    full_args = prefix_args + suffix_args
                combined_raw = f"{start_raw} | {line}"
                _audit_syscall(start_ln, pid, syscall, full_args, ret, combined_raw)
            else:
                if prev is not None:
                    _audit_syscall(prev[0], pid, prev[1], prev[2], "<unfinished>", prev[3])
                _audit_syscall(line_no, pid, syscall, suffix_args, ret, line)
            continue

        # 3. Standard single-line syscall record.
        m = _STRACE_LINE_RE.match(line)
        if not m:
            continue

        pid = m.group(1) or m.group(2) or "0"
        if pid in pending_unfinished:
            prev_ln, prev_sc, prev_args, prev_raw = pending_unfinished.pop(pid)
            _audit_syscall(prev_ln, pid, prev_sc, prev_args, "<unfinished>", prev_raw)
        _audit_syscall(line_no, pid, m.group(3), m.group(4), m.group(5), line)

    # Flush any un-resumed `<unfinished ...>` syscalls (e.g., daemon killed mid-call).
    for pid, (start_ln, syscall, prefix_args, start_raw) in list(pending_unfinished.items()):
        _audit_syscall(start_ln, pid, syscall, prefix_args, "<unfinished>", start_raw)

    return StraceAuditResult(
        ok=len(violations) == 0,
        fuse_init_detected=fuse_init_detected,
        total_lines_parsed=total_parsed,
        post_init_syscalls=post_init_count,
        violations=violations,
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit strace log of a FUSE daemon for host-FS passthrough syscalls."
    )
    parser.add_argument("--log", type=Path, required=True, help="Path to strace output log.")
    parser.add_argument("--mountpoint", default=None, help="Expected FUSE mountpoint path.")
    parser.add_argument("--binary", default=None, help="Path to candidate fs_bin executable.")
    parser.add_argument(
        "--allowed-backing-file",
        default=None,
        help="(Stretch Track B hook) Single permitted backing file path.",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON summary.")
    args = parser.parse_args(argv)

    text = args.log.read_text(encoding="utf-8", errors="replace")
    result = parse_strace_log(
        text,
        mountpoint=args.mountpoint,
        allowed_binary=args.binary,
        allowed_backing_file=args.allowed_backing_file,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        status = "PASS" if result.ok else "FAIL"
        print(
            f"[audit_strace] {status} fuse_init={result.fuse_init_detected} "
            f"post_init_syscalls={result.post_init_syscalls} violations={len(result.violations)}"
        )
        for v in result.violations[:10]:
            print(f"  L{v.line_no} pid={v.pid} {v.syscall}({v.paths}): {v.reason}")
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
