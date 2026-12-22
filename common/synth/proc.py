"""Process-group-safe subprocess execution with hard timeouts and output capping.

Every command runs in its own POSIX session/process group (``start_new_session=True``).
On timeout, interruption, or exit cleanup, the entire process group receives ``SIGTERM``
followed by ``SIGKILL`` so no stray FUSE daemons, Maelstrom nodes, or Z3/Verus solvers
ever leak across synthesis iterations.
"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Mapping, Optional, Sequence, Union


@dataclass
class SubprocessResult:
    """Structured result from ``run_subprocess``."""

    cmd: Union[list[str], str]
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_sec: float
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    killed_pgid: Optional[int] = None


def _drain_stream(
    stream: Optional[IO[bytes]],
    limit_bytes: int,
    bucket: list[bytes],
    truncated_flag: list[bool],
) -> None:
    """Read stream until EOF while capping memory usage at ``limit_bytes``."""
    if stream is None:
        return
    collected = 0
    try:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            if collected < limit_bytes:
                remaining = limit_bytes - collected
                if len(chunk) <= remaining:
                    bucket.append(chunk)
                    collected += len(chunk)
                else:
                    bucket.append(chunk[:remaining])
                    collected += remaining
                    truncated_flag[0] = True
            else:
                truncated_flag[0] = True
    except OSError:
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass


def terminate_process_group(pgid: int, grace_sec: float = 2.0) -> bool:
    """Send SIGTERM then SIGKILL to POSIX process group ``pgid``.

    Returns True if any process in the group was signalled, False if already gone.
    """
    if pgid <= 0:
        return False
    signalled = False
    try:
        os.killpg(pgid, signal.SIGTERM)
        signalled = True
    except ProcessLookupError:
        return False
    except PermissionError:
        return False

    deadline = time.monotonic() + max(0.0, grace_sec)
    while time.monotonic() < deadline:
        try:
            # Signal 0 checks whether any process remains in the process group.
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return signalled
        except PermissionError:
            break
        time.sleep(0.05)

    try:
        os.killpg(pgid, signal.SIGKILL)
        signalled = True
    except (ProcessLookupError, PermissionError):
        pass
    return signalled


def run_subprocess(
    cmd: Union[Sequence[str], str],
    *,
    cwd: Optional[Union[str, Path]] = None,
    env: Optional[Mapping[str, str]] = None,
    stdin_text: Optional[str] = None,
    timeout_sec: Optional[float] = 120.0,
    max_output_bytes: int = 2 * 1024 * 1024,
    grace_sec: float = 2.0,
    shell: bool = False,
    kill_group_on_exit: bool = True,
) -> SubprocessResult:
    """Run a subprocess in an isolated process group with bounded output and clean teardown."""
    cmd_arg: Union[list[str], str] = cmd if isinstance(cmd, str) else list(cmd)
    run_env = dict(os.environ)
    if env:
        run_env.update(env)

    start = time.monotonic()
    proc = subprocess.Popen(
        cmd_arg,
        cwd=str(cwd) if cwd is not None else None,
        env=run_env,
        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=shell,
        start_new_session=True,
    )
    pgid = proc.pid

    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    stdout_trunc = [False]
    stderr_trunc = [False]

    t_out = threading.Thread(
        target=_drain_stream,
        args=(proc.stdout, max_output_bytes, stdout_chunks, stdout_trunc),
        daemon=True,
    )
    t_err = threading.Thread(
        target=_drain_stream,
        args=(proc.stderr, max_output_bytes, stderr_chunks, stderr_trunc),
        daemon=True,
    )
    t_out.start()
    t_err.start()

    timed_out = False
    killed_pgid: Optional[int] = None

    try:
        if stdin_text is not None and proc.stdin is not None:
            try:
                proc.stdin.write(stdin_text.encode("utf-8"))
                proc.stdin.flush()
            except BrokenPipeError:
                pass
            finally:
                try:
                    proc.stdin.close()
                except OSError:
                    pass

        try:
            proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            timed_out = True
            if terminate_process_group(pgid, grace_sec=grace_sec):
                killed_pgid = pgid
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except OSError:
                    pass
                proc.wait()
    except BaseException:
        terminate_process_group(pgid, grace_sec=0.5)
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass
        raise
    finally:
        if kill_group_on_exit:
            if terminate_process_group(pgid, grace_sec=0.2) and killed_pgid is None:
                killed_pgid = pgid
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)

    duration = time.monotonic() - start
    returncode = proc.returncode if proc.returncode is not None else -9
    stdout_str = b"".join(stdout_chunks).decode("utf-8", errors="replace")
    stderr_str = b"".join(stderr_chunks).decode("utf-8", errors="replace")

    return SubprocessResult(
        cmd=cmd_arg,
        returncode=returncode,
        stdout=stdout_str,
        stderr=stderr_str,
        timed_out=timed_out,
        duration_sec=duration,
        stdout_truncated=stdout_trunc[0],
        stderr_truncated=stderr_trunc[0],
        killed_pgid=killed_pgid,
    )


def wrap_srun(cmd: Sequence[str], srun_jobid: Optional[str]) -> list[str]:
    """Optionally wrap a command in ``srun --jobid=<id>`` for Branch-B egress setups."""
    if not srun_jobid:
        return list(cmd)
    return ["srun", f"--jobid={srun_jobid}", "--ntasks=1", *cmd]
