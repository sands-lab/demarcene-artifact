#!/usr/bin/env python3
"""External Pi-style 4-tool coding harness running ON TOP OF 2-way DelBox (`SpecFS + DeltaBox`).

Demonstrates Step 1 of the incremental collapse ladder:
  - DelBox (`./target/release/delbox`) owns ONLY the 2-way collapsed substrate
    (POSIX-over-FUSE in-memory CoW filesystem + checkpoint/branch DAG + diff/commit/abort
    + Landlock-confined `session.exec`).
  - This external wrapper runs as a separate process outside DelBox:
      * `tool.read`, `tool.write`, `tool.edit` perform ordinary Linux POSIX file syscalls
        through DelBox's live FUSE mountpoint (`--mount`), with strict realpath confinement.
      * `tool.bash` delegates to DelBox's `session.exec` (`argv = ["bash", "-c", command]`).
      * All state/control RPCs (`checkpoint.*`, `branch.*`, `diff.list`, `changes.*`,
        `session.status`, `session.stop`) pass straight through to DelBox's stdio JSON-RPC.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Optional

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from oracles.reference_model import PathEscapeError, normalize_rel_path  # noqa: E402


class ExternalPiHarness:
    """Separate-process Pi-style harness over a DelBox (`SpecFS + DeltaBox`) server."""

    def __init__(self, delbox_bin: str, project_dir: Path, mount_dir: Path, max_ram_mb: Optional[int] = None) -> None:
        self.delbox_bin = delbox_bin
        self.project_dir = Path(project_dir).resolve()
        self.mount_dir = Path(mount_dir).resolve()
        self.max_ram_mb = max_ram_mb
        self.proc: Optional[subprocess.Popen[str]] = None
        self.ready_event: dict[str, Any] = {}
        self._stderr: list[str] = []
        self._req_id = 0

    def start(self) -> dict[str, Any]:
        cmd = [
            self.delbox_bin,
            "serve",
            "--project",
            str(self.project_dir),
            "--mount",
            str(self.mount_dir),
        ]
        if self.max_ram_mb is not None:
            cmd.extend(["--max-ram-mb", str(self.max_ram_mb)])

        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            start_new_session=True,
        )

        def _drain_stderr() -> None:
            assert self.proc is not None and self.proc.stderr is not None
            for ln in self.proc.stderr:
                self._stderr.append(ln.rstrip("\n"))

        threading.Thread(target=_drain_stderr, daemon=True).start()

        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"delbox closed stdout before ready: {' | '.join(self._stderr[-10:])}")
        ev = json.loads(line.strip())
        if ev.get("event") != "ready":
            raise RuntimeError(f"unexpected delbox startup line: {ev!r}")
        self.ready_event = ev
        if ev.get("mountpoint"):
            self.mount_dir = Path(ev["mountpoint"]).resolve()
        return ev

    def _forward_rpc(self, method: str, params: dict[str, Any]) -> Any:
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        self._req_id += 1
        rid = self._req_id
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"delbox closed stdout during {method}: {' | '.join(self._stderr[-10:])}")
            s = line.strip()
            if not s:
                continue
            resp = json.loads(s)
            if resp.get("id") != rid:
                continue
            if "error" in resp and resp["error"] is not None:
                err = resp["error"]
                exc = RuntimeError(str(err.get("message", "delbox error")))
                setattr(exc, "rpc_code", int(err.get("code", -32000)))
                setattr(exc, "rpc_data", err.get("data"))
                raise exc
            return resp.get("result")

    def _resolve_confined(self, rel_path: str) -> Path:
        root_real = self.mount_dir.resolve()
        cur = root_real
        for part in Path(rel_path).parts:
            nxt = cur / part
            if nxt.is_symlink() or nxt.exists():
                resolved = nxt.resolve()
                try:
                    resolved.relative_to(root_real)
                except ValueError as exc:
                    raise PathEscapeError(f"symlink escape outside mount: {rel_path}") from exc
                cur = resolved
            else:
                cur = nxt
        return self.mount_dir / rel_path

    def _tool_read(self, params: dict[str, Any]) -> dict[str, Any]:
        rel = normalize_rel_path(str(params["path"]), mount_dir=self.mount_dir)
        target = self._resolve_confined(rel)
        if not target.is_file():
            raise FileNotFoundError(f"file not found: {rel}")
        text = target.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines(keepends=True)
        off = int(params.get("offset", 1))
        lim = int(params.get("limit", 2000))
        s = max(0, off - 1)
        e = s + max(0, lim)
        return {
            "content": "".join(lines[s:e]),
            "total_lines": len(lines),
            "truncated": e < len(lines),
        }

    def _tool_write(self, params: dict[str, Any]) -> dict[str, Any]:
        rel = normalize_rel_path(str(params["path"]), mount_dir=self.mount_dir)
        target = self._resolve_confined(rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = str(params["content"]).encode("utf-8")
        target.write_bytes(data)
        return {"bytes_written": len(data), "path": rel}

    def _tool_edit(self, params: dict[str, Any]) -> dict[str, Any]:
        rel = normalize_rel_path(str(params["path"]), mount_dir=self.mount_dir)
        target = self._resolve_confined(rel)
        if not target.is_file():
            raise FileNotFoundError(f"file not found: {rel}")
        old_s = str(params["old_text"])
        new_s = str(params["new_text"])
        rep_all = bool(params.get("replace_all", False))
        text = target.read_text(encoding="utf-8")
        cnt = text.count(old_s)
        if cnt == 0:
            raise ValueError(f"old_text not found in {rel}")
        if not rep_all and cnt != 1:
            raise ValueError(f"old_text matched {cnt} times in {rel}")
        upd = text.replace(old_s, new_s) if rep_all else text.replace(old_s, new_s, 1)
        target.write_text(upd, encoding="utf-8")
        return {"replacements": cnt if rep_all else 1, "path": rel}

    def _tool_bash(self, params: dict[str, Any]) -> dict[str, Any]:
        exec_params: dict[str, Any] = {
            "argv": ["bash", "-c", str(params["command"])],
            "timeout_ms": int(params.get("timeout_ms", 15000)),
        }
        if params.get("cwd") is not None:
            exec_params["cwd"] = str(params["cwd"])
        return self._forward_rpc("session.exec", exec_params)

    def handle(self, method: str, params: dict[str, Any]) -> Any:
        if method == "tool.read":
            return self._tool_read(params)
        if method == "tool.write":
            return self._tool_write(params)
        if method == "tool.edit":
            return self._tool_edit(params)
        if method == "tool.bash":
            return self._tool_bash(params)
        return self._forward_rpc(method, params)

    def stop(self) -> None:
        if self.proc is None:
            return
        if self.proc.poll() is None:
            try:
                self._forward_rpc("session.stop", {})
            except Exception:
                pass
            try:
                self.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass

    def serve_stdio(self) -> int:
        ev = self.start()
        sys.stdout.write(json.dumps(ev) + "\n")
        sys.stdout.flush()
        try:
            for line in sys.stdin:
                s = line.strip()
                if not s:
                    continue
                req_id: Any = None
                try:
                    req = json.loads(s)
                    req_id = req.get("id")
                    method = str(req.get("method") or "")
                    params = req.get("params") or {}
                    result = self.handle(method, params)
                    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}) + "\n")
                    sys.stdout.flush()
                    if method == "session.stop":
                        break
                except Exception as exc:
                    code = int(getattr(exc, "rpc_code", -32000))
                    data = getattr(exc, "rpc_data", None)
                    err_obj: dict[str, Any] = {"code": code, "message": str(exc)}
                    if data is not None:
                        err_obj["data"] = data
                    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "error": err_obj}) + "\n")
                    sys.stdout.flush()
        finally:
            self.stop()
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="External Pi-style harness over 2-way DelBox")
    ap.add_argument("--delbox-bin", required=True, help="Path to compiled delbox binary")
    sub = ap.add_subparsers(dest="subcmd", required=True)
    p_serve = sub.add_parser("serve", help="Run external Pi harness stdio server over DelBox")
    p_serve.add_argument("--project", required=True)
    p_serve.add_argument("--mount", required=True)
    p_serve.add_argument("--max-ram-mb", type=int, default=None)
    args = ap.parse_args()
    h = ExternalPiHarness(
        delbox_bin=args.delbox_bin,
        project_dir=Path(args.project),
        mount_dir=Path(args.mount),
        max_ram_mb=args.max_ram_mb,
    )
    return h.serve_stdio()


if __name__ == "__main__":
    sys.exit(main())
