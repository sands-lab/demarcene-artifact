#!/usr/bin/env python3
"""OmegaBox JSON-RPC 2.0 adapter on top of stock ``deltabox serve`` (deltabox-lite).

Implements the exact ``deltabox-lite`` JSON-RPC v0.1 protocol (``docs/protocol.md``):
  - ``session.start`` (``fs_mode="cbcow-private"``)
  - ``session.status``, ``session.exec``, ``checkpoint.create``,
    ``diff.list``, ``changes.commit``, ``changes.abort``, ``session.stop``

Supports TWO branching/MCTS emulation modes on top of deltabox-lite's linear session model:
  1. ``--mode abort-replay``:
     Maintains ONE ``deltabox serve`` session in ``cbcow-private`` mode, tracks a DAG of
     file-operation deltas per checkpoint/branch, and implements ``branch.switch`` /
     ``checkpoint.restore`` by calling ``changes.abort`` (reverting to ``c0``) and replaying
     the target node's recorded op-log inside the sandbox.
  2. ``--mode session-per-branch``:
     Spawns an independent ``deltabox serve`` session (``cbcow-private``) for each branch,
     materializing the parent state on ``branch.create`` and switching the active session
     handle on ``branch.switch`` (highlighting per-branch FUSE/helper scaling overhead vs.
     OmegaBox's collapsed in-memory DAG).

CLI:
    python3 baseline/deltabox_wrapper.py serve \
        --project <abs_host_dir> --mount <abs_empty_mount_dir> \
        [--mode abort-replay|session-per-branch] \
        [--deltabox-bin deltabox] [--fs-mode cbcow-private] [--max-ram-mb <N>]
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from oracles.reference_model import PathEscapeError, normalize_rel_path  # noqa: E402


class DeltaBoxRPCError(RuntimeError):
    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.rpc_code = code
        self.rpc_data = data


class DeltaBoxSessionClient:
    """Thin stdio JSON-RPC v0.1 client for a single ``deltabox serve`` process."""

    def __init__(
        self,
        deltabox_bin: str,
        project_dir: Path,
        *,
        fs_mode: str = "cbcow-private",
        durability: str = "fast",
    ) -> None:
        self.deltabox_bin = deltabox_bin
        self.project_dir = Path(project_dir).resolve()
        self.fs_mode = fs_mode
        self.durability = durability
        self.proc: Optional[subprocess.Popen[str]] = None
        self.session_id: Optional[str] = None
        self.mountpoint: Optional[Path] = None
        self.session_info: dict[str, Any] = {}
        self._req_id = 0
        self._stderr: list[str] = []

    def _drain_stderr(self, pipe: Any) -> None:
        try:
            for ln in pipe:
                if len(self._stderr) < 200:
                    self._stderr.append(ln.rstrip("\n"))
        except Exception:
            pass

    def start(self) -> dict[str, Any]:
        self.proc = subprocess.Popen(
            [self.deltabox_bin, "serve"],
            cwd=str(self.project_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        assert self.proc.stderr is not None
        threading.Thread(target=self._drain_stderr, args=(self.proc.stderr,), daemon=True).start()

        info = self.rpc(
            "session.start",
            {
                "project": str(self.project_dir),
                "policy": None,
                "fs_mode": self.fs_mode,
                "require_fs_mode": False,
                "durability": self.durability,
            },
        )
        self.session_info = info
        self.session_id = str(info["session_id"])
        mp = info.get("mountpoint")
        self.mountpoint = Path(mp).resolve() if mp else self.project_dir
        return info

    def rpc(self, method: str, params: dict[str, Any]) -> Any:
        if self.proc is None or self.proc.stdin is None or self.proc.stdout is None:
            raise RuntimeError("deltabox serve process is not running")
        self._req_id += 1
        rid = self._req_id
        self.proc.stdin.write(json.dumps({"id": rid, "method": method, "params": params}) + "\n")
        self.proc.stdin.flush()

        while True:
            line = self.proc.stdout.readline()
            if not line:
                tail = "\n".join(self._stderr[-20:])
                raise RuntimeError(f"deltabox serve closed stdout during {method}: {tail}")
            s = line.strip()
            if not s:
                continue
            resp = json.loads(s)
            if resp.get("id") != rid:
                continue
            if "error" in resp and resp["error"] is not None:
                err = resp["error"]
                raise DeltaBoxRPCError(
                    int(err.get("code", -32000)),
                    str(err.get("message", "deltabox error")),
                    err.get("data"),
                )
            return resp.get("result")

    def exec_cmd(
        self,
        argv: list[str],
        *,
        cwd: Optional[str] = None,
        label: Optional[str] = None,
    ) -> dict[str, Any]:
        assert self.session_id is not None
        params: dict[str, Any] = {
            "session_id": self.session_id,
            "argv": argv,
            "execution_profile": "workspace-write",
        }
        if cwd is not None:
            params["cwd"] = cwd
        if label is not None:
            params["label"] = label
        return self.rpc("session.exec", params)

    def checkpoint_create(self, label: Optional[str] = None) -> str:
        assert self.session_id is not None
        params: dict[str, Any] = {"session_id": self.session_id}
        if label is not None:
            params["label"] = label
        res = self.rpc("checkpoint.create", params)
        return str(res.get("id") or res.get("checkpoint_id") or "")

    def diff_list(self) -> dict[str, list[str]]:
        assert self.session_id is not None
        res = self.rpc("diff.list", {"session_id": self.session_id})
        added: list[str] = []
        modified: list[str] = []
        deleted: list[str] = []
        mp = self.mountpoint
        for ch in res.get("changes") or []:
            p = str(ch["path"]).lstrip("/")
            if not p or p == ".deltabox" or p.startswith(".deltabox/"):
                continue
            k = str(ch.get("kind", ""))
            # Filter directory entries so diff.list matches OmegaBox's leaf-file contract
            if ch.get("entry_kind") == "directory" or ch.get("is_dir"):
                continue
            if k in ("added", "modified") and mp is not None:
                cand = mp / p
                if not cand.is_symlink() and cand.is_dir():
                    continue
            elif k == "deleted":
                cand = self.project_dir / p
                if not cand.is_symlink() and cand.is_dir():
                    continue
            if k == "added":
                added.append(p)
            elif k == "modified":
                modified.append(p)
            elif k == "deleted":
                deleted.append(p)
        return {"added": sorted(added), "modified": sorted(modified), "deleted": sorted(deleted)}

    def commit(self) -> dict[str, Any]:
        assert self.session_id is not None
        return self.rpc("changes.commit", {"session_id": self.session_id})

    def abort(self, checkpoint: Optional[str] = None) -> dict[str, Any]:
        assert self.session_id is not None
        params: dict[str, Any] = {"session_id": self.session_id}
        if checkpoint is not None:
            params["checkpoint"] = checkpoint
        return self.rpc("changes.abort", params)

    def stop(self) -> None:
        if self.proc is None:
            return
        if self.session_id is not None and self.proc.poll() is None:
            try:
                self.rpc("session.stop", {"session_id": self.session_id})
            except Exception:
                pass
        if self.proc.poll() is None:
            try:
                self.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    self.proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass


@dataclass
class RecordedOp:
    """Single replayable operation recorded for abort-replay & branch cloning."""

    kind: str  # "write" | "edit" | "bash"
    payload: dict[str, Any] = field(default_factory=dict)


class DeltaBoxOmegaWrapper:
    """Adapter exposing OmegaBox JSON-RPC 2.0 on top of stock ``deltabox serve``."""

    def __init__(
        self,
        project_dir: Path,
        mount_dir: Path,
        *,
        mode: str = "abort-replay",
        deltabox_bin: str = "deltabox",
        fs_mode: str = "cbcow-private",
        session_factory: Optional[Any] = None,
    ) -> None:
        if mode not in ("abort-replay", "session-per-branch"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'abort-replay' or 'session-per-branch'")
        self.project_dir = Path(project_dir).resolve()
        self.mount_dir = Path(mount_dir).resolve()
        self.mode = mode
        self.deltabox_bin = deltabox_bin
        self.fs_mode = fs_mode
        self._session_factory = session_factory or (
            lambda: DeltaBoxSessionClient(self.deltabox_bin, self.project_dir, fs_mode=self.fs_mode)
        )

        # Checkpoint DAG storing exact replayable op sequences from base_ckpt
        self.base_ckpt = "c0"
        self.active_branch = "main"
        self._ckpt_seq = 0
        self.ckpt_parents: dict[str, Optional[str]] = {"c0": None}
        self.ckpt_ops: dict[str, list[RecordedOp]] = {"c0": []}

        # Branch state
        self.branch_heads: dict[str, str] = {"main": "c0"}
        self.branch_ops: dict[str, list[RecordedOp]] = {"main": []}
        self.sessions: dict[str, DeltaBoxSessionClient] = {}

        # Launch initial session for `main`
        root_sess = self._session_factory()
        root_sess.start()
        self.sessions["main"] = root_sess
        # Track native linear deltabox checkpoints per live session: branch -> [(logical_cid, native_id)]
        self.native_ckpts: dict[str, list[tuple[str, str]]] = {"main": []}

    def _active_session(self) -> DeltaBoxSessionClient:
        if self.mode == "abort-replay":
            return self.sessions["main"]
        return self.sessions[self.active_branch]

    def _session_key(self, branch: Optional[str] = None) -> str:
        if self.mode == "abort-replay":
            return "main"
        return branch or self.active_branch

    def active_mountpoint(self) -> Path:
        sess = self._active_session()
        return sess.mountpoint or self.mount_dir

    def _replay_ops_into(self, sess: DeltaBoxSessionClient, ops: list[RecordedOp]) -> None:
        for op in ops:
            if op.kind == "write":
                self._exec_write(sess, op.payload["path"], op.payload["content"])
            elif op.kind == "edit":
                self._exec_edit(
                    sess,
                    op.payload["path"],
                    op.payload["old_text"],
                    op.payload["new_text"],
                    bool(op.payload.get("replace_all", False)),
                )
            elif op.kind == "bash":
                sess.exec_cmd(
                    ["bash", "-c", op.payload["command"]],
                    cwd=op.payload.get("cwd"),
                    label="tool.bash",
                )

    def _resolve_confined(self, mp: Path, rel_path: str) -> Path:
        root_real = mp.resolve()
        target = mp / rel_path
        # Check every existing ancestor and target itself against symlink escapes outside mountpoint
        cur = root_real
        parts = Path(rel_path).parts
        for idx, part in enumerate(parts):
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
        return target

    def _exec_write(self, sess: DeltaBoxSessionClient, rel_path: str, content: str) -> dict[str, Any]:
        # Steelman: write directly through deltabox-lite's live FUSE3 mountpoint (no python3 subprocess)
        mp = sess.mountpoint or self.mount_dir
        target = self._resolve_confined(mp, rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = content.encode("utf-8")
        target.write_bytes(data)
        return {"bytes_written": len(data), "path": rel_path}

    def _exec_read(self, sess: DeltaBoxSessionClient, rel_path: str, offset: int, limit: int) -> dict[str, Any]:
        mp = sess.mountpoint or self.mount_dir
        target = self._resolve_confined(mp, rel_path)
        if not target.is_file():
            raise FileNotFoundError(f"file not found: {rel_path}")
        text = target.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines(keepends=True)
        s = max(0, offset - 1)
        e = s + max(0, limit)
        return {
            "content": "".join(lines[s:e]),
            "total_lines": len(lines),
            "truncated": e < len(lines),
        }

    def _exec_edit(
        self,
        sess: DeltaBoxSessionClient,
        rel_path: str,
        old_text: str,
        new_text: str,
        replace_all: bool,
    ) -> dict[str, Any]:
        mp = sess.mountpoint or self.mount_dir
        target = self._resolve_confined(mp, rel_path)
        if not target.is_file():
            raise FileNotFoundError(f"file not found: {rel_path}")
        text = target.read_text(encoding="utf-8")
        cnt = text.count(old_text)
        if cnt == 0:
            raise ValueError(f"old_text not found in {rel_path}")
        if not replace_all and cnt != 1:
            raise ValueError(f"old_text matched {cnt} times in {rel_path}")
        upd = text.replace(old_text, new_text) if replace_all else text.replace(old_text, new_text, 1)
        target.write_text(upd, encoding="utf-8")
        return {"replacements": cnt if replace_all else 1, "path": rel_path}

    def _switch_abort_replay_to(self, ops: list[RecordedOp]) -> None:
        sess = self.sessions["main"]
        sess.abort()
        self.native_ckpts["main"] = []
        self._replay_ops_into(sess, ops)

    def handle(self, method: str, params: dict[str, Any]) -> Any:
        if method == "session.status":
            diff = self._active_session().diff_list()
            dirty = bool(diff["added"] or diff["modified"] or diff["deleted"])
            return {
                "mountpoint": str(self.active_mountpoint()),
                "project": str(self.project_dir),
                "active_branch": self.active_branch,
                "head_ckpt": self.branch_heads[self.active_branch],
                "branches": sorted(self.branch_ops.keys()),
                "checkpoints": list(self.ckpt_parents.keys()),
                "dirty": dirty,
                "ram_bytes": 0,
                "wrapper_mode": self.mode,
                "active_deltabox_sessions": len(self.sessions),
            }

        if method == "checkpoint.create":
            req_name = params.get("name") or params.get("ckpt_id")
            if req_name is not None:
                cid = str(req_name)
                if cid in self.ckpt_parents:
                    raise ValueError(f"checkpoint already exists: {cid}")
            else:
                while True:
                    self._ckpt_seq += 1
                    cand = f"c{self._ckpt_seq}"
                    if cand not in self.ckpt_parents:
                        cid = cand
                        break
            parent = self.branch_heads[self.active_branch]
            self.ckpt_parents[cid] = parent
            self.ckpt_ops[cid] = list(self.branch_ops[self.active_branch])
            self.branch_heads[self.active_branch] = cid
            # Steelman: create a real native deltabox-lite checkpoint on the active session
            skey = self._session_key()
            native_id = self._active_session().checkpoint_create(label=cid)
            if native_id:
                self.native_ckpts.setdefault(skey, []).append((cid, native_id))
            return {"ckpt_id": cid, "parent_ckpt": parent, "branch": self.active_branch}

        if method == "branch.create":
            name = str(params["name"])
            if name in self.branch_ops:
                raise ValueError(f"branch already exists: {name}")
            from_ckpt = params.get("from_ckpt")
            from_branch = params.get("from_branch")
            if from_ckpt is not None:
                if from_ckpt not in self.ckpt_ops:
                    raise ValueError(f"unknown checkpoint: {from_ckpt}")
                ops = list(self.ckpt_ops[str(from_ckpt)])
                base_ckpt = str(from_ckpt)
            elif from_branch is not None:
                if from_branch not in self.branch_ops:
                    raise ValueError(f"unknown branch: {from_branch}")
                ops = list(self.branch_ops[str(from_branch)])
                base_ckpt = self.branch_heads[str(from_branch)]
            else:
                ops = list(self.branch_ops[self.active_branch])
                base_ckpt = self.branch_heads[self.active_branch]

            self.branch_ops[name] = ops
            self.branch_heads[name] = base_ckpt
            if self.mode == "session-per-branch":
                sess = self._session_factory()
                sess.start()
                self._replay_ops_into(sess, ops)
                self.sessions[name] = sess
                self.native_ckpts[name] = []
                if base_ckpt != self.base_ckpt:
                    nid = sess.checkpoint_create(label=base_ckpt)
                    if nid:
                        self.native_ckpts[name].append((base_ckpt, nid))
            return {"branch": name, "base_ckpt": base_ckpt}

        if method == "branch.switch":
            name = str(params["name"])
            if name not in self.branch_ops:
                raise ValueError(f"unknown branch: {name}")
            if name != self.active_branch:
                self.active_branch = name
                if self.mode == "abort-replay":
                    self._switch_abort_replay_to(self.branch_ops[name])
            return {"active_branch": self.active_branch, "head_ckpt": self.branch_heads[self.active_branch]}

        if method == "checkpoint.restore":
            cid = str(params["ckpt_id"])
            if cid not in self.ckpt_ops:
                raise ValueError(f"unknown checkpoint: {cid}")
            branch = str(params.get("branch") or self.active_branch)
            if branch not in self.branch_ops:
                raise ValueError(f"unknown branch: {branch}")
            ops = list(self.ckpt_ops[cid])
            self.branch_ops[branch] = ops
            self.branch_heads[branch] = cid
            skey = self._session_key(branch)
            stack = self.native_ckpts.get(skey, [])
            # Steelman: if cid is on this session's native linear stack (or is base_ckpt),
            # use deltabox-lite's native O(delta) changes.abort(checkpoint=...) without replay!
            if self.mode == "session-per-branch" or branch == self.active_branch:
                sess = self.sessions[skey]
                if cid == self.base_ckpt:
                    sess.abort()
                    self.native_ckpts[skey] = []
                else:
                    match_idx = next((i for i, (lc, _) in enumerate(stack) if lc == cid), None)
                    if match_idx is not None:
                        _, native_id = stack[match_idx]
                        sess.abort(checkpoint=native_id)
                        self.native_ckpts[skey] = stack[: match_idx + 1]
                    else:
                        sess.abort()
                        self.native_ckpts[skey] = []
                        self._replay_ops_into(sess, ops)
                        nid = sess.checkpoint_create(label=cid)
                        if nid:
                            self.native_ckpts[skey].append((cid, nid))
            return {"branch": branch, "ckpt_id": cid}

        if method == "diff.list":
            branch = str(params.get("branch") or self.active_branch)
            if branch not in self.branch_ops:
                raise ValueError(f"unknown branch: {branch}")
            if self.mode == "session-per-branch":
                return self.sessions[branch].diff_list()
            if branch != self.active_branch:
                self._switch_abort_replay_to(self.branch_ops[branch])
                diff = self.sessions["main"].diff_list()
                self._switch_abort_replay_to(self.branch_ops[self.active_branch])
                return diff
            return self.sessions["main"].diff_list()

        if method == "changes.commit":
            branch = str(params.get("branch") or self.active_branch)
            if branch not in self.branch_ops:
                raise ValueError(f"unknown branch: {branch}")
            if self.mode == "abort-replay":
                if branch != self.active_branch:
                    self._switch_abort_replay_to(self.branch_ops[branch])
                sess = self.sessions["main"]
            else:
                sess = self.sessions[branch]
            diff = sess.diff_list()
            sess.commit()
            for sk in list(self.native_ckpts.keys()):
                self.native_ckpts[sk] = []
            self._ckpt_seq += 1
            new_root = f"c_commit_{self._ckpt_seq}"
            self.ckpt_parents[new_root] = self.base_ckpt
            self.ckpt_ops[new_root] = []
            self.base_ckpt = new_root
            self.branch_ops[branch] = []
            self.branch_heads[branch] = new_root
            return {
                "committed": True,
                "added": diff["added"],
                "modified": diff["modified"],
                "deleted": diff["deleted"],
                "new_root_ckpt": new_root,
            }

        if method == "changes.abort":
            reset_all = bool(params.get("reset_all", False))
            branch = params.get("branch")
            reclaimed: list[str] = []
            if reset_all or branch is None:
                for b in sorted(list(self.branch_ops.keys())):
                    if b != "main":
                        del self.branch_ops[b]
                        self.branch_heads.pop(b, None)
                        sess = self.sessions.pop(b, None)
                        if sess is not None:
                            sess.stop()
                        reclaimed.append(b)
                self.branch_ops["main"] = []
                self.branch_heads["main"] = self.base_ckpt
                self.active_branch = "main"
                self.sessions["main"].abort()
            else:
                bname = str(branch)
                if bname not in self.branch_ops:
                    raise ValueError(f"unknown branch: {bname}")
                if bname == "main":
                    self.branch_ops["main"] = []
                    self.branch_heads["main"] = self.base_ckpt
                    if self.mode == "session-per-branch" or self.active_branch == "main":
                        self.sessions["main"].abort()
                else:
                    was_active = self.active_branch == bname
                    del self.branch_ops[bname]
                    self.branch_heads.pop(bname, None)
                    sess = self.sessions.pop(bname, None)
                    if sess is not None:
                        sess.stop()
                    reclaimed.append(bname)
                    if was_active:
                        self.active_branch = "main"
                        if self.mode == "abort-replay":
                            self._switch_abort_replay_to(self.branch_ops["main"])
            return {"aborted": True, "reclaimed_branches": reclaimed}

        if method == "tool.read":
            rel = normalize_rel_path(str(params["path"]), mount_dir=self.active_mountpoint())
            return self._exec_read(
                self._active_session(),
                rel,
                int(params.get("offset", 1)),
                int(params.get("limit", 2000)),
            )

        if method == "tool.write":
            rel = normalize_rel_path(str(params["path"]), mount_dir=self.active_mountpoint())
            content = str(params["content"])
            res = self._exec_write(self._active_session(), rel, content)
            self.branch_ops[self.active_branch].append(
                RecordedOp("write", {"path": rel, "content": content})
            )
            return res

        if method == "tool.edit":
            rel = normalize_rel_path(str(params["path"]), mount_dir=self.active_mountpoint())
            old_text = str(params["old_text"])
            new_text = str(params["new_text"])
            replace_all = bool(params.get("replace_all", False))
            res = self._exec_edit(self._active_session(), rel, old_text, new_text, replace_all)
            self.branch_ops[self.active_branch].append(
                RecordedOp(
                    "edit",
                    {
                        "path": rel,
                        "old_text": old_text,
                        "new_text": new_text,
                        "replace_all": replace_all,
                    },
                )
            )
            return res

        if method == "tool.bash":
            command = str(params["command"])
            cwd = params.get("cwd")
            if cwd is not None:
                cwd = normalize_rel_path(str(cwd), mount_dir=self.active_mountpoint())
            res = self._active_session().exec_cmd(["bash", "-c", command], cwd=cwd, label="tool.bash")
            self.branch_ops[self.active_branch].append(
                RecordedOp("bash", {"command": command, "cwd": cwd})
            )
            return {
                "exit_code": int(res.get("exit_code", -1)),
                "stdout": str(res.get("stdout", "")),
                "stderr": str(res.get("stderr", "")),
                "timed_out": False,
            }

        if method == "session.stop":
            return {"stopped": True}

        raise ValueError(f"unknown method: {method}")

    def stop_all(self) -> None:
        for sess in list(self.sessions.values()):
            try:
                sess.stop()
            except Exception:
                pass
        self.sessions.clear()

    def serve_stdio(self) -> int:
        ready = {
            "event": "ready",
            "mountpoint": str(self.active_mountpoint()),
            "root_branch": "main",
            "root_ckpt": "c0",
            "wrapper_mode": self.mode,
        }
        sys.stdout.write(json.dumps(ready) + "\n")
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
            self.stop_all()
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="OmegaBox JSON-RPC wrapper over stock deltabox-lite")
    ap.add_argument("--mode", choices=("abort-replay", "session-per-branch"), default=os.environ.get("DELTABOX_MODE", "abort-replay"))
    ap.add_argument("--deltabox-bin", default=os.environ.get("DELTABOX_BIN", "deltabox"))
    ap.add_argument("--fs-mode", default=os.environ.get("DELTABOX_FS_MODE", "cbcow-private"), choices=("cbcow-private", "cbcow-through", "copy-private"))
    sub = ap.add_subparsers(dest="subcmd", required=True)
    p_serve = sub.add_parser("serve", help="Run OmegaBox JSON-RPC stdio server backed by deltabox serve")
    p_serve.add_argument("--project", required=True, help="Absolute host project directory")
    p_serve.add_argument("--mount", required=True, help="Absolute empty mount directory")
    p_serve.add_argument(
        "--mode",
        dest="serve_mode",
        choices=("abort-replay", "session-per-branch"),
        default=None,
        help="Branching emulation mode on top of deltabox-lite linear sessions",
    )
    p_serve.add_argument(
        "--deltabox-bin",
        dest="serve_deltabox_bin",
        default=None,
        help="Path to stock deltabox binary",
    )
    p_serve.add_argument(
        "--fs-mode",
        dest="serve_fs_mode",
        default=None,
        choices=("cbcow-private", "cbcow-through", "copy-private"),
        help="deltabox-lite filesystem mode (default: cbcow-private)",
    )
    p_serve.add_argument("--max-ram-mb", type=int, default=None, help="Ignored by deltabox-lite; accepted for CLI parity")
    args = ap.parse_args()
    mode = args.serve_mode or args.mode
    deltabox_bin = args.serve_deltabox_bin or args.deltabox_bin
    fs_mode = args.serve_fs_mode or args.fs_mode

    if not shutil.which(deltabox_bin) and not Path(deltabox_bin).is_file():
        sys.stderr.write(
            f"ERROR: deltabox binary not found ({deltabox_bin!r}). "
            "Install deltabox-lite or pass --deltabox-bin /path/to/deltabox.\n"
        )
        return 2

    wrapper = DeltaBoxOmegaWrapper(
        project_dir=Path(args.project),
        mount_dir=Path(args.mount),
        mode=mode,
        deltabox_bin=deltabox_bin,
        fs_mode=fs_mode,
    )
    return wrapper.serve_stdio()


if __name__ == "__main__":
    sys.exit(main())
