#!/usr/bin/env python3
"""Naive copytree reference baseline speaking the exact OmegaBox JSON-RPC 2.0 stdio protocol.

CLI:
    python3 baseline/copytree_server.py serve \
        --project <abs_host_dir> --mount <abs_empty_mount_dir> [--max-ram-mb <N>]

Uses ``shutil.copytree`` full-tree copies for checkpoints and branches, direct Python
file operations for ``tool.read``/``write``/``edit``, and process-group-isolated ``bash``
subprocesses for ``tool.bash``. Doubles as:
1. An honest O(repo_size) naive baseline for E6 benchmarks (B1-B4), and
2. An end-to-end self-test target for ``tier0_eval.py`` and ``tier1_heldout.py``.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from oracles.reference_model import (  # noqa: E402
    PathEscapeError,
    TreeState,
    diff_trees,
    normalize_rel_path,
    snapshot_dir,
)


def _replace_dir_contents(src: Path, dst: Path) -> None:
    """Replace contents of ``dst`` directory in-place with an exact copy of ``src``."""
    dst.mkdir(parents=True, exist_ok=True)
    for child in list(dst.iterdir()):
        if child.is_symlink() or child.is_file():
            child.unlink()
        else:
            shutil.rmtree(child)
    for child in src.iterdir():
        target = dst / child.name
        if child.is_symlink():
            os.symlink(os.readlink(child), target)
        elif child.is_dir():
            shutil.copytree(child, target, symlinks=True)
        else:
            shutil.copy2(child, target, follow_symlinks=False)


def _apply_tree_to_host(src_tree: TreeState, base_tree: TreeState, host_dir: Path) -> dict[str, list[str]]:
    """Apply diff(base_tree -> src_tree) cleanly onto ``host_dir``."""
    diff = diff_trees(base_tree, src_tree)

    # 1. Remove deleted files/symlinks
    for rel in diff["deleted"]:
        p = host_dir / rel
        if p.is_symlink() or p.is_file():
            p.unlink()
        elif p.is_dir():
            shutil.rmtree(p)

    # 2. Ensure directories exist
    for rel, entry in sorted(src_tree.items()):
        if entry.kind == "dir":
            (host_dir / rel).mkdir(parents=True, exist_ok=True)

    # 3. Write added & modified files/symlinks
    for rel in diff["added"] + diff["modified"]:
        entry = src_tree[rel]
        p = host_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.is_symlink() or p.is_file():
            p.unlink()
        elif p.is_dir():
            shutil.rmtree(p)
        if entry.kind == "symlink":
            os.symlink(entry.target, p)
        elif entry.kind == "file":
            p.write_bytes(entry.content)
            try:
                os.chmod(p, entry.mode)
            except OSError:
                pass

    # 4. Prune empty directories removed relative to base
    base_dirs = sorted((p for p, e in base_tree.items() if e.kind == "dir"), key=len, reverse=True)
    for rel in base_dirs:
        if rel not in src_tree:
            p = host_dir / rel
            if p.is_dir() and not p.is_symlink():
                try:
                    p.rmdir()
                except OSError:
                    pass

    return diff


class CopytreeOmegaBoxServer:
    """Reference copytree server speaking the exact OmegaBox JSON-RPC 2.0 protocol."""

    def __init__(self, project_dir: Path, mount_dir: Path, max_ram_mb: Optional[int] = None) -> None:
        self.project_dir = Path(project_dir).resolve()
        self.mount_dir = Path(mount_dir).resolve()
        self.max_ram_mb = max_ram_mb

        self.store_dir = Path(tempfile.mkdtemp(prefix="omegabox_copytree_"))
        self.ckpts_dir = self.store_dir / "ckpts"
        self.branches_dir = self.store_dir / "branches"
        self.ckpts_dir.mkdir(parents=True, exist_ok=True)
        self.branches_dir.mkdir(parents=True, exist_ok=True)

        self.base_ckpt = "c0"
        self.active_branch = "main"
        self._ckpt_seq = 0
        self.ckpt_parents: dict[str, Optional[str]] = {"c0": None}
        self.branch_heads: dict[str, str] = {"main": "c0"}
        self.branches: set[str] = {"main"}
        self.base_host_tree: TreeState = snapshot_dir(self.project_dir)

        # Materialize c0 and mount_dir (live active branch)
        shutil.copytree(self.project_dir, self.ckpts_dir / "c0", symlinks=True)
        _replace_dir_contents(self.project_dir, self.mount_dir)

    def _ckpt_path(self, cid: str) -> Path:
        return self.ckpts_dir / cid

    def _branch_path(self, bname: str) -> Path:
        return self.branches_dir / bname

    def _tree_dir_for_branch(self, bname: str) -> Path:
        if bname == self.active_branch:
            return self.mount_dir
        return self._branch_path(bname)

    def _resolve_safe_mount_path(self, user_path: str) -> tuple[str, Path]:
        rel = normalize_rel_path(user_path, mount_dir=self.mount_dir)
        candidate = self.mount_dir / rel
        # Check every existing ancestor and target for symlink escape
        resolved_mount = self.mount_dir.resolve()
        # Walk components checking symlinks manually so even non-existent target files check parents
        cur = resolved_mount
        parts = rel.split("/")
        for idx, comp in enumerate(parts):
            nxt = cur / comp
            if nxt.is_symlink():
                # Check resolved target stays strictly inside resolved_mount
                target_real = nxt.resolve()
                try:
                    target_real.relative_to(resolved_mount)
                except ValueError as exc:
                    raise PathEscapeError(f"Symlink {user_path!r} escapes mountpoint") from exc
                cur = target_real
            elif nxt.exists():
                real_nxt = nxt.resolve()
                try:
                    real_nxt.relative_to(resolved_mount)
                except ValueError as exc:
                    raise PathEscapeError(f"Path {user_path!r} escapes mountpoint") from exc
                cur = real_nxt
            else:
                cur = nxt
        try:
            cur.resolve().relative_to(resolved_mount)
        except ValueError as exc:
            raise PathEscapeError(f"Resolved path {user_path!r} escapes mountpoint") from exc
        return rel, candidate

    def handle(self, method: str, params: dict[str, Any]) -> Any:
        if method == "session.status":
            cur_tree = snapshot_dir(self.mount_dir)
            base_tree = snapshot_dir(self._ckpt_path(self.base_ckpt))
            diff = diff_trees(base_tree, cur_tree)
            dirty = bool(diff["added"] or diff["modified"] or diff["deleted"])
            return {
                "mountpoint": str(self.mount_dir),
                "project": str(self.project_dir),
                "active_branch": self.active_branch,
                "head_ckpt": self.branch_heads[self.active_branch],
                "branches": sorted(self.branches),
                "checkpoints": list(self.ckpt_parents.keys()),
                "dirty": dirty,
                "ram_bytes": 0,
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
            shutil.copytree(self.mount_dir, self._ckpt_path(cid), symlinks=True)
            self.ckpt_parents[cid] = parent
            self.branch_heads[self.active_branch] = cid
            return {"ckpt_id": cid, "parent_ckpt": parent, "branch": self.active_branch}

        if method == "branch.create":
            name = str(params["name"])
            if name in self.branches:
                raise ValueError(f"branch already exists: {name}")
            from_ckpt = params.get("from_ckpt")
            from_branch = params.get("from_branch")
            if from_ckpt is not None:
                if from_ckpt not in self.ckpt_parents:
                    raise ValueError(f"unknown checkpoint: {from_ckpt}")
                src_dir = self._ckpt_path(str(from_ckpt))
                base_ckpt = str(from_ckpt)
            elif from_branch is not None:
                if from_branch not in self.branches:
                    raise ValueError(f"unknown branch: {from_branch}")
                src_dir = self._tree_dir_for_branch(str(from_branch))
                base_ckpt = self.branch_heads[str(from_branch)]
            else:
                src_dir = self.mount_dir
                base_ckpt = self.branch_heads[self.active_branch]
            shutil.copytree(src_dir, self._branch_path(name), symlinks=True)
            self.branches.add(name)
            self.branch_heads[name] = base_ckpt
            return {"branch": name, "base_ckpt": base_ckpt}

        if method == "branch.switch":
            name = str(params["name"])
            if name not in self.branches:
                raise ValueError(f"unknown branch: {name}")
            if name != self.active_branch:
                old_dir = self._branch_path(self.active_branch)
                if old_dir.exists():
                    shutil.rmtree(old_dir)
                shutil.copytree(self.mount_dir, old_dir, symlinks=True)
                _replace_dir_contents(self._branch_path(name), self.mount_dir)
                self.active_branch = name
            return {"active_branch": self.active_branch, "head_ckpt": self.branch_heads[self.active_branch]}

        if method == "checkpoint.restore":
            cid = str(params["ckpt_id"])
            if cid not in self.ckpt_parents:
                raise ValueError(f"unknown checkpoint: {cid}")
            branch = str(params.get("branch") or self.active_branch)
            if branch not in self.branches:
                raise ValueError(f"unknown branch: {branch}")
            if branch == self.active_branch:
                _replace_dir_contents(self._ckpt_path(cid), self.mount_dir)
            else:
                bdir = self._branch_path(branch)
                if bdir.exists():
                    shutil.rmtree(bdir)
                shutil.copytree(self._ckpt_path(cid), bdir, symlinks=True)
            self.branch_heads[branch] = cid
            return {"branch": branch, "ckpt_id": cid}

        if method == "diff.list":
            branch = str(params.get("branch") or self.active_branch)
            if branch not in self.branches:
                raise ValueError(f"unknown branch: {branch}")
            against = params.get("against")
            if against is None:
                base_dir = self._ckpt_path(self.base_ckpt)
            elif against in self.ckpt_parents:
                base_dir = self._ckpt_path(str(against))
            elif against in self.branches:
                base_dir = self._tree_dir_for_branch(str(against))
            else:
                raise ValueError(f"unknown ref: {against}")
            target_dir = self._tree_dir_for_branch(branch)
            return diff_trees(snapshot_dir(base_dir), snapshot_dir(target_dir))

        if method == "changes.commit":
            branch = str(params.get("branch") or self.active_branch)
            if branch not in self.branches:
                raise ValueError(f"unknown branch: {branch}")
            current_host = snapshot_dir(self.project_dir)
            host_diff = diff_trees(self.base_host_tree, current_host)
            conflicts = sorted(host_diff["added"] + host_diff["modified"] + host_diff["deleted"])
            if conflicts:
                err = RuntimeError(f"project-conflict: host modified externally ({', '.join(conflicts[:5])})")
                err.rpc_code = -32009  # type: ignore[attr-defined]
                err.rpc_data = {"type": "project-conflict", "paths": conflicts}  # type: ignore[attr-defined]
                raise err

            target_dir = self._tree_dir_for_branch(branch)
            target_tree = snapshot_dir(target_dir)
            diff = _apply_tree_to_host(target_tree, self.base_host_tree, self.project_dir)

            self._ckpt_seq += 1
            new_root = f"c_commit_{self._ckpt_seq}"
            shutil.copytree(target_dir, self._ckpt_path(new_root), symlinks=True)
            self.ckpt_parents[new_root] = self.base_ckpt
            self.base_ckpt = new_root
            self.base_host_tree = snapshot_dir(self.project_dir)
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
                for b in sorted(list(self.branches)):
                    if b != "main":
                        self.branches.discard(b)
                        self.branch_heads.pop(b, None)
                        bdir = self._branch_path(b)
                        if bdir.exists():
                            shutil.rmtree(bdir)
                        reclaimed.append(b)
                _replace_dir_contents(self._ckpt_path(self.base_ckpt), self.mount_dir)
                self.active_branch = "main"
                self.branch_heads["main"] = self.base_ckpt
            else:
                bname = str(branch)
                if bname not in self.branches:
                    raise ValueError(f"unknown branch: {bname}")
                if bname == "main":
                    if self.active_branch == "main":
                        _replace_dir_contents(self._ckpt_path(self.base_ckpt), self.mount_dir)
                    else:
                        bdir = self._branch_path("main")
                        if bdir.exists():
                            shutil.rmtree(bdir)
                        shutil.copytree(self._ckpt_path(self.base_ckpt), bdir, symlinks=True)
                    self.branch_heads["main"] = self.base_ckpt
                else:
                    was_active = self.active_branch == bname
                    self.branches.discard(bname)
                    self.branch_heads.pop(bname, None)
                    bdir = self._branch_path(bname)
                    if bdir.exists():
                        shutil.rmtree(bdir)
                    reclaimed.append(bname)
                    if was_active:
                        _replace_dir_contents(self._branch_path("main"), self.mount_dir)
                        self.active_branch = "main"
            gc.collect()
            return {"aborted": True, "reclaimed_branches": reclaimed}

        if method == "tool.read":
            rel, target = self._resolve_safe_mount_path(str(params["path"]))
            if not target.is_file():
                raise FileNotFoundError(f"file not found: {rel}")
            offset = int(params.get("offset", 1))
            limit = int(params.get("limit", 2000))
            text = target.read_text(encoding="utf-8", errors="replace")
            lines = text.splitlines(keepends=True)
            total = len(lines)
            start_idx = max(0, offset - 1)
            end_idx = start_idx + max(0, limit)
            return {
                "content": "".join(lines[start_idx:end_idx]),
                "total_lines": total,
                "truncated": end_idx < total,
            }

        if method == "tool.write":
            rel, target = self._resolve_safe_mount_path(str(params["path"]))
            content = str(params["content"])
            target.parent.mkdir(parents=True, exist_ok=True)
            data = content.encode("utf-8")
            target.write_bytes(data)
            return {"bytes_written": len(data), "path": rel}

        if method == "tool.edit":
            rel, target = self._resolve_safe_mount_path(str(params["path"]))
            if not target.is_file():
                raise FileNotFoundError(f"file not found: {rel}")
            old_text = str(params["old_text"])
            new_text = str(params["new_text"])
            replace_all = bool(params.get("replace_all", False))
            if not old_text:
                raise ValueError("old_text must be non-empty")
            text = target.read_text(encoding="utf-8")
            count = text.count(old_text)
            if count == 0:
                raise ValueError(f"old_text not found in {rel}")
            if not replace_all and count > 1:
                raise ValueError(f"old_text matched {count} times in {rel} (must be unique)")
            updated = text.replace(old_text, new_text) if replace_all else text.replace(old_text, new_text, 1)
            target.write_text(updated, encoding="utf-8")
            return {"replacements": count if replace_all else 1, "path": rel}

        if method == "tool.bash":
            command = str(params["command"])
            timeout_ms = int(params.get("timeout_ms", 15000))
            cwd_rel = params.get("cwd")
            if cwd_rel:
                _, work_dir = self._resolve_safe_mount_path(str(cwd_rel))
            else:
                work_dir = self.mount_dir
            env = dict(os.environ)
            env["PWD"] = str(work_dir)
            proc = subprocess.Popen(
                ["bash", "-c", command],
                cwd=str(work_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                text=True,
                start_new_session=True,
            )
            pgid = proc.pid
            timed_out = False
            try:
                stdout, stderr = proc.communicate(timeout=max(0.1, timeout_ms / 1000.0))
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                stdout, stderr = proc.communicate()
                rc = -9
            finally:
                # Guarantee entire process group is terminated (no orphan background children)
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            return {
                "exit_code": int(rc if rc is not None else -1),
                "stdout": stdout or "",
                "stderr": stderr or "",
                "timed_out": timed_out,
            }

        if method == "session.stop":
            return {"stopped": True}

        raise ValueError(f"unknown method: {method}")

    def cleanup(self) -> None:
        shutil.rmtree(self.store_dir, ignore_errors=True)

    def serve_stdio(self) -> int:
        ready = {
            "event": "ready",
            "mountpoint": str(self.mount_dir),
            "root_branch": "main",
            "root_ckpt": "c0",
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
                    resp = {"jsonrpc": "2.0", "id": req_id, "result": result}
                    sys.stdout.write(json.dumps(resp) + "\n")
                    sys.stdout.flush()
                    if method == "session.stop":
                        break
                except Exception as exc:
                    code = int(getattr(exc, "rpc_code", -32000))
                    data = getattr(exc, "rpc_data", None)
                    err_obj: dict[str, Any] = {"code": code, "message": str(exc)}
                    if data is not None:
                        err_obj["data"] = data
                    resp = {"jsonrpc": "2.0", "id": req_id, "error": err_obj}
                    sys.stdout.write(json.dumps(resp) + "\n")
                    sys.stdout.flush()
        finally:
            self.cleanup()
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Copytree baseline server for OmegaBox (E6)")
    sub = ap.add_subparsers(dest="subcmd", required=True)
    p_serve = sub.add_parser("serve", help="Run JSON-RPC 2.0 stdio server")
    p_serve.add_argument("--project", required=True, help="Absolute host project directory")
    p_serve.add_argument("--mount", required=True, help="Absolute empty mount directory")
    p_serve.add_argument("--max-ram-mb", type=int, default=None, help="Optional RAM budget (MB)")
    args = ap.parse_args()

    srv = CopytreeOmegaBoxServer(
        project_dir=Path(args.project),
        mount_dir=Path(args.mount),
        max_ram_mb=args.max_ram_mb,
    )
    return srv.serve_stdio()


if __name__ == "__main__":
    sys.exit(main())
