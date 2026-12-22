"""Pure-Python deterministic reference tree oracle for Experiment E6 (OmegaBox).

Tracks exact:
- ``host_tree``: baseline host directory snapshot (mutated ONLY on successful commit)
- ``ckpt_dag``: immutable checkpoint DAG ``ckpt_id -> (parent_ckpt_id, TreeState)``
- ``branch_fs[b]``: mutable per-branch filesystem tree
- Exact SHA-256 tree digests over sorted (path, kind, content/target)
- Exact structural diffs (``added``, ``modified``, ``deleted``)
- Exact Pi-style ``tool.read`` / ``tool.write`` / ``tool.edit`` semantics
"""

from __future__ import annotations

import hashlib
import os
import posixpath
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional


class ReferenceModelError(Exception):
    """Error raised when an invalid operation is applied to the reference model."""


class PathEscapeError(ReferenceModelError):
    """Raised when a path escapes the workspace root."""


@dataclass(frozen=True)
class Entry:
    """Single filesystem entry in a deterministic TreeState."""

    kind: Literal["file", "symlink", "dir"]
    content: bytes = b""
    target: str = ""
    mode: int = 0o644

    @property
    def executable(self) -> bool:
        return self.kind == "file" and bool(self.mode & 0o111)


TreeState = dict[str, Entry]


def clone_tree(tree: TreeState) -> TreeState:
    """Return a shallow copy of a TreeState (Entry objects are immutable)."""
    return dict(tree)


def normalize_rel_path(path: str, mount_dir: Optional[Path] = None) -> str:
    """Normalize a workspace-relative (or mount-prefixed) POSIX path.

    Rejects empty paths, absolute paths outside ``mount_dir``, NUL bytes, and
    any ``..`` traversal escaping the root.
    """
    if not isinstance(path, str) or not path or "\x00" in path:
        raise PathEscapeError(f"Invalid path: {path!r}")

    raw = path
    if mount_dir is not None and os.path.isabs(raw):
        mnt = str(Path(mount_dir).resolve())
        if raw == mnt:
            raise PathEscapeError(f"Path points to workspace root itself: {path!r}")
        if raw.startswith(mnt.rstrip("/") + "/"):
            raw = raw[len(mnt.rstrip("/")) + 1 :]
        else:
            raise PathEscapeError(f"Absolute path outside workspace: {path!r}")
    elif os.path.isabs(raw):
        raise PathEscapeError(f"Absolute path outside workspace: {path!r}")

    norm = posixpath.normpath(raw.replace("\\", "/"))
    if norm in ("", ".") or norm == ".." or norm.startswith("../") or norm.startswith("/"):
        raise PathEscapeError(f"Path traversal escapes workspace: {path!r}")
    return norm


def snapshot_dir(root_dir: Path) -> TreeState:
    """Deterministically snapshot a real directory tree without following symlinks."""
    root = Path(root_dir)
    tree: TreeState = {}
    if not root.exists():
        return tree

    ignore_dot_deltabox = os.environ.get("OMEGABOX_IGNORE_DOT_DELTABOX") == "1"
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        if ignore_dot_deltabox and Path(dirpath) == root and ".deltabox" in dirnames:
            dirnames.remove(".deltabox")
        dirnames.sort()
        filenames.sort()
        cur = Path(dirpath)
        rel_dir = cur.relative_to(root)

        # Record non-root directories (and symlinks to directories which os.walk puts in dirnames)
        real_subdirs: list[str] = []
        for dname in dirnames:
            dpath = cur / dname
            rel = (rel_dir / dname).as_posix() if rel_dir != Path(".") else dname
            st = os.lstat(dpath)
            if stat.S_ISLNK(st.st_mode):
                tree[rel] = Entry(kind="symlink", target=os.readlink(dpath), mode=0o777)
            else:
                tree[rel] = Entry(kind="dir", mode=stat.S_IMODE(st.st_mode))
                real_subdirs.append(dname)
        # Prevent os.walk from descending into symlinked dirs
        dirnames[:] = real_subdirs

        for fname in filenames:
            fpath = cur / fname
            rel = (rel_dir / fname).as_posix() if rel_dir != Path(".") else fname
            st = os.lstat(fpath)
            if stat.S_ISLNK(st.st_mode):
                tree[rel] = Entry(kind="symlink", target=os.readlink(fpath), mode=0o777)
            elif stat.S_ISREG(st.st_mode):
                data = fpath.read_bytes()
                tree[rel] = Entry(kind="file", content=data, mode=stat.S_IMODE(st.st_mode))
    return tree


def _leaf_entries(tree: TreeState) -> dict[str, Entry]:
    """Return regular files and symlinks only (the canonical diff/digest leaf set)."""
    return {p: e for p, e in tree.items() if e.kind in ("file", "symlink")}


def tree_digest(tree: TreeState, *, include_exec_bit: bool = True) -> str:
    """Compute a deterministic SHA-256 hex digest of all files and symlinks in ``tree``."""
    h = hashlib.sha256()
    leaves = _leaf_entries(tree)
    for rel in sorted(leaves.keys()):
        e = leaves[rel]
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(e.kind.encode("ascii"))
        h.update(b"\x00")
        if e.kind == "file":
            if include_exec_bit:
                h.update(b"x" if e.executable else b"-")
                h.update(b"\x00")
            h.update(hashlib.sha256(e.content).digest())
        else:
            h.update(e.target.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def dir_digest(root_dir: Path, *, include_exec_bit: bool = True) -> str:
    """Shortcut: SHA-256 digest of a real directory on disk."""
    return tree_digest(snapshot_dir(root_dir), include_exec_bit=include_exec_bit)


def diff_trees(base: TreeState, target: TreeState) -> dict[str, list[str]]:
    """Compute exact structural diff (added/modified/deleted) over files and symlinks."""
    b_leaves = _leaf_entries(base)
    t_leaves = _leaf_entries(target)

    added: list[str] = []
    modified: list[str] = []
    deleted: list[str] = []

    all_paths = sorted(set(b_leaves.keys()) | set(t_leaves.keys()))
    for p in all_paths:
        in_b = p in b_leaves
        in_t = p in t_leaves
        if not in_b and in_t:
            added.append(p)
        elif in_b and not in_t:
            deleted.append(p)
        else:
            eb = b_leaves[p]
            et = t_leaves[p]
            if eb.kind != et.kind:
                modified.append(p)
            elif eb.kind == "file":
                if eb.content != et.content or eb.executable != et.executable:
                    modified.append(p)
            elif eb.kind == "symlink":
                if eb.target != et.target:
                    modified.append(p)

    return {"added": added, "modified": modified, "deleted": deleted}


def compare_trees(
    expected: TreeState,
    actual: TreeState,
    *,
    check_exec_bit: bool = False,
    max_diffs: int = 20,
) -> tuple[bool, list[str]]:
    """Compare two TreeStates on all regular files and symlinks.

    Returns ``(ok, human_readable_mismatches)``.
    """
    e_leaves = _leaf_entries(expected)
    a_leaves = _leaf_entries(actual)
    mismatches: list[str] = []

    for p in sorted(set(e_leaves.keys()) | set(a_leaves.keys())):
        if len(mismatches) >= max_diffs:
            break
        if p not in a_leaves:
            mismatches.append(f"missing in actual: {p}")
        elif p not in e_leaves:
            mismatches.append(f"unexpected extra in actual: {p}")
        else:
            ee = e_leaves[p]
            ae = a_leaves[p]
            if ee.kind != ae.kind:
                mismatches.append(f"kind mismatch at {p}: expected {ee.kind}, got {ae.kind}")
            elif ee.kind == "file":
                if ee.content != ae.content:
                    exp_h = hashlib.sha256(ee.content).hexdigest()[:12]
                    act_h = hashlib.sha256(ae.content).hexdigest()[:12]
                    mismatches.append(
                        f"content mismatch at {p}: expected len={len(ee.content)} sha={exp_h}, "
                        f"got len={len(ae.content)} sha={act_h}"
                    )
                elif check_exec_bit and ee.executable != ae.executable:
                    mismatches.append(
                        f"exec bit mismatch at {p}: expected {ee.executable}, got {ae.executable}"
                    )
            elif ee.kind == "symlink":
                if ee.target != ae.target:
                    mismatches.append(
                        f"symlink target mismatch at {p}: expected {ee.target!r}, got {ae.target!r}"
                    )

    return len(mismatches) == 0, mismatches


def _ensure_parent_dirs(tree: TreeState, rel_path: str) -> None:
    parts = rel_path.split("/")
    for i in range(1, len(parts)):
        parent = "/".join(parts[:i])
        if parent not in tree:
            tree[parent] = Entry(kind="dir", mode=0o755)


class ReferenceModel:
    """Deterministic reference oracle mirroring the full OmegaBox exterior contract."""

    def __init__(self, initial_host_tree: TreeState, *, root_branch: str = "main", root_ckpt: str = "c0") -> None:
        base = clone_tree(initial_host_tree)
        self.host_tree: TreeState = clone_tree(base)
        self.base_ckpt: str = root_ckpt
        self.ckpt_dag: dict[str, tuple[Optional[str], TreeState]] = {
            root_ckpt: (None, clone_tree(base))
        }
        self.branch_fs: dict[str, TreeState] = {root_branch: clone_tree(base)}
        self.branch_head: dict[str, str] = {root_branch: root_ckpt}
        self.active_branch: str = root_branch
        self._ckpt_seq: int = 0

    @classmethod
    def from_host_dir(cls, host_dir: Path, *, root_branch: str = "main", root_ckpt: str = "c0") -> "ReferenceModel":
        return cls(snapshot_dir(host_dir), root_branch=root_branch, root_ckpt=root_ckpt)

    def active_tree(self) -> TreeState:
        return self.branch_fs[self.active_branch]

    def active_digest(self, *, include_exec_bit: bool = False) -> str:
        return tree_digest(self.active_tree(), include_exec_bit=include_exec_bit)

    def host_digest(self, *, include_exec_bit: bool = False) -> str:
        return tree_digest(self.host_tree, include_exec_bit=include_exec_bit)

    def checkpoint_create(self, name: Optional[str] = None) -> dict[str, str]:
        if name is None:
            while True:
                self._ckpt_seq += 1
                cand = f"c{self._ckpt_seq}"
                if cand not in self.ckpt_dag:
                    cid = cand
                    break
        else:
            if name in self.ckpt_dag:
                raise ReferenceModelError(f"checkpoint already exists: {name}")
            cid = name

        parent = self.branch_head[self.active_branch]
        self.ckpt_dag[cid] = (parent, clone_tree(self.active_tree()))
        self.branch_head[self.active_branch] = cid
        return {"ckpt_id": cid, "parent_ckpt": parent, "branch": self.active_branch}

    def branch_create(
        self,
        name: str,
        *,
        from_ckpt: Optional[str] = None,
        from_branch: Optional[str] = None,
    ) -> dict[str, str]:
        if name in self.branch_fs:
            raise ReferenceModelError(f"branch already exists: {name}")
        if from_ckpt is not None:
            if from_ckpt not in self.ckpt_dag:
                raise ReferenceModelError(f"unknown checkpoint: {from_ckpt}")
            _, tree = self.ckpt_dag[from_ckpt]
            self.branch_fs[name] = clone_tree(tree)
            self.branch_head[name] = from_ckpt
            base_ckpt = from_ckpt
        elif from_branch is not None:
            if from_branch not in self.branch_fs:
                raise ReferenceModelError(f"unknown branch: {from_branch}")
            self.branch_fs[name] = clone_tree(self.branch_fs[from_branch])
            self.branch_head[name] = self.branch_head[from_branch]
            base_ckpt = self.branch_head[from_branch]
        else:
            self.branch_fs[name] = clone_tree(self.active_tree())
            self.branch_head[name] = self.branch_head[self.active_branch]
            base_ckpt = self.branch_head[self.active_branch]
        return {"branch": name, "base_ckpt": base_ckpt}

    def branch_switch(self, name: str) -> dict[str, str]:
        if name not in self.branch_fs:
            raise ReferenceModelError(f"unknown branch: {name}")
        self.active_branch = name
        return {"active_branch": name, "head_ckpt": self.branch_head[name]}

    def checkpoint_restore(self, ckpt_id: str, *, branch: Optional[str] = None) -> dict[str, str]:
        if ckpt_id not in self.ckpt_dag:
            raise ReferenceModelError(f"unknown checkpoint: {ckpt_id}")
        target_branch = branch or self.active_branch
        if target_branch not in self.branch_fs:
            raise ReferenceModelError(f"unknown branch: {target_branch}")
        _, snap = self.ckpt_dag[ckpt_id]
        self.branch_fs[target_branch] = clone_tree(snap)
        self.branch_head[target_branch] = ckpt_id
        return {"branch": target_branch, "ckpt_id": ckpt_id}

    def _resolve_ref_tree(self, ref: Optional[str]) -> TreeState:
        if ref is None:
            return self.ckpt_dag[self.base_ckpt][1]
        if ref in self.ckpt_dag:
            return self.ckpt_dag[ref][1]
        if ref in self.branch_fs:
            return self.branch_fs[ref]
        raise ReferenceModelError(f"unknown ref (ckpt or branch): {ref}")

    def diff_list(
        self,
        *,
        branch: Optional[str] = None,
        against: Optional[str] = None,
    ) -> dict[str, list[str]]:
        target_branch = branch or self.active_branch
        if target_branch not in self.branch_fs:
            raise ReferenceModelError(f"unknown branch: {target_branch}")
        base_tree = self._resolve_ref_tree(against)
        return diff_trees(base_tree, self.branch_fs[target_branch])

    def _check_no_symlink_escape(self, tree: TreeState, rel_path: str) -> str:
        """Resolve relative symlinks inside ``tree``; raise PathEscapeError if any target escapes."""
        parts = rel_path.split("/")
        cur_parts: list[str] = []
        hops = 0
        idx = 0
        while idx < len(parts):
            comp = parts[idx]
            idx += 1
            if comp in ("", "."):
                continue
            if comp == "..":
                if not cur_parts:
                    raise PathEscapeError(f"traversal escapes root: {rel_path}")
                cur_parts.pop()
                continue
            cur_parts.append(comp)
            cur_rel = "/".join(cur_parts)
            entry = tree.get(cur_rel)
            if entry is not None and entry.kind == "symlink":
                hops += 1
                if hops > 40:
                    raise PathEscapeError(f"symlink loop: {rel_path}")
                if os.path.isabs(entry.target):
                    raise PathEscapeError(f"symlink escapes workspace to {entry.target!r}")
                base_dir = "/".join(cur_parts[:-1])
                joined = posixpath.join(base_dir, entry.target) if base_dir else entry.target
                norm = posixpath.normpath(joined)
                if norm == ".." or norm.startswith("../") or norm.startswith("/"):
                    raise PathEscapeError(f"symlink escapes workspace: {entry.target!r}")
                # Rebuild remaining traversal
                rem = parts[idx:]
                parts = (norm.split("/") if norm != "." else []) + rem
                cur_parts = []
                idx = 0
        if not cur_parts:
            raise PathEscapeError(f"resolved to workspace root: {rel_path}")
        return "/".join(cur_parts)

    def tool_read(self, path: str, *, offset: int = 1, limit: int = 2000) -> dict[str, Any]:
        rel = normalize_rel_path(path)
        tree = self.active_tree()
        resolved = self._check_no_symlink_escape(tree, rel)
        entry = tree.get(resolved)
        if entry is None or entry.kind != "file":
            raise ReferenceModelError(f"file not found: {path}")
        text = entry.content.decode("utf-8", errors="replace")
        lines = text.splitlines(keepends=True)
        total = len(lines)
        start_idx = max(0, offset - 1)
        end_idx = start_idx + max(0, limit)
        sliced = "".join(lines[start_idx:end_idx])
        truncated = end_idx < total
        return {"content": sliced, "total_lines": total, "truncated": truncated}

    def tool_write(self, path: str, content: str) -> dict[str, Any]:
        rel = normalize_rel_path(path)
        tree = self.active_tree()
        resolved = self._check_no_symlink_escape(tree, rel)
        _ensure_parent_dirs(tree, resolved)
        data = content.encode("utf-8")
        old = tree.get(resolved)
        mode = old.mode if (old is not None and old.kind == "file") else 0o644
        tree[resolved] = Entry(kind="file", content=data, mode=mode)
        return {"bytes_written": len(data), "path": resolved}

    def tool_edit(
        self,
        path: str,
        old_text: str,
        new_text: str,
        *,
        replace_all: bool = False,
    ) -> dict[str, Any]:
        rel = normalize_rel_path(path)
        tree = self.active_tree()
        resolved = self._check_no_symlink_escape(tree, rel)
        entry = tree.get(resolved)
        if entry is None or entry.kind != "file":
            raise ReferenceModelError(f"file not found: {path}")
        if not old_text:
            raise ReferenceModelError("old_text must be non-empty")
        text = entry.content.decode("utf-8")
        count = text.count(old_text)
        if count == 0:
            raise ReferenceModelError(f"old_text not found in {path}")
        if not replace_all and count > 1:
            raise ReferenceModelError(f"old_text matched {count} times in {path} (must be unique)")
        updated = text.replace(old_text, new_text) if replace_all else text.replace(old_text, new_text, 1)
        tree[resolved] = Entry(kind="file", content=updated.encode("utf-8"), mode=entry.mode)
        return {"replacements": count if replace_all else 1, "path": resolved}

    def apply_file_write(self, path: str, content: bytes, mode: int = 0o644) -> None:
        rel = normalize_rel_path(path)
        tree = self.active_tree()
        _ensure_parent_dirs(tree, rel)
        tree[rel] = Entry(kind="file", content=content, mode=mode)

    def apply_file_delete(self, path: str) -> None:
        rel = normalize_rel_path(path)
        self.active_tree().pop(rel, None)

    def changes_commit(
        self,
        *,
        branch: Optional[str] = None,
        current_host_tree: Optional[TreeState] = None,
        new_root_ckpt: Optional[str] = None,
    ) -> dict[str, Any]:
        target_branch = branch or self.active_branch
        if target_branch not in self.branch_fs:
            raise ReferenceModelError(f"unknown branch: {target_branch}")
        base_tree = self.ckpt_dag[self.base_ckpt][1]
        if current_host_tree is not None:
            host_diff = diff_trees(base_tree, current_host_tree)
            if host_diff["added"] or host_diff["modified"] or host_diff["deleted"]:
                raise ReferenceModelError("project-conflict: host modified externally")

        diff = diff_trees(base_tree, self.branch_fs[target_branch])
        committed_tree = clone_tree(self.branch_fs[target_branch])
        self.host_tree = clone_tree(committed_tree)

        if new_root_ckpt is None:
            self._ckpt_seq += 1
            new_root_ckpt = f"c_commit_{self._ckpt_seq}"
        self.ckpt_dag[new_root_ckpt] = (self.base_ckpt, clone_tree(committed_tree))
        self.base_ckpt = new_root_ckpt
        self.branch_head[target_branch] = new_root_ckpt
        return {
            "committed": True,
            "added": diff["added"],
            "modified": diff["modified"],
            "deleted": diff["deleted"],
            "new_root_ckpt": new_root_ckpt,
        }

    def changes_abort(
        self,
        *,
        branch: Optional[str] = None,
        reset_all: bool = False,
    ) -> dict[str, Any]:
        reclaimed: list[str] = []
        base_tree = self.ckpt_dag[self.base_ckpt][1]
        if reset_all or branch is None:
            for b in list(self.branch_fs.keys()):
                if b != "main":
                    del self.branch_fs[b]
                    self.branch_head.pop(b, None)
                    reclaimed.append(b)
            self.branch_fs["main"] = clone_tree(base_tree)
            self.branch_head["main"] = self.base_ckpt
            self.active_branch = "main"
        else:
            if branch not in self.branch_fs:
                raise ReferenceModelError(f"unknown branch: {branch}")
            if branch == "main":
                self.branch_fs["main"] = clone_tree(base_tree)
                self.branch_head["main"] = self.base_ckpt
            else:
                del self.branch_fs[branch]
                self.branch_head.pop(branch, None)
                reclaimed.append(branch)
                if self.active_branch == branch:
                    self.active_branch = "main"
        return {"aborted": True, "reclaimed_branches": sorted(reclaimed)}

    def compare_with_dir(self, target_dir: Path, *, check_exec_bit: bool = False) -> tuple[bool, list[str]]:
        return compare_trees(self.active_tree(), snapshot_dir(target_dir), check_exec_bit=check_exec_bit)
