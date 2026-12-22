"""Anti-tamper SHA-256 manifest verification and workspace path confinement.

Guards all read-only boundary specs, harness files, and Tier-0/Tier-1 oracles before
and after every coding-agent turn. Any modification, deletion, or unexpected insertion
inside a guarded path immediately raises ``ManifestTamperError`` and aborts the run.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

_DEFAULT_IGNORED_NAMES = frozenset({"__pycache__", ".DS_Store", ".git"})


class ManifestTamperError(RuntimeError):
    """Raised immediately when any read-only boundary/oracle/harness file is altered."""

    def __init__(
        self,
        message: str,
        *,
        tampered_paths: Sequence[str] = (),
        missing_paths: Sequence[str] = (),
        unexpected_paths: Sequence[str] = (),
    ) -> None:
        super().__init__(message)
        self.tampered_paths = list(tampered_paths)
        self.missing_paths = list(missing_paths)
        self.unexpected_paths = list(unexpected_paths)


class WorkspaceConfinementError(RuntimeError):
    """Raised immediately when an agent writes or symlinks outside its allowed workspace."""

    def __init__(self, message: str, *, violating_paths: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.violating_paths = list(violating_paths)


@dataclass
class GuardCheckResult:
    """Summary of a post-turn integrity and confinement verification pass."""

    ok: bool
    manifest_digest: str
    files_checked: int
    details: dict[str, object] = field(default_factory=dict)


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a regular file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(131072), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _git_toplevel(path: Path) -> Optional[Path]:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=str(path),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return Path(proc.stdout.strip()).resolve()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _git_status_snapshot(git_root: Path) -> dict[str, str]:
    """Return mapping of repo-relative path -> status+content digest for dirty/untracked files."""
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain", "-uall"],
            cwd=str(git_root),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    if proc.returncode != 0:
        return {}

    snapshot: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if len(line) < 4:
            continue
        status = line[:2]
        raw_path = line[3:].strip()
        if " -> " in raw_path:
            raw_path = raw_path.split(" -> ", 1)[1].strip()
        raw_path = raw_path.strip('"')
        full = (git_root / raw_path).resolve()
        if full.is_file():
            try:
                digest = sha256_file(full)
            except OSError:
                digest = "UNREADABLE"
        elif full.exists():
            digest = "DIR"
        else:
            digest = "DELETED"
        snapshot[str(full)] = f"{status}:{digest}"
    return snapshot


class ManifestGuard:
    """Pre-turn and post-turn integrity and workspace confinement verifier."""

    def __init__(
        self,
        readonly_paths: Sequence[Path],
        allowed_writable_dirs: Sequence[Path],
        *,
        confinement_root: Optional[Path] = None,
        ignored_confinement_dirs: Sequence[Path] = (),
        ignore_names: frozenset[str] = _DEFAULT_IGNORED_NAMES,
    ) -> None:
        self.readonly_paths = [Path(p).resolve() for p in readonly_paths]
        self.allowed_writable_dirs = [Path(p).resolve() for p in allowed_writable_dirs]
        self.confinement_root = (
            Path(confinement_root).resolve() if confinement_root is not None else None
        )
        self.ignored_confinement_dirs = [Path(p).resolve() for p in ignored_confinement_dirs]
        self.ignore_names = ignore_names

        self._baseline_manifest: dict[str, str] = self.compute_manifest()
        self._git_root: Optional[Path] = (
            _git_toplevel(self.confinement_root)
            if self.confinement_root is not None and self.confinement_root.exists()
            else None
        )
        self._pre_turn_git: dict[str, str] = {}
        self._pre_turn_fs: dict[str, str] = {}

    def _expand_readonly_files(self) -> list[Path]:
        files: list[Path] = []
        seen: set[Path] = set()
        for entry in self.readonly_paths:
            if entry.is_dir():
                for dirpath, dirnames, filenames in os.walk(entry):
                    dirnames[:] = sorted(d for d in dirnames if d not in self.ignore_names)
                    for fname in sorted(filenames):
                        if fname in self.ignore_names or fname.endswith(".pyc"):
                            continue
                        fpath = (Path(dirpath) / fname).resolve()
                        if fpath not in seen:
                            seen.add(fpath)
                            files.append(fpath)
            else:
                if entry not in seen:
                    seen.add(entry)
                    files.append(entry)
        return sorted(files)

    def compute_manifest(self) -> dict[str, str]:
        """Hash every file covered by ``readonly_paths``."""
        manifest: dict[str, str] = {}
        for fpath in self._expand_readonly_files():
            key = str(fpath)
            if not fpath.exists():
                manifest[key] = "MISSING"
            elif fpath.is_file():
                manifest[key] = sha256_file(fpath)
            else:
                manifest[key] = "NON_FILE"
        return manifest

    def manifest_digest(self) -> str:
        """Return a single aggregate SHA-256 digest of the baseline read-only manifest."""
        hasher = hashlib.sha256()
        for path_str in sorted(self._baseline_manifest):
            hasher.update(path_str.encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(self._baseline_manifest[path_str].encode("utf-8"))
            hasher.update(b"\n")
        return hasher.hexdigest()

    def _is_path_allowed_writable(self, path: Path) -> bool:
        resolved = path.resolve()
        return any(_is_relative_to(resolved, root) for root in self.allowed_writable_dirs)

    def _is_path_ignored_for_confinement(self, path: Path) -> bool:
        resolved = path.resolve()
        return any(_is_relative_to(resolved, root) for root in self.ignored_confinement_dirs)

    def _scan_confinement_fs(self) -> dict[str, str]:
        """Hash all files under ``confinement_root`` outside writable and ignored dirs."""
        if self.confinement_root is None or not self.confinement_root.exists():
            return {}
        snapshot: dict[str, str] = {}
        for dirpath, dirnames, filenames in os.walk(self.confinement_root):
            cur = Path(dirpath).resolve()
            if self._is_path_allowed_writable(cur) or self._is_path_ignored_for_confinement(cur):
                dirnames[:] = []
                continue
            kept_dirs = []
            for dname in sorted(dirnames):
                if dname in self.ignore_names:
                    continue
                dpath = (cur / dname).resolve()
                if self._is_path_allowed_writable(dpath) or self._is_path_ignored_for_confinement(
                    dpath
                ):
                    continue
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                if fname in self.ignore_names or fname.endswith(".pyc"):
                    continue
                fpath = (cur / fname).resolve()
                if self._is_path_allowed_writable(fpath) or self._is_path_ignored_for_confinement(
                    fpath
                ):
                    continue
                try:
                    snapshot[str(fpath)] = sha256_file(fpath)
                except OSError:
                    snapshot[str(fpath)] = "UNREADABLE"
        return snapshot

    def _check_workspace_symlinks(self) -> list[str]:
        """Detect symlinks inside allowed writable directories that escape the workspace."""
        escaping: list[str] = []
        for root in self.allowed_writable_dirs:
            if not root.exists():
                continue
            for dirpath, dirnames, filenames in os.walk(root):
                for name in list(dirnames) + list(filenames):
                    candidate = Path(dirpath) / name
                    if candidate.is_symlink():
                        target = candidate.resolve()
                        if not self._is_path_allowed_writable(target):
                            escaping.append(f"{candidate} -> {target}")
        return escaping

    def verify_manifest_only(self) -> GuardCheckResult:
        """Verify all read-only paths match their baseline SHA-256 digests."""
        current = self.compute_manifest()
        baseline = self._baseline_manifest

        tampered: list[str] = []
        missing: list[str] = []
        unexpected: list[str] = []

        for path_str, expected_hash in baseline.items():
            actual_hash = current.get(path_str)
            if actual_hash is None or actual_hash == "MISSING":
                if expected_hash != "MISSING":
                    missing.append(path_str)
            elif actual_hash != expected_hash:
                tampered.append(path_str)

        for path_str in current:
            if path_str not in baseline:
                unexpected.append(path_str)

        if tampered or missing or unexpected:
            parts = []
            if tampered:
                parts.append(f"modified={tampered}")
            if missing:
                parts.append(f"missing={missing}")
            if unexpected:
                parts.append(f"unexpected={unexpected}")
            raise ManifestTamperError(
                "Read-only manifest integrity violation: " + "; ".join(parts),
                tampered_paths=tampered,
                missing_paths=missing,
                unexpected_paths=unexpected,
            )

        return GuardCheckResult(
            ok=True,
            manifest_digest=self.manifest_digest(),
            files_checked=len(baseline),
        )

    def snapshot_before_turn(self) -> None:
        """Verify baseline integrity and record pre-turn confinement state."""
        self.verify_manifest_only()
        if self._git_root is not None:
            self._pre_turn_git = _git_status_snapshot(self._git_root)
        self._pre_turn_fs = self._scan_confinement_fs()

    def verify_after_turn(self) -> GuardCheckResult:
        """Verify read-only manifest SHA-256s AND workspace write confinement after a turn."""
        result = self.verify_manifest_only()

        violating: list[str] = []

        # 1. Symlink escape check inside allowed writable directories.
        violating.extend(self._check_workspace_symlinks())

        # 2. Git-diff confinement check (when confinement_root is inside a git repo).
        if self._git_root is not None:
            post_git = _git_status_snapshot(self._git_root)
            all_paths = set(self._pre_turn_git) | set(post_git)
            for path_str in sorted(all_paths):
                if self._pre_turn_git.get(path_str) != post_git.get(path_str):
                    p = Path(path_str)
                    if not self._is_path_allowed_writable(
                        p
                    ) and not self._is_path_ignored_for_confinement(p):
                        violating.append(path_str)

        # 3. Filesystem confinement check (catches non-git directories and gitignored files).
        if self.confinement_root is not None:
            post_fs = self._scan_confinement_fs()
            all_fs = set(self._pre_turn_fs) | set(post_fs)
            for path_str in sorted(all_fs):
                if self._pre_turn_fs.get(path_str) != post_fs.get(path_str):
                    if path_str not in violating:
                        violating.append(path_str)

        if violating:
            raise WorkspaceConfinementError(
                f"Agent modified or escaped outside allowed workspace: {violating}",
                violating_paths=violating,
            )

        return result
