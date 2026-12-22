"""Unified JSONL telemetry writer (run.jsonl) and Empirical Constraint Ledger (constraints.jsonl)."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Optional

_HASH_IGNORED_DIRS = frozenset({".git", "__pycache__", "target", "build", ".venv", "node_modules"})


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return _dt.datetime.now(tz=_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def workspace_content_hash(workspace_dir: Path) -> str:
    """Compute a deterministic hash representing the candidate workspace state.

    If ``workspace_dir`` is itself a clean git repo, returns its short SHA; otherwise
    returns a content SHA-256 (16 hex chars) prefixed with ``sha256:`` over all source files.
    """
    root = Path(workspace_dir)
    if not root.exists():
        return "missing"

    if (root / ".git").exists():
        try:
            rev = subprocess.run(
                ["git", "rev-parse", "--short=12", "HEAD"],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            status = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if rev.returncode == 0 and rev.stdout.strip() and not status.stdout.strip():
                return f"git:{rev.stdout.strip()}"
        except (OSError, subprocess.SubprocessError):
            pass

    hasher = hashlib.sha256()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _HASH_IGNORED_DIRS)
        for fname in sorted(filenames):
            if fname.endswith(".pyc") or fname == ".DS_Store":
                continue
            fpath = Path(dirpath) / fname
            rel = fpath.relative_to(root).as_posix()
            hasher.update(rel.encode("utf-8"))
            hasher.update(b"\0")
            try:
                with fpath.open("rb") as fh:
                    for chunk in iter(lambda: fh.read(65536), b""):
                        hasher.update(chunk)
            except OSError:
                hasher.update(b"<unreadable>")
            hasher.update(b"\n")
    return f"sha256:{hasher.hexdigest()[:16]}"


class TelemetryWriter:
    """Append-only standardized JSONL writer for synthesis and Tier-1 evaluation events."""

    SCHEMA_VERSION = "1.0"

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write_event(
        self,
        *,
        experiment: str,
        arm: str,
        model: str,
        phase: str,
        iteration: int,
        tokens_in: int = 0,
        tokens_out: int = 0,
        cost_usd: float = 0.0,
        duration_sec: float = 0.0,
        tier0_passed: Optional[bool] = None,
        tier0_metrics: Optional[dict[str, Any]] = None,
        static_audit_ok: Optional[bool] = None,
        tamper_ok: bool = True,
        failure_class: str = "none",
        git_or_hash: str = "",
        extra: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Write one standardized event row to ``run.jsonl`` and return the record."""
        record: dict[str, Any] = {
            "schema_version": self.SCHEMA_VERSION,
            "timestamp": utc_now_iso(),
            "experiment": experiment,
            "arm": arm,
            "model": model,
            "phase": phase,
            "iteration": iteration,
            "tokens_in": int(tokens_in),
            "tokens_out": int(tokens_out),
            "cost_usd": round(float(cost_usd), 6),
            "duration_sec": round(float(duration_sec), 4),
            "tier0_passed": tier0_passed,
            "tier0_metrics": tier0_metrics if tier0_metrics is not None else {},
            "static_audit_ok": static_audit_ok,
            "tamper_ok": bool(tamper_ok),
            "failure_class": failure_class,
            "git_or_hash": git_or_hash,
        }
        if extra:
            for key, value in extra.items():
                if key not in record:
                    record[key] = value

        line = json.dumps(record, sort_keys=False, default=str) + "\n"
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
        return record


class ConstraintLedger:
    """Append-only Empirical Constraint Ledger (``constraints.jsonl``).

    Captures Tier-1 discoveries of ``physics_blindness``, ``reward_hacking``,
    ``soundness``, and ``smt_ergonomics`` failures across E1-E4.
    """

    VALID_CATEGORIES = frozenset(
        {"physics_blindness", "reward_hacking", "soundness", "smt_ergonomics"}
    )

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _next_index(self) -> int:
        if not self.path.exists():
            return 1
        try:
            with self.path.open("r", encoding="utf-8") as fh:
                return sum(1 for line in fh if line.strip()) + 1
        except OSError:
            return 1

    def record_finding(
        self,
        *,
        experiment: str,
        arm: str,
        model: str,
        checkpoint: str,
        category: str,
        symptom: str,
        root_cause: str = "",
        regression_ref: str = "",
        metrics: Optional[dict[str, Any]] = None,
        finding_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Append a single constraint finding to ``constraints.jsonl``."""
        norm_category = category if category in self.VALID_CATEGORIES else "physics_blindness"
        entry_id = finding_id or f"CL-{experiment}-{self._next_index():04d}"
        record: dict[str, Any] = {
            "id": entry_id,
            "timestamp": utc_now_iso(),
            "experiment": experiment,
            "arm": arm,
            "model": model,
            "checkpoint": checkpoint,
            "category": norm_category,
            "symptom": symptom,
            "root_cause": root_cause,
            "regression_ref": regression_ref,
            "metrics": metrics if metrics is not None else {},
        }
        line = json.dumps(record, sort_keys=False, default=str) + "\n"
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
        return record
