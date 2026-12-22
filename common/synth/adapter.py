"""Abstract adapter contract shared by all E1-E4 experiment harnesses."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence


@dataclass
class EvalResult:
    """Standardized result returned by Tier-0 (loop) and Tier-1 (held-out) oracles."""

    passed: bool
    metrics: dict[str, Any] = field(default_factory=dict)
    feedback: str = ""
    duration_sec: float = 0.0
    failure_class: str = "none"
    primary_objective: Optional[float] = None
    failure_taxonomy: list[str] = field(default_factory=list)
    constraint_findings: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "metrics": self.metrics,
            "feedback": self.feedback,
            "duration_sec": round(self.duration_sec, 4),
            "failure_class": self.failure_class,
            "primary_objective": self.primary_objective,
            "failure_taxonomy": list(self.failure_taxonomy),
            "constraint_findings": list(self.constraint_findings),
        }


@dataclass
class AuditResult:
    """Result of experiment-specific static anti-gaming checks (e.g. import bans, passthrough)."""

    ok: bool
    violations: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "violations": list(self.violations),
            "details": self.details,
        }


@dataclass
class FeedbackEntry:
    """Compact summary of a previous synthesis iteration passed into build_prompt."""

    phase: str
    iteration: int
    tier0_passed: bool
    static_audit_ok: bool
    failure_class: str
    feedback: str
    metrics: dict[str, Any] = field(default_factory=dict)
    primary_objective: Optional[float] = None
    audit_violations: list[str] = field(default_factory=list)


class ExperimentAdapter(ABC):
    """Exact interface every E1-E4 experiment adapter must implement.

    Required attributes (set in ``__init__`` or as properties):
      - ``experiment_id``: Short canonical experiment key (e.g. ``"specfs"``, ``"verus-kv"``,
        ``"maelstrom-kv"``, ``"cocoon"``).
      - ``arm_name``: Experimental arm / variant identifier (e.g. ``"i_gen"``, ``"arm_a"``,
        ``"e2_full"``).
      - ``workspace_dir``: Path to the directory the coding agent is permitted to edit.

    Optional customization points:
      - ``objective_direction``: ``"maximize"`` (default, e.g. throughput) or ``"minimize"``
        (e.g. p99 latency, rule count, LoC).
      - ``confinement_root``: Optional parent directory monitored for out-of-workspace writes.
      - ``allowed_writable_roots()``: Override if the agent may write to multiple paths.
      - ``is_better(candidate, incumbent)``: Override for custom Phase-2 improvement logic.
      - ``measure_footprint(workspace_dir)``: Return LoC & abstraction-collapse metrics for
        ``summary.json`` and ``common/eval/aggregate.py``.
    """

    experiment_id: str
    arm_name: str
    workspace_dir: Path
    objective_direction: str = "maximize"
    confinement_root: Optional[Path] = None

    def allowed_writable_roots(self) -> list[Path]:
        """Directories the agent is allowed to modify during a synthesis turn."""
        return [Path(self.workspace_dir).resolve()]

    @abstractmethod
    def readonly_manifest_paths(self) -> Sequence[Path]:
        """All boundary specs, harnesses, and Tier-0/Tier-1 oracle files/dirs to SHA-256 guard."""

    @abstractmethod
    def build_prompt(
        self,
        phase: str,
        iteration: int,
        feedback_history: Sequence[FeedbackEntry],
    ) -> str:
        """Construct the agent prompt for ``phase`` ('correctness' or 'optimize').

        MUST expose only exterior boundary B, Tier-0 feedback, and target workload —
        NEVER reference internals or held-out Tier-1 checks.
        """

    @abstractmethod
    def run_tier0(self, workspace_dir: Path) -> EvalResult:
        """Execute the fast in-loop Tier-0 oracle against ``workspace_dir``."""

    @abstractmethod
    def run_tier1(self, workspace_dir: Path) -> EvalResult:
        """Execute the held-out Tier-1 oracle against a frozen snapshot directory.

        NEVER called during the synthesis loop and NEVER shown to the agent prompt.
        """

    @abstractmethod
    def static_audit(self, workspace_dir: Path) -> AuditResult:
        """Run experiment-specific static anti-gaming checks on candidate code."""

    @abstractmethod
    def snapshot_artifact(self, workspace_dir: Path, out_dir: Path) -> Path:
        """Copy the candidate interior from ``workspace_dir`` into ``out_dir``.

        Invoked for both ``first_pass`` and ``best_opt``. Returns the snapshot root path.
        """

    def is_better(self, candidate: EvalResult, incumbent: EvalResult) -> bool:
        """Return True if a passing ``candidate`` strictly improves upon ``incumbent``."""
        if not candidate.passed:
            return False
        if not incumbent.passed:
            return True
        if candidate.primary_objective is None:
            return False
        if incumbent.primary_objective is None:
            return True
        if self.objective_direction == "minimize":
            return candidate.primary_objective < incumbent.primary_objective
        return candidate.primary_objective > incumbent.primary_objective

    def measure_footprint(self, workspace_dir: Path) -> dict[str, Any]:
        """Compute lightweight fallback LoC metrics; adapters may override with tokei/custom stats."""
        root = Path(workspace_dir)
        code_exts = {
            ".c", ".h", ".cc", ".cpp", ".hpp", ".rs", ".go", ".py",
            ".java", ".cs", ".hs", ".ccn", ".bpl", ".sh",
        }
        impl_loc = 0
        num_files = 0
        if root.exists():
            for path in sorted(root.rglob("*")):
                if path.is_file() and path.suffix.lower() in code_exts:
                    num_files += 1
                    try:
                        with path.open("r", encoding="utf-8", errors="ignore") as fh:
                            impl_loc += sum(1 for line in fh if line.strip())
                    except OSError:
                        pass
        return {
            "spec_loc": None,
            "impl_loc": impl_loc,
            "layers_collapsed": None,
            "num_files": num_files,
        }


def load_adapter_class(spec: str) -> type[ExperimentAdapter]:
    """Resolve ``module.path:ClassName`` or ``path/to/adapter.py:ClassName``."""
    if ":" not in spec:
        raise ValueError(f"Adapter spec must have 'module:Class' format, got: {spec!r}")
    module_ref, class_name = spec.split(":", 1)
    if module_ref.endswith(".py") or "/" in module_ref:
        file_path = Path(module_ref).resolve()
        if not file_path.is_file():
            raise FileNotFoundError(f"Adapter file not found: {file_path}")
        mod_name = f"_whatlives_adapter_{abs(hash(str(file_path)))}"
        file_spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
        if file_spec is None or file_spec.loader is None:
            raise ImportError(f"Cannot load module spec from {file_path}")
        module = importlib.util.module_from_spec(file_spec)
        sys.modules[mod_name] = module
        file_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(module_ref)
    cls = getattr(module, class_name)
    if not isinstance(cls, type) or not issubclass(cls, ExperimentAdapter):
        raise TypeError(f"{spec!r} is not a subclass of ExperimentAdapter")
    return cls
