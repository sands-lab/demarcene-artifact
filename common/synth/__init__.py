"""Shared synthesis engine, adapter contract, anti-tamper guard, subprocess runner, and telemetry."""

from __future__ import annotations

import importlib
from typing import Any

from common.synth.adapter import (
    AuditResult,
    EvalResult,
    ExperimentAdapter,
    FeedbackEntry,
    load_adapter_class,
)
from common.synth.guard import (
    GuardCheckResult,
    ManifestGuard,
    ManifestTamperError,
    WorkspaceConfinementError,
    sha256_file,
)
from common.synth.proc import SubprocessResult, run_subprocess, terminate_process_group, wrap_srun
from common.synth.telemetry import ConstraintLedger, TelemetryWriter, workspace_content_hash

_RUNNER_EXPORTS = frozenset(
    {
        "ClaudeCliBackend",
        "GeminiNeonBackend",
        "LLMBackend",
        "LLMResponse",
        "MockBackend",
        "ResolvedModelConfig",
        "RunBudgets",
        "SynthesisRunner",
        "build_backend",
        "load_model_config",
    }
)


def __getattr__(name: str) -> Any:
    if name in _RUNNER_EXPORTS:
        mod = importlib.import_module("common.synth.runner")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AuditResult",
    "ClaudeCliBackend",
    "ConstraintLedger",
    "EvalResult",
    "ExperimentAdapter",
    "FeedbackEntry",
    "GeminiNeonBackend",
    "GuardCheckResult",
    "LLMBackend",
    "LLMResponse",
    "ManifestGuard",
    "ManifestTamperError",
    "MockBackend",
    "ResolvedModelConfig",
    "RunBudgets",
    "SubprocessResult",
    "SynthesisRunner",
    "TelemetryWriter",
    "WorkspaceConfinementError",
    "build_backend",
    "load_adapter_class",
    "load_model_config",
    "run_subprocess",
    "sha256_file",
    "terminate_process_group",
    "workspace_content_hash",
    "wrap_srun",
]
