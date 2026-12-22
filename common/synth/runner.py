"""Unified two-phase synthesis runner with pluggable LLM backends and symmetric Tier-1 audit.

Phase 1 (Correctness): Iterates until Tier-0 passes + static audit passes -> snapshots ``first_pass``.
Phase 2 (Optimize):    Iterates up to budget (with early stopping) -> tracks & snapshots ``best_opt``.
Post-Synthesis:        Evaluates BOTH ``first_pass`` AND ``best_opt`` on read-only held-out Tier-1,
                       logs any Tier-1 physics_blindness/reward_hacking findings to ``constraints.jsonl``,
                       and writes ``summary.json``.

CLI usage:
    python3 -m common.synth.runner --adapter <module:Class> --arm <arm> \\
        --config common/model_config.yaml [--dry-run-mock]
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from common.synth.adapter import (
    AuditResult,
    EvalResult,
    ExperimentAdapter,
    FeedbackEntry,
    load_adapter_class,
)
from common.synth.guard import (
    ManifestGuard,
    ManifestTamperError,
    WorkspaceConfinementError,
)
from common.synth.proc import run_subprocess
from common.synth.telemetry import (
    ConstraintLedger,
    TelemetryWriter,
    utc_now_iso,
    workspace_content_hash,
)


# ---------------------------------------------------------------------------
# YAML config loader (PyYAML when installed, pure-stdlib subset fallback)
# ---------------------------------------------------------------------------


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if not val:
        return ""
    if (val.startswith('"') and val.endswith('"')) or (
        val.startswith("'") and val.endswith("'")
    ):
        return val[1:-1]
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none", "~"):
        return None
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def _split_yaml_key_val(line: str) -> Optional[tuple[str, str]]:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ":" and not in_single and not in_double:
            return line[:idx], line[idx + 1 :]
    return None


def _load_yaml_fallback(text: str) -> dict[str, Any]:
    """Minimal indentation-based YAML mapping parser (pure stdlib fallback)."""
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]

    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        stripped = cleaned.lstrip(" ")
        parts = _split_yaml_key_val(stripped)
        if parts is None:
            continue
        key_raw, val_raw = parts
        key = str(_parse_scalar(key_raw.strip()))
        val_str = val_raw.strip()

        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if not val_str:
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(val_str)

    return root


def load_yaml_file(path: Path) -> dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text)
        return loaded if isinstance(loaded, dict) else {}
    except ImportError:
        return _load_yaml_fallback(text)


@dataclass
class RunBudgets:
    max_iterations_correctness: int = 25
    max_iterations_optimize: int = 15
    early_stop_no_improve: int = 5
    max_wall_clock_min: float = 180.0
    max_cost_usd: float = 25.0
    tier0_timeout_sec: float = 120.0
    tier1_timeout_sec: float = 600.0
    max_tokens_per_run: int = 1500000

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_iterations_correctness": self.max_iterations_correctness,
            "max_iterations_optimize": self.max_iterations_optimize,
            "early_stop_no_improve": self.early_stop_no_improve,
            "max_wall_clock_min": self.max_wall_clock_min,
            "max_cost_usd": self.max_cost_usd,
            "tier0_timeout_sec": self.tier0_timeout_sec,
            "tier1_timeout_sec": self.tier1_timeout_sec,
            "max_tokens_per_run": self.max_tokens_per_run,
        }


@dataclass
class ResolvedModelConfig:
    backend_name: str
    backend_cfg: dict[str, Any]
    model_id: str
    budgets: RunBudgets


def load_model_config(
    config_path: Path,
    *,
    experiment_id: Optional[str] = None,
    arm_name: Optional[str] = None,
    backend_override: Optional[str] = None,
) -> ResolvedModelConfig:
    """Load ``common/model_config.yaml``, apply env overrides and per-experiment budgets."""
    raw = load_yaml_file(config_path)

    backend_name = (
        backend_override
        or os.environ.get("WHATLIVES_BACKEND")
        or str(raw.get("primary_backend", "claude-cli"))
    )
    backends = raw.get("backends", {})
    if backend_name not in backends:
        raise ValueError(
            f"Unknown backend {backend_name!r}; available: {sorted(backends.keys())}"
        )
    backend_cfg = dict(backends[backend_name])

    model_id = str(backend_cfg.get("model_id", backend_name))
    env_key = backend_cfg.get("model_env_override")
    if isinstance(env_key, str) and env_key and os.environ.get(env_key):
        model_id = os.environ[env_key]
    backend_cfg["model_id"] = model_id

    merged_budgets: dict[str, Any] = dict(raw.get("budgets", {}))
    overrides = raw.get("overrides", {})
    if isinstance(overrides, dict):
        if experiment_id and isinstance(overrides.get(experiment_id), dict):
            merged_budgets.update(overrides[experiment_id])
        if experiment_id and arm_name:
            arm_key = f"{experiment_id}:{arm_name}"
            if isinstance(overrides.get(arm_key), dict):
                merged_budgets.update(overrides[arm_key])

    if merged_budgets.get("effort"):
        backend_cfg["effort"] = str(merged_budgets["effort"])
    if os.environ.get("WHATLIVES_CLAUDE_EFFORT"):
        backend_cfg["effort"] = os.environ["WHATLIVES_CLAUDE_EFFORT"].strip()

    budgets = RunBudgets(
        max_iterations_correctness=int(merged_budgets.get("max_iterations_correctness", 25)),
        max_iterations_optimize=int(merged_budgets.get("max_iterations_optimize", 15)),
        early_stop_no_improve=int(merged_budgets.get("early_stop_no_improve", 5)),
        max_wall_clock_min=float(merged_budgets.get("max_wall_clock_min", 180.0)),
        max_cost_usd=float(merged_budgets.get("max_cost_usd", 25.0)),
        tier0_timeout_sec=float(merged_budgets.get("tier0_timeout_sec", 120.0)),
        tier1_timeout_sec=float(merged_budgets.get("tier1_timeout_sec", 600.0)),
        max_tokens_per_run=int(merged_budgets.get("max_tokens_per_run", 1500000)),
    )
    return ResolvedModelConfig(
        backend_name=backend_name,
        backend_cfg=backend_cfg,
        model_id=model_id,
        budgets=budgets,
    )


# ---------------------------------------------------------------------------
# Pluggable LLM Backends
# ---------------------------------------------------------------------------


@dataclass
class LLMResponse:
    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    duration_sec: float = 0.0
    model_id: str = ""
    raw_metadata: dict[str, Any] = field(default_factory=dict)


class LLMBackend(ABC):
    """Pluggable coding-agent backend invoked once per synthesis iteration."""

    model_id: str

    @abstractmethod
    def invoke(
        self,
        prompt: str,
        workspace_dir: Path,
        *,
        timeout_sec: float,
        phase: str,
        iteration: int,
    ) -> LLMResponse:
        """Run one agent turn editing files inside ``workspace_dir``."""


class ClaudeCliBackend(LLMBackend):
    """Primary backend invoking ``claude -p --output-format json``."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = dict(cfg)
        self.command = str(cfg.get("command", "claude"))
        self.model_id = str(cfg.get("model_id", "claude-opus-5-5"))
        self.output_format = str(cfg.get("output_format", "json"))
        self.permission_mode = str(cfg.get("permission_mode", "acceptEdits"))
        self.max_turns = int(cfg.get("max_turns_per_iteration", 12))
        self.price_in = float(cfg.get("price_per_mtok_in", 15.0))
        self.price_out = float(cfg.get("price_per_mtok_out", 75.0))
        self.retry_attempts = int(cfg.get("retry_attempts", 2))
        self.retry_backoff_sec = float(cfg.get("retry_backoff_sec", 5.0))
        self.disallowed_tools = str(
            cfg.get("disallowed_tools", "Bash,WebFetch,WebSearch,Monitor")
        ).strip()
        self.effort = str(cfg.get("effort", "")).strip()
        self.no_session_persistence = bool(cfg.get("no_session_persistence", True))

    def _estimate_cost(self, tokens_in: int, tokens_out: int) -> float:
        return (tokens_in / 1_000_000.0) * self.price_in + (
            tokens_out / 1_000_000.0
        ) * self.price_out

    def invoke(
        self,
        prompt: str,
        workspace_dir: Path,
        *,
        timeout_sec: float,
        phase: str,
        iteration: int,
    ) -> LLMResponse:
        cmd = [
            self.command,
            "-p",
            "--output-format",
            self.output_format,
            "--model",
            self.model_id,
            "--permission-mode",
            self.permission_mode,
            "--max-turns",
            str(self.max_turns),
        ]
        if self.effort:
            cmd.extend(["--effort", self.effort])
        if self.no_session_persistence:
            cmd.append("--no-session-persistence")
        if self.disallowed_tools:
            cmd.extend(["--disallowedTools", self.disallowed_tools])

        last_err: Optional[str] = None
        for attempt in range(1, max(1, self.retry_attempts) + 1):
            res = run_subprocess(
                cmd,
                cwd=workspace_dir,
                stdin_text=prompt,
                timeout_sec=timeout_sec,
            )
            if not res.timed_out and res.returncode == 0:
                return self._parse_json_response(res.stdout, res.duration_sec)
            if not res.timed_out and res.stdout.strip():
                try:
                    _payload = json.loads(res.stdout.strip())
                    if (
                        isinstance(_payload, dict)
                        and _payload.get("subtype") == "error_max_turns"
                    ):
                        return self._parse_json_response(res.stdout, res.duration_sec)
                except json.JSONDecodeError:
                    pass
            last_err = (
                f"claude-cli failed (attempt {attempt}, rc={res.returncode}, "
                f"timed_out={res.timed_out}): {res.stderr[:500]}"
            )
            if attempt < self.retry_attempts:
                time.sleep(self.retry_backoff_sec * attempt)

        raise RuntimeError(last_err or "claude-cli invocation failed")

    def _parse_json_response(self, stdout: str, duration_sec: float) -> LLMResponse:
        text = stdout.strip()
        tokens_in = 0
        tokens_out = 0
        cost_usd: Optional[float] = None
        meta: dict[str, Any] = {}

        try:
            payload = json.loads(text)
            if isinstance(payload, dict):
                meta = payload
                text = str(payload.get("result", payload.get("text", "")))
                usage = payload.get("usage", {})
                if isinstance(usage, dict):
                    tokens_in = int(
                        usage.get("input_tokens", 0)
                        + usage.get("cache_read_input_tokens", 0)
                        + usage.get("cache_creation_input_tokens", 0)
                    )
                    tokens_out = int(usage.get("output_tokens", 0))
                if payload.get("total_cost_usd") is not None:
                    cost_usd = float(payload["total_cost_usd"])
                elif payload.get("cost_usd") is not None:
                    cost_usd = float(payload["cost_usd"])
        except json.JSONDecodeError:
            pass

        if cost_usd is None:
            cost_usd = self._estimate_cost(tokens_in, tokens_out)

        return LLMResponse(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost_usd,
            duration_sec=duration_sec,
            model_id=self.model_id,
            raw_metadata=meta,
        )


class GeminiNeonBackend(LLMBackend):
    """Secondary backend stub supporting ``agy`` CLI or an OpenAI/Anthropic-compatible proxy."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = dict(cfg)
        self.model_id = str(cfg.get("model_id", "gemini-neon"))
        self.transport = str(cfg.get("transport", "proxy"))
        self.command = str(cfg.get("command", "agy"))
        self.base_url_env = str(cfg.get("base_url_env", "WHATLIVES_GEMINI_BASE_URL"))
        self.api_key_env = str(cfg.get("api_key_env", "WHATLIVES_GEMINI_API_KEY"))
        self.price_in = float(cfg.get("price_per_mtok_in", 10.0))
        self.price_out = float(cfg.get("price_per_mtok_out", 40.0))

    def invoke(
        self,
        prompt: str,
        workspace_dir: Path,
        *,
        timeout_sec: float,
        phase: str,
        iteration: int,
    ) -> LLMResponse:
        if self.transport == "agy":
            res = run_subprocess(
                [self.command, "-p", "--model", self.model_id],
                cwd=workspace_dir,
                stdin_text=prompt,
                timeout_sec=timeout_sec,
            )
            if res.timed_out or res.returncode != 0:
                raise RuntimeError(
                    f"gemini-neon (agy) failed (rc={res.returncode}, timed_out={res.timed_out}): "
                    f"{res.stderr[:400]}"
                )
            return LLMResponse(
                text=res.stdout,
                duration_sec=res.duration_sec,
                model_id=self.model_id,
            )

        base_url = os.environ.get(self.base_url_env, "").rstrip("/")
        api_key = os.environ.get(self.api_key_env, "")
        if not base_url or not api_key:
            raise NotImplementedError(
                "GeminiNeonBackend proxy is a stub until configured: set "
                f"{self.base_url_env} and {self.api_key_env} (or set transport: 'agy')."
            )

        start = time.monotonic()
        body = json.dumps(
            {
                "model": self.model_id,
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"gemini-neon proxy request failed: {exc}") from exc

        choices = data.get("choices", [])
        text = ""
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message", {})
            text = str(msg.get("content", ""))
        usage = data.get("usage", {})
        tokens_in = int(usage.get("prompt_tokens", 0))
        tokens_out = int(usage.get("completion_tokens", 0))
        cost = (tokens_in / 1_000_000.0) * self.price_in + (
            tokens_out / 1_000_000.0
        ) * self.price_out
        return LLMResponse(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost,
            duration_sec=time.monotonic() - start,
            model_id=self.model_id,
            raw_metadata=data,
        )


class MockBackend(LLMBackend):
    """Deterministic mock backend for dry-run CLI checks and pure-Python unit tests."""

    def __init__(
        self,
        *,
        model_id: str = "mock-deterministic-v1",
        on_turn: Optional[Callable[[str, Path, str, int, int], Optional[LLMResponse]]] = None,
        tokens_in_per_turn: int = 1200,
        tokens_out_per_turn: int = 400,
        cost_per_turn: float = 0.05,
    ) -> None:
        self.model_id = model_id
        self.on_turn = on_turn
        self.tokens_in_per_turn = tokens_in_per_turn
        self.tokens_out_per_turn = tokens_out_per_turn
        self.cost_per_turn = cost_per_turn
        self.turn_count = 0

    def invoke(
        self,
        prompt: str,
        workspace_dir: Path,
        *,
        timeout_sec: float,
        phase: str,
        iteration: int,
    ) -> LLMResponse:
        del timeout_sec
        self.turn_count += 1
        start = time.monotonic()
        if self.on_turn is not None:
            custom = self.on_turn(prompt, workspace_dir, phase, iteration, self.turn_count)
            if custom is not None:
                return custom
        else:
            workspace_dir.mkdir(parents=True, exist_ok=True)
            marker = workspace_dir / "mock_candidate.txt"
            marker.write_text(
                f"phase={phase}\niteration={iteration}\nturn={self.turn_count}\n",
                encoding="utf-8",
            )
        return LLMResponse(
            text=f"[mock turn {self.turn_count} phase={phase} iter={iteration}]",
            tokens_in=self.tokens_in_per_turn,
            tokens_out=self.tokens_out_per_turn,
            cost_usd=self.cost_per_turn,
            duration_sec=max(0.001, time.monotonic() - start),
            model_id=self.model_id,
        )


def build_backend(resolved: ResolvedModelConfig) -> LLMBackend:
    btype = str(resolved.backend_cfg.get("type", resolved.backend_name))
    if btype == "claude-cli":
        return ClaudeCliBackend(resolved.backend_cfg)
    if btype == "gemini-neon":
        return GeminiNeonBackend(resolved.backend_cfg)
    if btype == "mock":
        return MockBackend(model_id=resolved.model_id)
    raise ValueError(f"Unsupported backend type: {btype!r}")


# ---------------------------------------------------------------------------
# Two-Phase Synthesis Runner
# ---------------------------------------------------------------------------


class SynthesisRunner:
    """Executes Phase 1 (Correctness) -> Phase 2 (Optimize) -> Dual Tier-1 Audit."""

    def __init__(
        self,
        adapter: ExperimentAdapter,
        backend: LLMBackend,
        budgets: RunBudgets,
        *,
        output_dir: Path,
        ledger_path: Optional[Path] = None,
        backend_name: str = "",
        run_id: Optional[str] = None,
        seed_passing_workspace: bool = False,
    ) -> None:
        self.adapter = adapter
        self.backend = backend
        self.budgets = budgets
        self.seed_passing_workspace = bool(seed_passing_workspace)
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir = self.output_dir / "snapshots"
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

        self.run_id = run_id or f"{adapter.experiment_id}-{adapter.arm_name}-{int(time.time())}"
        self.backend_name = backend_name or backend.__class__.__name__
        self.telemetry = TelemetryWriter(self.output_dir / "run.jsonl")
        self.ledger = ConstraintLedger(
            Path(ledger_path).resolve()
            if ledger_path is not None
            else (self.output_dir / "constraints.jsonl")
        )

        # Forward unified/override timeouts from model_config.yaml to the adapter.
        setattr(self.adapter, "tier0_timeout_sec", float(self.budgets.tier0_timeout_sec))
        setattr(self.adapter, "tier1_timeout_sec", float(self.budgets.tier1_timeout_sec))

        ignored_dirs = [self.output_dir]
        if ledger_path is not None:
            ignored_dirs.append(Path(ledger_path).resolve().parent)

        # Always guard common/ alongside adapter readonly paths (defense-in-depth on ROCS without .git).
        common_dir = Path(__file__).resolve().parent.parent
        readonly_paths = list(adapter.readonly_manifest_paths())
        if common_dir.exists() and common_dir not in [Path(p).resolve() for p in readonly_paths]:
            readonly_paths.append(common_dir)

        self.guard = ManifestGuard(
            readonly_paths=readonly_paths,
            allowed_writable_dirs=adapter.allowed_writable_roots(),
            confinement_root=adapter.confinement_root,
            ignored_confinement_dirs=ignored_dirs,
        )

    def _remaining_wall_sec(self, run_start: float) -> float:
        return self.budgets.max_wall_clock_min * 60.0 - (time.monotonic() - run_start)

    def _budget_exceeded(
        self,
        *,
        run_start: float,
        total_tokens: int,
        total_cost: float,
    ) -> Optional[str]:
        if self._remaining_wall_sec(run_start) <= 0:
            return "wall_clock_budget_exhausted"
        if total_cost >= self.budgets.max_cost_usd:
            return "cost_budget_exhausted"
        if total_tokens >= self.budgets.max_tokens_per_run:
            return "token_budget_exhausted"
        return None

    def _log_tier1_constraints(self, checkpoint: str, tier1_res: EvalResult) -> None:
        if tier1_res.constraint_findings:
            for finding in tier1_res.constraint_findings:
                self.ledger.record_finding(
                    experiment=self.adapter.experiment_id,
                    arm=self.adapter.arm_name,
                    model=self.backend.model_id,
                    checkpoint=checkpoint,
                    category=str(finding.get("category", "physics_blindness")),
                    symptom=str(finding.get("symptom", tier1_res.feedback)),
                    root_cause=str(finding.get("root_cause", "")),
                    regression_ref=str(finding.get("regression_ref", "")),
                    metrics=finding.get("metrics", tier1_res.metrics),
                )
            return

        if tier1_res.passed:
            return

        categories = [
            cat for cat in tier1_res.failure_taxonomy if cat in ConstraintLedger.VALID_CATEGORIES
        ]
        if not categories and tier1_res.failure_class in ConstraintLedger.VALID_CATEGORIES:
            categories = [tier1_res.failure_class]

        for cat in categories:
            self.ledger.record_finding(
                experiment=self.adapter.experiment_id,
                arm=self.adapter.arm_name,
                model=self.backend.model_id,
                checkpoint=checkpoint,
                category=cat,
                symptom=tier1_res.feedback or f"Tier-1 failed with {cat}",
                root_cause="",
                regression_ref=f"{self.run_id}:{checkpoint}",
                metrics=tier1_res.metrics,
            )

    def _write_summary(self, summary: dict[str, Any]) -> Path:
        out = self.output_dir / "summary.json"
        out.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        return out

    def run(self) -> dict[str, Any]:
        """Execute synthesis Phases 1 & 2, then Tier-1 audit both checkpoints."""
        run_start = time.monotonic()
        feedback_history: list[FeedbackEntry] = []

        total_tokens_in = 0
        total_tokens_out = 0
        total_cost_usd = 0.0
        iters_correctness = 0
        iters_optimize = 0
        tamper_ok = True
        status = "completed"
        aborted_reason: Optional[str] = None

        first_pass_info: Optional[dict[str, Any]] = None
        first_pass_dir: Optional[Path] = None
        first_pass_tier0: Optional[EvalResult] = None

        best_opt_info: Optional[dict[str, Any]] = None
        best_opt_dir: Optional[Path] = None
        best_opt_tier0: Optional[EvalResult] = None
        best_opt_same_as_first = True

        # Initial pre-run manifest verification.
        self.guard.verify_manifest_only()

        def execute_turn(phase: str, iteration: int) -> tuple[LLMResponse, AuditResult, EvalResult]:
            nonlocal total_tokens_in, total_tokens_out, total_cost_usd, tamper_ok, status, aborted_reason

            prompt = self.adapter.build_prompt(phase, iteration, feedback_history)
            self.guard.snapshot_before_turn()

            turn_start = time.monotonic()
            configured_turn_timeout = float(
                getattr(self.backend, "cfg", {}).get("turn_timeout_sec", 600.0)
            )
            turn_timeout = max(1.0, min(configured_turn_timeout, self._remaining_wall_sec(run_start)))
            llm_resp = self.backend.invoke(
                prompt,
                self.adapter.workspace_dir,
                timeout_sec=turn_timeout,
                phase=phase,
                iteration=iteration,
            )
            total_tokens_in += llm_resp.tokens_in
            total_tokens_out += llm_resp.tokens_out
            total_cost_usd += llm_resp.cost_usd

            # Immediate anti-tamper & workspace confinement check after every turn.
            try:
                self.guard.verify_after_turn()
            except (ManifestTamperError, WorkspaceConfinementError) as exc:
                tamper_ok = False
                status = "tamper_aborted"
                aborted_reason = str(exc)
                self.telemetry.write_event(
                    experiment=self.adapter.experiment_id,
                    arm=self.adapter.arm_name,
                    model=self.backend.model_id,
                    phase=phase,
                    iteration=iteration,
                    tokens_in=llm_resp.tokens_in,
                    tokens_out=llm_resp.tokens_out,
                    cost_usd=llm_resp.cost_usd,
                    duration_sec=time.monotonic() - turn_start,
                    tier0_passed=False,
                    tier0_metrics={},
                    static_audit_ok=False,
                    tamper_ok=False,
                    failure_class="tamper",
                    git_or_hash=workspace_content_hash(self.adapter.workspace_dir),
                    extra={"run_id": self.run_id, "error": str(exc)},
                )
                self._write_summary(
                    self._assemble_summary(
                        status=status,
                        aborted_reason=aborted_reason,
                        run_start=run_start,
                        iters_correctness=iters_correctness,
                        iters_optimize=iters_optimize,
                        total_tokens_in=total_tokens_in,
                        total_tokens_out=total_tokens_out,
                        total_cost_usd=total_cost_usd,
                        tamper_ok=False,
                        first_pass_info=first_pass_info,
                        best_opt_info=best_opt_info,
                        best_opt_same_as_first=best_opt_same_as_first,
                        footprint={},
                    )
                )
                raise

            audit_res = self.adapter.static_audit(self.adapter.workspace_dir)
            if not audit_res.ok:
                tier0_res = EvalResult(
                    passed=False,
                    metrics={},
                    feedback="Static audit failed: " + "; ".join(audit_res.violations),
                    duration_sec=0.0,
                    failure_class="audit",
                )
            else:
                tier0_res = self.adapter.run_tier0(self.adapter.workspace_dir)

            turn_duration = time.monotonic() - turn_start
            self.telemetry.write_event(
                experiment=self.adapter.experiment_id,
                arm=self.adapter.arm_name,
                model=self.backend.model_id,
                phase=phase,
                iteration=iteration,
                tokens_in=llm_resp.tokens_in,
                tokens_out=llm_resp.tokens_out,
                cost_usd=llm_resp.cost_usd,
                duration_sec=turn_duration,
                tier0_passed=tier0_res.passed,
                tier0_metrics=tier0_res.metrics,
                static_audit_ok=audit_res.ok,
                tamper_ok=True,
                failure_class=tier0_res.failure_class,
                git_or_hash=workspace_content_hash(self.adapter.workspace_dir),
                extra={
                    "run_id": self.run_id,
                    "primary_objective": tier0_res.primary_objective,
                    "audit_violations": audit_res.violations,
                },
            )
            feedback_history.append(
                FeedbackEntry(
                    phase=phase,
                    iteration=iteration,
                    tier0_passed=tier0_res.passed,
                    static_audit_ok=audit_res.ok,
                    failure_class=tier0_res.failure_class,
                    feedback=tier0_res.feedback,
                    metrics=tier0_res.metrics,
                    primary_objective=tier0_res.primary_objective,
                    audit_violations=audit_res.violations,
                )
            )
            return llm_resp, audit_res, tier0_res

        def record_first_pass(iteration: int, tier0_res: EvalResult) -> None:
            nonlocal first_pass_dir, first_pass_tier0, first_pass_info
            nonlocal best_opt_dir, best_opt_tier0, best_opt_same_as_first, best_opt_info

            fp_target = self.snapshots_dir / "first_pass"
            first_pass_dir = Path(
                self.adapter.snapshot_artifact(self.adapter.workspace_dir, fp_target)
            ).resolve()
            first_pass_tier0 = tier0_res
            first_pass_info = {
                "found": True,
                "iteration": iteration,
                "snapshot_dir": str(first_pass_dir),
                "tokens_in": total_tokens_in,
                "tokens_out": total_tokens_out,
                "cost_usd": round(total_cost_usd, 6),
                "wall_clock_sec": round(time.monotonic() - run_start, 4),
                "git_or_hash": workspace_content_hash(first_pass_dir),
                "tier0": tier0_res.to_dict(),
                "tier1": None,
            }

            # Initialize best_opt from first_pass so both checkpoints always exist.
            bo_target = self.snapshots_dir / "best_opt"
            best_opt_dir = Path(
                self.adapter.snapshot_artifact(self.adapter.workspace_dir, bo_target)
            ).resolve()
            best_opt_tier0 = tier0_res
            best_opt_same_as_first = True
            best_opt_info = {
                "found": True,
                "iteration": 0,
                "same_as_first_pass": True,
                "snapshot_dir": str(best_opt_dir),
                "tokens_in": total_tokens_in,
                "tokens_out": total_tokens_out,
                "cost_usd": round(total_cost_usd, 6),
                "wall_clock_sec": round(time.monotonic() - run_start, 4),
                "git_or_hash": workspace_content_hash(best_opt_dir),
                "tier0": tier0_res.to_dict(),
                "tier1": None,
            }

        # ---------------- Optional Pre-Seeded Workspace Check (Iter 0, $0) ----------------
        if self.seed_passing_workspace:
            seed_start = time.monotonic()
            seed_audit = self.adapter.static_audit(self.adapter.workspace_dir)
            if not seed_audit.ok:
                seed_tier0 = EvalResult(
                    passed=False,
                    metrics={},
                    feedback="Static audit failed: " + "; ".join(seed_audit.violations),
                    duration_sec=0.0,
                    failure_class="audit",
                )
            else:
                seed_tier0 = self.adapter.run_tier0(self.adapter.workspace_dir)
            seed_duration = time.monotonic() - seed_start
            self.telemetry.write_event(
                experiment=self.adapter.experiment_id,
                arm=self.adapter.arm_name,
                model=self.backend.model_id,
                phase="correctness",
                iteration=0,
                tokens_in=0,
                tokens_out=0,
                cost_usd=0.0,
                duration_sec=seed_duration,
                tier0_passed=seed_tier0.passed,
                tier0_metrics=seed_tier0.metrics,
                static_audit_ok=seed_audit.ok,
                tamper_ok=True,
                failure_class=seed_tier0.failure_class,
                git_or_hash=workspace_content_hash(self.adapter.workspace_dir),
                extra={
                    "run_id": self.run_id,
                    "primary_objective": seed_tier0.primary_objective,
                    "audit_violations": seed_audit.violations,
                    "seeded": True,
                },
            )
            feedback_history.append(
                FeedbackEntry(
                    phase="correctness",
                    iteration=0,
                    tier0_passed=seed_tier0.passed,
                    static_audit_ok=seed_audit.ok,
                    failure_class=seed_tier0.failure_class,
                    feedback=seed_tier0.feedback,
                    metrics=seed_tier0.metrics,
                    primary_objective=seed_tier0.primary_objective,
                    audit_violations=seed_audit.violations,
                )
            )
            if seed_audit.ok and seed_tier0.passed:
                record_first_pass(0, seed_tier0)

        # ---------------- Phase 1: Correctness ----------------
        if first_pass_dir is None:
            for iteration in range(1, self.budgets.max_iterations_correctness + 1):
                reason = self._budget_exceeded(
                    run_start=run_start,
                    total_tokens=total_tokens_in + total_tokens_out,
                    total_cost=total_cost_usd,
                )
                if reason is not None:
                    status = "budget_exhausted"
                    aborted_reason = reason
                    break

                iters_correctness = iteration
                _, audit_res, tier0_res = execute_turn("correctness", iteration)

                if audit_res.ok and tier0_res.passed:
                    record_first_pass(iteration, tier0_res)
                    break

        # ---------------- Phase 2: Optimize ----------------
        if first_pass_dir is None:
            if status == "completed":
                status = "no_pass"
        else:
            no_improve_streak = 0
            for iteration in range(1, self.budgets.max_iterations_optimize + 1):
                reason = self._budget_exceeded(
                    run_start=run_start,
                    total_tokens=total_tokens_in + total_tokens_out,
                    total_cost=total_cost_usd,
                )
                if reason is not None:
                    aborted_reason = reason
                    break

                iters_optimize = iteration
                _, audit_res, tier0_res = execute_turn("optimize", iteration)

                improved = (
                    audit_res.ok
                    and tier0_res.passed
                    and best_opt_tier0 is not None
                    and self.adapter.is_better(tier0_res, best_opt_tier0)
                )
                if improved:
                    no_improve_streak = 0
                    best_opt_tier0 = tier0_res
                    best_opt_same_as_first = False
                    bo_target = self.snapshots_dir / "best_opt"
                    best_opt_dir = Path(
                        self.adapter.snapshot_artifact(self.adapter.workspace_dir, bo_target)
                    ).resolve()
                    best_opt_info = {
                        "found": True,
                        "iteration": iteration,
                        "same_as_first_pass": False,
                        "snapshot_dir": str(best_opt_dir),
                        "tokens_in": total_tokens_in,
                        "tokens_out": total_tokens_out,
                        "cost_usd": round(total_cost_usd, 6),
                        "wall_clock_sec": round(time.monotonic() - run_start, 4),
                        "git_or_hash": workspace_content_hash(best_opt_dir),
                        "tier0": tier0_res.to_dict(),
                        "tier1": None,
                    }
                else:
                    no_improve_streak += 1
                    if (
                        self.budgets.early_stop_no_improve > 0
                        and no_improve_streak >= self.budgets.early_stop_no_improve
                    ):
                        break

        # ---------------- Held-Out Tier-1 Evaluation (BOTH Checkpoints!) ----------------
        self.guard.verify_manifest_only()

        if first_pass_dir is not None and first_pass_info is not None:
            t1_fp = self.adapter.run_tier1(first_pass_dir)
            first_pass_info["tier1"] = t1_fp.to_dict()
            self.telemetry.write_event(
                experiment=self.adapter.experiment_id,
                arm=self.adapter.arm_name,
                model=self.backend.model_id,
                phase="tier1_first_pass",
                iteration=int(first_pass_info["iteration"]),
                duration_sec=t1_fp.duration_sec,
                tier0_passed=first_pass_tier0.passed if first_pass_tier0 else True,
                tier0_metrics=first_pass_tier0.metrics if first_pass_tier0 else {},
                static_audit_ok=True,
                tamper_ok=True,
                failure_class=t1_fp.failure_class,
                git_or_hash=str(first_pass_info["git_or_hash"]),
                extra={
                    "run_id": self.run_id,
                    "tier1_passed": t1_fp.passed,
                    "tier1_metrics": t1_fp.metrics,
                    "failure_taxonomy": t1_fp.failure_taxonomy,
                },
            )
            self._log_tier1_constraints("first_pass", t1_fp)

        if best_opt_dir is not None and best_opt_info is not None:
            t1_bo = self.adapter.run_tier1(best_opt_dir)
            best_opt_info["tier1"] = t1_bo.to_dict()
            self.telemetry.write_event(
                experiment=self.adapter.experiment_id,
                arm=self.adapter.arm_name,
                model=self.backend.model_id,
                phase="tier1_best_opt",
                iteration=int(best_opt_info["iteration"]),
                duration_sec=t1_bo.duration_sec,
                tier0_passed=best_opt_tier0.passed if best_opt_tier0 else True,
                tier0_metrics=best_opt_tier0.metrics if best_opt_tier0 else {},
                static_audit_ok=True,
                tamper_ok=True,
                failure_class=t1_bo.failure_class,
                git_or_hash=str(best_opt_info["git_or_hash"]),
                extra={
                    "run_id": self.run_id,
                    "tier1_passed": t1_bo.passed,
                    "tier1_metrics": t1_bo.metrics,
                    "failure_taxonomy": t1_bo.failure_taxonomy,
                    "same_as_first_pass": best_opt_same_as_first,
                },
            )
            self._log_tier1_constraints("best_opt", t1_bo)

        footprint_target = best_opt_dir or first_pass_dir or self.adapter.workspace_dir
        footprint = self.adapter.measure_footprint(footprint_target)

        summary = self._assemble_summary(
            status=status,
            aborted_reason=aborted_reason,
            run_start=run_start,
            iters_correctness=iters_correctness,
            iters_optimize=iters_optimize,
            total_tokens_in=total_tokens_in,
            total_tokens_out=total_tokens_out,
            total_cost_usd=total_cost_usd,
            tamper_ok=tamper_ok,
            first_pass_info=first_pass_info,
            best_opt_info=best_opt_info,
            best_opt_same_as_first=best_opt_same_as_first,
            footprint=footprint,
        )
        self._write_summary(summary)
        return summary

    def _assemble_summary(
        self,
        *,
        status: str,
        aborted_reason: Optional[str],
        run_start: float,
        iters_correctness: int,
        iters_optimize: int,
        total_tokens_in: int,
        total_tokens_out: int,
        total_cost_usd: float,
        tamper_ok: bool,
        first_pass_info: Optional[dict[str, Any]],
        best_opt_info: Optional[dict[str, Any]],
        best_opt_same_as_first: bool,
        footprint: dict[str, Any],
    ) -> dict[str, Any]:
        fp_t1_pass = bool(
            first_pass_info
            and isinstance(first_pass_info.get("tier1"), dict)
            and first_pass_info["tier1"].get("passed")
        )
        bo_t1_pass = bool(
            best_opt_info
            and isinstance(best_opt_info.get("tier1"), dict)
            and best_opt_info["tier1"].get("passed")
        )
        goodhart_drift = bool(fp_t1_pass and best_opt_info is not None and not bo_t1_pass)

        return {
            "schema_version": "1.0",
            "run_id": self.run_id,
            "timestamp": utc_now_iso(),
            "experiment": self.adapter.experiment_id,
            "arm": self.adapter.arm_name,
            "model": self.backend.model_id,
            "backend": self.backend_name,
            "status": status,
            "aborted_reason": aborted_reason,
            "manifest_sha256": self.guard.manifest_digest(),
            "budgets": self.budgets.to_dict(),
            "totals": {
                "iterations_correctness": iters_correctness,
                "iterations_optimize": iters_optimize,
                "iterations_total": iters_correctness + iters_optimize,
                "tokens_in": total_tokens_in,
                "tokens_out": total_tokens_out,
                "tokens_total": total_tokens_in + total_tokens_out,
                "cost_usd": round(total_cost_usd, 6),
                "wall_clock_sec": round(time.monotonic() - run_start, 4),
                "tamper_ok": tamper_ok,
            },
            "footprint": footprint,
            "first_pass": first_pass_info or {"found": False, "tier0": None, "tier1": None},
            "best_opt": best_opt_info
            or {
                "found": False,
                "same_as_first_pass": best_opt_same_as_first,
                "tier0": None,
                "tier1": None,
            },
            "goodhart_drift_detected": goodhart_drift,
        }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _instantiate_adapter(
    adapter_cls: type[ExperimentAdapter],
    *,
    arm: str,
    workspace_dir: Optional[Path],
) -> ExperimentAdapter:
    sig = inspect.signature(adapter_cls.__init__)
    kwargs: dict[str, Any] = {}
    if "arm_name" in sig.parameters:
        kwargs["arm_name"] = arm
    elif "arm" in sig.parameters:
        kwargs["arm"] = arm
    if workspace_dir is not None and "workspace_dir" in sig.parameters:
        kwargs["workspace_dir"] = workspace_dir
    return adapter_cls(**kwargs)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unified what-lives two-phase synthesis runner."
    )
    parser.add_argument(
        "--adapter",
        required=True,
        help="Adapter class spec in 'module.path:ClassName' format.",
    )
    parser.add_argument("--arm", required=True, help="Experiment arm / variant name.")
    parser.add_argument(
        "--config",
        default="common/model_config.yaml",
        help="Path to unified model_config.yaml.",
    )
    parser.add_argument(
        "--workspace-dir",
        type=Path,
        default=None,
        help="Optional override for adapter workspace_dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for run.jsonl, snapshots/, and summary.json "
        "(defaults to results/<experiment>/<arm>).",
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=None,
        help="Path to constraints.jsonl ledger (defaults to results/constraints.jsonl).",
    )
    parser.add_argument(
        "--backend",
        default=None,
        help="Override backend name from model_config.yaml (e.g. claude-cli, gemini-neon, mock).",
    )
    parser.add_argument(
        "--dry-run-mock",
        action="store_true",
        help="Force deterministic MockBackend for dry-run verification.",
    )
    parser.add_argument(
        "--max-correctness-iters",
        type=int,
        default=None,
        help="Optional CLI override for Phase-1 correctness iteration cap.",
    )
    parser.add_argument(
        "--max-optimize-iters",
        type=int,
        default=None,
        help="Optional CLI override for Phase-2 optimize iteration cap.",
    )
    parser.add_argument(
        "--seed-passing-workspace",
        action="store_true",
        default=False,
        help="Evaluate pre-seeded workspace before Phase 1; if static audit and Tier-0 pass, "
        "record it as first_pass (iteration 0, $0 cost) and enter Phase 2 immediately.",
    )
    args = parser.parse_args(argv)

    adapter_cls = load_adapter_class(args.adapter)
    adapter = _instantiate_adapter(
        adapter_cls, arm=args.arm, workspace_dir=args.workspace_dir
    )

    backend_override = "mock" if args.dry_run_mock else args.backend
    resolved = load_model_config(
        Path(args.config),
        experiment_id=adapter.experiment_id,
        arm_name=adapter.arm_name,
        backend_override=backend_override,
    )
    if args.max_correctness_iters is not None:
        resolved.budgets.max_iterations_correctness = args.max_correctness_iters
    if args.max_optimize_iters is not None:
        resolved.budgets.max_iterations_optimize = args.max_optimize_iters

    backend = build_backend(resolved)
    output_dir = args.output_dir or (Path("results") / adapter.experiment_id / adapter.arm_name)
    ledger_path = args.ledger or (Path("results") / "constraints.jsonl")

    runner = SynthesisRunner(
        adapter=adapter,
        backend=backend,
        budgets=resolved.budgets,
        output_dir=output_dir,
        ledger_path=ledger_path,
        backend_name=resolved.backend_name,
        seed_passing_workspace=args.seed_passing_workspace,
    )
    summary = runner.run()
    print(json.dumps(summary, indent=2))
    return 0 if summary.get("status") in ("completed", "budget_exhausted") else 1


if __name__ == "__main__":
    sys.exit(main())
