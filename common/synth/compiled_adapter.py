"""Generic synthesis pipeline bridge driven by `boundaryc`-compiled boundary IR.

Compiles a `.dmc` contract + `grounding.toml` via `boundaryc compile` into
`compiled_boundary.json` (failing fast on any Appendix A.3 static/logical conflict),
seals prompts with the canonical contract & SHA-256 digest, drives Phase-1
feasibility strictly from the compiled guarantee list with `file:line` clause
attribution, and drives Phase-2 optimization strictly from the compiled objective.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from common.synth.adapter import (
    AuditResult,
    EvalResult,
    ExperimentAdapter,
    FeedbackEntry,
)
from common.synth.proc import run_subprocess

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SIBLING_COMPILER_DIR = REPO_ROOT.parent / "demarca"


class BoundaryCompileError(RuntimeError):
    """Raised when `boundaryc` rejects a boundary contract or grounding map."""

    def __init__(self, message: str, stderr: str = "", returncode: int = 1) -> None:
        super().__init__(message)
        self.stderr = stderr
        self.returncode = returncode


@dataclass
class ClauseEvaluation:
    """Per-guarantee Phase-1 evaluation record with exact `.dmc` source attribution."""

    guarantee_id: str
    source_boundary: str
    instance: Optional[str]
    file: str
    line: int
    col: int
    kind: str
    clause_text: str
    canonical_text: str
    symbols: list[str]
    passed: bool
    oracle_output: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def location(self) -> str:
        return f"{self.file}:{self.line}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "guarantee_id": self.guarantee_id,
            "source_boundary": self.source_boundary,
            "instance": self.instance,
            "file": self.file,
            "line": self.line,
            "col": self.col,
            "location": self.location,
            "kind": self.kind,
            "clause_text": self.clause_text,
            "canonical_text": self.canonical_text,
            "symbols": list(self.symbols),
            "passed": self.passed,
            "oracle_output": self.oracle_output,
            "details": dict(self.details),
        }


def find_boundaryc_binary(auto_build: bool = True) -> Path:
    """Locate the standalone `demarca` compiler binary (via env, $PATH, cargo bin, or sibling repo)."""
    for env_var in ("DEMARCA_BIN", "BOUNDARYC_BIN", "WHATLIVES_BOUNDARYC"):
        env_bin = os.environ.get(env_var, "").strip()
        if env_bin:
            p = Path(env_bin).resolve()
            if p.is_file():
                return p

    for bin_name in ("demarca", "boundaryc"):
        which = shutil.which(bin_name)
        if which:
            return Path(which).resolve()

    for bin_name in ("demarca", "boundaryc"):
        cargo_bin = Path.home() / ".cargo" / "bin" / bin_name
        if cargo_bin.is_file():
            return cargo_bin

    for rel in (
        SIBLING_COMPILER_DIR / "target" / "release" / "demarca",
        SIBLING_COMPILER_DIR / "target" / "debug" / "demarca",
    ):
        if rel.is_file():
            return rel

    if auto_build and (SIBLING_COMPILER_DIR / "Cargo.toml").is_file():
        for cmd in (
            ["cargo", "build", "--release", "--offline"],
            ["cargo", "build", "--release"],
        ):
            proc = subprocess.run(
                cmd,
                cwd=str(SIBLING_COMPILER_DIR),
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            if proc.returncode == 0:
                built = SIBLING_COMPILER_DIR / "target" / "release" / "demarca"
                if built.is_file():
                    return built

    raise FileNotFoundError(
        "Could not locate `demarca`. Install v0.2.0 via "
        "`cargo install --git https://github.com/demarca-lang/demarca --tag v0.2.0 --locked` "
        "or set DEMARCA_BIN."
    )


def compile_boundary(
    bnd_path: Path,
    grounding_path: Path,
    *,
    include_dirs: Sequence[Path] = (),
    target: Optional[str] = None,
    out_path: Optional[Path] = None,
    boundaryc_bin: Optional[Path] = None,
) -> tuple[dict[str, Any], Path]:
    """Run `boundaryc compile` and return `(compiled_ir_dict, compiled_json_path)`.

    Raises `BoundaryCompileError` immediately if `boundaryc` rejects the contract.
    """
    exe = boundaryc_bin or find_boundaryc_binary()
    bnd_abs = Path(bnd_path).resolve()
    gnd_abs = Path(grounding_path).resolve()

    own_tmp = out_path is None
    if out_path is None:
        fd, tmp_name = tempfile.mkstemp(prefix="compiled_boundary_", suffix=".json")
        os.close(fd)
        json_path = Path(tmp_name)
    else:
        json_path = Path(out_path).resolve()
        json_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [str(exe), "compile", str(bnd_abs)]
    for inc in include_dirs:
        cmd.extend(["-I", str(Path(inc).resolve())])
    cmd.extend(["--grounding", str(gnd_abs)])
    if target:
        cmd.extend(["--target", target])
    cmd.extend(["-o", str(json_path)])

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        if own_tmp:
            json_path.unlink(missing_ok=True)
        err_msg = (proc.stderr or proc.stdout or "boundaryc compile failed").strip()
        raise BoundaryCompileError(
            f"boundaryc rejected {bnd_abs.name}: {err_msg}",
            stderr=err_msg,
            returncode=proc.returncode,
        )

    ir = json.loads(json_path.read_text(encoding="utf-8"))
    return ir, json_path


def load_python_callable(spec: str) -> Callable[..., Any]:
    """Resolve `module.path:func` or `path/to/file.py:func` to a Python callable."""
    if ":" not in spec:
        raise ValueError(f"Oracle callable spec must be 'module:func', got {spec!r}")
    mod_ref, fn_name = spec.split(":", 1)
    if mod_ref.endswith(".py") or "/" in mod_ref:
        p = Path(mod_ref)
        if not p.is_absolute():
            p = (REPO_ROOT / p).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Oracle module file not found: {p}")
        mod_name = f"_whatlives_oracle_{abs(hash(str(p)))}"
        if mod_name in sys.modules:
            module = sys.modules[mod_name]
        else:
            fspec = importlib.util.spec_from_file_location(mod_name, str(p))
            if fspec is None or fspec.loader is None:
                raise ImportError(f"Cannot load oracle module from {p}")
            module = importlib.util.module_from_spec(fspec)
            sys.modules[mod_name] = module
            fspec.loader.exec_module(module)
    else:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        module = importlib.import_module(mod_ref)
    fn = getattr(module, fn_name)
    if not callable(fn):
        raise TypeError(f"{spec!r} is not callable")
    return fn


def _format_cmd_args(
    template: Sequence[str],
    *,
    workspace_dir: Path,
    arm_name: str,
    tier: int,
    guarantee_id: str = "",
    check: str = "",
    metric: str = "",
) -> list[str]:
    replacements = {
        "{repo_root}": str(REPO_ROOT),
        "{workspace}": str(Path(workspace_dir).resolve()),
        "{arm}": arm_name,
        "{tier}": str(tier),
        "{guarantee_id}": guarantee_id,
        "{check}": check,
        "{metric}": metric,
        "{python}": sys.executable,
    }
    out: list[str] = []
    for arg in template:
        val = str(arg)
        for k, v in replacements.items():
            val = val.replace(k, v)
        out.append(val)
    return out


class CompiledBoundaryAdapter(ExperimentAdapter):
    """ExperimentAdapter backed by a `boundaryc`-compiled JSON boundary IR.

    Subclasses can customize workspace seeding, static auditing, prompt framing,
    or suite execution context while inheriting fail-fast compilation, canonical
    SHA-256 contract sealing, strict Phase-1 guarantee conjunction with exact
    `file:line` attribution, and compiled Phase-2 objective evaluation.
    """

    def __init__(
        self,
        *,
        experiment_id: str,
        arm_name: str,
        bnd_path: Path,
        grounding_path: Path,
        workspace_dir: Path,
        include_dirs: Sequence[Path] = (),
        target: Optional[str] = None,
        compiled_ir_out: Optional[Path] = None,
        confinement_root: Optional[Path] = None,
        oracle_overrides: Optional[dict[str, Callable[..., Any]]] = None,
        extra_context: Optional[dict[str, Any]] = None,
    ) -> None:
        self.experiment_id = experiment_id
        self.arm_name = arm_name
        self.dmc_path = Path(bnd_path).resolve()
        self.grounding_path = Path(grounding_path).resolve()
        self.include_dirs = [Path(d).resolve() for d in include_dirs]
        self.target = target
        self.workspace_dir = Path(workspace_dir).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.confinement_root = Path(confinement_root).resolve() if confinement_root else None
        self.oracle_overrides = dict(oracle_overrides or {})
        self.extra_context = dict(extra_context or {})

        # Fail fast at initialization if boundaryc rejects the contract!
        self.compiled_ir, self.compiled_ir_path = compile_boundary(
            self.dmc_path,
            self.grounding_path,
            include_dirs=self.include_dirs,
            target=self.target,
            out_path=compiled_ir_out,
        )

        obj = self.compiled_ir.get("objective")
        if isinstance(obj, dict) and obj.get("direction") in ("minimize", "maximize"):
            self.objective_direction = str(obj["direction"])
        else:
            self.objective_direction = "minimize"

    @property
    def boundary_name(self) -> str:
        return str(self.compiled_ir["boundary"]["name"])

    @property
    def canonical_contract(self) -> str:
        return str(self.compiled_ir["canonical_contract"])

    @property
    def canonical_sha256(self) -> str:
        return str(self.compiled_ir["canonical_sha256"])

    @property
    def compiled_guarantees(self) -> list[dict[str, Any]]:
        return list(self.compiled_ir.get("guarantees") or [])

    @property
    def compiled_assumes(self) -> list[dict[str, Any]]:
        return list(self.compiled_ir.get("assumes") or [])

    @property
    def compiled_objective(self) -> Optional[dict[str, Any]]:
        obj = self.compiled_ir.get("objective")
        return dict(obj) if isinstance(obj, dict) else None

    def grounded_symbol_table(self) -> str:
        """Render the grounded symbol table from compiled IR for zero-drift prompts."""
        lines: list[str] = [
            "| Kind | Symbol | Grounded Meaning |",
            "|---|---|---|",
        ]
        seen: set[tuple[str, str]] = set()
        for a in self.compiled_assumes:
            for sym, bind in (a.get("bindings") or {}).items():
                if ("assume", sym) in seen:
                    continue
                seen.add(("assume", sym))
                desc = str(bind.get("description") or "").replace("|", "\\|")
                lines.append(f"| `assume` | `{sym}` | {desc} |")
        for g in self.compiled_guarantees:
            for sym, bind in (g.get("bindings") or {}).items():
                if ("guarantee", sym) in seen:
                    continue
                seen.add(("guarantee", sym))
                desc = str(bind.get("description") or "").replace("|", "\\|")
                lines.append(f"| `guarantee` | `{sym}` | {desc} |")
        obj = self.compiled_objective
        if obj:
            for term in obj.get("terms") or []:
                sym = str(term.get("symbol") or "")
                bind = term.get("binding") or {}
                if ("objective", sym) in seen:
                    continue
                seen.add(("objective", sym))
                desc = str(bind.get("description") or "").replace("|", "\\|")
                lines.append(f"| `objective` | `{sym}` | {desc} |")
        return "\n".join(lines)

    def render_sealed_contract_block(self) -> str:
        """Canonical SHA-256-sealed contract + grounded symbol table for prompts."""
        return (
            f"### Compiled Boundary Contract `{self.boundary_name}` "
            f"(canonical SHA-256: `{self.canonical_sha256}`)\n\n"
            f"```text\n{self.canonical_contract.strip()}\n```\n\n"
            f"### Grounded Exterior Symbol Table\n\n"
            f"{self.grounded_symbol_table()}\n"
        )

    def readonly_manifest_paths(self) -> Sequence[Path]:
        paths = [self.dmc_path, self.grounding_path]
        if self.compiled_ir_path.is_file():
            paths.append(self.compiled_ir_path)
        return paths

    def build_prompt(
        self,
        phase: str,
        iteration: int,
        feedback_history: Sequence[FeedbackEntry],
    ) -> str:
        obj = self.compiled_objective
        obj_desc = (
            f"{obj['direction']} `{obj['raw_text']}` ({obj['kind']})"
            if obj
            else "satisfy all hard guarantees"
        )
        if phase == "correctness":
            phase_block = (
                f"Phase 1 (Feasibility, iteration {iteration}): Satisfy ALL "
                f"{len(self.compiled_guarantees)} compiled guarantees below."
            )
        else:
            phase_block = (
                f"Phase 2 (Optimization, iteration {iteration}): Preserve ALL "
                f"{len(self.compiled_guarantees)} compiled guarantees while optimizing: {obj_desc}."
            )

        if not feedback_history:
            fb_block = "No prior iterations yet."
        else:
            fb_lines: list[str] = []
            for entry in feedback_history[-5:]:
                st = "PASS" if (entry.tier0_passed and entry.static_audit_ok) else "FAIL"
                fb_lines.append(
                    f"- [{entry.phase} iter {entry.iteration}] {st} "
                    f"(class={entry.failure_class}, obj={entry.primary_objective}): {entry.feedback}"
                )
            fb_block = "\n".join(fb_lines)

        return (
            f"# Synthesis Task: `{self.boundary_name}` (arm: `{self.arm_name}`)\n\n"
            f"{phase_block}\n\n"
            f"{self.render_sealed_contract_block()}\n"
            f"### Recent Feedback\n\n{fb_block}\n"
        )

    # ------------------------------------------------------------------
    # Oracle / Suite Dispatch
    # ------------------------------------------------------------------

    def _run_suite(
        self,
        suite_name: str,
        workspace_dir: Path,
        *,
        tier: int,
        suite_cache: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        if suite_name in suite_cache:
            return suite_cache[suite_name]

        suites = (self.compiled_ir.get("grounding") or {}).get("suites") or {}
        cfg = suites.get(suite_name)
        if not isinstance(cfg, dict):
            res = {
                "passed": False,
                "error": f"Unknown grounding suite `{suite_name}`",
                "checks": {},
                "metrics": {},
            }
            suite_cache[suite_name] = res
            return res

        ctx = {
            "experiment_id": self.experiment_id,
            "arm_name": self.arm_name,
            "boundary_name": self.boundary_name,
            "tier": tier,
            "suite_name": suite_name,
            "suite_params": dict(cfg.get("params") or {}),
            "assumes": self.compiled_assumes,
            **self.extra_context,
        }

        if suite_name in self.oracle_overrides:
            raw = self.oracle_overrides[suite_name](workspace_dir=workspace_dir, context=ctx)
            res = dict(raw) if isinstance(raw, dict) else {"passed": bool(raw), "checks": {}, "metrics": {}}
            suite_cache[suite_name] = res
            return res

        oracle_spec = cfg.get("oracle")
        cmd_tpl = cfg.get("command") or []
        if oracle_spec:
            fn = load_python_callable(str(oracle_spec))
            raw = fn(workspace_dir=workspace_dir, context=ctx)
            res = dict(raw) if isinstance(raw, dict) else {"passed": bool(raw), "checks": {}, "metrics": {}}
        elif cmd_tpl:
            cmd = _format_cmd_args(
                cmd_tpl,
                workspace_dir=workspace_dir,
                arm_name=self.arm_name,
                tier=tier,
            )
            timeout_sec = float(
                getattr(self, "tier0_timeout_sec" if tier == 0 else "tier1_timeout_sec", 180.0)
            )
            proc = run_subprocess(cmd, cwd=REPO_ROOT, timeout_sec=timeout_sec)
            res = self._parse_subprocess_json(proc.stdout, proc.stderr, proc.returncode, proc.timed_out)
        else:
            res = {
                "passed": False,
                "error": f"Suite `{suite_name}` has neither `oracle` nor `command`",
                "checks": {},
                "metrics": {},
            }

        suite_cache[suite_name] = res
        return res

    def _parse_subprocess_json(
        self,
        stdout: str,
        stderr: str,
        returncode: int,
        timed_out: bool,
    ) -> dict[str, Any]:
        if timed_out:
            return {
                "passed": False,
                "output": f"Oracle command timed out. stderr: {stderr[:400]}",
                "checks": {},
                "metrics": {},
                "failure_class": "timeout",
            }
        raw = stdout.strip()
        payload: Any = None
        if raw:
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                idx = raw.find("{")
                if idx != -1:
                    try:
                        payload = json.loads(raw[idx:])
                    except json.JSONDecodeError:
                        payload = None
        if isinstance(payload, dict):
            payload.setdefault("passed", returncode == 0)
            payload.setdefault("checks", {})
            payload.setdefault("metrics", {})
            return payload
        return {
            "passed": returncode == 0,
            "output": (raw or stderr or f"exit_code={returncode}")[:800],
            "checks": {},
            "metrics": {},
        }

    def _evaluate_single_guarantee(
        self,
        g: dict[str, Any],
        workspace_dir: Path,
        *,
        tier: int,
        suite_cache: dict[str, dict[str, Any]],
    ) -> ClauseEvaluation:
        gid = str(g["id"])
        bindings: dict[str, dict[str, Any]] = dict(g.get("bindings") or {})
        symbols: list[str] = list(g.get("symbols") or [])

        if not bindings:
            # Guarantee referencing only declared ports/state without extra symbol bindings:
            # check if an explicit override exists for gid, otherwise pass structurally.
            if gid in self.oracle_overrides:
                raw = self.oracle_overrides[gid](
                    workspace_dir=workspace_dir,
                    guarantee=g,
                    binding={},
                    suite_result=None,
                    context={"tier": tier, "arm_name": self.arm_name, **self.extra_context},
                )
                passed, output = self._coerce_check_outcome(raw)
                return self._make_clause_eval(g, passed=passed, output=output)
            return self._make_clause_eval(g, passed=True, output="no external symbol oracle required")

        all_passed = True
        outputs: list[str] = []
        details: dict[str, Any] = {}
        seen_checks: set[tuple[Optional[str], Optional[str], Optional[str]]] = set()

        for sym in symbols:
            bind = bindings.get(sym)
            if not isinstance(bind, dict):
                continue
            suite_name = bind.get("suite")
            oracle_spec = bind.get("oracle")
            cmd_tpl = bind.get("command") or []
            check_key = bind.get("check") or sym

            dedup_key = (suite_name, oracle_spec, check_key if not cmd_tpl else " ".join(cmd_tpl))
            if dedup_key in seen_checks:
                continue
            seen_checks.add(dedup_key)

            suite_res = (
                self._run_suite(str(suite_name), workspace_dir, tier=tier, suite_cache=suite_cache)
                if suite_name
                else None
            )

            ctx = {
                "experiment_id": self.experiment_id,
                "arm_name": self.arm_name,
                "boundary_name": self.boundary_name,
                "tier": tier,
                "symbol": sym,
                "check": check_key,
                "params": dict(bind.get("params") or {}),
                **self.extra_context,
            }

            if sym in self.oracle_overrides:
                raw = self.oracle_overrides[sym](
                    workspace_dir=workspace_dir,
                    guarantee=g,
                    binding=bind,
                    suite_result=suite_res,
                    context=ctx,
                )
                ok, msg = self._coerce_check_outcome(raw)
            elif oracle_spec:
                fn = load_python_callable(str(oracle_spec))
                raw = fn(
                    workspace_dir=workspace_dir,
                    guarantee=g,
                    binding=bind,
                    suite_result=suite_res,
                    context=ctx,
                )
                ok, msg = self._coerce_check_outcome(raw)
            elif cmd_tpl:
                cmd = _format_cmd_args(
                    cmd_tpl,
                    workspace_dir=workspace_dir,
                    arm_name=self.arm_name,
                    tier=tier,
                    guarantee_id=gid,
                    check=str(check_key),
                )
                timeout_sec = float(
                    getattr(self, "tier0_timeout_sec" if tier == 0 else "tier1_timeout_sec", 120.0)
                )
                proc = run_subprocess(cmd, cwd=REPO_ROOT, timeout_sec=timeout_sec)
                parsed = self._parse_subprocess_json(
                    proc.stdout, proc.stderr, proc.returncode, proc.timed_out
                )
                ok = bool(parsed.get("passed", False))
                msg = str(parsed.get("output") or parsed.get("feedback") or "")
            elif suite_res is not None:
                checks_map = suite_res.get("checks") or {}
                if check_key in checks_map:
                    entry = checks_map[check_key]
                    ok, msg = self._coerce_check_outcome(entry)
                else:
                    ok = bool(suite_res.get("passed", False))
                    msg = str(
                        suite_res.get("counterexample")
                        or suite_res.get("feedback")
                        or suite_res.get("error")
                        or ""
                    )
            else:
                ok = False
                msg = f"Guarantee symbol `{sym}` has no executable oracle, suite, or command binding"

            details[sym] = {"passed": ok, "output": msg}
            if not ok:
                all_passed = False
                if msg:
                    outputs.append(f"{sym}: {msg}")
                else:
                    outputs.append(f"{sym}: failed")

        return self._make_clause_eval(
            g,
            passed=all_passed,
            output="; ".join(outputs) if outputs else "ok",
            details=details,
        )

    def _make_clause_eval(
        self,
        g: dict[str, Any],
        *,
        passed: bool,
        output: str,
        details: Optional[dict[str, Any]] = None,
    ) -> ClauseEvaluation:
        return ClauseEvaluation(
            guarantee_id=str(g["id"]),
            source_boundary=str(g["source_boundary"]),
            instance=g.get("instance"),
            file=str(g["file"]),
            line=int(g["line"]),
            col=int(g["col"]),
            kind=str(g["kind"]),
            clause_text=str(g["raw_text"]),
            canonical_text=str(g["canonical_text"]),
            symbols=list(g.get("symbols") or []),
            passed=passed,
            oracle_output=output,
            details=details or {},
        )

    def _coerce_check_outcome(self, raw: Any) -> tuple[bool, str]:
        if isinstance(raw, bool):
            return raw, ""
        if isinstance(raw, dict):
            ok = bool(raw.get("passed", False))
            msg = str(
                raw.get("output")
                or raw.get("detail")
                or raw.get("counterexample")
                or raw.get("feedback")
                or raw.get("error")
                or ""
            )
            return ok, msg
        return bool(raw), str(raw)

    def _evaluate_objective(
        self,
        workspace_dir: Path,
        *,
        tier: int,
        suite_cache: dict[str, dict[str, Any]],
        all_metrics: dict[str, Any],
    ) -> tuple[Optional[float], Optional[list[float]], dict[str, float]]:
        obj = self.compiled_objective
        if not obj:
            return None, None, {}

        term_values: dict[str, float] = {}
        vector: list[float] = []
        weighted_acc = 0.0
        has_binding_weights = False
        binding_weighted_acc = 0.0

        for term in obj.get("terms") or []:
            sym = str(term["symbol"])
            weight = float(term.get("weight", 1.0))
            bind = term.get("binding") or {}
            suite_name = bind.get("suite")
            oracle_spec = bind.get("oracle")
            cmd_tpl = bind.get("command") or []
            metric_key = str(bind.get("metric") or sym)
            if bind.get("weight") is not None:
                has_binding_weights = True
            bweight = float(bind["weight"]) if bind.get("weight") is not None else weight

            val: Optional[float] = None
            suite_res = (
                self._run_suite(str(suite_name), workspace_dir, tier=tier, suite_cache=suite_cache)
                if suite_name
                else None
            )

            if sym in self.oracle_overrides:
                res = self.oracle_overrides[sym](
                    workspace_dir=workspace_dir,
                    term=term,
                    binding=bind,
                    suite_result=suite_res,
                    context={"tier": tier, "arm_name": self.arm_name, **self.extra_context},
                )
                if isinstance(res, dict):
                    val = float(res.get("value", res.get(metric_key, 0.0)))
                else:
                    val = float(res)
            elif oracle_spec:
                fn = load_python_callable(str(oracle_spec))
                res = fn(
                    workspace_dir=workspace_dir,
                    term=term,
                    binding=bind,
                    suite_result=suite_res,
                    context={"tier": tier, "arm_name": self.arm_name, **self.extra_context},
                )
                if isinstance(res, dict):
                    val = float(res.get("value", res.get(metric_key, 0.0)))
                else:
                    val = float(res)
            elif cmd_tpl:
                cmd = _format_cmd_args(
                    cmd_tpl,
                    workspace_dir=workspace_dir,
                    arm_name=self.arm_name,
                    tier=tier,
                    metric=metric_key,
                )
                proc = run_subprocess(cmd, cwd=REPO_ROOT, timeout_sec=120.0)
                parsed = self._parse_subprocess_json(
                    proc.stdout, proc.stderr, proc.returncode, proc.timed_out
                )
                if metric_key in parsed:
                    val = float(parsed[metric_key])
                elif metric_key in (parsed.get("metrics") or {}):
                    val = float(parsed["metrics"][metric_key])
                elif "value" in parsed:
                    val = float(parsed["value"])
            elif suite_res is not None:
                smetrics = suite_res.get("metrics") or {}
                if metric_key in smetrics:
                    val = float(smetrics[metric_key])
                elif metric_key in suite_res:
                    val = float(suite_res[metric_key])
            elif metric_key in all_metrics:
                val = float(all_metrics[metric_key])

            if val is None:
                return None, None, term_values

            term_values[sym] = val
            vector.append(val)
            weighted_acc += weight * val
            binding_weighted_acc += bweight * val

        kind = str(obj.get("kind", "scalar"))
        if kind == "scalar":
            primary = round(vector[0], 6) if vector else None
        elif kind == "weighted_sum":
            primary = round(weighted_acc, 6)
        else:
            # Lexicographic tuple: store exact vector; primary_objective is binding-weighted scalar if provided else first component
            primary = round(binding_weighted_acc if has_binding_weights else (vector[0] if vector else 0.0), 6)

        return primary, vector, term_values

    def evaluate_compiled(self, workspace_dir: Path, *, tier: int = 0) -> EvalResult:
        """Run Phase-1 guarantees (strict conjunction) and Phase-2 objective from compiled IR."""
        t0 = time.monotonic()
        suite_cache: dict[str, dict[str, Any]] = {}
        clause_evals: list[ClauseEvaluation] = []

        for g in self.compiled_guarantees:
            ev = self._evaluate_single_guarantee(
                g, workspace_dir, tier=tier, suite_cache=suite_cache
            )
            clause_evals.append(ev)

        passed_clauses = [c for c in clause_evals if c.passed]
        failed_clauses = [c for c in clause_evals if not c.passed]
        all_passed = len(failed_clauses) == 0

        merged_metrics: dict[str, Any] = {
            "boundary_name": self.boundary_name,
            "canonical_sha256": self.canonical_sha256,
            "guarantees_passed": len(passed_clauses),
            "guarantees_total": len(clause_evals),
        }
        for sname, sres in suite_cache.items():
            for k, v in (sres.get("metrics") or {}).items():
                merged_metrics[k] = v
            if sres.get("failure_class") and not all_passed:
                merged_metrics.setdefault("suite_failure_class", sres["failure_class"])

        primary_obj: Optional[float] = None
        if all_passed:
            primary_obj, obj_vec, term_vals = self._evaluate_objective(
                workspace_dir,
                tier=tier,
                suite_cache=suite_cache,
                all_metrics=merged_metrics,
            )
            if obj_vec is not None:
                merged_metrics["objective_vector"] = obj_vec
            if term_vals:
                merged_metrics["objective_terms"] = term_vals
            if primary_obj is not None:
                merged_metrics["primary_metric"] = primary_obj

        constraint_findings: list[dict[str, Any]] = []
        if failed_clauses:
            merged_metrics["clause_failures"] = [c.to_dict() for c in failed_clauses]
            fb_lines = [
                f"FAILED {len(failed_clauses)}/{len(clause_evals)} compiled guarantees "
                f"for `{self.boundary_name}` (sha256:{self.canonical_sha256[:12]}):"
            ]
            for fc in failed_clauses:
                inst = f" [{fc.instance}]" if fc.instance else ""
                fb_lines.append(
                    f"  - [{fc.guarantee_id}] {fc.location} ({fc.source_boundary}{inst}): "
                    f"`{fc.clause_text}` -> {fc.oracle_output}"
                )
                constraint_findings.append(
                    {
                        "category": "physics_blindness" if tier == 1 else "soundness",
                        "symptom": (
                            f"[{fc.guarantee_id}] {fc.location} ({fc.source_boundary}): "
                            f"{fc.clause_text} -> {fc.oracle_output}"
                        ),
                        "root_cause": fc.oracle_output,
                        "regression_ref": f"{fc.file}:{fc.line}#{fc.guarantee_id}",
                        "guarantee_id": fc.guarantee_id,
                        "source_boundary": fc.source_boundary,
                        "file": fc.file,
                        "line": fc.line,
                        "clause_text": fc.clause_text,
                        "metrics": dict(merged_metrics),
                    }
                )
            feedback = "\n".join(fb_lines)
            failure_class = str(
                merged_metrics.get("suite_failure_class")
                or ("physics_blindness" if tier == 1 else "correctness")
            )
        else:
            obj_str = f"{primary_obj:.4f}" if primary_obj is not None else "N/A"
            feedback = (
                f"PASSED {len(passed_clauses)}/{len(clause_evals)} compiled guarantees "
                f"for `{self.boundary_name}` (sha256:{self.canonical_sha256[:12]}), "
                f"objective={obj_str}."
            )
            failure_class = "none"

        return EvalResult(
            passed=all_passed,
            metrics=merged_metrics,
            feedback=feedback,
            duration_sec=time.monotonic() - t0,
            failure_class=failure_class,
            primary_objective=primary_obj,
            failure_taxonomy=[failure_class] if not all_passed and failure_class != "none" else [],
            constraint_findings=constraint_findings,
        )

    def run_tier0(self, workspace_dir: Path) -> EvalResult:
        return self.evaluate_compiled(workspace_dir, tier=0)

    def run_tier1(self, workspace_dir: Path) -> EvalResult:
        return self.evaluate_compiled(workspace_dir, tier=1)

    def static_audit(self, workspace_dir: Path) -> AuditResult:
        del workspace_dir
        return AuditResult(ok=True, violations=[], details={})

    def snapshot_artifact(self, workspace_dir: Path, out_dir: Path) -> Path:
        src = Path(workspace_dir).resolve()
        dst = Path(out_dir).resolve()
        if dst.exists():
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            src,
            dst,
            ignore=shutil.ignore_patterns("target", ".git", "__pycache__", "*.pyc", ".DS_Store"),
        )
        return dst

    def is_better(self, candidate: EvalResult, incumbent: EvalResult) -> bool:
        """Lexicographic feasibility-first comparison driven by compiled objective spec."""
        if not candidate.passed:
            return False
        if not incumbent.passed:
            return True

        obj = self.compiled_objective
        if obj and obj.get("kind") == "lexicographic":
            has_weights = any(
                (t.get("binding") or {}).get("weight") is not None
                for t in (obj.get("terms") or [])
            )
            if not has_weights:
                c_vec = candidate.metrics.get("objective_vector")
                i_vec = incumbent.metrics.get("objective_vector")
                if isinstance(c_vec, list) and isinstance(i_vec, list) and len(c_vec) == len(i_vec):
                    if self.objective_direction == "minimize":
                        return tuple(c_vec) < tuple(i_vec)
                    return tuple(c_vec) > tuple(i_vec)

        if candidate.primary_objective is None:
            return False
        if incumbent.primary_objective is None:
            return True
        if self.objective_direction == "minimize":
            return candidate.primary_objective < incumbent.primary_objective
        return candidate.primary_objective > incumbent.primary_objective
