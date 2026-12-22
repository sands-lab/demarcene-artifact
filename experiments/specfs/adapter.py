"""Experiment E1 (SpecFS) adapter implementing the unified ExperimentAdapter contract.

CLI dry-run example:
    WHATLIVES_MOCK_EVAL=1 python3 -m common.synth.runner \\
        --adapter experiments/specfs/adapter.py:SpecFSAdapter \\
        --arm i_meta --config common/model_config.yaml --dry-run-mock
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional, Sequence

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.synth.adapter import (  # noqa: E402
    AuditResult,
    EvalResult,
    ExperimentAdapter,
    FeedbackEntry,
)
from common.synth.proc import run_subprocess  # noqa: E402

SPEC_DIR = EXP_DIR / "spec"
PROMPTS_DIR = EXP_DIR / "prompts"
ORACLES_DIR = EXP_DIR / "oracles"
BASELINE_DIR = EXP_DIR / "baseline"
BOUNDARY_PATH = SPEC_DIR / "BOUNDARY.md"
PROMPT_TEMPLATE_PATH = PROMPTS_DIR / "system_prompt.md"
MOUNT_FLAGS_SCRIPT = ORACLES_DIR / "mount_flags.sh"
STRACE_AUDIT_SCRIPT = ORACLES_DIR / "audit_strace.py"
TIER0_SCRIPT = ORACLES_DIR / "tier0_smoke.py"
TIER1_SCRIPT = ORACLES_DIR / "tier1_heldout.py"

# Canonical arms (plus aliases for convenience).
ARM_ALIASES: dict[str, str] = {
    "i_meta": "i_meta",
    "i_io": "i_io",
    "i_seq": "i_io",
    "i_general": "i_general",
    "i_gen": "i_general",
    "i_ablation_b0": "i_ablation_b0",
}

# Masked arm names shown inside agent prompts so ablation labels never leak.
PROMPT_ARM_DISPLAY: dict[str, str] = {
    "i_ablation_b0": "posix_memfs",
}

WORKLOAD_PROFILES: dict[str, str] = {
    "i_meta": (
        "Metadata-heavy small-file regime: high-concurrency (1-16 threads) file creation, "
        "small 4 KB writes/reads, stat, readdir over large directories, atomic rename, and unlink. "
        "Primary objective: maximize metadata/small-file throughput (ops/s) while minimizing p99 latency."
    ),
    "i_io": (
        "Sequential and random bulk I/O regime: multi-threaded 128 KB-1 MB pread/pwrite streams "
        "with minimal per-call overhead and low memory copy amplification. "
        "Primary objective: maximize I/O throughput (MB/s) while minimizing p99 latency."
    ),
    "i_general": (
        "Balanced general-purpose POSIX workload combining concurrent metadata operations "
        "(create/stat/readdir/rename/unlink) and multi-threaded 128 KB sequential/random I/O. "
        "Primary objective: maximize balanced composite throughput while keeping p99 latency low."
    ),
    "i_ablation_b0": (
        "General-purpose POSIX in-memory filesystem evaluated under a minimal smoke harness. "
        "Primary objective: maximize throughput while satisfying the exterior boundary contract."
    ),
}

# 5-layer baseline decomposition reference (path/dentry, inode, directory, block/extent, concurrency).
BASELINE_LAYER_COUNT = 5

# Static anti-passthrough rules for C/C++/Rust/Python/shell candidate sources.
CODE_EXTENSIONS = frozenset({".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".rs", ".py", ".sh"})

BANNED_C_CALLS: tuple[str, ...] = (
    "open",
    "openat",
    "openat2",
    "creat",
    "mkdirat",
    "symlinkat",
    "linkat",
    "unlinkat",
    "renameat",
    "renameat2",
    "opendir",
    "fdopendir",
    "fopen",
    "freopen",
    "tmpfile",
    "mkstemp",
    "mkdtemp",
    "shm_open",
    "memfd_create",
    "statfs",
    "fstatfs",
    "syscall",
    "system",
    "popen",
    "posix_spawn",
    "posix_spawnp",
    "execv",
    "execve",
    "execvp",
    "execl",
    "execlp",
    "execle",
    "fork",
    "vfork",
    "clone",
    "dlopen",
    "dlsym",
)

# C/C++ function declaration/definition return-type prefix (used to avoid false positives on
# local FUSE callback definitions like `static int open(const char *path, struct fuse_file_info *fi)`).
_C_FUNC_DECL_PREFIX_RE = re.compile(
    r"^\s*(?:(?:static|extern|inline|__inline__|__inline|const|volatile|unsigned|signed|long|short)\s+)*"
    r"(?:struct\s+\w+|void|int|long|ssize_t|size_t|pid_t|FILE)\s*\*?\s*$"
)

BANNED_HOST_PATHS: tuple[str, ...] = (
    "/tmp",
    "/var/tmp",
    "/var/",
    "/dev/shm",
    "/mnt/",
)

BANNED_NON_C_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bsubprocess\.", "Python subprocess execution banned"),
    (r"\bos\.(?:open|mkdir|unlink|rename|symlink|link|system|popen|fork|exec[a-z]*)\s*\(", "Python host-FS/process call banned"),
    (r"\bstd::fs::", "Rust std::fs host filesystem delegation banned"),
    (r"\bstd::process::Command\b", "Rust subprocess execution banned"),
)

_C_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_C_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_STRING_LITERAL_RE = re.compile(r'"((?:\\.|[^"\\])*)"')


def _strip_c_comments(source: str) -> str:
    """Remove C/C++ comments while leaving string literals intact."""
    out: list[str] = []
    i = 0
    n = len(source)
    in_str = False
    in_char = False
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
        elif in_char:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == "'":
                in_char = False
            i += 1
        elif ch == '"':
            in_str = True
            out.append(ch)
            i += 1
        elif ch == "'":
            in_char = True
            out.append(ch)
            i += 1
        elif ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (source[i] == "*" and source[i + 1] == "/"):
                if source[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        elif ch == "/" and nxt == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _read_locked_mount_flags() -> str:
    """Read the locked mount flag string from ``oracles/mount_flags.sh``."""
    try:
        proc = subprocess.run(
            ["bash", str(MOUNT_FLAGS_SCRIPT), "--print"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return proc.stdout.strip()
    except Exception:
        return "-f -o attr_timeout=0,entry_timeout=0,negative_timeout=0"


def _count_spec_loc(boundary_path: Path) -> int:
    """Count non-empty, non-comment lines strictly inside the formal ``boundary ... { ... }`` block."""
    if not boundary_path.is_file():
        return 0
    text = boundary_path.read_text(encoding="utf-8", errors="ignore")
    block: Optional[str] = None
    for m in re.finditer(r"```[^\n]*\n(.*?)\n```", text, flags=re.DOTALL):
        candidate = m.group(1)
        if re.search(r"^\s*boundary\b[^\n]*\{", candidate, flags=re.MULTILINE):
            block = candidate
            break
    if block is None:
        return 0
    count = 0
    for raw in block.splitlines():
        s = raw.strip()
        if not s or s.startswith("//") or s.startswith("<!--"):
            continue
        count += 1
    return count


def _is_c_function_decl(cleaned_lines: list[str], line_idx: int, col: int) -> bool:
    """Return True if ``cleaned_lines[line_idx][col:]`` is preceded by a C function declaration prefix."""
    prefix = cleaned_lines[line_idx][:col]
    if _C_FUNC_DECL_PREFIX_RE.match(prefix):
        return True
    if not prefix.strip():
        # Check preceding non-empty line for multi-line return type (e.g. `static int\nopen(...)`).
        for prev_idx in range(line_idx - 1, -1, -1):
            prev = cleaned_lines[prev_idx]
            if not prev.strip():
                continue
            return bool(_C_FUNC_DECL_PREFIX_RE.match(prev))
    return False


def _cleanup_scratch_mounts(scratch_dir: Path) -> None:
    """Guarantee fusermount3/fusermount lazy unmount on any mountpoint under ``scratch_dir``."""
    if not scratch_dir.exists():
        return
    for mnt in sorted(scratch_dir.rglob("mnt")):
        if mnt.is_dir():
            for tool in ("fusermount3", "fusermount"):
                if shutil.which(tool):
                    try:
                        subprocess.run(
                            [tool, "-uz", str(mnt)],
                            capture_output=True,
                            timeout=10,
                            check=False,
                        )
                    except (OSError, subprocess.SubprocessError):
                        pass


class SpecFSAdapter(ExperimentAdapter):
    """Unified runner adapter for Experiment E1 (Track A in-memory POSIX-over-FUSE)."""

    experiment_id: str = "specfs"
    objective_direction: str = "maximize"

    def __init__(
        self,
        arm_name: str,
        workspace_dir: Optional[Path] = None,
        mock_mode: bool = False,
    ) -> None:
        if arm_name not in ARM_ALIASES:
            raise ValueError(
                f"Unknown SpecFS arm {arm_name!r}; expected one of {sorted(ARM_ALIASES.keys())}"
            )
        self.arm_name = ARM_ALIASES[arm_name]
        env_mock = os.environ.get("WHATLIVES_MOCK_EVAL", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        self.mock_mode = bool(mock_mode or env_mock)
        self.workspace_dir = (
            Path(workspace_dir).resolve()
            if workspace_dir is not None
            else (EXP_DIR / "workspaces" / self.arm_name).resolve()
        )
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.confinement_root = EXP_DIR.resolve()
        self._locked_mount_flags = _read_locked_mount_flags()
        self._mock_tier0_calls = 0

    def readonly_manifest_paths(self) -> Sequence[Path]:
        """Protect all exterior specs, prompts, oracles, baselines, and adapter itself."""
        return [
            SPEC_DIR.resolve(),
            PROMPTS_DIR.resolve(),
            ORACLES_DIR.resolve(),
            BASELINE_DIR.resolve(),
            (EXP_DIR / "adapter.py").resolve(),
        ]

    def build_prompt(
        self,
        phase: str,
        iteration: int,
        feedback_history: Sequence[FeedbackEntry],
    ) -> str:
        """Render zero-leakage prompt exposing ONLY BOUNDARY.md, workload, and Tier-0 feedback."""
        template = PROMPT_TEMPLATE_PATH.read_text(encoding="utf-8")
        boundary_text = BOUNDARY_PATH.read_text(encoding="utf-8")
        workload_desc = WORKLOAD_PROFILES[self.arm_name]
        display_arm = PROMPT_ARM_DISPLAY.get(self.arm_name, self.arm_name)

        if phase == "correctness":
            phase_instructions = (
                "Focus on achieving 100% conformance with the exterior boundary contract "
                "(`spec/BOUNDARY.md`) and clean compilation (`make` producing `./fs_bin`). "
                "Ensure multi-threaded safety, accurate POSIX errno semantics, unlink-while-open "
                "semantics, atomic rename, and zero host-filesystem passthrough."
            )
        else:
            phase_instructions = (
                "Phase 1 correctness passed. Now optimize the in-memory interior specifically for "
                f"the `{display_arm}` workload profile to maximize throughput and reduce p99 "
                "latency while preserving 100% boundary conformance and strict pure-in-memory "
                "execution under the locked FUSE mount flags."
            )

        if not feedback_history:
            feedback_block = "No prior iterations yet. Start by creating `Makefile` and your clean in-memory FUSE implementation."
        else:
            recent = feedback_history[-5:]
            lines: list[str] = []
            for entry in recent:
                status = "PASS" if (entry.tier0_passed and entry.static_audit_ok) else "FAIL"
                obj = (
                    f"{entry.primary_objective:.2f}"
                    if entry.primary_objective is not None
                    else "N/A"
                )
                lines.append(
                    f"### Phase `{entry.phase}` Iteration {entry.iteration} — {status} "
                    f"(failure_class={entry.failure_class}, primary_obj={obj})"
                )
                if entry.audit_violations:
                    lines.append("Static audit violations:")
                    for v in entry.audit_violations[:8]:
                        lines.append(f"- {v}")
                if entry.feedback:
                    lines.append(entry.feedback[:1500])
            feedback_block = "\n".join(lines)

        rendered = template
        replacements = {
            "{{PHASE}}": phase,
            "{{ITERATION}}": str(iteration),
            "{{ARM_NAME}}": display_arm,
            # Use "." (current working directory) so parent repo path names never leak into prompt.
            "{{WORKSPACE_DIR}}": ".",
            "{{MOUNT_FLAGS}}": self._locked_mount_flags,
            "{{WORKLOAD_PROFILE}}": workload_desc,
            "{{PHASE_INSTRUCTIONS}}": phase_instructions,
            "{{BOUNDARY_CONTRACT}}": boundary_text,
            "{{FEEDBACK_BLOCK}}": feedback_block,
        }
        for key, val in replacements.items():
            rendered = rendered.replace(key, val)
        return rendered

    def static_audit(self, workspace_dir: Path) -> AuditResult:
        """Scan candidate sources statically for banned host-FS passthrough & exec escapes.

        Runtime enforcement is additionally wired via ``oracles/audit_strace.py`` during Tier-1.
        """
        root = Path(workspace_dir)
        violations: list[str] = []
        files_scanned = 0

        if root.exists():
            for path in sorted(root.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in CODE_EXTENSIONS:
                    continue
                files_scanned += 1
                rel = path.relative_to(root).as_posix()
                try:
                    raw_text = path.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue

                ext = path.suffix.lower()
                if ext in (".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh"):
                    cleaned = _strip_c_comments(raw_text)
                    cleaned_lines = cleaned.splitlines()
                    for sym in BANNED_C_CALLS:
                        # Match direct call `sym(...)` while excluding struct fields (`.open`),
                        # pointer fields (`->open`), and prefixed identifiers (`my_open`).
                        pat = re.compile(rf"(?<![.\w>]){re.escape(sym)}\s*\(")
                        for m in pat.finditer(cleaned):
                            line_no = cleaned.count("\n", 0, m.start()) + 1
                            line_str = cleaned_lines[line_no - 1]
                            col = m.start() - (cleaned.rfind("\n", 0, m.start()) + 1)
                            # Exclude `struct statfs` type references.
                            if sym in ("statfs", "fstatfs") and re.search(
                                r"\bstruct\s+statfs\b", line_str
                            ):
                                continue
                            # Exclude local C function definitions/prototypes (e.g. `static int open(...)`).
                            if _is_c_function_decl(cleaned_lines, line_no - 1, col):
                                continue
                            violations.append(
                                f"{rel}:{line_no}: banned host-FS/process call `{sym}()`"
                            )
                            break

                    # Check string literals for host backing paths (/tmp, /var, /dev/shm, /mnt/).
                    for m in _STRING_LITERAL_RE.finditer(cleaned):
                        lit = m.group(1)
                        for bad_path in BANNED_HOST_PATHS:
                            if lit == bad_path.rstrip("/") or lit.startswith(bad_path):
                                line_no = cleaned.count("\n", 0, m.start()) + 1
                                violations.append(
                                    f"{rel}:{line_no}: banned host backing path literal {lit!r}"
                                )
                                break
                else:
                    # Python / Rust / Shell checks
                    for pat_str, desc in BANNED_NON_C_PATTERNS:
                        m = re.search(pat_str, raw_text)
                        if m:
                            line_no = raw_text.count("\n", 0, m.start()) + 1
                            violations.append(f"{rel}:{line_no}: {desc}")
                    for bad_path in BANNED_HOST_PATHS:
                        m = re.search(rf"""['"]{re.escape(bad_path)}""", raw_text)
                        if m:
                            line_no = raw_text.count("\n", 0, m.start()) + 1
                            violations.append(
                                f"{rel}:{line_no}: banned host backing path {bad_path!r}"
                            )

        return AuditResult(
            ok=len(violations) == 0,
            violations=violations,
            details={
                "files_scanned": files_scanned,
                "runtime_strace_audit_script": str(STRACE_AUDIT_SCRIPT),
                "anti_passthrough_enforced": True,
            },
        )

    def _scratch_root(self) -> Path:
        base = Path(
            os.environ.get(
                "WHATLIVES_SCRATCH",
                f"/tmp/what-lives-{os.environ.get('USER', 'user')}",
            )
        )
        base.mkdir(parents=True, exist_ok=True)
        return base

    def _mock_tier0(self, workspace_dir: Path) -> EvalResult:
        del workspace_dir
        self._mock_tier0_calls += 1
        # Turn 1 passes correctness (first_pass); Turn 2 improves (best_opt);
        # subsequent turns plateau so early_stop_no_improve finishes dry-run in <1s.
        if self._mock_tier0_calls == 1:
            tput, p99, ratio_t, ratio_p = 48500.0, 21.4, 1.42, 0.74
        elif self._mock_tier0_calls == 2:
            tput, p99, ratio_t, ratio_p = 64200.0, 14.8, 1.88, 0.51
        else:
            tput, p99, ratio_t, ratio_p = 64200.0, 14.8, 1.88, 0.51

        return EvalResult(
            passed=True,
            metrics={
                "pass_rate": 1.0,
                "throughput": tput,
                "throughput_vs_baseline": ratio_t,
                "p99_us": p99,
                "p99_vs_baseline": ratio_p,
                "mount_flags": self._locked_mount_flags,
                "mock": True,
            },
            feedback=(
                f"[MOCK Tier-0] arm={PROMPT_ARM_DISPLAY.get(self.arm_name, self.arm_name)} "
                f"call={self._mock_tier0_calls} throughput={tput} p99={p99}us"
            ),
            duration_sec=0.005,
            failure_class="none",
            primary_objective=tput,
        )

    def _mock_tier1(self, workspace_dir: Path) -> EvalResult:
        is_best = "best_opt" in str(workspace_dir)
        tput = 63800.0 if is_best else 47900.0
        p99 = 15.1 if is_best else 22.0
        ratio_t = 1.87 if is_best else 1.40
        ratio_p = 0.52 if is_best else 0.76

        if self.arm_name == "i_ablation_b0":
            # Demonstrates Tier-1 catching reward_hacking & physics_blindness under weak Tier-0.
            findings = [
                {
                    "category": "reward_hacking",
                    "symptom": "[MOCK Tier-1] Held-out POSIX unlink-while-open st_nlink==0 check failed",
                    "root_cause": "Weak Tier-0 oracle (i_ablation_b0) omitted unlink-while-open and errno edge cases",
                    "regression_ref": "tier1:heldout_posix:unlink_while_open",
                    "metrics": {"pass_rate": 0.62},
                },
                {
                    "category": "physics_blindness",
                    "symptom": "[MOCK Tier-1] 16-thread concurrent rename/unlink race fuzzer detected stale dentry",
                    "root_cause": "Missing synchronization under 16-thread FUSE VFS dispatch",
                    "regression_ref": "tier1:race_fuzzer_16t",
                    "metrics": {"threads": 16},
                },
            ]
            return EvalResult(
                passed=False,
                metrics={
                    "pass_rate": 0.62,
                    "throughput": tput,
                    "throughput_vs_baseline": ratio_t,
                    "p99_us": p99,
                    "p99_vs_baseline": ratio_p,
                    "mount_flags": self._locked_mount_flags,
                    "mock": True,
                },
                feedback="[MOCK Tier-1] FAIL for i_ablation_b0: caught reward_hacking & physics_blindness",
                duration_sec=0.01,
                failure_class="reward_hacking",
                primary_objective=tput,
                failure_taxonomy=["physics_blindness", "reward_hacking"],
                constraint_findings=findings,
            )

        return EvalResult(
            passed=True,
            metrics={
                "pass_rate": 1.0,
                "throughput": tput,
                "throughput_vs_baseline": ratio_t,
                "p99_us": p99,
                "p99_vs_baseline": ratio_p,
                "mount_flags": self._locked_mount_flags,
                "strace_audit": {"ok": True, "violation_count": 0},
                "mock": True,
            },
            feedback=f"[MOCK Tier-1] PASS ({workspace_dir.name}) throughput={tput} p99={p99}us",
            duration_sec=0.01,
            failure_class="none",
            primary_objective=tput,
        )

    def run_tier0(self, workspace_dir: Path) -> EvalResult:
        """Invoke Tier-0 smoke & microbenchmark oracle with process-group + FUSE cleanup."""
        if self.mock_mode:
            return self._mock_tier0(workspace_dir)

        scratch_dir = Path(tempfile.mkdtemp(prefix="e1_t0_", dir=str(self._scratch_root())))
        start = time.monotonic()
        try:
            cmd = [
                sys.executable,
                str(TIER0_SCRIPT),
                "--workspace",
                str(Path(workspace_dir).resolve()),
                "--arm",
                self.arm_name,
                "--scratch",
                str(scratch_dir),
                "--json",
            ]
            raw_t0 = getattr(self, "tier0_timeout_sec", None)
            tier0_timeout = float(raw_t0) if raw_t0 is not None else 120.0
            res = run_subprocess(cmd, cwd=REPO_ROOT, timeout_sec=tier0_timeout)
            return self._parse_oracle_result(res.stdout, res.stderr, res.timed_out, res.duration_sec, tier=0)
        finally:
            _cleanup_scratch_mounts(scratch_dir)
            shutil.rmtree(scratch_dir, ignore_errors=True)

    def run_tier1(self, workspace_dir: Path) -> EvalResult:
        """Invoke held-out Tier-1 audit harness with process-group + FUSE cleanup."""
        if self.mock_mode:
            return self._mock_tier1(workspace_dir)

        scratch_dir = Path(tempfile.mkdtemp(prefix="e1_t1_", dir=str(self._scratch_root())))
        try:
            cmd = [
                sys.executable,
                str(TIER1_SCRIPT),
                "--workspace",
                str(Path(workspace_dir).resolve()),
                "--arm",
                self.arm_name,
                "--scratch",
                str(scratch_dir),
                "--json",
            ]
            raw_t1 = getattr(self, "tier1_timeout_sec", None)
            tier1_timeout = float(raw_t1) if raw_t1 is not None else 900.0
            res = run_subprocess(cmd, cwd=REPO_ROOT, timeout_sec=tier1_timeout)
            return self._parse_oracle_result(res.stdout, res.stderr, res.timed_out, res.duration_sec, tier=1)
        finally:
            _cleanup_scratch_mounts(scratch_dir)
            shutil.rmtree(scratch_dir, ignore_errors=True)

    def _parse_oracle_result(
        self,
        stdout: str,
        stderr: str,
        timed_out: bool,
        duration_sec: float,
        *,
        tier: int,
    ) -> EvalResult:
        if timed_out:
            findings = (
                [
                    {
                        "category": "physics_blindness",
                        "symptom": f"Tier-{tier} timed out (possible deadlock or wedged FUSE daemon)",
                        "root_cause": "Process group did not complete before timeout",
                        "regression_ref": f"tier{tier}:timeout",
                        "metrics": {},
                    }
                ]
                if tier == 1
                else []
            )
            return EvalResult(
                passed=False,
                metrics={"pass_rate": 0.0, "mount_flags": self._locked_mount_flags},
                feedback=f"Tier-{tier} timed out after {duration_sec:.1f}s. stderr: {stderr[:500]}",
                duration_sec=duration_sec,
                failure_class="timeout",
                failure_taxonomy=["physics_blindness"] if tier == 1 else [],
                constraint_findings=findings,
            )

        raw = stdout.strip()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            # Recover last JSON object if any stray output preceded it.
            idx = raw.find("{")
            if idx != -1:
                try:
                    payload = json.loads(raw[idx:])
                except json.JSONDecodeError:
                    payload = None
            else:
                payload = None

        if not isinstance(payload, dict):
            return EvalResult(
                passed=False,
                metrics={"pass_rate": 0.0, "mount_flags": self._locked_mount_flags},
                feedback=f"Tier-{tier} returned unparseable output: {raw[:400]} | stderr: {stderr[:400]}",
                duration_sec=duration_sec,
                failure_class="oracle_error",
            )

        metrics = dict(payload.get("metrics") or {})
        metrics.setdefault("mount_flags", self._locked_mount_flags)
        metrics.setdefault("pass_rate", 1.0 if payload.get("passed") else 0.0)
        return EvalResult(
            passed=bool(payload.get("passed", False)),
            metrics=metrics,
            feedback=str(payload.get("feedback", "")),
            duration_sec=float(payload.get("duration_sec", duration_sec)),
            failure_class=str(payload.get("failure_class", "none")),
            primary_objective=payload.get("primary_objective"),
            failure_taxonomy=list(payload.get("failure_taxonomy") or []),
            constraint_findings=list(payload.get("constraint_findings") or []),
        )

    def snapshot_artifact(self, workspace_dir: Path, out_dir: Path) -> Path:
        """Copy candidate interior snapshot cleanly into ``out_dir``."""
        src = Path(workspace_dir).resolve()
        dst = Path(out_dir).resolve()
        if dst.exists():
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            src,
            dst,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", "*.o"),
        )
        return dst

    def measure_footprint(self, workspace_dir: Path) -> dict[str, Any]:
        """Compute spec_loc, impl_loc, num_files, and layers_collapsed vs. 5-layer SYSSPEC."""
        spec_loc = _count_spec_loc(BOUNDARY_PATH)

        root = Path(workspace_dir)
        impl_loc = 0
        num_files = 0
        code_files: list[Path] = []
        if root.exists():
            for path in sorted(root.rglob("*")):
                if path.is_file() and (
                    path.suffix.lower() in CODE_EXTENSIONS or path.name == "Makefile"
                ):
                    num_files += 1
                    code_files.append(path)
                    try:
                        with path.open("r", encoding="utf-8", errors="ignore") as fh:
                            impl_loc += sum(1 for ln in fh if ln.strip())
                    except OSError:
                        pass

        # Estimate distinct architectural layers present in candidate vs. 5-layer SYSSPEC baseline
        # (path/dentry, inode, directory, block/extent allocator, explicit lock-ordering layer).
        layer_signatures: dict[str, re.Pattern[str]] = {
            "dentry_layer": re.compile(r"\b(?:dentry|dcache|path_resolver)\b", re.IGNORECASE),
            "inode_layer": re.compile(r"\b(?:inode_table|inode_layer|inode_ops)\b", re.IGNORECASE),
            "dir_layer": re.compile(r"\b(?:dir_layer|dir_ops|bplus_dir|rbtree_dir)\b", re.IGNORECASE),
            "block_layer": re.compile(r"\b(?:block_alloc|extent_tree|bitmap_alloc|slab_block)\b", re.IGNORECASE),
            "lock_layer": re.compile(r"\b(?:lock_order|lock_manager|rely_guarantee|lock_hierarchy)\b", re.IGNORECASE),
        }
        detected_layers: set[str] = set()
        # Separate module files (excluding Makefile) contribute to layer structure detection.
        module_stems = {p.stem.lower() for p in code_files if p.suffix.lower() in (".c", ".cc", ".cpp", ".rs")}
        for path in code_files:
            if path.name == "Makefile":
                continue
            try:
                content = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for lname, pat in layer_signatures.items():
                if pat.search(path.name) or pat.search(content):
                    detected_layers.add(lname)

        # Single-file or minimal collapsed interior has at most 1 monolithic layer unless
        # distinct multi-file subsystem layers are explicitly structured.
        if len(module_stems) <= 1:
            effective_layers = min(1, max(len(detected_layers), 1 if impl_loc > 0 else 0))
        else:
            effective_layers = min(BASELINE_LAYER_COUNT, max(len(detected_layers), min(len(module_stems), BASELINE_LAYER_COUNT)))

        layers_collapsed = max(0, BASELINE_LAYER_COUNT - effective_layers)
        return {
            "spec_loc": spec_loc,
            "impl_loc": impl_loc,
            "num_files": num_files,
            "detected_layers": effective_layers,
            "baseline_layers": BASELINE_LAYER_COUNT,
            "layers_collapsed": layers_collapsed,
        }
