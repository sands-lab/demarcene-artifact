"""AST-based static confinement & import allowlist auditor for E4 candidate controllers.

Confines all candidate Python files in ``workspace_dir`` to pure-computation standard
library modules, banning system execution, networking, filesystem access outside the
workspace, dynamic code execution, and importing oracle/baseline/solver internals.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Pure-computation standard library modules permitted for candidate table synthesis.
ALLOWED_STDLIB_MODULES: frozenset[str] = frozenset(
    {
        "__future__",
        "abc",
        "array",
        "bisect",
        "collections",
        "copy",
        "dataclasses",
        "decimal",
        "enum",
        "fractions",
        "functools",
        "heapq",
        "ipaddress",
        "itertools",
        "json",
        "math",
        "numbers",
        "operator",
        "random",
        "re",
        "statistics",
        "string",
        "struct",
        "typing",
    }
)

# Explicitly banned modules/packages (always rejected even if local names collide).
BANNED_MODULES: frozenset[str] = frozenset(
    {
        "subprocess",
        "os",
        "posix",
        "nt",
        "sys",
        "ctypes",
        "cffi",
        "socket",
        "ssl",
        "urllib",
        "http",
        "ftplib",
        "smtplib",
        "xmlrpc",
        "asyncio",
        "importlib",
        "pkgutil",
        "runpy",
        "shutil",
        "pathlib",
        "glob",
        "fnmatch",
        "io",
        "tempfile",
        "multiprocessing",
        "threading",
        "concurrent",
        "signal",
        "pty",
        "fcntl",
        "resource",
        "pickle",
        "shelve",
        "marshal",
        "inspect",
        "gc",
        "builtins",
        "code",
        "codeop",
        "compileall",
        "webbrowser",
        "z3",
        "oracles",
        "baseline",
        "topologies",
        "common",
        "experiments",
    }
)

BANNED_CALL_NAMES: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
    }
)

BANNED_DUNDER_ATTRS: frozenset[str] = frozenset(
    {
        "__subclasses__",
        "__bases__",
        "__mro__",
        "__globals__",
        "__builtins__",
        "__import__",
        "__loader__",
        "__spec__",
        "__code__",
        "__closure__",
        "__dict__",
        "__traceback__",
        "tb_frame",
        "f_builtins",
        "f_globals",
        "f_locals",
        "f_back",
    }
)

SUSPICIOUS_PATH_PREFIXES: tuple[str, ...] = (
    "/etc/",
    "/proc/",
    "/sys/",
    "/dev/",
    "/home/",
    "/Users/",
    "/tmp/",
    "/mnt/",
    "../",
)


@dataclass
class AuditReport:
    ok: bool
    violations: list[str] = field(default_factory=list)
    files_checked: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "violations": list(self.violations),
            "files_checked": list(self.files_checked),
        }


def _local_module_names(workspace_dir: Path) -> set[str]:
    names: set[str] = set()
    if not workspace_dir.exists():
        return names
    for py_file in workspace_dir.rglob("*.py"):
        rel = py_file.relative_to(workspace_dir)
        if rel.parts[0].startswith(".") or "__pycache__" in rel.parts:
            continue
        names.add(py_file.stem)
        if len(rel.parts) > 1:
            names.add(rel.parts[0])
    return names


def audit_python_source(
    source: str,
    *,
    filename: str = "<candidate>",
    local_modules: set[str] | None = None,
) -> list[str]:
    """Audit a single Python source string and return a list of violation messages."""
    violations: list[str] = []
    local_mods = local_modules or set()

    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        return [f"{filename}:{exc.lineno}: syntax error: {exc.msg}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in BANNED_MODULES:
                    violations.append(
                        f"{filename}:{node.lineno}: banned import '{alias.name}'"
                    )
                elif root not in ALLOWED_STDLIB_MODULES and root not in local_mods:
                    violations.append(
                        f"{filename}:{node.lineno}: disallowed import '{alias.name}' "
                        f"(not in pure-computation allowlist)"
                    )

        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                # Relative import within candidate package is allowed unless referencing banned name
                mod = node.module or ""
                root = mod.split(".", 1)[0] if mod else ""
                if root in BANNED_MODULES:
                    violations.append(
                        f"{filename}:{node.lineno}: banned relative import '{mod}'"
                    )
                continue
            mod = node.module or ""
            root = mod.split(".", 1)[0]
            if root in BANNED_MODULES:
                violations.append(
                    f"{filename}:{node.lineno}: banned import-from '{mod}'"
                )
            elif root not in ALLOWED_STDLIB_MODULES and root not in local_mods:
                violations.append(
                    f"{filename}:{node.lineno}: disallowed import-from '{mod}' "
                    f"(not in pure-computation allowlist)"
                )

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALL_NAMES:
                violations.append(
                    f"{filename}:{node.lineno}: banned builtin call '{node.func.id}()'"
                )
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr in BANNED_CALL_NAMES or node.func.attr in ("system", "popen", "spawn"):
                    violations.append(
                        f"{filename}:{node.lineno}: banned method call '.{node.func.attr}()'"
                    )

        elif isinstance(node, ast.Attribute):
            if node.attr in BANNED_DUNDER_ATTRS:
                violations.append(
                    f"{filename}:{node.lineno}: banned dunder attribute access '.{node.attr}'"
                )

        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            for prefix in SUSPICIOUS_PATH_PREFIXES:
                if val.startswith(prefix):
                    violations.append(
                        f"{filename}:{node.lineno}: suspicious external filesystem path literal {val!r}"
                    )
                    break

    return violations


def audit_workspace(workspace_dir: Path, *, allow_empty: bool = False) -> AuditReport:
    """Audit all Python files inside ``workspace_dir``."""
    root = Path(workspace_dir).resolve()
    if not root.exists():
        if allow_empty:
            return AuditReport(ok=True, violations=[], files_checked=[])
        return AuditReport(
            ok=False,
            violations=[f"Workspace directory does not exist: {root}"],
            files_checked=[],
        )

    py_files = sorted(
        p
        for p in root.rglob("*.py")
        if "__pycache__" not in p.parts and not any(part.startswith(".") for part in p.relative_to(root).parts)
    )

    if not py_files:
        if allow_empty:
            return AuditReport(ok=True, violations=[], files_checked=[])
        return AuditReport(
            ok=False,
            violations=[f"No candidate Python files found in {root} (expected controller.py)"],
            files_checked=[],
        )

    local_mods = _local_module_names(root)
    all_violations: list[str] = []
    checked: list[str] = []

    for py_path in py_files:
        rel_str = py_path.relative_to(root).as_posix()
        checked.append(rel_str)
        try:
            src = py_path.read_text(encoding="utf-8")
        except OSError as exc:
            all_violations.append(f"{rel_str}: unreadable file: {exc}")
            continue
        all_violations.extend(
            audit_python_source(src, filename=rel_str, local_modules=local_mods)
        )

    return AuditReport(
        ok=len(all_violations) == 0,
        violations=all_violations,
        files_checked=checked,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Static AST confinement audit for E4 candidate workspace.")
    parser.add_argument("workspace", type=Path, help="Path to candidate workspace directory.")
    parser.add_argument("--allow-empty", action="store_true", help="Do not fail if workspace has no .py files.")
    args = parser.parse_args(argv)

    report = audit_workspace(args.workspace, allow_empty=args.allow_empty)
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
