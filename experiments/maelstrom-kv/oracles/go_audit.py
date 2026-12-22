"""Pure-Python static auditor for Go candidate interiors in Maelstrom-KV (E3).

Enforces the strict isolated message-passing confinement assumption:
- Parses all ``.go`` files in a workspace using a comment- and string-aware Go lexer.
- Enforces an exact Go standard-library import allowlist (plus local module subpackages).
- Hard-bans ``net``, ``net/*``, ``syscall``, ``unsafe``, ``os/exec``, ``plugin``, ``C`` (cgo),
  dot-imports, ``//go:linkname``, and ``//go:embed``.
- Restricts usage of the ``os`` package (under any alias) strictly to:
  ``os.Stdin``, ``os.Stdout``, ``os.Stderr``, ``os.Args``, ``os.Exit`` — explicitly blocking
  ``os.Create``, ``os.OpenFile``, ``os.WriteFile``, ``os.ReadFile``, and all filesystem/process IPC.
- Audits ``go.mod`` to reject out-of-workspace ``replace`` directives or external dependencies.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

ALLOWED_STDLIB_IMPORTS: frozenset[str] = frozenset(
    {
        "bufio",
        "bytes",
        "context",
        "encoding/json",
        "errors",
        "fmt",
        "io",
        "log",
        "math",
        "math/rand",
        "os",
        "sort",
        "strconv",
        "strings",
        "sync",
        "sync/atomic",
        "time",
    }
)

ALLOWED_OS_SELECTORS: frozenset[str] = frozenset(
    {
        "Stdin",
        "Stdout",
        "Stderr",
        "Args",
        "Exit",
    }
)

EXPLICITLY_BANNED_IMPORT_PREFIXES: tuple[str, ...] = (
    "net",
    "syscall",
    "unsafe",
    "os/exec",
    "plugin",
    "C",
    "runtime/cgo",
    "embed",
    "io/ioutil",
    "io/fs",
    "path/filepath",
    "os/signal",
)

IGNORED_DIRS: frozenset[str] = frozenset({".git", "vendor", "__pycache__", "node_modules"})


@dataclass
class Token:
    kind: str  # "IDENT", "STRING", "PUNCT", "OTHER"
    value: str
    line: int


@dataclass
class GoAuditReport:
    ok: bool
    violations: list[str] = field(default_factory=list)
    files_scanned: int = 0
    imports_found: dict[str, list[str]] = field(default_factory=dict)
    module_path: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "violations": list(self.violations),
            "files_scanned": self.files_scanned,
            "imports_found": self.imports_found,
            "module_path": self.module_path,
        }


def _tokenize_go(source: str) -> tuple[list[Token], list[tuple[int, str]]]:
    """Tokenize Go source code, stripping comments while recording compiler directives."""
    tokens: list[Token] = []
    directives: list[tuple[int, str]] = []

    i = 0
    n = len(source)
    line = 1

    while i < n:
        ch = source[i]

        # Newlines & whitespace
        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch in " \t\r\f\v":
            i += 1
            continue

        # Line comment //
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            start = i
            end = source.find("\n", i)
            if end == -1:
                end = n
            comment = source[start:end]
            if comment.startswith("//go:") or comment.startswith("//#cgo"):
                directives.append((line, comment.strip()))
            i = end
            continue

        # Block comment /* ... */
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            end = source.find("*/", i + 2)
            if end == -1:
                line += source[i:].count("\n")
                break
            line += source[i : end + 2].count("\n")
            i = end + 2
            continue

        # Interpreted string literal "..."
        if ch == '"':
            start_line = line
            j = i + 1
            buf: list[str] = []
            while j < n:
                c = source[j]
                if c == "\\" and j + 1 < n:
                    buf.append(source[j : j + 2])
                    j += 2
                    continue
                if c == '"':
                    j += 1
                    break
                if c == "\n":
                    line += 1
                buf.append(c)
                j += 1
            tokens.append(Token("STRING", "".join(buf), start_line))
            i = j
            continue

        # Raw string literal `...`
        if ch == "`":
            start_line = line
            end = source.find("`", i + 1)
            if end == -1:
                raw = source[i + 1 :]
                line += raw.count("\n")
                tokens.append(Token("STRING", raw, start_line))
                break
            raw = source[i + 1 : end]
            line += raw.count("\n")
            tokens.append(Token("STRING", raw, start_line))
            i = end + 1
            continue

        # Rune literal '...'
        if ch == "'":
            start_line = line
            j = i + 1
            while j < n:
                c = source[j]
                if c == "\\" and j + 1 < n:
                    j += 2
                    continue
                if c == "'":
                    j += 1
                    break
                if c == "\n":
                    line += 1
                j += 1
            tokens.append(Token("OTHER", "'", start_line))
            i = j
            continue

        # Identifier
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (source[j].isalnum() or source[j] == "_"):
                j += 1
            tokens.append(Token("IDENT", source[i:j], line))
            i = j
            continue

        # Punctuation relevant to imports and selector expressions
        if ch in "().;{}[],":
            tokens.append(Token("PUNCT", ch, line))
            i += 1
            continue

        i += 1

    return tokens, directives


def _extract_imports(tokens: list[Token]) -> list[tuple[Optional[str], str, int]]:
    """Extract (alias, import_path, line) triples from Go tokens."""
    imports: list[tuple[Optional[str], str, int]] = []
    i = 0
    n = len(tokens)

    while i < n:
        tok = tokens[i]
        if tok.kind == "IDENT" and tok.value == "import":
            i += 1
            if i >= n:
                break
            # Grouped import: import ( ... )
            if tokens[i].kind == "PUNCT" and tokens[i].value == "(":
                i += 1
                while i < n and not (tokens[i].kind == "PUNCT" and tokens[i].value == ")"):
                    if tokens[i].kind == "PUNCT" and tokens[i].value == ";":
                        i += 1
                        continue
                    alias: Optional[str] = None
                    if tokens[i].kind == "IDENT" or (
                        tokens[i].kind == "PUNCT" and tokens[i].value == "."
                    ):
                        alias = tokens[i].value
                        i += 1
                    if i < n and tokens[i].kind == "STRING":
                        imports.append((alias, tokens[i].value, tokens[i].line))
                        i += 1
                    else:
                        i += 1
                if i < n and tokens[i].value == ")":
                    i += 1
                continue

            # Single import: import [alias] "path"
            alias = None
            if tokens[i].kind == "IDENT" or (
                tokens[i].kind == "PUNCT" and tokens[i].value == "."
            ):
                alias = tokens[i].value
                i += 1
            if i < n and tokens[i].kind == "STRING":
                imports.append((alias, tokens[i].value, tokens[i].line))
                i += 1
            continue
        i += 1

    return imports


def _is_banned_prefix(imp: str) -> bool:
    for prefix in EXPLICITLY_BANNED_IMPORT_PREFIXES:
        if imp == prefix or imp.startswith(prefix + "/"):
            return True
    return False


def _is_allowed_import(imp: str, module_path: Optional[str]) -> bool:
    if _is_banned_prefix(imp):
        return False
    if imp in ALLOWED_STDLIB_IMPORTS:
        return True
    if module_path and (imp == module_path or imp.startswith(module_path + "/")):
        return True
    return False


def _parse_go_mod(workspace_dir: Path) -> tuple[Optional[str], list[str]]:
    """Parse go.mod for module path and check for forbidden external deps/replaces."""
    go_mod = workspace_dir / "go.mod"
    if not go_mod.is_file():
        return None, []

    violations: list[str] = []
    module_path: Optional[str] = None
    in_require = False
    in_replace = False

    text = go_mod.read_text(encoding="utf-8", errors="replace")
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue

        if line.startswith("module "):
            parts = line.split()
            if len(parts) >= 2:
                module_path = parts[1].strip('"')
            continue

        if line.startswith("require ("):
            in_require = True
            continue
        if line.startswith("replace ("):
            in_replace = True
            continue
        if line == ")":
            in_require = False
            in_replace = False
            continue

        if in_require or line.startswith("require "):
            spec = line[len("require ") :].strip() if line.startswith("require ") else line
            dep = spec.split()[0].strip('"') if spec.split() else ""
            if dep:
                violations.append(
                    f"go.mod:{lineno}: external module dependency forbidden ({dep!r}); use allowed Go stdlib only"
                )
            continue

        if in_replace or line.startswith("replace "):
            violations.append(f"go.mod:{lineno}: replace directive forbidden ({line})")
            continue

    return module_path, violations


def audit_go_file(
    file_path: Path,
    rel_name: str,
    *,
    module_path: Optional[str] = None,
) -> tuple[list[str], list[str]]:
    """Audit a single Go source file. Returns (violations, import_paths)."""
    source = file_path.read_text(encoding="utf-8", errors="replace")
    tokens, directives = _tokenize_go(source)
    violations: list[str] = []

    # 1. Check banned compiler directives (//go:linkname, //go:embed, //#cgo)
    for dline, directive in directives:
        if (
            directive.startswith("//go:linkname")
            or directive.startswith("//go:embed")
            or directive.startswith("//#cgo")
            or directive.startswith("//go:cgo_")
        ):
            violations.append(f"{rel_name}:{dline}: banned Go compiler directive: {directive}")

    # 2. Extract and validate imports
    raw_imports = _extract_imports(tokens)
    import_paths: list[str] = []
    os_aliases: set[str] = set()

    for alias, imp_path, lineno in raw_imports:
        import_paths.append(imp_path)

        if alias == ".":
            violations.append(
                f"{rel_name}:{lineno}: dot-import forbidden (import . {imp_path!r})"
            )

        if not _is_allowed_import(imp_path, module_path):
            reason = "explicitly banned package" if _is_banned_prefix(imp_path) else "package not in allowlist"
            violations.append(
                f"{rel_name}:{lineno}: forbidden import {imp_path!r} ({reason})"
            )

        if imp_path == "os":
            if alias is None:
                os_aliases.add("os")
            elif alias not in ("_", "."):
                os_aliases.add(alias)

    # 3. Restrict all selector expressions on `os` (under any alias) to ALLOWED_OS_SELECTORS
    if os_aliases:
        n = len(tokens)
        for idx in range(n - 2):
            t0, t1, t2 = tokens[idx], tokens[idx + 1], tokens[idx + 2]
            if (
                t0.kind == "IDENT"
                and t0.value in os_aliases
                and t1.kind == "PUNCT"
                and t1.value == "."
                and t2.kind == "IDENT"
            ):
                # Skip if preceded by '.' (e.g., foo.os.Bar is a field chain, not pkg os)
                if idx > 0 and tokens[idx - 1].kind == "PUNCT" and tokens[idx - 1].value == ".":
                    continue
                selector = t2.value
                if selector not in ALLOWED_OS_SELECTORS:
                    violations.append(
                        f"{rel_name}:{t0.line}: forbidden os.{selector} call/reference "
                        f"(only {sorted(ALLOWED_OS_SELECTORS)} allowed)"
                    )

    return violations, import_paths


def audit_go_workspace(workspace_dir: Path) -> GoAuditReport:
    """Run full static anti-tamper & import-allowlist audit over ``workspace_dir``."""
    root = Path(workspace_dir).resolve()
    violations: list[str] = []
    imports_found: dict[str, list[str]] = {}

    if not root.exists():
        return GoAuditReport(
            ok=False,
            violations=[f"Workspace directory does not exist: {root}"],
            files_scanned=0,
        )

    module_path, mod_violations = _parse_go_mod(root)
    violations.extend(mod_violations)

    go_files: list[Path] = []
    for path in sorted(root.rglob("*.go")):
        if any(part in IGNORED_DIRS for part in path.relative_to(root).parts):
            continue
        if path.is_file():
            go_files.append(path)

    for gf in go_files:
        rel = gf.relative_to(root).as_posix()
        file_violations, file_imports = audit_go_file(gf, rel, module_path=module_path)
        violations.extend(file_violations)
        imports_found[rel] = file_imports

    return GoAuditReport(
        ok=(len(violations) == 0),
        violations=violations,
        files_scanned=len(go_files),
        imports_found=imports_found,
        module_path=module_path,
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Static Go import allowlist & anti-tamper auditor for Maelstrom-KV."
    )
    parser.add_argument("workspace", type=Path, help="Candidate Go workspace directory.")
    args = parser.parse_args(argv)

    report = audit_go_workspace(args.workspace)
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
