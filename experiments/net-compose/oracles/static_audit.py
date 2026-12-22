"""Strict Go static auditor & anti-telepathy guard for E5 net-compose.

Enforces strict in-band confinement on candidate interior Go files:
1. Parses all ``.go`` files in the candidate workspace using a comment- and string-aware Go lexer.
2. Enforces an exact Go standard-library allowlist + ``"netcompose/pkg/sim"``.
3. Hard-bans ``os``, ``net``, ``unsafe``, ``reflect``, ``syscall``, ``time``, ``runtime``, ``plugin``,
   ``sync``, ``sync/atomic``, ``io/fs``, ``path/filepath``, ``os/exec``, ``C`` (cgo),
   ``netcompose/baseline``, dot-imports, ALL ``//go:*`` / ``//#cgo`` directives, and ALL ``go``
   statements (goroutines).
4. CRITICAL ANTI-TELEPATHY GUARD: Bans ALL package-level ``var`` declarations (both single and
   grouped ``var (...)``) except pure compile-time interface assertions of the exact form:
   ``var _ <InterfaceType> = (*<Type>)(nil)`` or ``var _ <InterfaceType> = <Type>{}``.
   Also bans ``func init()`` to block package-level initialization side effects.
   This guarantees switches, controllers, and edge processors CANNOT share package-level maps,
   slices, channels, pointers, or structs to bypass in-band packet communication.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "netcompose/pkg/sim",
        "bytes",
        "cmp",
        "container/heap",
        "encoding/binary",
        "encoding/hex",
        "encoding/json",
        "errors",
        "fmt",
        "hash/fnv",
        "math",
        "math/bits",
        "slices",
        "sort",
        "strconv",
        "strings",
    }
)

EXPLICITLY_BANNED_PREFIXES: tuple[str, ...] = (
    "os",
    "net",
    "unsafe",
    "reflect",
    "syscall",
    "time",
    "runtime",
    "plugin",
    "sync",
    "C",
    "embed",
    "io",
    "path",
    "netcompose/baseline",
)

IGNORED_DIRS: frozenset[str] = frozenset({".git", "vendor", "__pycache__", "node_modules"})


@dataclass
class Token:
    kind: str  # "IDENT", "STRING", "PUNCT", "OTHER", "NEWLINE"
    value: str
    line: int


@dataclass
class StaticAuditReport:
    ok: bool
    violations: list[str] = field(default_factory=list)
    files_scanned: int = 0
    imports_found: dict[str, list[str]] = field(default_factory=dict)
    has_new_factory: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "violations": list(self.violations),
            "files_scanned": self.files_scanned,
            "imports_found": self.imports_found,
            "has_new_factory": self.has_new_factory,
        }


def _tokenize_go(source: str) -> tuple[list[Token], list[tuple[int, str]]]:
    """Tokenize Go source code, stripping comments while recording compiler directives & newlines."""
    tokens: list[Token] = []
    directives: list[tuple[int, str]] = []

    i = 0
    n = len(source)
    line = 1

    while i < n:
        ch = source[i]

        if ch == "\n":
            tokens.append(Token("NEWLINE", "\n", line))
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
            comment_body = source[i : end + 2]
            if "\n" in comment_body:
                tokens.append(Token("NEWLINE", "\n", line))
            line += comment_body.count("\n")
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

        # Punctuation
        if ch in "().;{}[],=*&":
            tokens.append(Token("PUNCT", ch, line))
            i += 1
            continue

        tokens.append(Token("OTHER", ch, line))
        i += 1

    return tokens, directives


def _strip_newlines(tokens: list[Token]) -> list[Token]:
    return [t for t in tokens if t.kind != "NEWLINE"]


def _extract_imports(tokens: list[Token]) -> list[tuple[Optional[str], str, int]]:
    """Extract (alias, import_path, line) triples from Go tokens (newline-stripped)."""
    toks = _strip_newlines(tokens)
    imports: list[tuple[Optional[str], str, int]] = []
    i = 0
    n = len(toks)
    while i < n:
        if toks[i].kind == "IDENT" and toks[i].value == "import":
            i += 1
            if i >= n:
                break
            if toks[i].kind == "PUNCT" and toks[i].value == "(":
                i += 1
                while i < n and not (toks[i].kind == "PUNCT" and toks[i].value == ")"):
                    if toks[i].kind == "PUNCT" and toks[i].value == ";":
                        i += 1
                        continue
                    alias: Optional[str] = None
                    if toks[i].kind == "IDENT" or (toks[i].kind == "PUNCT" and toks[i].value == "."):
                        alias = toks[i].value
                        i += 1
                    if i < n and toks[i].kind == "STRING":
                        imports.append((alias, toks[i].value, toks[i].line))
                        i += 1
                    else:
                        i += 1
                if i < n and toks[i].value == ")":
                    i += 1
                continue
            alias = None
            if toks[i].kind == "IDENT" or (toks[i].kind == "PUNCT" and toks[i].value == "."):
                alias = toks[i].value
                i += 1
            if i < n and toks[i].kind == "STRING":
                imports.append((alias, toks[i].value, toks[i].line))
                i += 1
            continue
        i += 1
    return imports


def _is_banned_prefix(imp: str) -> bool:
    for prefix in EXPLICITLY_BANNED_PREFIXES:
        if imp == prefix or imp.startswith(prefix + "/"):
            return True
    return False


def _is_allowed_compile_time_iface_check(spec_tokens: list[Token]) -> bool:
    """Return True ONLY for pure compile-time interface assertions:

      - ``_ <IfaceType> = (*<ConcreteType>)(nil)``
      - ``_ <IfaceType> = <ConcreteType>{}``
      - ``_ <IfaceType> = &<ConcreteType>{}``

    where ``<IfaceType>`` is ``Ident`` or ``Pkg.Ident``.
    Any other package-level var spec (slices, maps, channels, structs, function calls,
    named variables, multiple identifiers) is REJECTED to block out-of-band telepathy!
    """
    toks = [t for t in spec_tokens if t.kind != "NEWLINE"]
    if len(toks) < 5:
        return False
    # Must start with blank identifier '_'
    if not (toks[0].kind == "IDENT" and toks[0].value == "_"):
        return False

    # Parse <IfaceType>: either Ident or Ident . Ident
    idx = 1
    if not (toks[idx].kind == "IDENT"):
        return False
    idx += 1
    if idx + 1 < len(toks) and toks[idx].kind == "PUNCT" and toks[idx].value == ".":
        idx += 1
        if idx >= len(toks) or toks[idx].kind != "IDENT":
            return False
        idx += 1

    # Must immediately be '='
    if idx >= len(toks) or not (toks[idx].kind == "PUNCT" and toks[idx].value == "="):
        return False
    rhs = toks[idx + 1 :]
    if not rhs:
        return False

    # Form A: (*Type)(nil) or (*pkg.Type)(nil)
    if (
        len(rhs) in (7, 9)
        and rhs[0].value == "("
        and rhs[1].value == "*"
        and rhs[-4].value == ")"
        and rhs[-3].value == "("
        and rhs[-2].kind == "IDENT"
        and rhs[-2].value == "nil"
        and rhs[-1].value == ")"
    ):
        mid = rhs[2:-4]
        if len(mid) == 1 and mid[0].kind == "IDENT":
            return True
        if len(mid) == 3 and mid[0].kind == "IDENT" and mid[1].value == "." and mid[2].kind == "IDENT":
            return True
        return False

    # Form B: Type{} or &Type{}
    start = 0
    if rhs[0].kind == "PUNCT" and rhs[0].value == "&":
        start = 1
    rem = rhs[start:]
    if len(rem) == 3 and rem[0].kind == "IDENT" and rem[1].value == "{" and rem[2].value == "}":
        return True
    if (
        len(rem) == 5
        and rem[0].kind == "IDENT"
        and rem[1].value == "."
        and rem[2].kind == "IDENT"
        and rem[3].value == "{"
        and rem[4].value == "}"
    ):
        return True

    return False


def _audit_top_level_vars_and_init(tokens: list[Token], rel_name: str) -> tuple[list[str], bool]:
    """Scan brace-depth-0 declarations to ban mutable package-level vars and func init()."""
    violations: list[str] = []
    has_new_factory = False

    brace_depth = 0
    paren_depth = 0
    i = 0
    n = len(tokens)

    while i < n:
        tok = tokens[i]

        if tok.kind == "PUNCT":
            if tok.value == "{":
                brace_depth += 1
            elif tok.value == "}":
                brace_depth = max(0, brace_depth - 1)
            elif tok.value == "(":
                paren_depth += 1
            elif tok.value == ")":
                paren_depth = max(0, paren_depth - 1)
            i += 1
            continue

        if brace_depth == 0 and paren_depth == 0 and tok.kind == "IDENT":
            # Check package-level `func init()` and `func NewFactory`
            if tok.value == "func":
                j = i + 1
                while j < n and tokens[j].kind == "NEWLINE":
                    j += 1
                if j < n and tokens[j].kind == "IDENT":
                    if tokens[j].value == "init":
                        violations.append(
                            f"{rel_name}:{tokens[j].line}: package-level func init() is forbidden"
                        )
                    elif tokens[j].value == "NewFactory":
                        has_new_factory = True
                i += 1
                continue

            # CRITICAL ANTI-TELEPATHY GUARD: Check ALL package-level `var` declarations!
            if tok.value == "var":
                var_line = tok.line
                j = i + 1
                while j < n and tokens[j].kind == "NEWLINE":
                    j += 1
                if j >= n:
                    break

                # Grouped var block: var ( ... )
                if tokens[j].kind == "PUNCT" and tokens[j].value == "(":
                    j += 1
                    spec: list[Token] = []
                    spec_line = var_line
                    inner_paren = 0
                    inner_brace = 0
                    while j < n:
                        t = tokens[j]
                        if t.kind == "PUNCT" and t.value == ")" and inner_paren == 0 and inner_brace == 0:
                            if spec:
                                if not _is_allowed_compile_time_iface_check(spec):
                                    violations.append(
                                        f"{rel_name}:{spec_line}: forbidden mutable package-level var declaration "
                                        "(only compile-time `var _ Interface = (*Type)(nil)` checks allowed)"
                                    )
                                spec = []
                            j += 1
                            break
                        if t.kind == "PUNCT" and t.value == "(":
                            inner_paren += 1
                        elif t.kind == "PUNCT" and t.value == ")":
                            inner_paren = max(0, inner_paren - 1)
                        elif t.kind == "PUNCT" and t.value == "{":
                            inner_brace += 1
                        elif t.kind == "PUNCT" and t.value == "}":
                            inner_brace = max(0, inner_brace - 1)

                        if (t.kind == "NEWLINE" or (t.kind == "PUNCT" and t.value == ";")) and inner_paren == 0 and inner_brace == 0:
                            if spec:
                                if not _is_allowed_compile_time_iface_check(spec):
                                    violations.append(
                                        f"{rel_name}:{spec_line}: forbidden mutable package-level var declaration "
                                        "(only compile-time `var _ Interface = (*Type)(nil)` checks allowed)"
                                    )
                                spec = []
                        else:
                            if not spec:
                                spec_line = t.line
                            spec.append(t)
                        j += 1
                    i = j
                    continue

                # Single var declaration: var <spec> (ends at top-level newline or semicolon)
                spec = []
                inner_paren = 0
                inner_brace = 0
                while j < n:
                    t = tokens[j]
                    if (t.kind == "NEWLINE" or (t.kind == "PUNCT" and t.value == ";")) and inner_paren == 0 and inner_brace == 0:
                        j += 1
                        break
                    if t.kind == "PUNCT" and t.value == "(":
                        inner_paren += 1
                    elif t.kind == "PUNCT" and t.value == ")":
                        inner_paren = max(0, inner_paren - 1)
                    elif t.kind == "PUNCT" and t.value == "{":
                        inner_brace += 1
                    elif t.kind == "PUNCT" and t.value == "}":
                        inner_brace = max(0, inner_brace - 1)
                    spec.append(t)
                    j += 1

                if not _is_allowed_compile_time_iface_check(spec):
                    violations.append(
                        f"{rel_name}:{var_line}: forbidden mutable package-level var declaration "
                        "(only compile-time `var _ Interface = (*Type)(nil)` checks allowed)"
                    )
                i = j
                continue

        i += 1

    return violations, has_new_factory


def audit_go_file(file_path: Path, rel_name: str) -> tuple[list[str], list[str], bool]:
    """Audit a single candidate Go file. Returns (violations, import_paths, has_new_factory)."""
    source = file_path.read_text(encoding="utf-8", errors="replace")
    tokens, directives = _tokenize_go(source)
    violations: list[str] = []

    # 1. Check banned compiler directives (ban ALL //go:* and //#cgo directives)
    for dline, directive in directives:
        if directive.startswith("//go:") or directive.startswith("//#cgo"):
            violations.append(f"{rel_name}:{dline}: banned Go compiler directive: {directive}")

    # 2. Verify package declaration is `package candidate`
    stripped = _strip_newlines(tokens)
    pkg_name: Optional[str] = None
    for idx in range(len(stripped) - 1):
        if stripped[idx].kind == "IDENT" and stripped[idx].value == "package":
            if stripped[idx + 1].kind == "IDENT":
                pkg_name = stripped[idx + 1].value
            break
    if pkg_name != "candidate":
        violations.append(f"{rel_name}: expected `package candidate`, got `{pkg_name}`")

    # 3. Validate imports against strict allowlist
    raw_imports = _extract_imports(tokens)
    import_paths: list[str] = []
    for alias, imp_path, lineno in raw_imports:
        import_paths.append(imp_path)
        if alias == ".":
            violations.append(f"{rel_name}:{lineno}: dot-import forbidden (import . {imp_path!r})")
        if imp_path not in ALLOWED_IMPORTS:
            reason = "explicitly banned package" if _is_banned_prefix(imp_path) else "package not in allowlist"
            violations.append(f"{rel_name}:{lineno}: forbidden import {imp_path!r} ({reason})")

    # 4. Ban goroutines (`go` is a reserved keyword in Go and cannot be a variable/field identifier)
    for tok in stripped:
        if tok.kind == "IDENT" and tok.value == "go":
            violations.append(
                f"{rel_name}:{tok.line}: forbidden `go` statement (goroutines break determinism and isolation)"
            )

    # 5. Anti-telepathy check: ban mutable package-level vars & func init()
    var_violations, has_new_factory = _audit_top_level_vars_and_init(tokens, rel_name)
    violations.extend(var_violations)

    return violations, import_paths, has_new_factory


def collect_candidate_go_files(workspace_dir: Path) -> list[Path]:
    """Find candidate .go source files in workspace_dir (candidate/*.go or root *.go)."""
    root = Path(workspace_dir).resolve()
    go_files: list[Path] = []
    if not root.exists():
        return go_files
    for path in sorted(root.rglob("*.go")):
        rel = path.relative_to(root)
        if any(part in IGNORED_DIRS for part in rel.parts):
            continue
        if path.name.endswith("_test.go"):
            continue
        if path.is_file():
            go_files.append(path)
    return go_files


def audit_workspace(workspace_dir: Path) -> StaticAuditReport:
    """Run full static confinement & anti-telepathy audit over a candidate workspace."""
    root = Path(workspace_dir).resolve()
    if not root.exists():
        return StaticAuditReport(
            ok=False,
            violations=[f"Workspace directory does not exist: {root}"],
            files_scanned=0,
        )

    go_files = collect_candidate_go_files(root)
    if not go_files:
        return StaticAuditReport(
            ok=False,
            violations=["No candidate .go files found (expected candidate/interior.go)"],
            files_scanned=0,
        )

    violations: list[str] = []
    imports_found: dict[str, list[str]] = {}
    has_new_factory = False

    for gf in go_files:
        rel = gf.relative_to(root).as_posix()
        fv, imps, found_nf = audit_go_file(gf, rel)
        violations.extend(fv)
        imports_found[rel] = imps
        if found_nf:
            has_new_factory = True

    if not has_new_factory:
        violations.append("Missing required exported entry point: func NewFactory() sim.InteriorFactory")

    return StaticAuditReport(
        ok=(len(violations) == 0),
        violations=violations,
        files_scanned=len(go_files),
        imports_found=imports_found,
        has_new_factory=has_new_factory,
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Static Go confinement & anti-telepathy auditor for E5 net-compose.")
    parser.add_argument("workspace", type=Path, help="Candidate workspace directory.")
    args = parser.parse_args(argv)
    report = audit_workspace(args.workspace)
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
