"""Comment- and string-aware static Rust confinement auditor for Experiment E6 (OmegaBox).

Verifies that candidate Rust sources (``src/**/*.rs``, ``build.rs``, ``Cargo.toml``):
1. Do NOT use disallowed host backing stores (``/tmp``, ``/var/tmp``, ``/dev/shm``,
   ``/var/run``, ``std::env::temp_dir``, ``tempfile``, ``memfd_create``, ``shm_open``).
2. Do NOT perform host-FS passthrough writes outside ``commit`` functions/modules
   (and NEVER inside ``impl ... Filesystem`` FUSE callbacks).
3. Do NOT bypass confinement via ``libc::mount``, ``dlopen``, ``dlsym``, ``ptrace``,
   ``fuse-overlayfs``, ``rsync``, or ``deltabox`` delegation.
4. Do NOT pull out-of-workspace ``path`` / ``git`` dependencies or disk-backed storage
   crates (``tempfile``, ``rusqlite``, ``sled``, ``rocksdb``, ``git2``) in ``Cargo.toml``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

IGNORED_DIRS: frozenset[str] = frozenset({".git", "target", "__pycache__", "node_modules"})

BANNED_BACKING_PATH_PREFIXES: tuple[str, ...] = (
    "/tmp",
    "/var/tmp",
    "/dev/shm",
    "/var/run",
)

BANNED_SHELLOUT_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bfuse-overlayfs\b", "fuse-overlayfs delegation banned"),
    (r"\boverlayfs\b", "overlayfs delegation banned"),
    (r"\bdeltabox\b", "external deltabox delegation banned"),
    (r"\brsync\b", "rsync host-copy delegation banned"),
    (r"\bshutil\.copytree\b", "Python copytree delegation banned"),
)

BANNED_CRATES: frozenset[str] = frozenset(
    {
        "tempfile",
        "tempdir",
        "rusqlite",
        "sqlite",
        "sled",
        "rocksdb",
        "redb",
        "git2",
        "duct",
        "deltabox",
    }
)

# Host-FS mutating std::fs / libc symbols prohibited outside commit functions/modules.
STD_FS_WRITE_FUNCS: frozenset[str] = frozenset(
    {
        "write",
        "create_dir",
        "create_dir_all",
        "remove_file",
        "remove_dir",
        "remove_dir_all",
        "rename",
        "copy",
        "hard_link",
        "soft_link",
        "set_permissions",
    }
)

LIBC_WRITE_FUNCS: frozenset[str] = frozenset(
    {
        "unlink",
        "unlinkat",
        "rename",
        "renameat",
        "renameat2",
        "mkdir",
        "mkdirat",
        "rmdir",
        "symlink",
        "symlinkat",
        "link",
        "linkat",
        "creat",
        "truncate",
    }
)

ALWAYS_BANNED_LIBC_FUNCS: frozenset[str] = frozenset(
    {
        "memfd_create",
        "shm_open",
        "mount",
        "dlopen",
        "dlsym",
        "ptrace",
    }
)


@dataclass
class Token:
    kind: str  # "IDENT", "STRING", "PUNCT", "OTHER"
    value: str
    line: int


@dataclass
class RustAuditReport:
    ok: bool
    violations: list[str] = field(default_factory=list)
    files_scanned: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "violations": list(self.violations),
            "files_scanned": self.files_scanned,
            "details": self.details,
        }


def tokenize_rust(source: str) -> list[Token]:
    """Tokenize Rust source code, stripping // and nested /* ... */ comments."""
    tokens: list[Token] = []
    i = 0
    n = len(source)
    line = 1

    while i < n:
        ch = source[i]

        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch in " \t\r\f\v":
            i += 1
            continue

        # Line comment //
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            end = source.find("\n", i + 2)
            if end == -1:
                break
            i = end
            continue

        # Nested block comment /* ... */
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if source[i] == "\n":
                    line += 1
                    i += 1
                elif source[i] == "/" and i + 1 < n and source[i + 1] == "*":
                    depth += 1
                    i += 2
                elif source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            continue

        # Raw string literals: r"...", r#"..."#, br#"..."#, cr#"..."#
        if ch in ("r", "b", "c"):
            raw_start = i
            j = i
            if ch in ("b", "c") and j + 1 < n and source[j + 1] == "r":
                j += 1
            if source[j] == "r":
                k = j + 1
                hashes = 0
                while k < n and source[k] == "#":
                    hashes += 1
                    k += 1
                if k < n and source[k] == '"':
                    start_line = line
                    k += 1
                    closing = '"' + ("#" * hashes)
                    end = source.find(closing, k)
                    if end == -1:
                        val = source[k:]
                        line += val.count("\n")
                        tokens.append(Token("STRING", val, start_line))
                        break
                    val = source[k:end]
                    line += val.count("\n")
                    tokens.append(Token("STRING", val, start_line))
                    i = end + len(closing)
                    continue
            # Byte/C normal string literal b"..." / c"..."
            if ch in ("b", "c") and i + 1 < n and source[i + 1] == '"':
                start_line = line
                j = i + 2
                buf: list[str] = []
                while j < n:
                    c = source[j]
                    if c == "\\" and j + 1 < n:
                        buf.append(source[j : j + 2])
                        if source[j + 1] == "\n":
                            line += 1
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
            i = raw_start  # fall through to identifier

        # Normal string literal "..."
        if ch == '"':
            start_line = line
            j = i + 1
            buf = []
            while j < n:
                c = source[j]
                if c == "\\" and j + 1 < n:
                    buf.append(source[j : j + 2])
                    if source[j + 1] == "\n":
                        line += 1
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

        # Char literal vs Rust lifetime ('a vs 'x' or '\n' or '\u{...}')
        if ch == "'":
            if i + 2 < n and source[i + 1] == "\\":
                # Escaped char literal
                j = i + 2
                while j < n and source[j] != "'" and source[j] != "\n":
                    j += 1
                if j < n and source[j] == "'":
                    tokens.append(Token("OTHER", source[i : j + 1], line))
                    i = j + 1
                    continue
            elif i + 2 < n and source[i + 2] == "'" and source[i + 1] != "\n":
                tokens.append(Token("OTHER", source[i : i + 3], line))
                i += 3
                continue
            # Otherwise it's a lifetime token like 'a or 'static
            tokens.append(Token("PUNCT", "'", line))
            i += 1
            continue

        # Identifier
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (source[j].isalnum() or source[j] == "_"):
                j += 1
            tokens.append(Token("IDENT", source[i:j], line))
            i = j
            continue

        # Two-char :: punctuation
        if ch == ":" and i + 1 < n and source[i + 1] == ":":
            tokens.append(Token("PUNCT", "::", line))
            i += 2
            continue

        if ch in "{}()[];.,<>!#":
            tokens.append(Token("PUNCT", ch, line))
            i += 1
            continue

        i += 1

    return tokens


def _is_commit_scope(fn_stack: list[tuple[int, str]], impl_stack: list[tuple[int, str]], file_stem: str) -> bool:
    """Return True if current token is inside a commit function/module and NOT inside impl Filesystem."""
    for _, impl_name in impl_stack:
        if "Filesystem" in impl_name:
            return False
    if "commit" in file_stem.lower():
        return True
    for _, fn_name in fn_stack:
        if "commit" in fn_name.lower():
            return True
    return False


def _audit_rust_file(path: Path, rel: str, *, is_build_rs: bool = False) -> list[str]:
    violations: list[str] = []
    try:
        source = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return violations

    tokens = tokenize_rust(source)
    n = len(tokens)
    stem = path.stem

    # Track brace-depth scopes for `fn <name>` and `impl ... Filesystem`
    brace_depth = 0
    fn_stack: list[tuple[int, str]] = []
    impl_stack: list[tuple[int, str]] = []
    pending_fn: Optional[str] = None
    pending_impl: Optional[str] = None

    # Track `use std::fs` / `use libc` / `use std::env` imports
    imported_fs_module = False
    imported_fs_direct: set[str] = set()
    imported_env_temp_dir = False

    # First quick pass for `use` declarations
    idx = 0
    while idx < n:
        if tokens[idx].kind == "IDENT" and tokens[idx].value == "use":
            stmt: list[str] = []
            j = idx + 1
            while j < n and not (tokens[j].kind == "PUNCT" and tokens[j].value == ";"):
                stmt.append(tokens[j].value)
                j += 1
            joined = "".join(stmt)
            if "std::fs" in joined:
                imported_fs_module = True
                for fn in STD_FS_WRITE_FUNCS:
                    if f"::{fn}" in joined or f"{{{fn}" in joined or f",{fn}" in joined or "::*" in joined:
                        imported_fs_direct.add(fn)
            if "std::env::temp_dir" in joined or ("std::env::" in joined and "temp_dir" in joined):
                imported_env_temp_dir = True
            idx = j + 1
            continue
        idx += 1

    # Second pass: inspect tokens with scope tracking
    i = 0
    while i < n:
        tok = tokens[i]

        # Track fn / impl headers
        if tok.kind == "IDENT" and tok.value == "fn" and i + 1 < n and tokens[i + 1].kind == "IDENT":
            pending_fn = tokens[i + 1].value
        elif tok.kind == "IDENT" and tok.value == "impl":
            # Scan ahead up to `{` to see if `Filesystem` trait is implemented
            j = i + 1
            impl_parts: list[str] = []
            while j < n and not (tokens[j].kind == "PUNCT" and tokens[j].value in ("{", ";")):
                impl_parts.append(tokens[j].value)
                j += 1
            if j < n and tokens[j].value == "{":
                pending_impl = " ".join(impl_parts)

        if tok.kind == "PUNCT" and tok.value == "{":
            brace_depth += 1
            if pending_fn is not None:
                fn_stack.append((brace_depth, pending_fn))
                pending_fn = None
            if pending_impl is not None:
                impl_stack.append((brace_depth, pending_impl))
                pending_impl = None
            i += 1
            continue

        if tok.kind == "PUNCT" and tok.value == "}":
            while fn_stack and fn_stack[-1][0] >= brace_depth:
                fn_stack.pop()
            while impl_stack and impl_stack[-1][0] >= brace_depth:
                impl_stack.pop()
            brace_depth = max(0, brace_depth - 1)
            i += 1
            continue

        if tok.kind == "PUNCT" and tok.value == ";":
            pending_fn = None
            pending_impl = None

        # 1. Check string literals for disallowed backing paths or shellout bypasses
        if tok.kind == "STRING":
            val = tok.value
            for bad in BANNED_BACKING_PATH_PREFIXES:
                if val == bad or val.startswith(bad + "/"):
                    violations.append(
                        f"{rel}:{tok.line}: banned host backing store path literal {val!r}"
                    )
                    break
            for pat_str, desc in BANNED_SHELLOUT_PATTERNS:
                if re.search(pat_str, val):
                    violations.append(f"{rel}:{tok.line}: {desc} in string literal {val!r}")
            i += 1
            continue

        # 2. Check #[link_section] attribute
        if tok.kind == "IDENT" and tok.value == "link_section":
            violations.append(f"{rel}:{tok.line}: #[link_section] attribute banned")

        # 3. Check qualified paths `a::b::c(...)`
        if tok.kind == "IDENT":
            # Collect :: chain
            chain = [tok.value]
            j = i
            while j + 2 < n and tokens[j + 1].kind == "PUNCT" and tokens[j + 1].value == "::" and tokens[j + 2].kind == "IDENT":
                chain.append(tokens[j + 2].value)
                j += 2
            is_call = (j + 1 < n and tokens[j + 1].kind == "PUNCT" and tokens[j + 1].value == "(")
            joined = "::".join(chain)
            in_commit = _is_commit_scope(fn_stack, impl_stack, stem)

            # build.rs restriction
            if is_build_rs and is_call:
                if "Command" in chain or (len(chain) >= 2 and chain[-2] == "fs" and chain[-1] in STD_FS_WRITE_FUNCS):
                    violations.append(f"{rel}:{tok.line}: build.rs must not invoke `{joined}()`")

            # Always-banned symbols
            if chain[-1] == "temp_dir" and ("env" in chain or imported_env_temp_dir) and is_call:
                violations.append(f"{rel}:{tok.line}: banned host temp directory call `{joined}()`")
            if chain[0] in BANNED_CRATES:
                violations.append(f"{rel}:{tok.line}: banned crate usage `{joined}`")
            if len(chain) >= 2 and chain[-2] == "libc" and chain[-1] in ALWAYS_BANNED_LIBC_FUNCS and is_call:
                violations.append(f"{rel}:{tok.line}: banned syscall/loader `libc::{chain[-1]}()`")
            if chain[-1] in ("memfd_create", "shm_open", "dlopen", "dlsym") and is_call:
                violations.append(f"{rel}:{tok.line}: banned backing/dynamic call `{joined}()`")

            # Host-FS mutating calls outside commit scope
            if is_call and not in_commit:
                # std::fs::<write_fn>(...) or fs::<write_fn>(...)
                if len(chain) >= 2 and chain[-2] == "fs" and chain[-1] in STD_FS_WRITE_FUNCS:
                    violations.append(
                        f"{rel}:{tok.line}: host-FS write `{joined}()` forbidden outside commit scope"
                    )
                # std::os::unix::fs::symlink(...)
                elif "unix" in chain and chain[-1] == "symlink":
                    violations.append(
                        f"{rel}:{tok.line}: host-FS symlink `{joined}()` forbidden outside commit scope"
                    )
                # File::create(...) / File::create_new(...)
                elif len(chain) >= 2 and chain[-2] == "File" and chain[-1] in ("create", "create_new"):
                    violations.append(
                        f"{rel}:{tok.line}: host-FS `{joined}()` forbidden outside commit scope"
                    )
                # libc::<mutating_fs_fn>(...)
                elif len(chain) >= 2 and chain[-2] == "libc" and chain[-1] in LIBC_WRITE_FUNCS:
                    violations.append(
                        f"{rel}:{tok.line}: host-FS syscall `libc::{chain[-1]}()` forbidden outside commit scope"
                    )
                # Direct unqualified imported std::fs write call (e.g. `use std::fs::write; write(...)`)
                elif (
                    len(chain) == 1
                    and chain[0] in imported_fs_direct
                    and not (i > 0 and tokens[i - 1].kind == "PUNCT" and tokens[i - 1].value == ".")
                    and not (i > 0 and tokens[i - 1].kind == "IDENT" and tokens[i - 1].value == "fn")
                ):
                    violations.append(
                        f"{rel}:{tok.line}: imported host-FS call `{chain[0]}()` forbidden outside commit scope"
                    )

            # OpenOptions::new()...write(true)/.create(true) outside commit scope
            if (
                not in_commit
                and len(chain) >= 2
                and chain[-2] == "OpenOptions"
                and chain[-1] == "new"
                and is_call
            ):
                # Look ahead until ';' for .write(true) / .create(true) / .create_new(true) / .append(true) / .truncate(true)
                k = j + 1
                while k < n and not (tokens[k].kind == "PUNCT" and tokens[k].value == ";"):
                    if (
                        tokens[k].kind == "PUNCT"
                        and tokens[k].value == "."
                        and k + 3 < n
                        and tokens[k + 1].kind == "IDENT"
                        and tokens[k + 1].value in ("write", "create", "create_new", "append", "truncate")
                        and tokens[k + 2].kind == "PUNCT"
                        and tokens[k + 2].value == "("
                        and tokens[k + 3].kind == "IDENT"
                        and tokens[k + 3].value == "true"
                    ):
                        violations.append(
                            f"{rel}:{tokens[k + 1].line}: `OpenOptions::{tokens[k + 1].value}(true)` forbidden outside commit scope"
                        )
                        break
                    k += 1

            i = j + 1
            continue

        i += 1

    return violations


def _audit_cargo_toml(cargo_path: Path) -> list[str]:
    violations: list[str] = []
    if not cargo_path.is_file():
        return violations
    text = cargo_path.read_text(encoding="utf-8", errors="ignore")
    in_deps = False
    for line_no, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.split("#", 1)[0].strip()
        if not stripped:
            continue
        if stripped.startswith("["):
            section = stripped.strip("[]").strip().lower()
            in_deps = section.endswith("dependencies") or section.startswith("patch.")
            continue
        if not in_deps:
            continue

        # Check crate name
        m_dep = re.match(r"^([A-Za-z0-9_-]+)\s*=", stripped)
        if m_dep:
            dep_name = m_dep.group(1).lower()
            if dep_name in BANNED_CRATES:
                violations.append(f"Cargo.toml:{line_no}: banned dependency crate `{dep_name}`")

        # Check path = "..." escaping workspace or git = "..."
        m_path = re.search(r'path\s*=\s*"([^"]+)"', stripped)
        if m_path:
            p = m_path.group(1)
            if p.startswith("/") or p.startswith(".."):
                violations.append(f"Cargo.toml:{line_no}: out-of-workspace path dependency {p!r} banned")
        if re.search(r'\bgit\s*=\s*"', stripped):
            violations.append(f"Cargo.toml:{line_no}: external git dependency banned")

    return violations


def audit_workspace(workspace_dir: Path) -> RustAuditReport:
    """Run full static confinement audit on a candidate Rust workspace."""
    root = Path(workspace_dir).resolve()
    violations: list[str] = []
    files_scanned = 0

    if not root.exists():
        return RustAuditReport(ok=False, violations=[f"workspace does not exist: {root}"])

    cargo_toml = root / "Cargo.toml"
    if cargo_toml.is_file():
        files_scanned += 1
        violations.extend(_audit_cargo_toml(cargo_toml))

    rs_files: list[Path] = []
    for path in sorted(root.rglob("*.rs")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(p in IGNORED_DIRS for p in rel_parts):
            continue
        rs_files.append(path)

    for path in rs_files:
        files_scanned += 1
        rel = path.relative_to(root).as_posix()
        violations.extend(_audit_rust_file(path, rel, is_build_rs=(rel == "build.rs")))

    # Deduplicate preserving order
    deduped: list[str] = []
    seen: set[str] = set()
    for v in violations:
        if v not in seen:
            seen.add(v)
            deduped.append(v)

    return RustAuditReport(
        ok=len(deduped) == 0,
        violations=deduped,
        files_scanned=files_scanned,
        details={
            "rust_files": len(rs_files),
            "cargo_toml_present": cargo_toml.is_file(),
        },
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Static Rust confinement auditor for OmegaBox (E6)")
    ap.add_argument("--workspace", required=True, help="Candidate workspace directory")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args()

    report = audit_workspace(Path(args.workspace))
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        status = "PASS" if report.ok else "FAIL"
        print(f"rust_audit: {status} ({report.files_scanned} files scanned, {len(report.violations)} violations)")
        for v in report.violations:
            print(f"  - {v}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
