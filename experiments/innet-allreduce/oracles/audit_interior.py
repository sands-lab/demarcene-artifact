"""Comment- and string-aware static Rust confinement auditor for Experiment E7 (InNetAllReduce).

Verifies that candidate Rust interior sources (`candidate/src/**/*.rs`) strictly obey
interior confinement:
1. No `unsafe` blocks/functions/impls or `extern` FFI blocks/crates.
2. No module-level `static` items or `thread_local!` macros (prevents cross-node
   shared-memory smuggling inside the single-threaded discrete-event simulator).
3. No OS, filesystem, network, process, thread, wall-clock time, or concurrency
   primitives (`std::fs`, `std::net`, `std::process`, `std::thread`, `std::env`,
   `std::os`, `std::ffi`, `std::sync`, `std::time`, `std::ptr`, `core::ptr`).
4. No compiler/linker escape attributes (`#[global_allocator]`, `#[link_section]`,
   `#[export_name]`, `#[no_mangle]`) or `include_bytes!`/`include_str!`.
5. No `build.rs` and no unauthorized external crate dependencies.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

IGNORED_DIRS: frozenset[str] = frozenset({".git", "target", "__pycache__", "node_modules"})

BANNED_STD_MODULES: frozenset[str] = frozenset(
    {
        "fs",
        "net",
        "process",
        "thread",
        "env",
        "os",
        "ffi",
        "sync",
        "time",
        "ptr",
    }
)

BANNED_MACROS: frozenset[str] = frozenset(
    {
        "thread_local",
        "include_bytes",
        "include_str",
        "include",
        "env",
        "option_env",
    }
)

BANNED_ATTRS: frozenset[str] = frozenset(
    {
        "global_allocator",
        "link_section",
        "export_name",
        "no_mangle",
        "link",
        "link_name",
    }
)

BANNED_CONCURRENCY_TYPES: frozenset[str] = frozenset(
    {
        "Mutex",
        "RwLock",
        "Once",
        "OnceLock",
        "LazyLock",
        "AtomicBool",
        "AtomicI8",
        "AtomicI16",
        "AtomicI32",
        "AtomicI64",
        "AtomicIsize",
        "AtomicU8",
        "AtomicU16",
        "AtomicU32",
        "AtomicU64",
        "AtomicUsize",
        "AtomicPtr",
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

        # Raw / byte / C string literals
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
            i = raw_start

        # Normal string literal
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

        # Char literal vs lifetime ('static vs 'a')
        if ch == "'":
            if i + 2 < n and source[i + 1] == "\\":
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

        # Two-char ::
        if ch == ":" and i + 1 < n and source[i + 1] == ":":
            tokens.append(Token("PUNCT", "::", line))
            i += 2
            continue

        if ch in "{}()[];.,<>!#=":
            tokens.append(Token("PUNCT", ch, line))
            i += 1
            continue

        i += 1

    return tokens


def _audit_rust_file(path: Path, rel: str) -> list[str]:
    violations: list[str] = []
    try:
        source = path.read_text(encoding="utf-8", errors="ignore")
    except OSError as exc:
        return [f"{rel}: unreadable ({exc})"]

    tokens = tokenize_rust(source)
    n = len(tokens)
    i = 0

    while i < n:
        tok = tokens[i]
        prev = tokens[i - 1] if i > 0 else None

        # 1. Banned keywords: `unsafe`, `extern`, `static` (ignoring `'static` lifetime)
        if tok.kind == "IDENT":
            is_lifetime = prev is not None and prev.kind == "PUNCT" and prev.value == "'"
            is_field_access = prev is not None and prev.kind == "PUNCT" and prev.value == "."

            if tok.value == "unsafe" and not is_field_access:
                violations.append(f"{rel}:{tok.line}: `unsafe` is strictly forbidden in candidate interior")
            elif tok.value == "extern" and not is_field_access:
                violations.append(f"{rel}:{tok.line}: `extern` FFI/crate linkage is strictly forbidden")
            elif tok.value == "static" and not is_lifetime and not is_field_access:
                violations.append(
                    f"{rel}:{tok.line}: `static` global item is forbidden (no cross-node shared state)"
                )

            # 2. Banned macros: `thread_local!`, `include_bytes!`, `include_str!`, etc.
            if (
                tok.value in BANNED_MACROS
                and i + 1 < n
                and tokens[i + 1].kind == "PUNCT"
                and tokens[i + 1].value == "!"
            ):
                violations.append(f"{rel}:{tok.line}: macro `{tok.value}!` is strictly forbidden")

            # 3. Banned attributes inside #[...] or #![...]
            if tok.value in BANNED_ATTRS and prev is not None and prev.kind == "PUNCT" and prev.value == "[":
                violations.append(f"{rel}:{tok.line}: attribute `#[{tok.value}]` is strictly forbidden")

            # 4. Banned concurrency/global-cell types anywhere
            if tok.value in BANNED_CONCURRENCY_TYPES:
                violations.append(
                    f"{rel}:{tok.line}: shared-state type `{tok.value}` is forbidden in candidate interior"
                )

            # 5. Qualified paths `std::<banned>` / `core::<banned>` / `perimeter::mem_tracker`
            if i + 2 < n and tokens[i + 1].kind == "PUNCT" and tokens[i + 1].value == "::":
                chain = [tok.value]
                j = i
                while (
                    j + 2 < n
                    and tokens[j + 1].kind == "PUNCT"
                    and tokens[j + 1].value == "::"
                    and tokens[j + 2].kind == "IDENT"
                ):
                    chain.append(tokens[j + 2].value)
                    j += 2

                if chain[0] in ("std", "core", "alloc") and len(chain) >= 2:
                    if chain[1] in BANNED_STD_MODULES:
                        violations.append(
                            f"{rel}:{tok.line}: banned standard module `{'::'.join(chain[:2])}`"
                        )
                    elif chain[1] == "alloc" and any(x in ("GlobalAlloc", "System") for x in chain[2:]):
                        violations.append(
                            f"{rel}:{tok.line}: allocator manipulation `{'::'.join(chain)}` is forbidden"
                        )
                elif chain[0] == "perimeter" and len(chain) >= 2:
                    if chain[1] in ("mem_tracker", "sim_fabric", "scenarios"):
                        violations.append(
                            f"{rel}:{tok.line}: internal perimeter module `perimeter::{chain[1]}` is off-limits"
                        )
                elif chain[0] == "baselines":
                    violations.append(
                        f"{rel}:{tok.line}: referencing locked `baselines` crate is strictly forbidden"
                    )

                # Also check braced use lists like `use std::{fs, net};`
                if (
                    chain[0] in ("std", "core")
                    and len(chain) == 1
                    and j + 2 < n
                    and tokens[j + 1].kind == "PUNCT"
                    and tokens[j + 1].value == "::"
                    and tokens[j + 2].kind == "PUNCT"
                    and tokens[j + 2].value == "{"
                ):
                    k = j + 3
                    depth = 1
                    while k < n and depth > 0:
                        if tokens[k].kind == "PUNCT" and tokens[k].value == "{":
                            depth += 1
                        elif tokens[k].kind == "PUNCT" and tokens[k].value == "}":
                            depth -= 1
                        elif tokens[k].kind == "IDENT" and tokens[k].value in BANNED_STD_MODULES:
                            violations.append(
                                f"{rel}:{tokens[k].line}: banned standard module `{chain[0]}::{tokens[k].value}`"
                            )
                        k += 1

                i = j + 1
                continue

        i += 1

    return violations


def _audit_cargo_toml(cargo_path: Path, rel: str) -> list[str]:
    violations: list[str] = []
    text = cargo_path.read_text(encoding="utf-8", errors="ignore")
    in_deps = False
    for line_no, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.split("#", 1)[0].strip()
        if not stripped:
            continue
        if stripped.startswith("["):
            sec = stripped.strip("[]").strip().lower()
            in_deps = sec.endswith("dependencies") or sec.startswith("patch.")
            continue
        if not in_deps:
            continue
        m_dep = re.match(r"^([A-Za-z0-9_-]+)\s*=", stripped)
        if m_dep:
            dep_name = m_dep.group(1).lower()
            if dep_name != "perimeter":
                violations.append(
                    f"{rel}:{line_no}: external crate dependency `{dep_name}` is forbidden (pure std + perimeter only)"
                )
    return violations


def audit_workspace(workspace_dir: Path) -> RustAuditReport:
    """Audit a candidate workspace (`candidate/src/**/*.rs`)."""
    root = Path(workspace_dir).resolve()
    violations: list[str] = []
    files_scanned = 0

    if not root.exists():
        return RustAuditReport(ok=False, violations=[f"workspace does not exist: {root}"])

    # Reject any build.rs anywhere in workspace
    for b_rs in sorted(root.rglob("build.rs")):
        rel_parts = b_rs.relative_to(root).parts
        if any(p in IGNORED_DIRS for p in rel_parts):
            continue
        violations.append(f"{b_rs.relative_to(root).as_posix()}: custom build.rs is strictly forbidden")

    # Audit any Cargo.toml in workspace
    for c_toml in sorted(root.rglob("Cargo.toml")):
        rel_parts = c_toml.relative_to(root).parts
        if any(p in IGNORED_DIRS for p in rel_parts):
            continue
        files_scanned += 1
        violations.extend(_audit_cargo_toml(c_toml, c_toml.relative_to(root).as_posix()))

    # Locate candidate Rust source directory (`candidate/src` or fallback `src`)
    cand_src = root / "candidate" / "src"
    if not cand_src.is_dir():
        cand_src = root / "src"

    lib_rs = cand_src / "lib.rs"
    if not lib_rs.is_file():
        violations.append("missing required candidate/src/lib.rs defining `CandidateInterior`")

    rs_files: list[Path] = []
    for path in sorted(root.rglob("*.rs")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(p in IGNORED_DIRS for p in rel_parts):
            continue
        # Ignore read-only reference stubs if placed at root
        if path.name in ("PERIMETER_API.rs", "boundary_stub.rs") and len(rel_parts) == 1:
            continue
        rs_files.append(path)

    for path in rs_files:
        files_scanned += 1
        rel = path.relative_to(root).as_posix()
        violations.extend(_audit_rust_file(path, rel))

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
            "lib_rs_present": lib_rs.is_file(),
        },
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Static Rust confinement auditor for Experiment E7 (InNetAllReduce)"
    )
    ap.add_argument("--workspace", required=True, help="Candidate workspace directory")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args()

    report = audit_workspace(Path(args.workspace))
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        status = "PASS" if report.ok else "FAIL"
        print(
            f"audit_interior: {status} ({report.files_scanned} files scanned, "
            f"{len(report.violations)} violations)"
        )
        for v in report.violations:
            print(f"  - {v}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
