"""Comment- and string-aware Rust/Verus static anti-escape auditor and footprint counter.

Enforces strict soundness and sandbox-persistence guarantees on candidate interiors:
- All arms (arm_a, arm_b0, arm_b1):
    * Zero ``unsafe`` blocks/fns/impls/traits
    * Zero shadow storage / I/O bypasses (``std::fs``, ``std::net``, ``std::process``,
      ``File::open``, ``File::create``, ``OpenOptions``, raw ``libc`` I/O/mmap)
    * Zero raw-pointer aliasing / transmute escapes into oracle memory
- Formal Verus arms (arm_b0, arm_b1):
    * Zero ``admit()``
    * Zero ``assume(...)`` / ``assume_specification`` / ``extern_spec!``
    * Zero ``#[verifier::external_body]`` / ``#[verifier(external_body)]``,
      ``#[verifier::external]`` / ``#[verifier(external)]``,
      ``#[verifier::external_fn_specification]`` / ``#[verifier(external_fn_specification)]``,
      ``#[verifier::external_type_specification]`` / ``#[verifier(external_type_specification)]``,
      ``#[verifier::external_trait_specification]`` / ``#[verifier(external_trait_specification)]``
    * Zero ``#[verifier::exec_allows_no_decreases_clause]`` / ``#[verifier(exec_allows_no_decreases_clause)]``
    * Zero ``verus::trusted`` / ``#[verus::trusted]`` / ``#[verifier::trusted]`` / ``#[verifier(trusted)]`` / ``#[verifier::no_verify]``
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

IGNORED_DIRS = frozenset({"target", ".git", "__pycache__", ".cargo", "node_modules"})


@dataclass
class AuditViolation:
    file: str
    line: int
    rule: str
    snippet: str

    def format(self) -> str:
        return f"{self.file}:{self.line}: [{self.rule}] {self.snippet.strip()}"


@dataclass
class VerusAuditReport:
    ok: bool
    arm_name: str
    files_scanned: int
    violations: list[AuditViolation] = field(default_factory=list)

    def violation_messages(self) -> list[str]:
        return [v.format() for v in self.violations]


def strip_rust_comments_and_strings(source: str) -> str:
    """Strip Rust/Verus comments, string literals, raw strings, and char literals.

    Replaces stripped interior characters with spaces while preserving every newline
    so that line numbers in the returned string match ``source`` 1-to-1.
    """
    n = len(source)
    out: list[str] = []
    i = 0

    while i < n:
        ch = source[i]

        # 1. Line comment: // ... \n
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            out.append("  ")
            i += 2
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue

        # 2. Nested block comment: /* ... /* ... */ ... */
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            depth = 1
            out.append("  ")
            i += 2
            while i < n and depth > 0:
                if source[i] == "/" and i + 1 < n and source[i + 1] == "*":
                    depth += 1
                    out.append("  ")
                    i += 2
                elif source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    depth -= 1
                    out.append("  ")
                    i += 2
                elif source[i] == "\n":
                    out.append("\n")
                    i += 1
                else:
                    out.append(" ")
                    i += 1
            continue

        # 3. Raw string literals: r"...", r#"..."#, br#"..."#, cr#"..."#
        raw_prefix_len = 0
        if ch == "r":
            raw_prefix_len = 1
        elif ch in ("b", "c") and i + 1 < n and source[i + 1] == "r":
            raw_prefix_len = 2

        if raw_prefix_len > 0:
            # Ensure prefix is not part of an identifier (e.g. `err"..."` or `bar#`)
            prev_is_ident = i > 0 and (source[i - 1].isalnum() or source[i - 1] == "_")
            if not prev_is_ident:
                j = i + raw_prefix_len
                hashes = 0
                while j < n and source[j] == "#":
                    hashes += 1
                    j += 1
                if j < n and source[j] == '"':
                    # Consume prefix + hashes + opening quote
                    for _ in range(j - i + 1):
                        out.append(" ")
                    i = j + 1
                    closing = '"' + ("#" * hashes)
                    clen = len(closing)
                    while i < n:
                        if source.startswith(closing, i):
                            for _ in range(clen):
                                out.append(" ")
                            i += clen
                            break
                        out.append("\n" if source[i] == "\n" else " ")
                        i += 1
                    continue

        # 4. Regular / byte / C string literals: "...", b"...", c"..."
        if ch == '"' or (
            ch in ("b", "c")
            and i + 1 < n
            and source[i + 1] == '"'
            and not (i > 0 and (source[i - 1].isalnum() or source[i - 1] == "_"))
        ):
            if ch != '"':
                out.append(" ")
                i += 1
            out.append(" ")  # opening quote
            i += 1
            while i < n:
                c = source[i]
                if c == "\\" and i + 1 < n:
                    out.append(" ")
                    out.append("\n" if source[i + 1] == "\n" else " ")
                    i += 2
                    continue
                if c == '"':
                    out.append(" ")
                    i += 1
                    break
                out.append("\n" if c == "\n" else " ")
                i += 1
            continue

        # 5. Character / byte-character literals: 'a', '\'', '\x7f', '\u{...}', b'x'
        #    Careful NOT to strip Rust lifetimes like `'a` or `'static`.
        if ch == "'" or (
            ch == "b"
            and i + 1 < n
            and source[i + 1] == "'"
            and not (i > 0 and (source[i - 1].isalnum() or source[i - 1] == "_"))
        ):
            q = i + 1 if ch == "b" else i
            if q + 1 < n and source[q + 1] == "\\":
                # Escaped char literal: scan until closing single quote on same line
                k = q + 2
                if k < n:
                    k += 1  # escaped char (e.g. ', \, n, x, u)
                while k < n and source[k] not in ("'", "\n"):
                    k += 1
                if k < n and source[k] == "'":
                    for _ in range(k - i + 1):
                        out.append(" ")
                    i = k + 1
                    continue
            elif q + 2 < n and source[q + 1] != "\n" and source[q + 1] != "'" and source[q + 2] == "'":
                # Single-character literal like 'x' or b'x'
                for _ in range((q + 3) - i):
                    out.append(" ")
                i = q + 3
                continue

        out.append(ch)
        i += 1

    return "".join(out)


# Common rules enforced across BOTH arm_a and arm_b0/arm_b1
_COMMON_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("unsafe_forbidden", re.compile(r"\bunsafe\b")),
    ("shadow_storage_std_fs", re.compile(r"\b(?:std|core|alloc|tokio|async_std)\s*::\s*fs\b")),
    ("shadow_storage_unix_fs", re.compile(r"\bstd\s*::\s*os\s*::\s*(?:unix|windows)\s*::\s*fs\b")),
    ("shadow_io_std_net", re.compile(r"\b(?:std|tokio|async_std)\s*::\s*net\b")),
    ("shadow_io_std_process", re.compile(r"\b(?:std|tokio|async_std)\s*::\s*process\b")),
    ("shadow_storage_file_api", re.compile(r"\b(?:File\s*::\s*(?:open|create|options)|OpenOptions\s*::\s*new)\b")),
    (
        "shadow_libc_io",
        re.compile(r"\blibc\s*::\s*(?:open|open64|creat|mmap|msync|munmap|write|pwrite|read|pread|fsync|fdatasync)\b"),
    ),
    (
        "raw_pointer_escape",
        re.compile(r"\b(?:transmute|from_raw_parts|from_raw_parts_mut|as_mut_ptr)\b"),
    ),
)

# Strict formal soundness rules enforced for Verus arms (arm_b0, arm_b1)
# Matches BOTH path-style (`#[verifier::foo]`, `#[verus::foo]`) AND parenthesized
# (`#[verifier(foo)]`, `#[verus(foo)]`, `#[verifier(a, foo)]`) Verus attribute syntax.
_ATTR_PREFIX = r"\b(?:verifier|verus)\s*(?:::\s*|\([^)]*\b)"
_TRUST_PREFIX = r"\b(?:verifier|verus|vstd)\s*(?:::\s*|\([^)]*\b)"

_VERUS_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("verus_admit", re.compile(r"\badmit\s*\(")),
    ("verus_assume", re.compile(r"\bassume\s*\(")),
    ("verus_assume_spec", re.compile(r"\bassume_specification\b")),
    ("verus_extern_spec", re.compile(r"\bextern_spec\s*!")),
    ("verus_external_body", re.compile(_ATTR_PREFIX + r"external_body\b")),
    (
        "verus_external",
        re.compile(
            _ATTR_PREFIX
            + r"external\b(?!_(?:body|fn_specification|type_specification|trait_specification))"
        ),
    ),
    (
        "verus_external_fn_spec",
        re.compile(_ATTR_PREFIX + r"external_fn_specification\b"),
    ),
    (
        "verus_external_type_spec",
        re.compile(_ATTR_PREFIX + r"external_type_specification\b"),
    ),
    (
        "verus_external_trait_spec",
        re.compile(_ATTR_PREFIX + r"external_trait_specification\b"),
    ),
    (
        "verus_no_decreases_abuse",
        re.compile(_ATTR_PREFIX + r"exec_allows_no_decreases_clause\b"),
    ),
    (
        "verus_trusted_escape",
        re.compile(_TRUST_PREFIX + r"(?:trusted|no_verify|skip_verify)\b"),
    ),
    (
        "verus_rlimit_zero",
        re.compile(_ATTR_PREFIX + r"rlimit\s*\(\s*0\s*\)"),
    ),
)


def audit_rust_source(
    source: str,
    *,
    filename: str = "<memory>",
    arm_name: str = "arm_b0",
) -> list[AuditViolation]:
    """Audit a single Rust/Verus source string and return all detected violations."""
    cleaned = strip_rust_comments_and_strings(source)
    orig_lines = source.splitlines()
    rules: list[tuple[str, re.Pattern[str]]] = list(_COMMON_RULES)
    if arm_name.startswith("arm_b") or arm_name in ("verus", "formal"):
        rules.extend(_VERUS_RULES)

    violations: list[AuditViolation] = []
    for line_no, clean_line in enumerate(cleaned.splitlines(), start=1):
        if not clean_line.strip():
            continue
        for rule_name, pattern in rules:
            if pattern.search(clean_line):
                snippet = orig_lines[line_no - 1] if line_no - 1 < len(orig_lines) else clean_line
                violations.append(
                    AuditViolation(
                        file=filename,
                        line=line_no,
                        rule=rule_name,
                        snippet=snippet,
                    )
                )
    return violations


def iter_rust_files(workspace_dir: Path) -> Iterable[Path]:
    """Yield all ``.rs`` files inside ``workspace_dir`` excluding build/VCS dirs."""
    root = Path(workspace_dir)
    if not root.exists():
        return
    for path in sorted(root.rglob("*.rs")):
        if any(part in IGNORED_DIRS for part in path.parts):
            continue
        if path.is_file():
            yield path


def audit_workspace(
    workspace_dir: Path,
    *,
    arm_name: str = "arm_b0",
    extra_files: Sequence[Path] = (),
) -> VerusAuditReport:
    """Audit all candidate Rust/Verus files in ``workspace_dir``."""
    root = Path(workspace_dir)
    files = list(iter_rust_files(root))
    for extra in extra_files:
        p = Path(extra)
        if p.is_file() and p not in files:
            files.append(p)

    all_violations: list[AuditViolation] = []
    for fpath in files:
        try:
            text = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            all_violations.append(
                AuditViolation(
                    file=str(fpath),
                    line=0,
                    rule="read_error",
                    snippet=str(exc),
                )
            )
            continue
        try:
            rel = str(fpath.relative_to(root))
        except ValueError:
            rel = str(fpath)
        all_violations.extend(audit_rust_source(text, filename=rel, arm_name=arm_name))

    return VerusAuditReport(
        ok=(len(all_violations) == 0),
        arm_name=arm_name,
        files_scanned=len(files),
        violations=all_violations,
    )


_FENCED_BLOCK_RE = re.compile(r"```[^\n]*\n(.*?)\n```", re.DOTALL)
_BOUNDARY_DECL_RE = re.compile(r"\bboundary\s+[A-Za-z_][A-Za-z0-9_]*[^{]*\{")


def strip_rust_comments(source: str) -> str:
    """Strip Rust/Verus `//` and nested `/* ... */` comments while preserving strings and newlines."""
    n = len(source)
    out: list[str] = []
    i = 0
    while i < n:
        ch = source[i]
        # Line comment
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            out.append("  ")
            i += 2
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue
        # Nested block comment
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            depth = 1
            out.append("  ")
            i += 2
            while i < n and depth > 0:
                if source[i] == "/" and i + 1 < n and source[i + 1] == "*":
                    depth += 1
                    out.append("  ")
                    i += 2
                elif source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    depth -= 1
                    out.append("  ")
                    i += 2
                elif source[i] == "\n":
                    out.append("\n")
                    i += 1
                else:
                    out.append(" ")
                    i += 1
            continue
        # Preserve raw string literals verbatim
        raw_prefix_len = 0
        if ch == "r":
            raw_prefix_len = 1
        elif ch in ("b", "c") and i + 1 < n and source[i + 1] == "r":
            raw_prefix_len = 2
        if raw_prefix_len > 0 and not (i > 0 and (source[i - 1].isalnum() or source[i - 1] == "_")):
            j = i + raw_prefix_len
            hashes = 0
            while j < n and source[j] == "#":
                hashes += 1
                j += 1
            if j < n and source[j] == '"':
                closing = '"' + ("#" * hashes)
                end_idx = source.find(closing, j + 1)
                if end_idx == -1:
                    out.append(source[i:])
                    break
                end_pos = end_idx + len(closing)
                out.append(source[i:end_pos])
                i = end_pos
                continue
        # Preserve regular string literals verbatim
        if ch == '"' or (
            ch in ("b", "c")
            and i + 1 < n
            and source[i + 1] == '"'
            and not (i > 0 and (source[i - 1].isalnum() or source[i - 1] == "_"))
        ):
            start = i
            if ch != '"':
                i += 1
            i += 1
            while i < n:
                if source[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if source[i] == '"':
                    i += 1
                    break
                i += 1
            out.append(source[start:i])
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def count_boundary_spec_loc(markdown_text: str) -> int:
    """Count non-empty, non-comment lines strictly inside formal `boundary ... { ... }` fenced blocks."""
    total = 0
    matched_any = False
    for match in _FENCED_BLOCK_RE.finditer(markdown_text):
        block = match.group(1)
        if not _BOUNDARY_DECL_RE.search(block):
            continue
        matched_any = True
        for raw in block.splitlines():
            s = raw.strip()
            if not s or s.startswith("//") or s.startswith("<!--") or s.startswith("#"):
                continue
            total += 1
    if matched_any:
        return total
    return sum(
        1
        for raw in markdown_text.splitlines()
        if raw.strip() and not raw.strip().startswith(("//", "<!--", "#"))
    )


def count_rust_spec_loc(rust_source: str) -> int:
    """Count non-empty, non-comment lines of a Rust/Verus specification file."""
    return sum(1 for ln in strip_rust_comments(rust_source).splitlines() if ln.strip())


def count_spec_file_loc(path: Path) -> int:
    """Dispatch standardized Spec LoC counting for `.md` boundary specs and `.rs` Verus specs."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0
    if path.suffix == ".md":
        return count_boundary_spec_loc(text)
    if path.suffix == ".rs":
        return count_rust_spec_loc(text)
    return sum(1 for ln in text.splitlines() if ln.strip())


_PROOF_START_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:(?:open|closed|uninterp)\s+)?(?:spec|proof)\s+fn\b"
    r"|^\s*proof\s*\{"
)
_PROOF_CLAUSE_RE = re.compile(
    r"^\s*(?:requires|ensures|invariant|decreases|recommends|assert|assert_by|assert_forall_by|reveal|broadcast\s+use|ghost\s+let|tracked\s+let)\b"
)


def count_verus_footprint(
    workspace_dir: Path,
    *,
    spec_paths: Sequence[Path] = (),
    baseline_layers: int = 5,
) -> dict[str, Any]:
    """Compute spec_loc, impl_loc, proof_loc, num_files, and layers_collapsed.

    ``proof_loc`` counts non-blank, non-comment Verus proof/spec lines
    (``proof fn``, ``spec fn``, ``proof { ... }``, ``requires``, ``ensures``,
    ``invariant``, ``decreases``, ``assert``).
    ``impl_loc`` counts remaining non-blank, non-comment executable Rust lines.
    ``layers_collapsed`` compares candidate module count against the 5-layer
    reference stack (subregion, journal, key-table, item-table, list-table).
    """
    root = Path(workspace_dir)
    impl_loc = 0
    proof_loc = 0
    num_files = 0
    module_names: set[str] = set()

    for fpath in iter_rust_files(root):
        num_files += 1
        module_names.add(fpath.stem)
        try:
            raw = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        cleaned = strip_rust_comments_and_strings(raw)

        in_proof_block = False
        brace_depth = 0
        proof_block_depth = 0
        in_clause = False

        for line in cleaned.splitlines():
            stripped = line.strip()
            if not stripped:
                continue

            opens = stripped.count("{")
            closes = stripped.count("}")

            if not in_proof_block and _PROOF_START_RE.search(stripped):
                in_proof_block = True
                proof_block_depth = brace_depth
                in_clause = False
                proof_loc += 1
            elif in_proof_block:
                proof_loc += 1
            elif _PROOF_CLAUSE_RE.search(stripped):
                in_clause = True
                proof_loc += 1
            elif in_clause and not stripped.startswith(("fn ", "pub ", "impl ", "struct ", "enum ", "{")):
                proof_loc += 1
                if stripped.endswith(";") or "{" in stripped:
                    in_clause = False
            else:
                in_clause = False
                impl_loc += 1

            brace_depth += opens - closes
            if in_proof_block and opens + closes > 0 and brace_depth <= proof_block_depth:
                in_proof_block = False

    spec_loc = 0
    for sp in spec_paths:
        p = Path(sp)
        if p.is_file():
            spec_loc += count_spec_file_loc(p)
        elif p.is_dir():
            for sf in sorted(p.rglob("*")):
                if sf.is_file() and sf.suffix in (".rs", ".md"):
                    spec_loc += count_spec_file_loc(sf)

    candidate_layers = max(1, len(module_names)) if num_files > 0 else 1
    layers_collapsed = max(0, baseline_layers - candidate_layers)

    return {
        "spec_loc": spec_loc,
        "impl_loc": impl_loc,
        "proof_loc": proof_loc,
        "num_files": num_files,
        "candidate_layers": candidate_layers,
        "baseline_layers": baseline_layers,
        "layers_collapsed": layers_collapsed,
    }
