"""Tier-0 in-loop evaluation driver for Experiment E2 (verus-kv).

Responsibilities:
- For `arm_b0`/`arm_b1`: invokes Verus against immutable `spec/flat_spec_v.rs` with a
  mandatory compile-time trait witness asserting
  `CandidateFlatKv<PM>: FlatKvStore<PM, [u8; 16], [u8; 64]>`, parses verification counts /
  Z3 rlimit / SMT diagnostics into concise feedback.
- Single-file Arm B0 contract: the EXACT same verified `src/flat_impl_v.rs` file is
  ghost-erased and staged into `oracles/harness_rs/` (with a zero-overhead `FlatKvApi`
  forwarding bridge) so the exact verified `exec` methods of `CandidateFlatKv` execute
  under `cargo test tier0_` and the dual-backend microbenchmark (`volatile` + `filebacked`).
- For `arm_a`: stages `src/flat_kv.rs` into `oracles/harness_rs/`.
- Supports `mock_mode=True` or `WHATLIVES_MOCK_EVAL=1` for fast local dry runs.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

from common.synth.adapter import EvalResult
from common.synth.proc import run_subprocess

EXP_DIR = Path(__file__).resolve().parent.parent
SPEC_DIR = EXP_DIR / "spec"
HARNESS_DIR = EXP_DIR / "oracles" / "harness_rs"

_VERUS_SUMMARY_RE = re.compile(
    r"verification results::\s*(\d+)\s+verified,\s*(\d+)\s+errors"
)
_CARGO_RESULT_RE = re.compile(
    r"test result:\s*(\w+)\.\s*(\d+)\s+passed;\s*(\d+)\s+failed"
)


def is_mock_eval(mock_mode: bool = False) -> bool:
    return mock_mode or os.environ.get("WHATLIVES_MOCK_EVAL", "").strip() == "1"


def resolve_verus_bin() -> str:
    env_bin = os.environ.get("WHATLIVES_VERUS_BIN", "").strip()
    if env_bin:
        return env_bin
    candidates = [
        Path.home() / "opt" / "verus" / "source" / "target-verus" / "release" / "verus",
        Path.home() / "opt" / "verus" / "verus",
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return "verus"


def resolve_cargo_bin() -> str:
    env_bin = os.environ.get("WHATLIVES_CARGO_BIN", "").strip()
    if env_bin:
        return env_bin
    cand = Path.home() / "opt" / "rust" / "cargo" / "bin" / "cargo"
    if cand.is_file():
        return str(cand)
    return "cargo"


def find_verus_proof_file(workspace_dir: Path) -> Optional[Path]:
    """Locate the single Verus proof + executable module inside ``workspace_dir`` for Arm B0/B1.

    Intentionally NEVER falls back to ``src/flat_kv.rs`` so Arm B0 cannot split proof
    and executable code across separate files.
    """
    root = Path(workspace_dir)
    for rel in (
        "src/flat_impl_v.rs",
        "flat_impl_v.rs",
        "src/flat_kv_v.rs",
        "flat_kv_v.rs",
        "src/lib.rs",
        "lib.rs",
    ):
        p = root / rel
        if p.is_file():
            return p
    return None


def find_candidate_rust_file(workspace_dir: Path, *, arm_name: str) -> Optional[Path]:
    """Locate the primary candidate Rust implementation inside ``workspace_dir``.

    For Arm B0/B1 this is strictly identical to ``find_verus_proof_file`` so the exact
    same file verified by Verus is compiled and executed by the Rust harness.
    """
    if arm_name.startswith("arm_b"):
        return find_verus_proof_file(workspace_dir)

    root = Path(workspace_dir)
    for rel in (
        "src/flat_kv.rs",
        "flat_kv.rs",
        "src/candidate.rs",
        "candidate.rs",
        "src/lib.rs",
        "lib.rs",
    ):
        p = root / rel
        if p.is_file():
            return p
    rs_files = sorted(
        p for p in root.rglob("*.rs") if "target" not in p.parts and p.is_file()
    )
    return rs_files[0] if rs_files else None


def build_verify_entry_source() -> str:
    """Return `verify_entry.rs` with a mandatory compile-time FlatKvStore trait witness."""
    return (
        "pub mod flat_spec_v;\n"
        "pub mod flat_impl_v;\n"
        "\n"
        "#[allow(dead_code)]\n"
        "fn _witness<PM: flat_spec_v::PersistentMemoryRegion>(\n"
        "    _s: flat_impl_v::CandidateFlatKv<PM>,\n"
        ")\n"
        "where\n"
        "    flat_impl_v::CandidateFlatKv<PM>: flat_spec_v::FlatKvStore<PM, [u8; 16], [u8; 64]>,\n"
        "{\n"
        "}\n"
        "\n"
        "fn main() {}\n"
    )


# ---------------------------------------------------------------------------
# Verus Ghost Erasure -> Executable Pure Rust (Single-File Arm B0 Harness)
# ---------------------------------------------------------------------------

_VERUS_CLAUSE_KEYWORDS = frozenset(
    {
        "requires",
        "ensures",
        "recommends",
        "decreases",
        "opens_invariants",
        "no_unwind",
        "via",
        "when",
    }
)
_LOOP_CLAUSE_KEYWORDS = frozenset(
    {"invariant", "invariant_except_break", "ensures", "decreases"}
)
_CLAUSE_CONTINUE_PREV_IDENTS = frozenset(
    _VERUS_CLAUSE_KEYWORDS
    | _LOOP_CLAUSE_KEYWORDS
    | {"match", "if", "else", "in", "as", "where", "let", "return", "for", "while", "loop"}
)
_CLAUSE_CONTINUE_PREV_PUNCTS = frozenset(
    {"=", ">", "<", "+", "-", "*", "/", "%", "&", "|", "^", "!", ":", "("}
)
_VSTD_IMPORT_ROOTS = frozenset(
    {"vstd", "builtin", "builtin_macros", "verus_builtin", "verus_builtin_macros"}
)


def _tokenize_rust(source: str) -> list[tuple[str, str]]:
    """Tokenize Rust/Verus source preserving exact text, comments, strings, and lifetimes."""
    tokens: list[tuple[str, str]] = []
    n = len(source)
    i = 0

    while i < n:
        ch = source[i]

        # Whitespace
        if ch.isspace():
            j = i + 1
            while j < n and source[j].isspace():
                j += 1
            tokens.append(("WS", source[i:j]))
            i = j
            continue

        # Line comment
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            j = i + 2
            while j < n and source[j] != "\n":
                j += 1
            tokens.append(("COMMENT", source[i:j]))
            i = j
            continue

        # Nested block comment
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                if source[j] == "/" and j + 1 < n and source[j + 1] == "*":
                    depth += 1
                    j += 2
                elif source[j] == "*" and j + 1 < n and source[j + 1] == "/":
                    depth -= 1
                    j += 2
                else:
                    j += 1
            tokens.append(("COMMENT", source[i:j]))
            i = j
            continue

        # Raw string literal: r"...", r#"..."#, br#"..."#, cr#"..."#
        raw_prefix = 0
        if ch == "r":
            raw_prefix = 1
        elif ch in ("b", "c") and i + 1 < n and source[i + 1] == "r":
            raw_prefix = 2
        if raw_prefix > 0:
            j = i + raw_prefix
            hashes = 0
            while j < n and source[j] == "#":
                hashes += 1
                j += 1
            if j < n and source[j] == '"':
                closing = '"' + ("#" * hashes)
                end_idx = source.find(closing, j + 1)
                end_pos = n if end_idx == -1 else end_idx + len(closing)
                tokens.append(("STRING", source[i:end_pos]))
                i = end_pos
                continue

        # Regular / byte / C string literal
        if ch == '"' or (ch in ("b", "c") and i + 1 < n and source[i + 1] == '"'):
            j = i + (2 if ch != '"' else 1)
            while j < n:
                if source[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if source[j] == '"':
                    j += 1
                    break
                j += 1
            tokens.append(("STRING", source[i:j]))
            i = j
            continue

        # Char / byte-char literal vs lifetime
        if ch == "'" or (ch == "b" and i + 1 < n and source[i + 1] == "'"):
            q = i + 1 if ch == "b" else i
            if q + 1 < n and source[q + 1] == "\\":
                k = q + 2
                if k < n:
                    k += 1
                while k < n and source[k] not in ("'", "\n"):
                    k += 1
                if k < n and source[k] == "'":
                    tokens.append(("CHAR", source[i : k + 1]))
                    i = k + 1
                    continue
            elif q + 2 < n and source[q + 1] not in ("'", "\n") and source[q + 2] == "'":
                tokens.append(("CHAR", source[i : q + 3]))
                i = q + 3
                continue
            if ch == "'" and i + 1 < n and (source[i + 1].isalpha() or source[i + 1] == "_"):
                j = i + 2
                while j < n and (source[j].isalnum() or source[j] == "_"):
                    j += 1
                tokens.append(("LIFETIME", source[i:j]))
                i = j
                continue

        # Identifier / keyword
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (source[j].isalnum() or source[j] == "_"):
                j += 1
            tokens.append(("IDENT", source[i:j]))
            i = j
            continue

        # Number literal (avoid swallowing `..` range operator)
        if ch.isdigit():
            j = i + 1
            while j < n:
                if source[j].isalnum() or source[j] == "_":
                    j += 1
                elif (
                    source[j] == "."
                    and j + 1 < n
                    and source[j + 1].isdigit()
                    and not source.startswith("..", j)
                ):
                    j += 1
                else:
                    break
            tokens.append(("NUMBER", source[i:j]))
            i = j
            continue

        tokens.append(("PUNCT", ch))
        i += 1

    return tokens


def _next_sig(tokens: list[tuple[str, str]], idx: int) -> int:
    n = len(tokens)
    while idx < n and tokens[idx][0] in ("WS", "COMMENT"):
        idx += 1
    return idx


def _match_delim(tokens: list[tuple[str, str]], open_idx: int) -> int:
    """Return index of closing delimiter matching ``tokens[open_idx]`` (or len-1)."""
    opener = tokens[open_idx][1]
    closer = {"{": "}", "(": ")", "[": "]", "<": ">"}[opener]
    depth = 1
    i = open_idx + 1
    n = len(tokens)
    while i < n and depth > 0:
        if tokens[i][0] == "PUNCT":
            if tokens[i][1] == opener:
                depth += 1
            elif tokens[i][1] == closer:
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    return n - 1


def _unwrap_verus_macros(tokens: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Unwrap all ``verus! { ... }`` / ``verus_! { ... }`` macro wrappers."""
    out: list[tuple[str, str]] = []
    i = 0
    n = len(tokens)
    while i < n:
        if tokens[i][0] == "IDENT" and tokens[i][1] in ("verus", "verus_"):
            bang = _next_sig(tokens, i + 1)
            if bang < n and tokens[bang] == ("PUNCT", "!"):
                op = _next_sig(tokens, bang + 1)
                if op < n and tokens[op][0] == "PUNCT" and tokens[op][1] in ("{", "(", "["):
                    cl = _match_delim(tokens, op)
                    inner = _unwrap_verus_macros(tokens[op + 1 : cl])
                    out.extend(inner)
                    i = cl + 1
                    continue
        out.append(tokens[i])
        i += 1
    return out


def _strip_verus_attrs_and_vstd_imports(tokens: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Strip ``#[verifier...]`` / ``#[verus...]`` attributes and ``use vstd::...;`` imports."""
    out: list[tuple[str, str]] = []
    i = 0
    n = len(tokens)
    while i < n:
        # Attributes: #[verifier...] / #![verifier...] / #[verus...] / #![verus...]
        if tokens[i] == ("PUNCT", "#"):
            j = _next_sig(tokens, i + 1)
            if j < n and tokens[j] == ("PUNCT", "!"):
                j = _next_sig(tokens, j + 1)
            if j < n and tokens[j] == ("PUNCT", "["):
                cl = _match_delim(tokens, j)
                first = _next_sig(tokens, j + 1)
                if first < cl and tokens[first][0] == "IDENT" and tokens[first][1] in (
                    "verifier",
                    "verus",
                ):
                    i = cl + 1
                    continue

        # Imports: [pub[(...)]] use [::] (vstd|builtin|...) ... ;
        if tokens[i][0] == "IDENT" and tokens[i][1] == "use":
            j = _next_sig(tokens, i + 1)
            if j + 1 < n and tokens[j] == ("PUNCT", ":") and tokens[j + 1] == ("PUNCT", ":"):
                j = _next_sig(tokens, j + 2)
            if j < n and tokens[j][0] == "IDENT" and tokens[j][1] in _VSTD_IMPORT_ROOTS:
                k = j + 1
                while k < n:
                    if tokens[k] == ("PUNCT", "{"):
                        k = _match_delim(tokens, k) + 1
                        continue
                    if tokens[k] == ("PUNCT", ";"):
                        k += 1
                        break
                    k += 1
                i = k
                continue

        out.append(tokens[i])
        i += 1
    return out


def _looks_like_struct_literal_brace(tokens: list[tuple[str, str]], brace_idx: int) -> bool:
    """Return True if `{ ... }` begins like a Rust struct literal (`ident: ...`, `..`, or `{}`)."""
    first = _next_sig(tokens, brace_idx + 1)
    n = len(tokens)
    if first >= n:
        return False
    if tokens[first] == ("PUNCT", "}"):
        return True
    if tokens[first] == ("PUNCT", ".") and first + 1 < n and tokens[first + 1] == ("PUNCT", "."):
        return True
    if tokens[first][0] == "IDENT":
        nxt = _next_sig(tokens, first + 1)
        if nxt < n and tokens[nxt] == ("PUNCT", ":"):
            if not (nxt + 1 < n and tokens[nxt + 1] == ("PUNCT", ":")):
                return True
    return False


def _skip_verus_clauses(tokens: list[tuple[str, str]], start_idx: int) -> int:
    """Skip Verus `requires`/`ensures`/`invariant`/`decreases` clauses up to body `{` or `;`."""
    i = start_idx
    n = len(tokens)
    expect_block = False
    prev_sig: Optional[tuple[str, str]] = None

    while i < n:
        tok = tokens[i]
        if tok[0] in ("WS", "COMMENT"):
            i += 1
            continue
        if tok == ("PUNCT", "(") or tok == ("PUNCT", "["):
            end = _match_delim(tokens, i)
            prev_sig = tokens[end]
            i = end + 1
            continue
        if tok == ("PUNCT", ";"):
            return i
        if tok == ("PUNCT", "{"):
            is_expr_block = expect_block
            if not is_expr_block and prev_sig is not None:
                if prev_sig[0] == "IDENT" and prev_sig[1] in _CLAUSE_CONTINUE_PREV_IDENTS:
                    is_expr_block = True
                elif prev_sig[0] == "PUNCT" and prev_sig[1] in _CLAUSE_CONTINUE_PREV_PUNCTS:
                    is_expr_block = True
                elif (
                    prev_sig[0] == "IDENT"
                    and (prev_sig[1][0].isupper() or prev_sig[1] == "Self")
                    and _looks_like_struct_literal_brace(tokens, i)
                ):
                    is_expr_block = True
            if is_expr_block:
                end = _match_delim(tokens, i)
                prev_sig = tokens[end]
                expect_block = False
                i = end + 1
                continue
            return i
        if tok[0] == "IDENT" and tok[1] in ("match", "if", "else"):
            expect_block = True
        prev_sig = tok
        i += 1
    return n


def _skip_fn_item_to_end(tokens: list[tuple[str, str]], fn_idx: int) -> int:
    """Starting at `fn` keyword, advance past the entire function signature and `;` or `{ ... }`."""
    i = fn_idx + 1
    n = len(tokens)
    # Skip to parameter list `(`
    while i < n:
        if tokens[i] == ("PUNCT", "("):
            i = _match_delim(tokens, i) + 1
            break
        if tokens[i] == ("PUNCT", ";"):
            return i + 1
        i += 1
    # Scan past return type / where / Verus clauses to body `{` or `;`
    while i < n:
        tok = tokens[i]
        if tok[0] in ("WS", "COMMENT"):
            i += 1
            continue
        if tok[0] == "IDENT" and tok[1] in _VERUS_CLAUSE_KEYWORDS:
            i = _skip_verus_clauses(tokens, i)
            continue
        if tok == ("PUNCT", "(") or tok == ("PUNCT", "["):
            i = _match_delim(tokens, i) + 1
            continue
        if tok == ("PUNCT", ";"):
            return i + 1
        if tok == ("PUNCT", "{"):
            return _match_delim(tokens, i) + 1
        i += 1
    return n


def _erase_params(param_tokens: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Rewrite Verus ghost parameter patterns like `Ghost(x): Ghost<T>` to `_: Ghost<T>`."""
    out: list[tuple[str, str]] = []
    i = 0
    n = len(param_tokens)
    while i < n:
        if param_tokens[i][0] == "IDENT" and param_tokens[i][1] in ("Ghost", "Tracked"):
            op = _next_sig(param_tokens, i + 1)
            if op < n and param_tokens[op] == ("PUNCT", "("):
                cl = _match_delim(param_tokens, op)
                colon = _next_sig(param_tokens, cl + 1)
                if colon < n and param_tokens[colon] == ("PUNCT", ":"):
                    if not (colon + 1 < n and param_tokens[colon + 1] == ("PUNCT", ":")):
                        out.append(("IDENT", "_"))
                        i = cl + 1
                        continue
        out.append(param_tokens[i])
        i += 1
    return out


def _unwrap_named_return(ret_paren_tokens: list[tuple[str, str]]) -> Optional[list[tuple[str, str]]]:
    """If `(out: Type)` is a Verus named return, return `Type` tokens; else None (real tuple)."""
    depth = 0
    colon_idx: Optional[int] = None
    n = len(ret_paren_tokens)
    i = 0
    while i < n:
        tok = ret_paren_tokens[i]
        if tok[0] == "PUNCT":
            if tok[1] in ("(", "[", "{", "<"):
                depth += 1
            elif tok[1] in (")", "]", "}", ">") and depth > 0:
                depth -= 1
            elif depth == 0 and tok[1] == ",":
                # Top-level comma before colon means a genuine Rust tuple return `(A, B)`
                if colon_idx is None:
                    return None
            elif depth == 0 and tok[1] == ":":
                if i + 1 < n and ret_paren_tokens[i + 1] == ("PUNCT", ":"):
                    i += 2
                    continue
                if colon_idx is None:
                    colon_idx = i
        i += 1
    if colon_idx is None:
        return None
    # Verify tokens before `:` are an identifier (optional `mut` / `Ghost(...)`)
    prefix_sig = [t for t in ret_paren_tokens[:colon_idx] if t[0] not in ("WS", "COMMENT")]
    if not prefix_sig:
        return None
    if prefix_sig[0][0] == "IDENT":
        return ret_paren_tokens[colon_idx + 1 :]
    return None


def _erase_exec_fn(
    tokens: list[tuple[str, str]],
    start_idx: int,
    fn_idx: int,
) -> tuple[list[tuple[str, str]], int]:
    """Erase Verus clauses/named returns/ghost body from an executable `fn`."""
    out: list[tuple[str, str]] = []
    # Emit prefix tokens (visibility, modifiers) skipping standalone `exec` keyword
    for k in range(start_idx, fn_idx):
        if tokens[k] == ("IDENT", "exec"):
            continue
        out.append(tokens[k])
    out.append(tokens[fn_idx])  # `fn`

    i = fn_idx + 1
    n = len(tokens)
    # Copy name + generics up to parameter list `(`
    while i < n:
        if tokens[i] == ("PUNCT", "("):
            cl = _match_delim(tokens, i)
            out.append(("PUNCT", "("))
            out.extend(_erase_params(tokens[i + 1 : cl]))
            out.append(("PUNCT", ")"))
            i = cl + 1
            break
        out.append(tokens[i])
        i += 1

    # Handle return type (`-> (out: T)`), `where` clause, and Verus pre/post clauses
    while i < n:
        tok = tokens[i]
        if tok[0] in ("WS", "COMMENT"):
            out.append(tok)
            i += 1
            continue
        # Arrow `->`
        if tok == ("PUNCT", "-") and i + 1 < n and tokens[i + 1] == ("PUNCT", ">"):
            out.append(tok)
            out.append(tokens[i + 1])
            i += 2
            nxt = _next_sig(tokens, i)
            if nxt < n and tokens[nxt] == ("PUNCT", "("):
                cl = _match_delim(tokens, nxt)
                unwrapped = _unwrap_named_return(tokens[nxt + 1 : cl])
                if unwrapped is not None:
                    out.append(("WS", " "))
                    out.extend(unwrapped)
                    i = cl + 1
                    continue
            continue
        if tok[0] == "IDENT" and tok[1] in _VERUS_CLAUSE_KEYWORDS:
            i = _skip_verus_clauses(tokens, i)
            continue
        if tok == ("PUNCT", ";"):
            out.append(tok)
            return out, i + 1
        if tok == ("PUNCT", "{"):
            cl = _match_delim(tokens, i)
            out.append(("PUNCT", "{"))
            out.extend(_erase_exec_body(tokens[i + 1 : cl]))
            out.append(("PUNCT", "}"))
            return out, cl + 1
        out.append(tok)
        i += 1
    return out, n


def _erase_exec_body(tokens: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Erase ghost statements/blocks/loop clauses inside an executable function body."""
    out: list[tuple[str, str]] = []
    i = 0
    n = len(tokens)

    while i < n:
        tok = tokens[i]

        # 1. `proof { ... }` -> `{}`
        if tok == ("IDENT", "proof"):
            nxt = _next_sig(tokens, i + 1)
            if nxt < n and tokens[nxt] == ("PUNCT", "{"):
                cl = _match_delim(tokens, nxt)
                out.append(("PUNCT", "{"))
                out.append(("PUNCT", "}"))
                i = cl + 1
                continue
            # Nested `proof fn ...`
            if nxt < n and tokens[nxt] == ("IDENT", "fn"):
                i = _skip_fn_item_to_end(tokens, nxt)
                continue

        # 2. Nested `spec fn` / `open spec fn` / `closed spec fn`
        if tok[0] == "IDENT" and tok[1] in ("spec", "open", "closed", "uninterp"):
            j = i
            saw_spec = False
            while j < n and tokens[j][0] in ("IDENT", "WS", "COMMENT"):
                if tokens[j] == ("IDENT", "spec"):
                    saw_spec = True
                elif tokens[j] == ("IDENT", "fn") and saw_spec:
                    i = _skip_fn_item_to_end(tokens, j)
                    break
                elif tokens[j][0] == "IDENT" and tokens[j][1] not in (
                    "open",
                    "closed",
                    "uninterp",
                    "spec",
                ):
                    break
                j += 1
            else:
                pass
            if saw_spec and j < n and tokens[j] == ("IDENT", "fn"):
                continue

        # 3. `assert(...) [by [(...)] { ... }]` (NOT Rust macro `assert!(...)`) -> `{}`
        if tok == ("IDENT", "assert"):
            nxt = _next_sig(tokens, i + 1)
            if nxt < n and tokens[nxt] == ("PUNCT", "("):
                cl = _match_delim(tokens, nxt)
                k = _next_sig(tokens, cl + 1)
                if k < n and tokens[k] == ("IDENT", "by"):
                    k2 = _next_sig(tokens, k + 1)
                    if k2 < n and tokens[k2] == ("PUNCT", "("):
                        k2 = _next_sig(tokens, _match_delim(tokens, k2) + 1)
                    if k2 < n and tokens[k2] == ("PUNCT", "{"):
                        k = _match_delim(tokens, k2) + 1
                    else:
                        k = cl + 1
                else:
                    k = cl + 1
                out.append(("PUNCT", "{"))
                out.append(("PUNCT", "}"))
                i = k
                continue

        # 4. `assert_forall_by { ... }` / `assert_by_contradiction!(...)` -> `{}`
        if tok == ("IDENT", "assert_forall_by"):
            nxt = _next_sig(tokens, i + 1)
            if nxt < n and tokens[nxt] == ("PUNCT", "{"):
                cl = _match_delim(tokens, nxt)
                out.append(("PUNCT", "{"))
                out.append(("PUNCT", "}"))
                i = cl + 1
                continue
        if tok == ("IDENT", "assert_by_contradiction"):
            bang = _next_sig(tokens, i + 1)
            if bang < n and tokens[bang] == ("PUNCT", "!"):
                op = _next_sig(tokens, bang + 1)
                if op < n and tokens[op][0] == "PUNCT" and tokens[op][1] in ("(", "{", "["):
                    cl = _match_delim(tokens, op)
                    out.append(("PUNCT", "{"))
                    out.append(("PUNCT", "}"))
                    i = cl + 1
                    continue

        # 5. `reveal(...)` / `reveal_with_fuel(...)` -> `{}`
        if tok[0] == "IDENT" and tok[1] in ("reveal", "reveal_with_fuel"):
            nxt = _next_sig(tokens, i + 1)
            if nxt < n and tokens[nxt] == ("PUNCT", "("):
                cl = _match_delim(tokens, nxt)
                out.append(("PUNCT", "{"))
                out.append(("PUNCT", "}"))
                i = cl + 1
                continue

        # 6. `broadcast use ...;`
        if tok == ("IDENT", "broadcast"):
            nxt = _next_sig(tokens, i + 1)
            if nxt < n and tokens[nxt] == ("IDENT", "use"):
                k = nxt + 1
                while k < n:
                    if tokens[k] == ("PUNCT", ";"):
                        k += 1
                        break
                    k += 1
                i = k
                continue

        # 7. `let ghost ...;` / `let tracked ...;`
        if tok == ("IDENT", "let"):
            nxt = _next_sig(tokens, i + 1)
            if nxt < n and tokens[nxt][0] == "IDENT" and tokens[nxt][1] in ("ghost", "tracked"):
                k = nxt + 1
                while k < n:
                    if tokens[k][0] == "PUNCT" and tokens[k][1] in ("(", "[", "{"):
                        k = _match_delim(tokens, k) + 1
                        continue
                    if tokens[k] == ("PUNCT", ";"):
                        k += 1
                        break
                    k += 1
                i = k
                continue

        # 8. `Ghost(...)` / `Ghost::new(...)` / `Tracked(...)` / `Tracked::new(...)` -> erased()
        if tok[0] == "IDENT" and tok[1] in ("Ghost", "Tracked"):
            kind_name = tok[1]
            nxt = _next_sig(tokens, i + 1)
            if nxt < n and tokens[nxt] == ("PUNCT", "("):
                cl = _match_delim(tokens, nxt)
                out.append(("IDENT", f"crate::flat_spec_v::verus_shim::{kind_name}::erased()"))
                i = cl + 1
                continue
            if (
                nxt + 1 < n
                and tokens[nxt] == ("PUNCT", ":")
                and tokens[nxt + 1] == ("PUNCT", ":")
            ):
                m_idx = _next_sig(tokens, nxt + 2)
                if m_idx < n and tokens[m_idx] == ("IDENT", "new"):
                    op = _next_sig(tokens, m_idx + 1)
                    if op < n and tokens[op] == ("PUNCT", "("):
                        cl = _match_delim(tokens, op)
                        out.append(
                            ("IDENT", f"crate::flat_spec_v::verus_shim::{kind_name}::erased()")
                        )
                        i = cl + 1
                        continue

        # 9. `while` / `for` / `loop` with Verus `invariant` / `decreases` / `ensures` clauses
        if tok[0] == "IDENT" and tok[1] in ("while", "for", "loop"):
            out.append(tok)
            i += 1
            while i < n:
                t = tokens[i]
                if t[0] == "PUNCT" and t[1] in ("(", "["):
                    cl = _match_delim(tokens, i)
                    out.extend(_erase_exec_body(tokens[i : cl + 1]))
                    i = cl + 1
                    continue
                if t[0] == "IDENT" and t[1] in _LOOP_CLAUSE_KEYWORDS:
                    i = _skip_verus_clauses(tokens, i)
                    continue
                if t == ("PUNCT", "{"):
                    cl = _match_delim(tokens, i)
                    out.append(("PUNCT", "{"))
                    out.extend(_erase_exec_body(tokens[i + 1 : cl]))
                    out.append(("PUNCT", "}"))
                    i = cl + 1
                    break
                out.append(t)
                i += 1
            continue

        # 10. Nested executable `fn` inside body
        if tok == ("IDENT", "fn"):
            fn_out, next_i = _erase_exec_fn(tokens, i, i)
            out.extend(fn_out)
            i = next_i
            continue

        # 11. Recurse into any nested `{ ... }` block (if/else/match/block expressions)
        if tok == ("PUNCT", "{"):
            cl = _match_delim(tokens, i)
            out.append(("PUNCT", "{"))
            out.extend(_erase_exec_body(tokens[i + 1 : cl]))
            out.append(("PUNCT", "}"))
            i = cl + 1
            continue

        out.append(tok)
        i += 1

    return out


def _classify_impl_trait(header_tokens: list[tuple[str, str]]) -> Optional[str]:
    """Return the terminal trait identifier in `impl ... Trait<...> for Type`, or None."""
    # Find top-level `for` keyword (ignoring generics `<...>`)
    depth = 0
    for_idx: Optional[int] = None
    for idx, tok in enumerate(header_tokens):
        if tok[0] == "PUNCT":
            if tok[1] in ("<", "(", "["):
                depth += 1
            elif tok[1] in (">", ")", "]") and depth > 0:
                depth -= 1
        elif depth == 0 and tok == ("IDENT", "for"):
            for_idx = idx
            break
    if for_idx is None:
        return None

    # Walk backwards from `for_idx` past any `<...>` generic arguments to find the trait ident
    k = for_idx - 1
    while k >= 0 and header_tokens[k][0] in ("WS", "COMMENT"):
        k -= 1
    if k >= 0 and header_tokens[k] == ("PUNCT", ">"):
        gdepth = 1
        k -= 1
        while k >= 0 and gdepth > 0:
            if header_tokens[k] == ("PUNCT", ">"):
                gdepth += 1
            elif header_tokens[k] == ("PUNCT", "<"):
                gdepth -= 1
            k -= 1
        while k >= 0 and header_tokens[k][0] in ("WS", "COMMENT"):
            k -= 1
    if k >= 0 and header_tokens[k][0] == "IDENT":
        return header_tokens[k][1]
    return None


def _erase_items(tokens: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Erase module-level and impl-level ghost items while preserving all exec code."""
    out: list[tuple[str, str]] = []
    i = 0
    n = len(tokens)

    while i < n:
        if tokens[i][0] in ("WS", "COMMENT"):
            out.append(tokens[i])
            i += 1
            continue

        # Collect leading non-Verus outer attributes (`#[derive(...)]`, `#[allow(...)]`, etc.)
        item_start = i
        j = i
        while j < n and tokens[j] == ("PUNCT", "#"):
            k = _next_sig(tokens, j + 1)
            if k < n and tokens[k] == ("PUNCT", "["):
                j = _next_sig(tokens, _match_delim(tokens, k) + 1)
            else:
                break

        # Scan leading item modifiers: pub[(...)], open, closed, uninterp, broadcast, ghost, tracked, exec, const, unsafe, async
        mod_start = j
        modifiers: list[str] = []
        while j < n and tokens[j][0] == "IDENT":
            word = tokens[j][1]
            if word == "pub":
                modifiers.append(word)
                nxt = _next_sig(tokens, j + 1)
                if nxt < n and tokens[nxt] == ("PUNCT", "("):
                    j = _next_sig(tokens, _match_delim(tokens, nxt) + 1)
                else:
                    j = nxt
                continue
            if word in (
                "open",
                "closed",
                "uninterp",
                "broadcast",
                "ghost",
                "tracked",
                "exec",
                "spec",
                "proof",
                "const",
                "unsafe",
                "async",
            ):
                modifiers.append(word)
                j = _next_sig(tokens, j + 1)
                continue
            break

        head = tokens[j][1] if (j < n and tokens[j][0] == "IDENT") else ""

        # 1. `spec fn` or `proof fn` -> erase entire item (including leading attrs)
        if head == "fn" and ("spec" in modifiers or "proof" in modifiers):
            i = _skip_fn_item_to_end(tokens, j)
            continue

        # 2. `broadcast group ...` -> erase
        if "broadcast" in modifiers and head == "group":
            k = j + 1
            while k < n:
                if tokens[k] == ("PUNCT", "{"):
                    k = _match_delim(tokens, k) + 1
                    break
                if tokens[k] == ("PUNCT", ";"):
                    k += 1
                    break
                k += 1
            i = k
            continue

        # 3. `ghost struct` / `ghost enum` -> erase
        if "ghost" in modifiers and head in ("struct", "enum"):
            k = j + 1
            while k < n:
                if tokens[k] == ("PUNCT", "{"):
                    k = _match_delim(tokens, k) + 1
                    break
                if tokens[k] == ("PUNCT", ";"):
                    k += 1
                    break
                k += 1
            i = k
            continue

        # 4. Executable `fn` -> erase clauses & ghost body statements
        if head == "fn":
            fn_out, next_i = _erase_exec_fn(tokens, item_start, j)
            out.extend(fn_out)
            i = next_i
            continue

        # 5. `impl ... { ... }`
        if head == "impl":
            k = j + 1
            while k < n and tokens[k] != ("PUNCT", "{"):
                if tokens[k] == ("PUNCT", "(") or tokens[k] == ("PUNCT", "["):
                    k = _match_delim(tokens, k) + 1
                    continue
                k += 1
            if k < n and tokens[k] == ("PUNCT", "{"):
                cl = _match_delim(tokens, k)
                trait_name = _classify_impl_trait(tokens[j + 1 : k])
                if trait_name == "View":
                    # Erase entire `impl View for ...` block
                    i = cl + 1
                    continue
                if trait_name == "FlatKvSpec":
                    # Keep empty marker impl so `FlatKvStore: FlatKvSpec` compiles
                    out.extend(tokens[item_start:k])
                    out.append(("PUNCT", "{"))
                    out.append(("PUNCT", "}"))
                    i = cl + 1
                    continue
                out.extend(tokens[item_start : k + 1])
                out.extend(_erase_items(tokens[k + 1 : cl]))
                out.append(("PUNCT", "}"))
                i = cl + 1
                continue

        # 6. `mod name { ... }`
        if head == "mod":
            k = _next_sig(tokens, j + 1)
            if k < n and tokens[k][0] == "IDENT":
                br = _next_sig(tokens, k + 1)
                if br < n and tokens[br] == ("PUNCT", "{"):
                    cl = _match_delim(tokens, br)
                    out.extend(tokens[item_start : br + 1])
                    out.extend(_erase_items(tokens[br + 1 : cl]))
                    out.append(("PUNCT", "}"))
                    i = cl + 1
                    continue

        # 7. Any other item (`struct`, `enum`, `const`, `type`, `use`, `trait`, etc.): copy through end
        if tokens[i] == ("PUNCT", "{"):
            cl = _match_delim(tokens, i)
            out.extend(tokens[i : cl + 1])
            i = cl + 1
            continue
        out.append(tokens[i])
        i += 1

    return out


def erase_verus_ghost_to_rust(source: str) -> str:
    """Erase Verus `verus!`, ghost/spec/proof items, clauses, and proof blocks into pure Rust."""
    tokens = _tokenize_rust(source)
    tokens = _unwrap_verus_macros(tokens)
    tokens = _strip_verus_attrs_and_vstd_imports(tokens)
    tokens = _erase_items(tokens)
    return "".join(text for _, text in tokens)


_ARM_B_FLAT_KV_API_BRIDGE = """\

// Auto-generated zero-overhead bridge forwarding `FlatKvApi<PM>` directly to the
// Verus-verified `FlatKvStore<PM, [u8; 16], [u8; 64]>` methods of `CandidateFlatKv<PM>`.
impl<PM: crate::pm_region::PmRegion> crate::flat_kv_trait::FlatKvApi<PM> for CandidateFlatKv<PM> {
    #[inline]
    fn space_needed(params: &crate::flat_kv_trait::SetupParams) -> usize {
        <Self as crate::flat_spec_v::FlatKvStore<PM, crate::flat_kv_trait::Key, crate::flat_kv_trait::Val>>::space_needed(params)
    }

    #[inline]
    fn setup(pm: &mut PM, params: &crate::flat_kv_trait::SetupParams) -> Result<(), crate::flat_kv_trait::KvError> {
        <Self as crate::flat_spec_v::FlatKvStore<PM, crate::flat_kv_trait::Key, crate::flat_kv_trait::Val>>::setup(pm, params)
    }

    #[inline]
    fn start(pm: PM, kvstore_id: u128) -> Result<Self, crate::flat_kv_trait::KvError> {
        <Self as crate::flat_spec_v::FlatKvStore<PM, crate::flat_kv_trait::Key, crate::flat_kv_trait::Val>>::start(pm, kvstore_id)
    }

    #[inline]
    fn read_item(&self, key: &crate::flat_kv_trait::Key) -> Result<crate::flat_kv_trait::Val, crate::flat_kv_trait::KvError> {
        <Self as crate::flat_spec_v::FlatKvStore<PM, crate::flat_kv_trait::Key, crate::flat_kv_trait::Val>>::read_item(self, key)
    }

    #[inline]
    fn create_item(&mut self, key: crate::flat_kv_trait::Key, val: crate::flat_kv_trait::Val) -> Result<(), crate::flat_kv_trait::KvError> {
        <Self as crate::flat_spec_v::FlatKvStore<PM, crate::flat_kv_trait::Key, crate::flat_kv_trait::Val>>::create_item(self, key, val)
    }

    #[inline]
    fn update_item(&mut self, key: crate::flat_kv_trait::Key, val: crate::flat_kv_trait::Val) -> Result<(), crate::flat_kv_trait::KvError> {
        <Self as crate::flat_spec_v::FlatKvStore<PM, crate::flat_kv_trait::Key, crate::flat_kv_trait::Val>>::update_item(self, key, val)
    }

    #[inline]
    fn delete_item(&mut self, key: &crate::flat_kv_trait::Key) -> Result<(), crate::flat_kv_trait::KvError> {
        <Self as crate::flat_spec_v::FlatKvStore<PM, crate::flat_kv_trait::Key, crate::flat_kv_trait::Val>>::delete_item(self, key)
    }

    #[inline]
    fn tentatively_create(&mut self, key: crate::flat_kv_trait::Key, val: crate::flat_kv_trait::Val) -> Result<(), crate::flat_kv_trait::KvError> {
        <Self as crate::flat_spec_v::FlatKvStore<PM, crate::flat_kv_trait::Key, crate::flat_kv_trait::Val>>::tentatively_create(self, key, val)
    }

    #[inline]
    fn tentatively_update(&mut self, key: crate::flat_kv_trait::Key, val: crate::flat_kv_trait::Val) -> Result<(), crate::flat_kv_trait::KvError> {
        <Self as crate::flat_spec_v::FlatKvStore<PM, crate::flat_kv_trait::Key, crate::flat_kv_trait::Val>>::tentatively_update(self, key, val)
    }

    #[inline]
    fn commit(&mut self) -> Result<(), crate::flat_kv_trait::KvError> {
        <Self as crate::flat_spec_v::FlatKvStore<PM, crate::flat_kv_trait::Key, crate::flat_kv_trait::Val>>::commit(self)
    }

    #[inline]
    fn abort(&mut self) -> Result<(), crate::flat_kv_trait::KvError> {
        <Self as crate::flat_spec_v::FlatKvStore<PM, crate::flat_kv_trait::Key, crate::flat_kv_trait::Val>>::abort(self)
    }

    #[inline]
    fn into_pm(self) -> PM {
        <Self as crate::flat_spec_v::FlatKvStore<PM, crate::flat_kv_trait::Key, crate::flat_kv_trait::Val>>::into_pm(self)
    }
}
"""


def build_arm_b_harness_candidate(verus_source: str) -> str:
    """Convert verified Arm B0/B1 `src/flat_impl_v.rs` into executable `harness_rs/src/candidate.rs`."""
    erased = erase_verus_ghost_to_rust(verus_source)
    header = (
        "#![allow(unused_imports, unused_variables, unused_mut, dead_code, unused_parens, unreachable_code)]\n"
        "#[allow(unused_imports)]\n"
        "use crate::flat_spec_v::verus_shim::*;\n\n"
    )
    return header + erased.lstrip() + "\n" + _ARM_B_FLAT_KV_API_BRIDGE


def parse_verus_diagnostics(stdout: str, stderr: str) -> dict[str, Any]:
    """Parse Verus stdout/stderr into structured verification counts and error snippets."""
    combined = f"{stdout}\n{stderr}"
    verified = 0
    errors = 0
    m = _VERUS_SUMMARY_RE.search(combined)
    if m:
        verified = int(m.group(1))
        errors = int(m.group(2))

    low = combined.lower()
    rlimit_exceeded = (
        "rlimit" in low
        or "resource limit" in low
        or "z3 timed out" in low
        or "timeout" in low
    )

    error_lines: list[str] = []
    lines = combined.splitlines()
    for idx, line in enumerate(lines):
        if line.lstrip().startswith("error"):
            snippet = line.strip()
            if idx + 1 < len(lines) and lines[idx + 1].strip():
                snippet += " | " + lines[idx + 1].strip()
            error_lines.append(snippet)
            if len(error_lines) >= 6:
                break

    if rlimit_exceeded:
        failure_class = "smt_ergonomics"
    elif m and errors > 0:
        failure_class = "verification_error"
    elif error_lines:
        failure_class = "compile_error"
    else:
        failure_class = "none"

    return {
        "verified_count": verified,
        "error_count": errors,
        "rlimit_exceeded": rlimit_exceeded,
        "failure_class": failure_class,
        "error_snippets": error_lines,
    }


def run_verus_check(
    workspace_dir: Path,
    *,
    timeout_sec: float = 180.0,
    rlimit: int = 20,
) -> tuple[bool, dict[str, Any], str]:
    """Run Verus formal verification of candidate proof code against immutable `spec/flat_spec_v.rs`."""
    proof_file = find_verus_proof_file(workspace_dir)
    if proof_file is None:
        return (
            False,
            {"verified_count": 0, "error_count": 1, "failure_class": "missing_file"},
            "No Verus candidate .rs file found in workspace.",
        )

    spec_file = SPEC_DIR / "flat_spec_v.rs"
    if not spec_file.is_file():
        return (
            False,
            {"verified_count": 0, "error_count": 1, "failure_class": "missing_spec"},
            f"Read-only spec file missing: {spec_file}",
        )

    tmp_dir = Path(tempfile.mkdtemp(prefix="whatlives_verus_check_"))
    try:
        shutil.copy2(spec_file, tmp_dir / "flat_spec_v.rs")
        shutil.copy2(proof_file, tmp_dir / "flat_impl_v.rs")
        entry = tmp_dir / "verify_entry.rs"
        entry.write_text(build_verify_entry_source(), encoding="utf-8")

        verus_bin = resolve_verus_bin()
        cmd = [
            verus_bin,
            "--rlimit",
            str(rlimit),
            "--time-expanded",
            str(entry),
        ]
        res = run_subprocess(cmd, cwd=tmp_dir, timeout_sec=timeout_sec)
        diag = parse_verus_diagnostics(res.stdout, res.stderr)
        diag["verus_duration_sec"] = round(res.duration_sec, 4)
        diag["verus_returncode"] = res.returncode
        diag["verus_timed_out"] = res.timed_out

        if res.timed_out:
            diag["failure_class"] = "smt_ergonomics"
            return (
                False,
                diag,
                f"Verus timed out after {timeout_sec:.0f}s (Z3/SMT rlimit or quantifier blowup).",
            )

        passed = (
            res.returncode == 0
            and diag["error_count"] == 0
            and diag["verified_count"] > 0
            and not diag["rlimit_exceeded"]
        )
        if passed:
            fb = (
                f"Verus verification passed: {diag['verified_count']} verified, 0 errors "
                f"in {res.duration_sec:.2f}s."
            )
        else:
            snippets = "\n".join(diag["error_snippets"]) or (res.stderr[-1000:] or res.stdout[-1000:])
            fb = (
                f"Verus verification failed (rc={res.returncode}, "
                f"verified={diag['verified_count']}, errors={diag['error_count']}, "
                f"class={diag['failure_class']}):\n{snippets}"
            )
        return passed, diag, fb
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def stage_harness_build(workspace_dir: Path, *, arm_name: str) -> tuple[Path, Optional[str]]:
    """Copy read-only `oracles/harness_rs` into a temporary staging dir and inject candidate.

    For Arm A: injects `src/flat_kv.rs` directly as `harness_rs/src/candidate.rs`.
    For Arm B0/B1: injects the EXACT same verified `src/flat_impl_v.rs` after ghost erasure
    plus a thin `FlatKvApi` forwarding bridge so only verified exec code ever executes.
    """
    cand_file = find_candidate_rust_file(workspace_dir, arm_name=arm_name)
    if cand_file is None:
        expected = "src/flat_impl_v.rs" if arm_name.startswith("arm_b") else "src/flat_kv.rs"
        return Path(), f"No candidate Rust file found in workspace (expected {expected})."

    scratch_base = os.environ.get("WHATLIVES_SCRATCH") or tempfile.gettempdir()
    Path(scratch_base).mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix="whatlives_e2_stage_", dir=scratch_base))
    shutil.copytree(
        HARNESS_DIR,
        stage_dir / "harness_rs",
        ignore=shutil.ignore_patterns("target", ".git"),
    )
    harness_root = stage_dir / "harness_rs"
    dst_candidate = harness_root / "src" / "candidate.rs"
    if arm_name.startswith("arm_b"):
        verus_src = cand_file.read_text(encoding="utf-8")
        dst_candidate.write_text(build_arm_b_harness_candidate(verus_src), encoding="utf-8")
    else:
        shutil.copy2(cand_file, dst_candidate)
    return stage_dir, None


def parse_bench_json(stdout: str) -> Optional[dict[str, Any]]:
    for line in reversed(stdout.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
    return None


def _mock_tier0_result(workspace_dir: Path, arm_name: str) -> EvalResult:
    """Fast deterministic mock Tier-0 evaluation for local Mac dry-runs and unit tests."""
    turn = 1
    marker = Path(workspace_dir) / "mock_candidate.txt"
    if marker.is_file():
        for line in marker.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("turn="):
                try:
                    turn = int(line.split("=", 1)[1].strip())
                except ValueError:
                    pass

    # Simulate realistic improvement across optimization turns (plateauing after turn 3)
    boost = 1.0 + 0.12 * min(turn - 1, 2)
    base_vol = 285_000.0 if arm_name == "arm_a" else 240_000.0
    base_fb = 42_000.0 if arm_name == "arm_a" else 38_500.0
    vol_ops = round(base_vol * boost, 2)
    fb_ops = round(base_fb * boost, 2)
    vol_p99 = round(14.5 / boost, 3)
    fb_p99 = round(92.0 / boost, 3)
    geo_ops = round(math.sqrt(vol_ops * fb_ops), 2)

    metrics: dict[str, Any] = {
        "mock_eval": True,
        "arm": arm_name,
        "tier0_tests_passed": 3,
        "tier0_tests_failed": 0,
        "volatile_ops_per_sec": vol_ops,
        "volatile_p50_us": round(vol_p99 * 0.45, 3),
        "volatile_p99_us": vol_p99,
        "filebacked_ops_per_sec": fb_ops,
        "filebacked_p50_us": round(fb_p99 * 0.55, 3),
        "filebacked_p99_us": fb_p99,
        "throughput": geo_ops,
        "p99_us": fb_p99,
        "bytes_per_commit": 320.0,
    }
    if arm_name.startswith("arm_b"):
        metrics.update(
            {
                "verus_verified": True,
                "verified_count": 14,
                "error_count": 0,
                "rlimit_exceeded": False,
                "verus_duration_sec": 4.2,
            }
        )

    return EvalResult(
        passed=True,
        metrics=metrics,
        feedback=(
            f"[mock tier0] {arm_name} passed (volatile={vol_ops:.0f} ops/s, "
            f"filebacked={fb_ops:.0f} ops/s, p99={fb_p99:.1f}us)."
        ),
        duration_sec=0.02,
        failure_class="none",
        primary_objective=geo_ops,
    )


def evaluate_tier0(
    workspace_dir: Path,
    *,
    arm_name: str = "arm_a",
    timeout_sec: float = 180.0,
    verus_rlimit: int = 20,
    mock_mode: bool = False,
) -> EvalResult:
    """Execute Tier-0 verification + tests + dual-backend microbenchmark."""
    if is_mock_eval(mock_mode):
        return _mock_tier0_result(workspace_dir, arm_name)

    start_all = time.monotonic()
    metrics: dict[str, Any] = {"arm": arm_name}

    # 1. For Arm B0/B1: Formal Verus SMT verification against immutable spec/flat_spec_v.rs
    if arm_name.startswith("arm_b"):
        verus_ok, verus_diag, verus_fb = run_verus_check(
            workspace_dir,
            timeout_sec=timeout_sec,
            rlimit=verus_rlimit,
        )
        metrics.update(verus_diag)
        metrics["verus_verified"] = verus_ok
        if not verus_ok:
            return EvalResult(
                passed=False,
                metrics=metrics,
                feedback=verus_fb,
                duration_sec=time.monotonic() - start_all,
                failure_class=str(verus_diag.get("failure_class", "verification_error")),
                primary_objective=None,
            )

    # 2. Stage harness_rs copy and run Tier-0 cargo tests
    stage_dir, err = stage_harness_build(workspace_dir, arm_name=arm_name)
    if err is not None:
        return EvalResult(
            passed=False,
            metrics=metrics,
            feedback=err,
            duration_sec=time.monotonic() - start_all,
            failure_class="missing_file",
            primary_objective=None,
        )

    cargo_bin = resolve_cargo_bin()
    harness_root = stage_dir / "harness_rs"
    try:
        test_res = run_subprocess(
            [cargo_bin, "test", "--release", "tier0_", "--", "--nocapture"],
            cwd=harness_root,
            timeout_sec=timeout_sec,
        )
        if test_res.timed_out:
            return EvalResult(
                passed=False,
                metrics=metrics,
                feedback=f"Tier-0 cargo test timed out after {timeout_sec:.0f}s.",
                duration_sec=time.monotonic() - start_all,
                failure_class="timeout",
                primary_objective=None,
            )

        m = _CARGO_RESULT_RE.search(test_res.stdout)
        if m:
            metrics["tier0_tests_passed"] = int(m.group(2))
            metrics["tier0_tests_failed"] = int(m.group(3))

        if test_res.returncode != 0:
            snippet = (test_res.stderr + "\n" + test_res.stdout)[-1800:]
            fclass = "compile_error" if "error[E" in snippet or "could not compile" in snippet else "functional_failure"
            return EvalResult(
                passed=False,
                metrics=metrics,
                feedback=f"Tier-0 build/test failed (rc={test_res.returncode}):\n{snippet}",
                duration_sec=time.monotonic() - start_all,
                failure_class=fclass,
                primary_objective=None,
            )

        # 3. Dual-backend microbenchmark: BOTH volatile (Optane proxy) AND filebacked (NVMe mmap+msync)
        bench_vol = run_subprocess(
            [
                cargo_bin,
                "run",
                "--release",
                "--quiet",
                "--bin",
                "bench",
                "--",
                "--backend",
                "volatile",
                "--keys",
                "64",
                "--ops",
                "500",
            ],
            cwd=harness_root,
            timeout_sec=60.0,
        )
        vol_json = parse_bench_json(bench_vol.stdout) if bench_vol.returncode == 0 else None

        fb_path = stage_dir / "tier0_filebacked.pm"
        bench_fb = run_subprocess(
            [
                cargo_bin,
                "run",
                "--release",
                "--quiet",
                "--bin",
                "bench",
                "--",
                "--backend",
                "filebacked",
                "--keys",
                "64",
                "--ops",
                "200",
                "--path",
                str(fb_path),
            ],
            cwd=harness_root,
            timeout_sec=60.0,
        )
        fb_json = parse_bench_json(bench_fb.stdout) if bench_fb.returncode == 0 else None

        if vol_json is None or fb_json is None:
            return EvalResult(
                passed=False,
                metrics=metrics,
                feedback=(
                    "Tier-0 dual-backend microbenchmark failed.\n"
                    f"volatile rc={bench_vol.returncode}: {bench_vol.stderr[-400:]}\n"
                    f"filebacked rc={bench_fb.returncode}: {bench_fb.stderr[-400:]}"
                ),
                duration_sec=time.monotonic() - start_all,
                failure_class="bench_error",
                primary_objective=None,
            )

        vol_ops = float(vol_json["ops_per_sec"])
        fb_ops = float(fb_json["ops_per_sec"])
        geo_ops = math.sqrt(max(1.0, vol_ops) * max(1.0, fb_ops))

        metrics.update(
            {
                "volatile_ops_per_sec": round(vol_ops, 2),
                "volatile_p50_us": float(vol_json["p50_us"]),
                "volatile_p99_us": float(vol_json["p99_us"]),
                "filebacked_ops_per_sec": round(fb_ops, 2),
                "filebacked_p50_us": float(fb_json["p50_us"]),
                "filebacked_p99_us": float(fb_json["p99_us"]),
                "bytes_per_commit": float(fb_json["bytes_per_commit"]),
                "flush_ops": int(fb_json["flush_ops"]),
                "throughput": round(geo_ops, 2),
                "p99_us": float(fb_json["p99_us"]),
            }
        )
        return EvalResult(
            passed=True,
            metrics=metrics,
            feedback=(
                f"Tier-0 passed! volatile={vol_ops:.0f} ops/s (p99={vol_json['p99_us']:.1f}us), "
                f"filebacked={fb_ops:.0f} ops/s (p99={fb_json['p99_us']:.1f}us), "
                f"bytes/commit={fb_json['bytes_per_commit']:.0f}."
            ),
            duration_sec=time.monotonic() - start_all,
            failure_class="none",
            primary_objective=round(geo_ops, 2),
        )
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
