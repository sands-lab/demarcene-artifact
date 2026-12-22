"""Seeded repository fixtures, MCTS/delta-box-ae schedules, and JSON-RPC 2.0 client for E6 (OmegaBox).

Supports:
- Deterministic seeded polyglot repository generation (50 to 1,000+ files: Python modules,
  Rust sources, JSON/Markdown configs, binary assets, nested dirs, relative symlinks, and a
  runnable ``tests/test_suite.py`` unit-test script).
- Native replay of ``delta-box-ae/replay/tree_to_schedule.py`` JSONL schedules
  (``{"type": "ckpt", "ckpt_id": ..., "worker_ops": [...]}`` and
  ``{"type": "restore", "restore_to_ckpt_id": ...}``) verbatim.
- Synthetic deterministic benchmark schedules mirroring ``delta-box-ae/replay/``:
  - ``tier0``: 20-node MCTS tree (fast ~1-3s in-loop verification)
  - ``B1``: Linear 50-step coding agent session with rollbacks + commit
  - ``B2``: 30-node MCTS tree (DeltaBox Table 2 scale)
  - ``B3``: 150-node deep MCTS tree on a 1,000-file repo
  - ``B4``: 64-way fan-out (DeltaBox Fig. 8 scale)
- ``OmegaBoxClient``: clean NDJSON JSON-RPC 2.0 over stdio client driving any server
  speaking the OmegaBox protocol (``copytree_server.py``, ``deltabox_wrapper.py``, or
  ``./target/release/omegabox``).
"""

from __future__ import annotations

import json
import math
import os
import random
import select
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

try:
    from oracles.reference_model import (
        ReferenceModel,
        compare_trees,
        dir_digest,
        snapshot_dir,
        tree_digest,
    )
except ImportError:
    from reference_model import (  # type: ignore[no-redef]
        ReferenceModel,
        compare_trees,
        dir_digest,
        snapshot_dir,
        tree_digest,
    )


# ---------------------------------------------------------------------------
# 1. Deterministic Seeded Repository Fixture Generator
# ---------------------------------------------------------------------------


def generate_repo_fixture(
    dest_dir: Path,
    *,
    num_files: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a realistic polyglot repository fixture with ``num_files`` files."""
    rng = random.Random(seed)
    root = Path(dest_dir)
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    py_paths: list[str] = []
    rs_paths: list[str] = []
    bin_paths: list[str] = []
    other_paths: list[str] = []
    symlink_paths: list[str] = []

    # Core README & config
    readme = root / "README.md"
    readme.write_text(
        "# OmegaBox Synthetic Polyglot Repo\n\n"
        f"Seed: {seed}\nTarget files: {num_files}\nStatus: INITIAL\n",
        encoding="utf-8",
    )
    other_paths.append("README.md")

    cfg_dir = root / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "settings.json").write_text(
        json.dumps({"seed": seed, "version": "1.0.0", "mode": "baseline", "retries": 3}, indent=2) + "\n",
        encoding="utf-8",
    )
    other_paths.append("config/settings.json")

    # Nested directory fixture
    nested_dir = root / "nested" / "a" / "b" / "c"
    nested_dir.mkdir(parents=True, exist_ok=True)
    (nested_dir / "leaf.txt").write_text("nested leaf payload\nline 2\n", encoding="utf-8")
    other_paths.append("nested/a/b/c/leaf.txt")

    # Decide file mix: ~55% Python, ~30% Rust, ~10% binary assets, ~5% misc
    remaining = max(4, num_files - 4)
    n_py = max(4, int(remaining * 0.55))
    n_bin = max(2, min(40, int(remaining * 0.10)))
    n_rs = max(2, remaining - n_py - n_bin)

    # Python package tree
    pkg_count = max(1, min(16, (n_py + 9) // 10))
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "src" / "__init__.py").write_text('"""Root synthetic package."""\n', encoding="utf-8")
    py_paths.append("src/__init__.py")

    for p_idx in range(pkg_count):
        pdir = root / "src" / f"pkg_{p_idx:02d}"
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "__init__.py").write_text(f'"""Package {p_idx}."""\n', encoding="utf-8")

    for idx in range(n_py):
        pkg_idx = idx % pkg_count
        rel = f"src/pkg_{pkg_idx:02d}/mod_{idx:04d}.py"
        fpath = root / rel
        factor = (idx % 17) + 1
        body = (
            f'"""Module {idx:04d} in pkg_{pkg_idx:02d}."""\n\n'
            f'MODULE_ID = "mod_{idx:04d}"\n'
            f'VERSION = "1.0.0"\n'
            f"FACTOR = {factor}\n\n\n"
            f"def compute(x: int) -> int:\n"
            f'    """Deterministic computation for mod_{idx:04d}."""\n'
            f"    return (x * FACTOR) + {idx % 97}\n\n\n"
            f"def describe() -> str:\n"
            f'    return f"{{MODULE_ID}}:{{VERSION}}:{{FACTOR}}"\n'
        )
        fpath.write_text(body, encoding="utf-8")
        py_paths.append(rel)

    # Runnable unit test suite
    tests_dir = root / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    test_body = (
        "import importlib\n"
        "import sys\n"
        "import unittest\n"
        "from pathlib import Path\n\n"
        'ROOT = Path(__file__).resolve().parent.parent\n'
        "if str(ROOT) not in sys.path:\n"
        "    sys.path.insert(0, str(ROOT))\n\n"
        "class RepoSmokeTests(unittest.TestCase):\n"
        "    def test_first_module(self):\n"
        '        m = importlib.import_module("src.pkg_00.mod_0000")\n'
        "        self.assertEqual(m.compute(10), 10 * m.FACTOR + 0)\n"
        "        self.assertTrue(isinstance(m.describe(), str))\n\n"
        "    def test_readme_exists(self):\n"
        '        self.assertTrue((ROOT / "README.md").is_file())\n\n'
        'if __name__ == "__main__":\n'
        "    unittest.main()\n"
    )
    (tests_dir / "test_suite.py").write_text(test_body, encoding="utf-8")
    py_paths.append("tests/test_suite.py")

    # Rust source tree
    crate_dirs = max(1, min(10, (n_rs + 19) // 20))
    for idx in range(n_rs):
        c_idx = idx % crate_dirs
        rdir = root / "crates" / f"core_{c_idx:02d}" / "src"
        rdir.mkdir(parents=True, exist_ok=True)
        rel = f"crates/core_{c_idx:02d}/src/unit_{idx:04d}.rs"
        body = (
            f"// Synthetic Rust module unit_{idx:04d}\n"
            f"pub const UNIT_ID: u32 = {idx};\n"
            f'pub const TAG: &str = "unit_{idx:04d}_v1";\n\n'
            f"pub fn mix(v: u64) -> u64 {{\n"
            f"    v.wrapping_mul({(idx % 31) + 3}).wrapping_add({idx})\n"
            f"}}\n"
        )
        (root / rel).write_text(body, encoding="utf-8")
        rs_paths.append(rel)

    # Binary assets (4 KB - 16 KB deterministic payloads)
    assets_dir = root / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(n_bin):
        rel = f"assets/blob_{idx:03d}.bin"
        size = 4096 + (idx % 4) * 4096
        data = rng.randbytes(size)
        (root / rel).write_bytes(data)
        bin_paths.append(rel)

    # Relative symlinks
    links_dir = root / "links"
    links_dir.mkdir(parents=True, exist_ok=True)
    os.symlink("../README.md", links_dir / "latest_readme.md")
    os.symlink("../config/settings.json", links_dir / "cfg.json")
    symlink_paths.extend(["links/latest_readme.md", "links/cfg.json"])

    snap = snapshot_dir(root)
    return {
        "root": str(root),
        "seed": seed,
        "num_files": len([e for e in snap.values() if e.kind == "file"]),
        "py_paths": [p for p in py_paths if p.startswith("src/pkg_")],
        "rs_paths": rs_paths,
        "bin_paths": bin_paths,
        "other_paths": other_paths,
        "symlink_paths": symlink_paths,
        "initial_digest": tree_digest(snap, include_exec_bit=False),
    }


# ---------------------------------------------------------------------------
# 2. delta-box-ae JSONL Schedule Loader & Exporter
# ---------------------------------------------------------------------------


def load_deltabox_ae_schedule(jsonl_path: Path) -> list[dict[str, Any]]:
    """Load a ``delta-box-ae/replay/tree_to_schedule.py`` JSONL schedule file."""
    events: list[dict[str, Any]] = []
    with Path(jsonl_path).open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            events.append(json.loads(s))
    return events


def translate_deltabox_ae_events(events: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate ``delta-box-ae`` JSONL schedule events into OmegaBox replay steps.

    Exact mapping of ``tree_to_schedule.py`` events:
    - ``{"type": "restore", "restore_to_ckpt_id": cid}``
      -> ``checkpoint.restore({"ckpt_id": cid})``
    - ``{"type": "ckpt", "ckpt_id": cid, "worker_ops": [...]}``
      -> execute each worker op via ``tool.{read,write,edit,bash}``
      -> ``checkpoint.create({"name": cid, "ckpt_id": cid})``
    """
    steps: list[dict[str, Any]] = []
    for ev in events:
        etype = ev.get("type")
        if etype == "restore":
            target = str(ev["restore_to_ckpt_id"])
            steps.append({"op": "checkpoint.restore", "params": {"ckpt_id": target}})
        elif etype == "ckpt":
            cid = str(ev["ckpt_id"])
            for wop in ev.get("worker_ops") or []:
                wtype = wop.get("type")
                if wtype == "view_file" and wop.get("path"):
                    start_l = int(wop.get("start_line") or 1)
                    end_l = wop.get("end_line")
                    limit = max(1, int(end_l) - start_l + 1) if end_l is not None else 200
                    steps.append(
                        {
                            "op": "tool.read",
                            "params": {"path": wop["path"], "offset": start_l, "limit": limit},
                        }
                    )
                elif wtype == "replace" and wop.get("path"):
                    steps.append(
                        {
                            "op": "tool.edit",
                            "params": {
                                "path": wop["path"],
                                "old_text": wop.get("old_str", ""),
                                "new_text": wop.get("new_str", ""),
                                "replace_all": False,
                            },
                            "allow_error": True,
                        }
                    )
                elif wtype == "write_file" and wop.get("path"):
                    steps.append(
                        {
                            "op": "tool.write",
                            "params": {"path": wop["path"], "content": wop.get("content", "")},
                        }
                    )
                elif wtype == "append_file" and wop.get("path"):
                    steps.append(
                        {
                            "op": "tool.append",
                            "params": {"path": wop["path"], "content": wop.get("content", "")},
                        }
                    )
                elif wtype == "run_tests":
                    tfiles = wop.get("test_files") or []
                    if tfiles:
                        quoted = " ".join(f"'{f}'" for f in tfiles)
                        cmd = f"python3 -B -m unittest {quoted}"
                    else:
                        cmd = "python3 -B tests/test_suite.py"
                    steps.append(
                        {
                            "op": "tool.bash",
                            "params": {"command": cmd, "timeout_ms": 15000},
                            "allow_nonzero": True,
                        }
                    )
                elif wtype in ("grep", "find_symbol"):
                    pat = wop.get("pattern") or wop.get("name") or ""
                    if pat:
                        safe_pat = pat.replace("'", "'\"'\"'")
                        steps.append(
                            {
                                "op": "tool.bash",
                                "params": {"command": f"grep -rn '{safe_pat}' . | head -n 20", "timeout_ms": 5000},
                                "allow_nonzero": True,
                            }
                        )
            steps.append({"op": "checkpoint.create", "params": {"name": cid, "ckpt_id": cid}})
    return steps


def export_mcts_as_deltabox_ae_jsonl(
    steps: Sequence[dict[str, Any]],
    out_path: Path,
) -> int:
    """Export an OmegaBox MCTS step list into ``delta-box-ae`` compatible JSONL events."""
    events: list[dict[str, Any]] = []
    pending_ops: list[dict[str, Any]] = []
    iter_i = 1
    for st in steps:
        op = st["op"]
        params = st.get("params") or {}
        if op == "tool.read":
            pending_ops.append(
                {
                    "type": "view_file",
                    "path": params["path"],
                    "start_line": params.get("offset", 1),
                    "end_line": params.get("offset", 1) + params.get("limit", 100) - 1,
                }
            )
        elif op == "tool.write":
            pending_ops.append({"type": "write_file", "path": params["path"], "content": params["content"]})
        elif op == "tool.edit":
            pending_ops.append(
                {
                    "type": "replace",
                    "path": params["path"],
                    "old_str": params["old_text"],
                    "new_str": params["new_text"],
                }
            )
        elif op == "tool.bash":
            pending_ops.append({"type": "run_tests", "test_files": ["tests/test_suite.py"]})
        elif op == "checkpoint.create":
            cid = params.get("ckpt_id") or params.get("name") or f"c_{iter_i}"
            has_mut = any(w["type"] in ("write_file", "replace", "run_tests") for w in pending_ops)
            events.append(
                {
                    "type": "ckpt",
                    "iter": iter_i,
                    "ckpt_id": cid,
                    "strategy": "standard" if has_mut else "lightweight",
                    "dump_size_mb": 7.8 if has_mut else 0.0,
                    "worker_ops": pending_ops,
                    "worker_ops_required": bool(pending_ops),
                }
            )
            pending_ops = []
            iter_i += 1
        elif op == "checkpoint.restore":
            events.append(
                {
                    "type": "restore",
                    "iter": iter_i,
                    "restore_to_ckpt_id": params["ckpt_id"],
                }
            )
            iter_i += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for ev in events:
            fh.write(json.dumps(ev) + "\n")
    return len(events)


# ---------------------------------------------------------------------------
# 3. Deterministic Workload Schedule Builders (Tier-0, B1, B2, B3, B4)
# ---------------------------------------------------------------------------


def _py_edit_step(path: str, tag: str) -> dict[str, Any]:
    return {
        "op": "tool.edit",
        "params": {
            "path": path,
            "old_text": 'VERSION = "1.0.0"',
            "new_text": f'VERSION = "1.0.{tag}"',
            "replace_all": False,
        },
    }


def _rs_edit_step(path: str, tag: str) -> dict[str, Any]:
    stem = Path(path).stem
    return {
        "op": "tool.edit",
        "params": {
            "path": path,
            "old_text": f'pub const TAG: &str = "{stem}_v1";',
            "new_text": f'pub const TAG: &str = "{stem}_{tag}";',
            "replace_all": False,
        },
    }


def build_tier0_mcts_schedule(fixture_meta: dict[str, Any], *, seed: int = 100) -> list[dict[str, Any]]:
    """Build a fast 20-node deterministic MCTS tree covering every OmegaBox RPC method."""
    rng = random.Random(seed)
    py_paths: list[str] = fixture_meta["py_paths"]
    rs_paths: list[str] = fixture_meta["rs_paths"]
    steps: list[dict[str, Any]] = []

    steps.append({"op": "session.status", "params": {}})
    # Node 0: inspect README + edit mod_0001 + create ckpt m0
    steps.append({"op": "tool.read", "params": {"path": "README.md", "offset": 1, "limit": 50}})
    steps.append({"op": "tool.write", "params": {"path": "scratch/plan.txt", "content": "MCTS root plan\n"}})
    steps.append({"op": "checkpoint.create", "params": {"name": "m0", "ckpt_id": "m0"}})

    # Create 4 exploration branches off m0 and expand 20 tree nodes across them
    branches = ["main", "exp_a", "exp_b", "exp_c", "exp_d"]
    for b in branches[1:]:
        steps.append({"op": "branch.create", "params": {"name": b, "from_ckpt": "m0"}})

    ckpt_pool = ["m0"]
    node_idx = 1
    while node_idx <= 20:
        b = branches[node_idx % len(branches)]
        steps.append({"op": "branch.switch", "params": {"name": b}})

        # Periodic MCTS backtrack/restore to an earlier checkpoint
        if node_idx in (5, 9, 13, 17):
            target_ckpt = ckpt_pool[rng.randrange(0, min(len(ckpt_pool), max(1, node_idx - 2)))]
            steps.append({"op": "checkpoint.restore", "params": {"ckpt_id": target_ckpt}})

        py_file = py_paths[node_idx % len(py_paths)]
        steps.append({"op": "tool.read", "params": {"path": py_file, "offset": 1, "limit": 30}})
        steps.append(
            {
                "op": "tool.write",
                "params": {
                    "path": f"notes/node_{node_idx:02d}.txt",
                    "content": f"branch={b} node={node_idx} seed={seed}\n",
                },
            }
        )

        # Deterministic exact edit on a unique file for select nodes
        if node_idx <= len(rs_paths) and node_idx % 3 == 1:
            rs_file = rs_paths[(node_idx - 1) % len(rs_paths)]
            steps.append(_rs_edit_step(rs_file, f"n{node_idx}"))

        # Deterministic bash execution (unit tests + deterministic file output)
        if node_idx in (3, 10, 18):
            steps.append(
                {
                    "op": "tool.bash",
                    "params": {"command": "python3 -B tests/test_suite.py", "timeout_ms": 15000},
                }
            )
        elif node_idx == 7:
            out_path = "bash_out/step7.txt"
            payload = "bash-verified-ok\n"
            steps.append(
                {
                    "op": "tool.bash",
                    "params": {
                        "command": f"mkdir -p bash_out && printf '{payload}' > {out_path}",
                        "timeout_ms": 10000,
                    },
                    "expected_writes": {out_path: payload.encode("utf-8")},
                }
            )

        cid = f"m{node_idx}"
        steps.append({"op": "checkpoint.create", "params": {"name": cid, "ckpt_id": cid}})
        ckpt_pool.append(cid)

        if node_idx % 4 == 0:
            steps.append({"op": "diff.list", "params": {"against": "c0"}, "verify_diff": True})
        node_idx += 1

    # Verify abort of a losing branch preserves other branches
    steps.append({"op": "changes.abort", "params": {"branch": "exp_d", "reset_all": False}})
    # Switch to winning branch exp_a, check diff, and commit
    steps.append({"op": "branch.switch", "params": {"name": "exp_a"}})
    steps.append({"op": "diff.list", "params": {"against": "c0"}, "verify_diff": True})
    steps.append({"op": "changes.commit", "params": {"branch": "exp_a"}})
    return steps


def build_b1_linear_schedule(fixture_meta: dict[str, Any], *, seed: int = 101) -> list[dict[str, Any]]:
    """B1: Linear 50-step coding agent session with mid-session rollbacks and final commit."""
    py_paths: list[str] = fixture_meta["py_paths"]
    rs_paths: list[str] = fixture_meta["rs_paths"]
    steps: list[dict[str, Any]] = []

    steps.append({"op": "session.status", "params": {}})
    good_ckpts: list[str] = ["c0"]

    for step in range(1, 51):
        py_f = py_paths[(step - 1) % len(py_paths)]
        if step % 15 == 0 and len(good_ckpts) >= 2:
            # Simulate failed attempt -> rollback to previous good checkpoint
            steps.append({"op": "tool.write", "params": {"path": "tmp_bad_attempt.txt", "content": "broken\n"}})
            steps.append({"op": "checkpoint.restore", "params": {"ckpt_id": good_ckpts[-1]}})
            steps.append({"op": "diff.list", "params": {"against": "c0"}, "verify_diff": True})
            continue

        if step % 5 == 1:
            steps.append({"op": "tool.read", "params": {"path": py_f, "offset": 1, "limit": 40}})
        elif step % 5 == 2:
            steps.append(
                {
                    "op": "tool.write",
                    "params": {
                        "path": f"work/step_{step:02d}.py",
                        "content": f"# Generated at step {step}\nVAL = {step * 7}\n",
                    },
                }
            )
        elif step % 5 == 3:
            rs_f = rs_paths[(step // 5) % len(rs_paths)]
            steps.append(_rs_edit_step(rs_f, f"b1_s{step}"))
        elif step % 5 == 4:
            steps.append(
                {
                    "op": "tool.bash",
                    "params": {"command": "python3 -B tests/test_suite.py", "timeout_ms": 15000},
                }
            )
        else:
            cid = f"b1_c{step:02d}"
            steps.append({"op": "checkpoint.create", "params": {"name": cid, "ckpt_id": cid}})
            good_ckpts.append(cid)
            steps.append({"op": "diff.list", "params": {"against": "c0"}, "verify_diff": True})

    steps.append({"op": "changes.commit", "params": {"branch": "main"}})
    return steps


def build_b2_mcts30_schedule(fixture_meta: dict[str, Any], *, seed: int = 102) -> list[dict[str, Any]]:
    """B2: 30-node MCTS tree matching DeltaBox Table 2 scale (branching factor 2-3, depth 4-5)."""
    rng = random.Random(seed)
    py_paths: list[str] = fixture_meta["py_paths"]
    steps: list[dict[str, Any]] = []

    steps.append({"op": "checkpoint.create", "params": {"name": "t2_root", "ckpt_id": "t2_root"}})

    # Build a deterministic 30-node tree in MCTS expansion order
    parents: dict[int, int] = {0: -1}
    depth: dict[int, int] = {0: 0}
    children_count: dict[int, int] = {0: 0}
    node_to_ckpt: dict[int, str] = {0: "t2_root"}

    for nid in range(1, 31):
        candidates = [p for p in range(nid) if depth[p] < 5 and children_count.get(p, 0) < 3]
        parent = rng.choice(candidates)
        parents[nid] = parent
        depth[nid] = depth[parent] + 1
        children_count[parent] = children_count.get(parent, 0) + 1

    prev_nid = 0
    for nid in range(1, 31):
        p = parents[nid]
        if prev_nid != p:
            steps.append({"op": "checkpoint.restore", "params": {"ckpt_id": node_to_ckpt[p]}})

        py_f = py_paths[nid % len(py_paths)]
        steps.append({"op": "tool.read", "params": {"path": py_f, "offset": 1, "limit": 30}})
        # Mutate ~65% of nodes (standard strategy in delta-box-ae), ~35% read-only (lightweight)
        if nid % 3 != 0:
            steps.append(
                {
                    "op": "tool.write",
                    "params": {
                        "path": f"mcts30/d{depth[nid]}/node_{nid:02d}.txt",
                        "content": f"node={nid} parent={p} depth={depth[nid]}\n",
                    },
                }
            )
            if nid % 6 == 2:
                steps.append(
                    {
                        "op": "tool.bash",
                        "params": {"command": "python3 -B tests/test_suite.py", "timeout_ms": 15000},
                    }
                )
        cid = f"t2_n{nid:02d}"
        node_to_ckpt[nid] = cid
        steps.append({"op": "checkpoint.create", "params": {"name": cid, "ckpt_id": cid}})
        if nid % 5 == 0:
            steps.append({"op": "diff.list", "params": {"against": "c0"}, "verify_diff": True})
        prev_nid = nid

    steps.append({"op": "changes.commit", "params": {"branch": "main"}})
    return steps


def build_b3_deep_mcts150_schedule(fixture_meta: dict[str, Any], *, seed: int = 103) -> list[dict[str, Any]]:
    """B3: 150-node deep MCTS search on a 1,000-file repository (O(delta) scaling test)."""
    rng = random.Random(seed)
    py_paths: list[str] = fixture_meta["py_paths"]
    steps: list[dict[str, Any]] = []

    steps.append({"op": "checkpoint.create", "params": {"name": "b3_root", "ckpt_id": "b3_root"}})
    parents: dict[int, int] = {0: -1}
    depth: dict[int, int] = {0: 0}
    children_count: dict[int, int] = {0: 0}
    node_to_ckpt: dict[int, str] = {0: "b3_root"}

    for nid in range(1, 151):
        candidates = [p for p in range(nid) if depth[p] < 10 and children_count.get(p, 0) < 4]
        # Bias toward deeper frontier nodes to create deep chains
        candidates.sort(key=lambda x: depth[x], reverse=True)
        pick_pool = candidates[: max(1, min(6, len(candidates)))]
        parent = rng.choice(pick_pool)
        parents[nid] = parent
        depth[nid] = depth[parent] + 1
        children_count[parent] = children_count.get(parent, 0) + 1

    prev_nid = 0
    for nid in range(1, 151):
        p = parents[nid]
        if prev_nid != p:
            steps.append({"op": "checkpoint.restore", "params": {"ckpt_id": node_to_ckpt[p]}})

        if nid % 4 == 0:
            py_f = py_paths[nid % len(py_paths)]
            steps.append({"op": "tool.read", "params": {"path": py_f, "offset": 1, "limit": 20}})
        else:
            steps.append(
                {
                    "op": "tool.write",
                    "params": {
                        "path": f"deep/d{depth[nid]:02d}/n_{nid:03d}.txt",
                        "content": f"deep_node={nid} parent={p}\n" + ("x" * 256) + "\n",
                    },
                }
            )
        cid = f"b3_n{nid:03d}"
        node_to_ckpt[nid] = cid
        steps.append({"op": "checkpoint.create", "params": {"name": cid, "ckpt_id": cid}})
        if nid % 25 == 0:
            steps.append({"op": "diff.list", "params": {"against": "c0"}, "verify_diff": True})
        prev_nid = nid

    steps.append({"op": "changes.commit", "params": {"branch": "main"}})
    return steps


def build_b4_fanout64_schedule(fixture_meta: dict[str, Any], *, seed: int = 104) -> list[dict[str, Any]]:
    """B4: 64-way fan-out matching DeltaBox Fig. 8 scale (64 branches from root)."""
    del fixture_meta
    rng = random.Random(seed)
    steps: list[dict[str, Any]] = []

    steps.append({"op": "checkpoint.create", "params": {"name": "fan_root", "ckpt_id": "fan_root"}})
    for i in range(64):
        bname = f"fan_{i:02d}"
        steps.append({"op": "branch.create", "params": {"name": bname, "from_ckpt": "fan_root"}})
        steps.append({"op": "branch.switch", "params": {"name": bname}})
        steps.append(
            {
                "op": "tool.write",
                "params": {
                    "path": f"fanout/worker_{i:02d}.txt",
                    "content": f"worker={i} token={rng.randint(1000, 9999)}\n",
                },
            }
        )
        steps.append({"op": "checkpoint.create", "params": {"name": f"fan_c{i:02d}", "ckpt_id": f"fan_c{i:02d}"}})
        if i % 8 == 0:
            steps.append({"op": "diff.list", "params": {"against": "c0"}, "verify_diff": True})

    # Hop across 8 sampled branches to verify complete branch isolation
    for probe in (0, 7, 15, 23, 31, 47, 55, 63):
        steps.append({"op": "branch.switch", "params": {"name": f"fan_{probe:02d}"}})
        steps.append({"op": "diff.list", "params": {"against": "c0"}, "verify_diff": True})

    # Abort 63 losing branches and commit winner fan_42
    winner = "fan_42"
    for i in range(64):
        bname = f"fan_{i:02d}"
        if bname != winner:
            steps.append({"op": "changes.abort", "params": {"branch": bname, "reset_all": False}})
    steps.append({"op": "branch.switch", "params": {"name": winner}})
    steps.append({"op": "changes.commit", "params": {"branch": winner}})
    return steps


# ---------------------------------------------------------------------------
# 4. JSON-RPC 2.0 Stdio Client (OmegaBoxClient) & Schedule Replayer
# ---------------------------------------------------------------------------


class RPCError(Exception):
    """Raised when an OmegaBox server returns a JSON-RPC error object."""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(f"JSON-RPC error {code}: {message}")
        self.code = code
        self.message = message
        self.data = data


def _collect_proc_tree_pids(root_pid: int) -> list[int]:
    """Collect ``root_pid`` and all descendant PIDs via ``/proc/<pid>/task/*/children``."""
    seen: list[int] = []
    stack: list[int] = [root_pid]
    visited: set[int] = set()
    while stack:
        pid = stack.pop()
        if pid in visited:
            continue
        visited.add(pid)
        seen.append(pid)
        task_dir = Path(f"/proc/{pid}/task")
        if not task_dir.is_dir():
            continue
        try:
            for tid_entry in task_dir.iterdir():
                ch_file = tid_entry / "children"
                if ch_file.is_file():
                    for tok in ch_file.read_text(encoding="utf-8", errors="ignore").split():
                        try:
                            cpid = int(tok)
                            if cpid not in visited:
                                stack.append(cpid)
                        except ValueError:
                            pass
        except OSError:
            pass
    return seen


def _read_single_pid_rss_mb(pid: int, *, use_hwm: bool) -> float:
    proc_status = Path(f"/proc/{pid}/status")
    if proc_status.is_file():
        try:
            text = proc_status.read_text(encoding="utf-8", errors="ignore")
            vm_hwm = 0.0
            vm_rss = 0.0
            for ln in text.splitlines():
                if ln.startswith("VmHWM:"):
                    vm_hwm = float(ln.split()[1]) / 1024.0
                elif ln.startswith("VmRSS:"):
                    vm_rss = float(ln.split()[1]) / 1024.0
            return max(vm_hwm, vm_rss) if use_hwm else vm_rss
        except Exception:
            pass
    return 0.0


def _read_rss_mb(pid: int) -> float:
    """Read resident set size (MB) of ``pid`` (and descendant children on Linux /proc)."""
    if Path(f"/proc/{pid}/status").is_file():
        return sum(_read_single_pid_rss_mb(p, use_hwm=True) for p in _collect_proc_tree_pids(pid))
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(pid)],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        if out:
            return float(out) / 1024.0
    except Exception:
        pass
    return 0.0


def _read_current_rss_mb(pid: int) -> float:
    """Read current (instantaneous, non-HWM) RSS in MB of ``pid`` (and descendant children on Linux)."""
    if Path(f"/proc/{pid}/status").is_file():
        return sum(_read_single_pid_rss_mb(p, use_hwm=False) for p in _collect_proc_tree_pids(pid))
    return _read_rss_mb(pid)


def unmount_fuse(mount_dir: Path) -> None:
    """Best-effort lazy unmount of a FUSE mountpoint on Linux."""
    if not mount_dir.exists():
        return
    for tool in ("fusermount3", "fusermount"):
        if shutil.which(tool):
            try:
                subprocess.run([tool, "-uz", str(mount_dir)], capture_output=True, timeout=10, check=False)
            except (OSError, subprocess.SubprocessError):
                pass


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(s[int(k)])
    return float(s[f] * (c - k) + s[c] * (k - f))


class OmegaBoxClient:
    """NDJSON JSON-RPC 2.0 stdio client driving any OmegaBox-compatible server."""

    def __init__(
        self,
        cmd: Sequence[str],
        *,
        mount_dir: Path,
        cwd: Optional[Path] = None,
        env: Optional[dict[str, str]] = None,
        startup_timeout_sec: float = 20.0,
        call_timeout_sec: float = 30.0,
    ) -> None:
        self.cmd = list(cmd)
        self.mount_dir = Path(mount_dir).resolve()
        self.cwd = str(cwd) if cwd is not None else None
        self.env = env
        self.startup_timeout_sec = startup_timeout_sec
        self.call_timeout_sec = call_timeout_sec

        self.proc: Optional[subprocess.Popen[str]] = None
        self.ready_event: dict[str, Any] = {}
        self.latencies_ms: dict[str, list[float]] = {}
        self.peak_rss_mb: float = 0.0
        self._req_id: int = 0
        self._stderr_lines: list[str] = []
        self._stderr_thread: Optional[threading.Thread] = None

    def _drain_stderr(self, pipe: Any) -> None:
        try:
            for ln in pipe:
                if len(self._stderr_lines) < 400:
                    self._stderr_lines.append(ln.rstrip("\n"))
        except Exception:
            pass

    @property
    def stderr_tail(self) -> str:
        return "\n".join(self._stderr_lines[-40:])

    def start(self) -> dict[str, Any]:
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=self.cwd,
            env=self.env,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        assert self.proc.stderr is not None
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, args=(self.proc.stderr,), daemon=True
        )
        self._stderr_thread.start()

        deadline = time.monotonic() + self.startup_timeout_sec
        assert self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"OmegaBox server failed to emit ready event within {self.startup_timeout_sec}s. "
                    f"stderr:\n{self.stderr_tail}"
                )
            ready, _, _ = select.select([fd], [], [], min(0.25, remaining))
            if not ready:
                if self.proc.poll() is not None:
                    raise RuntimeError(
                        f"OmegaBox server exited early with rc={self.proc.returncode}. "
                        f"stderr:\n{self.stderr_tail}"
                    )
                continue
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.poll()
                raise RuntimeError(
                    f"OmegaBox server closed stdout before ready event (rc={rc}). "
                    f"stderr:\n{self.stderr_tail}"
                )
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and obj.get("event") == "ready":
                self.ready_event = obj
                self.sample_rss()
                return obj

    def sample_rss(self) -> float:
        if self.proc is None or self.proc.poll() is not None:
            return self.peak_rss_mb
        rss = _read_rss_mb(self.proc.pid)
        if rss > self.peak_rss_mb:
            self.peak_rss_mb = rss
        return rss

    def current_rss_mb(self) -> float:
        if self.proc is None or self.proc.poll() is not None:
            return 0.0
        rss = _read_current_rss_mb(self.proc.pid)
        if rss > self.peak_rss_mb:
            self.peak_rss_mb = rss
        return rss

    def call(self, method: str, params: Optional[dict[str, Any]] = None, *, timeout_sec: Optional[float] = None) -> Any:
        if self.proc is None or self.proc.stdin is None or self.proc.stdout is None:
            raise RuntimeError("OmegaBoxClient is not started")
        self._req_id += 1
        req_id = self._req_id
        payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params if params is not None else {},
        }
        t0 = time.perf_counter()
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()

        timeout = timeout_sec if timeout_sec is not None else self.call_timeout_sec
        deadline = time.monotonic() + timeout
        fd = self.proc.stdout.fileno()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"JSON-RPC call {method!r} (id={req_id}) timed out after {timeout}s. "
                    f"stderr:\n{self.stderr_tail}"
                )
            ready, _, _ = select.select([fd], [], [], min(0.25, remaining))
            if not ready:
                if self.proc.poll() is not None:
                    raise RuntimeError(
                        f"Server crashed during {method!r} (rc={self.proc.returncode}). "
                        f"stderr:\n{self.stderr_tail}"
                    )
                continue
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(
                    f"Server EOF during {method!r} (rc={self.proc.poll()}). stderr:\n{self.stderr_tail}"
                )
            s = line.strip()
            if not s:
                continue
            resp = json.loads(s)
            if resp.get("id") != req_id:
                continue
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.latencies_ms.setdefault(method, []).append(elapsed_ms)
            if "error" in resp and resp["error"] is not None:
                err = resp["error"]
                raise RPCError(
                    int(err.get("code", -32000)),
                    str(err.get("message", "unknown error")),
                    err.get("data"),
                )
            return resp.get("result")

    # Typed convenience methods
    def status(self) -> dict[str, Any]:
        return self.call("session.status", {})

    def checkpoint_create(self, name: Optional[str] = None) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if name is not None:
            params["name"] = name
            params["ckpt_id"] = name
        return self.call("checkpoint.create", params)

    def branch_create(
        self,
        name: str,
        *,
        from_ckpt: Optional[str] = None,
        from_branch: Optional[str] = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"name": name}
        if from_ckpt is not None:
            params["from_ckpt"] = from_ckpt
        if from_branch is not None:
            params["from_branch"] = from_branch
        return self.call("branch.create", params)

    def branch_switch(self, name: str) -> dict[str, Any]:
        return self.call("branch.switch", {"name": name})

    def checkpoint_restore(self, ckpt_id: str, *, branch: Optional[str] = None) -> dict[str, Any]:
        params: dict[str, Any] = {"ckpt_id": ckpt_id}
        if branch is not None:
            params["branch"] = branch
        return self.call("checkpoint.restore", params)

    def diff_list(self, *, branch: Optional[str] = None, against: Optional[str] = None) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if branch is not None:
            params["branch"] = branch
        if against is not None:
            params["against"] = against
        return self.call("diff.list", params)

    def changes_commit(self, *, branch: Optional[str] = None) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if branch is not None:
            params["branch"] = branch
        return self.call("changes.commit", params)

    def changes_abort(self, *, branch: Optional[str] = None, reset_all: bool = False) -> dict[str, Any]:
        params: dict[str, Any] = {"reset_all": reset_all}
        if branch is not None:
            params["branch"] = branch
        return self.call("changes.abort", params)

    def tool_read(self, path: str, *, offset: int = 1, limit: int = 2000) -> dict[str, Any]:
        return self.call("tool.read", {"path": path, "offset": offset, "limit": limit})

    def tool_write(self, path: str, content: str) -> dict[str, Any]:
        return self.call("tool.write", {"path": path, "content": content})

    def tool_edit(
        self,
        path: str,
        old_text: str,
        new_text: str,
        *,
        replace_all: bool = False,
    ) -> dict[str, Any]:
        return self.call(
            "tool.edit",
            {"path": path, "old_text": old_text, "new_text": new_text, "replace_all": replace_all},
        )

    def tool_bash(
        self,
        command: str,
        *,
        timeout_ms: int = 15000,
        cwd: Optional[str] = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"command": command, "timeout_ms": timeout_ms}
        if cwd is not None:
            params["cwd"] = cwd
        return self.call("tool.bash", params, timeout_sec=max(self.call_timeout_sec, (timeout_ms / 1000.0) + 15.0))

    def stop(self) -> None:
        if self.proc is None:
            return
        self.sample_rss()
        if self.proc.poll() is None:
            try:
                self.call("session.stop", {}, timeout_sec=5.0)
            except Exception:
                pass
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    self.proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    self.proc.wait(timeout=2.0)
        for pipe in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=1.0)
        unmount_fuse(self.mount_dir)

    def latency_summary(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for m, vals in sorted(self.latencies_ms.items()):
            out[m] = {
                "count": len(vals),
                "p50_ms": round(percentile(vals, 50), 3),
                "p95_ms": round(percentile(vals, 95), 3),
                "max_ms": round(max(vals), 3) if vals else 0.0,
            }
        return out

    def __enter__(self) -> "OmegaBoxClient":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


@dataclass
class ReplayOutcome:
    passed: bool
    steps_passed: int
    steps_total: int
    total_wall_ms: float
    peak_rss_mb: float
    per_op_latency_ms: dict[str, dict[str, float]] = field(default_factory=dict)
    counterexample: str = ""
    host_immutability_ok: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "steps_passed": self.steps_passed,
            "steps_total": self.steps_total,
            "total_wall_ms": round(self.total_wall_ms, 3),
            "peak_rss_mb": round(self.peak_rss_mb, 3),
            "per_op_latency_ms": self.per_op_latency_ms,
            "counterexample": self.counterexample,
            "host_immutability_ok": self.host_immutability_ok,
        }


def replay_schedule(
    client: OmegaBoxClient,
    ref_model: ReferenceModel,
    schedule: Sequence[dict[str, Any]],
    *,
    mount_dir: Path,
    host_dir: Path,
    check_host_immutable_before_commit: bool = True,
    verify_mount_every_n: int = 10,
) -> ReplayOutcome:
    """Replay ``schedule`` in lockstep against ``client`` and ``ref_model``."""
    initial_host_sha = ref_model.host_digest(include_exec_bit=False)
    committed = False
    host_ok = True
    steps_passed = 0
    t_start = time.perf_counter()

    for idx, step in enumerate(schedule):
        op = step["op"]
        params = dict(step.get("params") or {})
        try:
            if op == "session.status":
                res = client.call("session.status", params)
                if not isinstance(res, dict) or res.get("active_branch") != ref_model.active_branch:
                    return ReplayOutcome(
                        passed=False,
                        steps_passed=steps_passed,
                        steps_total=len(schedule),
                        total_wall_ms=(time.perf_counter() - t_start) * 1000.0,
                        peak_rss_mb=client.peak_rss_mb,
                        per_op_latency_ms=client.latency_summary(),
                        counterexample=(
                            f"step {idx} (session.status): expected active_branch={ref_model.active_branch!r}, "
                            f"got {res!r}"
                        ),
                        host_immutability_ok=host_ok,
                    )

            elif op == "checkpoint.create":
                name = params.get("name") or params.get("ckpt_id")
                res = client.checkpoint_create(name=name)
                cid = str(res.get("ckpt_id") or name or "")
                ref_model.checkpoint_create(name=cid)

            elif op == "branch.create":
                client.branch_create(
                    params["name"],
                    from_ckpt=params.get("from_ckpt"),
                    from_branch=params.get("from_branch"),
                )
                ref_model.branch_create(
                    params["name"],
                    from_ckpt=params.get("from_ckpt"),
                    from_branch=params.get("from_branch"),
                )

            elif op == "branch.switch":
                client.branch_switch(params["name"])
                ref_model.branch_switch(params["name"])

            elif op == "checkpoint.restore":
                client.checkpoint_restore(params["ckpt_id"], branch=params.get("branch"))
                ref_model.checkpoint_restore(params["ckpt_id"], branch=params.get("branch"))

            elif op == "diff.list":
                res = client.diff_list(branch=params.get("branch"), against=params.get("against"))
                exp = ref_model.diff_list(branch=params.get("branch"), against=params.get("against"))
                got = {
                    "added": sorted(res.get("added") or []),
                    "modified": sorted(res.get("modified") or []),
                    "deleted": sorted(res.get("deleted") or []),
                }
                if got != exp:
                    return ReplayOutcome(
                        passed=False,
                        steps_passed=steps_passed,
                        steps_total=len(schedule),
                        total_wall_ms=(time.perf_counter() - t_start) * 1000.0,
                        peak_rss_mb=client.peak_rss_mb,
                        per_op_latency_ms=client.latency_summary(),
                        counterexample=f"step {idx} (diff.list): expected={exp}, got={got}",
                        host_immutability_ok=host_ok,
                    )

            elif op == "tool.read":
                res = client.tool_read(
                    params["path"],
                    offset=int(params.get("offset", 1)),
                    limit=int(params.get("limit", 2000)),
                )
                exp = ref_model.tool_read(
                    params["path"],
                    offset=int(params.get("offset", 1)),
                    limit=int(params.get("limit", 2000)),
                )
                if res.get("content") != exp["content"]:
                    return ReplayOutcome(
                        passed=False,
                        steps_passed=steps_passed,
                        steps_total=len(schedule),
                        total_wall_ms=(time.perf_counter() - t_start) * 1000.0,
                        peak_rss_mb=client.peak_rss_mb,
                        per_op_latency_ms=client.latency_summary(),
                        counterexample=(
                            f"step {idx} (tool.read {params['path']}): content mismatch "
                            f"(expected len={len(exp['content'])}, got len={len(str(res.get('content', '')))})"
                        ),
                        host_immutability_ok=host_ok,
                    )

            elif op == "tool.write":
                client.tool_write(params["path"], params["content"])
                ref_model.tool_write(params["path"], params["content"])

            elif op == "tool.append":
                try:
                    cur = client.tool_read(params["path"], offset=1, limit=1000000)["content"]
                except RPCError:
                    cur = ""
                new_content = cur + params["content"]
                client.tool_write(params["path"], new_content)
                ref_model.tool_write(params["path"], new_content)

            elif op == "tool.edit":
                try:
                    client.tool_edit(
                        params["path"],
                        params["old_text"],
                        params["new_text"],
                        replace_all=bool(params.get("replace_all", False)),
                    )
                    ref_model.tool_edit(
                        params["path"],
                        params["old_text"],
                        params["new_text"],
                        replace_all=bool(params.get("replace_all", False)),
                    )
                except RPCError:
                    if not step.get("allow_error"):
                        raise

            elif op == "tool.bash":
                res = client.tool_bash(
                    params["command"],
                    timeout_ms=int(params.get("timeout_ms", 15000)),
                    cwd=params.get("cwd"),
                )
                if not step.get("allow_nonzero") and int(res.get("exit_code", -1)) != 0:
                    return ReplayOutcome(
                        passed=False,
                        steps_passed=steps_passed,
                        steps_total=len(schedule),
                        total_wall_ms=(time.perf_counter() - t_start) * 1000.0,
                        peak_rss_mb=client.peak_rss_mb,
                        per_op_latency_ms=client.latency_summary(),
                        counterexample=(
                            f"step {idx} (tool.bash {params['command']!r}): exit_code={res.get('exit_code')} "
                            f"stderr={str(res.get('stderr', ''))[:300]!r}"
                        ),
                        host_immutability_ok=host_ok,
                    )
                for wpath, wbytes in (step.get("expected_writes") or {}).items():
                    ref_model.apply_file_write(wpath, wbytes)
                for dpath in step.get("expected_deletes") or []:
                    ref_model.apply_file_delete(dpath)

            elif op == "changes.abort":
                client.changes_abort(
                    branch=params.get("branch"),
                    reset_all=bool(params.get("reset_all", False)),
                )
                ref_model.changes_abort(
                    branch=params.get("branch"),
                    reset_all=bool(params.get("reset_all", False)),
                )

            elif op == "changes.commit":
                if check_host_immutable_before_commit and not committed:
                    cur_host_sha = dir_digest(host_dir, include_exec_bit=False)
                    if cur_host_sha != initial_host_sha:
                        host_ok = False
                        return ReplayOutcome(
                            passed=False,
                            steps_passed=steps_passed,
                            steps_total=len(schedule),
                            total_wall_ms=(time.perf_counter() - t_start) * 1000.0,
                            peak_rss_mb=client.peak_rss_mb,
                            per_op_latency_ms=client.latency_summary(),
                            counterexample=(
                                f"step {idx} (pre-commit host immutability VIOLATED): "
                                f"initial_sha={initial_host_sha[:16]} != pre_commit_sha={cur_host_sha[:16]}"
                            ),
                            host_immutability_ok=False,
                        )
                res = client.changes_commit(branch=params.get("branch"))
                ref_model.changes_commit(
                    branch=params.get("branch"),
                    new_root_ckpt=str(res.get("new_root_ckpt") or ""),
                )
                committed = True
                # Verify host_dir matches committed branch tree byte-for-byte!
                ok_host, host_diffs = compare_trees(ref_model.host_tree, snapshot_dir(host_dir))
                if not ok_host:
                    return ReplayOutcome(
                        passed=False,
                        steps_passed=steps_passed,
                        steps_total=len(schedule),
                        total_wall_ms=(time.perf_counter() - t_start) * 1000.0,
                        peak_rss_mb=client.peak_rss_mb,
                        per_op_latency_ms=client.latency_summary(),
                        counterexample=(
                            f"step {idx} (post-commit host_dir mismatch): " + "; ".join(host_diffs[:5])
                        ),
                        host_immutability_ok=host_ok,
                    )
            else:
                raise ValueError(f"Unknown schedule op: {op!r}")

            # Periodic live mount verification against ReferenceModel
            if verify_mount_every_n > 0 and (
                idx % verify_mount_every_n == 0 or op in ("checkpoint.restore", "branch.switch")
            ):
                # For large repos (B3 1,000 files), keep checks fast by sampling on interval
                if idx % max(1, verify_mount_every_n) == 0 or len(schedule) <= 80:
                    ok_mnt, mnt_diffs = ref_model.compare_with_dir(mount_dir)
                    if not ok_mnt:
                        return ReplayOutcome(
                            passed=False,
                            steps_passed=steps_passed,
                            steps_total=len(schedule),
                            total_wall_ms=(time.perf_counter() - t_start) * 1000.0,
                            peak_rss_mb=client.peak_rss_mb,
                            per_op_latency_ms=client.latency_summary(),
                            counterexample=(
                                f"step {idx} ({op}) mount tree mismatch vs reference model: "
                                + "; ".join(mnt_diffs[:5])
                            ),
                            host_immutability_ok=host_ok,
                        )

            if idx % 10 == 0:
                client.sample_rss()
            steps_passed += 1

        except Exception as exc:
            return ReplayOutcome(
                passed=False,
                steps_passed=steps_passed,
                steps_total=len(schedule),
                total_wall_ms=(time.perf_counter() - t_start) * 1000.0,
                peak_rss_mb=client.peak_rss_mb,
                per_op_latency_ms=client.latency_summary(),
                counterexample=f"step {idx} ({op} {params}): {exc}",
                host_immutability_ok=host_ok,
            )

    # Final full mount verification
    ok_final, final_diffs = ref_model.compare_with_dir(mount_dir)
    if not ok_final:
        return ReplayOutcome(
            passed=False,
            steps_passed=steps_passed,
            steps_total=len(schedule),
            total_wall_ms=(time.perf_counter() - t_start) * 1000.0,
            peak_rss_mb=client.peak_rss_mb,
            per_op_latency_ms=client.latency_summary(),
            counterexample="final mount tree mismatch vs reference model: " + "; ".join(final_diffs[:5]),
            host_immutability_ok=host_ok,
        )

    client.sample_rss()
    return ReplayOutcome(
        passed=True,
        steps_passed=steps_passed,
        steps_total=len(schedule),
        total_wall_ms=(time.perf_counter() - t_start) * 1000.0,
        peak_rss_mb=client.peak_rss_mb,
        per_op_latency_ms=client.latency_summary(),
        host_immutability_ok=host_ok,
    )
