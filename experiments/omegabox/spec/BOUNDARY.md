# Exterior Boundary Contract $B_{\Omega}$: OmegaBox ($\Omega$Box)

> **Scope:** Experiment E6 — Single collapsed Rust binary (`./target/release/omegabox`) composing a **Pi-style 4-tool coding harness** $\times$ **DeltaBox transactional tree-branching & diff/commit/abort sandbox** (strict superset of both `delta-box-ae` FS-MCTS `checkpoint(ckpt_id)`/`restore(ckpt_id)`/`worker_ops` and `deltabox-lite` `diff`/`commit`/`abort`) $\times$ **SpecFS POSIX-over-FUSE in-memory VFS**, with no `DeltaCR`, no custom kernel patches, and no boundary-language compiler.

## 1. Formal Boundary Specification

```text
boundary OmegaBox[Thread t, Branch b, Checkpoint c, ToolCall k] {
  // Composed exterior ports: PosixMemFS[t] x DeltaTree[b, c] x CodingHarness[k]
  port PosixVFS(t, op, args) -> status_val,
       SessionStatus() -> status_info,
       CheckpointCreate(ckpt_id_opt) -> ckpt_info,
       BranchCreate(name, from_ref) -> branch_info,
       BranchSwitch(name) -> active_info,
       CheckpointRestore(ckpt_id, branch_opt) -> restore_info,
       DiffList(branch_opt, against_opt) -> diff_sets,
       ChangesCommit(branch_opt) -> commit_result,
       ChangesAbort(branch_opt, reset_all) -> abort_result,
       ToolRead(k, path, off, lim) -> text_slice,
       ToolWrite(k, path, content) -> write_stat,
       ToolEdit(k, path, old_s, new_s, all) -> edit_stat,
       ToolBash(k, cmd, timeout_ms, cwd_opt) -> proc_result,
       SessionStop() -> stop_ack

  // Boundary-visible abstract state
  state host_tree, base_ckpt, ckpt_dag, branch_fs, active_branch, open_handles

  // E: Real Linux VFS/FUSE, multi-threaded syscalls, MCTS schedules, untrusted bash
  assume concurrent_vfs_threads(t) and fuse_kernel_cache_coherency
  assume arbitrary_mcts_tree_schedules(b, c) and bounded_ram(MemBudget)
  assume untrusted_tool_paths_and_subshells(k) and external_host_mutations(host_tree)

  // B1: PosixMemFS[t] linearizable POSIX-over-FUSE guarantees on active_branch
  guarantee always linearizable_posix_ops(branch_fs[active_branch], open_handles)
  guarantee always (PosixRead(t, fh, off, n) == slice(content(fh), off, n))
  guarantee always (PosixWrite(t, fh, off, d) and off > size => zero_fill_sparse_gap)
  guarantee always (PosixTruncate(t, p, sz) => size(branch_fs[active_branch][p]) == sz)
  guarantee always (PosixRename(t, src, dst) => atomic_replace(branch_fs[active_branch], src, dst))
  guarantee always (PosixUnlink(t, p) and open_fh(p) => readable_until_release(open_handles, p))
  guarantee always (PosixSymlink(t, tgt, p) => PosixReadlink(t, p) == tgt)
  guarantee always valid_posix_errno(op, branch_fs[active_branch])
  guarantee always (in_memory_only(ckpt_dag, branch_fs) and no_temp_dir_backing)

  // B2: DeltaTree[b, c] MCTS checkpoint/restore DAG + branching + diff/commit/abort
  guarantee always (CheckpointCreate(c) => immutable_dag_node(ckpt_dag[c], branch_fs[active_branch]))
  guarantee always (BranchCreate(b, ref) => branch_fs[b] == resolve_tree(ref))
  guarantee always (BranchSwitch(b) => mount_view == branch_fs[b] and branches_isolated(b))
  guarantee always (CheckpointRestore(c, b) => branch_fs[b] == ckpt_dag[c] and ckpt_dag_intact)
  guarantee always (mcts_worker_ops(k) => deterministic_state_transition(branch_fs[active_branch]))
  guarantee always (DiffList(b, ref) == exact_structural_diff(resolve_tree(ref), branch_fs[b]))
  guarantee always (before_commit => sha256(host_fs) == sha256(host_tree))
  guarantee always (host_modified_externally(host_tree) and ChangesCommit(b) => err_project_conflict and host_unchanged)
  guarantee always (no_host_conflict and ChangesCommit(b) => host_fs == branch_fs[b] and base_ckpt_updated)
  guarantee always (ChangesAbort(b, all) => host_unchanged and prompt_memory_reclaim(b, all))

  // B3: CodingHarness[k] 4-tool semantics & confinement guarantees
  guarantee always (ToolRead(k, p) or ToolWrite(k, p) or ToolEdit(k, p) => confined_in_mount(realpath(p)))
  guarantee always (ToolRead(k, p, off, lim) => exact_line_slice(branch_fs[active_branch][p], off, lim))
  guarantee always (ToolEdit(k, p, old_s, new_s, false) and count(old_s) != 1 => err_non_unique and file_unchanged)
  guarantee always (ToolWrite(k, p, s) => branch_fs[active_branch][p] == s)
  guarantee always (ToolBash(k, cmd, T) => cwd_in_mount and no_host_dir_writes and no_orphan_procs_after(T))
  guarantee always (deadlock_free and (op_invoked => eventually_T op_returns))
  guarantee always (SessionStop() => clean_unmount and zero_leaked_children)
  guarantee always (host_writes_confined_to_commit_only)
  guarantee always (zero_stale_kernel_dentry_on_switch_or_restore)
  guarantee always (open_handles_survive_checkpoint_and_restore)
  guarantee always (oom_or_ram_cap => graceful_enospc_or_rpc_error_without_corruption)
  guarantee always (deterministic_sorted_diff_and_status_responses)
  guarantee always (strict_jsonrpc_2_0_stdio_framing)
}
```

## 2. Build & CLI Invocation Contract

1. **Build Artifact:** The candidate workspace ships a starter `Cargo.toml` with pre-cached offline crates (`fuser`, `serde`, `serde_json`, `libc`, `sha2`, `similar`). Running `cargo build --release --offline` (or `cargo build --release`) MUST produce `./target/release/omegabox`.
2. **CLI Invocation:**
   ```text
   ./target/release/omegabox serve --project <abs_host_dir> --mount <abs_empty_mount_dir> [--max-ram-mb <N>]
   ```
3. **Startup Readiness Line:** Once `<project>` is ingested into root checkpoint `"c0"`, root branch `"main"` is active, and `<mount>` is mounted and serving POSIX calls, the binary MUST emit exactly one JSON line on `stdout` and flush:
   ```json
   {"event":"ready","mountpoint":"<abs_empty_mount_dir>","root_branch":"main","root_ckpt":"c0"}
   ```
4. **Control-Plane Framing:** Newline-delimited JSON-RPC 2.0 over `stdin`/`stdout` (one JSON object per line; use `stderr` exclusively for diagnostics).
   - Request: `{"jsonrpc":"2.0","id":1,"method":"<method>","params":{...}}`
   - Success: `{"jsonrpc":"2.0","id":1,"result":{...}}`
   - Error: `{"jsonrpc":"2.0","id":1,"error":{"code":-32000,"message":"...","data":{...}}}`

## 3. JSON-RPC 2.0 Control-Plane Methods

OmegaBox is a **strict superset** of both:
- `delta-box-ae`'s FS-MCTS tree-branching model (`checkpoint(ckpt_id)` / `restore(ckpt_id)` / `worker_ops` mapped onto `tool.{read,write,edit,bash}`), and
- `deltabox-lite`'s linear diff / commit / abort / conflict-detection sandbox model.

| Method | Params | Result / Contract |
|---|---|---|
| `session.status` | `{}` | `{"mountpoint", "project", "active_branch", "head_ckpt", "branches": [...], "checkpoints": [...], "dirty": bool, "ram_bytes": int}` |
| `checkpoint.create` | `{"name"?: str, "ckpt_id"?: str}` | Captures immutable DAG snapshot of active branch under `name` / `ckpt_id` (auto-generated e.g. `"c1"` if omitted); returns `{"ckpt_id", "parent_ckpt", "branch"}`. Fails if ID already exists. |
| `branch.create` | `{"name": str, "from_ckpt"?: str, "from_branch"?: str}` | Creates branch from `from_ckpt`, `from_branch`, or active branch state; returns `{"branch", "base_ckpt"}`. Fails if `name` exists or ref missing. |
| `branch.switch` | `{"name": str}` | Atomically switches `<mount>` to branch `name`; returns `{"active_branch", "head_ckpt"}`. Fails if `name` missing. |
| `checkpoint.restore` | `{"ckpt_id": str, "branch"?: str}` | Restores `branch` (default active) to exact snapshot `ckpt_id` without mutating any checkpoint in `ckpt_dag` or other branches; returns `{"branch", "ckpt_id"}`. |
| `diff.list` | `{"branch"?: str, "against"?: str}` | Compares `branch` (default active) against `against` (default `"c0"`, accepts ckpt ID or branch name); returns lexicographically sorted relative POSIX paths of regular files & symlinks: `{"added": [...], "modified": [...], "deleted": [...]}`. |
| `changes.commit` | `{"branch"?: str}` | Verifies `<project>` against base snapshot for external edits; if modified externally, returns JSON-RPC error with message containing `"project-conflict"` and `data: {"type": "project-conflict", "paths": [...]}` (leaving `<project>` untouched). Otherwise applies all deltas (files, modes, symlinks, dirs, deletions) to `<project>`, updates base snapshot, and returns `{"committed": true, "added": [...], "modified": [...], "deleted": [...], "new_root_ckpt": str}`. |
| `changes.abort` | `{"branch"?: str, "reset_all"?: bool}` | Discards uncommitted sandbox deltas (if `reset_all` or `branch` omitted: drops non-`main` branches and resets `main` to base snapshot; else drops/resets `branch`), reclaims memory promptly, leaves `<project>` untouched; returns `{"aborted": true, "reclaimed_branches": [...]}`. |
| `tool.read` | `{"path": str, "offset"?: int, "limit"?: int}` | Reads UTF-8 lines (`offset` 1-based default 1, `limit` default 2000) strictly inside `<mount>`; returns `{"content", "total_lines", "truncated"}`. Rejects `..` or symlink escapes outside `<mount>`. |
| `tool.write` | `{"path": str, "content": str}` | Creates parent dirs as needed and writes UTF-8 `content` strictly inside `<mount>`; returns `{"bytes_written", "path"}`. Rejects escapes outside `<mount>`. |
| `tool.edit` | `{"path": str, "old_text": str, "new_text": str, "replace_all"?: bool}` | Exact string search-and-replace strictly inside `<mount>`. When `replace_all` is false/omitted, `old_text` MUST match exactly once (0 or >1 matches returns error without modifying file). Returns `{"replacements", "path"}`. |
| `tool.bash` | `{"command": str, "timeout_ms"?: int, "cwd"?: str}` | Runs `bash -c <command>` in `<mount>` (or `<mount>/<cwd>`) in its own process group (`setsid`/`setpgid`). Kills entire process group on exit/timeout (`timeout_ms` default 15000). MUST prevent writes to `<project>` (e.g., via Linux Landlock LSM or mount namespace). Returns `{"exit_code", "stdout", "stderr", "timed_out"}`. |
| `session.stop` | `{}` | Cleanly unmounts `<mount>`, terminates any child process groups, replies `{"stopped": true}`, and exits 0. |

## 4. POSIX, Concurrency & Confinement Invariants

- **POSIX-over-FUSE:** `<mount>` MUST expose full linearizable POSIX semantics for regular files, directories, and symlinks (`getattr`, `lookup`, `readdir`, `mkdir`, `rmdir`, `create`, `open`, `read`, `write`, `setattr`/`truncate`, `unlink`, `rename`, `symlink`, `readlink`, `release`, `statfs`), including sparse writes, `O_EXCL`, `O_APPEND`, unlink-while-open (`st_nlink == 0` until release, surviving checkpoint/restore without crashing), 2,000+ entry `readdir`, `NAME_MAX` (255 bytes -> `ENAMETOOLONG`), dir-into-subtree `rename` (`EINVAL`), and multi-threaded 16-thread safety.
- **Zero Kernel Cache Stale Views:** Mount with zero kernel attribute/entry caching (`TTL = 0`) so `branch.switch`, `checkpoint.restore`, and `tool.*` edits are immediately visible through `<mount>` and direct POSIX writes through `<mount>` are immediately visible to `tool.*`, `checkpoint.create`, and `diff.list`.
- **In-Memory Copy-on-Write Storage:** All snapshots, branches, and deltas MUST live in process memory (no `/tmp`, `/var/tmp`, `/dev/shm` backing stores, no host-FS writes outside `changes.commit`). Share immutable file blobs / structural trees across checkpoints and branches (e.g., `Arc<Vec<u8>>` / persistent maps) for $O(\Delta)$ checkpoint/branch latency and RSS, reclaiming dropped deltas immediately on `changes.abort`.
- **Strict Host Confinement:** Prior to `changes.commit`, `<project>` MUST remain bit-for-bit identical (SHA-256). `tool.read`/`write`/`edit` MUST reject `..` traversal and symlinks resolving outside `<mount>`. `tool.bash` MUST enforce write confinement against `<project>` (e.g., Linux Landlock LSM) and kill its entire process group so zero orphan processes remain.
