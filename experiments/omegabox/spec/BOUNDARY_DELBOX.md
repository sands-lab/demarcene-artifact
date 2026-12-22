# Exterior Boundary Contract $B_{\Delta}$: DelBox (2-Way Collapse: SpecFS $\times$ DeltaBox)

> **Scope:** Harness-agnostic 2-way collapse composing **SpecFS (POSIX-over-FUSE in-memory VFS)** $\times$ **DeltaBox (transactional MCTS checkpoint/branch DAG, structural diff, conflict-safe commit, prompt abort, and Landlock-confined command execution)** into a single Rust binary (`./target/release/delbox`). DelBox keeps the coding-agent harness (e.g., Pi, Claude Code, Codex, Moatless) strictly **outside** the boundary: external clients read/write/edit files via standard POSIX syscalls on `--mount` and invoke commands via `session.exec`.

## 1. Formal Boundary Specification

```text
boundary DelBox[Thread t, Branch b, Checkpoint c, ExecCall k] {
  // Composed 2-way exterior ports: PosixMemFS[t] x DeltaTree[b, c] x ConfinedExec[k]
  port PosixVFS(t, op, args) -> status_val,
       SessionStatus() -> status_info,
       CheckpointCreate(ckpt_id_opt) -> ckpt_info,
       BranchCreate(name, from_ref) -> branch_info,
       BranchSwitch(name) -> active_info,
       CheckpointRestore(ckpt_id, branch_opt) -> restore_info,
       DiffList(branch_opt, against_opt) -> diff_sets,
       ChangesCommit(branch_opt) -> commit_result,
       ChangesAbort(branch_opt, reset_all) -> abort_result,
       SessionExec(k, argv, timeout_ms, cwd_opt) -> proc_result,
       SessionStop() -> stop_ack

  // Boundary-visible abstract state
  state host_tree, base_ckpt, ckpt_dag, branch_fs, active_branch, open_handles

  // E: Real Linux VFS/FUSE, multi-threaded syscalls, MCTS schedules, untrusted subprocesses
  assume concurrent_vfs_threads(t) and fuse_kernel_cache_coherency
  assume arbitrary_mcts_tree_schedules(b, c) and bounded_ram(MemBudget)
  assume untrusted_subprocesses(k) and external_host_mutations(host_tree)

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
  guarantee always (DiffList(b, ref) == exact_structural_diff(resolve_tree(ref), branch_fs[b]))
  guarantee always (before_commit => sha256(host_fs) == sha256(host_tree))
  guarantee always (host_modified_externally(host_tree) and ChangesCommit(b) => err_project_conflict and host_unchanged)
  guarantee always (no_host_conflict and ChangesCommit(b) => host_fs == branch_fs[b] and base_ckpt_updated)
  guarantee always (ChangesAbort(b, all) => host_unchanged and prompt_memory_reclaim(b, all))

  // B3: ConfinedExec[k] & lifecycle guarantees (harness-agnostic)
  guarantee always (SessionExec(k, argv, T) => cwd_in_mount and no_host_dir_writes and no_orphan_procs_after(T))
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

1. **Build Artifact:** `cargo build --release --offline` (using pre-cached offline crates `fuser`, `serde`, `serde_json`, `libc`, `sha2`, `similar`) MUST produce `./target/release/delbox`.
2. **CLI Invocation:**
   ```text
   ./target/release/delbox serve --project <abs_host_dir> --mount <abs_empty_mount_dir> [--max-ram-mb <N>]
   ```
3. **Startup Readiness Line:** Once `<project>` is ingested into root checkpoint `"c0"`, root branch `"main"` is active, and `<mount>` is mounted and serving POSIX calls, emit one JSON line on `stdout` and flush:
   ```json
   {"event":"ready","mountpoint":"<abs_empty_mount_dir>","root_branch":"main","root_ckpt":"c0"}
   ```
4. **Control-Plane Framing:** Newline-delimited JSON-RPC 2.0 over `stdin`/`stdout` (diagnostics on `stderr` only).

## 3. JSON-RPC 2.0 Control-Plane Methods

| Method | Params | Result / Contract |
|---|---|---|
| `session.status` | `{}` | `{"mountpoint", "project", "active_branch", "head_ckpt", "branches": [...], "checkpoints": [...], "dirty": bool, "ram_bytes": int}` |
| `checkpoint.create` | `{"name"?: str, "ckpt_id"?: str}` | Captures immutable DAG snapshot of active branch under `name`/`ckpt_id` (auto `"c1"`, ... if omitted); returns `{"ckpt_id", "parent_ckpt", "branch"}`. Fails if ID already exists. |
| `branch.create` | `{"name": str, "from_ckpt"?: str, "from_branch"?: str}` | Creates branch from `from_ckpt`, `from_branch`, or active branch state; returns `{"branch", "base_ckpt"}`. Fails if `name` exists or ref missing. |
| `branch.switch` | `{"name": str}` | Atomically switches `<mount>` to branch `name`; returns `{"active_branch", "head_ckpt"}`. Fails if `name` missing. |
| `checkpoint.restore` | `{"ckpt_id": str, "branch"?: str}` | Restores `branch` (default active) to exact snapshot `ckpt_id` without mutating any checkpoint or other branch; returns `{"branch", "ckpt_id"}`. |
| `diff.list` | `{"branch"?: str, "against"?: str}` | Compares `branch` (default active) against `against` (default `"c0"`, accepts ckpt ID or branch name); returns sorted relative POSIX paths of regular files & symlinks: `{"added": [...], "modified": [...], "deleted": [...]}`. |
| `changes.commit` | `{"branch"?: str}` | Checks `<project>` for external modifications against base snapshot; if modified, returns JSON-RPC error containing `"project-conflict"` and `data: {"type": "project-conflict", "paths": [...]}` (leaving `<project>` untouched). Otherwise applies deltas to `<project>`, updates base snapshot, and returns `{"committed": true, "added": [...], "modified": [...], "deleted": [...], "new_root_ckpt": str}`. |
| `changes.abort` | `{"branch"?: str, "reset_all"?: bool}` | Discards uncommitted sandbox deltas (if `reset_all` or `branch` omitted: drops non-`main` branches and resets `main` to base snapshot; else drops/resets `branch`), reclaims memory promptly, leaves `<project>` untouched; returns `{"aborted": true, "reclaimed_branches": [...]}`. |
| `session.exec` | `{"argv": [str, ...], "timeout_ms"?: int, "cwd"?: str}` | Executes `argv` in `<mount>` (or `<mount>/<cwd>`) in its own process group (`setsid`/`setpgid`). Kills entire process group on exit/timeout (`timeout_ms` default 15000). MUST prevent writes to `<project>` (e.g., Linux Landlock LSM, dynamically checking ABI v1/v2/v3). Returns `{"exit_code", "stdout", "stderr", "timed_out"}`. |
| `session.stop` | `{}` | Cleanly unmounts `<mount>`, terminates any child process groups, replies `{"stopped": true}`, and exits 0. |

## 4. POSIX, Concurrency & Confinement Invariants

- **POSIX-over-FUSE:** `<mount>` MUST expose full linearizable POSIX semantics for regular files, directories, and symlinks (`getattr`, `lookup`, `readdir`, `mkdir`, `rmdir`, `create`, `open`, `read`, `write`, `setattr`/`truncate`, `unlink`, `rename`, `symlink`, `readlink`, `release`, `statfs`), including sparse writes, `O_EXCL`, `O_APPEND`, unlink-while-open surviving checkpoint/restore, 2,000+ entry `readdir`, `NAME_MAX` (255 bytes -> `ENAMETOOLONG`), dir-into-subtree `rename` (`EINVAL`), and 16-thread concurrency. External harnesses rely on fast, coherent POSIX file I/O through `<mount>`.
- **Zero Stale Kernel Cache Views:** Ensure `branch.switch`, `checkpoint.restore`, and direct POSIX writes through `<mount>` are immediately coherent across external processes, `session.exec`, `checkpoint.create`, and `diff.list`.
- **In-Memory Copy-on-Write Storage:** All snapshots, branches, and deltas MUST live in process memory (no `/tmp`, `/var/tmp`, `/dev/shm` backing stores; no `.deltabox` or other dotfiles written into `<project>`). Share immutable file blobs / structural trees (`Arc`) for $O(\Delta)$ checkpoint/branch latency and RSS, reclaiming dropped deltas immediately on `changes.abort`.
- **Strict Host Confinement:** Prior to `changes.commit`, `<project>` MUST remain bit-for-bit identical (SHA-256). `session.exec` MUST enforce write confinement against `<project>` (e.g., Landlock LSM) and kill its entire process group so zero orphan processes remain.
