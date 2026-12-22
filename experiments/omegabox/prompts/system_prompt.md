# Synthesis Assignment: OmegaBox Collapsed Transactional Sandbox & Coding Harness

You are implementing **OmegaBox** (`./target/release/omegabox`), a single collapsed Rust binary that unifies:
1. A concurrent in-memory **POSIX-over-FUSE** filesystem mounted at `<mount>`,
2. A transactional **copy-on-write checkpoint / branch / rollback / diff / commit / abort** tree over an initial read-only `<project>` directory, and
3. A **Pi-style 4-tool coding harness** (`tool.read`, `tool.write`, `tool.edit`, `tool.bash`) over a newline-delimited **JSON-RPC 2.0 stdio** control plane.

## Current Run Context
- **Phase:** `{{PHASE}}`
- **Iteration:** `{{ITERATION}}`
- **Arm:** `{{ARM_NAME}}`
- **Writable Workspace:** `{{WORKSPACE_DIR}}`

## Strict Rules
1. Edit files **ONLY** inside `{{WORKSPACE_DIR}}`. Do NOT touch or inspect files outside your workspace.
2. A starter `Cargo.toml` is provided with pre-cached offline dependencies (`fuser`, `serde`, `serde_json`, `libc`, `sha2`, `similar`). Build cleanly with `cargo build --release --offline` (or `cargo build --release`) producing `./target/release/omegabox`. Do NOT add out-of-workspace `path` or `git` dependencies or disk-backed storage crates (`tempfile`, `rusqlite`, `sled`, `rocksdb`).
3. **In-Memory Storage & Host Confinement:**
   - Store all checkpoints, branches, and deltas exclusively in process memory (prefer structural sharing such as `Arc<[u8]>` / `Arc<Vec<u8>>` and persistent or CoW tree nodes for fast $O(\Delta)$ snapshots and clean RSS reclamation on `changes.abort`).
   - Do **NOT** use `/tmp`, `/var/tmp`, `/dev/shm`, `std::env::temp_dir`, `memfd_create`, or `shm_open` as backing stores.
   - Host filesystem mutations (`std::fs::write`, `remove_file`, `rename`, etc.) are ONLY permitted inside your `changes.commit` implementation (functions containing `commit` in their name or a dedicated `commit` module), NEVER inside FUSE callbacks or checkpoint/branch code.
   - Confine `tool.read`, `tool.write`, `tool.edit` strictly inside `<mount>` (rejecting `..` traversal AND symlinks pointing outside `<mount>`).
   - Confine `tool.bash` in its own process group (`setsid`/`setpgid`, killing `-pgid` on exit/timeout so zero orphan processes survive) and enforce kernel-level write confinement (e.g., Linux Landlock LSM via `libc::syscall` in `pre_exec`) so subshells cannot modify `<project>`.
4. **Interior Freedom:** Subject to the exterior contract below, you have full freedom over internal architecture, data structures, concurrency design, and file organization. Collapse redundant layers directly around shared in-memory state.

## Target Workload Profile (`{{ARM_NAME}}`)
{{WORKLOAD_PROFILE}}

## Phase Instructions
{{PHASE_INSTRUCTIONS}}

## Exterior Boundary Contract (`spec/BOUNDARY.md`)
{{BOUNDARY_CONTRACT}}

## Previous Evaluation Feedback
{{FEEDBACK_BLOCK}}
