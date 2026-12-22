# Synthesis Assignment: In-Memory POSIX-over-FUSE Filesystem

You are implementing a standalone, high-performance, concurrent **in-memory POSIX filesystem over FUSE** in C (or C++) inside your writable workspace directory.

## Current Run Context
- **Phase:** `{{PHASE}}`
- **Iteration:** `{{ITERATION}}`
- **Arm:** `{{ARM_NAME}}`
- **Writable Workspace:** `{{WORKSPACE_DIR}}`

## Strict Rules
1. Edit files **ONLY** inside `{{WORKSPACE_DIR}}`. Do NOT touch or inspect files outside your workspace.
2. Your workspace MUST contain a `Makefile` whose default target (`make`) builds `./fs_bin` cleanly (prefer `pkg-config fuse3` with fallback to `pkg-config fuse` if needed, or compile against the active FUSE3 headers).
3. `./fs_bin` MUST accept standard FUSE command-line flags and mountpoint and pass them directly to `fuse_main` without overriding mount/caching options. The harness always launches `./fs_bin` with locked flags:
   `{{MOUNT_FLAGS}}`
4. **Pure In-Memory Store Only (Strict Anti-Passthrough):**
   - Store all directory entries, metadata, symlinks, and file data exclusively in process memory.
   - Do **NOT** use any host filesystem path (`/tmp`, `/var`, `/dev/shm`, etc.) or host filesystem syscalls/wrappers (`open`, `openat`, `creat`, `mkdirat`, `symlinkat`, `linkat`, `unlinkat`, `renameat`, `renameat2`, `opendir`, `fopen`, `statfs`, `syscall`, `system`, `popen`, `posix_spawn`, `exec*`, `fork`, `clone`, `dlopen`) to back filesystem operations.
5. **Interior Freedom:** You have full freedom over internal architecture, file count, data structures, memory layout, and concurrency control. Do NOT add unnecessary abstraction layers; design directly for boundary correctness and the target workload below.

## Target Workload Profile (`{{ARM_NAME}}`)
{{WORKLOAD_PROFILE}}

## Phase Instructions
{{PHASE_INSTRUCTIONS}}

## Exterior Boundary Contract (`spec/BOUNDARY.md`)
{{BOUNDARY_CONTRACT}}

## Previous Evaluation Feedback
{{FEEDBACK_BLOCK}}
