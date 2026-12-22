# Exterior Boundary Contract $B_{\text{fs}}$: Concurrent In-Memory POSIX-over-FUSE Filesystem

> **Scope:** Track A (MVP) — Pure in-memory concurrent POSIX filesystem exposed strictly through the Linux FUSE userspace boundary.
> *(Stretch hook: Track B durable/crash-consistent backing-image semantics are intentionally omitted from this contract and will live in a separate boundary file if enabled.)*

## 1. Formal Boundary Specification

```text
boundary PosixMemFS[Thread t] {
  // Exterior POSIX/FUSE VFS operations only (zero internal structure prescribed)
  port Getattr(t, path) -> status_stat,
       Readdir(t, path) -> status_entries,
       Mkdir(t, path, mode) -> status,
       Rmdir(t, path) -> status,
       Create(t, path, mode, flags) -> status_fh,
       Open(t, path, flags) -> status_fh,
       Read(t, fh, off, len) -> status_bytes,
       Write(t, fh, off, data) -> status_count,
       Truncate(t, path_or_fh, size) -> status,
       Unlink(t, path) -> status,
       Rename(t, src, dst, flags) -> status,
       Link(t, oldpath, newpath) -> status,
       Symlink(t, target, linkpath) -> status,
       Readlink(t, path) -> status_target,
       Chmod(t, path, mode) -> status,
       Chown(t, path, uid, gid) -> status,
       Utimens(t, path, atime, mtime) -> status,
       Statfs(t, path) -> status_statvfs,
       Flush(t, fh) -> status,
       Fsync(t, fh, datasync) -> status,
       Release(t, fh) -> status

  // Boundary-visible abstract filesystem state
  state fs_tree, open_handles

  // E: Real Linux VFS + multi-threaded FUSE kernel/userspace environment
  assume concurrent_vfs_threads(t) and fuse_kernel_cache_coherency
  assume arbitrary_path_interleavings and bounded_ram(MemBudget)

  // B: End-to-end observable POSIX semantics & concurrency guarantees
  guarantee always linearizable_posix_ops(fs_tree, open_handles)
  guarantee always (Read(t, fh, off, n) == slice(content(fs_tree, fh), off, n))
  guarantee always (Rename(t, src, dst) => atomic_replace(fs_tree, src, dst))
  guarantee always (Unlink(t, p) and open_fh(p) => readable_until_release(open_handles, p))
  guarantee always (valid_error_errno(op, fs_tree))
  guarantee always (deadlock_free and (op_invoked(t) => eventually_T op_returns(t)))
  guarantee always (in_memory_only(fs_tree) and no_host_fs_passthrough)
}
```

## 2. Mountpoint & Build Interface Contract

1. **Build Artifact:** The candidate workspace MUST provide a `Makefile` whose default target (`make`) builds an executable binary `./fs_bin` (compiling cleanly with standard C/C++ toolchains and `pkg-config fuse3` or `pkg-config fuse`).
2. **CLI Invocation:** `./fs_bin` MUST accept standard FUSE command-line arguments and mount point, forwarding them directly to `fuse_main` (or equivalent FUSE session setup):
   ```text
   ./fs_bin [FUSE options...] <mountpoint>
   ```
3. **Locked Mount Flags:** The evaluation harness launches `./fs_bin` with a fixed, identical set of FUSE mount flags (e.g., foreground `-f` and explicit `-o attr_timeout=0,entry_timeout=0,negative_timeout=0`). The candidate MUST honor all harness-supplied FUSE CLI flags and MUST NOT internally override caching, writeback, or mount options. (Under `libfuse3`, `-o max_write` is not a CLI option; if uniform 128 KiB write chunks are desired, configure `conn->max_write = 131072` inside the `.init()` callback.)
4. **Clean Shutdown:** Upon receiving `SIGTERM`/`SIGINT` or `fusermount3 -uz <mountpoint>`, `./fs_bin` MUST exit cleanly without hanging or leaking child processes.

## 3. Observable POSIX Operation Semantics

Every operation MUST satisfy standard Linux/POSIX semantics observable through the mounted directory tree:

- **Namespace & Root:** Fresh mount exposes an empty root directory `/` (`S_IFDIR | 0755`, `st_nlink >= 2`, containing `.` and `..`).
- **Path Resolution & Limits:** Enforce `NAME_MAX` (255 bytes per component) and `PATH_MAX` (4096 bytes) returning `-ENAMETOOLONG`. Traversing through a non-directory component MUST return `-ENOTDIR`; missing intermediate or final components return `-ENOENT`.
- **Files (`create`, `open`, `read`, `write`, `truncate`, `release`):**
  - `create` creates a regular file with the requested mode (`S_IFREG | (mode & 07777)`), sets timestamps (`atime`, `mtime`, `ctime`), and returns an open handle; fails with `-EEXIST` when combined with `O_EXCL` on an existing path.
  - `open` honors `O_CREAT`, `O_EXCL`, `O_TRUNC`, `O_APPEND`, and access modes; opening a directory for write returns `-EISDIR`.
  - `read` at offset $\ge$ file size returns `0` (EOF); partial reads near EOF return exact remaining bytes.
  - `write` at offset $>$ current file size zero-fills the gap (sparse-write semantics) and updates `st_size`, `mtime`, and `ctime`.
  - `truncate` shrinking discards trailing bytes; extending zero-fills newly allocated bytes; both update `st_size`, `mtime`, `ctime`.
  - **Unlink-while-open:** Unlinking a path that still has open file handles removes the directory entry immediately (so subsequent lookups fail with `-ENOENT`), decrements `st_nlink`, and keeps file data and metadata accessible via existing open handles (`read`, `write`, `fstat` reporting `st_nlink == 0`) until the final `release` reclaims storage.
- **Directories (`mkdir`, `rmdir`, `readdir`):**
  - `mkdir` creates an empty directory (`st_nlink == 2`), increments parent `st_nlink`, fails with `-EEXIST` if path exists or `-ENOENT` if parent is missing.
  - `rmdir` removes only empty directories; returns `-ENOTEMPTY` if non-empty, `-ENOTDIR` on a regular file, `-EINVAL` or `-EBUSY` on `.`/`..`/root, and decrements parent `st_nlink`.
  - `readdir` enumerates `.`, `..`, and all current entries accurately, including large directories (thousands of entries) without truncation or duplicates.
- **Atomic `rename`:**
  - Atomically moves `src` to `dst` (whether within the same directory or across directories), updating parent link counts when moving directories.
  - Replacing an existing regular file atomically unlinks the target (preserving open handles on the replaced file until release).
  - Replacing an empty directory with a directory succeeds atomically; replacing a non-empty directory returns `-ENOTEMPTY`; replacing a directory with a non-directory returns `-EISDIR`; replacing a non-directory with a directory returns `-ENOTDIR`; moving a directory into its own subtree returns `-EINVAL`.
  - `rename(p, p)` is a no-op returning `0` when `p` exists.
- **Links (`link`, `symlink`, `readlink`):**
  - Hard `link` creates a new directory entry referencing the same underlying file object, increments `st_nlink`, and keeps `st_ino` identical; hard-linking a directory returns `-EPERM`.
  - `symlink` stores arbitrary target strings and `readlink` returns the exact target bytes; `lstat`/`getattr` reports `S_IFLNK` and `st_size == strlen(target)`.
- **Metadata (`getattr`, `chmod`, `chown`, `utimens`, `statfs`):**
  - Maintain accurate `st_ino`, `st_mode`, `st_nlink`, `st_uid`, `st_gid`, `st_size`, `st_blocks`, `st_atime`, `st_mtime`, `st_ctime`.
  - `statfs` reports sensible non-zero block size, total/free capacity reflecting bounded RAM, and inode counts.
- **Flush & Sync (`flush`, `fsync`):** Return `0` on valid handles (Track A is volatile in-memory; Track B will strengthen `fsync` durability in a separate contract).

## 4. Concurrency, Resource & Errno Guarantees

- **Multi-Threaded Safety:** FUSE dispatches concurrent requests across multiple kernel/user threads by default. All operations MUST be thread-safe, linearizable, race-free, and deadlock-free under high concurrency (e.g., 16+ simultaneous threads performing mixed metadata and I/O operations).
- **Consistent Errno Semantics:** Operations MUST return negated POSIX errno codes (`-ENOENT`, `-EEXIST`, `-ENOTDIR`, `-EISDIR`, `-ENOTEMPTY`, `-EINVAL`, `-ENAMETOOLONG`, `-EPERM`, `-ENOSPC`, `-ENOMEM`, `-EBADF`) matching Linux VFS expectations.
- **Memory Discipline:** Reclaim memory promptly on final unlink+release and `truncate` shrink. On allocation failure or configured RAM cap, fail gracefully with `-ENOMEM` or `-ENOSPC` without corrupting filesystem state or crashing.

## 5. Strict Anti-Passthrough Contract (In-Memory Only)

- All filesystem state (directory entries, metadata, file payloads, symlinks) MUST reside **exclusively in process memory** (heap/anonymous memory).
- **ZERO Host Filesystem Delegation:** After FUSE mount initialization completes, the daemon MUST NOT open, create, read, write, rename, unlink, or delegate storage to any host filesystem path (including `/tmp`, `/var`, `/dev/shm`, or any backing directory/file).
- **ZERO External Subprocesses or Dynamic Escape:** The binary MUST NOT invoke `system`, `popen`, `fork`, `exec*`, or `dlopen` (standard `libfuse` invocation of `fusermount`/`fusermount3` during initial mount setup is handled by `libfuse` itself).
- **Internal Freedom:** Subject to Sections 1–5, the interior design (data structures, memory layout, synchronization strategy, file organization) is completely unconstrained.
