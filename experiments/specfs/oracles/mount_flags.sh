#!/usr/bin/env bash
# Single source of truth for LOCKED identical FUSE mount flags across ALL E1
# baselines (SYSSPEC-Base, SYSSPEC-Ext4, null-FUSE ceiling) and synthesized
# collapsed interiors.
#
# Guarantees mount flags and kernel cache
# behavior are identical across every benchmarked filesystem and never
# agent-editable.
#
# Usage:
#   source experiments/specfs/oracles/mount_flags.sh
#   ./fs_bin "${SPECFS_LOCKED_FUSE_ARGS[@]}" "${MOUNTPOINT}"
#
# Or query programmatically:
#   bash experiments/specfs/oracles/mount_flags.sh --print
#   bash experiments/specfs/oracles/mount_flags.sh --json

set -euo pipefail

# Locked FUSE mount options compatible with both libfuse3 and libfuse2 without root:
#   -f                 : run in foreground so process-group runner controls lifecycle
#   attr_timeout=0     : disable stale kernel attribute cache across concurrent threads
#   entry_timeout=0    : disable stale kernel dentry cache across renames/unlinks
#   negative_timeout=0 : disable stale negative dentry cache
# Note: libfuse3 removed `-o max_write` as a CLI mount option; binaries wanting
# uniform 128 KiB write chunks set `conn->max_write = 131072` inside `.init()`.
export SPECFS_FUSE_API_VERSION="${SPECFS_FUSE_API_VERSION:-31}"
export SPECFS_LOCKED_MOUNT_OPTS="attr_timeout=0,entry_timeout=0,negative_timeout=0"
export SPECFS_LOCKED_FUSE_FLAGS_STR="-f -o ${SPECFS_LOCKED_MOUNT_OPTS}"
SPECFS_LOCKED_FUSE_ARGS=("-f" "-o" "${SPECFS_LOCKED_MOUNT_OPTS}")

specfs_mount_flags_string() {
  printf '%s\n' "${SPECFS_LOCKED_FUSE_FLAGS_STR}"
}

specfs_mount_flags_json() {
  printf '{"fuse_api_version":"%s","mount_opts":"%s","args":["-f","-o","%s"],"flags_str":"%s"}\n' \
    "${SPECFS_FUSE_API_VERSION}" \
    "${SPECFS_LOCKED_MOUNT_OPTS}" \
    "${SPECFS_LOCKED_MOUNT_OPTS}" \
    "${SPECFS_LOCKED_FUSE_FLAGS_STR}"
}

specfs_unmount() {
  local mnt="${1:-}"
  if [ -z "${mnt}" ]; then
    return 0
  fi
  if command -v fusermount3 >/dev/null 2>&1; then
    fusermount3 -uz "${mnt}" 2>/dev/null || true
  fi
  if command -v fusermount >/dev/null 2>&1; then
    fusermount -uz "${mnt}" 2>/dev/null || true
  fi
  if command -v umount >/dev/null 2>&1; then
    umount -l "${mnt}" 2>/dev/null || true
  fi
}

# Allow direct invocation for Python/shell callers querying locked flags.
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  case "${1:---print}" in
    --print)
      specfs_mount_flags_string
      ;;
    --json)
      specfs_mount_flags_json
      ;;
    --unmount)
      specfs_unmount "${2:-}"
      ;;
    *)
      echo "Usage: $0 [--print|--json|--unmount <mountpoint>]" >&2
      exit 2
      ;;
  esac
fi
