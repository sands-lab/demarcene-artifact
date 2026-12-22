/*
 * null_fuse.c — Minimal no-op FUSE ceiling reference for Experiment E1 (SpecFS).
 *
 * Measures raw Linux kernel <-> userspace /dev/fuse dispatch ceiling under the
 * EXACT SAME locked mount flags (oracles/mount_flags.sh) as SYSSPEC-Base,
 * SYSSPEC-Ext4, and synthesized collapsed interiors.
 *
 * Pure in-memory no-op: stores ZERO payload bytes and performs ZERO host FS
 * syscalls after FUSE mount initialization.
 */

#ifndef FUSE_USE_VERSION
#define FUSE_USE_VERSION 31
#endif

/* pkg-config --cflags fuse3 already adds -I.../include/fuse3, so <fuse.h>
 * works uniformly across both libfuse2 and libfuse3 (conda-forge & system). */
#include <fuse.h>

#include <errno.h>
#include <fcntl.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>

static int is_dir_hint(const char *path) {
    if (strcmp(path, "/") == 0) {
        return 1;
    }
    /* Benchmark and audit harnesses create shallow directories (bench_*, fio_*, audit_*, w0..w15). */
    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;
    if (strncmp(base, "bench_", 6) == 0 || strncmp(base, "fio_", 4) == 0 ||
        strncmp(base, "audit_", 6) == 0 ||
        (base[0] == 'w' && base[1] >= '0' && base[1] <= '9')) {
        return 1;
    }
    return 0;
}

#if FUSE_USE_VERSION >= 30
static int null_getattr(const char *path, struct stat *st, struct fuse_file_info *fi) {
    (void)fi;
#else
static int null_getattr(const char *path, struct stat *st) {
#endif
    memset(st, 0, sizeof(*st));
    st->st_uid = getuid();
    st->st_gid = getgid();
    st->st_atime = st->st_mtime = st->st_ctime = 1700000000;
    if (is_dir_hint(path)) {
        st->st_mode = S_IFDIR | 0755;
        st->st_nlink = 2;
        st->st_ino = 1;
        return 0;
    }
    st->st_mode = S_IFREG | 0644;
    st->st_nlink = 1;
    st->st_ino = 2;
    st->st_size = 64 * 1024 * 1024;
    st->st_blocks = st->st_size / 512;
    return 0;
}

#if FUSE_USE_VERSION >= 30
static int null_readdir(const char *path, void *buf, fuse_fill_dir_t filler,
                        off_t offset, struct fuse_file_info *fi,
                        enum fuse_readdir_flags flags) {
    (void)path;
    (void)offset;
    (void)fi;
    (void)flags;
    filler(buf, ".", NULL, 0, 0);
    filler(buf, "..", NULL, 0, 0);
    filler(buf, "null", NULL, 0, 0);
    return 0;
}
#else
static int null_readdir(const char *path, void *buf, fuse_fill_dir_t filler,
                        off_t offset, struct fuse_file_info *fi) {
    (void)path;
    (void)offset;
    (void)fi;
    filler(buf, ".", NULL, 0);
    filler(buf, "..", NULL, 0);
    filler(buf, "null", NULL, 0);
    return 0;
}
#endif

static int null_mkdir(const char *path, mode_t mode) {
    (void)path;
    (void)mode;
    return 0;
}

static int null_rmdir(const char *path) {
    (void)path;
    return 0;
}

static int null_create(const char *path, mode_t mode, struct fuse_file_info *fi) {
    (void)path;
    (void)mode;
    if (fi) {
        fi->fh = 1;
    }
    return 0;
}

static int null_open(const char *path, struct fuse_file_info *fi) {
    (void)path;
    if (fi) {
        fi->fh = 1;
    }
    return 0;
}

static int null_read(const char *path, char *buf, size_t size, off_t offset,
                     struct fuse_file_info *fi) {
    (void)path;
    (void)offset;
    (void)fi;
    memset(buf, 0, size);
    return (int)size;
}

static int null_write(const char *path, const char *buf, size_t size, off_t offset,
                      struct fuse_file_info *fi) {
    (void)path;
    (void)buf;
    (void)offset;
    (void)fi;
    return (int)size;
}

#if FUSE_USE_VERSION >= 30
static int null_truncate(const char *path, off_t size, struct fuse_file_info *fi) {
    (void)path;
    (void)size;
    (void)fi;
    return 0;
}
#else
static int null_truncate(const char *path, off_t size) {
    (void)path;
    (void)size;
    return 0;
}
#endif

static int null_unlink(const char *path) {
    (void)path;
    return 0;
}

#if FUSE_USE_VERSION >= 30
static int null_rename(const char *from, const char *to, unsigned int flags) {
    (void)from;
    (void)to;
    (void)flags;
    return 0;
}
#else
static int null_rename(const char *from, const char *to) {
    (void)from;
    (void)to;
    return 0;
}
#endif

#if FUSE_USE_VERSION >= 30
static int null_chmod(const char *path, mode_t mode, struct fuse_file_info *fi) {
    (void)path;
    (void)mode;
    (void)fi;
    return 0;
}

static int null_chown(const char *path, uid_t uid, gid_t gid, struct fuse_file_info *fi) {
    (void)path;
    (void)uid;
    (void)gid;
    (void)fi;
    return 0;
}

static int null_utimens(const char *path, const struct timespec tv[2], struct fuse_file_info *fi) {
    (void)path;
    (void)tv;
    (void)fi;
    return 0;
}
#else
static int null_chmod(const char *path, mode_t mode) {
    (void)path;
    (void)mode;
    return 0;
}

static int null_chown(const char *path, uid_t uid, gid_t gid) {
    (void)path;
    (void)uid;
    (void)gid;
    return 0;
}

static int null_utimens(const char *path, const struct timespec tv[2]) {
    (void)path;
    (void)tv;
    return 0;
}
#endif

static int null_statfs(const char *path, struct statvfs *st) {
    (void)path;
    memset(st, 0, sizeof(*st));
    st->f_bsize = 4096;
    st->f_frsize = 4096;
    st->f_blocks = 1024 * 1024;
    st->f_bfree = 1024 * 1024;
    st->f_bavail = 1024 * 1024;
    st->f_files = 1024 * 1024;
    st->f_ffree = 1024 * 1024;
    st->f_namemax = 255;
    return 0;
}

static int null_flush(const char *path, struct fuse_file_info *fi) {
    (void)path;
    (void)fi;
    return 0;
}

static int null_fsync(const char *path, int isdatasync, struct fuse_file_info *fi) {
    (void)path;
    (void)isdatasync;
    (void)fi;
    return 0;
}

static int null_release(const char *path, struct fuse_file_info *fi) {
    (void)path;
    (void)fi;
    return 0;
}

#if FUSE_USE_VERSION >= 30
static void *null_init(struct fuse_conn_info *conn, struct fuse_config *cfg) {
    (void)cfg;
    if (conn) {
        conn->max_write = 131072;
    }
    return NULL;
}
#else
static void *null_init(struct fuse_conn_info *conn) {
    if (conn) {
        conn->max_write = 131072;
    }
    return NULL;
}
#endif

static const struct fuse_operations null_ops = {
    .init = null_init,
    .getattr = null_getattr,
    .readdir = null_readdir,
    .mkdir = null_mkdir,
    .rmdir = null_rmdir,
    .create = null_create,
    .open = null_open,
    .read = null_read,
    .write = null_write,
    .truncate = null_truncate,
    .unlink = null_unlink,
    .rename = null_rename,
    .chmod = null_chmod,
    .chown = null_chown,
    .utimens = null_utimens,
    .statfs = null_statfs,
    .flush = null_flush,
    .fsync = null_fsync,
    .release = null_release,
};

int main(int argc, char *argv[]) {
    return fuse_main(argc, argv, &null_ops, NULL);
}
