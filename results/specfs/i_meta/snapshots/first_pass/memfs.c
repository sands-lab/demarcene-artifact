/*
 * memfs: concurrent in-memory POSIX filesystem over FUSE 3.
 *
 * Locking:
 *   - tree_lock (rwlock, writer-preferring) protects the namespace: directory
 *     hash tables, dir parent pointers, and the existence of inodes reachable
 *     from the tree. Namespace mutations take it exclusively; path lookups take
 *     it shared.
 *   - Each inode has a mutex protecting its attributes and file data. Any
 *     attribute modification takes the inode mutex. Operations through an open
 *     file handle (read/write/fgetattr/ftruncate/...) use only the inode mutex;
 *     the inode is pinned by its open count.
 *   - An inode is freed when nlink == 0 and opens == 0; both counters are
 *     changed under the inode mutex so exactly one thread observes the
 *     transition to (0,0).
 */
#define FUSE_USE_VERSION 31
#define _GNU_SOURCE

#include <fuse.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>

#ifndef RENAME_NOREPLACE
#define RENAME_NOREPLACE (1 << 0)
#endif
#ifndef RENAME_EXCHANGE
#define RENAME_EXCHANGE (1 << 1)
#endif

#define BLKSZ 4096

struct dent;

typedef struct inode {
    pthread_mutex_t lk;
    uint64_t ino;
    mode_t type;            /* S_IFMT bits, immutable */
    mode_t mode;
    nlink_t nlink;
    uid_t uid;
    gid_t gid;
    dev_t rdev;
    struct timespec atime, mtime, ctime;
    off_t size;
    size_t cap;
    char *data;             /* file contents or symlink target */
    /* directories */
    struct dent **buckets;
    size_t nbuckets, nents;
    struct inode *parent;
    /* open file handles */
    uint32_t opens;
} inode;

typedef struct dent {
    struct dent *next;
    inode *node;
    uint32_t hash;
    uint32_t len;
    char name[];
} dent;

static pthread_rwlock_t tree_lock;
static inode *root;
static uint64_t next_ino = 1;
static uint64_t mem_used;       /* bytes of file data + metadata accounted */
static uint64_t mem_cap;
static uint64_t inode_count;
static uint64_t inode_cap;

#define INODE_COST (sizeof(inode) + 64)

/* ---------- helpers ---------- */

static inline void now(struct timespec *ts) { clock_gettime(CLOCK_REALTIME, ts); }

static int mem_reserve(uint64_t n)
{
    uint64_t cur = __atomic_load_n(&mem_used, __ATOMIC_RELAXED);
    for (;;) {
        if (cur + n > mem_cap || cur + n < cur)
            return -ENOSPC;
        if (__atomic_compare_exchange_n(&mem_used, &cur, cur + n, true,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED))
            return 0;
    }
}

static inline void mem_release(uint64_t n)
{
    __atomic_fetch_sub(&mem_used, n, __ATOMIC_RELAXED);
}

static inline uint32_t hash_name(const char *s, size_t len)
{
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; i++) {
        h ^= (unsigned char)s[i];
        h *= 16777619u;
    }
    return h;
}

static inode *inode_new(mode_t mode)
{
    if (__atomic_add_fetch(&inode_count, 1, __ATOMIC_RELAXED) > inode_cap) {
        __atomic_sub_fetch(&inode_count, 1, __ATOMIC_RELAXED);
        return NULL;
    }
    if (mem_reserve(INODE_COST)) {
        __atomic_sub_fetch(&inode_count, 1, __ATOMIC_RELAXED);
        return NULL;
    }
    inode *n = calloc(1, sizeof(*n));
    if (!n) {
        mem_release(INODE_COST);
        __atomic_sub_fetch(&inode_count, 1, __ATOMIC_RELAXED);
        return NULL;
    }
    pthread_mutex_init(&n->lk, NULL);
    n->ino = __atomic_fetch_add(&next_ino, 1, __ATOMIC_RELAXED);
    n->type = mode & S_IFMT;
    n->mode = mode;
    n->nlink = 1;
    struct fuse_context *ctx = root ? fuse_get_context() : NULL;
    if (ctx) {
        n->uid = ctx->uid;
        n->gid = ctx->gid;
    }
    now(&n->atime);
    n->mtime = n->ctime = n->atime;
    return n;
}

static void inode_free(inode *n)
{
    mem_release(n->cap + INODE_COST);
    free(n->data);
    free(n->buckets);
    pthread_mutex_destroy(&n->lk);
    free(n);
    __atomic_sub_fetch(&inode_count, 1, __ATOMIC_RELAXED);
}

/* ---------- directory hash table (caller holds tree_lock) ---------- */

static dent **dir_slot(inode *d, const char *name, size_t len, uint32_t h)
{
    if (!d->nbuckets)
        return NULL;
    dent **pp = &d->buckets[h & (d->nbuckets - 1)];
    for (; *pp; pp = &(*pp)->next)
        if ((*pp)->hash == h && (*pp)->len == len && memcmp((*pp)->name, name, len) == 0)
            return pp;
    return NULL;
}

static dent *dir_lookup(inode *d, const char *name, size_t len)
{
    dent **pp = dir_slot(d, name, len, hash_name(name, len));
    return pp ? *pp : NULL;
}

static int dir_grow(inode *d)
{
    size_t nb = d->nbuckets ? d->nbuckets * 2 : 8;
    dent **b = calloc(nb, sizeof(*b));
    if (!b)
        return -ENOMEM;
    for (size_t i = 0; i < d->nbuckets; i++) {
        dent *e = d->buckets[i];
        while (e) {
            dent *nx = e->next;
            e->next = b[e->hash & (nb - 1)];
            b[e->hash & (nb - 1)] = e;
            e = nx;
        }
    }
    free(d->buckets);
    d->buckets = b;
    d->nbuckets = nb;
    return 0;
}

static int dir_insert(inode *d, const char *name, size_t len, inode *n)
{
    if (d->nents >= d->nbuckets) {
        int r = dir_grow(d);
        if (r && !d->nbuckets)
            return r;
    }
    dent *e = malloc(sizeof(*e) + len + 1);
    if (!e)
        return -ENOMEM;
    e->node = n;
    e->hash = hash_name(name, len);
    e->len = len;
    memcpy(e->name, name, len);
    e->name[len] = 0;
    dent **b = &d->buckets[e->hash & (d->nbuckets - 1)];
    e->next = *b;
    *b = e;
    d->nents++;
    return 0;
}

static void dir_remove(inode *d, const char *name, size_t len)
{
    dent **pp = dir_slot(d, name, len, hash_name(name, len));
    if (!pp)
        return;
    dent *e = *pp;
    *pp = e->next;
    free(e);
    d->nents--;
}

/* ---------- path resolution (caller holds tree_lock) ---------- */

/*
 * Resolve path. On success: *pdir = parent directory of final component
 * (NULL for root), *pname/*plen = final component, *pnode = target or NULL
 * if the final component does not exist.
 */
static int walk(const char *path, inode **pdir, const char **pname, size_t *plen,
                inode **pnode)
{
    if (!path)
        return -ENOENT;
    if (strnlen(path, PATH_MAX) >= PATH_MAX)
        return -ENAMETOOLONG;
    inode *cur = root;
    const char *p = path;
    while (*p == '/')
        p++;
    if (!*p) {
        *pdir = NULL;
        *pname = NULL;
        *plen = 0;
        *pnode = root;
        return 0;
    }
    for (;;) {
        const char *s = p;
        while (*p && *p != '/')
            p++;
        size_t len = p - s;
        if (len > NAME_MAX)
            return -ENAMETOOLONG;
        const char *q = p;
        while (*q == '/')
            q++;
        if (cur->type != S_IFDIR)
            return -ENOTDIR;
        dent *d = dir_lookup(cur, s, len);
        if (!*q) {
            *pdir = cur;
            *pname = s;
            *plen = len;
            *pnode = d ? d->node : NULL;
            return 0;
        }
        if (!d)
            return -ENOENT;
        cur = d->node;
        p = q;
    }
}

static int get_node(const char *path, inode **out)
{
    inode *dir, *n;
    const char *name;
    size_t len;
    int r = walk(path, &dir, &name, &len, &n);
    if (r)
        return r;
    if (!n)
        return -ENOENT;
    *out = n;
    return 0;
}

/* ---------- attribute helpers ---------- */

static void fill_stat(inode *n, struct stat *st)
{
    memset(st, 0, sizeof(*st));
    st->st_ino = n->ino;
    st->st_mode = n->mode;
    st->st_nlink = n->nlink;
    st->st_uid = n->uid;
    st->st_gid = n->gid;
    st->st_rdev = n->rdev;
    st->st_size = n->type == S_IFDIR ? BLKSZ : n->size;
    st->st_blksize = BLKSZ;
    st->st_blocks = (n->type == S_IFDIR ? BLKSZ : (n->cap > (size_t)n->size ? n->cap : (size_t)n->size) + 511) / 512;
    if (n->type == S_IFLNK)
        st->st_blocks = 0;
    st->st_atim = n->atime;
    st->st_mtim = n->mtime;
    st->st_ctim = n->ctime;
}

/* dir must be protected by exclusive tree_lock */
static void touch_dir(inode *d)
{
    pthread_mutex_lock(&d->lk);
    now(&d->mtime);
    d->ctime = d->mtime;
    pthread_mutex_unlock(&d->lk);
}

static void add_nlink(inode *n, int delta)
{
    pthread_mutex_lock(&n->lk);
    n->nlink += delta;
    pthread_mutex_unlock(&n->lk);
}

/* Drop one link of a non-directory; frees it if last reference. */
static void drop_link(inode *n)
{
    pthread_mutex_lock(&n->lk);
    n->nlink--;
    now(&n->ctime);
    bool fr = n->nlink == 0 && n->opens == 0;
    pthread_mutex_unlock(&n->lk);
    if (fr)
        inode_free(n);
}

/*
 * Detach a directory removed from the tree (caller holds tree_lock
 * exclusively); frees it unless an open directory handle still pins it.
 */
static void drop_dir(inode *n)
{
    pthread_mutex_lock(&n->lk);
    n->nlink = 0;
    n->parent = NULL;
    now(&n->ctime);
    bool fr = n->opens == 0;
    pthread_mutex_unlock(&n->lk);
    if (fr)
        inode_free(n);
}

/* Resize file storage so that cap >= need. Caller holds n->lk. */
static int ensure_cap(inode *n, size_t need)
{
    if (need <= n->cap)
        return 0;
    size_t nc = n->cap ? n->cap * 2 : need;
    if (nc < need)
        nc = need;
    if (nc > 4096)
        nc = (nc + 4095) & ~(size_t)4095;
    if (mem_reserve(nc - n->cap)) {
        nc = need;
        if (mem_reserve(nc - n->cap))
            return -ENOSPC;
    }
    char *p = realloc(n->data, nc);
    if (!p) {
        mem_release(nc - n->cap);
        return -ENOMEM;
    }
    n->data = p;
    n->cap = nc;
    return 0;
}

/* Caller holds n->lk. */
static int set_size(inode *n, off_t size)
{
    if (size < 0)
        return -EINVAL;
    if (size > n->size) {
        int r = ensure_cap(n, size);
        if (r)
            return r;
        memset(n->data + n->size, 0, size - n->size);
    } else if (size == 0) {
        mem_release(n->cap);
        free(n->data);
        n->data = NULL;
        n->cap = 0;
    } else if (n->cap > 8192 && (size_t)size < n->cap / 2) {
        char *p = realloc(n->data, size);
        if (p) {
            mem_release(n->cap - size);
            n->data = p;
            n->cap = size;
        }
    }
    n->size = size;
    now(&n->mtime);
    n->ctime = n->mtime;
    return 0;
}

static inline inode *fh_node(struct fuse_file_info *fi)
{
    return fi ? (inode *)(uintptr_t)fi->fh : NULL;
}

/* ---------- operations ---------- */

static void *fs_init(struct fuse_conn_info *conn, struct fuse_config *cfg)
{
    cfg->use_ino = 1;
    cfg->hard_remove = 1;
    cfg->nullpath_ok = 1;
    if (conn->max_write < 131072)
        conn->max_write = 131072;
    return NULL;
}

static int fs_getattr(const char *path, struct stat *st, struct fuse_file_info *fi)
{
    inode *n = fh_node(fi);
    if (n) {
        pthread_mutex_lock(&n->lk);
        fill_stat(n, st);
        pthread_mutex_unlock(&n->lk);
        return 0;
    }
    pthread_rwlock_rdlock(&tree_lock);
    int r = get_node(path, &n);
    if (!r) {
        pthread_mutex_lock(&n->lk);
        fill_stat(n, st);
        pthread_mutex_unlock(&n->lk);
    }
    pthread_rwlock_unlock(&tree_lock);
    return r;
}

static int fs_access(const char *path, int mask)
{
    inode *n;
    pthread_rwlock_rdlock(&tree_lock);
    int r = get_node(path, &n);
    pthread_rwlock_unlock(&tree_lock);
    return r;
}

static int fs_readlink(const char *path, char *buf, size_t size)
{
    inode *n;
    if (size == 0)
        return -EINVAL;
    pthread_rwlock_rdlock(&tree_lock);
    int r = get_node(path, &n);
    if (!r) {
        if (n->type != S_IFLNK) {
            r = -EINVAL;
        } else {
            size_t l = n->size < (off_t)(size - 1) ? (size_t)n->size : size - 1;
            memcpy(buf, n->data, l);
            buf[l] = 0;
        }
    }
    pthread_rwlock_unlock(&tree_lock);
    return r;
}

/* Create a new node at path. Caller holds tree_lock exclusively. */
static int make_node(const char *path, mode_t mode, inode **out)
{
    inode *dir, *n;
    const char *name;
    size_t len;
    int r = walk(path, &dir, &name, &len, &n);
    if (r)
        return r;
    if (!dir || n)
        return -EEXIST;
    n = inode_new(mode);
    if (!n)
        return -ENOSPC;
    if ((r = dir_insert(dir, name, len, n))) {
        inode_free(n);
        return r;
    }
    if (n->type == S_IFDIR) {
        n->nlink = 2;
        n->parent = dir;
        add_nlink(dir, 1);
    }
    touch_dir(dir);
    *out = n;
    return 0;
}

static int fs_mknod(const char *path, mode_t mode, dev_t rdev)
{
    inode *n;
    mode_t t = mode & S_IFMT;
    if (t == 0)
        mode |= S_IFREG;
    else if (t == S_IFDIR || t == S_IFLNK)
        return -EINVAL;
    pthread_rwlock_wrlock(&tree_lock);
    int r = make_node(path, (mode & S_IFMT) | (mode & 07777), &n);
    if (!r)
        n->rdev = rdev;
    pthread_rwlock_unlock(&tree_lock);
    return r;
}

static int fs_mkdir(const char *path, mode_t mode)
{
    inode *n;
    pthread_rwlock_wrlock(&tree_lock);
    int r = make_node(path, S_IFDIR | (mode & 07777), &n);
    pthread_rwlock_unlock(&tree_lock);
    return r;
}

static int fs_symlink(const char *target, const char *path)
{
    size_t tl = strlen(target);
    if (tl >= PATH_MAX)
        return -ENAMETOOLONG;
    char *t = malloc(tl + 1);
    if (!t)
        return -ENOMEM;
    memcpy(t, target, tl + 1);
    inode *n;
    pthread_rwlock_wrlock(&tree_lock);
    int r = make_node(path, S_IFLNK | 0777, &n);
    if (!r) {
        n->data = t;
        n->size = tl;
    }
    pthread_rwlock_unlock(&tree_lock);
    if (r)
        free(t);
    return r;
}

static int fs_unlink(const char *path)
{
    inode *dir, *n;
    const char *name;
    size_t len;
    pthread_rwlock_wrlock(&tree_lock);
    int r = walk(path, &dir, &name, &len, &n);
    if (!r) {
        if (!n)
            r = -ENOENT;
        else if (n->type == S_IFDIR)
            r = -EISDIR;
    }
    if (!r) {
        dir_remove(dir, name, len);
        touch_dir(dir);
        drop_link(n);
    }
    pthread_rwlock_unlock(&tree_lock);
    return r;
}

static int fs_rmdir(const char *path)
{
    inode *dir, *n;
    const char *name;
    size_t len;
    pthread_rwlock_wrlock(&tree_lock);
    int r = walk(path, &dir, &name, &len, &n);
    if (!r) {
        if (!dir)
            r = -EBUSY;
        else if (!n)
            r = -ENOENT;
        else if (n->type != S_IFDIR)
            r = -ENOTDIR;
        else if (n->nents)
            r = -ENOTEMPTY;
        else if ((len == 1 && name[0] == '.') || (len == 2 && name[0] == '.' && name[1] == '.'))
            r = -EINVAL;
    }
    if (!r) {
        dir_remove(dir, name, len);
        add_nlink(dir, -1);
        touch_dir(dir);
        drop_dir(n);
    }
    pthread_rwlock_unlock(&tree_lock);
    return r;
}

static bool is_ancestor(inode *a, inode *d)
{
    for (; d; d = d->parent)
        if (d == a)
            return true;
    return false;
}

static void touch_ctime(inode *n)
{
    pthread_mutex_lock(&n->lk);
    now(&n->ctime);
    pthread_mutex_unlock(&n->lk);
}

static int do_rename(const char *from, const char *to, unsigned int flags)
{
    inode *sdir, *snode, *ddir, *dnode;
    const char *sname, *dname;
    size_t slen, dlen;
    int r;

    if (flags & ~(RENAME_NOREPLACE | RENAME_EXCHANGE))
        return -EINVAL;
    if ((flags & RENAME_NOREPLACE) && (flags & RENAME_EXCHANGE))
        return -EINVAL;
    if ((r = walk(from, &sdir, &sname, &slen, &snode)))
        return r;
    if (!snode)
        return -ENOENT;
    if ((r = walk(to, &ddir, &dname, &dlen, &dnode)))
        return r;
    if (!sdir || !ddir)
        return -EBUSY;
    if (snode == dnode)
        return (flags & RENAME_NOREPLACE) ? -EEXIST : 0;
    if (snode->type == S_IFDIR && is_ancestor(snode, ddir))
        return -EINVAL;

    if (flags & RENAME_EXCHANGE) {
        if (!dnode)
            return -ENOENT;
        if (dnode->type == S_IFDIR && is_ancestor(dnode, sdir))
            return -EINVAL;
        dent *se = dir_lookup(sdir, sname, slen);
        dent *de = dir_lookup(ddir, dname, dlen);
        se->node = dnode;
        de->node = snode;
        if (sdir != ddir) {
            if (snode->type == S_IFDIR) {
                snode->parent = ddir;
                add_nlink(sdir, -1);
                add_nlink(ddir, 1);
            }
            if (dnode->type == S_IFDIR) {
                dnode->parent = sdir;
                add_nlink(ddir, -1);
                add_nlink(sdir, 1);
            }
        }
        touch_ctime(snode);
        touch_ctime(dnode);
        touch_dir(sdir);
        if (ddir != sdir)
            touch_dir(ddir);
        return 0;
    }

    if (dnode) {
        if (flags & RENAME_NOREPLACE)
            return -EEXIST;
        if (snode->type == S_IFDIR) {
            if (dnode->type != S_IFDIR)
                return -ENOTDIR;
            if (dnode->nents)
                return -ENOTEMPTY;
        } else if (dnode->type == S_IFDIR) {
            return -EISDIR;
        }
        dent *de = dir_lookup(ddir, dname, dlen);
        de->node = snode;
        if (dnode->type == S_IFDIR) {
            add_nlink(ddir, -1);
            drop_dir(dnode);
        } else {
            drop_link(dnode);
        }
    } else {
        if ((r = dir_insert(ddir, dname, dlen, snode)))
            return r;
    }
    dir_remove(sdir, sname, slen);
    if (snode->type == S_IFDIR) {
        snode->parent = ddir;
        add_nlink(sdir, -1);
        add_nlink(ddir, 1);
    }
    touch_ctime(snode);
    touch_dir(sdir);
    if (ddir != sdir)
        touch_dir(ddir);
    return 0;
}

static int fs_rename(const char *from, const char *to, unsigned int flags)
{
    pthread_rwlock_wrlock(&tree_lock);
    int r = do_rename(from, to, flags);
    pthread_rwlock_unlock(&tree_lock);
    return r;
}

static int fs_link(const char *from, const char *to)
{
    inode *src, *dir, *n;
    const char *name;
    size_t len;
    pthread_rwlock_wrlock(&tree_lock);
    int r = get_node(from, &src);
    if (!r && src->type == S_IFDIR)
        r = -EPERM;
    if (!r)
        r = walk(to, &dir, &name, &len, &n);
    if (!r && (!dir || n))
        r = -EEXIST;
    if (!r)
        r = dir_insert(dir, name, len, src);
    if (!r) {
        pthread_mutex_lock(&src->lk);
        src->nlink++;
        now(&src->ctime);
        pthread_mutex_unlock(&src->lk);
        touch_dir(dir);
    }
    pthread_rwlock_unlock(&tree_lock);
    return r;
}

/*
 * Run fn on the inode identified by fi (if any) or path, with the inode
 * locked. Path lookups hold tree_lock shared for the duration.
 */
#define WITH_NODE(path, fi, BODY)                                   \
    do {                                                            \
        inode *n = fh_node(fi);                                     \
        int r = 0;                                                  \
        bool tl = false;                                            \
        if (!n) {                                                   \
            pthread_rwlock_rdlock(&tree_lock);                      \
            tl = true;                                              \
            r = get_node(path, &n);                                 \
        }                                                           \
        if (!r) {                                                   \
            pthread_mutex_lock(&n->lk);                             \
            BODY;                                                   \
            pthread_mutex_unlock(&n->lk);                           \
        }                                                           \
        if (tl)                                                     \
            pthread_rwlock_unlock(&tree_lock);                      \
        return r;                                                   \
    } while (0)

static int fs_chmod(const char *path, mode_t mode, struct fuse_file_info *fi)
{
    WITH_NODE(path, fi, {
        n->mode = n->type | (mode & 07777);
        now(&n->ctime);
    });
}

static int fs_chown(const char *path, uid_t uid, gid_t gid, struct fuse_file_info *fi)
{
    WITH_NODE(path, fi, {
        if (uid != (uid_t)-1)
            n->uid = uid;
        if (gid != (gid_t)-1)
            n->gid = gid;
        now(&n->ctime);
    });
}

static int fs_truncate(const char *path, off_t size, struct fuse_file_info *fi)
{
    WITH_NODE(path, fi, {
        if (n->type == S_IFDIR)
            r = -EISDIR;
        else if (n->type != S_IFREG)
            r = -EINVAL;
        else
            r = set_size(n, size);
    });
}

static int fs_utimens(const char *path, const struct timespec tv[2], struct fuse_file_info *fi)
{
    WITH_NODE(path, fi, {
        struct timespec t;
        now(&t);
        if (!tv) {
            n->atime = n->mtime = t;
        } else {
            if (tv[0].tv_nsec == UTIME_NOW)
                n->atime = t;
            else if (tv[0].tv_nsec != UTIME_OMIT)
                n->atime = tv[0];
            if (tv[1].tv_nsec == UTIME_NOW)
                n->mtime = t;
            else if (tv[1].tv_nsec != UTIME_OMIT)
                n->mtime = tv[1];
        }
        n->ctime = t;
    });
}

/* Caller holds n->lk. */
static int open_locked(inode *n, struct fuse_file_info *fi)
{
    int acc = fi->flags & O_ACCMODE;
    if (n->type == S_IFDIR && (acc != O_RDONLY || (fi->flags & O_TRUNC)))
        return -EISDIR;
    if ((fi->flags & O_TRUNC) && acc != O_RDONLY && n->type == S_IFREG && n->size) {
        int r = set_size(n, 0);
        if (r)
            return r;
    }
    n->opens++;
    fi->fh = (uintptr_t)n;
    return 0;
}

static int fs_open(const char *path, struct fuse_file_info *fi)
{
    inode *n;
    pthread_rwlock_rdlock(&tree_lock);
    int r = get_node(path, &n);
    if (!r) {
        pthread_mutex_lock(&n->lk);
        r = open_locked(n, fi);
        pthread_mutex_unlock(&n->lk);
    }
    pthread_rwlock_unlock(&tree_lock);
    return r;
}

static int fs_create(const char *path, mode_t mode, struct fuse_file_info *fi)
{
    inode *dir, *n;
    const char *name;
    size_t len;
    pthread_rwlock_wrlock(&tree_lock);
    int r = walk(path, &dir, &name, &len, &n);
    if (!r) {
        if (n) {
            if (fi->flags & O_EXCL) {
                r = -EEXIST;
            } else {
                pthread_mutex_lock(&n->lk);
                r = open_locked(n, fi);
                pthread_mutex_unlock(&n->lk);
            }
        } else if (!dir) {
            r = -EEXIST;
        } else {
            n = inode_new(S_IFREG | (mode & 07777));
            if (!n)
                r = -ENOSPC;
            else if ((r = dir_insert(dir, name, len, n)))
                inode_free(n);
            else {
                touch_dir(dir);
                n->opens = 1;
                fi->fh = (uintptr_t)n;
            }
        }
    }
    pthread_rwlock_unlock(&tree_lock);
    return r;
}

static int fs_read(const char *path, char *buf, size_t size, off_t off,
                   struct fuse_file_info *fi)
{
    inode *n = fh_node(fi);
    if (!n)
        return -EBADF;
    if (off < 0)
        return -EINVAL;
    pthread_mutex_lock(&n->lk);
    size_t got = 0;
    if (off < n->size) {
        got = n->size - off;
        if (got > size)
            got = size;
        memcpy(buf, n->data + off, got);
    }
    pthread_mutex_unlock(&n->lk);
    return got;
}

static int fs_write(const char *path, const char *buf, size_t size, off_t off,
                    struct fuse_file_info *fi)
{
    inode *n = fh_node(fi);
    if (!n)
        return -EBADF;
    if (off < 0)
        return -EINVAL;
    pthread_mutex_lock(&n->lk);
    if (fi->flags & O_APPEND)
        off = n->size;
    size_t end = (size_t)off + size;
    int r = ensure_cap(n, end);
    if (r) {
        pthread_mutex_unlock(&n->lk);
        return r;
    }
    if (off > n->size)
        memset(n->data + n->size, 0, off - n->size);
    memcpy(n->data + off, buf, size);
    if ((off_t)end > n->size)
        n->size = end;
    now(&n->mtime);
    n->ctime = n->mtime;
    pthread_mutex_unlock(&n->lk);
    return size;
}

static int fs_statfs(const char *path, struct statvfs *st)
{
    memset(st, 0, sizeof(*st));
    uint64_t used = __atomic_load_n(&mem_used, __ATOMIC_RELAXED);
    uint64_t ic = __atomic_load_n(&inode_count, __ATOMIC_RELAXED);
    st->f_bsize = BLKSZ;
    st->f_frsize = BLKSZ;
    st->f_blocks = mem_cap / BLKSZ;
    st->f_bfree = used >= mem_cap ? 0 : (mem_cap - used) / BLKSZ;
    st->f_bavail = st->f_bfree;
    st->f_files = inode_cap;
    st->f_ffree = ic >= inode_cap ? 0 : inode_cap - ic;
    st->f_favail = st->f_ffree;
    st->f_namemax = NAME_MAX;
    return 0;
}

static int fs_flush(const char *path, struct fuse_file_info *fi) { return 0; }

static int fs_fsync(const char *path, int datasync, struct fuse_file_info *fi) { return 0; }

static int fs_release(const char *path, struct fuse_file_info *fi)
{
    inode *n = fh_node(fi);
    if (!n)
        return 0;
    pthread_mutex_lock(&n->lk);
    n->opens--;
    bool fr = n->opens == 0 && n->nlink == 0;
    pthread_mutex_unlock(&n->lk);
    if (fr)
        inode_free(n);
    return 0;
}

/*
 * Directory handles hold a snapshot of the directory taken when reading
 * starts (offset 0), served with real offsets (index + 1) so paging never
 * depends on libfuse's own caching and the listing is a consistent view.
 */
typedef struct {
    uint64_t ino;
    mode_t type;
    uint32_t noff;
} sent;

typedef struct {
    inode *dir;             /* pinned via dir->opens (path may be NULL) */
    size_t n;
    sent *v;
    char *names;
    bool valid;
} dsnap;

static void snap_clear(dsnap *s)
{
    free(s->v);
    free(s->names);
    s->v = NULL;
    s->names = NULL;
    s->n = 0;
    s->valid = false;
}

static int fs_opendir(const char *path, struct fuse_file_info *fi)
{
    inode *n;
    dsnap *s = calloc(1, sizeof(*s));
    if (!s)
        return -ENOMEM;
    pthread_rwlock_rdlock(&tree_lock);
    int r = get_node(path, &n);
    if (!r && n->type != S_IFDIR)
        r = -ENOTDIR;
    if (!r) {
        pthread_mutex_lock(&n->lk);
        n->opens++;
        pthread_mutex_unlock(&n->lk);
    }
    pthread_rwlock_unlock(&tree_lock);
    if (r) {
        free(s);
        return r;
    }
    s->dir = n;
    fi->fh = (uintptr_t)s;
    return 0;
}

/* Caller holds tree_lock (shared). */
static int snap_build(dsnap *s, inode *d)
{
    size_t n = d->nents + 2, nbytes = sizeof(".") + sizeof("..");
    for (size_t i = 0; i < d->nbuckets; i++)
        for (dent *e = d->buckets[i]; e; e = e->next)
            nbytes += e->len + 1;
    sent *v = malloc(n * sizeof(*v));
    char *names = malloc(nbytes);
    if (!v || !names) {
        free(v);
        free(names);
        return -ENOMEM;
    }
    size_t k = 0, pos = 0;
    v[k++] = (sent){ d->ino, S_IFDIR, 0 };
    memcpy(names, ".", 2);
    pos = 2;
    v[k++] = (sent){ d->parent ? d->parent->ino : d->ino, S_IFDIR, (uint32_t)pos };
    memcpy(names + pos, "..", 3);
    pos += 3;
    for (size_t i = 0; i < d->nbuckets; i++) {
        for (dent *e = d->buckets[i]; e; e = e->next) {
            v[k++] = (sent){ e->node->ino, e->node->type, (uint32_t)pos };
            memcpy(names + pos, e->name, e->len + 1);
            pos += e->len + 1;
        }
    }
    s->v = v;
    s->names = names;
    s->n = k;
    s->valid = true;
    return 0;
}

static int fs_readdir(const char *path, void *buf, fuse_fill_dir_t filler, off_t off,
                      struct fuse_file_info *fi, enum fuse_readdir_flags flags)
{
    dsnap *s = (dsnap *)(uintptr_t)fi->fh;
    if (!s)
        return -EBADF;
    if (off < 0)
        return -EINVAL;
    if (off == 0 || !s->valid) {
        snap_clear(s);
        pthread_rwlock_rdlock(&tree_lock);
        int r = snap_build(s, s->dir);
        pthread_rwlock_unlock(&tree_lock);
        if (r)
            return r;
    }
    struct stat st;
    memset(&st, 0, sizeof(st));
    for (size_t i = off; i < s->n; i++) {
        st.st_ino = s->v[i].ino;
        st.st_mode = s->v[i].type;
        if (filler(buf, s->names + s->v[i].noff, &st, (off_t)(i + 1), 0))
            break;
    }
    return 0;
}

static int fs_releasedir(const char *path, struct fuse_file_info *fi)
{
    dsnap *s = (dsnap *)(uintptr_t)fi->fh;
    if (s) {
        inode *d = s->dir;
        snap_clear(s);
        free(s);
        pthread_mutex_lock(&d->lk);
        d->opens--;
        bool fr = d->opens == 0 && d->nlink == 0;
        pthread_mutex_unlock(&d->lk);
        if (fr)
            inode_free(d);
    }
    return 0;
}

static int fs_fsyncdir(const char *path, int datasync, struct fuse_file_info *fi) { return 0; }

static const struct fuse_operations ops = {
    .init = fs_init,
    .getattr = fs_getattr,
    .access = fs_access,
    .readlink = fs_readlink,
    .mknod = fs_mknod,
    .mkdir = fs_mkdir,
    .symlink = fs_symlink,
    .unlink = fs_unlink,
    .rmdir = fs_rmdir,
    .rename = fs_rename,
    .link = fs_link,
    .chmod = fs_chmod,
    .chown = fs_chown,
    .truncate = fs_truncate,
    .utimens = fs_utimens,
    .open = fs_open,
    .create = fs_create,
    .read = fs_read,
    .write = fs_write,
    .statfs = fs_statfs,
    .flush = fs_flush,
    .fsync = fs_fsync,
    .release = fs_release,
    .opendir = fs_opendir,
    .readdir = fs_readdir,
    .releasedir = fs_releasedir,
    .fsyncdir = fs_fsyncdir,
};

int main(int argc, char *argv[])
{
    pthread_rwlockattr_t a;
    pthread_rwlockattr_init(&a);
    pthread_rwlockattr_setkind_np(&a, PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP);
    pthread_rwlock_init(&tree_lock, &a);
    pthread_rwlockattr_destroy(&a);

    long pages = sysconf(_SC_PHYS_PAGES);
    long psz = sysconf(_SC_PAGESIZE);
    uint64_t phys = (pages > 0 && psz > 0) ? (uint64_t)pages * psz : (8ULL << 30);
    mem_cap = phys / 2;
    inode_cap = mem_cap / 1024;

    root = inode_new(S_IFDIR | 0755);
    if (!root) {
        fprintf(stderr, "memfs: cannot allocate root\n");
        return 1;
    }
    root->nlink = 2;
    root->uid = getuid();
    root->gid = getgid();

    return fuse_main(argc, argv, &ops, NULL);
}
