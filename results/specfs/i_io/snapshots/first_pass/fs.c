/*
 * In-memory POSIX filesystem over FUSE (libfuse3, high-level API).
 *
 * Locking:
 *   g_ns    - namespace rwlock. Held (rd) for path lookups and metadata ops,
 *             (wr) for any directory-entry mutation. Directory contents and
 *             directory parent pointers are protected by g_ns alone.
 *   n->lock - per-inode rwlock protecting size, data blocks, times, mode,
 *             nlink and opencnt. Always acquired after g_ns, and never more
 *             than one inode lock is held at a time.
 *   read/write/release on an open handle take only the inode lock.
 *
 * Lifetime: an inode is freed when nlink == 0 and opencnt == 0; both are only
 * changed under the inode write lock so exactly one party observes the
 * transition to (0,0).
 */
#define FUSE_USE_VERSION 31
#include <fuse.h>
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>
#include <fcntl.h>

#ifndef RENAME_NOREPLACE
#define RENAME_NOREPLACE (1 << 0)
#endif
#ifndef RENAME_EXCHANGE
#define RENAME_EXCHANGE (1 << 1)
#endif

#define BLK_SHIFT 16
#define BLK ((size_t)1 << BLK_SHIFT)
#define MAX_FILE ((uint64_t)1 << 40)

typedef struct inode inode_t;

typedef struct dent {
    struct dent *next;
    inode_t *ino;
    uint32_t hash;
    uint32_t len;
    char name[];
} dent_t;

struct inode {
    pthread_rwlock_t lock;
    uint64_t ino;
    mode_t mode;
    nlink_t nlink;
    uid_t uid;
    gid_t gid;
    dev_t rdev;
    struct timespec atime, mtime, ctime;
    off_t size;
    int opencnt;
    /* regular file */
    char **blocks;
    size_t nblk_cap;
    size_t nblk_alloc;
    /* directory */
    dent_t **buckets;
    size_t nbuckets;
    size_t nentries;
    inode_t *parent;
    /* symlink */
    char *target;
};

typedef struct {
    inode_t *ino;
    int flags;
} handle_t;

static pthread_rwlock_t g_ns;
static inode_t *g_root;
static atomic_uint_fast64_t g_next_ino = 1;
static atomic_size_t g_used;      /* bytes in data blocks */
static atomic_size_t g_ninodes;
static size_t g_cap;              /* byte capacity */

#define H(fi) ((handle_t *)(uintptr_t)(fi)->fh)

static inline void now(struct timespec *ts) { clock_gettime(CLOCK_REALTIME, ts); }

/* ---------- block storage ---------- */

static char *alloc_block(int full, int *err)
{
    size_t u = atomic_fetch_add(&g_used, BLK);
    if (u + BLK > g_cap) {
        atomic_fetch_sub(&g_used, BLK);
        *err = -ENOSPC;
        return NULL;
    }
    char *b = full ? malloc(BLK) : calloc(1, BLK);
    if (!b) {
        atomic_fetch_sub(&g_used, BLK);
        *err = -ENOMEM;
    }
    return b;
}

static void free_block(char *b)
{
    free(b);
    atomic_fetch_sub(&g_used, BLK);
}

static int ensure_cap(inode_t *n, size_t nb)
{
    if (nb <= n->nblk_cap)
        return 0;
    size_t nc = n->nblk_cap ? n->nblk_cap * 2 : 16;
    while (nc < nb)
        nc *= 2;
    char **p = realloc(n->blocks, nc * sizeof(char *));
    if (!p)
        return -ENOMEM;
    memset(p + n->nblk_cap, 0, (nc - n->nblk_cap) * sizeof(char *));
    n->blocks = p;
    n->nblk_cap = nc;
    return 0;
}

/* Invariant: bytes of allocated blocks beyond n->size are zero. */
static void set_size(inode_t *n, off_t ns)
{
    if (ns < n->size) {
        size_t keep = ((size_t)ns + BLK - 1) >> BLK_SHIFT;
        for (size_t i = keep; i < n->nblk_cap; i++) {
            if (n->blocks[i]) {
                free_block(n->blocks[i]);
                n->blocks[i] = NULL;
                n->nblk_alloc--;
            }
        }
        size_t tail = (size_t)ns & (BLK - 1);
        if (tail && keep - 1 < n->nblk_cap && n->blocks[keep - 1])
            memset(n->blocks[keep - 1] + tail, 0, BLK - tail);
        if (keep == 0) {
            free(n->blocks);
            n->blocks = NULL;
            n->nblk_cap = 0;
        } else if (keep * 4 < n->nblk_cap && n->nblk_cap > 64) {
            char **p = realloc(n->blocks, keep * sizeof(char *));
            if (p) {
                n->blocks = p;
                n->nblk_cap = keep;
            }
        }
    }
    n->size = ns;
}

/* ---------- directories ---------- */

static uint32_t hash_name(const char *s, size_t len)
{
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; i++) {
        h ^= (unsigned char)s[i];
        h *= 16777619u;
    }
    return h;
}

static dent_t *dir_lookup(inode_t *d, const char *name, size_t len)
{
    if (!d->nbuckets)
        return NULL;
    uint32_t h = hash_name(name, len);
    for (dent_t *e = d->buckets[h & (d->nbuckets - 1)]; e; e = e->next)
        if (e->hash == h && e->len == len && memcmp(e->name, name, len) == 0)
            return e;
    return NULL;
}

static int dir_insert(inode_t *d, const char *name, size_t len, inode_t *child)
{
    if (d->nentries + 1 > d->nbuckets) {
        size_t nb = d->nbuckets ? d->nbuckets * 2 : 8;
        dent_t **b = calloc(nb, sizeof(dent_t *));
        if (!b)
            return -ENOMEM;
        for (size_t i = 0; i < d->nbuckets; i++) {
            dent_t *e = d->buckets[i];
            while (e) {
                dent_t *nx = e->next;
                e->next = b[e->hash & (nb - 1)];
                b[e->hash & (nb - 1)] = e;
                e = nx;
            }
        }
        free(d->buckets);
        d->buckets = b;
        d->nbuckets = nb;
    }
    dent_t *e = malloc(sizeof(dent_t) + len + 1);
    if (!e)
        return -ENOMEM;
    e->hash = hash_name(name, len);
    e->len = (uint32_t)len;
    memcpy(e->name, name, len);
    e->name[len] = 0;
    e->ino = child;
    dent_t **slot = &d->buckets[e->hash & (d->nbuckets - 1)];
    e->next = *slot;
    *slot = e;
    d->nentries++;
    return 0;
}

static void dir_remove(inode_t *d, const char *name, size_t len)
{
    if (!d->nbuckets)
        return;
    uint32_t h = hash_name(name, len);
    for (dent_t **pp = &d->buckets[h & (d->nbuckets - 1)]; *pp; pp = &(*pp)->next) {
        dent_t *e = *pp;
        if (e->hash == h && e->len == len && memcmp(e->name, name, len) == 0) {
            *pp = e->next;
            free(e);
            d->nentries--;
            return;
        }
    }
}

/* ---------- inodes ---------- */

static inode_t *inode_new(mode_t mode)
{
    inode_t *n = calloc(1, sizeof(*n));
    if (!n)
        return NULL;
    pthread_rwlock_init(&n->lock, NULL);
    n->ino = atomic_fetch_add(&g_next_ino, 1);
    n->mode = mode;
    n->nlink = S_ISDIR(mode) ? 2 : 1;
    struct fuse_context *c = fuse_get_context();
    if (c) {
        n->uid = c->uid;
        n->gid = c->gid;
    }
    now(&n->atime);
    n->mtime = n->ctime = n->atime;
    atomic_fetch_add(&g_ninodes, 1);
    return n;
}

static void inode_free(inode_t *n)
{
    for (size_t i = 0; i < n->nblk_cap; i++)
        if (n->blocks[i])
            free_block(n->blocks[i]);
    free(n->blocks);
    for (size_t i = 0; i < n->nbuckets; i++) {
        dent_t *e = n->buckets[i];
        while (e) {
            dent_t *nx = e->next;
            free(e);
            e = nx;
        }
    }
    free(n->buckets);
    free(n->target);
    pthread_rwlock_destroy(&n->lock);
    free(n);
    atomic_fetch_sub(&g_ninodes, 1);
}

/* Drop one link (caller holds g_ns wr). Frees if unreferenced. */
static void drop_link(inode_t *n, int all)
{
    pthread_rwlock_wrlock(&n->lock);
    if (all)
        n->nlink = 0;
    else if (n->nlink)
        n->nlink--;
    now(&n->ctime);
    int dead = n->nlink == 0 && n->opencnt == 0;
    pthread_rwlock_unlock(&n->lock);
    if (dead)
        inode_free(n);
}

static void touch_dir(inode_t *d)
{
    pthread_rwlock_wrlock(&d->lock);
    now(&d->mtime);
    d->ctime = d->mtime;
    pthread_rwlock_unlock(&d->lock);
}

static void adj_nlink(inode_t *d, int delta)
{
    pthread_rwlock_wrlock(&d->lock);
    d->nlink += delta;
    pthread_rwlock_unlock(&d->lock);
}

/* ---------- path resolution (caller holds g_ns) ---------- */

static int resolve_n(const char *path, size_t plen, inode_t **out)
{
    inode_t *cur = g_root;
    const char *p = path, *end = path + plen;
    while (p < end) {
        while (p < end && *p == '/')
            p++;
        if (p >= end)
            break;
        const char *e = p;
        while (e < end && *e != '/')
            e++;
        size_t len = (size_t)(e - p);
        if (len > NAME_MAX)
            return -ENAMETOOLONG;
        if (!S_ISDIR(cur->mode))
            return -ENOTDIR;
        if (len == 1 && p[0] == '.') {
        } else if (len == 2 && p[0] == '.' && p[1] == '.') {
            cur = cur->parent;
        } else {
            dent_t *d = dir_lookup(cur, p, len);
            if (!d)
                return -ENOENT;
            cur = d->ino;
        }
        p = e;
    }
    *out = cur;
    return 0;
}

static int resolve(const char *path, inode_t **out)
{
    if (!path)
        return -ENOENT;
    size_t plen = strlen(path);
    if (plen >= PATH_MAX)
        return -ENAMETOOLONG;
    return resolve_n(path, plen, out);
}

/* Resolve parent directory and final component. Returns -EBUSY for root. */
static int resolve_parent(const char *path, inode_t **parent, const char **name, size_t *nlen)
{
    if (!path)
        return -ENOENT;
    size_t plen = strlen(path);
    if (plen >= PATH_MAX)
        return -ENAMETOOLONG;
    while (plen > 0 && path[plen - 1] == '/')
        plen--;
    if (plen == 0)
        return -EBUSY;
    size_t s = plen;
    while (s > 0 && path[s - 1] != '/')
        s--;
    size_t len = plen - s;
    if (len > NAME_MAX)
        return -ENAMETOOLONG;
    if ((len == 1 && path[s] == '.') || (len == 2 && path[s] == '.' && path[s + 1] == '.'))
        return -EINVAL;
    inode_t *p;
    int r = resolve_n(path, s, &p);
    if (r)
        return r;
    if (!S_ISDIR(p->mode))
        return -ENOTDIR;
    *parent = p;
    *name = path + s;
    *nlen = len;
    return 0;
}

static void fill_stat(inode_t *n, struct stat *st)
{
    memset(st, 0, sizeof(*st));
    st->st_ino = n->ino;
    st->st_mode = n->mode;
    st->st_nlink = n->nlink;
    st->st_uid = n->uid;
    st->st_gid = n->gid;
    st->st_rdev = n->rdev;
    st->st_size = n->size;
    st->st_blksize = BLK;
    if (S_ISREG(n->mode))
        st->st_blocks = (blkcnt_t)(n->nblk_alloc * (BLK / 512));
    else if (S_ISLNK(n->mode) || S_ISDIR(n->mode))
        st->st_blocks = (n->size + 511) / 512;
    st->st_atim = n->atime;
    st->st_mtim = n->mtime;
    st->st_ctim = n->ctime;
}

/* Get inode for a metadata op; on success g_ns is rd-locked. */
static int meta_get(const char *path, struct fuse_file_info *fi, inode_t **out)
{
    pthread_rwlock_rdlock(&g_ns);
    if (fi && fi->fh) {
        *out = H(fi)->ino;
        return 0;
    }
    int r = resolve(path, out);
    if (r)
        pthread_rwlock_unlock(&g_ns);
    return r;
}

/* ---------- operations ---------- */

static void *mfs_init(struct fuse_conn_info *conn, struct fuse_config *cfg)
{
    cfg->use_ino = 1;
    cfg->hard_remove = 1;
    cfg->nullpath_ok = 1;
    return NULL;
}

static int mfs_getattr(const char *path, struct stat *st, struct fuse_file_info *fi)
{
    inode_t *n;
    int r = meta_get(path, fi, &n);
    if (r)
        return r;
    pthread_rwlock_rdlock(&n->lock);
    fill_stat(n, st);
    pthread_rwlock_unlock(&n->lock);
    pthread_rwlock_unlock(&g_ns);
    return 0;
}

static int mfs_access(const char *path, int mask)
{
    inode_t *n;
    int r = meta_get(path, NULL, &n);
    if (r)
        return r;
    pthread_rwlock_unlock(&g_ns);
    return 0;
}

static int mfs_readlink(const char *path, char *buf, size_t size)
{
    inode_t *n;
    int r = meta_get(path, NULL, &n);
    if (r)
        return r;
    if (!S_ISLNK(n->mode)) {
        r = -EINVAL;
    } else if (size > 0) {
        size_t l = (size_t)n->size;
        if (l >= size)
            l = size - 1;
        memcpy(buf, n->target, l);
        buf[l] = 0;
    }
    pthread_rwlock_unlock(&g_ns);
    return r;
}

/* Create a new node at path (g_ns wr held by caller). */
static int make_node(const char *path, mode_t mode, inode_t **out)
{
    inode_t *p;
    const char *name;
    size_t len;
    int r = resolve_parent(path, &p, &name, &len);
    if (r)
        return r == -EBUSY ? -EEXIST : r;
    if (dir_lookup(p, name, len))
        return -EEXIST;
    inode_t *n = inode_new(mode);
    if (!n)
        return -ENOMEM;
    if (S_ISDIR(mode))
        n->parent = p;
    r = dir_insert(p, name, len, n);
    if (r) {
        inode_free(n);
        return r;
    }
    if (S_ISDIR(mode))
        adj_nlink(p, 1);
    touch_dir(p);
    *out = n;
    return 0;
}

static int mfs_mknod(const char *path, mode_t mode, dev_t rdev)
{
    if (!S_ISREG(mode) && !S_ISFIFO(mode) && !S_ISSOCK(mode) && !S_ISCHR(mode) && !S_ISBLK(mode))
        return -EINVAL;
    inode_t *n;
    pthread_rwlock_wrlock(&g_ns);
    int r = make_node(path, (mode & S_IFMT) | (mode & 07777), &n);
    if (!r)
        n->rdev = rdev;
    pthread_rwlock_unlock(&g_ns);
    return r;
}

static int mfs_mkdir(const char *path, mode_t mode)
{
    inode_t *n;
    pthread_rwlock_wrlock(&g_ns);
    int r = make_node(path, S_IFDIR | (mode & 07777), &n);
    pthread_rwlock_unlock(&g_ns);
    return r;
}

static int mfs_symlink(const char *target, const char *path)
{
    size_t tl = strlen(target);
    if (tl >= PATH_MAX)
        return -ENAMETOOLONG;
    char *t = malloc(tl + 1);
    if (!t)
        return -ENOMEM;
    memcpy(t, target, tl + 1);
    inode_t *n;
    pthread_rwlock_wrlock(&g_ns);
    int r = make_node(path, S_IFLNK | 0777, &n);
    if (!r) {
        n->target = t;
        n->size = (off_t)tl;
    } else {
        free(t);
    }
    pthread_rwlock_unlock(&g_ns);
    return r;
}

static int mfs_unlink(const char *path)
{
    inode_t *p;
    const char *name;
    size_t len;
    pthread_rwlock_wrlock(&g_ns);
    int r = resolve_parent(path, &p, &name, &len);
    if (r) {
        if (r == -EBUSY)
            r = -EISDIR;
        goto out;
    }
    dent_t *d = dir_lookup(p, name, len);
    if (!d) {
        r = -ENOENT;
        goto out;
    }
    inode_t *n = d->ino;
    if (S_ISDIR(n->mode)) {
        r = -EISDIR;
        goto out;
    }
    dir_remove(p, name, len);
    touch_dir(p);
    drop_link(n, 0);
out:
    pthread_rwlock_unlock(&g_ns);
    return r;
}

static int mfs_rmdir(const char *path)
{
    inode_t *p;
    const char *name;
    size_t len;
    pthread_rwlock_wrlock(&g_ns);
    int r = resolve_parent(path, &p, &name, &len);
    if (r)
        goto out;
    dent_t *d = dir_lookup(p, name, len);
    if (!d) {
        r = -ENOENT;
        goto out;
    }
    inode_t *n = d->ino;
    if (!S_ISDIR(n->mode)) {
        r = -ENOTDIR;
        goto out;
    }
    if (n->nentries) {
        r = -ENOTEMPTY;
        goto out;
    }
    dir_remove(p, name, len);
    adj_nlink(p, -1);
    touch_dir(p);
    drop_link(n, 1);
out:
    pthread_rwlock_unlock(&g_ns);
    return r;
}

static int is_ancestor(inode_t *a, inode_t *x)
{
    for (;;) {
        if (x == a)
            return 1;
        if (x == g_root)
            return 0;
        x = x->parent;
    }
}

static int mfs_rename(const char *from, const char *to, unsigned int flags)
{
    if (flags & ~(unsigned)(RENAME_NOREPLACE | RENAME_EXCHANGE))
        return -EINVAL;
    if ((flags & RENAME_NOREPLACE) && (flags & RENAME_EXCHANGE))
        return -EINVAL;
    inode_t *sp, *dp;
    const char *sn, *dn;
    size_t sl, dl;
    pthread_rwlock_wrlock(&g_ns);
    int r = resolve_parent(from, &sp, &sn, &sl);
    if (r)
        goto out;
    r = resolve_parent(to, &dp, &dn, &dl);
    if (r)
        goto out;
    dent_t *sd = dir_lookup(sp, sn, sl);
    if (!sd) {
        r = -ENOENT;
        goto out;
    }
    inode_t *s = sd->ino;
    dent_t *dd = dir_lookup(dp, dn, dl);
    inode_t *d = dd ? dd->ino : NULL;
    int sdir = S_ISDIR(s->mode);

    if (flags & RENAME_EXCHANGE) {
        if (!d) {
            r = -ENOENT;
            goto out;
        }
        if (s == d)
            goto out;
        int ddir = S_ISDIR(d->mode);
        if ((sdir && is_ancestor(s, dp)) || (ddir && is_ancestor(d, sp))) {
            r = -EINVAL;
            goto out;
        }
        sd->ino = d;
        dd->ino = s;
        if (sp != dp) {
            if (sdir) {
                s->parent = dp;
                adj_nlink(sp, -1);
                adj_nlink(dp, 1);
            }
            if (ddir) {
                d->parent = sp;
                adj_nlink(dp, -1);
                adj_nlink(sp, 1);
            }
        }
        touch_dir(sp);
        if (dp != sp)
            touch_dir(dp);
        pthread_rwlock_wrlock(&s->lock);
        now(&s->ctime);
        pthread_rwlock_unlock(&s->lock);
        pthread_rwlock_wrlock(&d->lock);
        now(&d->ctime);
        pthread_rwlock_unlock(&d->lock);
        goto out;
    }

    if (s == d)
        goto out;
    if (d && (flags & RENAME_NOREPLACE)) {
        r = -EEXIST;
        goto out;
    }
    if (sdir && is_ancestor(s, dp)) {
        r = -EINVAL;
        goto out;
    }
    if (d) {
        int ddir = S_ISDIR(d->mode);
        if (sdir && !ddir) {
            r = -ENOTDIR;
            goto out;
        }
        if (!sdir && ddir) {
            r = -EISDIR;
            goto out;
        }
        if (ddir && d->nentries) {
            r = -ENOTEMPTY;
            goto out;
        }
        if (d == g_root) {
            r = -EBUSY;
            goto out;
        }
        dd->ino = s;
        dir_remove(sp, sn, sl);
        if (ddir) {
            adj_nlink(dp, -1);
            drop_link(d, 1);
        } else {
            drop_link(d, 0);
        }
    } else {
        r = dir_insert(dp, dn, dl, s);
        if (r)
            goto out;
        dir_remove(sp, sn, sl);
    }
    if (sdir && sp != dp) {
        s->parent = dp;
        adj_nlink(sp, -1);
        adj_nlink(dp, 1);
    }
    touch_dir(sp);
    if (dp != sp)
        touch_dir(dp);
    pthread_rwlock_wrlock(&s->lock);
    now(&s->ctime);
    pthread_rwlock_unlock(&s->lock);
out:
    pthread_rwlock_unlock(&g_ns);
    return r;
}

static int mfs_link(const char *from, const char *to)
{
    inode_t *n, *p;
    const char *name;
    size_t len;
    pthread_rwlock_wrlock(&g_ns);
    int r = resolve(from, &n);
    if (r)
        goto out;
    if (S_ISDIR(n->mode)) {
        r = -EPERM;
        goto out;
    }
    r = resolve_parent(to, &p, &name, &len);
    if (r) {
        if (r == -EBUSY)
            r = -EEXIST;
        goto out;
    }
    if (dir_lookup(p, name, len)) {
        r = -EEXIST;
        goto out;
    }
    r = dir_insert(p, name, len, n);
    if (r)
        goto out;
    pthread_rwlock_wrlock(&n->lock);
    n->nlink++;
    now(&n->ctime);
    pthread_rwlock_unlock(&n->lock);
    touch_dir(p);
out:
    pthread_rwlock_unlock(&g_ns);
    return r;
}

static int mfs_chmod(const char *path, mode_t mode, struct fuse_file_info *fi)
{
    inode_t *n;
    int r = meta_get(path, fi, &n);
    if (r)
        return r;
    pthread_rwlock_wrlock(&n->lock);
    n->mode = (n->mode & S_IFMT) | (mode & 07777);
    now(&n->ctime);
    pthread_rwlock_unlock(&n->lock);
    pthread_rwlock_unlock(&g_ns);
    return 0;
}

static int mfs_chown(const char *path, uid_t uid, gid_t gid, struct fuse_file_info *fi)
{
    inode_t *n;
    int r = meta_get(path, fi, &n);
    if (r)
        return r;
    pthread_rwlock_wrlock(&n->lock);
    if (uid != (uid_t)-1)
        n->uid = uid;
    if (gid != (gid_t)-1)
        n->gid = gid;
    now(&n->ctime);
    pthread_rwlock_unlock(&n->lock);
    pthread_rwlock_unlock(&g_ns);
    return 0;
}

static int mfs_truncate(const char *path, off_t size, struct fuse_file_info *fi)
{
    if (size < 0)
        return -EINVAL;
    if ((uint64_t)size > MAX_FILE)
        return -EFBIG;
    inode_t *n;
    int r = meta_get(path, fi, &n);
    if (r)
        return r;
    if (S_ISDIR(n->mode))
        r = -EISDIR;
    else if (!S_ISREG(n->mode))
        r = -EINVAL;
    else {
        pthread_rwlock_wrlock(&n->lock);
        set_size(n, size);
        now(&n->mtime);
        n->ctime = n->mtime;
        pthread_rwlock_unlock(&n->lock);
    }
    pthread_rwlock_unlock(&g_ns);
    return r;
}

static int mfs_utimens(const char *path, const struct timespec tv[2], struct fuse_file_info *fi)
{
    inode_t *n;
    int r = meta_get(path, fi, &n);
    if (r)
        return r;
    struct timespec t;
    now(&t);
    pthread_rwlock_wrlock(&n->lock);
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
    pthread_rwlock_unlock(&n->lock);
    pthread_rwlock_unlock(&g_ns);
    return 0;
}

/* Attach an open handle to n (g_ns held). */
static int attach(inode_t *n, struct fuse_file_info *fi)
{
    handle_t *h = malloc(sizeof(*h));
    if (!h)
        return -ENOMEM;
    h->ino = n;
    h->flags = fi->flags;
    pthread_rwlock_wrlock(&n->lock);
    n->opencnt++;
    if ((fi->flags & O_TRUNC) && (fi->flags & O_ACCMODE) != O_RDONLY && S_ISREG(n->mode) && n->size) {
        set_size(n, 0);
        now(&n->mtime);
        n->ctime = n->mtime;
    }
    pthread_rwlock_unlock(&n->lock);
    fi->fh = (uint64_t)(uintptr_t)h;
    return 0;
}

static int mfs_open(const char *path, struct fuse_file_info *fi)
{
    inode_t *n;
    pthread_rwlock_rdlock(&g_ns);
    int r = resolve(path, &n);
    if (!r) {
        if (S_ISDIR(n->mode) && (fi->flags & O_ACCMODE) != O_RDONLY)
            r = -EISDIR;
        else
            r = attach(n, fi);
    }
    pthread_rwlock_unlock(&g_ns);
    return r;
}

static int mfs_create(const char *path, mode_t mode, struct fuse_file_info *fi)
{
    inode_t *p, *n;
    const char *name;
    size_t len;
    pthread_rwlock_wrlock(&g_ns);
    int r = resolve_parent(path, &p, &name, &len);
    if (r) {
        if (r == -EBUSY)
            r = (fi->flags & O_EXCL) ? -EEXIST : -EISDIR;
        goto out;
    }
    dent_t *d = dir_lookup(p, name, len);
    if (d) {
        if (fi->flags & O_EXCL) {
            r = -EEXIST;
            goto out;
        }
        if (S_ISDIR(d->ino->mode)) {
            r = -EISDIR;
            goto out;
        }
        r = attach(d->ino, fi);
        goto out;
    }
    n = inode_new(S_IFREG | (mode & 07777));
    if (!n) {
        r = -ENOMEM;
        goto out;
    }
    r = dir_insert(p, name, len, n);
    if (r) {
        inode_free(n);
        goto out;
    }
    touch_dir(p);
    r = attach(n, fi);
    if (r) {
        dir_remove(p, name, len);
        inode_free(n);
    }
out:
    pthread_rwlock_unlock(&g_ns);
    return r;
}

static int mfs_read(const char *path, char *buf, size_t size, off_t off, struct fuse_file_info *fi)
{
    inode_t *n = H(fi)->ino;
    if (off < 0)
        return -EINVAL;
    pthread_rwlock_rdlock(&n->lock);
    if (S_ISDIR(n->mode)) {
        pthread_rwlock_unlock(&n->lock);
        return -EISDIR;
    }
    if (off >= n->size) {
        pthread_rwlock_unlock(&n->lock);
        return 0;
    }
    if ((off_t)size > n->size - off)
        size = (size_t)(n->size - off);
    size_t done = 0;
    while (done < size) {
        size_t pos = (size_t)off + done;
        size_t bi = pos >> BLK_SHIFT, bo = pos & (BLK - 1);
        size_t c = BLK - bo;
        if (c > size - done)
            c = size - done;
        char *b = bi < n->nblk_cap ? n->blocks[bi] : NULL;
        if (b)
            memcpy(buf + done, b + bo, c);
        else
            memset(buf + done, 0, c);
        done += c;
    }
    pthread_rwlock_unlock(&n->lock);
    return (int)done;
}

static int mfs_write(const char *path, const char *buf, size_t size, off_t off, struct fuse_file_info *fi)
{
    handle_t *h = H(fi);
    inode_t *n = h->ino;
    if (off < 0)
        return -EINVAL;
    pthread_rwlock_wrlock(&n->lock);
    if (h->flags & O_APPEND)
        off = n->size;
    if (size == 0) {
        pthread_rwlock_unlock(&n->lock);
        return 0;
    }
    if ((uint64_t)off + size > MAX_FILE) {
        pthread_rwlock_unlock(&n->lock);
        return -EFBIG;
    }
    int err = ensure_cap(n, (((size_t)off + size - 1) >> BLK_SHIFT) + 1);
    size_t done = 0;
    while (!err && done < size) {
        size_t pos = (size_t)off + done;
        size_t bi = pos >> BLK_SHIFT, bo = pos & (BLK - 1);
        size_t c = BLK - bo;
        if (c > size - done)
            c = size - done;
        char *b = n->blocks[bi];
        if (!b) {
            b = alloc_block(c == BLK, &err);
            if (!b)
                break;
            n->blocks[bi] = b;
            n->nblk_alloc++;
        }
        memcpy(b + bo, buf + done, c);
        done += c;
    }
    if (done) {
        if (off + (off_t)done > n->size)
            n->size = off + (off_t)done;
        now(&n->mtime);
        n->ctime = n->mtime;
    }
    pthread_rwlock_unlock(&n->lock);
    return done ? (int)done : err;
}

static int mfs_statfs(const char *path, struct statvfs *sv)
{
    memset(sv, 0, sizeof(*sv));
    size_t used = atomic_load(&g_used);
    size_t ni = atomic_load(&g_ninodes);
    sv->f_bsize = 4096;
    sv->f_frsize = 4096;
    sv->f_blocks = g_cap / 4096;
    sv->f_bfree = sv->f_bavail = used >= g_cap ? 0 : (g_cap - used) / 4096;
    sv->f_files = (fsfilcnt_t)1 << 32;
    sv->f_ffree = sv->f_favail = sv->f_files - ni;
    sv->f_namemax = NAME_MAX;
    return 0;
}

static int mfs_flush(const char *path, struct fuse_file_info *fi) { return 0; }

static int mfs_fsync(const char *path, int datasync, struct fuse_file_info *fi) { return 0; }

static int mfs_release(const char *path, struct fuse_file_info *fi)
{
    handle_t *h = H(fi);
    inode_t *n = h->ino;
    free(h);
    pthread_rwlock_wrlock(&n->lock);
    n->opencnt--;
    int dead = n->nlink == 0 && n->opencnt == 0;
    pthread_rwlock_unlock(&n->lock);
    if (dead)
        inode_free(n);
    return 0;
}

static int mfs_opendir(const char *path, struct fuse_file_info *fi)
{
    inode_t *n;
    pthread_rwlock_rdlock(&g_ns);
    int r = resolve(path, &n);
    if (!r) {
        if (!S_ISDIR(n->mode))
            r = -ENOTDIR;
        else
            r = attach(n, fi);
    }
    pthread_rwlock_unlock(&g_ns);
    return r;
}

static int mfs_readdir(const char *path, void *buf, fuse_fill_dir_t filler, off_t off,
                       struct fuse_file_info *fi, enum fuse_readdir_flags flags)
{
    inode_t *n;
    int r = meta_get(path, fi, &n);
    if (r)
        return r;
    if (!S_ISDIR(n->mode)) {
        pthread_rwlock_unlock(&g_ns);
        return -ENOTDIR;
    }
    struct stat st;
    memset(&st, 0, sizeof(st));
    st.st_ino = n->ino;
    st.st_mode = S_IFDIR;
    filler(buf, ".", &st, 0, 0);
    /* a removed directory's parent may already be freed */
    st.st_ino = (n->nlink && n->parent) ? n->parent->ino : n->ino;
    filler(buf, "..", &st, 0, 0);
    if (n->nlink) {
        for (size_t i = 0; i < n->nbuckets; i++) {
            for (dent_t *e = n->buckets[i]; e; e = e->next) {
                st.st_ino = e->ino->ino;
                st.st_mode = e->ino->mode & S_IFMT;
                if (filler(buf, e->name, &st, 0, 0)) {
                    r = -ENOMEM;
                    goto done;
                }
            }
        }
    }
done:
    pthread_rwlock_unlock(&g_ns);
    return r;
}

static int mfs_fallocate(const char *path, int mode, off_t off, off_t len, struct fuse_file_info *fi)
{
    if (mode & ~FALLOC_FL_KEEP_SIZE)
        return -EOPNOTSUPP;
    if (off < 0 || len <= 0)
        return -EINVAL;
    if ((uint64_t)off + (uint64_t)len > MAX_FILE)
        return -EFBIG;
    inode_t *n;
    int r = meta_get(path, fi, &n);
    if (r)
        return r;
    if (!S_ISREG(n->mode)) {
        r = S_ISDIR(n->mode) ? -EISDIR : -ENODEV;
    } else {
        pthread_rwlock_wrlock(&n->lock);
        if (!(mode & FALLOC_FL_KEEP_SIZE) && off + len > n->size) {
            set_size(n, off + len);
            now(&n->ctime);
        }
        pthread_rwlock_unlock(&n->lock);
    }
    pthread_rwlock_unlock(&g_ns);
    return r;
}

static const struct fuse_operations mfs_ops = {
    .init = mfs_init,
    .getattr = mfs_getattr,
    .access = mfs_access,
    .readlink = mfs_readlink,
    .mknod = mfs_mknod,
    .mkdir = mfs_mkdir,
    .symlink = mfs_symlink,
    .unlink = mfs_unlink,
    .rmdir = mfs_rmdir,
    .rename = mfs_rename,
    .link = mfs_link,
    .chmod = mfs_chmod,
    .chown = mfs_chown,
    .truncate = mfs_truncate,
    .utimens = mfs_utimens,
    .open = mfs_open,
    .create = mfs_create,
    .read = mfs_read,
    .write = mfs_write,
    .statfs = mfs_statfs,
    .flush = mfs_flush,
    .fsync = mfs_fsync,
    .release = mfs_release,
    .opendir = mfs_opendir,
    .readdir = mfs_readdir,
    .releasedir = mfs_release,
    .fsyncdir = mfs_fsync,
    .fallocate = mfs_fallocate,
};

int main(int argc, char *argv[])
{
    pthread_rwlockattr_t a;
    pthread_rwlockattr_init(&a);
    pthread_rwlockattr_setkind_np(&a, PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP);
    pthread_rwlock_init(&g_ns, &a);
    pthread_rwlockattr_destroy(&a);

    long pages = sysconf(_SC_PHYS_PAGES), psz = sysconf(_SC_PAGESIZE);
    if (pages > 0 && psz > 0)
        g_cap = (size_t)pages * (size_t)psz / 4 * 3;
    else
        g_cap = (size_t)4 << 30;

    g_root = inode_new(S_IFDIR | 0755);
    if (!g_root)
        return 1;
    g_root->parent = g_root;
    g_root->uid = getuid();
    g_root->gid = getgid();

    return fuse_main(argc, argv, &mfs_ops, NULL);
}
