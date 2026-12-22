/*
 * In-memory POSIX filesystem over FUSE (libfuse3 high-level API).
 *
 * Locking:
 *   ns_lock (global rwlock) protects the namespace: directory contents,
 *   dir parent pointers, and reachability of nodes by path. Namespace
 *   mutations take it exclusively; lookups take it shared.
 *   Each node has its own rwlock protecting attributes, file data, nlink
 *   and open count. Lock order: ns_lock -> node lock (never two node locks).
 *
 * Lifetime: a node is freed when nlink == 0 and opens == 0. Both counters
 * are modified under the node lock, so exactly one thread observes the
 * transition to zero and frees it.
 */
#define FUSE_USE_VERSION 31
#include <fuse.h>
#include <errno.h>
#include <limits.h>
#include <pthread.h>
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
#define FH_APPEND 1ULL

struct node;

typedef struct dent {
    struct dent *next;
    struct node *node;
    uint32_t hash;
    uint32_t len;
    char name[];
} dent;

typedef struct node {
    pthread_rwlock_t lk;
    uint64_t ino;
    mode_t mode;
    nlink_t nlink;
    uid_t uid;
    gid_t gid;
    dev_t rdev;
    off_t size;
    struct timespec atime, mtime, ctime;
    int opens;
    union {
        struct { char *data; size_t cap; } f;
        struct { dent **b; uint32_t nb, cnt; struct node *parent; } d;
        struct { char *target; } l;
    } u;
} node;

static pthread_rwlock_t ns_lock = PTHREAD_RWLOCK_INITIALIZER;
static node *root;
static uint64_t next_ino = 1;
static uint64_t mem_used;      /* bytes of file data / symlink targets */
static uint64_t mem_limit;
static uint64_t inode_count;
static uint64_t inode_limit;

/* ---------- helpers ---------- */

static inline void now(struct timespec *ts) { clock_gettime(CLOCK_REALTIME, ts); }

static inline uint32_t hash_name(const char *s, size_t len)
{
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; i++) { h ^= (unsigned char)s[i]; h *= 16777619u; }
    return h;
}

static int mem_reserve(uint64_t n)
{
    uint64_t v = __atomic_add_fetch(&mem_used, n, __ATOMIC_RELAXED);
    if (v > mem_limit) {
        __atomic_sub_fetch(&mem_used, n, __ATOMIC_RELAXED);
        return -1;
    }
    return 0;
}
static inline void mem_release(uint64_t n) { __atomic_sub_fetch(&mem_used, n, __ATOMIC_RELAXED); }

static inline node *fh_node(struct fuse_file_info *fi) { return (node *)(uintptr_t)(fi->fh & ~FH_APPEND); }

static node *new_node(mode_t mode)
{
    if (__atomic_add_fetch(&inode_count, 1, __ATOMIC_RELAXED) > inode_limit) {
        __atomic_sub_fetch(&inode_count, 1, __ATOMIC_RELAXED);
        errno = ENOSPC;
        return NULL;
    }
    node *n = calloc(1, sizeof(*n));
    if (!n) { __atomic_sub_fetch(&inode_count, 1, __ATOMIC_RELAXED); errno = ENOMEM; return NULL; }
    if (S_ISDIR(mode)) {
        n->u.d.nb = 8;
        n->u.d.b = calloc(n->u.d.nb, sizeof(dent *));
        if (!n->u.d.b) {
            free(n);
            __atomic_sub_fetch(&inode_count, 1, __ATOMIC_RELAXED);
            errno = ENOMEM;
            return NULL;
        }
        n->nlink = 2;
    } else {
        n->nlink = 1;
    }
    pthread_rwlock_init(&n->lk, NULL);
    n->ino = __atomic_fetch_add(&next_ino, 1, __ATOMIC_RELAXED);
    n->mode = mode;
    /* No FUSE context exists yet when the root is created in main(). */
    struct fuse_context *c = root ? fuse_get_context() : NULL;
    if (c) { n->uid = c->uid; n->gid = c->gid; }
    now(&n->atime);
    n->mtime = n->ctime = n->atime;
    return n;
}

static void free_node(node *n)
{
    if (S_ISREG(n->mode)) {
        mem_release(n->u.f.cap);
        free(n->u.f.data);
    } else if (S_ISDIR(n->mode)) {
        for (uint32_t i = 0; i < n->u.d.nb; i++) {
            dent *e = n->u.d.b[i];
            while (e) { dent *nx = e->next; free(e); e = nx; }
        }
        free(n->u.d.b);
    } else if (S_ISLNK(n->mode)) {
        mem_release(n->size);
        free(n->u.l.target);
    }
    pthread_rwlock_destroy(&n->lk);
    free(n);
    __atomic_sub_fetch(&inode_count, 1, __ATOMIC_RELAXED);
}

/* Drop one link (dirs: drop all). Caller holds ns_lock exclusively. */
static void drop_link(node *n)
{
    pthread_rwlock_wrlock(&n->lk);
    if (S_ISDIR(n->mode)) {
        n->nlink = 0;
        n->u.d.parent = NULL;   /* parent may be freed while we stay open */
    }
    else if (n->nlink > 0) n->nlink--;
    now(&n->ctime);
    int dofree = n->nlink == 0 && n->opens == 0;
    pthread_rwlock_unlock(&n->lk);
    if (dofree) free_node(n);
}

/* Update dir mtime/ctime and adjust nlink. */
static void touch_dir(node *d, int nlink_delta)
{
    pthread_rwlock_wrlock(&d->lk);
    d->nlink += nlink_delta;
    now(&d->mtime);
    d->ctime = d->mtime;
    pthread_rwlock_unlock(&d->lk);
}

/* ---------- directory hash table (ns_lock protected) ---------- */

static dent **dir_findp(node *d, const char *name, size_t len, uint32_t h)
{
    dent **pp = &d->u.d.b[h & (d->u.d.nb - 1)];
    for (; *pp; pp = &(*pp)->next) {
        dent *e = *pp;
        if (e->hash == h && e->len == len && memcmp(e->name, name, len) == 0)
            return pp;
    }
    return NULL;
}

static dent *dir_find(node *d, const char *name, size_t len)
{
    dent **pp = dir_findp(d, name, len, hash_name(name, len));
    return pp ? *pp : NULL;
}

static dent *dent_new(const char *name, size_t len, node *n)
{
    dent *e = malloc(sizeof(*e) + len + 1);
    if (!e) return NULL;
    memcpy(e->name, name, len);
    e->name[len] = 0;
    e->len = len;
    e->hash = hash_name(name, len);
    e->node = n;
    e->next = NULL;
    return e;
}

/* Never fails: growth is best effort. */
static void dir_insert(node *d, dent *e)
{
    if (d->u.d.cnt >= d->u.d.nb && d->u.d.nb < (1u << 30)) {
        uint32_t nb = d->u.d.nb * 2;
        dent **b = calloc(nb, sizeof(dent *));
        if (b) {
            for (uint32_t i = 0; i < d->u.d.nb; i++) {
                dent *x = d->u.d.b[i];
                while (x) {
                    dent *nx = x->next;
                    x->next = b[x->hash & (nb - 1)];
                    b[x->hash & (nb - 1)] = x;
                    x = nx;
                }
            }
            free(d->u.d.b);
            d->u.d.b = b;
            d->u.d.nb = nb;
        }
    }
    dent **slot = &d->u.d.b[e->hash & (d->u.d.nb - 1)];
    e->next = *slot;
    *slot = e;
    d->u.d.cnt++;
}

static void dir_unlink_dent(node *d, dent **pp)
{
    dent *e = *pp;
    *pp = e->next;
    d->u.d.cnt--;
    free(e);
}

/* ---------- path resolution (caller holds ns_lock) ---------- */

static int resolve_len(const char *path, size_t plen, node **out)
{
    node *cur = root;
    const char *p = path, *end = path + plen;
    while (p < end) {
        while (p < end && *p == '/') p++;
        if (p >= end) break;
        const char *s = p;
        while (p < end && *p != '/') p++;
        size_t len = p - s;
        if (len > NAME_MAX) return -ENAMETOOLONG;
        if (!S_ISDIR(cur->mode)) return -ENOTDIR;
        if (len == 1 && s[0] == '.') continue;
        if (len == 2 && s[0] == '.' && s[1] == '.') {
            if (cur->u.d.parent) cur = cur->u.d.parent;
            continue;
        }
        dent *e = dir_find(cur, s, len);
        if (!e) return -ENOENT;
        cur = e->node;
    }
    *out = cur;
    return 0;
}

static int resolve(const char *path, node **out)
{
    if (!path) return -ENOENT;
    size_t plen = strlen(path);
    if (plen >= PATH_MAX) return -ENAMETOOLONG;
    return resolve_len(path, plen, out);
}

/* Split into parent dir + last component. *len == 0 means path is root. */
static int resolve_parent(const char *path, node **parent, const char **name, size_t *len)
{
    if (!path) return -ENOENT;
    size_t plen = strlen(path);
    if (plen >= PATH_MAX) return -ENAMETOOLONG;
    while (plen > 0 && path[plen - 1] == '/') plen--;
    size_t i = plen;
    while (i > 0 && path[i - 1] != '/') i--;
    *name = path + i;
    *len = plen - i;
    if (*len > NAME_MAX) return -ENAMETOOLONG;
    node *p;
    int r = resolve_len(path, i, &p);
    if (r) return r;
    if (!S_ISDIR(p->mode)) return -ENOTDIR;
    *parent = p;
    return 0;
}

static inline int is_dot(const char *name, size_t len)
{
    return (len == 1 && name[0] == '.') || (len == 2 && name[0] == '.' && name[1] == '.');
}

/* ---------- file data (caller holds node write lock) ---------- */

static int ensure_cap(node *n, size_t need)
{
    size_t cap = n->u.f.cap;
    if (need <= cap) return 0;
    size_t want;
    if (need < BLKSZ) want = (need + 63) & ~(size_t)63;
    else want = (need + BLKSZ - 1) & ~(size_t)(BLKSZ - 1);
    if (cap >= BLKSZ) {
        size_t grow = cap < ((size_t)64 << 20) ? cap * 2 : cap + ((size_t)64 << 20);
        if (grow > want) want = grow;
    }
    if (mem_reserve(want - cap)) {
        want = need;
        if (mem_reserve(want - cap)) return -ENOSPC;
    }
    char *d = realloc(n->u.f.data, want);
    if (!d) {
        mem_release(want - cap);
        return -ENOMEM;
    }
    n->u.f.data = d;
    n->u.f.cap = want;
    return 0;
}

static int set_size(node *n, off_t size)
{
    if (size < 0) return -EINVAL;
    if ((uint64_t)size > mem_limit) return -EFBIG;
    if (size > n->size) {
        int r = ensure_cap(n, size);
        if (r) return r;
        memset(n->u.f.data + n->size, 0, size - n->size);
    } else if (size < n->size) {
        if (size == 0) {
            free(n->u.f.data);
            n->u.f.data = NULL;
            mem_release(n->u.f.cap);
            n->u.f.cap = 0;
        } else if ((size_t)size < n->u.f.cap / 2) {
            char *d = realloc(n->u.f.data, size);
            if (d) {
                mem_release(n->u.f.cap - size);
                n->u.f.data = d;
                n->u.f.cap = size;
            }
        }
    }
    n->size = size;
    now(&n->mtime);
    n->ctime = n->mtime;
    return 0;
}

/* ---------- operations ---------- */

static void fill_stat(node *n, struct stat *st)
{
    memset(st, 0, sizeof(*st));
    st->st_ino = n->ino;
    st->st_mode = n->mode;
    st->st_nlink = n->nlink;
    st->st_uid = n->uid;
    st->st_gid = n->gid;
    st->st_rdev = n->rdev;
    st->st_size = n->size;
    st->st_blksize = BLKSZ;
    st->st_blocks = S_ISREG(n->mode) ? (n->u.f.cap + 511) / 512 : (S_ISDIR(n->mode) ? 8 : 0);
    st->st_atim = n->atime;
    st->st_mtim = n->mtime;
    st->st_ctim = n->ctime;
}

static void *fs_init(struct fuse_conn_info *conn, struct fuse_config *cfg)
{
    cfg->use_ino = 1;
    cfg->hard_remove = 1;   /* unlink-while-open must not create .fuse_hidden files */
    cfg->nullpath_ok = 1;
    return NULL;
}

static int fs_getattr(const char *path, struct stat *st, struct fuse_file_info *fi)
{
    node *n;
    if (fi && fi->fh) {
        n = fh_node(fi);
        pthread_rwlock_rdlock(&n->lk);
        fill_stat(n, st);
        pthread_rwlock_unlock(&n->lk);
        return 0;
    }
    pthread_rwlock_rdlock(&ns_lock);
    int r = resolve(path, &n);
    if (!r) {
        pthread_rwlock_rdlock(&n->lk);
        fill_stat(n, st);
        pthread_rwlock_unlock(&n->lk);
    }
    pthread_rwlock_unlock(&ns_lock);
    return r;
}

/* Get target node: from fh if given, else by path. Caller holds ns_lock shared. */
static int target(const char *path, struct fuse_file_info *fi, node **n)
{
    if (fi && fi->fh) { *n = fh_node(fi); return 0; }
    return resolve(path, n);
}

static int fs_mknod_common(const char *path, mode_t mode, dev_t rdev, const char *link,
                           struct fuse_file_info *fi)
{
    node *parent;
    const char *name;
    size_t len;
    size_t tlen = 0;
    if (link) {
        tlen = strlen(link);
        if (tlen >= PATH_MAX) return -ENAMETOOLONG;
    }
    pthread_rwlock_wrlock(&ns_lock);
    int r = resolve_parent(path, &parent, &name, &len);
    if (r) goto out;
    if (len == 0 || is_dot(name, len)) { r = -EEXIST; goto out; }
    dent *e = dir_find(parent, name, len);
    if (e) {
        node *n = e->node;
        if (!fi || (fi->flags & O_EXCL)) { r = -EEXIST; goto out; }
        /* create() on existing without O_EXCL: open it */
        if (S_ISDIR(n->mode)) { r = -EISDIR; goto out; }
        pthread_rwlock_wrlock(&n->lk);
        if ((fi->flags & O_TRUNC) && S_ISREG(n->mode) && (fi->flags & O_ACCMODE) != O_RDONLY)
            r = set_size(n, 0);
        if (!r) n->opens++;
        pthread_rwlock_unlock(&n->lk);
        if (!r) fi->fh = (uint64_t)(uintptr_t)n | ((fi->flags & O_APPEND) ? FH_APPEND : 0);
        goto out;
    }
    node *n = new_node(mode);
    if (!n) { r = -errno; goto out; }
    n->rdev = rdev;
    if (link) {
        if (mem_reserve(tlen + 1)) { free_node(n); r = -ENOSPC; goto out; }
        n->u.l.target = malloc(tlen + 1);
        if (!n->u.l.target) { mem_release(tlen + 1); free_node(n); r = -ENOMEM; goto out; }
        memcpy(n->u.l.target, link, tlen + 1);
        n->size = tlen;
        mem_release(1); /* free_node releases ->size bytes */
    }
    dent *ne = dent_new(name, len, n);
    if (!ne) { free_node(n); r = -ENOMEM; goto out; }
    if (S_ISDIR(mode)) n->u.d.parent = parent;
    if (fi) {
        n->opens = 1;
        fi->fh = (uint64_t)(uintptr_t)n | ((fi->flags & O_APPEND) ? FH_APPEND : 0);
    }
    dir_insert(parent, ne);
    touch_dir(parent, S_ISDIR(mode) ? 1 : 0);
out:
    pthread_rwlock_unlock(&ns_lock);
    return r;
}

static int fs_mknod(const char *path, mode_t mode, dev_t rdev)
{
    if ((mode & S_IFMT) == 0) mode |= S_IFREG;
    if (S_ISDIR(mode) || S_ISLNK(mode)) return -EINVAL;
    return fs_mknod_common(path, (mode & S_IFMT) | (mode & 07777), rdev, NULL, NULL);
}

static int fs_mkdir(const char *path, mode_t mode)
{
    return fs_mknod_common(path, S_IFDIR | (mode & 07777), 0, NULL, NULL);
}

static int fs_symlink(const char *tgt, const char *path)
{
    return fs_mknod_common(path, S_IFLNK | 0777, 0, tgt, NULL);
}

static int fs_create(const char *path, mode_t mode, struct fuse_file_info *fi)
{
    return fs_mknod_common(path, S_IFREG | (mode & 07777), 0, NULL, fi);
}

static int fs_unlink_common(const char *path, int want_dir)
{
    node *parent;
    const char *name;
    size_t len;
    pthread_rwlock_wrlock(&ns_lock);
    int r = resolve_parent(path, &parent, &name, &len);
    if (r) goto out;
    if (len == 0) { r = -EBUSY; goto out; }
    if (len == 1 && name[0] == '.') { r = -EINVAL; goto out; }
    if (len == 2 && name[0] == '.' && name[1] == '.') { r = want_dir ? -ENOTEMPTY : -EISDIR; goto out; }
    uint32_t h = hash_name(name, len);
    dent **pp = dir_findp(parent, name, len, h);
    if (!pp) { r = -ENOENT; goto out; }
    node *n = (*pp)->node;
    if (want_dir) {
        if (!S_ISDIR(n->mode)) { r = -ENOTDIR; goto out; }
        if (n->u.d.cnt) { r = -ENOTEMPTY; goto out; }
    } else if (S_ISDIR(n->mode)) {
        r = -EISDIR;
        goto out;
    }
    dir_unlink_dent(parent, pp);
    touch_dir(parent, want_dir ? -1 : 0);
    drop_link(n);
out:
    pthread_rwlock_unlock(&ns_lock);
    return r;
}

static int fs_unlink(const char *path) { return fs_unlink_common(path, 0); }
static int fs_rmdir(const char *path) { return fs_unlink_common(path, 1); }

static int fs_link(const char *oldpath, const char *newpath)
{
    node *n, *parent;
    const char *name;
    size_t len;
    pthread_rwlock_wrlock(&ns_lock);
    int r = resolve(oldpath, &n);
    if (r) goto out;
    r = resolve_parent(newpath, &parent, &name, &len);
    if (r) goto out;
    if (S_ISDIR(n->mode)) { r = -EPERM; goto out; }
    if (len == 0 || is_dot(name, len) || dir_find(parent, name, len)) { r = -EEXIST; goto out; }
    dent *e = dent_new(name, len, n);
    if (!e) { r = -ENOMEM; goto out; }
    dir_insert(parent, e);
    pthread_rwlock_wrlock(&n->lk);
    n->nlink++;
    now(&n->ctime);
    pthread_rwlock_unlock(&n->lk);
    touch_dir(parent, 0);
out:
    pthread_rwlock_unlock(&ns_lock);
    return r;
}

static void touch_ctime(node *n)
{
    pthread_rwlock_wrlock(&n->lk);
    now(&n->ctime);
    pthread_rwlock_unlock(&n->lk);
}

/* Is a an ancestor of (or equal to) d? */
static int is_ancestor(node *a, node *d)
{
    for (node *p = d; p; p = p->u.d.parent)
        if (p == a) return 1;
    return 0;
}

static int fs_rename(const char *src, const char *dst, unsigned int flags)
{
    node *sp, *dp;
    const char *sn, *dn;
    size_t sl, dl;
    if (flags & ~(RENAME_NOREPLACE | RENAME_EXCHANGE)) return -EINVAL;
    if ((flags & RENAME_NOREPLACE) && (flags & RENAME_EXCHANGE)) return -EINVAL;
    pthread_rwlock_wrlock(&ns_lock);
    int r = resolve_parent(src, &sp, &sn, &sl);
    if (r) goto out;
    r = resolve_parent(dst, &dp, &dn, &dl);
    if (r) goto out;
    if (sl == 0 || dl == 0) { r = -EBUSY; goto out; }
    if (is_dot(sn, sl) || is_dot(dn, dl)) { r = -EINVAL; goto out; }
    dent **spp = dir_findp(sp, sn, sl, hash_name(sn, sl));
    if (!spp) { r = -ENOENT; goto out; }
    node *sno = (*spp)->node;
    uint32_t dh = hash_name(dn, dl);
    dent **dpp = dir_findp(dp, dn, dl, dh);
    node *dno = dpp ? (*dpp)->node : NULL;

    if (flags & RENAME_EXCHANGE) {
        if (!dno) { r = -ENOENT; goto out; }
        if (sno == dno) goto out;
        if (S_ISDIR(sno->mode) && is_ancestor(sno, dp)) { r = -EINVAL; goto out; }
        if (S_ISDIR(dno->mode) && is_ancestor(dno, sp)) { r = -EINVAL; goto out; }
        (*spp)->node = dno;
        (*dpp)->node = sno;
        if (sp != dp) {
            int sd = S_ISDIR(sno->mode), dd = S_ISDIR(dno->mode);
            if (sd) sno->u.d.parent = dp;
            if (dd) dno->u.d.parent = sp;
            touch_dir(sp, dd - sd);
            touch_dir(dp, sd - dd);
        } else {
            touch_dir(sp, 0);
        }
        touch_ctime(sno);
        touch_ctime(dno);
        goto out;
    }

    if (dno) {
        if (sno == dno) goto out;   /* same file (incl. rename(p,p)) */
        if (flags & RENAME_NOREPLACE) { r = -EEXIST; goto out; }
    }
    int sdir = S_ISDIR(sno->mode);
    if (sdir && is_ancestor(sno, dp)) { r = -EINVAL; goto out; }
    if (dno) {
        if (sdir) {
            if (!S_ISDIR(dno->mode)) { r = -ENOTDIR; goto out; }
            if (dno->u.d.cnt) { r = -ENOTEMPTY; goto out; }
        } else if (S_ISDIR(dno->mode)) {
            r = -EISDIR;
            goto out;
        }
        /* Atomically repoint destination entry, then drop source entry. */
        (*dpp)->node = sno;
        /* spp may be invalidated only by inserts; none occurred. */
        dir_unlink_dent(sp, spp);
        int ddir = S_ISDIR(dno->mode);
        if (ddir) touch_dir(dp, -1);   /* replaced subdir gone */
        drop_link(dno);
    } else {
        dent *e = dent_new(dn, dl, sno);
        if (!e) { r = -ENOMEM; goto out; }
        dir_unlink_dent(sp, spp);
        dir_insert(dp, e);
    }
    if (sdir && sp != dp) {
        sno->u.d.parent = dp;
        touch_dir(sp, -1);
        touch_dir(dp, 1);
    } else {
        touch_dir(sp, 0);
        if (sp != dp) touch_dir(dp, 0);
    }
    touch_ctime(sno);
out:
    pthread_rwlock_unlock(&ns_lock);
    return r;
}

static int fs_readlink(const char *path, char *buf, size_t size)
{
    node *n;
    pthread_rwlock_rdlock(&ns_lock);
    int r = resolve(path, &n);
    if (!r) {
        if (!S_ISLNK(n->mode)) r = -EINVAL;
        else if (size > 0) {
            size_t l = n->size < (off_t)(size - 1) ? (size_t)n->size : size - 1;
            memcpy(buf, n->u.l.target, l);
            buf[l] = 0;
        }
    }
    pthread_rwlock_unlock(&ns_lock);
    return r;
}

static int fs_chmod(const char *path, mode_t mode, struct fuse_file_info *fi)
{
    node *n;
    pthread_rwlock_rdlock(&ns_lock);
    int r = target(path, fi, &n);
    if (!r) {
        pthread_rwlock_wrlock(&n->lk);
        n->mode = (n->mode & S_IFMT) | (mode & 07777);
        now(&n->ctime);
        pthread_rwlock_unlock(&n->lk);
    }
    pthread_rwlock_unlock(&ns_lock);
    return r;
}

static int fs_chown(const char *path, uid_t uid, gid_t gid, struct fuse_file_info *fi)
{
    node *n;
    pthread_rwlock_rdlock(&ns_lock);
    int r = target(path, fi, &n);
    if (!r) {
        pthread_rwlock_wrlock(&n->lk);
        if (uid != (uid_t)-1) n->uid = uid;
        if (gid != (gid_t)-1) n->gid = gid;
        now(&n->ctime);
        pthread_rwlock_unlock(&n->lk);
    }
    pthread_rwlock_unlock(&ns_lock);
    return r;
}

static int fs_truncate(const char *path, off_t size, struct fuse_file_info *fi)
{
    node *n;
    pthread_rwlock_rdlock(&ns_lock);
    int r = target(path, fi, &n);
    if (!r) {
        if (S_ISDIR(n->mode)) r = -EISDIR;
        else if (!S_ISREG(n->mode)) r = -EINVAL;
        else {
            pthread_rwlock_wrlock(&n->lk);
            r = set_size(n, size);
            pthread_rwlock_unlock(&n->lk);
        }
    }
    pthread_rwlock_unlock(&ns_lock);
    return r;
}

static int fs_utimens(const char *path, const struct timespec ts[2], struct fuse_file_info *fi)
{
    node *n;
    pthread_rwlock_rdlock(&ns_lock);
    int r = target(path, fi, &n);
    if (!r) {
        struct timespec t;
        now(&t);
        pthread_rwlock_wrlock(&n->lk);
        if (!ts) {
            n->atime = n->mtime = t;
        } else {
            if (ts[0].tv_nsec == UTIME_NOW) n->atime = t;
            else if (ts[0].tv_nsec != UTIME_OMIT) n->atime = ts[0];
            if (ts[1].tv_nsec == UTIME_NOW) n->mtime = t;
            else if (ts[1].tv_nsec != UTIME_OMIT) n->mtime = ts[1];
        }
        n->ctime = t;
        pthread_rwlock_unlock(&n->lk);
    }
    pthread_rwlock_unlock(&ns_lock);
    return r;
}

static int fs_open(const char *path, struct fuse_file_info *fi)
{
    node *n;
    pthread_rwlock_rdlock(&ns_lock);
    int r = resolve(path, &n);
    if (!r) {
        int acc = fi->flags & O_ACCMODE;
        if (S_ISDIR(n->mode) && (acc != O_RDONLY || (fi->flags & O_TRUNC))) {
            r = -EISDIR;
        } else {
            pthread_rwlock_wrlock(&n->lk);
            if ((fi->flags & O_TRUNC) && acc != O_RDONLY && S_ISREG(n->mode))
                r = set_size(n, 0);
            if (!r) n->opens++;
            pthread_rwlock_unlock(&n->lk);
            if (!r) fi->fh = (uint64_t)(uintptr_t)n | ((fi->flags & O_APPEND) ? FH_APPEND : 0);
        }
    }
    pthread_rwlock_unlock(&ns_lock);
    return r;
}

static int fs_read(const char *path, char *buf, size_t size, off_t off, struct fuse_file_info *fi)
{
    node *n = fh_node(fi);
    if (off < 0) return -EINVAL;
    if (S_ISDIR(n->mode)) return -EISDIR;
    pthread_rwlock_rdlock(&n->lk);
    int r = 0;
    if (off < n->size) {
        size_t avail = n->size - off;
        r = size < avail ? size : avail;
        memcpy(buf, n->u.f.data + off, r);
    }
    pthread_rwlock_unlock(&n->lk);
    return r;
}

static int fs_write(const char *path, const char *buf, size_t size, off_t off,
                    struct fuse_file_info *fi)
{
    node *n = fh_node(fi);
    if (S_ISDIR(n->mode)) return -EISDIR;
    if (off < 0) return -EINVAL;
    if (size > INT_MAX) size = INT_MAX & ~(size_t)(BLKSZ - 1);
    pthread_rwlock_wrlock(&n->lk);
    if (fi->fh & FH_APPEND) off = n->size;
    int r;
    if (size == 0) { r = 0; goto out; }
    if ((uint64_t)off + size > mem_limit) { r = -EFBIG; goto out; }
    size_t end = (size_t)off + size;
    r = ensure_cap(n, end);
    if (r) goto out;
    if (off > n->size) memset(n->u.f.data + n->size, 0, off - n->size);
    memcpy(n->u.f.data + off, buf, size);
    if ((off_t)end > n->size) n->size = end;
    now(&n->mtime);
    n->ctime = n->mtime;
    r = size;
out:
    pthread_rwlock_unlock(&n->lk);
    return r;
}

static int fs_statfs(const char *path, struct statvfs *s)
{
    memset(s, 0, sizeof(*s));
    uint64_t used = __atomic_load_n(&mem_used, __ATOMIC_RELAXED);
    uint64_t ic = __atomic_load_n(&inode_count, __ATOMIC_RELAXED);
    s->f_bsize = BLKSZ;
    s->f_frsize = BLKSZ;
    s->f_blocks = mem_limit / BLKSZ;
    s->f_bfree = s->f_bavail = used >= mem_limit ? 0 : (mem_limit - used) / BLKSZ;
    s->f_files = inode_limit;
    s->f_ffree = s->f_favail = ic >= inode_limit ? 0 : inode_limit - ic;
    s->f_namemax = NAME_MAX;
    return 0;
}

static int fs_flush(const char *path, struct fuse_file_info *fi) { return 0; }
static int fs_fsync(const char *path, int ds, struct fuse_file_info *fi) { return 0; }

static int fs_release(const char *path, struct fuse_file_info *fi)
{
    node *n = fh_node(fi);
    pthread_rwlock_wrlock(&n->lk);
    n->opens--;
    int dofree = n->opens == 0 && n->nlink == 0;
    pthread_rwlock_unlock(&n->lk);
    if (dofree) free_node(n);
    return 0;
}

static int fs_opendir(const char *path, struct fuse_file_info *fi)
{
    node *n;
    pthread_rwlock_rdlock(&ns_lock);
    int r = resolve(path, &n);
    if (!r) {
        if (!S_ISDIR(n->mode)) r = -ENOTDIR;
        else {
            pthread_rwlock_wrlock(&n->lk);
            n->opens++;
            pthread_rwlock_unlock(&n->lk);
            fi->fh = (uint64_t)(uintptr_t)n;
        }
    }
    pthread_rwlock_unlock(&ns_lock);
    return r;
}

static int fs_readdir(const char *path, void *buf, fuse_fill_dir_t filler, off_t off,
                      struct fuse_file_info *fi, enum fuse_readdir_flags flags)
{
    node *n;
    pthread_rwlock_rdlock(&ns_lock);
    int r = target(path, fi, &n);
    if (r) goto out;
    if (!S_ISDIR(n->mode)) { r = -ENOTDIR; goto out; }
    struct stat st;
    memset(&st, 0, sizeof(st));
    st.st_mode = S_IFDIR;
    st.st_ino = n->ino;
    if (filler(buf, ".", &st, 0, 0)) goto out;
    st.st_ino = n->u.d.parent ? n->u.d.parent->ino : n->ino;
    if (filler(buf, "..", &st, 0, 0)) goto out;
    for (uint32_t i = 0; i < n->u.d.nb; i++) {
        for (dent *e = n->u.d.b[i]; e; e = e->next) {
            st.st_ino = e->node->ino;
            st.st_mode = e->node->mode & S_IFMT;
            if (filler(buf, e->name, &st, 0, 0)) { r = -ENOMEM; goto out; }
        }
    }
out:
    pthread_rwlock_unlock(&ns_lock);
    return r;
}

static int fs_releasedir(const char *path, struct fuse_file_info *fi)
{
    return fs_release(path, fi);
}

static int fs_fsyncdir(const char *path, int ds, struct fuse_file_info *fi) { return 0; }

static const struct fuse_operations ops = {
    .init = fs_init,
    .getattr = fs_getattr,
    .readlink = fs_readlink,
    .mknod = fs_mknod,
    .mkdir = fs_mkdir,
    .unlink = fs_unlink,
    .rmdir = fs_rmdir,
    .symlink = fs_symlink,
    .rename = fs_rename,
    .link = fs_link,
    .chmod = fs_chmod,
    .chown = fs_chown,
    .truncate = fs_truncate,
    .open = fs_open,
    .read = fs_read,
    .write = fs_write,
    .statfs = fs_statfs,
    .flush = fs_flush,
    .release = fs_release,
    .fsync = fs_fsync,
    .opendir = fs_opendir,
    .readdir = fs_readdir,
    .releasedir = fs_releasedir,
    .fsyncdir = fs_fsyncdir,
    .create = fs_create,
    .utimens = fs_utimens,
};

int main(int argc, char *argv[])
{
    long pages = sysconf(_SC_PHYS_PAGES);
    long psz = sysconf(_SC_PAGESIZE);
    uint64_t phys = (pages > 0 && psz > 0) ? (uint64_t)pages * psz : (8ULL << 30);
    mem_limit = phys / 2;
    const char *env = getenv("FS_MEM_LIMIT_MB");
    if (env && atoll(env) > 0) mem_limit = (uint64_t)atoll(env) << 20;
    inode_limit = mem_limit / 256;
    if (inode_limit < (1u << 20)) inode_limit = 1u << 20;

    root = new_node(S_IFDIR | 0755);
    if (!root) return 1;
    root->uid = getuid();
    root->gid = getgid();
    root->u.d.parent = NULL;
    return fuse_main(argc, argv, &ops, NULL);
}
