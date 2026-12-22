/*
 * In-memory concurrent POSIX filesystem over FUSE 3.
 *
 * Locking:
 *   g_tree  (rwlock, writer-preferring) protects the namespace: directory
 *           contents, dentries, parent pointers.
 *   n->lock (rwlock per inode) protects inode attributes and file data.
 *   Order: g_tree -> n->lock. Data I/O through file handles takes only the
 *   inode lock. An inode is freed when nlink == 0 and opencnt == 0; that
 *   decision is always made while holding n->lock.
 */
#define FUSE_USE_VERSION 31

#include <fuse.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <malloc.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/sysinfo.h>
#include <time.h>
#include <unistd.h>

#ifndef RENAME_NOREPLACE
#define RENAME_NOREPLACE (1 << 0)
#endif
#ifndef RENAME_EXCHANGE
#define RENAME_EXCHANGE (1 << 1)
#endif

#define BLK_SHIFT  14
#define BLK        ((size_t)1 << BLK_SHIFT)
#define BLK_MASK   (BLK - 1)
#define LEAF_SHIFT 10
#define LEAF       ((size_t)1 << LEAF_SHIFT)
#define MAX_FILE   ((off_t)1 << 42)
#define INODE_COST 512

typedef struct dentry dentry;
typedef struct inode inode;

struct dentry {
    dentry *hnext;
    dentry *prev, *next;
    inode *ino;
    uint32_t hash;
    uint32_t len;
    char name[];
};

struct inode {
    pthread_rwlock_t lock;
    uint64_t ino;
    mode_t mode;
    nlink_t nlink;
    uid_t uid;
    gid_t gid;
    dev_t rdev;
    off_t size;
    struct timespec atime, mtime, ctime;
    int opencnt;

    /* regular file: two-level block map */
    char ***top;
    size_t ntop;
    size_t nblocks;

    /* symlink */
    char *target;

    /* directory */
    dentry **buckets;
    size_t nbuckets;
    size_t nentries;
    dentry *head, *tail;
    inode *parent;
};

typedef struct {
    inode *n;
    int flags;
} handle;

static pthread_rwlock_t g_tree;
static inode *g_root;
static uint64_t g_next_ino = 2;
static size_t g_used;
static size_t g_cap;
static uint64_t g_ninodes;

/* ---------- helpers ---------- */

static void now(struct timespec *ts) { clock_gettime(CLOCK_REALTIME, ts); }

static int mem_reserve(size_t sz)
{
    size_t cur = __atomic_load_n(&g_used, __ATOMIC_RELAXED);
    do {
        if (cur + sz > g_cap || cur + sz < cur)
            return 0;
    } while (!__atomic_compare_exchange_n(&g_used, &cur, cur + sz, 1,
                                          __ATOMIC_RELAXED, __ATOMIC_RELAXED));
    return 1;
}

static void mem_release(size_t sz) { __atomic_fetch_sub(&g_used, sz, __ATOMIC_RELAXED); }

static uint32_t hash_name(const char *s, size_t len)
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
    if (!mem_reserve(INODE_COST))
        return NULL;
    inode *n = calloc(1, sizeof(*n));
    if (!n) {
        mem_release(INODE_COST);
        return NULL;
    }
    pthread_rwlock_init(&n->lock, NULL);
    n->ino = __atomic_fetch_add(&g_next_ino, 1, __ATOMIC_RELAXED);
    n->mode = mode;
    struct fuse_context *ctx = fuse_get_context();
    if (ctx) {
        n->uid = ctx->uid;
        n->gid = ctx->gid;
    }
    now(&n->atime);
    n->mtime = n->ctime = n->atime;
    __atomic_fetch_add(&g_ninodes, 1, __ATOMIC_RELAXED);
    return n;
}

static void inode_free(inode *n)
{
    if (n->top) {
        for (size_t t = 0; t < n->ntop; t++) {
            char **leaf = n->top[t];
            if (!leaf)
                continue;
            for (size_t j = 0; j < LEAF; j++)
                free(leaf[j]);
            free(leaf);
        }
        free(n->top);
    }
    mem_release(n->nblocks * BLK);
    free(n->target);
    for (dentry *d = n->head, *nx; d; d = nx) {
        nx = d->next;
        free(d);
    }
    free(n->buckets);
    pthread_rwlock_destroy(&n->lock);
    free(n);
    mem_release(INODE_COST);
    __atomic_fetch_sub(&g_ninodes, 1, __ATOMIC_RELAXED);
}

/* Must be called with n->lock held for write; returns 1 if caller must free. */
static int inode_dead(inode *n) { return n->nlink == 0 && n->opencnt == 0; }

/* Returns 1 if the inode is now unreachable; the caller frees it after
 * dropping g_tree so large payloads are not released under the tree lock. */
static int drop_link(inode *n, int is_dir)
{
    int dead;
    pthread_rwlock_wrlock(&n->lock);
    if (is_dir)
        n->nlink = 0;
    else if (n->nlink > 0)
        n->nlink--;
    now(&n->ctime);
    dead = inode_dead(n);
    pthread_rwlock_unlock(&n->lock);
    return dead;
}

/* ---------- directories (protected by g_tree) ---------- */

static dentry *dir_lookup(inode *d, const char *name, size_t len)
{
    if (!d->nbuckets)
        return NULL;
    uint32_t h = hash_name(name, len);
    for (dentry *e = d->buckets[h & (d->nbuckets - 1)]; e; e = e->hnext)
        if (e->hash == h && e->len == len && memcmp(e->name, name, len) == 0)
            return e;
    return NULL;
}

static void dir_rehash(inode *d, size_t nb)
{
    dentry **b = calloc(nb, sizeof(*b));
    if (!b)
        return;
    for (dentry *e = d->head; e; e = e->next) {
        size_t i = e->hash & (nb - 1);
        e->hnext = b[i];
        b[i] = e;
    }
    free(d->buckets);
    d->buckets = b;
    d->nbuckets = nb;
}

static dentry *dentry_new(const char *name, size_t len, inode *n)
{
    dentry *e = malloc(sizeof(*e) + len + 1);
    if (!e)
        return NULL;
    memcpy(e->name, name, len);
    e->name[len] = 0;
    e->len = len;
    e->hash = hash_name(name, len);
    e->ino = n;
    e->hnext = e->prev = e->next = NULL;
    return e;
}

/* Returns 0 or -ENOMEM (only when the directory has no bucket table yet). */
static int dir_insert(inode *d, dentry *e)
{
    if (!d->nbuckets) {
        dir_rehash(d, 16);
        if (!d->nbuckets)
            return -ENOMEM;
    } else if (d->nentries >= d->nbuckets * 2) {
        dir_rehash(d, d->nbuckets * 4);
    }
    size_t i = e->hash & (d->nbuckets - 1);
    e->hnext = d->buckets[i];
    d->buckets[i] = e;
    e->next = NULL;
    e->prev = d->tail;
    if (d->tail)
        d->tail->next = e;
    else
        d->head = e;
    d->tail = e;
    d->nentries++;
    return 0;
}

static void dir_remove(inode *d, dentry *e)
{
    dentry **pp = &d->buckets[e->hash & (d->nbuckets - 1)];
    while (*pp != e)
        pp = &(*pp)->hnext;
    *pp = e->hnext;
    if (e->prev)
        e->prev->next = e->next;
    else
        d->head = e->next;
    if (e->next)
        e->next->prev = e->prev;
    else
        d->tail = e->prev;
    d->nentries--;
}

static void touch_dir(inode *d, int nlink_delta)
{
    pthread_rwlock_wrlock(&d->lock);
    now(&d->mtime);
    d->ctime = d->mtime;
    d->nlink += nlink_delta;
    pthread_rwlock_unlock(&d->lock);
}

static void touch_ctime(inode *n)
{
    pthread_rwlock_wrlock(&n->lock);
    now(&n->ctime);
    pthread_rwlock_unlock(&n->lock);
}

/* ---------- path resolution (caller holds g_tree) ---------- */

static int resolve_n(const char *path, size_t plen, inode **out)
{
    inode *cur = g_root;
    size_t i = 0;
    while (i < plen) {
        while (i < plen && path[i] == '/')
            i++;
        if (i >= plen)
            break;
        size_t s = i;
        while (i < plen && path[i] != '/')
            i++;
        size_t len = i - s;
        if (len > NAME_MAX)
            return -ENAMETOOLONG;
        if (!S_ISDIR(cur->mode))
            return -ENOTDIR;
        if (len == 1 && path[s] == '.')
            continue;
        if (len == 2 && path[s] == '.' && path[s + 1] == '.') {
            if (cur->parent)
                cur = cur->parent;
            continue;
        }
        dentry *e = dir_lookup(cur, path + s, len);
        if (!e)
            return -ENOENT;
        cur = e->ino;
    }
    *out = cur;
    return 0;
}

static int resolve(const char *path, inode **out)
{
    if (!path)
        return -ENOENT;
    size_t plen = strnlen(path, PATH_MAX + 1);
    if (plen >= PATH_MAX)
        return -ENAMETOOLONG;
    return resolve_n(path, plen, out);
}

/* Resolve parent directory and final component. *name/*len point into path.
 * Returns 0, or -errno. *len == 0 means path refers to root. */
static int resolve_parent(const char *path, inode **parent, const char **name, size_t *len)
{
    if (!path)
        return -ENOENT;
    size_t plen = strnlen(path, PATH_MAX + 1);
    if (plen >= PATH_MAX)
        return -ENAMETOOLONG;
    while (plen > 0 && path[plen - 1] == '/')
        plen--;
    size_t s = plen;
    while (s > 0 && path[s - 1] != '/')
        s--;
    *name = path + s;
    *len = plen - s;
    if (*len > NAME_MAX)
        return -ENAMETOOLONG;
    int r = resolve_n(path, s, parent);
    if (r)
        return r;
    if (!S_ISDIR((*parent)->mode))
        return -ENOTDIR;
    if ((*len == 1 && (*name)[0] == '.') ||
        (*len == 2 && (*name)[0] == '.' && (*name)[1] == '.'))
        return -EINVAL;
    return 0;
}

/* ---------- file data (caller holds n->lock) ---------- */

static char **block_slot(inode *n, size_t bi, int create)
{
    size_t t = bi >> LEAF_SHIFT;
    if (t >= n->ntop) {
        if (!create)
            return NULL;
        size_t nt = n->ntop ? n->ntop * 2 : 4;
        if (nt <= t)
            nt = t + 1;
        char ***top = realloc(n->top, nt * sizeof(*top));
        if (!top)
            return NULL;
        memset(top + n->ntop, 0, (nt - n->ntop) * sizeof(*top));
        n->top = top;
        n->ntop = nt;
    }
    if (!n->top[t]) {
        if (!create)
            return NULL;
        n->top[t] = calloc(LEAF, sizeof(char *));
        if (!n->top[t])
            return NULL;
    }
    return &n->top[t][bi & (LEAF - 1)];
}

static ssize_t data_read(inode *n, char *buf, size_t len, off_t off)
{
    if (off < 0)
        return -EINVAL;
    if (off >= n->size)
        return 0;
    if ((off_t)len > n->size - off)
        len = n->size - off;
    size_t done = 0;
    while (done < len) {
        size_t pos = off + done;
        size_t bo = pos & BLK_MASK;
        size_t chunk = BLK - bo;
        if (chunk > len - done)
            chunk = len - done;
        char **slot = block_slot(n, pos >> BLK_SHIFT, 0);
        if (slot && *slot)
            memcpy(buf + done, *slot + bo, chunk);
        else
            memset(buf + done, 0, chunk);
        done += chunk;
    }
    return done;
}

static ssize_t data_write(inode *n, const char *buf, size_t len, off_t off)
{
    if (off < 0)
        return -EINVAL;
    if (off >= MAX_FILE || (off_t)len > MAX_FILE - off)
        return -EFBIG;
    size_t done = 0;
    int err = 0;
    while (done < len) {
        size_t pos = off + done;
        size_t bo = pos & BLK_MASK;
        size_t chunk = BLK - bo;
        if (chunk > len - done)
            chunk = len - done;
        char **slot = block_slot(n, pos >> BLK_SHIFT, 1);
        if (!slot) {
            err = -ENOMEM;
            break;
        }
        if (!*slot) {
            if (!mem_reserve(BLK)) {
                err = -ENOSPC;
                break;
            }
            *slot = chunk == BLK ? malloc(BLK) : calloc(1, BLK);
            if (!*slot) {
                mem_release(BLK);
                err = -ENOMEM;
                break;
            }
            n->nblocks++;
        }
        memcpy(*slot + bo, buf + done, chunk);
        done += chunk;
    }
    if (done) {
        if ((off_t)(off + done) > n->size)
            n->size = off + done;
        now(&n->mtime);
        n->ctime = n->mtime;
        return done;
    }
    return err;
}

static int data_truncate(inode *n, off_t size)
{
    if (size < 0)
        return -EINVAL;
    if (size > MAX_FILE)
        return -EFBIG;
    if (size < n->size && n->top) {
        size_t first = ((size_t)size + BLK - 1) >> BLK_SHIFT;
        size_t last = ((size_t)n->size + BLK - 1) >> BLK_SHIFT; /* exclusive */
        if (last > n->ntop * LEAF)
            last = n->ntop * LEAF;
        size_t freed = 0;
        for (size_t t = first >> LEAF_SHIFT; t < n->ntop && (t << LEAF_SHIFT) < last; t++) {
            char **leaf = n->top[t];
            if (!leaf)
                continue;
            size_t j0 = (t << LEAF_SHIFT) < first ? first - (t << LEAF_SHIFT) : 0;
            for (size_t j = j0; j < LEAF; j++) {
                if (leaf[j]) {
                    free(leaf[j]);
                    leaf[j] = NULL;
                    freed++;
                }
            }
            if (j0 == 0) {
                free(leaf);
                n->top[t] = NULL;
            }
        }
        n->nblocks -= freed;
        mem_release(freed * BLK);
        size_t bo = (size_t)size & BLK_MASK;
        if (bo) {
            char **slot = block_slot(n, (size_t)size >> BLK_SHIFT, 0);
            if (slot && *slot)
                memset(*slot + bo, 0, BLK - bo);
        }
    }
    n->size = size;
    now(&n->mtime);
    n->ctime = n->mtime;
    return 0;
}

static void fill_stat(inode *n, struct stat *st)
{
    memset(st, 0, sizeof(*st));
    st->st_ino = n->ino;
    st->st_mode = n->mode;
    st->st_nlink = n->nlink;
    st->st_uid = n->uid;
    st->st_gid = n->gid;
    st->st_rdev = n->rdev;
    st->st_size = n->size;
    st->st_blksize = 4096;
    if (S_ISREG(n->mode))
        st->st_blocks = n->nblocks * (BLK / 512);
    else if (S_ISLNK(n->mode))
        st->st_blocks = (n->size + 511) / 512;
    st->st_atim = n->atime;
    st->st_mtim = n->mtime;
    st->st_ctim = n->ctime;
}

static inline handle *FH(struct fuse_file_info *fi)
{
    return fi ? (handle *)(uintptr_t)fi->fh : NULL;
}

/* ---------- FUSE operations ---------- */

static void *fs_init(struct fuse_conn_info *conn, struct fuse_config *cfg)
{
    cfg->use_ino = 1;
    cfg->hard_remove = 1;   /* real unlink-while-open, no .fuse_hidden files */
    cfg->nullpath_ok = 1;   /* ops on unlinked open files arrive with NULL path */
    conn->max_write = 131072;
    return NULL;
}

static int fs_getattr(const char *path, struct stat *st, struct fuse_file_info *fi)
{
    handle *h = FH(fi);
    if (h) {
        pthread_rwlock_rdlock(&h->n->lock);
        fill_stat(h->n, st);
        pthread_rwlock_unlock(&h->n->lock);
        return 0;
    }
    inode *n;
    pthread_rwlock_rdlock(&g_tree);
    int r = resolve(path, &n);
    if (!r) {
        pthread_rwlock_rdlock(&n->lock);
        fill_stat(n, st);
        pthread_rwlock_unlock(&n->lock);
    }
    pthread_rwlock_unlock(&g_tree);
    return r;
}

static int fs_access(const char *path, int mask)
{
    inode *n;
    pthread_rwlock_rdlock(&g_tree);
    int r = resolve(path, &n);
    pthread_rwlock_unlock(&g_tree);
    return r;
}

static int fs_readlink(const char *path, char *buf, size_t size)
{
    inode *n;
    pthread_rwlock_rdlock(&g_tree);
    int r = resolve(path, &n);
    if (!r) {
        if (!S_ISLNK(n->mode)) {
            r = -EINVAL;
        } else if (size > 0) {
            size_t l = n->size < (off_t)size - 1 ? (size_t)n->size : size - 1;
            memcpy(buf, n->target, l);
            buf[l] = 0;
        }
    }
    pthread_rwlock_unlock(&g_tree);
    return r;
}

/* Create a new node at path. On success with out != NULL, the node is
 * returned with opencnt already incremented. */
static int make_node(const char *path, mode_t mode, dev_t rdev, const char *target,
                     inode **out, int excl, int *existed)
{
    inode *p, *n;
    const char *name;
    size_t len;
    if (existed)
        *existed = 0;

    /* Build the new inode before taking the tree lock; discard it if the
     * name turns out to exist. */
    inode *nn = inode_new(mode);
    if (!nn)
        return -ENOSPC;
    nn->rdev = rdev;
    nn->nlink = S_ISDIR(mode) ? 2 : 1;
    if (target) {
        nn->target = strdup(target);
        if (!nn->target) {
            inode_free(nn);
            return -ENOMEM;
        }
        nn->size = strlen(target);
    }
    if (out)
        nn->opencnt = 1;

    pthread_rwlock_wrlock(&g_tree);
    int r = resolve_parent(path, &p, &name, &len);
    if (r)
        goto out;
    if (len == 0) {
        r = -EEXIST;
        goto out;
    }
    dentry *e = dir_lookup(p, name, len);
    if (e) {
        if (out && !excl) {
            n = e->ino;
            if (S_ISDIR(n->mode)) {
                r = -EISDIR;
                goto out;
            }
            pthread_rwlock_wrlock(&n->lock);
            n->opencnt++;
            pthread_rwlock_unlock(&n->lock);
            *out = n;
            *existed = 1;
            goto out;
        }
        r = -EEXIST;
        goto out;
    }
    e = dentry_new(name, len, nn);
    if (!e) {
        r = -ENOMEM;
        goto out;
    }
    if ((r = dir_insert(p, e))) {
        free(e);
        goto out;
    }
    if (S_ISDIR(mode))
        nn->parent = p;
    touch_dir(p, S_ISDIR(mode) ? 1 : 0);
    if (out)
        *out = nn;
    nn = NULL;
out:
    pthread_rwlock_unlock(&g_tree);
    if (nn)
        inode_free(nn);
    return r;
}

static int fs_mknod(const char *path, mode_t mode, dev_t rdev)
{
    if (S_ISDIR(mode))
        return -EINVAL;
    if (!(mode & S_IFMT))
        mode |= S_IFREG;
    return make_node(path, (mode & S_IFMT) | (mode & 07777), rdev, NULL, NULL, 1, NULL);
}

static int fs_mkdir(const char *path, mode_t mode)
{
    return make_node(path, S_IFDIR | (mode & 07777), 0, NULL, NULL, 1, NULL);
}

static int fs_symlink(const char *target, const char *path)
{
    if (strnlen(target, PATH_MAX + 1) >= PATH_MAX)
        return -ENAMETOOLONG;
    return make_node(path, S_IFLNK | 0777, 0, target, NULL, 1, NULL);
}

static int fs_unlink(const char *path)
{
    inode *p, *dead = NULL;
    const char *name;
    size_t len;
    pthread_rwlock_wrlock(&g_tree);
    int r = resolve_parent(path, &p, &name, &len);
    if (r)
        goto out;
    if (len == 0) {
        r = -EISDIR;
        goto out;
    }
    dentry *e = dir_lookup(p, name, len);
    if (!e) {
        r = -ENOENT;
        goto out;
    }
    inode *n = e->ino;
    if (S_ISDIR(n->mode)) {
        r = -EISDIR;
        goto out;
    }
    dir_remove(p, e);
    free(e);
    touch_dir(p, 0);
    if (drop_link(n, 0))
        dead = n;
out:
    pthread_rwlock_unlock(&g_tree);
    if (dead)
        inode_free(dead);
    return r;
}

static int fs_rmdir(const char *path)
{
    inode *p, *dead = NULL;
    const char *name;
    size_t len;
    pthread_rwlock_wrlock(&g_tree);
    int r = resolve_parent(path, &p, &name, &len);
    if (r)
        goto out;
    if (len == 0) {
        r = -EBUSY;
        goto out;
    }
    dentry *e = dir_lookup(p, name, len);
    if (!e) {
        r = -ENOENT;
        goto out;
    }
    inode *n = e->ino;
    if (!S_ISDIR(n->mode)) {
        r = -ENOTDIR;
        goto out;
    }
    if (n->nentries) {
        r = -ENOTEMPTY;
        goto out;
    }
    dir_remove(p, e);
    free(e);
    touch_dir(p, -1);
    n->parent = NULL;
    if (drop_link(n, 1))
        dead = n;
out:
    pthread_rwlock_unlock(&g_tree);
    if (dead)
        inode_free(dead);
    return r;
}

static int is_ancestor(inode *a, inode *d)
{
    for (; d; d = d->parent)
        if (d == a)
            return 1;
    return 0;
}

static int fs_rename(const char *from, const char *to, unsigned int flags)
{
    inode *sp, *dp, *dead = NULL;
    const char *sn, *dn;
    size_t sl, dl;
    if (flags & ~(RENAME_NOREPLACE | RENAME_EXCHANGE))
        return -EINVAL;
    if ((flags & RENAME_NOREPLACE) && (flags & RENAME_EXCHANGE))
        return -EINVAL;
    pthread_rwlock_wrlock(&g_tree);
    int r = resolve_parent(from, &sp, &sn, &sl);
    if (r)
        goto out;
    r = resolve_parent(to, &dp, &dn, &dl);
    if (r)
        goto out;
    if (sl == 0 || dl == 0) {
        r = -EBUSY;
        goto out;
    }
    dentry *se = dir_lookup(sp, sn, sl);
    if (!se) {
        r = -ENOENT;
        goto out;
    }
    dentry *de = dir_lookup(dp, dn, dl);
    inode *s = se->ino;
    int sdir = S_ISDIR(s->mode);

    if (flags & RENAME_EXCHANGE) {
        if (!de) {
            r = -ENOENT;
            goto out;
        }
        inode *d = de->ino;
        if (s == d)
            goto out;
        int ddir = S_ISDIR(d->mode);
        if ((sdir && is_ancestor(s, dp)) || (ddir && is_ancestor(d, sp))) {
            r = -EINVAL;
            goto out;
        }
        se->ino = d;
        de->ino = s;
        if (sp != dp) {
            if (sdir) {
                s->parent = dp;
                touch_dir(sp, -1);
                touch_dir(dp, 1);
            }
            if (ddir) {
                d->parent = sp;
                touch_dir(dp, -1);
                touch_dir(sp, 1);
            }
        }
        touch_dir(sp, 0);
        if (sp != dp)
            touch_dir(dp, 0);
        touch_ctime(s);
        touch_ctime(d);
        goto out;
    }

    if (de) {
        inode *d = de->ino;
        if (d == s)
            goto out; /* same file: no-op */
        if (flags & RENAME_NOREPLACE) {
            r = -EEXIST;
            goto out;
        }
        int ddir = S_ISDIR(d->mode);
        if (sdir && !ddir) {
            r = -ENOTDIR;
            goto out;
        }
        if (!sdir && ddir) {
            r = -EISDIR;
            goto out;
        }
        if (sdir && is_ancestor(s, dp)) {
            r = -EINVAL;
            goto out;
        }
        if (ddir && d->nentries) {
            r = -ENOTEMPTY;
            goto out;
        }
        /* atomic replace: repoint target entry, drop source entry */
        de->ino = s;
        dir_remove(sp, se);
        free(se);
        if (ddir) {
            d->parent = NULL;
            touch_dir(dp, -1);
        }
        if (drop_link(d, ddir))
            dead = d;
    } else {
        if (sdir && is_ancestor(s, dp)) {
            r = -EINVAL;
            goto out;
        }
        dentry *ne = dentry_new(dn, dl, s);
        if (!ne) {
            r = -ENOMEM;
            goto out;
        }
        if ((r = dir_insert(dp, ne))) {
            free(ne);
            goto out;
        }
        dir_remove(sp, se);
        free(se);
    }
    if (sdir && sp != dp) {
        s->parent = dp;
        touch_dir(sp, -1);
        touch_dir(dp, 1);
    }
    touch_dir(sp, 0);
    if (sp != dp)
        touch_dir(dp, 0);
    touch_ctime(s);
out:
    pthread_rwlock_unlock(&g_tree);
    if (dead)
        inode_free(dead);
    return r;
}

static int fs_link(const char *from, const char *to)
{
    inode *n, *p;
    const char *name;
    size_t len;
    pthread_rwlock_wrlock(&g_tree);
    int r = resolve(from, &n);
    if (r)
        goto out;
    if (S_ISDIR(n->mode)) {
        r = -EPERM;
        goto out;
    }
    r = resolve_parent(to, &p, &name, &len);
    if (r)
        goto out;
    if (len == 0 || dir_lookup(p, name, len)) {
        r = -EEXIST;
        goto out;
    }
    dentry *e = dentry_new(name, len, n);
    if (!e) {
        r = -ENOMEM;
        goto out;
    }
    if ((r = dir_insert(p, e))) {
        free(e);
        goto out;
    }
    pthread_rwlock_wrlock(&n->lock);
    n->nlink++;
    now(&n->ctime);
    pthread_rwlock_unlock(&n->lock);
    touch_dir(p, 0);
out:
    pthread_rwlock_unlock(&g_tree);
    return r;
}

/* Lock target inode for write: via handle, or by path. Returns with
 * n->lock write-held and g_tree released. */
static int lock_target(const char *path, struct fuse_file_info *fi, inode **out)
{
    handle *h = FH(fi);
    if (h) {
        *out = h->n;
        pthread_rwlock_wrlock(&h->n->lock);
        return 0;
    }
    pthread_rwlock_rdlock(&g_tree);
    int r = resolve(path, out);
    if (!r)
        pthread_rwlock_wrlock(&(*out)->lock);
    pthread_rwlock_unlock(&g_tree);
    return r;
}

static int fs_chmod(const char *path, mode_t mode, struct fuse_file_info *fi)
{
    inode *n;
    int r = lock_target(path, fi, &n);
    if (r)
        return r;
    n->mode = (n->mode & S_IFMT) | (mode & 07777);
    now(&n->ctime);
    pthread_rwlock_unlock(&n->lock);
    return 0;
}

static int fs_chown(const char *path, uid_t uid, gid_t gid, struct fuse_file_info *fi)
{
    inode *n;
    int r = lock_target(path, fi, &n);
    if (r)
        return r;
    if (uid != (uid_t)-1)
        n->uid = uid;
    if (gid != (gid_t)-1)
        n->gid = gid;
    now(&n->ctime);
    pthread_rwlock_unlock(&n->lock);
    return 0;
}

static int fs_truncate(const char *path, off_t size, struct fuse_file_info *fi)
{
    inode *n;
    int r = lock_target(path, fi, &n);
    if (r)
        return r;
    if (S_ISDIR(n->mode))
        r = -EISDIR;
    else if (!S_ISREG(n->mode))
        r = -EINVAL;
    else
        r = data_truncate(n, size);
    pthread_rwlock_unlock(&n->lock);
    return r;
}

static int fs_utimens(const char *path, const struct timespec tv[2], struct fuse_file_info *fi)
{
    inode *n;
    int r = lock_target(path, fi, &n);
    if (r)
        return r;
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
    pthread_rwlock_unlock(&n->lock);
    return 0;
}

static int open_handle(inode *n, struct fuse_file_info *fi, int truncate)
{
    handle *h = malloc(sizeof(*h));
    int dead = 0;
    if (!h) {
        pthread_rwlock_wrlock(&n->lock);
        n->opencnt--;
        dead = inode_dead(n);
        pthread_rwlock_unlock(&n->lock);
        if (dead)
            inode_free(n);
        return -ENOMEM;
    }
    h->n = n;
    h->flags = fi->flags;
    if (truncate && S_ISREG(n->mode)) {
        pthread_rwlock_wrlock(&n->lock);
        if (n->size)
            data_truncate(n, 0);
        pthread_rwlock_unlock(&n->lock);
    }
    fi->fh = (uintptr_t)h;
    return 0;
}

static int fs_open(const char *path, struct fuse_file_info *fi)
{
    inode *n;
    pthread_rwlock_rdlock(&g_tree);
    int r = resolve(path, &n);
    if (!r) {
        if (S_ISDIR(n->mode) && (fi->flags & O_ACCMODE) != O_RDONLY) {
            r = -EISDIR;
        } else {
            pthread_rwlock_wrlock(&n->lock);
            n->opencnt++;
            pthread_rwlock_unlock(&n->lock);
        }
    }
    pthread_rwlock_unlock(&g_tree);
    if (r)
        return r;
    return open_handle(n, fi, (fi->flags & O_TRUNC) && (fi->flags & O_ACCMODE) != O_RDONLY);
}

static int fs_create(const char *path, mode_t mode, struct fuse_file_info *fi)
{
    inode *n;
    int existed;
    int r = make_node(path, S_IFREG | (mode & 07777), 0, NULL, &n,
                      (fi->flags & O_EXCL) != 0, &existed);
    if (r)
        return r;
    return open_handle(n, fi, existed && (fi->flags & O_TRUNC));
}

static int fs_read(const char *path, char *buf, size_t size, off_t off,
                   struct fuse_file_info *fi)
{
    handle *h = FH(fi);
    if (!h)
        return -EBADF;
    inode *n = h->n;
    if (S_ISDIR(n->mode))
        return -EISDIR;
    pthread_rwlock_rdlock(&n->lock);
    ssize_t r = data_read(n, buf, size, off);
    pthread_rwlock_unlock(&n->lock);
    return r;
}

static int fs_write(const char *path, const char *buf, size_t size, off_t off,
                    struct fuse_file_info *fi)
{
    handle *h = FH(fi);
    if (!h)
        return -EBADF;
    inode *n = h->n;
    if (S_ISDIR(n->mode))
        return -EISDIR;
    if ((h->flags & O_ACCMODE) == O_RDONLY)
        return -EBADF;
    pthread_rwlock_wrlock(&n->lock);
    if (h->flags & O_APPEND)
        off = n->size;
    ssize_t r = data_write(n, buf, size, off);
    pthread_rwlock_unlock(&n->lock);
    return r;
}

static int fs_statfs(const char *path, struct statvfs *st)
{
    size_t used = __atomic_load_n(&g_used, __ATOMIC_RELAXED);
    uint64_t ni = __atomic_load_n(&g_ninodes, __ATOMIC_RELAXED);
    memset(st, 0, sizeof(*st));
    st->f_bsize = 4096;
    st->f_frsize = 4096;
    st->f_blocks = g_cap / 4096;
    st->f_bfree = st->f_bavail = used >= g_cap ? 0 : (g_cap - used) / 4096;
    st->f_files = g_cap / INODE_COST;
    st->f_ffree = st->f_favail = st->f_files > ni ? st->f_files - ni : 0;
    st->f_namemax = NAME_MAX;
    return 0;
}

static int fs_fsync(const char *path, int datasync, struct fuse_file_info *fi)
{
    return FH(fi) ? 0 : -EBADF;
}

static int fs_release(const char *path, struct fuse_file_info *fi)
{
    handle *h = FH(fi);
    if (!h)
        return -EBADF;
    inode *n = h->n;
    pthread_rwlock_wrlock(&n->lock);
    n->opencnt--;
    int dead = inode_dead(n);
    pthread_rwlock_unlock(&n->lock);
    if (dead)
        inode_free(n);
    free(h);
    fi->fh = 0;
    return 0;
}

static int fs_opendir(const char *path, struct fuse_file_info *fi)
{
    inode *n;
    pthread_rwlock_rdlock(&g_tree);
    int r = resolve(path, &n);
    if (!r) {
        if (!S_ISDIR(n->mode)) {
            r = -ENOTDIR;
        } else {
            pthread_rwlock_wrlock(&n->lock);
            n->opencnt++;
            pthread_rwlock_unlock(&n->lock);
        }
    }
    pthread_rwlock_unlock(&g_tree);
    if (r)
        return r;
    return open_handle(n, fi, 0);
}

static int fs_readdir(const char *path, void *buf, fuse_fill_dir_t filler, off_t off,
                      struct fuse_file_info *fi, enum fuse_readdir_flags flags)
{
    handle *h = FH(fi);
    inode *n;
    int r = 0;
    pthread_rwlock_rdlock(&g_tree);
    if (h) {
        n = h->n;
    } else {
        r = resolve(path, &n);
        if (!r && !S_ISDIR(n->mode))
            r = -ENOTDIR;
    }
    if (!r) {
        struct stat st;
        memset(&st, 0, sizeof(st));
        st.st_mode = S_IFDIR;
        st.st_ino = n->ino;
        if (filler(buf, ".", &st, 0, 0))
            goto out;
        st.st_ino = n->parent ? n->parent->ino : n->ino;
        if (filler(buf, "..", &st, 0, 0))
            goto out;
        for (dentry *e = n->head; e; e = e->next) {
            st.st_ino = e->ino->ino;
            st.st_mode = e->ino->mode & S_IFMT;
            if (filler(buf, e->name, &st, 0, 0))
                break;
        }
    }
out:
    pthread_rwlock_unlock(&g_tree);
    return r;
}

static int fs_releasedir(const char *path, struct fuse_file_info *fi)
{
    return fs_release(path, fi);
}

static int fs_fsyncdir(const char *path, int datasync, struct fuse_file_info *fi)
{
    return 0;
}

static int fs_fallocate(const char *path, int mode, off_t off, off_t len,
                        struct fuse_file_info *fi)
{
    if (mode)
        return -EOPNOTSUPP;
    if (off < 0 || len <= 0)
        return -EINVAL;
    inode *n;
    int r = lock_target(path, fi, &n);
    if (r)
        return r;
    if (!S_ISREG(n->mode))
        r = -ENODEV;
    else if (off > MAX_FILE - len)
        r = -EFBIG;
    else if (off + len > n->size) {
        n->size = off + len;
        now(&n->ctime);
    }
    pthread_rwlock_unlock(&n->lock);
    return r;
}

static const struct fuse_operations ops = {
    .init       = fs_init,
    .getattr    = fs_getattr,
    .access     = fs_access,
    .readlink   = fs_readlink,
    .mknod      = fs_mknod,
    .mkdir      = fs_mkdir,
    .symlink    = fs_symlink,
    .unlink     = fs_unlink,
    .rmdir      = fs_rmdir,
    .rename     = fs_rename,
    .link       = fs_link,
    .chmod      = fs_chmod,
    .chown      = fs_chown,
    .truncate   = fs_truncate,
    .utimens    = fs_utimens,
    .open       = fs_open,
    .create     = fs_create,
    .read       = fs_read,
    .write      = fs_write,
    .statfs     = fs_statfs,
    /* No .flush: it would be a no-op, and leaving it out lets the kernel
     * skip the FLUSH round trip on every close() (close still returns 0). */
    .fsync      = fs_fsync,
    .release    = fs_release,
    .opendir    = fs_opendir,
    .readdir    = fs_readdir,
    .releasedir = fs_releasedir,
    .fsyncdir   = fs_fsyncdir,
    .fallocate  = fs_fallocate,
};

int main(int argc, char *argv[])
{
    pthread_rwlockattr_t a;
    pthread_rwlockattr_init(&a);
    pthread_rwlockattr_setkind_np(&a, PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP);
    pthread_rwlock_init(&g_tree, &a);
    pthread_rwlockattr_destroy(&a);

    struct sysinfo si;
    if (sysinfo(&si) == 0 && si.totalram)
        g_cap = (size_t)si.totalram * si.mem_unit / 2;
    else
        g_cap = (size_t)4 << 30;
    const char *capenv = getenv("FS_MEM_CAP_MB");
    if (capenv && atoll(capenv) > 0)
        g_cap = (size_t)atoll(capenv) << 20;

    g_root = calloc(1, sizeof(*g_root));
    if (!g_root)
        return 1;
    pthread_rwlock_init(&g_root->lock, NULL);
    g_root->ino = 1;
    g_root->mode = S_IFDIR | 0755;
    g_root->nlink = 2;
    g_root->uid = getuid();
    g_root->gid = getgid();
    now(&g_root->atime);
    g_root->mtime = g_root->ctime = g_root->atime;
    g_ninodes = 1;

    /* Keep freed data blocks in the allocator instead of trimming and
     * re-faulting pages on every unlink/truncate cycle. */
    mallopt(M_TRIM_THRESHOLD, 64 << 20);
    mallopt(M_MMAP_THRESHOLD, 1 << 20);

    /* Keep a warm worker pool so concurrent clients don't cause per-request
     * thread create/destroy churn. Inserted first so any harness-supplied
     * options later on the command line take precedence. */
    char **av = malloc((argc + 3) * sizeof(*av));
    if (!av)
        return 1;
    int ac = 0;
    av[ac++] = argv[0];
#if FUSE_MAJOR_VERSION > 3 || (FUSE_MAJOR_VERSION == 3 && FUSE_MINOR_VERSION >= 12)
    av[ac++] = "-o";
    av[ac++] = "max_threads=64";
#elif FUSE_MAJOR_VERSION == 3 && FUSE_MINOR_VERSION >= 2
    av[ac++] = "-o";
    av[ac++] = "max_idle_threads=64";
#endif
    for (int i = 1; i < argc; i++)
        av[ac++] = argv[i];
    av[ac] = NULL;

    return fuse_main(ac, av, &ops, NULL);
}
