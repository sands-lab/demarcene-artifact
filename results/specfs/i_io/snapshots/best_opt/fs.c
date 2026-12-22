/*
 * In-memory POSIX filesystem over FUSE (libfuse3, low-level API).
 *
 * Node ids handed to the kernel are inode pointers (root is FUSE_ROOT_ID).
 *
 * Locking:
 *   g_ns    - namespace rwlock. Held (rd) for lookups and directory reads,
 *             (wr) for any directory-entry mutation. Directory contents and
 *             directory parent pointers are protected by g_ns alone.
 *   n->dlock - per-inode data rwlock protecting the block array. Held (rd)
 *             by read and by in-place overwrites of allocated blocks, (wr)
 *             by extending/allocating writes and truncate.
 *   n->lock - per-inode attribute rwlock protecting times, mode, nlink,
 *             nlookup, opencnt and nblk_alloc. size, blocks and nblk_alloc
 *             change only with both locks held (wr), so either suffices to
 *             read them. Order: g_ns -> dlock -> lock; never more than one
 *             inode's locks are held at a time. getattr therefore never
 *             waits behind another thread's data copy.
 *   read/write/getattr/setattr take only inode locks (the kernel's lookup
 *   reference keeps the inode alive).
 *
 * Lifetime: an inode is freed when nlink == 0, nlookup == 0 and opencnt == 0;
 * all three only change under the inode write lock so exactly one party
 * observes the transition to unreferenced.
 *
 * Data path: reads are answered with an iovec pointing directly at the file
 * blocks (sent while the inode read lock is held), writes are copied straight
 * from the request buffer (or splice pipe) into the blocks. Blocks come from
 * a pool of anonymous memory that a background thread keeps pre-faulted.
 */
#if defined(MFS_FUSE_MINOR) && MFS_FUSE_MINOR >= 12
#define FUSE_USE_VERSION 312
#else
#define FUSE_USE_VERSION 35
#endif
#include <fuse_lowlevel.h>
#include <errno.h>
#include <limits.h>
#include <malloc.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/uio.h>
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
#define NVEC_STACK 64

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
    pthread_rwlock_t dlock;
    uint64_t ino;
    mode_t mode;
    nlink_t nlink;
    uid_t uid;
    gid_t gid;
    dev_t rdev;
    struct timespec atime, mtime, ctime;
    off_t size;
    int opencnt;
    uint64_t nlookup;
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
    uint64_t ino;
    uint32_t type;
    uint32_t nameoff;
} snap_ent_t;

typedef struct {
    inode_t *ino;
    int flags;
    /* directory handles: snapshot served by readdir */
    pthread_mutex_t mu;
    snap_ent_t *ents;
    size_t nents;
    char *names;
} handle_t;

static pthread_rwlock_t g_ns;
static pthread_rwlockattr_t g_lockattr; /* writer-preferring: no writer starvation */
static inode_t *g_root;
static atomic_uint_fast64_t g_next_ino = 1;
static atomic_size_t g_used;      /* bytes in data blocks */
static atomic_size_t g_ninodes;
static size_t g_cap;              /* byte capacity */
static char g_zero[BLK];          /* backing for holes in read replies */

struct mfs_opts {
    double attr_timeout, entry_timeout, negative_timeout;
    int kernel_cache, direct_io;
};
static struct mfs_opts g_opt = { 1.0, 1.0, 0.0, 0, 0 };

#define H(fi) ((handle_t *)(uintptr_t)(fi)->fh)

static inline inode_t *I(fuse_ino_t ino)
{
    return ino == FUSE_ROOT_ID ? g_root : (inode_t *)(uintptr_t)ino;
}

static inline fuse_ino_t NID(inode_t *n)
{
    return n == g_root ? FUSE_ROOT_ID : (fuse_ino_t)(uintptr_t)n;
}

static inline void now(struct timespec *ts) { clock_gettime(CLOCK_REALTIME, ts); }

/* ---------- block pool ---------- */

#define CHUNK ((size_t)2 << 20)
#define HOT_MAX 2048          /* free blocks kept resident (128 MiB) */
#define PREFAULT_LOW 256      /* wake the prefaulter below this many */
#define PREFAULT_TARGET 1024  /* ...and refill up to this many */

static pthread_mutex_t g_pool_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_pool_cv = PTHREAD_COND_INITIALIZER;
static void *g_hot;           /* resident free blocks; link in first word */
static size_t g_nhot;
static void *g_cold;          /* free blocks whose pages were dropped */
static size_t g_ncold;
static int g_prefault = 1;
static int g_thp;

static char *map_chunk(int populate)
{
    size_t len = g_thp ? 2 * CHUNK : CHUNK;
    int fl = MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE;
    if (populate && !g_thp)
        fl |= MAP_POPULATE;
    char *p = mmap(NULL, len, PROT_READ | PROT_WRITE, fl, -1, 0);
    if (p == MAP_FAILED)
        return NULL;
    if (g_thp) {
        char *a = (char *)(((uintptr_t)p + CHUNK - 1) & ~(uintptr_t)(CHUNK - 1));
        if (a > p)
            munmap(p, (size_t)(a - p));
        if (a + CHUNK < p + len)
            munmap(a + CHUNK, (size_t)(p + len - (a + CHUNK)));
        p = a;
        madvise(p, CHUNK, MADV_HUGEPAGE);
        if (populate)
            for (size_t i = 0; i < CHUNK; i += 4096)
                ((volatile char *)p)[i] = 0;
    }
    return p;
}

/* Push blocks [from, CHUNK) of a chunk onto the hot list (pool lock held). */
static void push_chunk(char *c, size_t from)
{
    for (size_t o = from; o < CHUNK; o += BLK) {
        *(void **)(c + o) = g_hot;
        g_hot = c + o;
        g_nhot++;
    }
}

static void *prefault_main(void *arg)
{
    pthread_mutex_lock(&g_pool_mu);
    for (;;) {
        while (g_nhot >= PREFAULT_LOW)
            pthread_cond_wait(&g_pool_cv, &g_pool_mu);
        while (g_nhot < PREFAULT_TARGET &&
               atomic_load(&g_used) + (g_nhot + CHUNK / BLK) * BLK <= g_cap) {
            if (g_cold) {
                char *b = g_cold;
                g_cold = *(void **)b;
                g_ncold--;
                pthread_mutex_unlock(&g_pool_mu);
                memset(b, 0, BLK);
                pthread_mutex_lock(&g_pool_mu);
                *(void **)b = g_hot;
                g_hot = b;
                g_nhot++;
                continue;
            }
            pthread_mutex_unlock(&g_pool_mu);
            char *c = map_chunk(1);
            pthread_mutex_lock(&g_pool_mu);
            if (!c)
                break;
            push_chunk(c, 0);
        }
        if (g_nhot < PREFAULT_LOW) {
            /* could not refill (cap or mmap failure); wait for a free */
            pthread_cond_wait(&g_pool_cv, &g_pool_mu);
        }
    }
    return NULL;
}

static char *alloc_block(int *err)
{
    size_t u = atomic_fetch_add(&g_used, BLK);
    if (u + BLK > g_cap) {
        atomic_fetch_sub(&g_used, BLK);
        *err = -ENOSPC;
        return NULL;
    }
    pthread_mutex_lock(&g_pool_mu);
    char *b = g_hot;
    if (b) {
        g_hot = *(void **)b;
        g_nhot--;
    } else if ((b = g_cold)) {
        g_cold = *(void **)b;
        g_ncold--;
    }
    if (g_prefault && g_nhot < PREFAULT_LOW)
        pthread_cond_signal(&g_pool_cv);
    pthread_mutex_unlock(&g_pool_mu);
    if (!b) {
        char *c = map_chunk(0);
        if (!c) {
            atomic_fetch_sub(&g_used, BLK);
            *err = -ENOMEM;
            return NULL;
        }
        pthread_mutex_lock(&g_pool_mu);
        push_chunk(c, BLK);
        pthread_mutex_unlock(&g_pool_mu);
        b = c;
    }
    return b;
}

/* Take cnt resident blocks with a single pool-lock hold. All-or-nothing:
 * returns 0, or -1 with nothing taken (caller falls back to alloc_block). */
static int alloc_blocks(char **out, size_t cnt)
{
    size_t bytes = cnt * BLK;
    if (atomic_fetch_add(&g_used, bytes) + bytes > g_cap) {
        atomic_fetch_sub(&g_used, bytes);
        return -1;
    }
    pthread_mutex_lock(&g_pool_mu);
    if (g_nhot < cnt) {
        pthread_mutex_unlock(&g_pool_mu);
        atomic_fetch_sub(&g_used, bytes);
        return -1;
    }
    for (size_t i = 0; i < cnt; i++) {
        out[i] = g_hot;
        g_hot = *(void **)g_hot;
    }
    g_nhot -= cnt;
    if (g_prefault && g_nhot < PREFAULT_LOW)
        pthread_cond_signal(&g_pool_cv);
    pthread_mutex_unlock(&g_pool_mu);
    return 0;
}

static void free_block(char *b)
{
    atomic_fetch_sub(&g_used, BLK);
    pthread_mutex_lock(&g_pool_mu);
    if (g_nhot < HOT_MAX) {
        *(void **)b = g_hot;
        g_hot = b;
        g_nhot++;
        if (g_prefault && g_nhot == PREFAULT_LOW)
            pthread_cond_signal(&g_pool_cv);
        pthread_mutex_unlock(&g_pool_mu);
        return;
    }
    pthread_mutex_unlock(&g_pool_mu);
    madvise(b, BLK, MADV_DONTNEED);
    pthread_mutex_lock(&g_pool_mu);
    *(void **)b = g_cold;
    g_cold = b;
    g_ncold++;
    pthread_mutex_unlock(&g_pool_mu);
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

static int is_dot(const char *name, size_t len)
{
    return (len == 1 && name[0] == '.') || (len == 2 && name[0] == '.' && name[1] == '.');
}

/* ---------- inodes ---------- */

static inode_t *inode_new(mode_t mode, uid_t uid, gid_t gid)
{
    inode_t *n = calloc(1, sizeof(*n));
    if (!n)
        return NULL;
    pthread_rwlock_init(&n->lock, &g_lockattr);
    pthread_rwlock_init(&n->dlock, &g_lockattr);
    n->ino = atomic_fetch_add(&g_next_ino, 1);
    n->mode = mode;
    n->nlink = S_ISDIR(mode) ? 2 : 1;
    n->uid = uid;
    n->gid = gid;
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
    pthread_rwlock_destroy(&n->dlock);
    free(n);
    atomic_fetch_sub(&g_ninodes, 1);
}

static inline int unreferenced(inode_t *n)
{
    return n->nlink == 0 && n->nlookup == 0 && n->opencnt == 0 && n != g_root;
}

/* Drop one link (caller holds g_ns wr). Returns n if it became unreferenced;
 * the caller frees it after releasing g_ns (it is unreachable by then), so
 * reclaiming a large file never stalls the namespace lock. */
static inode_t *drop_link(inode_t *n, int all)
{
    pthread_rwlock_wrlock(&n->lock);
    if (all)
        n->nlink = 0;
    else if (n->nlink)
        n->nlink--;
    now(&n->ctime);
    int dead = unreferenced(n);
    pthread_rwlock_unlock(&n->lock);
    return dead ? n : NULL;
}

static void forget_one(inode_t *n, uint64_t k)
{
    if (n == g_root)
        return;
    pthread_rwlock_wrlock(&n->lock);
    n->nlookup = k > n->nlookup ? 0 : n->nlookup - k;
    int dead = unreferenced(n);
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

/* Fill an entry reply for n (n->lock held by caller, or n unpublished). */
static void fill_entry(inode_t *n, struct fuse_entry_param *e)
{
    memset(e, 0, sizeof(*e));
    e->ino = NID(n);
    e->generation = n->ino;
    e->attr_timeout = g_opt.attr_timeout;
    e->entry_timeout = g_opt.entry_timeout;
    fill_stat(n, &e->attr);
}

/* Take a lookup reference on n and fill its entry (g_ns held). */
static void ref_entry(inode_t *n, struct fuse_entry_param *e)
{
    pthread_rwlock_wrlock(&n->lock);
    n->nlookup++;
    fill_entry(n, e);
    pthread_rwlock_unlock(&n->lock);
}

static void reply_entry(fuse_req_t req, inode_t *n, struct fuse_entry_param *e)
{
    if (fuse_reply_entry(req, e) != 0)
        forget_one(n, 1);
}

/* ---------- operations ---------- */

#define SPLICE_MAX_WRITE ((unsigned)512 << 10)

static void mfs_init(void *userdata, struct fuse_conn_info *conn)
{
    /* libfuse only splices write payloads when its whole receive buffer
     * (max_write + 4 KiB header) fits in its per-thread pipe. Without
     * CAP_SYS_RESOURCE the pipe cannot grow past pipe-max-size (1 MiB by
     * default), so the default 1 MiB max_write silently disables splice and
     * every write payload is copied twice. Cap it so splice stays usable. */
    if (geteuid() != 0 && conn->max_write > SPLICE_MAX_WRITE)
        conn->max_write = SPLICE_MAX_WRITE;
}

static void mfs_lookup(fuse_req_t req, fuse_ino_t parent, const char *name)
{
    size_t len = strlen(name);
    if (len > NAME_MAX) {
        fuse_reply_err(req, ENAMETOOLONG);
        return;
    }
    inode_t *p = I(parent), *n = NULL;
    struct fuse_entry_param e;
    pthread_rwlock_rdlock(&g_ns);
    if (!S_ISDIR(p->mode)) {
        pthread_rwlock_unlock(&g_ns);
        fuse_reply_err(req, ENOTDIR);
        return;
    }
    if (len == 1 && name[0] == '.') {
        n = p;
    } else if (len == 2 && name[0] == '.' && name[1] == '.') {
        n = p->nlink ? p->parent : NULL;
    } else {
        dent_t *d = dir_lookup(p, name, len);
        if (d)
            n = d->ino;
    }
    if (n)
        ref_entry(n, &e);
    pthread_rwlock_unlock(&g_ns);
    if (!n) {
        if (g_opt.negative_timeout > 0) {
            memset(&e, 0, sizeof(e));
            e.entry_timeout = g_opt.negative_timeout;
            fuse_reply_entry(req, &e);
        } else {
            fuse_reply_err(req, ENOENT);
        }
        return;
    }
    reply_entry(req, n, &e);
}

static void mfs_forget(fuse_req_t req, fuse_ino_t ino, uint64_t nlookup)
{
    forget_one(I(ino), nlookup);
    fuse_reply_none(req);
}

static void mfs_forget_multi(fuse_req_t req, size_t count, struct fuse_forget_data *forgets)
{
    for (size_t i = 0; i < count; i++)
        forget_one(I(forgets[i].ino), forgets[i].nlookup);
    fuse_reply_none(req);
}

static void mfs_getattr(fuse_req_t req, fuse_ino_t ino, struct fuse_file_info *fi)
{
    inode_t *n = I(ino);
    struct stat st;
    pthread_rwlock_rdlock(&n->lock);
    fill_stat(n, &st);
    pthread_rwlock_unlock(&n->lock);
    fuse_reply_attr(req, &st, g_opt.attr_timeout);
}

static void mfs_setattr(fuse_req_t req, fuse_ino_t ino, struct stat *attr, int to_set,
                        struct fuse_file_info *fi)
{
    inode_t *n = I(ino);
    if (to_set & FUSE_SET_ATTR_SIZE) {
        int r = 0;
        if (S_ISDIR(n->mode))
            r = EISDIR;
        else if (!S_ISREG(n->mode) || attr->st_size < 0)
            r = EINVAL;
        else if ((uint64_t)attr->st_size > MAX_FILE)
            r = EFBIG;
        if (r) {
            fuse_reply_err(req, r);
            return;
        }
    }
    struct timespec t;
    struct stat st;
    int sz = (to_set & FUSE_SET_ATTR_SIZE) != 0;
    now(&t);
    if (sz)
        pthread_rwlock_wrlock(&n->dlock);
    pthread_rwlock_wrlock(&n->lock);
    if (to_set & FUSE_SET_ATTR_MODE)
        n->mode = (n->mode & S_IFMT) | (attr->st_mode & 07777);
    if (to_set & FUSE_SET_ATTR_UID)
        n->uid = attr->st_uid;
    if (to_set & FUSE_SET_ATTR_GID)
        n->gid = attr->st_gid;
    if (to_set & FUSE_SET_ATTR_SIZE) {
        set_size(n, attr->st_size);
        n->mtime = t;
    }
    if (to_set & FUSE_SET_ATTR_ATIME_NOW)
        n->atime = t;
    else if (to_set & FUSE_SET_ATTR_ATIME)
        n->atime = attr->st_atim;
    if (to_set & FUSE_SET_ATTR_MTIME_NOW)
        n->mtime = t;
    else if (to_set & FUSE_SET_ATTR_MTIME)
        n->mtime = attr->st_mtim;
#ifdef FUSE_SET_ATTR_CTIME
    if (to_set & FUSE_SET_ATTR_CTIME)
        n->ctime = attr->st_ctim;
    else
#endif
        n->ctime = t;
    fill_stat(n, &st);
    pthread_rwlock_unlock(&n->lock);
    if (sz)
        pthread_rwlock_unlock(&n->dlock);
    fuse_reply_attr(req, &st, g_opt.attr_timeout);
}

static void mfs_readlink(fuse_req_t req, fuse_ino_t ino)
{
    inode_t *n = I(ino);
    if (!S_ISLNK(n->mode) || !n->target) {
        fuse_reply_err(req, EINVAL);
        return;
    }
    fuse_reply_readlink(req, n->target);
}

/* Create a new node in p (g_ns wr held by caller). */
static int make_node(inode_t *p, const char *name, mode_t mode, uid_t uid, gid_t gid, inode_t **out)
{
    size_t len = strlen(name);
    if (len > NAME_MAX)
        return -ENAMETOOLONG;
    if (!S_ISDIR(p->mode))
        return -ENOTDIR;
    if (!p->nlink)
        return -ENOENT;
    if (is_dot(name, len) || dir_lookup(p, name, len))
        return -EEXIST;
    inode_t *n = inode_new(mode, uid, gid);
    if (!n)
        return -ENOMEM;
    if (S_ISDIR(mode))
        n->parent = p;
    int r = dir_insert(p, name, len, n);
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

static void new_entry(fuse_req_t req, fuse_ino_t parent, const char *name, mode_t mode,
                      dev_t rdev, char *target)
{
    const struct fuse_ctx *c = fuse_req_ctx(req);
    inode_t *n;
    struct fuse_entry_param e;
    pthread_rwlock_wrlock(&g_ns);
    int r = make_node(I(parent), name, mode, c->uid, c->gid, &n);
    if (!r) {
        n->rdev = rdev;
        if (target) {
            n->target = target;
            n->size = (off_t)strlen(target);
        }
        n->nlookup = 1;
        fill_entry(n, &e);
    }
    pthread_rwlock_unlock(&g_ns);
    if (r) {
        free(target);
        fuse_reply_err(req, -r);
        return;
    }
    reply_entry(req, n, &e);
}

static void mfs_mknod(fuse_req_t req, fuse_ino_t parent, const char *name, mode_t mode, dev_t rdev)
{
    if (!S_ISREG(mode) && !S_ISFIFO(mode) && !S_ISSOCK(mode) && !S_ISCHR(mode) && !S_ISBLK(mode)) {
        fuse_reply_err(req, EINVAL);
        return;
    }
    new_entry(req, parent, name, (mode & S_IFMT) | (mode & 07777), rdev, NULL);
}

static void mfs_mkdir(fuse_req_t req, fuse_ino_t parent, const char *name, mode_t mode)
{
    new_entry(req, parent, name, S_IFDIR | (mode & 07777), 0, NULL);
}

static void mfs_symlink(fuse_req_t req, const char *target, fuse_ino_t parent, const char *name)
{
    size_t tl = strlen(target);
    if (tl >= PATH_MAX) {
        fuse_reply_err(req, ENAMETOOLONG);
        return;
    }
    char *t = malloc(tl + 1);
    if (!t) {
        fuse_reply_err(req, ENOMEM);
        return;
    }
    memcpy(t, target, tl + 1);
    new_entry(req, parent, name, S_IFLNK | 0777, 0, t);
}

static void mfs_unlink(fuse_req_t req, fuse_ino_t parent, const char *name)
{
    size_t len = strlen(name);
    inode_t *p = I(parent), *dead = NULL;
    int r = 0;
    if (len > NAME_MAX) {
        fuse_reply_err(req, ENAMETOOLONG);
        return;
    }
    pthread_rwlock_wrlock(&g_ns);
    dent_t *d = S_ISDIR(p->mode) ? dir_lookup(p, name, len) : NULL;
    if (!S_ISDIR(p->mode)) {
        r = ENOTDIR;
    } else if (!d) {
        r = ENOENT;
    } else if (S_ISDIR(d->ino->mode)) {
        r = EISDIR;
    } else {
        inode_t *n = d->ino;
        dir_remove(p, name, len);
        touch_dir(p);
        dead = drop_link(n, 0);
    }
    pthread_rwlock_unlock(&g_ns);
    fuse_reply_err(req, r);
    if (dead)
        inode_free(dead);
}

static void mfs_rmdir(fuse_req_t req, fuse_ino_t parent, const char *name)
{
    size_t len = strlen(name);
    inode_t *p = I(parent), *dead = NULL;
    int r = 0;
    if (len > NAME_MAX) {
        fuse_reply_err(req, ENAMETOOLONG);
        return;
    }
    if (len == 1 && name[0] == '.') {
        fuse_reply_err(req, EINVAL);
        return;
    }
    if (len == 2 && name[0] == '.' && name[1] == '.') {
        fuse_reply_err(req, ENOTEMPTY);
        return;
    }
    pthread_rwlock_wrlock(&g_ns);
    dent_t *d = S_ISDIR(p->mode) ? dir_lookup(p, name, len) : NULL;
    if (!S_ISDIR(p->mode)) {
        r = ENOTDIR;
    } else if (!d) {
        r = ENOENT;
    } else if (!S_ISDIR(d->ino->mode)) {
        r = ENOTDIR;
    } else if (d->ino->nentries) {
        r = ENOTEMPTY;
    } else {
        inode_t *n = d->ino;
        dir_remove(p, name, len);
        adj_nlink(p, -1);
        touch_dir(p);
        dead = drop_link(n, 1);
    }
    pthread_rwlock_unlock(&g_ns);
    fuse_reply_err(req, r);
    if (dead)
        inode_free(dead);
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

static void touch_ctime(inode_t *n)
{
    pthread_rwlock_wrlock(&n->lock);
    now(&n->ctime);
    pthread_rwlock_unlock(&n->lock);
}

static void mfs_rename(fuse_req_t req, fuse_ino_t parent, const char *name, fuse_ino_t newparent,
                       const char *newname, unsigned int flags)
{
    if ((flags & ~(unsigned)(RENAME_NOREPLACE | RENAME_EXCHANGE)) ||
        ((flags & RENAME_NOREPLACE) && (flags & RENAME_EXCHANGE))) {
        fuse_reply_err(req, EINVAL);
        return;
    }
    size_t sl = strlen(name), dl = strlen(newname);
    if (sl > NAME_MAX || dl > NAME_MAX) {
        fuse_reply_err(req, ENAMETOOLONG);
        return;
    }
    if (is_dot(name, sl) || is_dot(newname, dl)) {
        fuse_reply_err(req, EINVAL);
        return;
    }
    inode_t *sp = I(parent), *dp = I(newparent), *dead = NULL;
    int r = 0;
    pthread_rwlock_wrlock(&g_ns);
    if (!S_ISDIR(sp->mode) || !S_ISDIR(dp->mode)) {
        r = -ENOTDIR;
        goto out;
    }
    dent_t *sd = dir_lookup(sp, name, sl);
    if (!sd || !dp->nlink) {
        r = -ENOENT;
        goto out;
    }
    inode_t *s = sd->ino;
    dent_t *dd = dir_lookup(dp, newname, dl);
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
        touch_ctime(s);
        touch_ctime(d);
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
        dir_remove(sp, name, sl);
        if (ddir) {
            adj_nlink(dp, -1);
            dead = drop_link(d, 1);
        } else {
            dead = drop_link(d, 0);
        }
    } else {
        r = dir_insert(dp, newname, dl, s);
        if (r)
            goto out;
        dir_remove(sp, name, sl);
    }
    if (sdir && sp != dp) {
        s->parent = dp;
        adj_nlink(sp, -1);
        adj_nlink(dp, 1);
    }
    touch_dir(sp);
    if (dp != sp)
        touch_dir(dp);
    touch_ctime(s);
out:
    pthread_rwlock_unlock(&g_ns);
    fuse_reply_err(req, -r);
    if (dead)
        inode_free(dead);
}

static void mfs_link(fuse_req_t req, fuse_ino_t ino, fuse_ino_t newparent, const char *newname)
{
    inode_t *n = I(ino), *p = I(newparent);
    size_t len = strlen(newname);
    struct fuse_entry_param e;
    int r = 0;
    if (len > NAME_MAX) {
        fuse_reply_err(req, ENAMETOOLONG);
        return;
    }
    pthread_rwlock_wrlock(&g_ns);
    if (S_ISDIR(n->mode)) {
        r = EPERM;
    } else if (!S_ISDIR(p->mode)) {
        r = ENOTDIR;
    } else if (!p->nlink || !n->nlink) {
        r = ENOENT;
    } else if (is_dot(newname, len) || dir_lookup(p, newname, len)) {
        r = EEXIST;
    } else if ((r = -dir_insert(p, newname, len, n)) == 0) {
        pthread_rwlock_wrlock(&n->lock);
        n->nlink++;
        n->nlookup++;
        now(&n->ctime);
        fill_entry(n, &e);
        pthread_rwlock_unlock(&n->lock);
        touch_dir(p);
    }
    pthread_rwlock_unlock(&g_ns);
    if (r) {
        fuse_reply_err(req, r);
        return;
    }
    reply_entry(req, n, &e);
}

/* Attach an open handle to n. */
static int attach(inode_t *n, struct fuse_file_info *fi)
{
    handle_t *h = calloc(1, sizeof(*h));
    if (!h)
        return -ENOMEM;
    h->ino = n;
    h->flags = fi->flags;
    int do_trunc = (fi->flags & O_TRUNC) && (fi->flags & O_ACCMODE) != O_RDONLY && S_ISREG(n->mode);
    if (do_trunc)
        pthread_rwlock_wrlock(&n->dlock);
    pthread_rwlock_wrlock(&n->lock);
    n->opencnt++;
    if (do_trunc && n->size) {
        set_size(n, 0);
        now(&n->mtime);
        n->ctime = n->mtime;
    }
    pthread_rwlock_unlock(&n->lock);
    if (do_trunc)
        pthread_rwlock_unlock(&n->dlock);
    if (S_ISDIR(n->mode))
        pthread_mutex_init(&h->mu, NULL);
    fi->fh = (uint64_t)(uintptr_t)h;
    if (S_ISREG(n->mode)) {
        if (g_opt.kernel_cache)
            fi->keep_cache = 1;
        if (g_opt.direct_io)
            fi->direct_io = 1;
    }
    return 0;
}

static void detach(handle_t *h)
{
    inode_t *n = h->ino;
    if (S_ISDIR(n->mode)) {
        pthread_mutex_destroy(&h->mu);
        free(h->ents);
        free(h->names);
    }
    free(h);
    pthread_rwlock_wrlock(&n->lock);
    n->opencnt--;
    int dead = unreferenced(n);
    pthread_rwlock_unlock(&n->lock);
    if (dead)
        inode_free(n);
}

static void mfs_open(fuse_req_t req, fuse_ino_t ino, struct fuse_file_info *fi)
{
    inode_t *n = I(ino);
    int r;
    if (S_ISDIR(n->mode) && (fi->flags & O_ACCMODE) != O_RDONLY)
        r = -EISDIR;
    else
        r = attach(n, fi);
    if (r) {
        fuse_reply_err(req, -r);
        return;
    }
    if (fuse_reply_open(req, fi) != 0)
        detach(H(fi));
}

static void mfs_create(fuse_req_t req, fuse_ino_t parent, const char *name, mode_t mode,
                       struct fuse_file_info *fi)
{
    const struct fuse_ctx *c = fuse_req_ctx(req);
    inode_t *p = I(parent), *n = NULL;
    size_t len = strlen(name);
    struct fuse_entry_param e;
    int r;
    if (len > NAME_MAX) {
        fuse_reply_err(req, ENAMETOOLONG);
        return;
    }
    pthread_rwlock_wrlock(&g_ns);
    dent_t *d = S_ISDIR(p->mode) ? dir_lookup(p, name, len) : NULL;
    if (d) {
        n = d->ino;
        if (fi->flags & O_EXCL)
            r = -EEXIST;
        else if (S_ISDIR(n->mode))
            r = -EISDIR;
        else if ((r = attach(n, fi)) == 0)
            ref_entry(n, &e);
    } else {
        r = make_node(p, name, S_IFREG | (mode & 07777), c->uid, c->gid, &n);
        if (!r) {
            n->nlookup = 1;
            r = attach(n, fi);
            if (r) {
                dir_remove(p, name, len);
                inode_free(n);
            } else {
                fill_entry(n, &e);
            }
        }
    }
    pthread_rwlock_unlock(&g_ns);
    if (r) {
        fuse_reply_err(req, -r);
        return;
    }
    if (fuse_reply_create(req, &e, fi) != 0) {
        detach(H(fi));
        forget_one(n, 1);
    }
}

static void mfs_read(fuse_req_t req, fuse_ino_t ino, size_t size, off_t off, struct fuse_file_info *fi)
{
    inode_t *n = H(fi)->ino;
    if (off < 0) {
        fuse_reply_err(req, EINVAL);
        return;
    }
    pthread_rwlock_rdlock(&n->dlock);
    if (S_ISDIR(n->mode)) {
        pthread_rwlock_unlock(&n->dlock);
        fuse_reply_err(req, EISDIR);
        return;
    }
    if (off >= n->size || size == 0) {
        pthread_rwlock_unlock(&n->dlock);
        fuse_reply_buf(req, NULL, 0);
        return;
    }
    if ((off_t)size > n->size - off)
        size = (size_t)(n->size - off);
    size_t first = (size_t)off >> BLK_SHIFT;
    size_t nb = (((size_t)off + size - 1) >> BLK_SHIFT) - first + 1;
    struct iovec stackv[NVEC_STACK], *iov = stackv;
    if (nb > NVEC_STACK) {
        iov = malloc(nb * sizeof(*iov));
        if (!iov) {
            pthread_rwlock_unlock(&n->dlock);
            fuse_reply_err(req, ENOMEM);
            return;
        }
    }
    size_t done = 0;
    for (size_t i = 0; i < nb; i++) {
        size_t bi = first + i;
        size_t bo = i == 0 ? ((size_t)off & (BLK - 1)) : 0;
        size_t c = BLK - bo;
        if (c > size - done)
            c = size - done;
        char *b = bi < n->nblk_cap ? n->blocks[bi] : NULL;
        iov[i].iov_base = (b ? b : g_zero) + bo;
        iov[i].iov_len = c;
        done += c;
    }
    /* The reply is copied into the kernel before we drop the lock, so the
     * blocks cannot change or be freed underneath it. */
    fuse_reply_iov(req, iov, (int)nb);
    pthread_rwlock_unlock(&n->dlock);
    if (iov != stackv)
        free(iov);
}

/* Drain a spliced write payload from libfuse's pipe straight into the blocks
 * with one readv instead of fuse_buf_copy's read() per block. Returns bytes
 * copied or -errno; on full success marks src consumed (as fuse_buf_copy
 * would) so libfuse keeps reusing its pipe. */
static ssize_t pipe_readv(struct fuse_bufvec *src, struct iovec *iov, int cnt)
{
    int fd = src->buf[0].fd;
    size_t total = 0;
    while (cnt > 0) {
        ssize_t r = readv(fd, iov, cnt);
        if (r < 0) {
            if (errno == EINTR)
                continue;
            if (!total)
                return -errno;
            break;
        }
        if (r == 0)
            break;
        total += (size_t)r;
        while (cnt > 0 && (size_t)r >= iov->iov_len) {
            r -= (ssize_t)iov->iov_len;
            iov++;
            cnt--;
        }
        if (cnt > 0) {
            iov->iov_base = (char *)iov->iov_base + r;
            iov->iov_len -= (size_t)r;
        }
    }
    if (total == src->buf[0].size) {
        src->idx = 1;
        src->off = 0;
    } else {
        src->off = total;
    }
    return (ssize_t)total;
}

static void mfs_write_buf(fuse_req_t req, fuse_ino_t ino, struct fuse_bufvec *src, off_t off,
                          struct fuse_file_info *fi)
{
    handle_t *h = H(fi);
    inode_t *n = h->ino;
    size_t size = fuse_buf_size(src);
    if (off < 0) {
        fuse_reply_err(req, EINVAL);
        return;
    }
    /* A write that lands entirely inside the file on already-allocated blocks
     * changes neither size nor the block array, so it copies under the shared
     * data lock and does not stall concurrent reads of the same file. (The
     * kernel serializes writes per inode and keeps the target pages locked,
     * so no overlapping read is in flight.) */
    int excl = (h->flags & O_APPEND) != 0;
    if (!excl) {
        pthread_rwlock_rdlock(&n->dlock);
        excl = size == 0 || (uint64_t)off + size > (uint64_t)n->size;
        if (!excl) {
            size_t lb = ((size_t)off + size - 1) >> BLK_SHIFT;
            if (lb >= n->nblk_cap)
                excl = 1;
            for (size_t bi = (size_t)off >> BLK_SHIFT; !excl && bi <= lb; bi++)
                if (!n->blocks[bi])
                    excl = 1;
        }
        if (excl)
            pthread_rwlock_unlock(&n->dlock);
    }
    if (excl) {
        pthread_rwlock_wrlock(&n->dlock);
        if (h->flags & O_APPEND)
            off = n->size;
    }
    if (size == 0) {
        pthread_rwlock_unlock(&n->dlock);
        fuse_reply_write(req, 0);
        return;
    }
    if ((uint64_t)off + size > MAX_FILE) {
        pthread_rwlock_unlock(&n->dlock);
        fuse_reply_err(req, EFBIG);
        return;
    }
    size_t first = (size_t)off >> BLK_SHIFT;
    size_t nb = (((size_t)off + size - 1) >> BLK_SHIFT) - first + 1;
    union {
        struct fuse_bufvec v;
        char raw[sizeof(struct fuse_bufvec) + NVEC_STACK * sizeof(struct fuse_buf)];
    } sv;
    unsigned char freshv[NVEC_STACK + 1], *fresh = freshv;
    struct fuse_bufvec *dst = &sv.v;
    int err = ensure_cap(n, first + nb);
    if (!err && nb > NVEC_STACK) {
        dst = malloc(sizeof(struct fuse_bufvec) + nb * sizeof(struct fuse_buf));
        fresh = malloc(nb);
        if (!dst || !fresh) {
            free(dst == &sv.v ? NULL : dst);
            free(fresh == freshv ? NULL : fresh);
            dst = &sv.v;
            fresh = freshv;
            err = -ENOMEM;
        }
    }
    dst->count = 0;
    dst->idx = 0;
    dst->off = 0;
    size_t planned = 0, nfresh = 0;
    char *pre[NVEC_STACK];
    size_t npre = 0, kpre = 0;
    if (!err && excl && nb <= NVEC_STACK) {
        size_t need = 0;
        for (size_t i = 0; i < nb; i++)
            if (!n->blocks[first + i])
                need++;
        if (need > 1 && alloc_blocks(pre, need) == 0)
            npre = need;
    }
    for (size_t i = 0; !err && i < nb; i++) {
        size_t bi = first + i;
        size_t bo = i == 0 ? ((size_t)off & (BLK - 1)) : 0;
        size_t c = BLK - bo;
        if (c > size - planned)
            c = size - planned;
        char *b = n->blocks[bi];
        fresh[i] = 0;
        if (!b) {
            b = kpre < npre ? pre[kpre++] : alloc_block(&err);
            if (!b)
                break;
            if (bo)
                memset(b, 0, bo);
            if (bo + c < BLK)
                memset(b + bo + c, 0, BLK - bo - c);
            n->blocks[bi] = b;
            nfresh++;
            fresh[i] = 1;
        }
        struct fuse_buf *fb = &dst->buf[dst->count++];
        memset(fb, 0, sizeof(*fb));
        fb->mem = b + bo;
        fb->size = c;
        planned += c;
    }
    while (kpre < npre)
        free_block(pre[kpre++]);
    size_t done = 0;
    if (planned) {
        ssize_t res;
        if (src->count == 1 && src->idx == 0 && src->off == 0 &&
            (src->buf[0].flags & FUSE_BUF_IS_FD) && !(src->buf[0].flags & FUSE_BUF_FD_SEEK) &&
            src->buf[0].size == size && dst->count <= NVEC_STACK) {
            struct iovec iov[NVEC_STACK];
            for (size_t i = 0; i < dst->count; i++) {
                iov[i].iov_base = dst->buf[i].mem;
                iov[i].iov_len = dst->buf[i].size;
            }
            res = pipe_readv(src, iov, (int)dst->count);
        } else {
            res = fuse_buf_copy(dst, src, 0);
        }
        if (res < 0) {
            err = (int)res;
            res = 0;
        }
        done = (size_t)res;
        if (done < planned) {
            /* keep fresh blocks zero beyond what was actually copied */
            size_t pos = 0;
            for (size_t i = 0; i < dst->count; i++) {
                size_t c = dst->buf[i].size;
                if (fresh[i] && pos + c > done) {
                    size_t skip = done > pos ? done - pos : 0;
                    memset((char *)dst->buf[i].mem + skip, 0, c - skip);
                }
                pos += c;
            }
        }
    }
    if (done || nfresh) {
        struct timespec t;
        now(&t);
        pthread_rwlock_wrlock(&n->lock);
        n->nblk_alloc += nfresh;
        if (done) {
            if (off + (off_t)done > n->size)
                n->size = off + (off_t)done;
            n->mtime = n->ctime = t;
        }
        pthread_rwlock_unlock(&n->lock);
    }
    pthread_rwlock_unlock(&n->dlock);
    if (dst != &sv.v)
        free(dst);
    if (fresh != freshv)
        free(fresh);
    if (done)
        fuse_reply_write(req, done);
    else
        fuse_reply_err(req, err ? -err : EIO);
}

static void mfs_statfs(fuse_req_t req, fuse_ino_t ino)
{
    struct statvfs sv;
    memset(&sv, 0, sizeof(sv));
    size_t used = atomic_load(&g_used);
    size_t ni = atomic_load(&g_ninodes);
    sv.f_bsize = 4096;
    sv.f_frsize = 4096;
    sv.f_blocks = g_cap / 4096;
    sv.f_bfree = sv.f_bavail = used >= g_cap ? 0 : (g_cap - used) / 4096;
    sv.f_files = (fsfilcnt_t)1 << 32;
    sv.f_ffree = sv.f_favail = sv.f_files - ni;
    sv.f_namemax = NAME_MAX;
    fuse_reply_statfs(req, &sv);
}

static void mfs_flush(fuse_req_t req, fuse_ino_t ino, struct fuse_file_info *fi)
{
    fuse_reply_err(req, 0);
}

static void mfs_fsync(fuse_req_t req, fuse_ino_t ino, int datasync, struct fuse_file_info *fi)
{
    fuse_reply_err(req, 0);
}

static void mfs_release(fuse_req_t req, fuse_ino_t ino, struct fuse_file_info *fi)
{
    detach(H(fi));
    fuse_reply_err(req, 0);
}

static void mfs_opendir(fuse_req_t req, fuse_ino_t ino, struct fuse_file_info *fi)
{
    inode_t *n = I(ino);
    int r = S_ISDIR(n->mode) ? attach(n, fi) : -ENOTDIR;
    if (r) {
        fuse_reply_err(req, -r);
        return;
    }
    if (fuse_reply_open(req, fi) != 0)
        detach(H(fi));
}

/* Snapshot the directory listing into the handle (h->mu held). */
static int snap_build(handle_t *h)
{
    inode_t *n = h->ino;
    pthread_rwlock_rdlock(&g_ns);
    int live = n->nlink != 0;
    size_t cnt = 2, nbytes = 5;
    if (live) {
        cnt += n->nentries;
        for (size_t i = 0; i < n->nbuckets; i++)
            for (dent_t *e = n->buckets[i]; e; e = e->next)
                nbytes += e->len + 1;
    }
    snap_ent_t *ents = malloc(cnt * sizeof(*ents));
    char *names = malloc(nbytes);
    if (!ents || !names) {
        pthread_rwlock_unlock(&g_ns);
        free(ents);
        free(names);
        return -ENOMEM;
    }
    memcpy(names, ".\0..", 5);
    ents[0].ino = n->ino;
    ents[0].type = S_IFDIR;
    ents[0].nameoff = 0;
    /* a removed directory's parent may already be freed */
    ents[1].ino = (live && n->parent) ? n->parent->ino : n->ino;
    ents[1].type = S_IFDIR;
    ents[1].nameoff = 2;
    size_t k = 2, pos = 5;
    if (live) {
        for (size_t i = 0; i < n->nbuckets; i++) {
            for (dent_t *e = n->buckets[i]; e; e = e->next) {
                ents[k].ino = e->ino->ino;
                ents[k].type = e->ino->mode & S_IFMT;
                ents[k].nameoff = (uint32_t)pos;
                memcpy(names + pos, e->name, e->len + 1);
                pos += e->len + 1;
                k++;
            }
        }
    }
    pthread_rwlock_unlock(&g_ns);
    free(h->ents);
    free(h->names);
    h->ents = ents;
    h->names = names;
    h->nents = k;
    return 0;
}

static void mfs_readdir(fuse_req_t req, fuse_ino_t ino, size_t size, off_t off,
                        struct fuse_file_info *fi)
{
    handle_t *h = H(fi);
    pthread_mutex_lock(&h->mu);
    if (off == 0 || !h->ents) {
        int r = snap_build(h);
        if (r) {
            pthread_mutex_unlock(&h->mu);
            fuse_reply_err(req, -r);
            return;
        }
    }
    char *buf = malloc(size ? size : 1);
    if (!buf) {
        pthread_mutex_unlock(&h->mu);
        fuse_reply_err(req, ENOMEM);
        return;
    }
    size_t pos = 0;
    struct stat st;
    memset(&st, 0, sizeof(st));
    for (size_t i = off < 0 ? 0 : (size_t)off; i < h->nents; i++) {
        st.st_ino = h->ents[i].ino;
        st.st_mode = h->ents[i].type;
        size_t l = fuse_add_direntry(req, buf + pos, size - pos, h->names + h->ents[i].nameoff,
                                     &st, (off_t)(i + 1));
        if (l > size - pos)
            break;
        pos += l;
    }
    pthread_mutex_unlock(&h->mu);
    fuse_reply_buf(req, buf, pos);
    free(buf);
}

static void mfs_fallocate(fuse_req_t req, fuse_ino_t ino, int mode, off_t off, off_t len,
                          struct fuse_file_info *fi)
{
    inode_t *n = I(ino);
    int r = 0;
    if (mode & ~FALLOC_FL_KEEP_SIZE)
        r = EOPNOTSUPP;
    else if (off < 0 || len <= 0)
        r = EINVAL;
    else if ((uint64_t)off + (uint64_t)len > MAX_FILE)
        r = EFBIG;
    else if (!S_ISREG(n->mode))
        r = S_ISDIR(n->mode) ? EISDIR : ENODEV;
    if (!r) {
        pthread_rwlock_wrlock(&n->dlock);
        pthread_rwlock_wrlock(&n->lock);
        if (!(mode & FALLOC_FL_KEEP_SIZE) && off + len > n->size) {
            set_size(n, off + len);
            now(&n->ctime);
        }
        pthread_rwlock_unlock(&n->lock);
        pthread_rwlock_unlock(&n->dlock);
    }
    fuse_reply_err(req, r);
}

static void mfs_access(fuse_req_t req, fuse_ino_t ino, int mask)
{
    fuse_reply_err(req, 0);
}

static const struct fuse_lowlevel_ops mfs_ops = {
    .init = mfs_init,
    .lookup = mfs_lookup,
    .forget = mfs_forget,
    .forget_multi = mfs_forget_multi,
    .getattr = mfs_getattr,
    .setattr = mfs_setattr,
    .readlink = mfs_readlink,
    .mknod = mfs_mknod,
    .mkdir = mfs_mkdir,
    .symlink = mfs_symlink,
    .unlink = mfs_unlink,
    .rmdir = mfs_rmdir,
    .rename = mfs_rename,
    .link = mfs_link,
    .open = mfs_open,
    .create = mfs_create,
    .read = mfs_read,
    .write_buf = mfs_write_buf,
    .statfs = mfs_statfs,
    .flush = mfs_flush,
    .fsync = mfs_fsync,
    .release = mfs_release,
    .opendir = mfs_opendir,
    .readdir = mfs_readdir,
    .releasedir = mfs_release,
    .fsyncdir = mfs_fsync,
    .fallocate = mfs_fallocate,
    .access = mfs_access,
};

/* High-level-style options the harness passes; honored here directly. */
#define MOPT(t, f, v) { t, offsetof(struct mfs_opts, f), v }
static const struct fuse_opt mfs_optspec[] = {
    MOPT("attr_timeout=%lf", attr_timeout, 0),
    MOPT("entry_timeout=%lf", entry_timeout, 0),
    MOPT("negative_timeout=%lf", negative_timeout, 0),
    MOPT("kernel_cache", kernel_cache, 1),
    MOPT("direct_io", direct_io, 1),
    FUSE_OPT_KEY("use_ino", FUSE_OPT_KEY_DISCARD),
    FUSE_OPT_KEY("readdir_ino", FUSE_OPT_KEY_DISCARD),
    FUSE_OPT_KEY("hard_remove", FUSE_OPT_KEY_DISCARD),
    FUSE_OPT_END
};

int main(int argc, char *argv[])
{
    pthread_rwlockattr_init(&g_lockattr);
    pthread_rwlockattr_setkind_np(&g_lockattr, PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP);
    pthread_rwlock_init(&g_ns, &g_lockattr);

    mallopt(M_MMAP_THRESHOLD, 16 << 20);
    mallopt(M_TRIM_THRESHOLD, 64 << 20);

    if (getenv("MFS_NOPREFAULT"))
        g_prefault = 0;
    g_thp = getenv("MFS_NOTHP") == NULL;

    long pages = sysconf(_SC_PHYS_PAGES), psz = sysconf(_SC_PAGESIZE);
    if (pages > 0 && psz > 0)
        g_cap = (size_t)pages * (size_t)psz / 4 * 3;
    else
        g_cap = (size_t)4 << 30;

    g_root = inode_new(S_IFDIR | 0755, getuid(), getgid());
    if (!g_root)
        return 1;
    g_root->parent = g_root;

    /* Worker-pool tuning only (not a mount/caching option). Placed before
     * the caller's arguments so any explicit setting from the command line
     * wins. */
    static char *pre[] = {
        "-o", "max_idle_threads=64",
#if FUSE_USE_VERSION >= 312
        "-o", "max_threads=64",
#endif
    };
    int npre = (int)(sizeof(pre) / sizeof(pre[0]));
    char **av = malloc(sizeof(char *) * (size_t)(argc + npre + 1));
    if (!av)
        return 1;
    int ac = 0;
    av[ac++] = argc > 0 ? argv[0] : "fs_bin";
    for (int i = 0; i < npre; i++)
        av[ac++] = pre[i];
    for (int i = 1; i < argc; i++)
        av[ac++] = argv[i];
    av[ac] = NULL;

    struct fuse_args args = FUSE_ARGS_INIT(ac, av);
    struct fuse_cmdline_opts opts;
    struct fuse_session *se;
    int ret = 1;

    if (fuse_parse_cmdline(&args, &opts) != 0)
        return 1;
    if (opts.show_help) {
        printf("usage: %s [options] <mountpoint>\n\n", av[0]);
        fuse_cmdline_help();
        fuse_lowlevel_help();
        ret = 0;
        goto out1;
    }
    if (opts.show_version) {
        printf("FUSE library version %s\n", fuse_pkgversion());
        fuse_lowlevel_version();
        ret = 0;
        goto out1;
    }
    if (!opts.mountpoint) {
        fprintf(stderr, "usage: %s [options] <mountpoint>\n", av[0]);
        goto out1;
    }
    if (fuse_opt_parse(&args, &g_opt, mfs_optspec, NULL) == -1)
        goto out1;

    se = fuse_session_new(&args, &mfs_ops, sizeof(mfs_ops), NULL);
    if (!se)
        goto out1;
    if (fuse_set_signal_handlers(se) != 0)
        goto out2;
    if (fuse_session_mount(se, opts.mountpoint) != 0)
        goto out3;
    fuse_daemonize(opts.foreground);

    if (g_prefault) {
        pthread_t th;
        pthread_attr_t ta;
        pthread_attr_init(&ta);
        pthread_attr_setdetachstate(&ta, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&th, &ta, prefault_main, NULL) != 0)
            g_prefault = 0;
        pthread_attr_destroy(&ta);
    }

    if (opts.singlethread) {
        ret = fuse_session_loop(se);
    } else {
#if FUSE_USE_VERSION >= 312
        struct fuse_loop_config *cfg = fuse_loop_cfg_create();
        if (!cfg) {
            ret = 1;
        } else {
            fuse_loop_cfg_set_clone_fd(cfg, (unsigned)opts.clone_fd);
            fuse_loop_cfg_set_idle_threads(cfg, opts.max_idle_threads);
            fuse_loop_cfg_set_max_threads(cfg, opts.max_threads);
            ret = fuse_session_loop_mt(se, cfg);
            fuse_loop_cfg_destroy(cfg);
        }
#else
        struct fuse_loop_config cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.clone_fd = opts.clone_fd;
        cfg.max_idle_threads = opts.max_idle_threads;
        ret = fuse_session_loop_mt(se, &cfg);
#endif
    }
    fuse_session_unmount(se);
out3:
    fuse_remove_signal_handlers(se);
out2:
    fuse_session_destroy(se);
out1:
    free(opts.mountpoint);
    fuse_opt_free_args(&args);
    return ret ? 1 : 0;
}
