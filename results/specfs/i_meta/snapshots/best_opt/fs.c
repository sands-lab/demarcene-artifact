/*
 * In-memory POSIX filesystem over FUSE (libfuse3 low-level API).
 *
 * Node ids handed to the kernel are node pointers (root = FUSE_ROOT_ID).
 * A node is freed once nlink == 0 and nlookup == 0, so any node id the
 * kernel sends us refers to live memory. Open files and directories are
 * pinned by the kernel's lookup reference; handles carry no state and all
 * I/O is addressed by node id.
 *
 * Locking: every node has a writer-preferring rwlock protecting its
 * attributes, file data and (for directories) its entry table.
 *   - Lock order is parent directory before child. Acquisition spins
 *     briefly on trylock before blocking.
 *   - Cross-directory renames serialize on rename_mx and take both
 *     directory locks with a trylock/back-off, so they never block while
 *     holding one of them; the tree shape (parent pointers of live dirs)
 *     only changes under rename_mx.
 *   - nlookup is atomic: it may be raised under a read lock
 *     (the caller already pins the node), but the decision to free is
 *     made under the write lock.
 */
#ifndef FUSE_USE_VERSION
#define FUSE_USE_VERSION 31
#endif
#include <fuse_lowlevel.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <sched.h>
#include <stddef.h>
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
#define READ_STACK 65536

struct node;

typedef struct dent {
    struct dent *next;
    struct node *node;
    uint64_t seq;     /* stable readdir position within the directory */
    uint32_t slot;    /* index in the directory's ord array */
    uint32_t hash;
    uint32_t len;
    char name[];
} dent;

/* Entries in insertion (seq) order; removed entries leave a NULL d. */
typedef struct oslot { uint64_t seq; dent *d; } oslot;

typedef struct node {
    pthread_rwlock_t lk;
    uint64_t ino;
    uint64_t nlookup;
    mode_t mode;
    nlink_t nlink;
    uid_t uid;
    gid_t gid;
    dev_t rdev;
    off_t size;
    struct timespec atime, mtime, ctime;
    union {
        struct { char *data; size_t cap; } f;
        struct {
            dent **b; uint32_t nb, cnt; struct node *parent;
            oslot *ord; uint32_t olen, ocap, tomb; uint64_t next_seq;
        } d;
        struct { char *target; } l;
    } u;
} node;

/* readdir offsets: 1 = after ".", 2 = after "..", seq + 1 = after entry. */
#define FIRST_SEQ 3

struct timeouts { double attr, entry, neg; };
static struct timeouts tmo = { 1.0, 1.0, 0.0 };
static const struct fuse_opt tmo_opts[] = {
    { "attr_timeout=%lf", offsetof(struct timeouts, attr), 0 },
    { "entry_timeout=%lf", offsetof(struct timeouts, entry), 0 },
    { "negative_timeout=%lf", offsetof(struct timeouts, neg), 0 },
    FUSE_OPT_END
};

static pthread_rwlockattr_t lkattr;
static pthread_mutex_t rename_mx = PTHREAD_MUTEX_INITIALIZER;
static node *root;
static uint64_t mem_limit;
static uint64_t inode_limit;
static int no_open;   /* answer OPEN with ENOSYS (set in init) */
static int no_opendir; /* answer OPENDIR with ENOSYS (set in init) */
/* Hot shared counters live on their own cache lines. */
#define CL __attribute__((aligned(64)))
static uint64_t next_ino CL = 1;
static uint64_t mem_used CL;   /* bytes of file data / symlink targets */
static uint64_t inode_count CL;

#define INO_BATCH 1024
static __thread uint64_t ino_cur, ino_end;

/* ---------- helpers ---------- */

#define LD(x) __atomic_load_n(&(x), __ATOMIC_RELAXED)
#define ST(x, v) __atomic_store_n(&(x), (v), __ATOMIC_RELAXED)
#define INC(x, v) __atomic_add_fetch(&(x), (v), __ATOMIC_RELAXED)
#define DEC(x, v) __atomic_sub_fetch(&(x), (v), __ATOMIC_RELAXED)

static inline void now(struct timespec *ts) { clock_gettime(CLOCK_REALTIME, ts); }

static inline uint32_t hash_name(const char *s, size_t len)
{
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; i++) { h ^= (unsigned char)s[i]; h *= 16777619u; }
    return h;
}

static int mem_reserve(uint64_t n)
{
    if (INC(mem_used, n) > mem_limit) {
        DEC(mem_used, n);
        return -1;
    }
    return 0;
}
static inline void mem_release(uint64_t n) { DEC(mem_used, n); }

static inline node *N(fuse_ino_t ino) { return ino == FUSE_ROOT_ID ? root : (node *)(uintptr_t)ino; }
static inline fuse_ino_t ID(node *n) { return n == root ? FUSE_ROOT_ID : (fuse_ino_t)(uintptr_t)n; }

#if defined(__x86_64__) || defined(__i386__)
#define CPU_RELAX() __asm__ __volatile__("pause" ::: "memory")
#elif defined(__aarch64__)
#define CPU_RELAX() __asm__ __volatile__("yield" ::: "memory")
#else
#define CPU_RELAX() __asm__ __volatile__("" ::: "memory")
#endif
/* Critical sections are sub-microsecond: spin briefly before sleeping in
 * the futex, which would otherwise add a wakeup to the tail latency. */
#define LOCK_SPIN 128

static inline void wrlock(node *n)
{
    for (int i = 0; i < LOCK_SPIN; i++) {
        if (pthread_rwlock_trywrlock(&n->lk) == 0) return;
        CPU_RELAX();
    }
    pthread_rwlock_wrlock(&n->lk);
}
static inline void rdlock(node *n)
{
    for (int i = 0; i < LOCK_SPIN; i++) {
        if (pthread_rwlock_tryrdlock(&n->lk) == 0) return;
        CPU_RELAX();
    }
    pthread_rwlock_rdlock(&n->lk);
}
static inline void unlock(node *n) { pthread_rwlock_unlock(&n->lk); }

/* Two children of locked dirs: hard links can make the same pair siblings
 * in several directories, so take them in address order. */
static inline void wrlock2(node *a, node *b)
{
    if (a > b) { node *x = a; a = b; b = x; }
    wrlock(a);
    wrlock(b);
}

/* Caller holds n's write lock. */
static inline int dead(node *n)
{
    return n != root && n->nlink == 0 && LD(n->nlookup) == 0;
}

static inline int is_dot(const char *name, size_t len)
{
    return (len == 1 && name[0] == '.') || (len == 2 && name[0] == '.' && name[1] == '.');
}

static node *new_node(fuse_req_t req, mode_t mode)
{
    if (INC(inode_count, 1) > inode_limit) {
        DEC(inode_count, 1);
        errno = ENOSPC;
        return NULL;
    }
    node *n = calloc(1, sizeof(*n));
    if (!n) { DEC(inode_count, 1); errno = ENOMEM; return NULL; }
    if (S_ISDIR(mode)) {
        n->u.d.nb = 8;
        n->u.d.b = calloc(n->u.d.nb, sizeof(dent *));
        if (!n->u.d.b) {
            free(n);
            DEC(inode_count, 1);
            errno = ENOMEM;
            return NULL;
        }
        n->u.d.next_seq = FIRST_SEQ;
        n->nlink = 2;
    } else {
        n->nlink = 1;
    }
    pthread_rwlock_init(&n->lk, &lkattr);
    if (ino_cur == ino_end) {
        ino_cur = INC(next_ino, INO_BATCH) - INO_BATCH;
        ino_end = ino_cur + INO_BATCH;
    }
    n->ino = ino_cur++;
    n->mode = mode;
    if (req) {
        const struct fuse_ctx *c = fuse_req_ctx(req);
        n->uid = c->uid;
        n->gid = c->gid;
    } else {
        n->uid = getuid();
        n->gid = getgid();
    }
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
        free(n->u.d.ord);
    } else if (S_ISLNK(n->mode)) {
        mem_release(n->size);
        free(n->u.l.target);
    }
    pthread_rwlock_destroy(&n->lk);
    free(n);
    DEC(inode_count, 1);
}

/* Drop kernel lookups; free if nothing references n. */
static void unref(node *n, uint64_t lookups)
{
    wrlock(n);
    DEC(n->nlookup, lookups);
    int f = dead(n);
    unlock(n);
    if (f) free_node(n);
}

/* ---------- directory hash table (dir lock held) ---------- */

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

/* Squeeze out removed slots; seqs (and so readdir offsets) are unchanged. */
static void ord_compact(node *d)
{
    oslot *o = d->u.d.ord;
    uint32_t k = 0;
    for (uint32_t i = 0; i < d->u.d.olen; i++) {
        if (!o[i].d) continue;
        o[k] = o[i];
        o[k].d->slot = k;
        k++;
    }
    d->u.d.olen = k;
    d->u.d.tomb = 0;
}

/* Make room for one dir_insert. */
static int ord_reserve(node *d)
{
    if (d->u.d.olen < d->u.d.ocap) return 0;
    if (d->u.d.tomb && d->u.d.tomb >= d->u.d.olen / 2) { ord_compact(d); return 0; }
    uint32_t nc = d->u.d.ocap ? d->u.d.ocap * 2 : 8;
    oslot *o = nc < (1u << 30) ? realloc(d->u.d.ord, (size_t)nc * sizeof(*o)) : NULL;
    if (!o) {
        if (d->u.d.tomb) { ord_compact(d); return 0; }
        return -ENOMEM;
    }
    d->u.d.ord = o;
    d->u.d.ocap = nc;
    return 0;
}

/* Never fails once ord_reserve succeeded: hash growth is best effort. */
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
    e->seq = d->u.d.next_seq++;
    e->slot = d->u.d.olen;
    d->u.d.ord[d->u.d.olen++] = (oslot){ e->seq, e };
}

static void dir_unlink_dent(node *d, dent **pp)
{
    dent *e = *pp;
    *pp = e->next;
    d->u.d.cnt--;
    d->u.d.ord[e->slot].d = NULL;
    d->u.d.tomb++;
    if (d->u.d.tomb > 64 && d->u.d.tomb > d->u.d.olen / 2) ord_compact(d);
    free(e);
}

static inline void touch_dir(node *d, const struct timespec *t)
{
    d->mtime = d->ctime = *t;
}

/* Is a an ancestor of (or equal to) d? Caller holds rename_mx and d's lock. */
static int is_ancestor(node *a, node *d)
{
    for (node *p = d; p; p = LD(p->u.d.parent))
        if (p == a) return 1;
    return 0;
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

/* ---------- attributes ---------- */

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

/* Caller holds n's lock. */
static void fill_entry(node *n, struct fuse_entry_param *e)
{
    memset(e, 0, sizeof(*e));
    e->ino = ID(n);
    e->generation = n->ino;
    fill_stat(n, &e->attr);
    e->attr_timeout = tmo.attr;
    e->entry_timeout = tmo.entry;
}

static void reply_entry(fuse_req_t req, node *n, struct fuse_entry_param *e)
{
    /* Kernel did not take the reference if the request was interrupted. */
    if (fuse_reply_entry(req, e) == -ENOENT) unref(n, 1);
}

/* ---------- operations ---------- */

/*
 * Zero-message opens: once OPEN fails with ENOSYS the kernel treats opens
 * of regular files as successful without asking us and stops sending
 * RELEASE, saving two round trips per open/close. That is only sound when
 * O_TRUNC reaches us as a setattr, i.e. without atomic O_TRUNC.
 * CREATE is left unimplemented for the same reason: on ENOSYS the kernel
 * does open(O_CREAT) as MKNOD plus a message-less open, so new files are
 * never RELEASEd either. O_EXCL and the existing-name case are resolved by
 * the VFS under the exclusive parent lock it holds for O_CREAT.
 * Likewise OPENDIR answers ENOSYS when the kernel supports it, dropping the
 * OPENDIR/RELEASEDIR pair from every listing; readdir is stateless.
 *
 * AUTO_INVAL_DATA is dropped: with attr_timeout=0 it makes every read()
 * and every listing start with a GETATTR, and our own writes (which bump
 * mtime) then flush the very pages they just filled. Every change to the
 * tree goes through this mount, so the kernel already keeps page and
 * directory caches coherent: writes update cached pages, size changes
 * truncate them, and namespace ops bump the directory cache version.
 * Reads past the cached size still revalidate i_size with a GETATTR.
 *
 * Page-cache reads reach us as background (readahead) requests, which the
 * kernel caps at max_background (default 12): with 16 concurrent readers
 * some would queue in the kernel behind others. Raise the cap so they don't.
 */
static void ll_init(void *userdata, struct fuse_conn_info *conn)
{
    conn->max_background = 128;
    conn->congestion_threshold = 96;
    conn->want &= ~(FUSE_CAP_ATOMIC_O_TRUNC | FUSE_CAP_AUTO_INVAL_DATA);
    no_open = !(conn->want & FUSE_CAP_ATOMIC_O_TRUNC);
#ifdef FUSE_CAP_NO_OPENDIR_SUPPORT
    if (conn->capable & FUSE_CAP_NO_OPENDIR_SUPPORT) {
        conn->want |= FUSE_CAP_NO_OPENDIR_SUPPORT;
        no_opendir = 1;
    }
#endif
}

static void ll_lookup(fuse_req_t req, fuse_ino_t parent, const char *name)
{
    node *p = N(parent), *n;
    size_t len = strlen(name);
    struct fuse_entry_param e;
    if (len > NAME_MAX) { fuse_reply_err(req, ENAMETOOLONG); return; }
    rdlock(p);
    if (!S_ISDIR(p->mode)) { unlock(p); fuse_reply_err(req, ENOTDIR); return; }
    if (is_dot(name, len)) {
        n = (len == 1 || !p->u.d.parent) ? p : p->u.d.parent;
        /* p (read-locked, so still linked) pins its parent. */
        INC(n->nlookup, 1);
        if (n == p) {
            fill_entry(p, &e);
            unlock(p);
        } else {
            unlock(p);
            rdlock(n);
            fill_entry(n, &e);
            unlock(n);
        }
        reply_entry(req, n, &e);
        return;
    }
    dent *d = dir_find(p, name, len);
    if (!d) {
        unlock(p);
        if (tmo.neg > 0) {
            memset(&e, 0, sizeof(e));
            e.entry_timeout = tmo.neg;
            fuse_reply_entry(req, &e);
        } else {
            fuse_reply_err(req, ENOENT);
        }
        return;
    }
    n = d->node;
    rdlock(n);
    INC(n->nlookup, 1);
    fill_entry(n, &e);
    unlock(n);
    unlock(p);
    reply_entry(req, n, &e);
}

static void ll_forget(fuse_req_t req, fuse_ino_t ino, uint64_t nlookup)
{
    unref(N(ino), nlookup);
    fuse_reply_none(req);
}

static void ll_forget_multi(fuse_req_t req, size_t count, struct fuse_forget_data *f)
{
    for (size_t i = 0; i < count; i++)
        unref(N(f[i].ino), f[i].nlookup);
    fuse_reply_none(req);
}

static void ll_getattr(fuse_req_t req, fuse_ino_t ino, struct fuse_file_info *fi)
{
    node *n = N(ino);
    struct stat st;
    rdlock(n);
    fill_stat(n, &st);
    unlock(n);
    fuse_reply_attr(req, &st, tmo.attr);
}

static void ll_setattr(fuse_req_t req, fuse_ino_t ino, struct stat *attr, int to_set,
                       struct fuse_file_info *fi)
{
    node *n = N(ino);
    struct stat st;
    struct timespec t;
    int r = 0;
    if ((to_set & FUSE_SET_ATTR_SIZE) && !S_ISREG(n->mode)) {
        fuse_reply_err(req, S_ISDIR(n->mode) ? EISDIR : EINVAL);
        return;
    }
    now(&t);
    wrlock(n);
    if (to_set & FUSE_SET_ATTR_SIZE) {
        r = set_size(n, attr->st_size);
        if (r) goto out;
    }
    if (to_set & FUSE_SET_ATTR_MODE) n->mode = (n->mode & S_IFMT) | (attr->st_mode & 07777);
    if (to_set & FUSE_SET_ATTR_UID) n->uid = attr->st_uid;
    if (to_set & FUSE_SET_ATTR_GID) n->gid = attr->st_gid;
    if (to_set & FUSE_SET_ATTR_ATIME_NOW) n->atime = t;
    else if (to_set & FUSE_SET_ATTR_ATIME) n->atime = attr->st_atim;
    if (to_set & FUSE_SET_ATTR_MTIME_NOW) n->mtime = t;
    else if (to_set & FUSE_SET_ATTR_MTIME) n->mtime = attr->st_mtim;
    n->ctime = t;
    fill_stat(n, &st);
out:
    unlock(n);
    if (r) fuse_reply_err(req, -r);
    else fuse_reply_attr(req, &st, tmo.attr);
}

static void ll_readlink(fuse_req_t req, fuse_ino_t ino)
{
    node *n = N(ino);
    /* Type and target are immutable for the node's lifetime. */
    if (!S_ISLNK(n->mode)) fuse_reply_err(req, EINVAL);
    else fuse_reply_readlink(req, n->u.l.target);
}

/*
 * The new node and its entry are allocated before taking the parent lock
 * so concurrent creates in one directory only serialize on the insert.
 * Allocation errors are reported only after the namespace checks pass.
 */
static void make_node(fuse_req_t req, fuse_ino_t parent, const char *name, mode_t mode,
                      dev_t rdev, const char *link)
{
    node *p = N(parent), *nn, *n = NULL;
    dent *ne = NULL;
    size_t len = strlen(name), tlen = 0;
    struct fuse_entry_param e;
    struct timespec t;
    int r = 0, aerr = 0;
    if (len > NAME_MAX) { fuse_reply_err(req, ENAMETOOLONG); return; }
    if (link) {
        tlen = strlen(link);
        if (tlen >= PATH_MAX) { fuse_reply_err(req, ENAMETOOLONG); return; }
    }
    nn = new_node(req, mode);
    if (!nn) {
        aerr = -errno;
    } else {
        nn->rdev = rdev;
        if (link) {
            if (mem_reserve(tlen + 1)) {
                aerr = -ENOSPC;
            } else if (!(nn->u.l.target = malloc(tlen + 1))) {
                mem_release(tlen + 1);
                aerr = -ENOMEM;
            } else {
                memcpy(nn->u.l.target, link, tlen + 1);
                nn->size = tlen;
                mem_release(1); /* free_node releases ->size bytes */
            }
        }
        if (!aerr && !(ne = dent_new(name, len, nn))) aerr = -ENOMEM;
        if (aerr) { free_node(nn); nn = NULL; }
    }
    wrlock(p);
    if (!S_ISDIR(p->mode)) { r = -ENOTDIR; goto out; }
    if (p->nlink == 0) { r = -ENOENT; goto out; }
    if (is_dot(name, len)) { r = -EEXIST; goto out; }
    if (dir_find(p, name, len)) { r = -EEXIST; goto out; }
    if (aerr) { r = aerr; goto out; }
    if ((r = ord_reserve(p))) goto out;
    n = nn;
    nn = NULL;
    if (S_ISDIR(mode)) {
        n->u.d.parent = p;
        p->nlink++;
    }
    n->nlookup = 1;
    fill_entry(n, &e);
    dir_insert(p, ne);
    ne = NULL;
    t = n->mtime;
    touch_dir(p, &t);
out:
    unlock(p);
    if (nn) { free(ne); free_node(nn); }
    if (r) { fuse_reply_err(req, -r); return; }
    reply_entry(req, n, &e);
}

static void ll_mknod(fuse_req_t req, fuse_ino_t parent, const char *name, mode_t mode, dev_t rdev)
{
    if ((mode & S_IFMT) == 0) mode |= S_IFREG;
    if (S_ISDIR(mode) || S_ISLNK(mode)) { fuse_reply_err(req, EINVAL); return; }
    make_node(req, parent, name, (mode & S_IFMT) | (mode & 07777), rdev, NULL);
}

static void ll_mkdir(fuse_req_t req, fuse_ino_t parent, const char *name, mode_t mode)
{
    make_node(req, parent, name, S_IFDIR | (mode & 07777), 0, NULL);
}

static void ll_symlink(fuse_req_t req, const char *link, fuse_ino_t parent, const char *name)
{
    make_node(req, parent, name, S_IFLNK | 0777, 0, link);
}

static void remove_entry(fuse_req_t req, fuse_ino_t parent, const char *name, int want_dir)
{
    node *p = N(parent), *n = NULL;
    size_t len = strlen(name);
    struct timespec t;
    int r = 0, dofree = 0;
    if (len > NAME_MAX) { fuse_reply_err(req, ENAMETOOLONG); return; }
    if (len == 1 && name[0] == '.') { fuse_reply_err(req, EINVAL); return; }
    if (len == 2 && name[0] == '.' && name[1] == '.') {
        fuse_reply_err(req, want_dir ? ENOTEMPTY : EISDIR);
        return;
    }
    wrlock(p);
    if (!S_ISDIR(p->mode)) { r = -ENOTDIR; goto out; }
    dent **pp = dir_findp(p, name, len, hash_name(name, len));
    if (!pp) { r = -ENOENT; goto out; }
    n = (*pp)->node;
    wrlock(n);
    if (want_dir) {
        if (!S_ISDIR(n->mode)) r = -ENOTDIR;
        else if (n->u.d.cnt) r = -ENOTEMPTY;
    } else if (S_ISDIR(n->mode)) {
        r = -EISDIR;
    }
    if (!r) {
        dir_unlink_dent(p, pp);
        if (want_dir) {
            n->nlink = 0;
            ST(n->u.d.parent, (node *)NULL);
            p->nlink--;
        } else {
            n->nlink--;
        }
        now(&t);
        n->ctime = t;
        touch_dir(p, &t);
        dofree = dead(n);
    }
    unlock(n);
out:
    unlock(p);
    if (dofree) free_node(n);
    fuse_reply_err(req, -r);
}

static void ll_unlink(fuse_req_t req, fuse_ino_t parent, const char *name)
{
    remove_entry(req, parent, name, 0);
}

static void ll_rmdir(fuse_req_t req, fuse_ino_t parent, const char *name)
{
    remove_entry(req, parent, name, 1);
}

static void ll_link(fuse_req_t req, fuse_ino_t ino, fuse_ino_t newparent, const char *newname)
{
    node *n = N(ino), *p = N(newparent);
    size_t len = strlen(newname);
    struct fuse_entry_param e;
    struct timespec t;
    int r = 0;
    if (len > NAME_MAX) { fuse_reply_err(req, ENAMETOOLONG); return; }
    if (S_ISDIR(n->mode)) { fuse_reply_err(req, EPERM); return; }
    wrlock(p);
    if (!S_ISDIR(p->mode)) { r = -ENOTDIR; goto out; }
    if (p->nlink == 0) { r = -ENOENT; goto out; }
    if (is_dot(newname, len) || dir_find(p, newname, len)) { r = -EEXIST; goto out; }
    if ((r = ord_reserve(p))) goto out;
    dent *d = dent_new(newname, len, n);
    if (!d) { r = -ENOMEM; goto out; }
    wrlock(n);
    if (n->nlink == 0) {
        unlock(n);
        free(d);
        r = -ENOENT;
        goto out;
    }
    now(&t);
    n->nlink++;
    n->ctime = t;
    INC(n->nlookup, 1);
    fill_entry(n, &e);
    unlock(n);
    dir_insert(p, d);
    touch_dir(p, &t);
out:
    unlock(p);
    if (r) fuse_reply_err(req, -r);
    else reply_entry(req, n, &e);
}

static void ll_rename(fuse_req_t req, fuse_ino_t parent, const char *name,
                      fuse_ino_t newparent, const char *newname, unsigned int flags)
{
    node *sp = N(parent), *dp = N(newparent), *sno, *dno = NULL;
    size_t sl = strlen(name), dl = strlen(newname);
    int r = 0, dofree = 0, cross = sp != dp;
    struct timespec t;
    if (flags & ~(RENAME_NOREPLACE | RENAME_EXCHANGE)) { fuse_reply_err(req, EINVAL); return; }
    if ((flags & RENAME_NOREPLACE) && (flags & RENAME_EXCHANGE)) { fuse_reply_err(req, EINVAL); return; }
    if (sl > NAME_MAX || dl > NAME_MAX) { fuse_reply_err(req, ENAMETOOLONG); return; }
    if (is_dot(name, sl) || is_dot(newname, dl)) { fuse_reply_err(req, EINVAL); return; }

    if (cross) {
        pthread_mutex_lock(&rename_mx);
        node *a = sp, *b = dp;
        for (;;) {
            wrlock(a);
            if (pthread_rwlock_trywrlock(&b->lk) == 0) break;
            unlock(a);
            sched_yield();
            node *x = a; a = b; b = x;
        }
    } else {
        wrlock(sp);
    }
    if (!S_ISDIR(sp->mode) || !S_ISDIR(dp->mode)) { r = -ENOTDIR; goto out; }
    dent **spp = dir_findp(sp, name, sl, hash_name(name, sl));
    if (!spp) { r = -ENOENT; goto out; }
    if (dp->nlink == 0) { r = -ENOENT; goto out; }
    sno = (*spp)->node;
    dent **dpp = dir_findp(dp, newname, dl, hash_name(newname, dl));
    dno = dpp ? (*dpp)->node : NULL;
    int sdir = S_ISDIR(sno->mode);

    if (flags & RENAME_EXCHANGE) {
        if (!dno) { r = -ENOENT; goto out; }
        if (sno == dno) goto out;
        int ddir = S_ISDIR(dno->mode);
        if (cross) {
            if (sdir && is_ancestor(sno, dp)) { r = -EINVAL; goto out; }
            if (ddir && is_ancestor(dno, sp)) { r = -EINVAL; goto out; }
        }
        wrlock2(sno, dno);
        (*spp)->node = dno;
        (*dpp)->node = sno;
        if (cross) {
            if (sdir) ST(sno->u.d.parent, dp);
            if (ddir) ST(dno->u.d.parent, sp);
            sp->nlink += ddir - sdir;
            dp->nlink += sdir - ddir;
        }
        now(&t);
        sno->ctime = dno->ctime = t;
        touch_dir(sp, &t);
        touch_dir(dp, &t);
        unlock(dno);
        unlock(sno);
        dno = NULL;
        goto out;
    }

    if (dno) {
        if (sno == dno) { dno = NULL; goto out; }   /* same file (incl. rename(p,p)) */
        if (flags & RENAME_NOREPLACE) { r = -EEXIST; goto out; }
    }
    if (cross && sdir && is_ancestor(sno, dp)) { r = -EINVAL; goto out; }
    dent *ne = NULL;
    if (dno) {
        if (sdir) {
            if (!S_ISDIR(dno->mode)) { r = -ENOTDIR; goto out; }
        } else if (S_ISDIR(dno->mode)) {
            r = -EISDIR;
            goto out;
        }
        if (dno == sp) { r = -ENOTEMPTY; goto out; }
    } else {
        if ((r = ord_reserve(dp))) goto out;
        ne = dent_new(newname, dl, sno);
        if (!ne) { r = -ENOMEM; goto out; }
    }
    if (dno) {
        wrlock2(sno, dno);
        if (S_ISDIR(dno->mode) && dno->u.d.cnt) {
            unlock(dno);
            unlock(sno);
            dno = NULL;
            r = -ENOTEMPTY;
            goto out;
        }
    } else {
        wrlock(sno);
    }
    now(&t);
    if (dno) {
        /* Atomically repoint destination entry, then drop source entry. */
        (*dpp)->node = sno;
        dir_unlink_dent(sp, spp);
        if (S_ISDIR(dno->mode)) {
            dno->nlink = 0;
            ST(dno->u.d.parent, (node *)NULL);
            dp->nlink--;
        } else {
            dno->nlink--;
        }
        dno->ctime = t;
        dofree = dead(dno);
        unlock(dno);
    } else {
        /* Unlink first: an insert may rehash and invalidate spp. */
        dir_unlink_dent(sp, spp);
        dir_insert(dp, ne);
    }
    if (sdir && cross) {
        ST(sno->u.d.parent, dp);
        sp->nlink--;
        dp->nlink++;
    }
    sno->ctime = t;
    unlock(sno);
    touch_dir(sp, &t);
    touch_dir(dp, &t);
out:
    if (cross) {
        unlock(dp);
        unlock(sp);
        pthread_mutex_unlock(&rename_mx);
    } else {
        unlock(sp);
    }
    if (dofree) free_node(dno);
    fuse_reply_err(req, -r);
}

static void ll_open(fuse_req_t req, fuse_ino_t ino, struct fuse_file_info *fi)
{
    node *n = N(ino);
    int acc = fi->flags & O_ACCMODE, r = 0;
    if (S_ISDIR(n->mode) && (acc != O_RDONLY || (fi->flags & O_TRUNC))) {
        fuse_reply_err(req, EISDIR);
        return;
    }
    if (no_open) {
        /* Success without a handle; O_TRUNC arrives as a separate setattr. */
        fuse_reply_err(req, ENOSYS);
        return;
    }
    if ((fi->flags & O_TRUNC) && acc != O_RDONLY && S_ISREG(n->mode)) {
        wrlock(n);
        r = set_size(n, 0);
        unlock(n);
        if (r) { fuse_reply_err(req, -r); return; }
    }
    fi->fh = (uint64_t)(uintptr_t)n;
    fuse_reply_open(req, fi);
}

static void ll_read(fuse_req_t req, fuse_ino_t ino, size_t size, off_t off,
                    struct fuse_file_info *fi)
{
    node *n = N(ino);
    if (off < 0) { fuse_reply_err(req, EINVAL); return; }
    if (S_ISDIR(n->mode)) { fuse_reply_err(req, EISDIR); return; }
    rdlock(n);
    if (off >= n->size) {
        unlock(n);
        fuse_reply_buf(req, NULL, 0);
        return;
    }
    size_t avail = n->size - off;
    if (size > avail) size = avail;
    if (size <= READ_STACK) {
        char b[READ_STACK];
        memcpy(b, n->u.f.data + off, size);
        unlock(n);
        fuse_reply_buf(req, b, size);
    } else {
        fuse_reply_buf(req, n->u.f.data + off, size);
        unlock(n);
    }
}

static void ll_write(fuse_req_t req, fuse_ino_t ino, const char *buf, size_t size, off_t off,
                     struct fuse_file_info *fi)
{
    node *n = N(ino);
    if (S_ISDIR(n->mode)) { fuse_reply_err(req, EISDIR); return; }
    if (off < 0) { fuse_reply_err(req, EINVAL); return; }
    if (size > INT_MAX) size = INT_MAX & ~(size_t)(BLKSZ - 1);
    int r = 0;
    wrlock(n);
    if (fi->flags & O_APPEND) off = n->size;
    if (size == 0) goto out;
    if ((uint64_t)off + size > mem_limit) { r = -EFBIG; goto out; }
    size_t end = (size_t)off + size;
    r = ensure_cap(n, end);
    if (r) goto out;
    if (off > n->size) memset(n->u.f.data + n->size, 0, off - n->size);
    memcpy(n->u.f.data + off, buf, size);
    if ((off_t)end > n->size) n->size = end;
    now(&n->mtime);
    n->ctime = n->mtime;
out:
    unlock(n);
    if (r) fuse_reply_err(req, -r);
    else fuse_reply_write(req, size);
}

static void ll_statfs(fuse_req_t req, fuse_ino_t ino)
{
    struct statvfs s;
    memset(&s, 0, sizeof(s));
    uint64_t used = LD(mem_used);
    uint64_t ic = LD(inode_count);
    s.f_bsize = BLKSZ;
    s.f_frsize = BLKSZ;
    s.f_blocks = mem_limit / BLKSZ;
    s.f_bfree = s.f_bavail = used >= mem_limit ? 0 : (mem_limit - used) / BLKSZ;
    s.f_files = inode_limit;
    s.f_ffree = s.f_favail = ic >= inode_limit ? 0 : inode_limit - ic;
    s.f_namemax = NAME_MAX;
    fuse_reply_statfs(req, &s);
}

/*
 * flush/fsync/fsyncdir are deliberately not implemented: data is volatile
 * and always current, and on the first ENOSYS the kernel records
 * no_flush/no_fsync and completes close()/fsync() with 0 locally, saving a
 * synchronous round trip on every close of a small file.
 */

/* Regular files are pinned by the kernel's lookup reference while open
 * (FORGET only follows inode eviction), so handles carry no state. */
static void ll_release(fuse_req_t req, fuse_ino_t ino, struct fuse_file_info *fi)
{
    fuse_reply_err(req, 0);
}

static void ll_opendir(fuse_req_t req, fuse_ino_t ino, struct fuse_file_info *fi)
{
    node *n = N(ino);
    if (!S_ISDIR(n->mode)) { fuse_reply_err(req, ENOTDIR); return; }
    if (no_opendir) { fuse_reply_err(req, ENOSYS); return; }
    fi->fh = 0;
    fuse_reply_open(req, fi);
}

/*
 * Stateless: the offset names a position in the directory's seq order, so
 * a listing split over several calls returns every entry that stays in
 * place exactly once, whatever is created or removed in between. Like open
 * files, an open directory is pinned by the kernel's lookup reference.
 */
static void ll_readdir(fuse_req_t req, fuse_ino_t ino, size_t size, off_t off,
                       struct fuse_file_info *fi)
{
    node *n = N(ino);
    if (!S_ISDIR(n->mode)) { fuse_reply_err(req, ENOTDIR); return; }
    char sbuf[16384];
    char *buf = size <= sizeof(sbuf) ? sbuf : malloc(size);
    if (!buf) { fuse_reply_err(req, ENOMEM); return; }
    struct stat st;
    memset(&st, 0, sizeof(st));
    st.st_mode = S_IFDIR;
    size_t pos = 0, sz;
    uint64_t want = off < FIRST_SEQ ? FIRST_SEQ : (uint64_t)off;
    uint32_t lo = 0, hi;
    rdlock(n);
    if (off < 1) {
        st.st_ino = n->ino;
        sz = fuse_add_direntry(req, buf + pos, size - pos, ".", &st, 1);
        if (sz > size - pos) goto done;
        pos += sz;
    }
    if (off < 2) {
        node *par = n->u.d.parent;
        st.st_ino = par ? par->ino : n->ino;
        sz = fuse_add_direntry(req, buf + pos, size - pos, "..", &st, 2);
        if (sz > size - pos) goto done;
        pos += sz;
    }
    oslot *o = n->u.d.ord;
    hi = n->u.d.olen;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (o[mid].seq < want) lo = mid + 1;
        else hi = mid;
    }
    for (; lo < n->u.d.olen; lo++) {
        dent *e = o[lo].d;
        if (!e) continue;
        st.st_ino = e->node->ino;
        st.st_mode = e->node->mode & S_IFMT;
        sz = fuse_add_direntry(req, buf + pos, size - pos, e->name, &st, e->seq + 1);
        if (sz > size - pos) break;
        pos += sz;
    }
done:
    unlock(n);
    fuse_reply_buf(req, buf, pos);
    if (buf != sbuf) free(buf);
}

static void ll_releasedir(fuse_req_t req, fuse_ino_t ino, struct fuse_file_info *fi)
{
    fuse_reply_err(req, 0);
}

static const struct fuse_lowlevel_ops ops = {
    .init = ll_init,
    .lookup = ll_lookup,
    .forget = ll_forget,
    .forget_multi = ll_forget_multi,
    .getattr = ll_getattr,
    .setattr = ll_setattr,
    .readlink = ll_readlink,
    .mknod = ll_mknod,
    .mkdir = ll_mkdir,
    .unlink = ll_unlink,
    .rmdir = ll_rmdir,
    .symlink = ll_symlink,
    .rename = ll_rename,
    .link = ll_link,
    .open = ll_open,
    .read = ll_read,
    .write = ll_write,
    .statfs = ll_statfs,
    .release = ll_release,
    .opendir = ll_opendir,
    .readdir = ll_readdir,
    .releasedir = ll_releasedir,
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

    pthread_rwlockattr_init(&lkattr);
    pthread_rwlockattr_setkind_np(&lkattr, PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP);

    struct fuse_args args = FUSE_ARGS_INIT(argc, argv);
    struct fuse_cmdline_opts opts;
    struct fuse_session *se;
    int ret = 1;

    /* Cache timeouts are high-level libfuse options; honor them here. */
    if (fuse_opt_parse(&args, &tmo, tmo_opts, NULL) == -1) return 1;
    if (fuse_parse_cmdline(&args, &opts) != 0) return 1;
    if (opts.show_help) {
        printf("usage: %s [options] <mountpoint>\n\n", argv[0]);
        fuse_cmdline_help();
        fuse_lowlevel_help();
        ret = 0;
        goto out1;
    } else if (opts.show_version) {
        printf("FUSE library version %s\n", fuse_pkgversion());
        fuse_lowlevel_version();
        ret = 0;
        goto out1;
    }
    if (!opts.mountpoint) {
        fprintf(stderr, "usage: %s [options] <mountpoint>\n", argv[0]);
        goto out1;
    }

    root = new_node(NULL, S_IFDIR | 0755);
    if (!root) goto out1;

    se = fuse_session_new(&args, &ops, sizeof(ops), NULL);
    if (!se) goto out1;
    if (fuse_set_signal_handlers(se) != 0) goto out2;
    if (fuse_session_mount(se, opts.mountpoint) != 0) goto out3;
    fuse_daemonize(opts.foreground);

    if (opts.singlethread) {
        ret = fuse_session_loop(se);
    } else {
#if FUSE_USE_VERSION >= 312
        struct fuse_loop_config *cfg = fuse_loop_cfg_create();
        fuse_loop_cfg_set_clone_fd(cfg, opts.clone_fd);
        fuse_loop_cfg_set_idle_threads(cfg, opts.max_idle_threads);
        /* Enough workers that 16 concurrent clients never queue in the kernel. */
        fuse_loop_cfg_set_max_threads(cfg, opts.max_threads > 64 ? opts.max_threads : 64);
        ret = fuse_session_loop_mt(se, cfg);
        fuse_loop_cfg_destroy(cfg);
#else
        ret = fuse_session_loop_mt(se, opts.clone_fd);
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
