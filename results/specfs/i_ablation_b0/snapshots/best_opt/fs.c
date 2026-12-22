/*
 * In-memory POSIX filesystem over FUSE 3.
 *
 * Locking:
 *   ns_lock (rwlock)  - guards the namespace: directory entry tables, parent
 *                       pointers, and the set of linked inodes. Lookups take
 *                       it shared, namespace mutations take it exclusive.
 *   inode->lock       - guards an inode's attributes and payload.
 *   Order: ns_lock -> inode->lock. Never hold two inode locks at once.
 *
 * Inode lifetime: an inode is freed when nlink == 0 and open == 0. Both
 * counters change only under the inode lock, so exactly one party observes
 * the transition to (0, 0) and frees it.
 */
#define FUSE_USE_VERSION 31
#define _GNU_SOURCE
#include <fuse.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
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

#define BLKSZ 4096

typedef struct inode inode;

typedef struct dentry {
	struct dentry *next;
	inode *ino;
	uint32_t hash;
	uint32_t len;
	char name[];
} dentry;

struct inode {
	pthread_rwlock_t lock;
	uint64_t ino;
	mode_t mode;
	nlink_t nlink;
	uid_t uid;
	gid_t gid;
	dev_t rdev;
	struct timespec atime, mtime, ctime;
	uint64_t open;
	/* regular file payload / symlink target */
	char *data;
	size_t size, cap;
	/* directory */
	dentry **buckets;
	size_t nbuckets, nentries;
	inode *parent;
};

typedef struct handle {
	inode *ino;
	int flags;
} handle;

static pthread_rwlock_t ns_lock = PTHREAD_RWLOCK_INITIALIZER;
static inode *root;
static _Atomic uint64_t next_ino = 1;
static _Atomic size_t mem_used;
static size_t mem_cap;
static _Atomic uint64_t inode_count;

#define H(fi) ((handle *)(uintptr_t)(fi)->fh)

/* ---------- memory accounting ---------- */

static int mem_reserve(size_t n)
{
	size_t old = atomic_fetch_add(&mem_used, n);
	if (old + n > mem_cap || old + n < old) {
		atomic_fetch_sub(&mem_used, n);
		return 0;
	}
	return 1;
}

static void mem_release(size_t n) { atomic_fetch_sub(&mem_used, n); }

static inline void now(struct timespec *ts) { clock_gettime(CLOCK_REALTIME, ts); }

/* ---------- inodes ---------- */

static inode *inode_new(mode_t mode)
{
	if (!mem_reserve(sizeof(inode)))
		return NULL;
	inode *i = calloc(1, sizeof(*i));
	if (!i) {
		mem_release(sizeof(inode));
		return NULL;
	}
	pthread_rwlock_init(&i->lock, NULL);
	i->ino = atomic_fetch_add(&next_ino, 1);
	i->mode = mode;
	i->nlink = S_ISDIR(mode) ? 2 : 1;
	struct fuse_context *ctx = root ? fuse_get_context() : NULL;
	if (ctx) {
		i->uid = ctx->uid;
		i->gid = ctx->gid;
	}
	now(&i->atime);
	i->mtime = i->ctime = i->atime;
	atomic_fetch_add(&inode_count, 1);
	return i;
}

static void inode_free(inode *i)
{
	size_t sz = sizeof(inode) + i->cap + i->nbuckets * sizeof(dentry *);
	free(i->data);
	free(i->buckets);
	pthread_rwlock_destroy(&i->lock);
	free(i);
	mem_release(sz);
	atomic_fetch_sub(&inode_count, 1);
}

/*
 * Drop one link (for directories: the single namespace reference). Returns
 * the inode if it is now dead and must be freed by the caller; callers do
 * that after releasing ns_lock so payload teardown (possibly munmap with
 * cross-CPU TLB shootdowns) does not stall the whole namespace.
 */
static inode *inode_unlink(inode *i)
{
	pthread_rwlock_wrlock(&i->lock);
	if (S_ISDIR(i->mode))
		i->nlink = 0;
	else if (i->nlink > 0)
		i->nlink--;
	now(&i->ctime);
	int dead = i->nlink == 0 && i->open == 0;
	pthread_rwlock_unlock(&i->lock);
	return dead ? i : NULL;
}

static void inode_put_open(inode *i)
{
	pthread_rwlock_wrlock(&i->lock);
	i->open--;
	int dead = i->nlink == 0 && i->open == 0;
	pthread_rwlock_unlock(&i->lock);
	if (dead)
		inode_free(i);
}

/* Adjust a directory's link count and touch mtime/ctime. */
static void dir_touch(inode *d, int nlink_delta)
{
	pthread_rwlock_wrlock(&d->lock);
	d->nlink += nlink_delta;
	now(&d->mtime);
	d->ctime = d->mtime;
	pthread_rwlock_unlock(&d->lock);
}

static void fill_stat(inode *i, struct stat *st)
{
	memset(st, 0, sizeof(*st));
	st->st_ino = i->ino;
	st->st_mode = i->mode;
	st->st_nlink = i->nlink;
	st->st_uid = i->uid;
	st->st_gid = i->gid;
	st->st_rdev = i->rdev;
	st->st_size = S_ISDIR(i->mode) ? BLKSZ : (off_t)i->size;
	st->st_blksize = BLKSZ;
	st->st_blocks = (blkcnt_t)(((uint64_t)st->st_size + BLKSZ - 1) / BLKSZ) * (BLKSZ / 512);
	st->st_atim = i->atime;
	st->st_mtim = i->mtime;
	st->st_ctim = i->ctime;
}

/* ---------- payload ---------- */

static int ensure_cap(inode *i, size_t need)
{
	if (need <= i->cap)
		return 0;
	if (need > mem_cap)
		return -ENOSPC;
	size_t ncap = i->cap ? i->cap * 2 : BLKSZ;
	if (ncap < need)
		ncap = need;
	ncap = (ncap + BLKSZ - 1) & ~(size_t)(BLKSZ - 1);
	if (!mem_reserve(ncap - i->cap)) {
		ncap = need;
		if (!mem_reserve(ncap - i->cap))
			return -ENOSPC;
	}
	char *nd = realloc(i->data, ncap);
	if (!nd) {
		mem_release(ncap - i->cap);
		return -ENOMEM;
	}
	i->data = nd;
	i->cap = ncap;
	return 0;
}

/* Caller holds i->lock exclusively. */
static int truncate_locked(inode *i, off_t length)
{
	if (length < 0)
		return -EINVAL;
	size_t ns = (size_t)length;
	if (ns > i->size) {
		int r = ensure_cap(i, ns);
		if (r)
			return r;
		memset(i->data + i->size, 0, ns - i->size);
	} else if (ns < i->size) {
		if (ns == 0) {
			free(i->data);
			mem_release(i->cap);
			i->data = NULL;
			i->cap = 0;
		} else if (ns < i->cap / 2) {
			size_t ncap = (ns + BLKSZ - 1) & ~(size_t)(BLKSZ - 1);
			if (ncap < i->cap) {
				char *nd = realloc(i->data, ncap);
				if (nd) {
					mem_release(i->cap - ncap);
					i->data = nd;
					i->cap = ncap;
				}
			}
		}
	}
	i->size = ns;
	now(&i->mtime);
	i->ctime = i->mtime;
	return 0;
}

/* ---------- directories ---------- */

static uint32_t hash_name(const char *s, size_t len)
{
	uint32_t h = 2166136261u;
	for (size_t k = 0; k < len; k++) {
		h ^= (unsigned char)s[k];
		h *= 16777619u;
	}
	return h;
}

static dentry *dir_lookup(inode *d, const char *name, size_t len)
{
	if (!d->nbuckets)
		return NULL;
	uint32_t h = hash_name(name, len);
	for (dentry *e = d->buckets[h & (d->nbuckets - 1)]; e; e = e->next)
		if (e->hash == h && e->len == len && memcmp(e->name, name, len) == 0)
			return e;
	return NULL;
}

static void dir_grow(inode *d)
{
	size_t nb = d->nbuckets ? d->nbuckets * 2 : 8;
	if (!mem_reserve(nb * sizeof(dentry *)))
		return;
	dentry **b = calloc(nb, sizeof(dentry *));
	if (!b) {
		mem_release(nb * sizeof(dentry *));
		return;
	}
	for (size_t k = 0; k < d->nbuckets; k++) {
		dentry *e = d->buckets[k];
		while (e) {
			dentry *n = e->next;
			e->next = b[e->hash & (nb - 1)];
			b[e->hash & (nb - 1)] = e;
			e = n;
		}
	}
	free(d->buckets);
	mem_release(d->nbuckets * sizeof(dentry *));
	d->buckets = b;
	d->nbuckets = nb;
}

static int dir_insert(inode *d, const char *name, size_t len, inode *child)
{
	if (d->nentries >= d->nbuckets)
		dir_grow(d);
	if (!d->nbuckets)
		return -ENOSPC;
	size_t sz = sizeof(dentry) + len + 1;
	if (!mem_reserve(sz))
		return -ENOSPC;
	dentry *e = malloc(sz);
	if (!e) {
		mem_release(sz);
		return -ENOMEM;
	}
	memcpy(e->name, name, len);
	e->name[len] = 0;
	e->len = (uint32_t)len;
	e->hash = hash_name(name, len);
	e->ino = child;
	size_t b = e->hash & (d->nbuckets - 1);
	e->next = d->buckets[b];
	d->buckets[b] = e;
	d->nentries++;
	return 0;
}

static void dir_remove(inode *d, const char *name, size_t len)
{
	if (!d->nbuckets)
		return;
	uint32_t h = hash_name(name, len);
	dentry **pp = &d->buckets[h & (d->nbuckets - 1)];
	for (; *pp; pp = &(*pp)->next) {
		dentry *e = *pp;
		if (e->hash == h && e->len == len && memcmp(e->name, name, len) == 0) {
			*pp = e->next;
			d->nentries--;
			mem_release(sizeof(dentry) + len + 1);
			free(e);
			return;
		}
	}
}

/* ---------- path resolution (caller holds ns_lock) ---------- */

static int resolve_n(const char *path, size_t plen, inode **out)
{
	inode *cur = root;
	size_t p = 0;
	for (;;) {
		while (p < plen && path[p] == '/')
			p++;
		if (p >= plen)
			break;
		size_t e = p;
		while (e < plen && path[e] != '/')
			e++;
		size_t len = e - p;
		if (len > NAME_MAX)
			return -ENAMETOOLONG;
		if (!S_ISDIR(cur->mode))
			return -ENOTDIR;
		if (len == 1 && path[p] == '.') {
		} else if (len == 2 && path[p] == '.' && path[p + 1] == '.') {
			cur = cur->parent;
		} else {
			dentry *d = dir_lookup(cur, path + p, len);
			if (!d)
				return -ENOENT;
			cur = d->ino;
		}
		p = e;
	}
	*out = cur;
	return 0;
}

static int resolve(const char *path, inode **out)
{
	if (!path)
		return -ENOENT;
	size_t len = strlen(path);
	if (len >= PATH_MAX)
		return -ENAMETOOLONG;
	return resolve_n(path, len, out);
}

/* Split path into its parent directory and final component. */
static int resolve_parent(const char *path, inode **parent, const char **name, size_t *nlen)
{
	if (!path)
		return -ENOENT;
	size_t len = strlen(path);
	if (len >= PATH_MAX)
		return -ENAMETOOLONG;
	while (len > 1 && path[len - 1] == '/')
		len--;
	size_t s = len;
	while (s > 0 && path[s - 1] != '/')
		s--;
	size_t n = len - s;
	if (n == 0)
		return -EBUSY; /* root */
	if (n > NAME_MAX)
		return -ENAMETOOLONG;
	inode *p;
	int r = resolve_n(path, s, &p);
	if (r)
		return r;
	if (!S_ISDIR(p->mode))
		return -ENOTDIR;
	if ((n == 1 && path[s] == '.') || (n == 2 && path[s] == '.' && path[s + 1] == '.'))
		return -EINVAL;
	*parent = p;
	*name = path + s;
	*nlen = n;
	return 0;
}

/* Is `a` equal to or an ancestor of `x`? */
static int is_ancestor(inode *a, inode *x)
{
	for (;;) {
		if (x == a)
			return 1;
		if (x == root)
			return 0;
		x = x->parent;
	}
}

/*
 * Get the inode for an operation that may carry a file handle. On success,
 * *locked tells whether ns_lock is held (shared) and must be released.
 */
static int get_inode(const char *path, struct fuse_file_info *fi, inode **out, int *locked)
{
	if (fi && fi->fh) {
		*out = H(fi)->ino;
		*locked = 0;
		return 0;
	}
	pthread_rwlock_rdlock(&ns_lock);
	int r = resolve(path, out);
	if (r) {
		pthread_rwlock_unlock(&ns_lock);
		*locked = 0;
		return r;
	}
	*locked = 1;
	return 0;
}

static inline void put_inode(int locked)
{
	if (locked)
		pthread_rwlock_unlock(&ns_lock);
}

/* ---------- FUSE operations ---------- */

static void *fs_init(struct fuse_conn_info *conn, struct fuse_config *cfg)
{
	/* Uniform 128 KiB write requests: fewer round trips for large writes. */
	if (conn->max_write < 131072)
		conn->max_write = 131072;
	cfg->use_ino = 1;
	cfg->hard_remove = 1;
	cfg->nullpath_ok = 1;
	return NULL;
}

static int fs_getattr(const char *path, struct stat *st, struct fuse_file_info *fi)
{
	inode *i;
	int locked;
	int r = get_inode(path, fi, &i, &locked);
	if (r)
		return r;
	pthread_rwlock_rdlock(&i->lock);
	fill_stat(i, st);
	pthread_rwlock_unlock(&i->lock);
	put_inode(locked);
	return 0;
}

static int make_node(const char *path, mode_t mode, dev_t rdev, const char *target, inode **out)
{
	inode *p, *i;
	const char *name;
	size_t nlen;
	size_t tlen = target ? strlen(target) : 0;
	if (target && tlen >= PATH_MAX)
		return -ENAMETOOLONG;
	pthread_rwlock_wrlock(&ns_lock);
	int r = resolve_parent(path, &p, &name, &nlen);
	if (r) {
		if (r == -EBUSY || r == -EINVAL)
			r = -EEXIST;
		goto out;
	}
	if (p->nlink == 0) {
		r = -ENOENT;
		goto out;
	}
	if (dir_lookup(p, name, nlen)) {
		r = -EEXIST;
		goto out;
	}
	i = inode_new(mode);
	if (!i) {
		r = -ENOSPC;
		goto out;
	}
	i->rdev = rdev;
	if (target) {
		if (tlen && (r = ensure_cap(i, tlen)) != 0) {
			inode_free(i);
			goto out;
		}
		memcpy(i->data, target, tlen);
		i->size = tlen;
	}
	if (S_ISDIR(mode))
		i->parent = p;
	r = dir_insert(p, name, nlen, i);
	if (r) {
		inode_free(i);
		goto out;
	}
	dir_touch(p, S_ISDIR(mode) ? 1 : 0);
	if (out) {
		i->open = 1; /* caller takes the open reference */
		*out = i;
	}
out:
	pthread_rwlock_unlock(&ns_lock);
	return r;
}

static int fs_mkdir(const char *path, mode_t mode)
{
	return make_node(path, S_IFDIR | (mode & 07777), 0, NULL, NULL);
}

static int fs_mknod(const char *path, mode_t mode, dev_t rdev)
{
	mode_t t = mode & S_IFMT;
	if (t == 0)
		t = S_IFREG;
	if (t != S_IFREG && t != S_IFIFO && t != S_IFCHR && t != S_IFBLK && t != S_IFSOCK)
		return -EINVAL;
	return make_node(path, t | (mode & 07777), rdev, NULL, NULL);
}

static int fs_symlink(const char *target, const char *path)
{
	return make_node(path, S_IFLNK | 0777, 0, target, NULL);
}

static int new_handle(inode *i, int flags, struct fuse_file_info *fi)
{
	handle *h = malloc(sizeof(*h));
	if (!h)
		return -ENOMEM;
	h->ino = i;
	h->flags = flags;
	fi->fh = (uint64_t)(uintptr_t)h;
	return 0;
}

static int open_existing(inode *i, struct fuse_file_info *fi)
{
	int acc = fi->flags & O_ACCMODE;
	if (S_ISDIR(i->mode) && (acc != O_RDONLY || (fi->flags & O_TRUNC)))
		return -EISDIR;
	if (S_ISLNK(i->mode))
		return -ELOOP;
	pthread_rwlock_wrlock(&i->lock);
	if ((fi->flags & O_TRUNC) && acc != O_RDONLY && S_ISREG(i->mode) && i->size) {
		int r = truncate_locked(i, 0);
		if (r) {
			pthread_rwlock_unlock(&i->lock);
			return r;
		}
	}
	i->open++;
	pthread_rwlock_unlock(&i->lock);
	int r = new_handle(i, fi->flags, fi);
	if (r)
		inode_put_open(i);
	return r;
}

static int fs_create(const char *path, mode_t mode, struct fuse_file_info *fi)
{
	for (;;) {
		inode *i = NULL;
		int r = make_node(path, S_IFREG | (mode & 07777), 0, NULL, &i);
		if (r == 0) {
			r = new_handle(i, fi->flags, fi);
			if (r)
				inode_put_open(i);
			return r;
		}
		if (r != -EEXIST || (fi->flags & O_EXCL))
			return r;
		/* Exists and no O_EXCL: open it. */
		pthread_rwlock_rdlock(&ns_lock);
		r = resolve(path, &i);
		if (r == 0)
			r = open_existing(i, fi);
		pthread_rwlock_unlock(&ns_lock);
		if (r != -ENOENT)
			return r;
		/* Raced with an unlink; retry creation. */
	}
}

static int fs_open(const char *path, struct fuse_file_info *fi)
{
	inode *i;
	pthread_rwlock_rdlock(&ns_lock);
	int r = resolve(path, &i);
	if (r == 0)
		r = open_existing(i, fi);
	pthread_rwlock_unlock(&ns_lock);
	return r;
}

static int fs_opendir(const char *path, struct fuse_file_info *fi)
{
	inode *i;
	pthread_rwlock_rdlock(&ns_lock);
	int r = resolve(path, &i);
	if (r == 0 && !S_ISDIR(i->mode))
		r = -ENOTDIR;
	if (r == 0) {
		pthread_rwlock_wrlock(&i->lock);
		i->open++;
		pthread_rwlock_unlock(&i->lock);
		r = new_handle(i, fi->flags, fi);
		if (r)
			inode_put_open(i);
	}
	pthread_rwlock_unlock(&ns_lock);
	return r;
}

static int fs_release(const char *path, struct fuse_file_info *fi)
{
	(void)path;
	handle *h = H(fi);
	if (!h)
		return 0;
	inode_put_open(h->ino);
	free(h);
	fi->fh = 0;
	return 0;
}

static int fs_read(const char *path, char *buf, size_t size, off_t off, struct fuse_file_info *fi)
{
	inode *i;
	int locked;
	int r = get_inode(path, fi, &i, &locked);
	if (r)
		return r;
	if (off < 0) {
		put_inode(locked);
		return -EINVAL;
	}
	pthread_rwlock_rdlock(&i->lock);
	if (S_ISDIR(i->mode)) {
		r = -EISDIR;
	} else if ((size_t)off >= i->size) {
		r = 0;
	} else {
		size_t n = i->size - (size_t)off;
		if (n > size)
			n = size;
		memcpy(buf, i->data + off, n);
		r = (int)n;
	}
	pthread_rwlock_unlock(&i->lock);
	put_inode(locked);
	return r;
}

static int fs_write(const char *path, const char *buf, size_t size, off_t off,
		    struct fuse_file_info *fi)
{
	inode *i;
	int locked;
	int r = get_inode(path, fi, &i, &locked);
	if (r)
		return r;
	if (off < 0) {
		put_inode(locked);
		return -EINVAL;
	}
	pthread_rwlock_wrlock(&i->lock);
	if (S_ISDIR(i->mode)) {
		r = -EISDIR;
		goto out;
	}
	if (fi && fi->fh && (H(fi)->flags & O_APPEND))
		off = (off_t)i->size;
	size_t end = (size_t)off + size;
	if (end < (size_t)off) {
		r = -EFBIG;
		goto out;
	}
	if (end > i->size) {
		r = ensure_cap(i, end);
		if (r)
			goto out;
		if ((size_t)off > i->size)
			memset(i->data + i->size, 0, (size_t)off - i->size);
		i->size = end;
	}
	if (size)
		memcpy(i->data + off, buf, size);
	now(&i->mtime);
	i->ctime = i->mtime;
	r = (int)size;
out:
	pthread_rwlock_unlock(&i->lock);
	put_inode(locked);
	return r;
}

static int fs_truncate(const char *path, off_t size, struct fuse_file_info *fi)
{
	inode *i;
	int locked;
	int r = get_inode(path, fi, &i, &locked);
	if (r)
		return r;
	pthread_rwlock_wrlock(&i->lock);
	if (S_ISDIR(i->mode))
		r = -EISDIR;
	else if (!S_ISREG(i->mode))
		r = -EINVAL;
	else
		r = truncate_locked(i, size);
	pthread_rwlock_unlock(&i->lock);
	put_inode(locked);
	return r;
}

static int fs_fallocate(const char *path, int mode, off_t off, off_t len, struct fuse_file_info *fi)
{
	if (mode)
		return -EOPNOTSUPP;
	if (off < 0 || len <= 0)
		return -EINVAL;
	inode *i;
	int locked;
	int r = get_inode(path, fi, &i, &locked);
	if (r)
		return r;
	pthread_rwlock_wrlock(&i->lock);
	if (!S_ISREG(i->mode))
		r = S_ISDIR(i->mode) ? -EISDIR : -ENODEV;
	else if ((size_t)off + (size_t)len > i->size)
		r = truncate_locked(i, off + len);
	pthread_rwlock_unlock(&i->lock);
	put_inode(locked);
	return r;
}

static int fs_unlink(const char *path)
{
	inode *p, *dead = NULL;
	const char *name;
	size_t nlen;
	pthread_rwlock_wrlock(&ns_lock);
	int r = resolve_parent(path, &p, &name, &nlen);
	if (r) {
		if (r == -EBUSY || r == -EINVAL)
			r = -EISDIR;
		goto out;
	}
	dentry *d = dir_lookup(p, name, nlen);
	if (!d) {
		r = -ENOENT;
		goto out;
	}
	inode *i = d->ino;
	if (S_ISDIR(i->mode)) {
		r = -EISDIR;
		goto out;
	}
	dir_remove(p, name, nlen);
	dir_touch(p, 0);
	dead = inode_unlink(i);
out:
	pthread_rwlock_unlock(&ns_lock);
	if (dead)
		inode_free(dead);
	return r;
}

static int fs_rmdir(const char *path)
{
	inode *p, *dead = NULL;
	const char *name;
	size_t nlen;
	pthread_rwlock_wrlock(&ns_lock);
	int r = resolve_parent(path, &p, &name, &nlen);
	if (r)
		goto out;
	dentry *d = dir_lookup(p, name, nlen);
	if (!d) {
		r = -ENOENT;
		goto out;
	}
	inode *i = d->ino;
	if (!S_ISDIR(i->mode)) {
		r = -ENOTDIR;
		goto out;
	}
	if (i->nentries) {
		r = -ENOTEMPTY;
		goto out;
	}
	dir_remove(p, name, nlen);
	dir_touch(p, -1);
	dead = inode_unlink(i);
out:
	pthread_rwlock_unlock(&ns_lock);
	if (dead)
		inode_free(dead);
	return r;
}

static int fs_rename(const char *from, const char *to, unsigned int flags)
{
	if (flags & ~(unsigned)(RENAME_NOREPLACE | RENAME_EXCHANGE))
		return -EINVAL;
	if ((flags & RENAME_NOREPLACE) && (flags & RENAME_EXCHANGE))
		return -EINVAL;
	inode *sp, *dp, *dead = NULL;
	const char *sn, *dn;
	size_t sl, dl;
	pthread_rwlock_wrlock(&ns_lock);
	int r = resolve_parent(from, &sp, &sn, &sl);
	if (r)
		goto out;
	r = resolve_parent(to, &dp, &dn, &dl);
	if (r)
		goto out;
	dentry *sd = dir_lookup(sp, sn, sl);
	if (!sd) {
		r = -ENOENT;
		goto out;
	}
	dentry *dd = dir_lookup(dp, dn, dl);
	inode *s = sd->ino;
	int sdir = S_ISDIR(s->mode);

	if (flags & RENAME_EXCHANGE) {
		if (!dd) {
			r = -ENOENT;
			goto out;
		}
		inode *d = dd->ino;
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
			if (sdir)
				s->parent = dp;
			if (ddir)
				d->parent = sp;
		}
		int delta = (sp != dp) ? sdir - ddir : 0;
		dir_touch(sp, -delta);
		if (dp != sp)
			dir_touch(dp, delta);
		pthread_rwlock_wrlock(&s->lock);
		now(&s->ctime);
		pthread_rwlock_unlock(&s->lock);
		pthread_rwlock_wrlock(&d->lock);
		now(&d->ctime);
		pthread_rwlock_unlock(&d->lock);
		goto out;
	}

	if (dd && dd->ino == s)
		goto out; /* same file: no-op */
	if (sdir && is_ancestor(s, dp)) {
		r = -EINVAL;
		goto out;
	}
	inode *victim = NULL;
	if (dd) {
		if (flags & RENAME_NOREPLACE) {
			r = -EEXIST;
			goto out;
		}
		victim = dd->ino;
		if (sdir) {
			if (!S_ISDIR(victim->mode)) {
				r = -ENOTDIR;
				goto out;
			}
			if (victim->nentries) {
				r = -ENOTEMPTY;
				goto out;
			}
		} else if (S_ISDIR(victim->mode)) {
			r = -EISDIR;
			goto out;
		}
		dd->ino = s;
	} else {
		if (dp->nlink == 0) {
			r = -ENOENT;
			goto out;
		}
		r = dir_insert(dp, dn, dl, s);
		if (r)
			goto out;
	}
	dir_remove(sp, sn, sl);
	/* Link count bookkeeping for parents. */
	int dp_delta = 0, sp_delta = 0;
	if (victim && S_ISDIR(victim->mode))
		dp_delta--;
	if (sdir && sp != dp) {
		sp_delta--;
		dp_delta++;
		s->parent = dp;
	}
	dir_touch(sp, sp_delta);
	if (dp != sp)
		dir_touch(dp, dp_delta);
	else if (dp_delta)
		dir_touch(dp, dp_delta);
	pthread_rwlock_wrlock(&s->lock);
	now(&s->ctime);
	pthread_rwlock_unlock(&s->lock);
	if (victim)
		dead = inode_unlink(victim);
out:
	pthread_rwlock_unlock(&ns_lock);
	if (dead)
		inode_free(dead);
	return r;
}

static int fs_link(const char *from, const char *to)
{
	inode *i, *p;
	const char *name;
	size_t nlen;
	pthread_rwlock_wrlock(&ns_lock);
	int r = resolve(from, &i);
	if (r)
		goto out;
	if (S_ISDIR(i->mode)) {
		r = -EPERM;
		goto out;
	}
	r = resolve_parent(to, &p, &name, &nlen);
	if (r) {
		if (r == -EBUSY || r == -EINVAL)
			r = -EEXIST;
		goto out;
	}
	if (p->nlink == 0) {
		r = -ENOENT;
		goto out;
	}
	if (dir_lookup(p, name, nlen)) {
		r = -EEXIST;
		goto out;
	}
	r = dir_insert(p, name, nlen, i);
	if (r)
		goto out;
	dir_touch(p, 0);
	pthread_rwlock_wrlock(&i->lock);
	i->nlink++;
	now(&i->ctime);
	pthread_rwlock_unlock(&i->lock);
out:
	pthread_rwlock_unlock(&ns_lock);
	return r;
}

static int fs_readlink(const char *path, char *buf, size_t size)
{
	inode *i;
	if (size == 0)
		return -EINVAL;
	pthread_rwlock_rdlock(&ns_lock);
	int r = resolve(path, &i);
	if (r == 0) {
		pthread_rwlock_rdlock(&i->lock);
		if (!S_ISLNK(i->mode)) {
			r = -EINVAL;
		} else {
			size_t n = i->size < size - 1 ? i->size : size - 1;
			if (n)
				memcpy(buf, i->data, n);
			buf[n] = 0;
		}
		pthread_rwlock_unlock(&i->lock);
	}
	pthread_rwlock_unlock(&ns_lock);
	return r;
}

static int fs_readdir(const char *path, void *buf, fuse_fill_dir_t filler, off_t off,
		      struct fuse_file_info *fi, enum fuse_readdir_flags flags)
{
	(void)off;
	(void)flags;
	inode *d;
	int r = 0;
	pthread_rwlock_rdlock(&ns_lock);
	if (fi && fi->fh)
		d = H(fi)->ino;
	else
		r = resolve(path, &d);
	if (r)
		goto out;
	if (!S_ISDIR(d->mode)) {
		r = -ENOTDIR;
		goto out;
	}
	struct stat st;
	memset(&st, 0, sizeof(st));
	st.st_ino = d->ino;
	st.st_mode = S_IFDIR;
	filler(buf, ".", &st, 0, 0);
	st.st_ino = (d->nlink && d->parent) ? d->parent->ino : d->ino;
	filler(buf, "..", &st, 0, 0);
	if (d->nlink == 0)
		goto out;
	for (size_t b = 0; b < d->nbuckets; b++) {
		for (dentry *e = d->buckets[b]; e; e = e->next) {
			st.st_ino = e->ino->ino;
			st.st_mode = e->ino->mode & S_IFMT;
			if (filler(buf, e->name, &st, 0, 0)) {
				r = -ENOMEM;
				goto out;
			}
		}
	}
out:
	pthread_rwlock_unlock(&ns_lock);
	return r;
}

static int fs_chmod(const char *path, mode_t mode, struct fuse_file_info *fi)
{
	inode *i;
	int locked;
	int r = get_inode(path, fi, &i, &locked);
	if (r)
		return r;
	pthread_rwlock_wrlock(&i->lock);
	i->mode = (i->mode & S_IFMT) | (mode & 07777);
	now(&i->ctime);
	pthread_rwlock_unlock(&i->lock);
	put_inode(locked);
	return 0;
}

static int fs_chown(const char *path, uid_t uid, gid_t gid, struct fuse_file_info *fi)
{
	inode *i;
	int locked;
	int r = get_inode(path, fi, &i, &locked);
	if (r)
		return r;
	pthread_rwlock_wrlock(&i->lock);
	if (uid != (uid_t)-1)
		i->uid = uid;
	if (gid != (gid_t)-1)
		i->gid = gid;
	now(&i->ctime);
	pthread_rwlock_unlock(&i->lock);
	put_inode(locked);
	return 0;
}

static int fs_utimens(const char *path, const struct timespec tv[2], struct fuse_file_info *fi)
{
	inode *i;
	int locked;
	int r = get_inode(path, fi, &i, &locked);
	if (r)
		return r;
	struct timespec t;
	now(&t);
	pthread_rwlock_wrlock(&i->lock);
	if (!tv) {
		i->atime = i->mtime = t;
	} else {
		if (tv[0].tv_nsec == UTIME_NOW)
			i->atime = t;
		else if (tv[0].tv_nsec != UTIME_OMIT)
			i->atime = tv[0];
		if (tv[1].tv_nsec == UTIME_NOW)
			i->mtime = t;
		else if (tv[1].tv_nsec != UTIME_OMIT)
			i->mtime = tv[1];
	}
	i->ctime = t;
	pthread_rwlock_unlock(&i->lock);
	put_inode(locked);
	return 0;
}

static int fs_statfs(const char *path, struct statvfs *sv)
{
	(void)path;
	memset(sv, 0, sizeof(*sv));
	size_t used = atomic_load(&mem_used);
	size_t fr = used < mem_cap ? mem_cap - used : 0;
	sv->f_bsize = BLKSZ;
	sv->f_frsize = BLKSZ;
	sv->f_blocks = mem_cap / BLKSZ;
	sv->f_bfree = fr / BLKSZ;
	sv->f_bavail = fr / BLKSZ;
	uint64_t files = mem_cap / 512;
	uint64_t ic = atomic_load(&inode_count);
	sv->f_files = files;
	sv->f_ffree = ic < files ? files - ic : 0;
	sv->f_favail = sv->f_ffree;
	sv->f_namemax = NAME_MAX;
	return 0;
}

/*
 * access, flush, fsync and fsyncdir are intentionally left unimplemented:
 * libfuse answers -ENOSYS, after which the kernel records no_access /
 * no_flush / no_fsync and completes those syscalls with 0 locally. Every
 * one of them is a no-op for a volatile in-memory store (the kernel has
 * already resolved the path before ACCESS), so this saves a userspace
 * round trip on every close(2), fsync(2) and access(2).
 */
static const struct fuse_operations ops = {
	.init = fs_init,
	.getattr = fs_getattr,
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
	.release = fs_release,
	.opendir = fs_opendir,
	.readdir = fs_readdir,
	.releasedir = fs_release,
	.fallocate = fs_fallocate,
};

int main(int argc, char *argv[])
{
	struct sysinfo si;
	if (sysinfo(&si) == 0)
		mem_cap = (size_t)si.totalram * si.mem_unit / 4 * 3;
	if (mem_cap < ((size_t)64 << 20))
		mem_cap = (size_t)64 << 20;

	root = inode_new(S_IFDIR | 0755);
	if (!root)
		return 1;
	root->uid = getuid();
	root->gid = getgid();
	root->parent = root;

	/*
	 * Worker-pool defaults, prepended so any caller-supplied value later on
	 * the command line still wins. These are event-loop settings, not mount
	 * or caching options. libfuse < 3.12 keeps only 10 idle workers and
	 * tears down/recreates threads under >10-way concurrency; >= 3.12 caps
	 * the pool at 10 workers outright.
	 */
	char **nargv = malloc((size_t)(argc + 3) * sizeof(char *));
	if (!nargv)
		return 1;
	int n = 0;
	nargv[n++] = argv[0];
	nargv[n++] = "-o";
#if FUSE_MAJOR_VERSION > 3 || (FUSE_MAJOR_VERSION == 3 && FUSE_MINOR_VERSION >= 12)
	nargv[n++] = "max_threads=64";
#else
	nargv[n++] = "max_idle_threads=64";
#endif
	for (int k = 1; k < argc; k++)
		nargv[n++] = argv[k];
	nargv[n] = NULL;
	return fuse_main(n, nargv, &ops, NULL);
}
