#define _GNU_SOURCE
#include "common.h"
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <pthread.h>
#include "mcs.h"
#include "util.h"

/* Block-access statistics, reported periodically by atomfs-fuse.c. */
unsigned metadata_read_count = 0, metadata_write_count = 0;
unsigned data_read_count = 0, data_write_count = 0;

void fill_dir(struct inode* inum, char** dircontent);
void unlock2dir(struct inode* srcdir, struct inode* dstdir);
void free_entry(struct entry* en);

/* Per-thread cache of MCS queue nodes and of the thread id, so that lock()
 * does not pay for posix_memalign + a gettid syscall on every acquisition.
 * A node is no longer referenced by the lock once mcs_mutex_unlock returns,
 * so it can be recycled immediately. Cached nodes are freed at thread exit. */
#define NODE_POOL_CAP 16

static __thread mcs_node_t *node_pool[NODE_POOL_CAP];
static __thread unsigned node_pool_n;
static __thread int cached_tid;
static pthread_key_t node_pool_key;
static pthread_once_t node_pool_once = PTHREAD_ONCE_INIT;

static void node_pool_release(void *unused)
{
    (void)unused;
    while (node_pool_n)
        free(node_pool[--node_pool_n]);
}

static void node_pool_init(void)
{
    pthread_key_create(&node_pool_key, node_pool_release);
}

static inline int current_tid(void)
{
    if (__builtin_expect(cached_tid == 0, 0)) {
        cached_tid = (int)syscall(SYS_gettid);
        pthread_once(&node_pool_once, node_pool_init);
        /* any non-NULL value makes the destructor run at thread exit */
        pthread_setspecific(node_pool_key, (void *)1);
    }
    return cached_tid;
}

static inline mcs_node_t *node_get(void)
{
    mcs_node_t *me = NULL;

    if (node_pool_n)
        return node_pool[--node_pool_n];
    if (posix_memalign((void **)&me, L_CACHE_LINE_SIZE, sizeof(mcs_node_t)) != 0 || me == NULL)
        abort();
    return me;
}

static inline void node_put(mcs_node_t *me)
{
    if (node_pool_n < NODE_POOL_CAP)
        node_pool[node_pool_n++] = me;
    else
        free(me);
}

void lock(struct inode* inum)
{
    int tid = current_tid();
    mcs_node_t *me = node_get();

    mcs_mutex_lock(inum->impl, me);
    inum->hd = me;
    inum->mutex = tid;
}

void unlock(struct inode* inum)
{
    mcs_node_t *me = inum->hd;

    inum->mutex = 0;
    mcs_mutex_unlock(inum->impl, me);
    node_put(me);
}

void unlock2dir(struct inode* srcdir, struct inode* dstdir)
{
    unlock(srcdir);
    if (srcdir != dstdir)
        unlock(dstdir);
}

struct inode* malloc_inode(int mode, unsigned maj, unsigned min)
{
    struct inode* inum = malloc(sizeof(struct inode));

    if (inum == NULL)
        return NULL;
    memset(inum, 0, sizeof(struct inode));
    inum->mode = mode;
    inum->maj = maj;
    inum->min = min;
    if (mode == DIR_MODE) {
        inum->dir = calloc(1, sizeof(struct dirtb));
        if (inum->dir == NULL) {
            free(inum);
            return NULL;
        }
    }
    /* the 64 KiB page index of a non-directory is allocated lazily by the
     * first write / growing truncate (see inode_management.c), so creating
     * and unlinking empty files does not have to zero and release it */
    inum->impl = mcs_mutex_create();
    return inum;
}

void dispose_inode(struct inode* inum)
{
    unsigned i;

    if (inum == NULL)
        return;
    if (inum->dir) {
        for (i = 0; inum->size && i < DIRTB_NUM; ++i) {
            struct entry *walk = inum->dir->tb[i];
            while (walk) {
                struct entry *next = walk->next;
                free_entry(walk);
                walk = next;
            }
        }
        free(inum->dir);
    }
    if (inum->file) {
        /* pages are only ever allocated below EOF (write, truncate-grow and
         * clear_file stay inside the new size; truncate-shrink frees the
         * rest), so there is no need to sweep the whole index table */
        unsigned pages = (unsigned)(((unsigned long long)inum->size + PG_SIZE - 1) / PG_SIZE);
        if (pages > INDEXTB_NUM)
            pages = INDEXTB_NUM;
        for (i = 0; i < pages; ++i)
            free(inum->file->index[i]);
        free(inum->file);
    }
    mcs_mutex_destroy(inum->impl);
    free(inum);
}

/* Copy a path component into a newly allocated string. Components that would
 * overflow the dirname array are replaced by "/", which can never match a
 * directory entry, so the lookup fails cleanly instead of overflowing. */
static int push_component(char* dirname[], int n, const char *tok, size_t len, int cap)
{
    char *s;

    if (n < cap) {
        s = malloc(len + 1);
        if (s) {
            memcpy(s, tok, len);
            s[len] = '\0';
        }
        dirname[n] = s;
        return n + 1;
    }
    free(dirname[cap - 1]);
    dirname[cap - 1] = malloc_string("/");
    return n;
}

/* Scan the next '/'-separated, non-empty token starting at *p. Returns its
 * start (length in *len) and advances *p past it, or NULL at end of path. */
static inline const char *next_token(const char **p, size_t *len)
{
    const char *s = *p, *e;

    while (*s == '/')
        s++;
    if (*s == '\0')
        return NULL;
    e = s;
    while (*e && *e != '/')
        e++;
    *len = (size_t)(e - s);
    *p = e;
    return s;
}

void splitDirsFile(const char *path, char* dirname[], char *filename)
{
    const char *p = path, *tok, *last = NULL;
    size_t len, last_len = 0;
    int n = 0;

    if (path == NULL)
        return;
    /* every token but the last is a directory component */
    while ((tok = next_token(&p, &len)) != NULL) {
        if (last)
            n = push_component(dirname, n, last, last_len, MAX_PATH_LEN - 1);
        last = tok;
        last_len = len;
    }
    if (last) {
        if (last_len >= MAX_FILE_LEN)
            last_len = MAX_FILE_LEN - 1;
        memcpy(filename, last, last_len);
        filename[last_len] = '\0';
    }
}

void splitDirs(const char *path, char* dirname[])
{
    const char *p = path, *tok;
    size_t len;
    int n = 0;

    if (path == NULL)
        return;
    /* keep one slot for the NULL terminator */
    while ((tok = next_token(&p, &len)) != NULL)
        n = push_component(dirname, n, tok, len, MAX_PATH_LEN - 1);
}

char* malloc_string(const char* name)
{
    size_t len = strlen(name) + 1;
    char *s = malloc(len);

    if (s)
        memcpy(s, name, len);
    return s;
}

char** malloc_dir_content(unsigned size)
{
    return malloc((size_t)size * sizeof(char*));
}

void fill_dir(struct inode* inum, char** dircontent)
{
    unsigned i, j = 0;

    for (i = 0; i < DIRTB_NUM; ++i) {
        struct entry *walk;
        for (walk = inum->dir->tb[i]; walk; walk = walk->next)
            dircontent[j++] = malloc_string(walk->name);
    }
    dircontent[j] = NULL;
}

struct getattr_ret* malloc_getattr_ret(struct inode* inum, unsigned mode, unsigned size, unsigned maj, unsigned min)
{
    struct getattr_ret *ret = malloc(sizeof(struct getattr_ret));

    if (ret == NULL)
        return NULL;
    ret->inum = inum;
    ret->mode = mode;
    ret->size = size;
    ret->maj = maj;
    ret->min = min;
    return ret;
}

struct entry* malloc_entry()
{
    struct entry *en = malloc(sizeof(struct entry));

    if (en) {
        en->name = NULL;
        en->inum = NULL;
        en->next = NULL;
    }
    return en;
}

void free_entry(struct entry* en)
{
    free(en->name);
    free(en);
}

char** malloc_path(unsigned len)
{
    return calloc(len ? len : 1, sizeof(char*));
}

void free_path(char** path)
{
    unsigned i;

    if (path == NULL)
        return;
    for (i = 0; path[i]; ++i)
        free(path[i]);
    free(path);
}

struct read_ret* malloc_readret()
{
    struct read_ret *ret = malloc(sizeof(struct read_ret));

    if (ret) {
        ret->buf = NULL;
        ret->num = 0;
    }
    return ret;
}

void free_readret(struct read_ret* p)
{
    if (p == NULL)
        return;
    free(p->buf);
    free(p);
}

char* malloc_buffer(unsigned len)
{
    return malloc(len ? len : 1);
}

void free_dirs(char* dirname[])
{
    unsigned i;

    for (i = 0; dirname[i]; ++i) {
        free(dirname[i]);
        dirname[i] = NULL;
    }
}

unsigned char* malloc_page(void)
{
    return calloc(1, PG_SIZE);
}

unsigned int min(unsigned int a, unsigned int b)
{
    return a < b ? a : b;
}

unsigned int max(unsigned int a, unsigned int b)
{
    return a > b ? a : b;
}
