#define _GNU_SOURCE
#include "common.h"
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/syscall.h>
#include "mcs.h"
#include "util.h"

/* Block-access statistics, reported periodically by atomfs-fuse.c. */
unsigned metadata_read_count = 0, metadata_write_count = 0;
unsigned data_read_count = 0, data_write_count = 0;

void fill_dir(struct inode* inum, char** dircontent);
void unlock2dir(struct inode* srcdir, struct inode* dstdir);
void free_entry(struct entry* en);

void lock(struct inode* inum)
{
    mcs_node_t *me = NULL;

    if (posix_memalign((void **)&me, L_CACHE_LINE_SIZE, sizeof(mcs_node_t)) != 0 || me == NULL)
        abort();
    mcs_mutex_lock(inum->impl, me);
    inum->hd = me;
    inum->mutex = (int)syscall(SYS_gettid);
}

void unlock(struct inode* inum)
{
    mcs_node_t *me = inum->hd;

    inum->mutex = 0;
    mcs_mutex_unlock(inum->impl, me);
    free(me);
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
    } else {
        inum->file = calloc(1, sizeof(struct indextb));
        if (inum->file == NULL) {
            free(inum);
            return NULL;
        }
    }
    inum->impl = mcs_mutex_create();
    return inum;
}

void dispose_inode(struct inode* inum)
{
    unsigned i;

    if (inum == NULL)
        return;
    if (inum->dir) {
        for (i = 0; i < DIRTB_NUM; ++i) {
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
        for (i = 0; i < INDEXTB_NUM; ++i)
            free(inum->file->index[i]);
        free(inum->file);
    }
    mcs_mutex_destroy(inum->impl);
    free(inum);
}

/* Copy a path component into a newly allocated string. Components that would
 * overflow the dirname array are replaced by "/", which can never match a
 * directory entry, so the lookup fails cleanly instead of overflowing. */
static int push_component(char* dirname[], int n, const char *tok, int cap)
{
    if (n < cap) {
        dirname[n] = malloc_string(tok);
        return n + 1;
    }
    free(dirname[cap - 1]);
    dirname[cap - 1] = malloc_string("/");
    return n;
}

void splitDirsFile(const char *path, char* dirname[], char *filename)
{
    char *copy, *tok, *last = NULL, *save = NULL;
    int n = 0;

    if (path == NULL)
        return;
    copy = malloc_string(path);
    if (copy == NULL)
        return;
    /* every token but the last is a directory component */
    for (tok = strtok_r(copy, "/", &save); tok; tok = strtok_r(NULL, "/", &save)) {
        if (last)
            n = push_component(dirname, n, last, MAX_PATH_LEN - 1);
        last = tok;
    }
    if (last) {
        size_t len = strlen(last);
        if (len >= MAX_FILE_LEN)
            len = MAX_FILE_LEN - 1;
        memcpy(filename, last, len);
        filename[len] = '\0';
    }
    free(copy);
}

void splitDirs(const char *path, char* dirname[])
{
    char *copy, *tok, *save = NULL;
    int n = 0;

    if (path == NULL)
        return;
    copy = malloc_string(path);
    if (copy == NULL)
        return;
    /* keep one slot for the NULL terminator */
    for (tok = strtok_r(copy, "/", &save); tok; tok = strtok_r(NULL, "/", &save))
        n = push_component(dirname, n, tok, MAX_PATH_LEN - 1);
    free(copy);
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
