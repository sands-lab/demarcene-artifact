#include "inode_management.h"

extern unsigned metadata_read_count;

/* The page index of a non-directory is created on first use (malloc_inode
 * leaves it NULL). Returns 0 on success, -1 if it could not be allocated. */
static inline int ensure_file(struct inode *node)
{
    if (__builtin_expect(node->file == NULL, 0)) {
        node->file = calloc(1, sizeof(struct indextb));
        if (node->file == NULL)
            return -1;
    }
    return 0;
}

struct read_ret* inode_read(struct inode* node, unsigned len, unsigned offset)
{
    struct read_ret *ret = malloc_readret();

    if (ret == NULL)
        return NULL;
    if (offset >= node->size || len == 0)
        return ret;
    ret->num = min(len, node->size - offset);
    ret->buf = malloc_buffer(ret->num);
    if (ret->buf == NULL) {
        free(ret);
        return NULL;
    }
    if (node->file)
        file_read(node->file, offset, ret->num, ret->buf);
    else
        memset(ret->buf, 0, ret->num);
    return ret;
}

unsigned inode_write(struct inode *node, const char* buffer, unsigned len, unsigned offset)
{
    unsigned long long end = (unsigned long long)offset + len;

    if (offset >= MAX_FILE_SIZE)
        return 0;
    if (end > MAX_FILE_SIZE) {
        end = MAX_FILE_SIZE;
        len = MAX_FILE_SIZE - offset;
    }
    if (len == 0 || ensure_file(node))
        return 0;
    if (end > node->size) {
        /* zero the gap between the old EOF and the write; pages for the
         * written range itself are allocated by file_write */
        if (offset > node->size)
            clear_file(node, node->size, offset - node->size);
        file_allocate(node->file, offset, len);
        node->size = (unsigned)end;
    }
    file_write(node->file, offset, len, buffer);
    return len;
}

void inode_truncate(struct inode *node, unsigned size)
{
    unsigned old = node->size;

    if (size > MAX_FILE_SIZE)
        size = MAX_FILE_SIZE;
    if (size < old) {
        unsigned first_free = (size + PG_SIZE - 1) / PG_SIZE;
        unsigned last = (old - 1) / PG_SIZE;
        unsigned pg;

        /* zero the tail of the partially kept page, drop whole pages past EOF */
        if (size % PG_SIZE)
            clear_file(node, size, min(old, first_free * PG_SIZE) - size);
        for (pg = first_free; node->file && pg <= last && pg < INDEXTB_NUM; ++pg) {
            free(node->file->index[pg]);
            node->file->index[pg] = NULL;
        }
    } else if (size > old) {
        if (ensure_file(node))
            return;
        file_allocate(node->file, old, size - old);
        clear_file(node, old, size - old);
    }
    node->size = size;
}

struct inode* find(struct dirtb* dir, char* name)
{
    struct entry *walk;

    if (dir == NULL || name == NULL)
        return NULL;
    __atomic_fetch_add(&metadata_read_count, 1, __ATOMIC_RELAXED);
    for (walk = dir->tb[hash_func(name)]; walk; walk = walk->next) {
        if (strcmp(walk->name, name) == 0)
            return (struct inode *)walk->inum;
    }
    return NULL;
}
