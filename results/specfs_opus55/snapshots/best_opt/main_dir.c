#include "main_dir.h"

void fill_dir(struct inode* inum, char** dircontent);

/* Pre: inum locked (if non-NULL). Returns 0 with inum still locked if it is
 * a directory, otherwise 1 with no locks held. */
static int check_dir(struct inode *inum)
{
    if (inum == NULL)
        return 1;
    if (inum->mode != DIR_MODE) {
        unlock(inum);
        return 1;
    }
    return 0;
}

int atomfs_ins(char* path[], char* name, int mode, unsigned maj, unsigned min)
{
    struct inode *cur, *inum;
    unsigned before;

    lock(root_inum);
    cur = locate(root_inum, path);
    if (cur == NULL)
        return -1;
    if (check_ins(cur, name))
        return -1;
    inum = malloc_inode(mode, maj, min);
    if (inum == NULL) {
        unlock(cur);
        return -1;
    }
    before = cur->size;
    insert(cur, inum, name);
    if (cur->size == before) {
        /* entry allocation failed */
        unlock(cur);
        dispose_inode(inum);
        return -1;
    }
    unlock(cur);
    return 0;
}

int atomfs_del(char* path[], char* name)
{
    struct inode *cur, *inum;

    lock(root_inum);
    cur = locate(root_inum, path);
    if (cur == NULL)
        return -1;
    if (check_del(cur, name))
        return -1;
    /* cur and the target are both locked here */
    inum = delete(cur, name);
    unlock(inum);
    dispose_inode(inum);
    unlock(cur);
    return 0;
}

char** atomfs_readdir(char* path[])
{
    struct inode *target;
    char **dircontent;

    lock(root_inum);
    target = locate(root_inum, path);
    if (target == NULL)
        return NULL;
    if (check_dir(target))
        return NULL;
    dircontent = malloc_dir_content(target->size + 1);
    if (dircontent)
        fill_dir(target, dircontent);
    unlock(target);
    return dircontent;
}

struct getattr_ret* atomfs_getattr(char* path[])
{
    struct inode *target;
    struct getattr_ret *ret;

    lock(root_inum);
    target = locate(root_inum, path);
    if (target == NULL)
        return NULL;
    ret = malloc_getattr_ret(target, target->mode, target->size, target->maj, target->min);
    unlock(target);
    return ret;
}
