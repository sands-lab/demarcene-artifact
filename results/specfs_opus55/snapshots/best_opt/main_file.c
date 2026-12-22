#include "main_file.h"

/* Pre: inum locked (if non-NULL). Returns 0 with inum still locked if it is
 * not a directory, otherwise 1 with no locks held. */
static int check_file(struct inode *inum)
{
    if (inum == NULL)
        return 1;
    if (inum->mode == DIR_MODE) {
        unlock(inum);
        return 1;
    }
    return 0;
}

/* Pre: inum locked (if non-NULL). Releases the lock; returns 0 if the inode
 * type matches `mode` (directory vs. non-directory), 1 otherwise. */
static int check_open(struct inode *inum, unsigned mode)
{
    int ret;

    if (inum == NULL)
        return 1;
    if (inum->mode == DIR_MODE)
        ret = (mode == DIR_MODE) ? 0 : 1;
    else
        ret = (mode != DIR_MODE) ? 0 : 1;
    unlock(inum);
    return ret;
}

struct read_ret* atomfs_read(char** path, unsigned size, unsigned offset)
{
    struct inode *inum;
    struct read_ret *ret;

    lock(root_inum);
    inum = locate(root_inum, path);
    if (check_file(inum))
        return NULL;
    ret = inode_read(inum, size, offset);
    unlock(inum);
    return ret;
}

int atomfs_write(char* path[], const char* buf, unsigned size, unsigned offset)
{
    struct inode *inum;
    unsigned ret;

    lock(root_inum);
    inum = locate(root_inum, path);
    if (check_file(inum))
        return -1;
    ret = inode_write(inum, buf, size, offset);
    unlock(inum);
    return (int)ret;
}

int atomfs_truncate(char* path[], unsigned offset)
{
    struct inode *inum;

    if (offset > MAX_FILE_SIZE)
        return -1;
    lock(root_inum);
    inum = locate(root_inum, path);
    if (check_file(inum))
        return -1;
    inode_truncate(inum, offset);
    unlock(inum);
    return 0;
}

struct inode* atomfs_open(char* path[], unsigned mode)
{
    struct inode *inum;

    lock(root_inum);
    inum = locate(root_inum, path);
    if (check_open(inum, mode))
        return NULL;
    return inum;
}
