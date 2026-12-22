#include "main_rename.h"

struct inode* locate_hold(struct inode *cur, char *path[]);
void unlock2dir(struct inode* srcdir, struct inode* dstdir);

/* Unlock parent unless it is also srcdir or dstdir (still needed). */
static void check_unlock(struct inode* parent, struct inode* src, struct inode* dst)
{
    if (parent != src && parent != dst)
        unlock(parent);
}

/* Pre: srcdir and dstdir locked.
 * Success (0): srcdir/dstdir stay locked; a distinct existing dstinode is
 * locked too. Failure (1): every lock is released. */
static int check_src_exist_dst_delete(struct inode *srcdir, struct inode *dstdir, char *srcname, char *dstname)
{
    struct inode *srcinode, *dstinode;

    srcinode = find(srcdir->dir, srcname);
    if (srcinode == NULL)
        goto fail;
    if (dstdir->mode != DIR_MODE || dstdir->size >= MAX_DIR_SIZE)
        goto fail;
    dstinode = find(dstdir->dir, dstname);
    if (dstinode == NULL || dstinode == srcinode)
        return 0;
    /* dstinode is srcdir itself: a non-empty directory (it holds srcname),
     * and already locked by us, so fail before trying to lock it again */
    if (dstinode == srcdir)
        goto fail;

    lock(srcinode);
    lock(dstinode);
    if ((srcinode->mode == DIR_MODE) != (dstinode->mode == DIR_MODE) ||
        (dstinode->mode == DIR_MODE && dstinode->size != 0)) {
        unlock(dstinode);
        unlock(srcinode);
        goto fail;
    }
    unlock(srcinode);
    return 0;

fail:
    unlock2dir(srcdir, dstdir);
    return 1;
}

/* True if dstpath lies inside srcpath/srcname, i.e. a directory would be
 * moved into its own subtree. */
static int moves_into_itself(char* srcpath[], char* dstpath[], char* srcname)
{
    int i, n = getlen(srcpath);

    for (i = 0; i < n; ++i) {
        if (dstpath[i] == NULL || strcmp(srcpath[i], dstpath[i]) != 0)
            return 0;
    }
    return dstpath[n] != NULL && strcmp(dstpath[n], srcname) == 0;
}

int atomfs_rename(char* srcpath[], char* dstpath[], char* srcname, char* dstname)
{
    char **compath;
    int len;
    struct inode *parent, *srcdir, *dstdir, *srcinode, *dstinode;

    if (moves_into_itself(srcpath, dstpath, srcname))
        return -1;

    compath = calculate(srcpath, dstpath);
    if (compath == NULL)
        return -1;
    len = getlen(compath);

    /* Phase 1: lock-coupled walk to the lowest common ancestor */
    lock(root_inum);
    parent = locate(root_inum, compath);
    free_path(compath);
    if (parent == NULL)
        return -1;

    /* Phase 2: walk the diverging remainders while holding parent */
    srcdir = locate_hold(parent, srcpath + len);
    if (srcdir == NULL) {
        unlock(parent);
        return -1;
    }
    dstdir = locate_hold(parent, dstpath + len);
    if (dstdir == NULL) {
        check_unlock(parent, srcdir, srcdir);
        unlock(srcdir);
        return -1;
    }
    check_unlock(parent, srcdir, dstdir);

    /* Phase 3: validate and move */
    if (check_src_exist_dst_delete(srcdir, dstdir, srcname, dstname))
        return -1;
    srcinode = delete(srcdir, srcname);
    dstinode = delete(dstdir, dstname);
    if (dstinode) {
        unlock(dstinode);
        dispose_inode(dstinode);
    }
    insert(dstdir, srcinode, dstname);
    unlock2dir(srcdir, dstdir);
    return 0;
}
