#include "path_handling.h"

struct inode* locate_hold(struct inode *cur, char *path[]);

/* Pre: cur locked. Walks `path` with lock coupling. On success only the
 * returned inode is locked; on failure no locks are held. */
struct inode* locate(struct inode* cur, char* path[])
{
    struct inode *current = cur;
    unsigned i;

    for (i = 0; path[i]; ++i) {
        struct inode *next = find(current->dir, path[i]);
        if (next == NULL) {
            unlock(current);
            return NULL;
        }
        lock(next);
        unlock(current);
        current = next;
    }
    return current;
}

/* Pre: cur locked. Like locate, but the lock on cur is retained. On success
 * the target is locked as well (a single lock if target == cur); on failure
 * only cur stays locked. */
struct inode* locate_hold(struct inode *cur, char *path[])
{
    struct inode *next;

    if (path[0] == NULL)
        return cur;
    next = find(cur->dir, path[0]);
    if (next == NULL)
        return NULL;
    lock(next);
    return locate(next, path + 1);
}

/* Longest common prefix of two NULL-terminated paths, newly allocated. */
char** calculate(char* srcpath[], char* dstpath[])
{
    unsigned n = 0, i;
    char **compath;

    while (srcpath[n] && dstpath[n] && strcmp(srcpath[n], dstpath[n]) == 0)
        n++;
    compath = malloc_path(n + 1);
    if (compath == NULL)
        return NULL;
    for (i = 0; i < n; ++i) {
        compath[i] = malloc_string(srcpath[i]);
        if (compath[i] == NULL) {
            free_path(compath);
            return NULL;
        }
    }
    compath[n] = NULL;
    return compath;
}

int getlen(char* path[])
{
    int n = 0;

    while (path[n])
        n++;
    return n;
}
