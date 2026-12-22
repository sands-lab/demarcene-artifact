#include "directory_operations.h"

extern unsigned metadata_write_count;

void free_entry(struct entry* en);

/* Insert (name -> inum) at the head of its hash bucket in directory `cur`. */
void insert(struct inode* cur, struct inode* inum, char* name)
{
    struct entry *en;
    unsigned n;

    en = malloc_entry();
    if (en == NULL)
        return;
    en->name = malloc_string(name);
    if (en->name == NULL) {
        free(en);
        return;
    }
    en->inum = inum;
    n = hash_func(name);
    en->next = cur->dir->tb[n];
    cur->dir->tb[n] = en;
    cur->size++;
    __atomic_fetch_add(&metadata_write_count, 1, __ATOMIC_RELAXED);
}

/* Unlink the entry `name` from directory `inum`; returns its inode or NULL. */
struct inode* delete(struct inode* inum, char* name)
{
    struct entry **link, *walk;
    struct inode *ret;

    if (inum == NULL || inum->dir == NULL)
        return NULL;
    link = &inum->dir->tb[hash_func(name)];
    for (walk = *link; walk; link = &walk->next, walk = walk->next) {
        if (strcmp(walk->name, name) == 0) {
            *link = walk->next;
            ret = (struct inode *)walk->inum;
            free_entry(walk);
            inum->size--;
            __atomic_fetch_add(&metadata_write_count, 1, __ATOMIC_RELAXED);
            return ret;
        }
    }
    return NULL;
}

/* Pre: cur locked. Returns 0 (cur still locked) if `name` can be inserted,
 * otherwise 1 with cur unlocked. */
int check_ins(struct inode* cur, char* name)
{
    if (cur == NULL)
        return 1;
    if (cur->mode != DIR_MODE || cur->size >= MAX_DIR_SIZE ||
        find(cur->dir, name) != NULL) {
        unlock(cur);
        return 1;
    }
    return 0;
}

/* Pre: cur locked. Returns 0 with cur and the target locked if `name` can be
 * deleted, otherwise 1 with no locks held. */
int check_del(struct inode* cur, char* name)
{
    struct inode *inum;

    if (cur == NULL)
        return 1;
    inum = find(cur->dir, name);
    if (inum == NULL) {
        unlock(cur);
        return 1;
    }
    lock(inum);
    if (inum->mode == DIR_MODE && inum->size > 0) {
        unlock(inum);
        unlock(cur);
        return 1;
    }
    return 0;
}
