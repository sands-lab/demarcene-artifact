#include "lowlevel_file.h"
#include <stdlib.h>
#include <string.h>

extern unsigned data_read_count, data_write_count;

/* Make sure every page covering [offset, offset + len) is allocated. */
void file_allocate(struct indextb *tb, unsigned offset, unsigned len)
{
    unsigned long long end;
    unsigned pg, last;

    if (tb == NULL || len == 0)
        return;
    end = (unsigned long long)offset + len;
    if (end > MAX_FILE_SIZE)
        end = MAX_FILE_SIZE;
    if (end <= offset)
        return;
    last = (unsigned)((end - 1) / PG_SIZE);
    for (pg = offset / PG_SIZE; pg <= last; ++pg) {
        if (tb->index[pg] == NULL)
            tb->index[pg] = malloc_page();
    }
}

/* Copy [offset, offset + len) out of the file. Unallocated pages read as zeros. */
void file_read(struct indextb *tb, unsigned offset, unsigned len, char *data)
{
    unsigned done = 0;

    while (done < len) {
        unsigned cur = offset + done;
        unsigned pg = cur / PG_SIZE;
        unsigned in = cur % PG_SIZE;
        unsigned n = min(PG_SIZE - in, len - done);

        if (pg >= INDEXTB_NUM) {
            memset(data + done, 0, len - done);
            return;
        }
        if (tb->index[pg])
            memcpy(data + done, tb->index[pg] + in, n);
        else
            memset(data + done, 0, n);
        __atomic_fetch_add(&data_read_count, 1, __ATOMIC_RELAXED);
        done += n;
    }
}

/* Write `data` (or zeros if `data` is NULL) to [offset, offset + len). */
void file_write(struct indextb *tb, unsigned offset, unsigned len, const char *data)
{
    unsigned current_offset = offset;
    unsigned remaining = len;

    while (remaining > 0) {
        unsigned pg = current_offset / PG_SIZE;
        unsigned in = current_offset % PG_SIZE;
        unsigned n = min(PG_SIZE - in, remaining);

        if (pg >= INDEXTB_NUM)
            return;
        if (tb->index[pg] == NULL) {
            tb->index[pg] = malloc_page();
            if (tb->index[pg] == NULL)
                return;
            /* fresh pages are already zeroed */
            if (data == NULL)
                goto next;
        }
        if (data)
            memcpy(tb->index[pg] + in, data + (current_offset - offset), n);
        else
            memset(tb->index[pg] + in, 0, n);
        __atomic_fetch_add(&data_write_count, 1, __ATOMIC_RELAXED);
next:
        current_offset += n;
        remaining -= n;
    }
}

void clear_file(struct inode *node, unsigned start, unsigned len)
{
    if (node == NULL || node->file == NULL || len == 0)
        return;
    file_write(node->file, start, len, NULL);
}
