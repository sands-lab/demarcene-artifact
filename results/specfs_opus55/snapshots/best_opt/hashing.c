#include "common.h"
#include "hashing.h"

/* Polynomial string hash (seed 131), folded into DIRTB_NUM (512) buckets. */
unsigned int hash_func(char* name)
{
    unsigned int hash = 0;

    if (name == NULL)
        return 0;
    while (*name) {
        hash = hash * 131 + (unsigned char)(*name);
        name++;
    }
    return hash & 0x1ff;
}
