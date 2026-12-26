#ifndef BUBBLE_TEST_COMMON_H
#define BUBBLE_TEST_COMMON_H

#include "bubblepop.h"
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x)                                                                                   \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "Failed %s:%d: %s\n", __FILE__, __LINE__, #x);                         \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

static inline void *read_file(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb");
    CHECK(f && !fseek(f, 0, SEEK_END));
    long bytes = ftell(f);
    CHECK(bytes > 0);
    rewind(f);
    void *data = malloc((size_t)bytes);
    CHECK(data && fread(data, 1, (size_t)bytes, f) == (size_t)bytes);
    fclose(f);
    *size = (size_t)bytes;
    return data;
}

#endif
