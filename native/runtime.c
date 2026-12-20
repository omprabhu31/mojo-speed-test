#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>
#include "trainer.h"

uint64_t study_now_ns(void) {
    struct timespec timestamp;
    if (clock_gettime(CLOCK_MONOTONIC, &timestamp) != 0) return 0;
    return (uint64_t)timestamp.tv_sec * UINT64_C(1000000000) + timestamp.tv_nsec;
}

const char *study_library_path(void) {
    Dl_info image;
    if (dladdr((const void *)&study_library_path, &image) == 0) return 0;
    return image.dli_fname;
}

int study_write_floats(const char *path, const float *data, size_t count) {
    FILE *file = fopen(path, "wb");
    if (!file) return 0;
    int ok = fwrite(data, sizeof(float), count, file) == count;
    if (fclose(file) != 0) ok = 0;
    return ok;
}
