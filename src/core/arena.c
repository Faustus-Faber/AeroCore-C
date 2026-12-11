#include "aerocore/core.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifdef AC_PLATFORM_WINDOWS
#include <windows.h>
#include <malloc.h>
#include <direct.h>
#else
#include <time.h>
#include <unistd.h>
#include <errno.h>
#endif

double ac_time_sec(void) {
#ifdef AC_PLATFORM_WINDOWS
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER counter;
    if (freq.QuadPart == 0) {
        QueryPerformanceFrequency(&freq);
    }
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

void *ac_aligned_alloc(size_t alignment, size_t size) {
    if (alignment < sizeof(void *)) alignment = sizeof(void *);
    if (size == 0) size = alignment;
#ifdef AC_PLATFORM_WINDOWS
    return _aligned_malloc(size, alignment);
#else
    size_t padded = (size + alignment - 1u) & ~(alignment - 1u);
    return aligned_alloc(alignment, padded);
#endif
}

void ac_aligned_free(void *ptr) {
    if (!ptr) return;
#ifdef AC_PLATFORM_WINDOWS
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

ac_status_t ac_mkdir_p(const char *path) {
    if (!path || !path[0]) return AC_ERR_INVALID;
    char tmp[AC_PATH_MAX];
    size_t len = strlen(path);
    if (len >= sizeof(tmp)) return AC_ERR_INVALID;
    memcpy(tmp, path, len + 1);

    for (size_t i = 0; i < len; ++i) {
        if (tmp[i] == '/' || tmp[i] == '\\') {
            if (i == 0) continue;
            if (i == 2 && tmp[1] == ':') continue; /* Drive root e.g. D:\ */
            char saved = tmp[i];
            tmp[i] = '\0';
#ifdef AC_PLATFORM_WINDOWS
            _mkdir(tmp);
#else
            mkdir(tmp, 0755);
#endif
            tmp[i] = saved;
        }
    }
#ifdef AC_PLATFORM_WINDOWS
    _mkdir(tmp);
    DWORD attr = GetFileAttributesA(tmp);
    if (attr == INVALID_FILE_ATTRIBUTES || !(attr & FILE_ATTRIBUTE_DIRECTORY)) {
        return AC_ERR_IO;
    }
#else
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
        return AC_ERR_IO;
    }
#endif
    return AC_OK;
}

bool ac_file_exists(const char *path) {
    if (!path || !path[0]) return false;
#ifdef AC_PLATFORM_WINDOWS
    DWORD attr = GetFileAttributesA(path);
    return (attr != INVALID_FILE_ATTRIBUTES) && !(attr & FILE_ATTRIBUTE_DIRECTORY);
#else
    struct stat st;
    return (stat(path, &st) == 0) && S_ISREG(st.st_mode);
#endif
}

int64_t ac_file_size(const char *path) {
    if (!path || !path[0]) return -1;
#ifdef AC_PLATFORM_WINDOWS
    WIN32_FILE_ATTRIBUTE_DATA fad;
    if (!GetFileAttributesExA(path, GetFileExInfoStandard, &fad)) return -1;
    LARGE_INTEGER sz;
    sz.HighPart = (LONG)fad.nFileSizeHigh;
    sz.LowPart = fad.nFileSizeLow;
    return (int64_t)sz.QuadPart;
#else
    struct stat st;
    if (stat(path, &st) != 0) return -1;
    return (int64_t)st.st_size;
#endif
}

ac_status_t ac_remove_file(const char *path) {
    if (!path || !path[0]) return AC_ERR_INVALID;
    return (remove(path) == 0) ? AC_OK : AC_ERR_IO;
}

ac_status_t ac_arena_init(ac_arena_t *a, size_t capacity_bytes) {
    if (!a || capacity_bytes == 0) return AC_ERR_INVALID;
    memset(a, 0, sizeof(*a));
    a->base = (uint8_t *)ac_aligned_alloc(64, capacity_bytes);
    if (!a->base) return AC_ERR_ALLOC;
    a->capacity = capacity_bytes;
    a->offset = 0;
    a->peak = 0;
    return AC_OK;
}

void *ac_arena_alloc(ac_arena_t *a, size_t size, size_t alignment) {
    if (!a || !a->base || size == 0) return NULL;
    if (alignment == 0) alignment = 64;
    size_t mask = alignment - 1u;
    size_t aligned_off = (a->offset + mask) & ~mask;
    if (aligned_off + size > a->capacity) return NULL;
    void *ptr = a->base + aligned_off;
    a->offset = aligned_off + size;
    if (a->offset > a->peak) a->peak = a->offset;
    return ptr;
}

void *ac_arena_calloc(ac_arena_t *a, size_t count, size_t elem_size, size_t alignment) {
    if (count == 0 || elem_size == 0) return NULL;
    if (count > SIZE_MAX / elem_size) return NULL;
    size_t total = count * elem_size;
    void *p = ac_arena_alloc(a, total, alignment);
    if (p) memset(p, 0, total);
    return p;
}

void ac_arena_reset(ac_arena_t *a) {
    if (!a) return;
    a->offset = 0;
}

void ac_arena_destroy(ac_arena_t *a) {
    if (!a) return;
    ac_aligned_free(a->base);
    memset(a, 0, sizeof(*a));
}
