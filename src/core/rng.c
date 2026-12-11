#include "aerocore/core.h"

#include <math.h>

static uint64_t splitmix64_next(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void ac_rng_seed(ac_rng_t *rng, uint64_t seed) {
    uint64_t s = seed;
    uint64_t initstate = splitmix64_next(&s);
    uint64_t initseq   = splitmix64_next(&s);
    rng->state = 0ULL;
    rng->inc = (initseq << 1u) | 1ULL;
    rng->has_spare = 0;
    rng->spare = 0.0f;
    (void)ac_rng_u32(rng);
    rng->state += initstate;
    (void)ac_rng_u32(rng);
}

uint32_t ac_rng_u32(ac_rng_t *rng) {
    uint64_t oldstate = rng->state;
    rng->state = oldstate * 6364136223846793005ULL + rng->inc;
    uint32_t xorshifted = (uint32_t)(((oldstate >> 18u) ^ oldstate) >> 27u);
    uint32_t rot = (uint32_t)(oldstate >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((0u - rot) & 31u));
}

uint64_t ac_rng_u64(ac_rng_t *rng) {
    uint64_t hi = (uint64_t)ac_rng_u32(rng);
    uint64_t lo = (uint64_t)ac_rng_u32(rng);
    return (hi << 32u) | lo;
}

float ac_rng_f32(ac_rng_t *rng) {
    /* 24 bits of uniform precision in [0, 1) */
    return (float)(ac_rng_u32(rng) >> 8u) * (1.0f / 16777216.0f);
}

float ac_rng_normal_f32(ac_rng_t *rng) {
    if (rng->has_spare) {
        rng->has_spare = 0;
        return rng->spare;
    }
    float u1 = ac_rng_f32(rng);
    float u2 = ac_rng_f32(rng);
    if (u1 < 1e-7f) u1 = 1e-7f;
    float r = sqrtf(-2.0f * logf(u1));
    float theta = 6.2831853071795864769f * u2;
    rng->spare = r * sinf(theta);
    rng->has_spare = 1;
    return r * cosf(theta);
}

void ac_rng_shuffle_i32(ac_rng_t *rng, int32_t *arr, size_t n) {
    if (!arr || n < 2) return;
    for (size_t i = n - 1; i > 0; --i) {
        size_t j = (size_t)(ac_rng_u64(rng) % (uint64_t)(i + 1));
        int32_t tmp = arr[i];
        arr[i] = arr[j];
        arr[j] = tmp;
    }
}
