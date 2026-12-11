#include "aerocore/core.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s (line %d)\n", msg, __LINE__); \
        return 1; \
    } \
} while (0)

int main(void) {
    printf("=== AeroCore-C Phase 1 Core Tests ===\n");

    /* 1. 64-byte aligned arena allocator */
    ac_arena_t arena;
    CHECK(ac_arena_init(&arena, 1024 * 1024) == AC_OK, "arena init");
    void *p1 = ac_arena_alloc(&arena, 13, 64);
    void *p2 = ac_arena_calloc(&arena, 128, sizeof(float), 64);
    CHECK(p1 != NULL && p2 != NULL, "arena alloc non-null");
    CHECK(((uintptr_t)p1 % 64u) == 0, "p1 64-byte aligned");
    CHECK(((uintptr_t)p2 % 64u) == 0, "p2 64-byte aligned");
    float *fp = (float *)p2;
    for (int i = 0; i < 128; ++i) CHECK(fp[i] == 0.0f, "calloc zeroed");
    ac_arena_reset(&arena);
    CHECK(arena.offset == 0 && arena.peak >= 512, "arena reset preserves peak");
    ac_arena_destroy(&arena);

    /* 2. Deterministic RNG reproducibility */
    ac_rng_t r1, r2;
    ac_rng_seed(&r1, 42ULL);
    ac_rng_seed(&r2, 42ULL);
    double sum = 0.0, sum_sq = 0.0;
    const int N = 20000;
    for (int i = 0; i < N; ++i) {
        float a = ac_rng_normal_f32(&r1);
        float b = ac_rng_normal_f32(&r2);
        CHECK(a == b, "deterministic normal sequence");
        sum += a;
        sum_sq += (double)a * a;
    }
    double mean = sum / N;
    double var  = sum_sq / N - mean * mean;
    CHECK(fabs(mean) < 0.05 && fabs(var - 1.0) < 0.08, "normal distribution moments");

    /* 3. INI Config parser */
    ac_config_t cfg;
    CHECK(ac_config_load_ini(&cfg, "D:\\Projects\\F1N\\configs\\default.ini") == AC_OK, "load default.ini");
    CHECK(cfg.d_model >= 64 && cfg.n_slices >= 16 && (cfg.d_model % cfg.n_heads) == 0, "model params loaded");
    CHECK(cfg.seed == 42ULL && cfg.n_points >= 1024, "training/data params loaded");
    ac_config_print(&cfg);

    /* 4. Live NVML telemetry + FIA 125 kW power budget math */
    ac_nvml_t nv;
    ac_nvml_sample_t sample;
    double watts = 120.0, vram = 512.0;
    if (ac_nvml_init(&nv, 0) == AC_OK) {
        CHECK(ac_nvml_sample(&nv, &sample) == AC_OK, "nvml live sample");
        printf("[NVML] GPU: %s | Power: %.2f W / %.1f W | VRAM: %.1f / %.1f MB | Temp: %u C\n",
               nv.gpu_name, sample.power_watts, nv.power_limit_watts,
               sample.vram_used_mb, sample.vram_total_mb, sample.temp_c);
        watts = sample.power_watts;
        vram = sample.vram_used_mb;
        ac_nvml_shutdown(&nv);
    } else {
        printf("[NVML] Unavailable on host, using TDP fallback.\n");
    }

    ac_fia_power_budget_t pb;
    ac_fia_compute_power_budget(&cfg, watts, vram, 4.5, &pb);
    CHECK(fabs(pb.ref_pool_kw - 11.2) < 1e-6, "16x 700W = 11.2 kW");
    CHECK(fabs(pb.ref_pool_breakeven_speedup - (125.0 / 113.8)) < 1e-5, "FIA 125 kW break-even formula");
    printf("[FIA 2028 TTDP] 16x H100 = %.2f kW (%.2f%% of 125 kW) -> break-even speedup >= %.4fx\n",
           pb.ref_pool_kw, pb.ref_pool_pct_of_125kw, pb.ref_pool_breakeven_speedup);

    printf("[PASS] All Phase 1 core tests passed.\n");
    return 0;
}
