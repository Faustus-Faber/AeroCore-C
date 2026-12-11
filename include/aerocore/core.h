#ifndef AEROCORE_CORE_H
#define AEROCORE_CORE_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------------------------------------------------------
 * FIA Regulatory Constants (Section F, 2025-2027 ATR & 2028+ RDAD)
 * -------------------------------------------------------------------------- */
#define AC_FIA_TTDP_CAP_WATTS     125000.0   /* Article F4.10.8: 125 kW TTDP cap */
#define AC_FIA_RADG_BASELINE      2000       /* Article F4.10.2: 2,000 RADGs/ADP */
#define AC_FIA_AUH_BASELINE       6000000.0  /* 2025-2027: 6 MAUh / ATP */
#define AC_DRAG_COUNT_SCALE       1000.0     /* 1 drag count = 0.001 Cd */
#define AC_DOWNFORCE_POINT_SCALE  100.0      /* 1 downforce point = 0.01 Cl */

/* DrivAerML reference freestream properties (Ashton et al., 2024) */
#define AC_DRIVAER_U_INF          38.889f    /* 140 km/h in m/s */
#define AC_DRIVAER_RHO            1.225f     /* kg/m^3 */
#define AC_DRIVAER_Q_INF          (0.5f * AC_DRIVAER_RHO * AC_DRIVAER_U_INF * AC_DRIVAER_U_INF)

#define AC_PATH_MAX               512
#define AC_NAME_MAX               128

/* --------------------------------------------------------------------------
 * Status Codes
 * -------------------------------------------------------------------------- */
typedef enum {
    AC_OK = 0,
    AC_ERR_ALLOC = -1,
    AC_ERR_IO = -2,
    AC_ERR_PARSE = -3,
    AC_ERR_NET = -4,
    AC_ERR_CUDA = -5,
    AC_ERR_INVALID = -6,
    AC_ERR_MATH = -7
} ac_status_t;

/* --------------------------------------------------------------------------
 * Platform Utilities (Portable ISO C11 + thin Win32/POSIX shims)
 * -------------------------------------------------------------------------- */
double   ac_time_sec(void);
void    *ac_aligned_alloc(size_t alignment, size_t size);
void     ac_aligned_free(void *ptr);
ac_status_t ac_mkdir_p(const char *path);
bool     ac_file_exists(const char *path);
int64_t  ac_file_size(const char *path);
ac_status_t ac_remove_file(const char *path);

/* --------------------------------------------------------------------------
 * 64-Byte Aligned Linear Arena Allocator
 * -------------------------------------------------------------------------- */
typedef struct {
    uint8_t *base;
    size_t   capacity;
    size_t   offset;
    size_t   peak;
} ac_arena_t;

ac_status_t ac_arena_init(ac_arena_t *a, size_t capacity_bytes);
void       *ac_arena_alloc(ac_arena_t *a, size_t size, size_t alignment);
void       *ac_arena_calloc(ac_arena_t *a, size_t count, size_t elem_size, size_t alignment);
void        ac_arena_reset(ac_arena_t *a);
void        ac_arena_destroy(ac_arena_t *a);

/* --------------------------------------------------------------------------
 * Deterministic PCG64 / SplitMix64 RNG
 * -------------------------------------------------------------------------- */
typedef struct {
    uint64_t state;
    uint64_t inc;
    int      has_spare;
    float    spare;
} ac_rng_t;

void     ac_rng_seed(ac_rng_t *rng, uint64_t seed);
uint32_t ac_rng_u32(ac_rng_t *rng);
uint64_t ac_rng_u64(ac_rng_t *rng);
float    ac_rng_f32(ac_rng_t *rng);         /* Uniform [0, 1) */
float    ac_rng_normal_f32(ac_rng_t *rng);  /* N(0, 1) */
void     ac_rng_shuffle_i32(ac_rng_t *rng, int32_t *arr, size_t n);

/* --------------------------------------------------------------------------
 * Configuration Struct (Loaded from INI, Zero External Libs)
 * -------------------------------------------------------------------------- */
typedef struct {
    /* [paths] */
    char meta_dir[AC_PATH_MAX];
    char surf_dir[AC_PATH_MAX];
    char tmp_dir[AC_PATH_MAX];
    char out_dir[AC_PATH_MAX];
    char ckpt_dir[AC_PATH_MAX];

    /* [dataset] */
    char split_name[AC_NAME_MAX];
    int  n_points;
    int  stream_limit;
    int  delete_raw_vtp;

    /* [model] */
    int  d_model;
    int  n_slices;
    int  n_heads;
    int  n_layers;
    int  fourier_bands;

    /* [training] */
    uint64_t seed;
    int      epochs;
    int      batch_size;
    float    lr;
    float    weight_decay;
    float    grad_clip;
    float    lambda_cp;
    float    lambda_tau;
    float    lambda_force;

    /* [gp_ood] */
    float lengthscale;
    float signal_var;
    float noise_var;
    int   opt_steps;
    float sigma_mult;

    /* [adjoint] */
    float morph_step_mm;
    float morph_max_mm;
    int   smooth_iters;
    char  objective[AC_NAME_MAX];

    /* [fia] */
    double fia_ttdp_kw;
    double gpu_tdp_watts;
    int    cluster_gpu_count;
    double ref_gpu_tdp_watts;
} ac_config_t;

void        ac_config_defaults(ac_config_t *cfg);
ac_status_t ac_config_load_ini(ac_config_t *cfg, const char *ini_path);
void        ac_config_print(const ac_config_t *cfg);

/* --------------------------------------------------------------------------
 * Live NVIDIA NVML Power, VRAM & FIA 125 kW TTDP Telemetry Profiler
 * -------------------------------------------------------------------------- */
typedef struct {
    int    initialized;
    int    device_index;
    char   gpu_name[AC_NAME_MAX];
    double power_limit_watts;
    double total_vram_mb;
} ac_nvml_t;

typedef struct {
    double power_watts;
    double vram_used_mb;
    double vram_total_mb;
    unsigned int temp_c;
    unsigned int gpu_util_pct;
    unsigned int mem_util_pct;
} ac_nvml_sample_t;

typedef struct {
    double measured_avg_watts;
    double measured_peak_vram_mb;
    double latency_ms_per_car;
    double energy_mj_per_car;
    double cars_per_kwh;
    double local_pct_of_125kw;
    double ref_pool_kw;
    double ref_pool_pct_of_125kw;
    double ref_pool_breakeven_speedup;
} ac_fia_power_budget_t;

ac_status_t ac_nvml_init(ac_nvml_t *nv, int device_index);
ac_status_t ac_nvml_sample(const ac_nvml_t *nv, ac_nvml_sample_t *out);
void        ac_nvml_shutdown(ac_nvml_t *nv);

void ac_fia_compute_power_budget(
    const ac_config_t *cfg,
    double avg_watts,
    double peak_vram_mb,
    double latency_ms_per_car,
    ac_fia_power_budget_t *out
);

#ifdef __cplusplus
}
#endif

#endif /* AEROCORE_CORE_H */
