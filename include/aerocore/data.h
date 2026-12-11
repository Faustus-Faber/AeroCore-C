#ifndef AEROCORE_DATA_H
#define AEROCORE_DATA_H

#include "aerocore/core.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AC_MAX_RUNS          512
#define AC_GEO_PARAM_DIM     16
#define AC_MAX_SPLITS        8
#define AC_F1SURF_MAGIC      0x46533146u /* "F1SF" */
#define AC_F1SURF_VERSION    1u

/* Origin tag so reports never conflate real streamed VTP CFD with synthetic surfaces */
typedef enum {
    AC_SURF_SOURCE_SYNTH = 0,
    AC_SURF_SOURCE_DRIVAERML_VTP = 1
} ac_surf_source_t;

/* Per-run global aerodynamic + geometric metadata from DrivAerML CSVs */
typedef struct {
    int32_t run_id;
    int32_t has_forces;
    int32_t has_geo_params;
    float   cd;
    float   cl;
    float   clf;
    float   clr;
    float   cs;
    float   l_ref;
    float   a_ref;
    float   cor[3];
    float   geo_params[AC_GEO_PARAM_DIM];
} ac_run_meta_t;

/* Deterministic split list (train / val / test run IDs) */
typedef struct {
    char    name[32];
    int32_t *train_ids;
    int32_t  n_train;
    int32_t *val_ids;
    int32_t  n_val;
    int32_t *test_ids;
    int32_t  n_test;
} ac_split_t;

/* Master metadata table for all 484 DrivAerML runs + 8 official splits */
typedef struct {
    ac_run_meta_t runs[AC_MAX_RUNS + 1]; /* Direct indexed by run_id (1..500) */
    int32_t       valid_run_ids[AC_MAX_RUNS];
    int32_t       n_valid_runs;

    /* Normalization stats across valid runs for geo_params */
    float         geo_mean[AC_GEO_PARAM_DIM];
    float         geo_std[AC_GEO_PARAM_DIM];

    ac_split_t    splits[AC_MAX_SPLITS];
    int32_t       n_splits;
} ac_dataset_meta_t;

/* Compact 64-byte-aligned SoA surface representation (.f1surf) */
typedef struct {
    int32_t          run_id;
    int32_t          n_points;
    ac_surf_source_t source;

    /* Reference geometry / normalization */
    float l_ref;
    float a_ref;
    float cor[3];
    float q_inf;
    float total_area;

    /* Ground truth forces from CFD table (or exact surface integral) */
    float cd_gt;
    float cl_gt;
    float clf_gt;
    float clr_gt;
    float cs_gt;

    /* Verified integral from full raw VTP mesh (diagnostic check) */
    float cd_integrated_raw;
    float cl_integrated_raw;

    /* Normalized 16 CAD geometry parameters */
    float geo_params[AC_GEO_PARAM_DIM];

    /* SoA arrays, each length n_points (64-byte aligned) */
    float *px;     /* Surface centroid x [m] */
    float *py;     /* Surface centroid y [m] */
    float *pz;     /* Surface centroid z [m] */
    float *nx;     /* Outward unit normal x */
    float *ny;     /* Outward unit normal y */
    float *nz;     /* Outward unit normal z */
    float *area;   /* Conserved patch area [m^2] */
    float *curv;   /* Local geometric curvature proxy */
    float *cp;     /* Ground-truth pressure coefficient Cp */
    float *taux;   /* Ground-truth dimensionless shear stress Cf_x */
    float *tauy;   /* Ground-truth dimensionless shear stress Cf_y */
    float *tauz;   /* Ground-truth dimensionless shear stress Cf_z */
} ac_surface_t;

/* Integrated aerodynamic coefficients */
typedef struct {
    float cd;
    float cl;
    float clf;
    float clr;
    float cs;
    float cm;
    float balance_front_pct; /* 100 * clf / cl (clamped if |cl| tiny) */
} ac_aero_forces_t;

/* Metadata loading & splitting */
void        ac_meta_init(ac_dataset_meta_t *meta);
void        ac_meta_free(ac_dataset_meta_t *meta);
ac_status_t ac_meta_load_force_csv(ac_dataset_meta_t *meta, const char *csv_path);
ac_status_t ac_meta_load_geo_csv(ac_dataset_meta_t *meta, const char *csv_path);
ac_status_t ac_meta_load_manifest_json(ac_dataset_meta_t *meta, const char *json_path);
ac_status_t ac_meta_load_dir(ac_dataset_meta_t *meta, const char *meta_dir);
const ac_split_t *ac_meta_find_split(const ac_dataset_meta_t *meta, const char *name);
ac_status_t ac_meta_load_geo_ref_csv(const char *csv_path, float *l_ref, float *a_ref, float cor[3]);

/* Pure-C HTTP/HTTPS Downloader (WinHTTP on Windows, zero external libs) */
ac_status_t ac_http_download_file(const char *url, const char *dst_path, int verbose);
ac_status_t ac_drivaer_fetch_metadata(const char *meta_dir, int verbose);
ac_status_t ac_drivaer_stream_run_to_f1surf(
    const ac_config_t *cfg,
    const ac_dataset_meta_t *meta,
    int32_t run_id,
    int verbose
);
/* Parallel multi-threaded WinHTTP streamer (n_workers=1..4) strictly via cfg->tmp_dir (E:\) */
int ac_drivaer_stream_batch_parallel(
    const ac_config_t *cfg,
    const ac_dataset_meta_t *meta,
    const int32_t *run_ids,
    int n_runs,
    int n_workers
);

/* Surface allocation, binary .f1surf I/O, and physics force integration */
ac_status_t ac_surface_alloc(ac_surface_t *s, int32_t n_points);
void        ac_surface_free(ac_surface_t *s);
ac_status_t ac_surface_save(const ac_surface_t *s, const char *path);
ac_status_t ac_surface_load(ac_surface_t *s, const char *path);
void        ac_surface_integrate_forces(
    const ac_surface_t *s,
    const float *cp_override,
    const float *taux_override,
    const float *tauy_override,
    const float *tauz_override,
    ac_aero_forces_t *out
);

/* Streaming zero-zlib Base64 VTP + NumPy .npy parser */
ac_status_t ac_npy_load_f32_1d(const char *path, float **out_data, size_t *out_count);
ac_status_t ac_vtp_stream_parse_to_surface(
    const char *vtp_path,
    const char *area_npy_path,
    const ac_run_meta_t *run_meta,
    int32_t target_points,
    uint64_t seed,
    ac_surface_t *out_surf
);

/* Offline synthetic parametric automotive/wing surface generator (0 MB download) */
ac_status_t ac_synth_generate_surface(
    const ac_run_meta_t *run_meta,
    const float geo_mean[AC_GEO_PARAM_DIM],
    const float geo_std[AC_GEO_PARAM_DIM],
    int32_t n_points,
    uint64_t seed,
    ac_surface_t *out_surf
);

/* Generate a deterministic offline synthetic dataset (for CI tests when offline) */
ac_status_t ac_synth_populate_meta(ac_dataset_meta_t *meta, int32_t n_runs, uint64_t seed);

#ifdef __cplusplus
}
#endif

#endif /* AEROCORE_DATA_H */
