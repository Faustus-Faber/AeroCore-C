#ifndef AEROCORE_GEOTRANSOLVER_H
#define AEROCORE_GEOTRANSOLVER_H

#include "aerocore/core.h"
#include "aerocore/data.h"
#include "aerocore/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AC_CKPT_MAGIC    0x4B433146u /* "F1CK" */
#define AC_CKPT_VERSION  5u

/* Opaque Depthwise Upwind-GeoTransolver-C v4 GPU Neural Operator handle */
typedef struct ac_geotransolver ac_geotransolver_t;

typedef struct {
    int n_points;
    int d_model;
    int n_slices;
    int n_heads;
    int n_layers;
    int fourier_bands;
    int d_in;      /* 14 local mesh + 6 * fourier_bands (ZERO CAD CSV, ZERO car-ID memorization!) */
    int d_ff;      /* 2 * d_model */
} ac_gt_arch_t;

/* Multi-View 100% 3D Mesh-Only Aerodynamic Representations (ZERO geo_parameters_all.csv!):
 *   View A (22D Core F1 Physics): Global scales, Gauss volume fullness, Buckingham-Pi drag areas,
 *           ground-relative fastback/deck/underbody/diffuser morphometry, boat-tailing & windshield.
 *   View B (57D Continuous 3D OML): 8-station longitudinal top elevation/slope, underbody clearance,
 *           side-flank width, Sears-Haack windward/leeward drag-area curve & Newtonian drag. */
#define AC_MESH_INV_DIM 22
#define AC_OML_PROF_DIM 57
void ac_compute_mesh_invariants(const ac_surface_t *s, float out[AC_MESH_INV_DIM]);
void ac_compute_oml_profile(const ac_surface_t *s, float out[AC_OML_PROF_DIM]);

typedef struct {
    float  total_loss;
    double total_loss_f64;
    float  cp_mse;
    float  tau_mse;
    float  force_mse;
    float  cp_rel_l2_pct;
    float  tau_rel_l2_pct;
    ac_aero_forces_t pred_forces;
} ac_gt_eval_out_t;

typedef struct {
    int    epoch;
    float  train_loss;
    float  val_loss;
    float  val_cd_mae_counts; /* 1 drag count = 0.001 Cd */
    float  val_cl_mae_pts;    /* 1 downforce point = 0.01 Cl */
    float  val_cp_rel_l2_pct;
    double epoch_sec;
} ac_train_log_t;

/* Lifecycle & architecture */
ac_status_t ac_gt_create(
    ac_geotransolver_t **out_model,
    ac_gpu_ctx_t *ctx,
    const ac_config_t *cfg
);
void ac_gt_destroy(ac_geotransolver_t *m);
void ac_gt_get_arch(const ac_geotransolver_t *m, ac_gt_arch_t *out_arch);
size_t ac_gt_param_count(const ac_geotransolver_t *m);
size_t ac_gt_vram_bytes(const ac_geotransolver_t *m);

/* Forward inference on a single surface (computes Cp, Tau, integrated forces, and latent embedding) */
ac_status_t ac_gt_forward(
    ac_geotransolver_t *m,
    const ac_surface_t *surf,
    ac_gt_eval_out_t *out_eval,
    float *out_cp,          /* optional host [n_points] */
    float *out_tau,         /* optional host [n_points * 3] */
    float *out_embedding    /* optional host [d_model] */
);

/* Exact bilateral Y-symmetry Test-Time Augmentation forward pass (averages flip_y=0 and flip_y=1) */
ac_status_t ac_gt_forward_sym(
    ac_geotransolver_t *m,
    const ac_surface_t *surf,
    ac_gt_eval_out_t *out_eval,
    float *out_cp,          /* optional host [n_points] */
    float *out_tau          /* optional host [n_points * 3] */
);

/* Training utilities: zero grads, accumulate 1-sample forward+backward, AdamW step
 * flip_y != 0 applies exact physical bilateral Y-symmetry augmentation (py->-py, ny->-ny, tauy->-tauy). */
ac_status_t ac_gt_zero_grad(ac_geotransolver_t *m);
ac_status_t ac_gt_forward_backward(
    ac_geotransolver_t *m,
    const ac_surface_t *surf,
    float loss_scale,
    float lambda_cp,
    float lambda_tau,
    float lambda_force,
    int flip_y,
    ac_gt_eval_out_t *out_eval
);
ac_status_t ac_gt_adamw_step(
    ac_geotransolver_t *m,
    float lr,
    float weight_decay,
    float grad_clip
);

/* Bare-CUDA Stochastic Weight Averaging (SWA, Izmailov et al. 2018) for flat-basin generalization */
ac_status_t ac_gt_swa_reset(ac_geotransolver_t *m);
ac_status_t ac_gt_swa_accum(ac_geotransolver_t *m);
ac_status_t ac_gt_swa_apply(ac_geotransolver_t *m);

/* FIA Article F4.7.5a(v) Exact Surface-Coordinate Adjoint Backprop:
 * Computes exact d(w_cd * Cd_hat + w_cl * Cl_hat + w_clf * Clf_hat) / d(px, py, pz)
 * directly through the CUDA physics-attention operator + differentiable force integrator! */
ac_status_t ac_gt_compute_coord_gradients(
    ac_geotransolver_t *m,
    const ac_surface_t *surf,
    float w_cd,
    float w_cl,
    float w_clf,
    float *out_dpx,         /* host [n_points] */
    float *out_dpy,         /* host [n_points] */
    float *out_dpz,         /* host [n_points] */
    ac_aero_forces_t *out_pred_forces
);

/* Binary checkpoint persistence (.f1ckpt) */
ac_status_t ac_gt_save_checkpoint(const ac_geotransolver_t *m, const char *path);
ac_status_t ac_gt_load_checkpoint(ac_geotransolver_t *m, const char *path);

/* Internal testing hook: read/perturb flattened weight vector for finite-difference gradcheck */
ac_status_t ac_gt_debug_get_param(const ac_geotransolver_t *m, size_t idx, float *val, float *grad);
ac_status_t ac_gt_debug_set_param(ac_geotransolver_t *m, size_t idx, float val);

#ifdef __cplusplus
}
#endif

#endif /* AEROCORE_GEOTRANSOLVER_H */
