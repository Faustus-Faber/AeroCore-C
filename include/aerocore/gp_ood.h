#ifndef AEROCORE_GP_OOD_H
#define AEROCORE_GP_OOD_H

#include "aerocore/core.h"
#include "aerocore/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ac_gp_model ac_gp_model_t;

typedef struct {
    float mean;
    float std;
    float ood_score; /* max(|pred_integrated - mean|, sigma_mult * std) */
} ac_gp_pred_t;

/* Comprehensive F1-Grade Evaluation Metrics (Zero toy R^2-only reporting) */
typedef struct {
    char  split_label[64];
    int   n_samples;

    /* Integral aerodynamic accuracy */
    float cd_mae_counts;       /* 1 drag count = 0.001 Cd */
    float cd_rmse_counts;
    float cd_p95_counts;       /* 95th percentile tail error in drag counts */
    float cd_r2;
    float cd_spearman;

    float cl_mae_points;       /* 1 downforce point = 0.01 Cl */
    float cl_r2;
    float cl_spearman;

    float clf_mae_points;      /* Front lift error in downforce points */
    float clr_mae_points;      /* Rear lift error in downforce points */
    float balance_mae_pts;     /* |Clf - Clf_gt| + |Clr - Clr_gt| shift proxy */

    /* Surface field accuracy */
    float cp_rel_l2_pct;
    float tau_rel_l2_pct;

    /* Distance-Aware OOD Uncertainty & Selective-Risk Abstention */
    float mean_gp_std_counts;
    float mean_ood_score_counts;
    float uq_error_spearman;       /* Spearman corr(u_OOD, |Cd_err|) */
    float abstention_mae_80pct;    /* Cd MAE on most confident 80% */
    float abstention_mae_50pct;    /* Cd MAE on most confident 50% */
    float ood_auroc_vs_id;         /* AUROC separating this OOD split from ID test (0 if ID) */
} ac_eval_metrics_t;

/* Lifecycle & Fitting via cuSOLVER Cholesky on GPU */
ac_status_t ac_gp_create(
    ac_gp_model_t **out_gp,
    int d_nn,
    int d_geo,
    float init_ls_nn,
    float init_ls_geo,
    float init_sig_var,
    float init_noise_var
);
void ac_gp_destroy(ac_gp_model_t *gp);

/* Fit GP on training embeddings [n_train x (d_nn + d_geo)] and targets y [n_train].
 * Automatically optimizes (ls_nn, ls_geo, sig_var, noise_var) via GPU Log Marginal Likelihood! */
ac_status_t ac_gp_fit(
    ac_gp_model_t *gp,
    const float *X_train,
    const float *y_train,
    int n_train,
    int opt_steps,
    float *out_best_lml
);

/* Predict posterior mean, calibrated std, and dual-consistency OOD score for n_test queries */
ac_status_t ac_gp_predict(
    const ac_gp_model_t *gp,
    const float *X_test,
    const float *integrated_preds, /* optional; pass NULL if only GP mean/std needed */
    int n_test,
    float sigma_mult,
    ac_gp_pred_t *out_preds
);

/* Compute full F1 metrics struct from arrays of length n */
void ac_compute_f1_metrics(
    const char *split_label,
    int n,
    const float *cd_gt,  const float *cd_pred,
    const float *cl_gt,  const float *cl_pred,
    const float *clf_gt, const float *clf_pred,
    const float *clr_gt, const float *clr_pred,
    const float *cp_rel_l2_each,
    const float *tau_rel_l2_each,
    const ac_gp_pred_t *gp_cd_preds,
    ac_eval_metrics_t *out_metrics
);

/* Compute exact ROC AUC separating ID OOD-scores from OOD OOD-scores */
float ac_compute_auroc(const float *id_scores, int n_id, const float *ood_scores, int n_ood);
float ac_compute_spearman(const float *a, const float *b, int n);

void ac_print_f1_metrics(const ac_eval_metrics_t *m);

#ifdef __cplusplus
}
#endif

#endif /* AEROCORE_GP_OOD_H */
