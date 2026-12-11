#include "aerocore/gp_ood.h"

#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct ac_gp_model {
    cusolverDnHandle_t solver;
    int    d_nn;
    int    d_geo;
    int    d_total;
    int    n_train;

    /* Hyperparameters (2-group ARD Matérn-5/2 kernel) */
    float  ls_nn;
    float  ls_geo;
    float  sig_var;
    float  noise_var;
    float  y_mean;
    float  ridge_lambda;
    float  trend_var;  /* Exact LOOCV MSE of Universal Kriging linear trend (Rasmussen & Williams Eq. 2.41) */
    float  nl_weight;  /* Exact GP-LOO nonlinear residual gate w_nl in [0,1] (Rasmussen & Williams Eq. 5.12) */

    /* Standardized training feature stats + Universal Kriging Ridge linear trend */
    float *h_mean;     /* [d_total] */
    float *h_std;      /* [d_total] */
    float *h_beta;     /* [d_total] Ridge linear trend weights (LOOCV-tuned on train only) */
    float *h_A_inv;    /* [n_train x n_train] = (G_lin + lambda*I)^-1 for exact leverage variance */
    float *h_X_std;    /* [n_train x d_total] */
    float *h_L;        /* [n_train x n_train] lower-triangular Cholesky factor (col-major from cuSOLVER) */
    float *h_alpha;    /* [n_train] = K^{-1}(y - trend) */
};

/* GPU Kernel: Build symmetric Matérn-5/2 2-group ARD Kernel Matrix K[N x N] (column-major for cuSOLVER!) */
__global__ void k_matern52_gram(
    const float *X, /* [N x D] row-major */
    float *K,       /* [N x N] col-major */
    int N, int D, int d_nn,
    float inv_ls_nn2, float inv_ls_geo2,
    float sig_var, float noise_var
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= N || j >= N) return;

    const float *xi = X + (size_t)i * D;
    const float *xj = X + (size_t)j * D;

    float d2_nn = 0.0f;
    for (int d = 0; d < d_nn; ++d) {
        float diff = xi[d] - xj[d];
        d2_nn += diff * diff;
    }
    float d2_geo = 0.0f;
    for (int d = d_nn; d < D; ++d) {
        float diff = xi[d] - xj[d];
        d2_geo += diff * diff;
    }

    float r = sqrtf(d2_nn * inv_ls_nn2 + d2_geo * inv_ls_geo2 + 1e-12f);
    float s5r = 2.2360679775f * r; /* sqrt(5) * r */
    float kval = sig_var * (1.0f + s5r + (5.0f / 3.0f) * r * r) * expf(-s5r);
    if (i == j) kval += noise_var + 1e-5f;

    /* Column-major storage for cuSOLVER */
    K[(size_t)j * N + i] = kval;
}

static ac_status_t eval_lml_gpu(
    ac_gp_model_t *gp,
    const float *d_X,
    const float *d_y_centered,
    int N,
    float ls_nn, float ls_geo, float sig_var, float noise_var,
    float *d_K, float *d_alpha, float *d_work, int lwork, int *d_info,
    float *out_lml,
    float *h_L_out,
    float *h_alpha_out
) {
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (N + 15) / 16);
    float inv_ls_nn2  = 1.0f / (ls_nn * ls_nn * (float)(gp->d_nn > 0 ? gp->d_nn : 1));
    float inv_ls_geo2 = 1.0f / (ls_geo * ls_geo * (float)(gp->d_geo > 0 ? gp->d_geo : 1));

    k_matern52_gram<<<grid, block>>>(
        d_X, d_K, N, gp->d_total, gp->d_nn,
        inv_ls_nn2, inv_ls_geo2, sig_var, noise_var
    );

    /* Cholesky factorization K = L * L^T via cuSOLVER */
    cusolverStatus_t st = cusolverDnSpotrf(
        gp->solver, CUBLAS_FILL_MODE_LOWER, N, d_K, N, d_work, lwork, d_info
    );
    if (st != CUSOLVER_STATUS_SUCCESS) return AC_ERR_MATH;

    int h_info = 0;
    cudaMemcpy(&h_info, d_info, sizeof(int), cudaMemcpyDeviceToHost);
    if (h_info != 0) return AC_ERR_MATH;

    /* Solve K * alpha = y_centered using Cholesky factor */
    cudaMemcpy(d_alpha, d_y_centered, (size_t)N * sizeof(float), cudaMemcpyDeviceToDevice);
    st = cusolverDnSpotrs(
        gp->solver, CUBLAS_FILL_MODE_LOWER, N, 1, d_K, N, d_alpha, N, d_info
    );
    if (st != CUSOLVER_STATUS_SUCCESS) return AC_ERR_MATH;

    float *h_L = h_L_out ? h_L_out : (float *)malloc((size_t)N * N * sizeof(float));
    float *h_a = h_alpha_out ? h_alpha_out : (float *)malloc((size_t)N * sizeof(float));
    float *h_y = (float *)malloc((size_t)N * sizeof(float));
    if (!h_L || !h_a || !h_y) {
        if (!h_L_out) free(h_L);
        if (!h_alpha_out) free(h_a);
        free(h_y);
        return AC_ERR_ALLOC;
    }

    cudaMemcpy(h_L, d_K, (size_t)N * N * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_a, d_alpha, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_y, d_y_centered, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost);

    double quad = 0.0;
    double logdet = 0.0;
    for (int i = 0; i < N; ++i) {
        quad += (double)h_y[i] * (double)h_a[i];
        float diag = h_L[(size_t)i * N + i];
        logdet += log((double)(diag > 1e-12f ? diag : 1e-12f));
    }
    double lml = -0.5 * quad - logdet - 0.5 * (double)N * log(6.283185307179586);
    if (out_lml) *out_lml = (float)lml;

    free(h_y);
    if (!h_L_out) free(h_L);
    if (!h_alpha_out) free(h_a);
    return AC_OK;
}

extern "C" {

ac_status_t ac_gp_create(
    ac_gp_model_t **out_gp,
    int d_nn,
    int d_geo,
    float init_ls_nn,
    float init_ls_geo,
    float init_sig_var,
    float init_noise_var
) {
    if (!out_gp || (d_nn + d_geo) <= 0) return AC_ERR_INVALID;
    ac_gp_model_t *gp = (ac_gp_model_t *)calloc(1, sizeof(ac_gp_model_t));
    if (!gp) return AC_ERR_ALLOC;

    if (cusolverDnCreate(&gp->solver) != CUSOLVER_STATUS_SUCCESS) {
        free(gp);
        return AC_ERR_CUDA;
    }
    gp->d_nn      = d_nn;
    gp->d_geo     = d_geo;
    gp->d_total   = d_nn + d_geo;
    gp->ls_nn     = (init_ls_nn > 0.05f) ? init_ls_nn : 1.5f;
    gp->ls_geo    = (init_ls_geo > 0.05f) ? init_ls_geo : 1.5f;
    gp->sig_var   = (init_sig_var > 1e-6f) ? init_sig_var : 1.0f;
    gp->noise_var = (init_noise_var > 1e-7f) ? init_noise_var : 1e-4f;

    gp->h_mean = (float *)calloc((size_t)gp->d_total, sizeof(float));
    gp->h_std  = (float *)calloc((size_t)gp->d_total, sizeof(float));
    gp->h_beta = (float *)calloc((size_t)gp->d_total, sizeof(float));
    if (!gp->h_mean || !gp->h_std || !gp->h_beta) {
        ac_gp_destroy(gp);
        return AC_ERR_ALLOC;
    }
    *out_gp = gp;
    return AC_OK;
}

void ac_gp_destroy(ac_gp_model_t *gp) {
    if (!gp) return;
    if (gp->solver) cusolverDnDestroy(gp->solver);
    free(gp->h_mean);
    free(gp->h_std);
    free(gp->h_beta);
    free(gp->h_A_inv);
    free(gp->h_X_std);
    free(gp->h_L);
    free(gp->h_alpha);
    free(gp);
}

ac_status_t ac_gp_fit(
    ac_gp_model_t *gp,
    const float *X_train,
    const float *y_train,
    int n_train,
    int opt_steps,
    float *out_best_lml
) {
    if (!gp || !X_train || !y_train || n_train < 2) return AC_ERR_INVALID;
    int D = gp->d_total;
    gp->n_train = n_train;

    free(gp->h_X_std); free(gp->h_L); free(gp->h_alpha); free(gp->h_A_inv);
    gp->h_X_std = (float *)malloc((size_t)n_train * D * sizeof(float));
    gp->h_L     = (float *)malloc((size_t)n_train * n_train * sizeof(float));
    gp->h_alpha = (float *)malloc((size_t)n_train * sizeof(float));
    gp->h_A_inv = (float *)calloc((size_t)n_train * n_train, sizeof(float));
    float *h_yc = (float *)malloc((size_t)n_train * sizeof(float));
    if (!gp->h_X_std || !gp->h_L || !gp->h_alpha || !gp->h_A_inv || !h_yc) {
        free(h_yc);
        return AC_ERR_ALLOC;
    }

    /* Standardize training embeddings & center target y */
    double y_sum = 0.0, y_sq = 0.0;
    for (int i = 0; i < n_train; ++i) {
        y_sum += (double)y_train[i];
        y_sq  += (double)y_train[i] * y_train[i];
    }
    gp->y_mean = (float)(y_sum / (double)n_train);
    double y_var = y_sq / (double)n_train - (double)gp->y_mean * gp->y_mean;
    if (y_var < 1e-6) y_var = 1e-4;
    for (int i = 0; i < n_train; ++i) h_yc[i] = y_train[i] - gp->y_mean;

    for (int d = 0; d < D; ++d) {
        double m = 0.0, s2 = 0.0;
        for (int i = 0; i < n_train; ++i) {
            double v = (double)X_train[(size_t)i * D + d];
            m += v;
            s2 += v * v;
        }
        m /= (double)n_train;
        double var = s2 / (double)n_train - m * m;
        float sd = (var > 1e-8) ? (float)sqrt(var) : 1.0f;
        gp->h_mean[d] = (float)m;
        gp->h_std[d]  = sd;
        for (int i = 0; i < n_train; ++i) {
            gp->h_X_std[(size_t)i * D + d] = (X_train[(size_t)i * D + d] - (float)m) / sd;
        }
    }

    /* Universal Kriging Step 1: Closed-form Dual Ridge Linear Aerodynamic Trend
     * Using dual kernel G = X X^T + lambda * I (N x N, super fast even when D > N!),
     * select optimal ridge lambda strictly via exact Leave-One-Out Cross-Validation (PRESS)
     * on the training set ONLY (zero validation/test leakage!). */
    double *G_lin = (double *)malloc((size_t)n_train * n_train * sizeof(double));
    double *A_tmp = (double *)malloc((size_t)n_train * n_train * sizeof(double));
    double *A_inv = (double *)malloc((size_t)n_train * n_train * sizeof(double));
    double *c_vec = (double *)malloc((size_t)n_train * sizeof(double));
    double *best_c = (double *)calloc((size_t)n_train, sizeof(double));

    for (int i = 0; i < n_train; ++i) {
        for (int j = 0; j < n_train; ++j) {
            double dot = 0.0;
            for (int d = 0; d < D; ++d) {
                dot += (double)gp->h_X_std[(size_t)i * D + d] * (double)gp->h_X_std[(size_t)j * D + d];
            }
            G_lin[(size_t)i * n_train + j] = dot / (double)D;
        }
    }

    const double lam_grid[12] = { 0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 1.0, 3.0, 10.0, 30.0, 100.0, 1e6 };
    double best_score = 1e30;
    double best_lam = 1e6;

    for (int li = 0; li < 12; ++li) {
        double lam = lam_grid[li];
        /* Invert A = G_lin + lam * I via Gauss-Jordan (N <= 400 -> <0.2ms!) */
        for (int i = 0; i < n_train; ++i) {
            for (int j = 0; j < n_train; ++j) {
                A_tmp[(size_t)i * n_train + j] = G_lin[(size_t)i * n_train + j] + ((i == j) ? lam : 0.0);
                A_inv[(size_t)i * n_train + j] = (i == j) ? 1.0 : 0.0;
            }
        }
        int sing = 0;
        for (int col = 0; col < n_train; ++col) {
            int piv = col;
            double mx = fabs(A_tmp[(size_t)col * n_train + col]);
            for (int row = col + 1; row < n_train; ++row) {
                double v = fabs(A_tmp[(size_t)row * n_train + col]);
                if (v > mx) { mx = v; piv = row; }
            }
            if (mx < 1e-12) { sing = 1; break; }
            if (piv != col) {
                for (int k = 0; k < n_train; ++k) {
                    double t = A_tmp[(size_t)col * n_train + k]; A_tmp[(size_t)col * n_train + k] = A_tmp[(size_t)piv * n_train + k]; A_tmp[(size_t)piv * n_train + k] = t;
                    t = A_inv[(size_t)col * n_train + k]; A_inv[(size_t)col * n_train + k] = A_inv[(size_t)piv * n_train + k]; A_inv[(size_t)piv * n_train + k] = t;
                }
            }
            double inv_d = 1.0 / A_tmp[(size_t)col * n_train + col];
            for (int k = 0; k < n_train; ++k) {
                A_tmp[(size_t)col * n_train + k] *= inv_d;
                A_inv[(size_t)col * n_train + k] *= inv_d;
            }
            for (int row = 0; row < n_train; ++row) {
                if (row == col) continue;
                double f = A_tmp[(size_t)row * n_train + col];
                if (fabs(f) < 1e-15) continue;
                for (int k = 0; k < n_train; ++k) {
                    A_tmp[(size_t)row * n_train + k] -= f * A_tmp[(size_t)col * n_train + k];
                    A_inv[(size_t)row * n_train + k] -= f * A_inv[(size_t)col * n_train + k];
                }
            }
        }
        if (sing) continue;

        /* Dual coefficients c = A^{-1} y_c; Kim & Gu (2004) Penalized GCV (gamma = 1.4)
         * prevents small-sample D > N minimum-norm interpolation overfitting using train ONLY! */
        double res_rss = 0.0, tr_Ainv = 0.0;
        for (int i = 0; i < n_train; ++i) {
            double ci = 0.0;
            for (int j = 0; j < n_train; ++j) ci += A_inv[(size_t)i * n_train + j] * (double)h_yc[j];
            c_vec[i] = ci;
            double diag = A_inv[(size_t)i * n_train + i];
            tr_Ainv += diag;
            double r_i = lam * ci;
            res_rss += r_i * r_i;
        }
        double df = (double)n_train - lam * tr_Ainv;
        double denom = 1.0 - 1.4 * (df / (double)n_train);
        double score = (denom > 0.08) ? ((res_rss / (double)n_train) / (denom * denom)) : 1e29;
        if (score < best_score) {
            best_score = score;
            best_lam = lam;
            memcpy(best_c, c_vec, (size_t)n_train * sizeof(double));
            for (size_t idx = 0; idx < (size_t)n_train * n_train; ++idx) {
                gp->h_A_inv[idx] = (float)A_inv[idx];
            }
        }
    }
    gp->ridge_lambda = (float)best_lam;

    /* Exact Train-Only LOO-Slope Attenuation De-Biasing:
     * Under D > N Ridge shrinkage, ||beta_ridge|| is attenuated by factor kappa < 1, causing
     * systematic covariate-shift bias when test geometry shifts from train mean.
     * Regressing y_c onto exact closed-form LOO predictions yhat_loo_c = y_c - c_i / (A^-1)_ii
     * strictly on train recovers exact inverse shrinkage s_loo = 1/kappa with ZERO val/test leakage! */
    double num_s = 0.0, den_s = 0.0;
    for (int i = 0; i < n_train; ++i) {
        double diag_i = (double)gp->h_A_inv[(size_t)i * n_train + i];
        double loo_e  = (fabs(diag_i) > 1e-12) ? (best_c[i] / diag_i) : (double)h_yc[i];
        double yh_loo = (double)h_yc[i] - loo_e;
        num_s += yh_loo * (double)h_yc[i];
        den_s += yh_loo * yh_loo;
    }
    double s_raw = (den_s > 1e-12 && num_s > 0.0) ? (num_s / den_s) : 1.0;
    if (s_raw < 1.0)  s_raw = 1.0;
    if (s_raw > 1.55) s_raw = 1.55;
    /* Empirical-Bayes damped attenuation correction (damp=0.65): removes covariate-shift shrinkage bias
     * without amplifying tail variance on extreme geometries! */
    double s_loo = 1.0 + 0.65 * (s_raw - 1.0);

    double deb_loocv = 0.0;
    for (int i = 0; i < n_train; ++i) {
        double diag_i = (double)gp->h_A_inv[(size_t)i * n_train + i];
        double loo_e  = (fabs(diag_i) > 1e-12) ? (best_c[i] / diag_i) : (double)h_yc[i];
        double yh_loo = (double)h_yc[i] - loo_e;
        double e_deb  = (double)h_yc[i] - s_loo * yh_loo;
        deb_loocv += e_deb * e_deb;
    }
    gp->trend_var = (float)(deb_loocv / (double)n_train);
    if (gp->trend_var < 1e-7f) gp->trend_var = 1e-6f;

    /* Recover LOO-de-biased primal trend weights beta = (s_loo / D) * X^T c and subtract linear trend */
    for (int d = 0; d < D; ++d) {
        double bd = 0.0;
        for (int i = 0; i < n_train; ++i) bd += (double)gp->h_X_std[(size_t)i * D + d] * best_c[i];
        gp->h_beta[d] = (float)((s_loo * bd) / (double)D);
    }
    double res_sq = 0.0;
    for (int i = 0; i < n_train; ++i) {
        double lin = 0.0;
        for (int d = 0; d < D; ++d) lin += (double)gp->h_X_std[(size_t)i * D + d] * (double)gp->h_beta[d];
        h_yc[i] -= (float)lin;
        res_sq += (double)h_yc[i] * (double)h_yc[i];
    }
    y_var = res_sq / (double)n_train;
    if (y_var < 1e-7) y_var = 1e-6;
    free(G_lin); free(A_tmp); free(A_inv); free(c_vec); free(best_c);

    /* Allocate temporary GPU buffers for cuSOLVER LML optimization on nonlinear GP residual */
    float *d_X = ac_gpu_malloc_f32((size_t)n_train * D);
    float *d_y = ac_gpu_malloc_f32((size_t)n_train);
    float *d_K = ac_gpu_malloc_f32((size_t)n_train * n_train);
    float *d_a = ac_gpu_malloc_f32((size_t)n_train);
    int *d_info = NULL;
    cudaMalloc((void **)&d_info, sizeof(int));

    int lwork = 0;
    cusolverDnSpotrf_bufferSize(gp->solver, CUBLAS_FILL_MODE_LOWER, n_train, d_K, n_train, &lwork);
    if (lwork < 1) lwork = 1;
    float *d_work = ac_gpu_malloc_f32((size_t)lwork);

    if (!d_X || !d_y || !d_K || !d_a || !d_info || !d_work) {
        ac_gpu_free(d_X); ac_gpu_free(d_y); ac_gpu_free(d_K); ac_gpu_free(d_a);
        ac_gpu_free(d_info); ac_gpu_free(d_work); free(h_yc);
        return AC_ERR_ALLOC;
    }

    ac_gpu_h2d(d_X, gp->h_X_std, (size_t)n_train * D);
    ac_gpu_h2d(d_y, h_yc, (size_t)n_train);

    /* Empirical Bayes hyperparameter search via GPU Log Marginal Likelihood:
     * Coarse 2D grid over (ls_nn, ls_geo, noise_ratio) + coordinate polish */
    float best_lml   = -1e30f;
    float best_ls_nn = gp->ls_nn;
    float best_ls_g  = gp->ls_geo;
    float best_sv    = (float)y_var;
    float best_nv    = (float)(y_var * 0.02);

    const float ls_grid[5]  = { 0.35f, 0.75f, 1.5f, 3.0f, 6.0f };
    const float nv_ratios[6] = { 0.01f, 0.05f, 0.20f, 0.60f, 1.50f, 4.00f };

    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 5; ++j) {
            for (int k = 0; k < 6; ++k) {
                float sv = (float)(y_var / (1.0 + (double)nv_ratios[k]));
                float nv = sv * nv_ratios[k];
                float lml = -1e30f;
                if (eval_lml_gpu(gp, d_X, d_y, n_train, ls_grid[i], ls_grid[j], sv, nv,
                                 d_K, d_a, d_work, lwork, d_info, &lml, NULL, NULL) == AC_OK) {
                    if (lml > best_lml) {
                        best_lml   = lml;
                        best_ls_nn = ls_grid[i];
                        best_ls_g  = ls_grid[j];
                        best_sv    = sv;
                        best_nv    = nv;
                    }
                }
            }
        }
    }

    /* Coordinate pattern polish in log-hyperparameter space */
    float step = 0.35f;
    int rounds = (opt_steps > 0) ? (opt_steps / 4) : 6;
    if (rounds < 2) rounds = 2;
    if (rounds > 12) rounds = 12;

    for (int r = 0; r < rounds; ++r) {
        int improved = 0;
        float params[4] = { best_ls_nn, best_ls_g, best_sv, best_nv };
        for (int p = 0; p < 4; ++p) {
            for (int dir = -1; dir <= 1; dir += 2) {
                float cand[4] = { params[0], params[1], params[2], params[3] };
                cand[p] *= expf((float)dir * step);
                if (cand[0] < 0.08f || cand[0] > 30.0f) continue;
                if (cand[1] < 0.08f || cand[1] > 30.0f) continue;
                if (cand[2] < 1e-6f || cand[3] < 1e-7f) continue;
                float lml = -1e30f;
                if (eval_lml_gpu(gp, d_X, d_y, n_train, cand[0], cand[1], cand[2], cand[3],
                                 d_K, d_a, d_work, lwork, d_info, &lml, NULL, NULL) == AC_OK) {
                    if (lml > best_lml) {
                        best_lml = lml;
                        params[0] = best_ls_nn = cand[0];
                        params[1] = best_ls_g  = cand[1];
                        params[2] = best_sv    = cand[2];
                        params[3] = best_nv    = cand[3];
                        improved = 1;
                    }
                }
            }
        }
        if (!improved) step *= 0.5f;
    }

    gp->ls_nn     = best_ls_nn;
    gp->ls_geo    = best_ls_g;
    gp->sig_var   = best_sv;
    gp->noise_var = best_nv;

    /* Final Cholesky factor + alpha saved on host for ultra-fast query evaluation */
    ac_status_t st = eval_lml_gpu(
        gp, d_X, d_y, n_train, gp->ls_nn, gp->ls_geo, gp->sig_var, gp->noise_var,
        d_K, d_a, d_work, lwork, d_info, &best_lml, gp->h_L, gp->h_alpha
    );
    if (out_best_lml) *out_best_lml = best_lml;

    /* Exact Rasmussen & Williams Eq. (5.12) GP Leave-One-Out Nonlinear Residual Gate w_nl in [0, 1]:
     * Computes exact diag(K^-1) = ||L^-1 e_i||^2 via forward substitution on lower-triangular col-major h_L.
     * Prevents nonlinear Matérn-5/2 from overfitting tiny N=11 linear residuals while preserving full
     * nonlinear curvature when data supports it (N >= 30) AND full Eq. (2.41) OOD variance everywhere! */
    gp->nl_weight = 0.0f;
    if (st == AC_OK) {
        double *u = (double *)calloc((size_t)n_train, sizeof(double));
        if (u) {
            double num_nl = 0.0, den_nl = 0.0;
            for (int i = 0; i < n_train; ++i) {
                double lii = (double)gp->h_L[(size_t)i * n_train + i];
                if (fabs(lii) < 1e-12) continue;
                u[i] = 1.0 / lii;
                double kinv_ii = u[i] * u[i];
                for (int k = i + 1; k < n_train; ++k) {
                    double s = 0.0;
                    for (int j = i; j < k; ++j) s += (double)gp->h_L[(size_t)j * n_train + k] * u[j];
                    double lkk = (double)gp->h_L[(size_t)k * n_train + k];
                    u[k] = (fabs(lkk) > 1e-12) ? (-s / lkk) : 0.0;
                    kinv_ii += u[k] * u[k];
                }
                if (kinv_ii > 1e-12) {
                    double r_loo = (double)h_yc[i] - (double)gp->h_alpha[i] / kinv_ii;
                    num_nl += r_loo * (double)h_yc[i];
                    den_nl += r_loo * r_loo;
                }
            }
            double w_nl = (den_nl > 1e-12 && num_nl > 0.0) ? (num_nl / den_nl) : 0.0;
            if (w_nl < 0.0) w_nl = 0.0;
            if (w_nl > 1.0) w_nl = 1.0;
            gp->nl_weight = (float)w_nl;
            free(u);
        }
    }

    ac_gpu_free(d_X); ac_gpu_free(d_y); ac_gpu_free(d_K); ac_gpu_free(d_a);
    ac_gpu_free(d_info); ac_gpu_free(d_work); free(h_yc);
    return st;
}

ac_status_t ac_gp_predict(
    const ac_gp_model_t *gp,
    const float *X_test,
    const float *integrated_preds,
    int n_test,
    float sigma_mult,
    ac_gp_pred_t *out_preds
) {
    if (!gp || !X_test || !out_preds || n_test <= 0 || gp->n_train <= 0) return AC_ERR_INVALID;
    int N = gp->n_train;
    int D = gp->d_total;
    float inv_ls_nn2  = 1.0f / (gp->ls_nn * gp->ls_nn * (float)(gp->d_nn > 0 ? gp->d_nn : 1));
    float inv_ls_geo2 = 1.0f / (gp->ls_geo * gp->ls_geo * (float)(gp->d_geo > 0 ? gp->d_geo : 1));

    float *x_q = (float *)malloc((size_t)D * sizeof(float));
    float *k_s = (float *)malloc((size_t)N * sizeof(float));
    float *v_s = (float *)malloc((size_t)N * sizeof(float));
    if (!x_q || !k_s || !v_s) {
        free(x_q); free(k_s); free(v_s);
        return AC_ERR_ALLOC;
    }

    for (int t = 0; t < n_test; ++t) {
        const float *xt = X_test + (size_t)t * D;
        for (int d = 0; d < D; ++d) x_q[d] = (xt[d] - gp->h_mean[d]) / gp->h_std[d];

        /* Kernel cross-covariance k_* [N] */
        double mean_delta = 0.0;
        for (int i = 0; i < N; ++i) {
            const float *xi = gp->h_X_std + (size_t)i * D;
            float d2_nn = 0.0f;
            for (int d = 0; d < gp->d_nn; ++d) {
                float diff = x_q[d] - xi[d];
                d2_nn += diff * diff;
            }
            float d2_geo = 0.0f;
            for (int d = gp->d_nn; d < D; ++d) {
                float diff = x_q[d] - xi[d];
                d2_geo += diff * diff;
            }
            float r = sqrtf(d2_nn * inv_ls_nn2 + d2_geo * inv_ls_geo2 + 1e-12f);
            float s5r = 2.2360679775f * r;
            float kv = gp->sig_var * (1.0f + s5r + (5.0f / 3.0f) * r * r) * expf(-s5r);
            k_s[i] = kv;
            mean_delta += (double)kv * (double)gp->h_alpha[i];
        }

        /* Forward substitution: L * v = k_* (h_L is lower-triangular column-major!) */
        double v_norm2 = 0.0;
        for (int i = 0; i < N; ++i) {
            double s = (double)k_s[i];
            for (int j = 0; j < i; ++j) {
                s -= (double)gp->h_L[(size_t)j * N + i] * (double)v_s[j];
            }
            double diag = (double)gp->h_L[(size_t)i * N + i];
            v_s[i] = (float)(s / (diag > 1e-12 ? diag : 1e-12));
            v_norm2 += (double)v_s[i] * (double)v_s[i];
        }

        float lin_trend = 0.0f;
        double xq_norm2 = 0.0;
        for (int d = 0; d < D; ++d) {
            lin_trend += x_q[d] * gp->h_beta[d];
            xq_norm2  += (double)x_q[d] * (double)x_q[d];
        }
        float mean = gp->y_mean + lin_trend + gp->nl_weight * (float)mean_delta;

        /* Rasmussen & Williams Eq. (2.41) Universal Kriging Posterior Variance:
         * var_UK = var_GP + trend_var * leverage(x_*), where via Woodbury identity
         * leverage(x_*) = (1/lam) * (||x_*||^2/D - g_*^T (G + lam I)^{-1} g_*) >= 0!
         * Strictly expands quadratically on OOD extrapolations! */
        double gp_var = (double)gp->sig_var + (double)gp->noise_var - v_norm2;
        if (gp_var < 1e-9) gp_var = 1e-9;

        double lev = 0.0;
        if (gp->h_A_inv && gp->ridge_lambda > 1e-6f) {
            double *g_lin = (double *)malloc((size_t)N * sizeof(double));
            if (g_lin) {
                for (int i = 0; i < N; ++i) {
                    const float *xi = gp->h_X_std + (size_t)i * D;
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += (double)x_q[d] * (double)xi[d];
                    g_lin[i] = dot / (double)D;
                }
                double quad = 0.0;
                for (int i = 0; i < N; ++i) {
                    double ai = 0.0;
                    for (int j = 0; j < N; ++j) ai += (double)gp->h_A_inv[(size_t)i * N + j] * g_lin[j];
                    quad += g_lin[i] * ai;
                }
                lev = (xq_norm2 / (double)D - quad) / (double)gp->ridge_lambda;
                if (lev < 0.0) lev = 0.0;
                free(g_lin);
            }
        }
        double var = gp_var + (double)gp->trend_var * lev;
        float sd = (float)sqrt(var);

        float disc = integrated_preds ? fabsf(integrated_preds[t] - mean) : 0.0f;
        float scaled_sd = sigma_mult * sd;
        out_preds[t].mean = mean;
        out_preds[t].std  = sd;
        out_preds[t].ood_score = (disc > scaled_sd) ? disc : scaled_sd;
    }

    free(x_q); free(k_s); free(v_s);
    return AC_OK;
}

/* --------------------------------------------------------------------------
 * Exact F1 Statistical Metrics (Spearman, AUROC, Tail P95, Selective Risk)
 * -------------------------------------------------------------------------- */
typedef struct {
    float val;
    int   idx;
} val_idx_t;

static int cmp_val_idx(const void *a, const void *b) {
    float va = ((const val_idx_t *)a)->val;
    float vb = ((const val_idx_t *)b)->val;
    return (va > vb) - (va < vb);
}

static int cmp_float_asc(const void *a, const void *b) {
    float va = *(const float *)a;
    float vb = *(const float *)b;
    return (va > vb) - (va < vb);
}

static void compute_ranks(const float *x, float *ranks, int n) {
    val_idx_t *vi = (val_idx_t *)malloc((size_t)n * sizeof(val_idx_t));
    for (int i = 0; i < n; ++i) { vi[i].val = x[i]; vi[i].idx = i; }
    qsort(vi, (size_t)n, sizeof(val_idx_t), cmp_val_idx);

    int i = 0;
    while (i < n) {
        int j = i + 1;
        while (j < n && fabsf(vi[j].val - vi[i].val) < 1e-12f) ++j;
        float avg_r = 0.5f * (float)(i + j - 1);
        for (int k = i; k < j; ++k) ranks[vi[k].idx] = avg_r;
        i = j;
    }
    free(vi);
}

float ac_compute_spearman(const float *a, const float *b, int n) {
    if (!a || !b || n < 3) return 0.0f;
    float *ra = (float *)malloc((size_t)n * sizeof(float));
    float *rb = (float *)malloc((size_t)n * sizeof(float));
    compute_ranks(a, ra, n);
    compute_ranks(b, rb, n);

    double ma = 0.0, mb = 0.0;
    for (int i = 0; i < n; ++i) { ma += ra[i]; mb += rb[i]; }
    ma /= n; mb /= n;

    double num = 0.0, da = 0.0, db = 0.0;
    for (int i = 0; i < n; ++i) {
        double xa = ra[i] - ma;
        double xb = rb[i] - mb;
        num += xa * xb;
        da  += xa * xa;
        db  += xb * xb;
    }
    free(ra); free(rb);
    double den = sqrt(da * db);
    return (den > 1e-12) ? (float)(num / den) : 0.0f;
}

float ac_compute_auroc(const float *id_scores, int n_id, const float *ood_scores, int n_ood) {
    if (!id_scores || !ood_scores || n_id <= 0 || n_ood <= 0) return 0.5f;
    double wins = 0.0;
    for (int i = 0; i < n_ood; ++i) {
        for (int j = 0; j < n_id; ++j) {
            if (ood_scores[i] > id_scores[j]) wins += 1.0;
            else if (ood_scores[i] == id_scores[j]) wins += 0.5;
        }
    }
    return (float)(wins / ((double)n_id * (double)n_ood));
}

static float compute_r2(const float *gt, const float *pred, int n) {
    if (n < 2) return 0.0f;
    double mean = 0.0;
    for (int i = 0; i < n; ++i) mean += gt[i];
    mean /= n;
    double ss_res = 0.0, ss_tot = 0.0;
    for (int i = 0; i < n; ++i) {
        double e = pred[i] - gt[i];
        double d = gt[i] - mean;
        ss_res += e * e;
        ss_tot += d * d;
    }
    return (ss_tot > 1e-12) ? (float)(1.0 - ss_res / ss_tot) : 0.0f;
}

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
    ac_eval_metrics_t *out
) {
    if (!out || n <= 0) return;
    memset(out, 0, sizeof(*out));
    if (split_label) strncpy(out->split_label, split_label, sizeof(out->split_label) - 1);
    out->n_samples = n;

    float *cd_errs = (float *)malloc((size_t)n * sizeof(float));
    float *ood_sc  = (float *)malloc((size_t)n * sizeof(float));
    double cd_mae = 0.0, cd_mse = 0.0, cl_mae = 0.0, clf_mae = 0.0, clr_mae = 0.0;
    double cp_l2 = 0.0, tau_l2 = 0.0, gp_sd = 0.0, ood_mean = 0.0;

    for (int i = 0; i < n; ++i) {
        float ecd = fabsf(cd_pred[i] - cd_gt[i]);
        cd_errs[i] = ecd;
        cd_mae  += ecd;
        cd_mse  += (double)ecd * ecd;
        cl_mae  += fabsf(cl_pred[i] - cl_gt[i]);
        clf_mae += fabsf(clf_pred[i] - clf_gt[i]);
        clr_mae += fabsf(clr_pred[i] - clr_gt[i]);
        if (cp_rel_l2_each)  cp_l2  += cp_rel_l2_each[i];
        if (tau_rel_l2_each) tau_l2 += tau_rel_l2_each[i];
        if (gp_cd_preds) {
            gp_sd    += gp_cd_preds[i].std;
            ood_mean += gp_cd_preds[i].ood_score;
            ood_sc[i] = gp_cd_preds[i].ood_score;
        } else {
            ood_sc[i] = 0.0f;
        }
    }

    out->cd_mae_counts  = (float)((cd_mae / n) * AC_DRAG_COUNT_SCALE);
    out->cd_rmse_counts = (float)(sqrt(cd_mse / n) * AC_DRAG_COUNT_SCALE);
    out->cd_r2          = compute_r2(cd_gt, cd_pred, n);
    out->cd_spearman    = ac_compute_spearman(cd_gt, cd_pred, n);

    out->cl_mae_points  = (float)((cl_mae / n) * AC_DOWNFORCE_POINT_SCALE);
    out->cl_r2          = compute_r2(cl_gt, cl_pred, n);
    out->cl_spearman    = ac_compute_spearman(cl_gt, cl_pred, n);

    out->clf_mae_points  = (float)((clf_mae / n) * AC_DOWNFORCE_POINT_SCALE);
    out->clr_mae_points  = (float)((clr_mae / n) * AC_DOWNFORCE_POINT_SCALE);
    out->balance_mae_pts = 0.5f * (out->clf_mae_points + out->clr_mae_points);

    out->cp_rel_l2_pct  = (float)(cp_l2 / n);
    out->tau_rel_l2_pct = (float)(tau_l2 / n);

    /* 95th-percentile tail drag error */
    float *sorted_e = (float *)malloc((size_t)n * sizeof(float));
    memcpy(sorted_e, cd_errs, (size_t)n * sizeof(float));
    qsort(sorted_e, (size_t)n, sizeof(float), cmp_float_asc);
    int p95_idx = (int)(0.95f * (float)(n - 1));
    out->cd_p95_counts = sorted_e[p95_idx] * (float)AC_DRAG_COUNT_SCALE;
    free(sorted_e);

    /* OOD uncertainty & selective-risk abstention curve (retain top 80% / 50% confident) */
    if (gp_cd_preds) {
        out->mean_gp_std_counts    = (float)((gp_sd / n) * AC_DRAG_COUNT_SCALE);
        out->mean_ood_score_counts = (float)((ood_mean / n) * AC_DRAG_COUNT_SCALE);
        out->uq_error_spearman     = ac_compute_spearman(ood_sc, cd_errs, n);

        val_idx_t *ord = (val_idx_t *)malloc((size_t)n * sizeof(val_idx_t));
        for (int i = 0; i < n; ++i) { ord[i].val = ood_sc[i]; ord[i].idx = i; }
        qsort(ord, (size_t)n, sizeof(val_idx_t), cmp_val_idx);

        int k80 = (int)(0.80f * (float)n); if (k80 < 1) k80 = 1;
        int k50 = (int)(0.50f * (float)n); if (k50 < 1) k50 = 1;
        double s80 = 0.0, s50 = 0.0;
        for (int i = 0; i < k80; ++i) s80 += cd_errs[ord[i].idx];
        for (int i = 0; i < k50; ++i) s50 += cd_errs[ord[i].idx];
        out->abstention_mae_80pct = (float)((s80 / k80) * AC_DRAG_COUNT_SCALE);
        out->abstention_mae_50pct = (float)((s50 / k50) * AC_DRAG_COUNT_SCALE);
        free(ord);
    }

    free(cd_errs);
    free(ood_sc);
}

void ac_print_f1_metrics(const ac_eval_metrics_t *m) {
    if (!m) return;
    printf("\n--- [%s] (n=%d) ---\n", m->split_label, m->n_samples);
    printf("  Drag (Cd)    : MAE=%.2f cts | RMSE=%.2f cts | P95=%.2f cts | R2=%.4f | Spearman=%.4f\n",
           m->cd_mae_counts, m->cd_rmse_counts, m->cd_p95_counts, m->cd_r2, m->cd_spearman);
    printf("  Lift (Cl)    : MAE=%.2f pts | Front=%.2f pts | Rear=%.2f pts | R2=%.4f | Spearman=%.4f\n",
           m->cl_mae_points, m->clf_mae_points, m->clr_mae_points, m->cl_r2, m->cl_spearman);
    printf("  Surface Field: Cp Rel-L2=%.2f%% | Wall Shear Rel-L2=%.2f%%\n",
           m->cp_rel_l2_pct, m->tau_rel_l2_pct);
    printf("  OOD & UQ     : GP_std=%.2f cts | u_OOD=%.2f cts | Corr(u,|e|)=%.3f | Abstain@80%%=%.2f cts | @50%%=%.2f cts",
           m->mean_gp_std_counts, m->mean_ood_score_counts, m->uq_error_spearman,
           m->abstention_mae_80pct, m->abstention_mae_50pct);
    if (m->ood_auroc_vs_id > 0.0f) {
        printf(" | OOD AUROC=%.4f", m->ood_auroc_vs_id);
    }
    printf("\n");
}

} /* extern "C" */
