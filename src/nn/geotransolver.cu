#include "aerocore/geotransolver.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Kernel launchers declared from src/cuda/kernels.cu */
extern "C" {
void ac_k_encode_features(
    int N, int B_f, int D_in,
    const float *px, const float *py, const float *pz,
    const float *nx, const float *ny, const float *nz,
    const float *area, const float *curv, const float *mesh_bbox,
    float inv_mean_area, float *F_in
);
void ac_k_encode_features_bwd(
    int N, int B_f, int D_in,
    const float *px, const float *py, const float *pz,
    const float *mesh_bbox,
    const float *dF_in, float *dpx, float *dpy, float *dpz
);
void ac_k_add_bias(float *Y, const float *b, int rows, int cols);
void ac_k_bias_grad(const float *dY, float *db, int rows, int cols);
void ac_k_gelu_fwd(const float *X, float *Y, int n);
void ac_k_gelu_bwd(const float *X, const float *dY, float *dX, int n);
void ac_k_layernorm_fwd(
    const float *X, const float *gamma, const float *beta,
    float *Y, float *mean_out, float *rstd_out, int rows, int D
);
void ac_k_layernorm_bwd(
    const float *X, const float *gamma, const float *mean, const float *rstd,
    const float *dY, float *dX, float *dgamma, float *dbeta,
    int rows, int D, int accumulate_dx
);
void ac_k_softmax_fwd(const float *X, float *P, int rows, int cols);
void ac_k_softmax_bwd(const float *P, const float *dP, float *dX, int rows, int cols);
void ac_k_slice_norm_fwd(const float *W, const float *Z_raw, float *S_sum, float *Z, int N, int M, int D);
void ac_k_slice_norm_bwd(
    const float *dZ, const float *Z, const float *S_sum,
    float *dZ_raw, float *dS_sum, int M, int D
);
void ac_k_add_row_vec(float *A, const float *v, int rows, int cols);
void ac_k_mha_fwd(
    const float *Q, const float *K, const float *V,
    float *Scores, float *Attn, float *Out, int M, int D, int H
);
void ac_k_mha_bwd(
    const float *Q, const float *K, const float *V, const float *Attn,
    const float *dOut, float *dAttn, float *dScores,
    float *dQ, float *dK, float *dV, int M, int D, int H
);
void ac_k_geo_reinject_fwd(
    const float *H_in, const float *H_deslice, const float *G_emb, const float *gate,
    float *H_mid, int N, int D
);
void ac_k_geo_reinject_bwd(
    const float *dH_mid, const float *G_emb, const float *gate,
    float *dG_emb, float *dgate, int N, int D
);
void ac_k_vec_add(const float *A, const float *B, float *C, int n);
void ac_k_vec_add_inplace(float *A, const float *B, int n);
void ac_k_force_integrate_fwd(
    int N, const float *Y_surf,
    const float *px, const float *pz,
    const float *nx, const float *ny, const float *nz,
    const float *area,
    float a_ref, float l_ref, float cor_x, float cor_z,
    float *out_forces
);
void ac_k_loss_and_force_bwd(
    int N, const float *Y_surf,
    const float *cp_gt, const float *tx_gt, const float *ty_gt, const float *tz_gt,
    const float *px, const float *pz,
    const float *nx, const float *ny, const float *nz,
    const float *area,
    float a_ref, float l_ref, float cor_x, float cor_z,
    float w_cp, float w_tau,
    float dL_dCd, float dL_dCl, float dL_dCm,
    float *dY_surf, float *dpx, float *dpz, double *partial_metrics
);
void ac_k_area_pool_embedding(
    const float *H, const float *area, float inv_total_area,
    float *emb, int N, int D
);
void ac_k_area_pool_bwd(
    const float *d_emb, const float *area, float inv_total_area,
    float *dH, int N, int D
);
void ac_k_concat_vec(const float *a, int na, const float *b, int nb, float *out);
void ac_k_grad_norm_sq(const float *grad, float *out_sq, int n);
void ac_k_manifold_upwind_fwd(
    const float *U, const int32_t *nbr, const float *w_up, const float *w_dn,
    float *H_up, float *H_dn, int N, int D
);
void ac_k_manifold_upwind_bwd(
    const float *dH_up, const float *dH_dn, const int32_t *nbr, const float *w_up, const float *w_dn,
    float *dU, int N, int D
);
void ac_k_depthwise_upwind_add_fwd(
    const float *H_up, const float *H_dn,
    const float *alpha_up, const float *alpha_dn,
    float *H_mid, int N, int D
);
void ac_k_depthwise_upwind_add_bwd(
    const float *dH_mid, const float *H_up, const float *H_dn,
    const float *alpha_up, const float *alpha_dn,
    float *dH_up, float *dH_dn, float *dalpha_up, float *dalpha_dn, int N, int D
);
void ac_k_area_weight_slices_fwd(
    const float *W_p, const float *area, float inv_mean_area, float *W_a, int N, int M
);
void ac_k_area_weight_slices_bwd(
    const float *dW_a, const float *area, float inv_mean_area, float *dW_p, int N, int M
);
void ac_k_swa_accum(float *swa, const float *params, int n);
void ac_k_swa_apply(float *params, const float *swa, float inv_cnt, int n);
void ac_k_adamw_update(
    float *W, float *G, float *M, float *V,
    int n, float lr, float wd, float clip_scale,
    float beta1, float beta2, float bc1, float bc2
);
} /* extern "C" */

#define GT_MAX_LAYERS 8
#define GT_KNN_K      8
#define GT_KNN_CACHE  96

typedef struct {
    int32_t       run_id;
    int32_t       n_points;
    const float  *px_ptr;
    float         a_ref;
    int32_t      *nbr;  /* [N * 8] */
    float        *w_up; /* [N * 8] */
    float        *w_dn; /* [N * 8] */
} gt_knn_entry_t;

typedef struct {
    /* Offsets into flattened param/grad buffer */
    size_t g1, b1;
    size_t W_slice, b_slice;
    size_t W_val, b_val;
    size_t W_q, W_k, W_v, W_o, b_o;
    size_t W_up, W_dn;
    size_t gate_geo;
    size_t g2, b2;
    size_t W_ff1, b_ff1;
    size_t W_ff2, b_ff2;
} gt_layer_off_t;

typedef struct {
    /* Saved activations per layer for exact backward pass */
    float *U1, *m1, *r1;
    float *S_log, *W_p, *W_a, *V_pts;
    float *Z_raw, *S_sum, *Z;
    float *Q, *K, *V, *Scores, *Attn, *Z_att, *Z_out;
    float *H_deslice, *H_up, *H_dn, *H_mid;
    float *U2, *m2, *r2;
    float *FF1_pre, *FF1, *FF2, *H_out;
} gt_layer_act_t;

struct ac_geotransolver {
    ac_gpu_ctx_t *ctx;
    ac_gt_arch_t  arch;
    uint64_t      step_count;
    size_t        n_params;
    size_t        vram_bytes;
    float         last_inv_mean_area;

    /* Flat parameter, gradient, AdamW state, and SWA buffers on GPU */
    float *d_params;
    float *d_grads;
    float *d_adam_m;
    float *d_adam_v;
    float *d_swa_params;
    int    swa_count;

    /* Parameter offsets */
    size_t off_W_in, off_b_in;
    size_t off_W_geo, off_b_geo;
    gt_layer_off_t loff[GT_MAX_LAYERS];
    size_t off_gf, off_bf;
    size_t off_W_surf, off_b_surf;
    /* Only 3 scalar discretization-offset calibration biases (NO black-box memorizing MLP!) */
    size_t off_b_force_cal;

    /* Input geometry & 3D Upwind/Downwind Manifold Stencil buffers on GPU */
    float   *d_px, *d_py, *d_pz;
    float   *d_nx, *d_ny, *d_nz;
    float   *d_area, *d_curv, *d_bbox;
    int32_t *d_nbr;  /* [N x 8] */
    float   *d_w_up; /* [N x 8] */
    float   *d_w_dn; /* [N x 8] */
    gt_knn_entry_t knn_cache[GT_KNN_CACHE];
    int      knn_cache_count;
    int      knn_cache_next;
    int      knn_active_slot;
    float   *d_cp_gt, *d_tx_gt, *d_ty_gt, *d_tz_gt;

    /* Forward activation buffers */
    float *d_F_in;
    float *d_H0_pre, *d_H0, *d_G_emb;
    gt_layer_act_t lact[GT_MAX_LAYERS];
    float *d_H_fin, *d_mf, *d_rf;
    float *d_Y_surf;
    float  *d_forces;     /* [6]: pure physics surface-integrated [Cd,Cl,Clf,Clr,Cs,Cm] */
    float  *d_emb;        /* [D] */
    double *d_metrics;    /* [6] */

    /* Backward scratch buffers (reused across layers -> tiny VRAM!) */
    float *d_dY_surf;
    float *d_dH_cur, *d_dH_mid, *d_dH_next;
    float *d_dH_up, *d_dH_dn;
    float *d_dG_emb;
    float *d_dU1, *d_dU2;
    float *d_dFF1, *d_dFF1_pre;
    float *d_dZ_out, *d_dZ_att, *d_dZ, *d_dZ_raw, *d_dS_sum;
    float *d_dQ, *d_dK, *d_dV, *d_dAttn, *d_dScores;
    float *d_dW_p, *d_dW_a, *d_dS_log, *d_dV_pts;
    float *d_dH0_pre, *d_dF_in;
    float *d_dpx, *d_dpy, *d_dpz;
    float *d_norm_sq;
};

static size_t alloc_off(size_t *cursor, size_t count) {
    size_t o = *cursor;
    *cursor += count;
    return o;
}

static float *gpu_alloc_tracked(size_t count, size_t *tracker) {
    float *p = ac_gpu_malloc_f32(count);
    if (p && tracker) *tracker += count * sizeof(float);
    return p;
}

static void init_xavier_uniform(ac_rng_t *rng, float *buf, size_t fan_in, size_t fan_out, float gain) {
    float lim = gain * sqrtf(6.0f / (float)(fan_in + fan_out));
    size_t n = fan_in * fan_out;
    for (size_t i = 0; i < n; ++i) {
        buf[i] = (2.0f * ac_rng_f32(rng) - 1.0f) * lim;
    }
}

/* Fast O(N) 3D Spatial-Hash 8-NN Upwind/Downwind Manifold Stencil Builder (Pure C, ~3 ms/car!) */
static void build_knn_stencil(const ac_surface_t *s, int32_t *nbr_out, float *w_up_out, float *w_dn_out) {
    int N = s->n_points;
    float xmin = s->px[0], xmax = s->px[0];
    float ymin = s->py[0], ymax = s->py[0];
    float zmin = s->pz[0], zmax = s->pz[0];
    for (int i = 1; i < N; ++i) {
        if (s->px[i] < xmin) xmin = s->px[i]; if (s->px[i] > xmax) xmax = s->px[i];
        if (s->py[i] < ymin) ymin = s->py[i]; if (s->py[i] > ymax) ymax = s->py[i];
        if (s->pz[i] < zmin) zmin = s->pz[i]; if (s->pz[i] > zmax) zmax = s->pz[i];
    }
    float cell = 0.24f;
    int gx = (int)((xmax - xmin) / cell) + 1; if (gx < 1) gx = 1; if (gx > 32) gx = 32;
    int gy = (int)((ymax - ymin) / cell) + 1; if (gy < 1) gy = 1; if (gy > 16) gy = 16;
    int gz = (int)((zmax - zmin) / cell) + 1; if (gz < 1) gz = 1; if (gz > 16) gz = 16;
    int n_cells = gx * gy * gz;

    int *head = (int *)malloc((size_t)n_cells * sizeof(int));
    int *next = (int *)malloc((size_t)N * sizeof(int));
    if (!head || !next) { free(head); free(next); return; }
    for (int c = 0; c < n_cells; ++c) head[c] = -1;

    float inv_dx = (xmax > xmin + 1e-4f) ? ((float)gx / (xmax - xmin + 1e-4f)) : 0.0f;
    float inv_dy = (ymax > ymin + 1e-4f) ? ((float)gy / (ymax - ymin + 1e-4f)) : 0.0f;
    float inv_dz = (zmax > zmin + 1e-4f) ? ((float)gz / (zmax - zmin + 1e-4f)) : 0.0f;

    for (int i = 0; i < N; ++i) {
        int ix = (int)((s->px[i] - xmin) * inv_dx); if (ix < 0) ix = 0; if (ix >= gx) ix = gx - 1;
        int iy = (int)((s->py[i] - ymin) * inv_dy); if (iy < 0) iy = 0; if (iy >= gy) iy = gy - 1;
        int iz = (int)((s->pz[i] - zmin) * inv_dz); if (iz < 0) iz = 0; if (iz >= gz) iz = gz - 1;
        int cid = (ix * gy + iy) * gz + iz;
        next[i] = head[cid];
        head[cid] = i;
    }

    for (int i = 0; i < N; ++i) {
        float xi = s->px[i], yi = s->py[i], zi = s->pz[i];
        int ix = (int)((xi - xmin) * inv_dx); if (ix < 0) ix = 0; if (ix >= gx) ix = gx - 1;
        int iy = (int)((yi - ymin) * inv_dy); if (iy < 0) iy = 0; if (iy >= gy) iy = gy - 1;
        int iz = (int)((zi - zmin) * inv_dz); if (iz < 0) iz = 0; if (iz >= gz) iz = gz - 1;

        float best_d2[GT_KNN_K];
        int   best_id[GT_KNN_K];
        for (int k = 0; k < GT_KNN_K; ++k) { best_d2[k] = 1e30f; best_id[k] = i; }
        int found = 0;

        for (int dx = -1; dx <= 1; ++dx) {
            int cx = ix + dx; if (cx < 0 || cx >= gx) continue;
            for (int dy = -1; dy <= 1; ++dy) {
                int cy = iy + dy; if (cy < 0 || cy >= gy) continue;
                for (int dz = -1; dz <= 1; ++dz) {
                    int cz = iz + dz; if (cz < 0 || cz >= gz) continue;
                    int cid = (cx * gy + cy) * gz + cz;
                    for (int j = head[cid]; j != -1; j = next[j]) {
                        if (j == i) continue;
                        float ex = s->px[j] - xi, ey = s->py[j] - yi, ez = s->pz[j] - zi;
                        float d2 = ex * ex + ey * ey + ez * ez;
                        if (d2 < best_d2[GT_KNN_K - 1]) {
                            int p = GT_KNN_K - 1;
                            while (p > 0 && d2 < best_d2[p - 1]) {
                                best_d2[p] = best_d2[p - 1];
                                best_id[p] = best_id[p - 1];
                                p--;
                            }
                            best_d2[p] = d2;
                            best_id[p] = j;
                            if (found < GT_KNN_K) found++;
                        }
                    }
                }
            }
        }
        /* Exact fallback scan if local 3x3x3 cell window had < 8 neighbors */
        if (found < GT_KNN_K) {
            for (int k = 0; k < GT_KNN_K; ++k) { best_d2[k] = 1e30f; best_id[k] = i; }
            for (int j = 0; j < N; ++j) {
                if (j == i) continue;
                float ex = s->px[j] - xi, ey = s->py[j] - yi, ez = s->pz[j] - zi;
                float d2 = ex * ex + ey * ey + ez * ez;
                if (d2 < best_d2[GT_KNN_K - 1]) {
                    int p = GT_KNN_K - 1;
                    while (p > 0 && d2 < best_d2[p - 1]) {
                        best_d2[p] = best_d2[p - 1];
                        best_id[p] = best_id[p - 1];
                        p--;
                    }
                    best_d2[p] = d2;
                    best_id[p] = j;
                }
            }
        }

        float sig2 = fmaxf(0.01f, best_d2[4]);
        float inv_2s2 = 0.5f / sig2;
        float g_all[GT_KNN_K], g_up[GT_KNN_K], g_dn[GT_KNN_K];
        float s_all = 0.0f, s_up = 0.0f, s_dn = 0.0f;
        for (int k = 0; k < GT_KNN_K; ++k) {
            int j = best_id[k];
            float aj = fmaxf(1e-4f, s->area[j]);
            float g  = aj * expf(-best_d2[k] * inv_2s2);
            g_all[k] = g; s_all += g;
            float rx = s->px[j] - xi;
            if (rx <= 0.0f) { g_up[k] = g; g_dn[k] = 0.0f; s_up += g; }
            else            { g_up[k] = 0.0f; g_dn[k] = g; s_dn += g; }
        }
        int32_t *nb = nbr_out  + (size_t)i * GT_KNN_K;
        float   *wu = w_up_out + (size_t)i * GT_KNN_K;
        float   *wd = w_dn_out + (size_t)i * GT_KNN_K;
        float inv_all = (s_all > 1e-12f) ? (1.0f / s_all) : (1.0f / (float)GT_KNN_K);
        for (int k = 0; k < GT_KNN_K; ++k) {
            nb[k] = best_id[k];
            wu[k] = (s_up > 1e-12f) ? (g_up[k] / s_up) : (g_all[k] * inv_all);
            wd[k] = (s_dn > 1e-12f) ? (g_dn[k] / s_dn) : (g_all[k] * inv_all);
        }
    }
    free(head);
    free(next);
}

static void ensure_knn_stencil_on_gpu(ac_geotransolver_t *m, const ac_surface_t *surf) {
    int N = m->arch.n_points;
    int slot = -1;
    for (int s = 0; s < m->knn_cache_count; ++s) {
        gt_knn_entry_t *e = &m->knn_cache[s];
        if (e->run_id == surf->run_id && e->n_points == N &&
            e->px_ptr == surf->px && fabsf(e->a_ref - surf->a_ref) < 1e-6f) {
            slot = s;
            break;
        }
    }
    if (slot < 0) {
        slot = (m->knn_cache_count < GT_KNN_CACHE) ? m->knn_cache_count++ : (m->knn_cache_next++ % GT_KNN_CACHE);
        gt_knn_entry_t *e = &m->knn_cache[slot];
        if (!e->nbr) {
            e->nbr  = (int32_t *)malloc((size_t)N * GT_KNN_K * sizeof(int32_t));
            e->w_up = (float   *)malloc((size_t)N * GT_KNN_K * sizeof(float));
            e->w_dn = (float   *)malloc((size_t)N * GT_KNN_K * sizeof(float));
        }
        e->run_id   = surf->run_id;
        e->n_points = N;
        e->px_ptr   = surf->px;
        e->a_ref    = surf->a_ref;
        build_knn_stencil(surf, e->nbr, e->w_up, e->w_dn);
        m->knn_active_slot = -1;
    }
    if (m->knn_active_slot != slot) {
        gt_knn_entry_t *e = &m->knn_cache[slot];
        cudaMemcpy(m->d_nbr,  e->nbr,  (size_t)N * GT_KNN_K * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(m->d_w_up, e->w_up, (size_t)N * GT_KNN_K * sizeof(float),   cudaMemcpyHostToDevice);
        cudaMemcpy(m->d_w_dn, e->w_dn, (size_t)N * GT_KNN_K * sizeof(float),   cudaMemcpyHostToDevice);
        m->knn_active_slot = slot;
    }
}

static void upload_surface_to_gpu(ac_geotransolver_t *m, const ac_surface_t *surf, int upload_gt, int flip_y) {
    int N = m->arch.n_points;
    ac_gpu_h2d(m->d_px,   surf->px,   (size_t)N);
    ac_gpu_h2d(m->d_py,   surf->py,   (size_t)N);
    ac_gpu_h2d(m->d_pz,   surf->pz,   (size_t)N);
    ac_gpu_h2d(m->d_nx,   surf->nx,   (size_t)N);
    ac_gpu_h2d(m->d_ny,   surf->ny,   (size_t)N);
    ac_gpu_h2d(m->d_nz,   surf->nz,   (size_t)N);
    ac_gpu_h2d(m->d_area, surf->area, (size_t)N);
    ac_gpu_h2d(m->d_curv, surf->curv, (size_t)N);
    ensure_knn_stencil_on_gpu(m, surf);

    /* Compute exact pure-3D-mesh bounding box directly from vertices (ZERO CAD CSV usage!) */
    float xmin = surf->px[0], xmax = surf->px[0];
    float halfW = fabsf(surf->py[0]);
    float zmin = surf->pz[0], zmax = surf->pz[0];
    for (int i = 1; i < N; ++i) {
        if (surf->px[i] < xmin) xmin = surf->px[i];
        if (surf->px[i] > xmax) xmax = surf->px[i];
        float ay = fabsf(surf->py[i]);
        if (ay > halfW) halfW = ay;
        if (surf->pz[i] < zmin) zmin = surf->pz[i];
        if (surf->pz[i] > zmax) zmax = surf->pz[i];
    }
    float h_bbox[6] = { xmin, xmax, halfW, zmin, zmax, flip_y ? -1.0f : 1.0f };
    ac_gpu_h2d(m->d_bbox, h_bbox, 6);

    if (upload_gt) {
        ac_gpu_h2d(m->d_cp_gt, surf->cp,   (size_t)N);
        ac_gpu_h2d(m->d_tx_gt, surf->taux, (size_t)N);
        if (flip_y) {
            float *ty_flip = (float *)malloc((size_t)N * sizeof(float));
            if (ty_flip) {
                for (int i = 0; i < N; ++i) ty_flip[i] = -surf->tauy[i];
                ac_gpu_h2d(m->d_ty_gt, ty_flip, (size_t)N);
                free(ty_flip);
            } else {
                ac_gpu_h2d(m->d_ty_gt, surf->tauy, (size_t)N);
            }
        } else {
            ac_gpu_h2d(m->d_ty_gt, surf->tauy, (size_t)N);
        }
        ac_gpu_h2d(m->d_tz_gt, surf->tauz, (size_t)N);
    }
}

static ac_status_t gt_run_forward_internal(ac_geotransolver_t *m, const ac_surface_t *surf, float h_forces[6]) {
    int N    = m->arch.n_points;
    int D    = m->arch.d_model;
    int M    = m->arch.n_slices;
    int H    = m->arch.n_heads;
    int L    = m->arch.n_layers;
    int D_in = m->arch.d_in;
    int D_ff = m->arch.d_ff;
    float *P = m->d_params;

    float mean_area = (surf->total_area > 1e-6f) ? (surf->total_area / (float)N) : (18.5f / (float)N);
    float inv_mean_area = 1.0f / mean_area;
    m->last_inv_mean_area = inv_mean_area;

    /* 1. Pure 3D Mesh Multi-scale Fourier + BBox Encoder */
    ac_k_encode_features(
        N, m->arch.fourier_bands, D_in,
        m->d_px, m->d_py, m->d_pz, m->d_nx, m->d_ny, m->d_nz,
        m->d_area, m->d_curv, m->d_bbox, inv_mean_area, m->d_F_in
    );

    ac_gpu_sgemm(m->ctx, 0, 1, N, D, D_in, 1.0f, m->d_F_in, P + m->off_W_in, 0.0f, m->d_H0_pre);
    ac_k_add_bias(m->d_H0_pre, P + m->off_b_in, N, D);
    ac_k_gelu_fwd(m->d_H0_pre, m->d_H0, N * D);

    ac_gpu_sgemm(m->ctx, 0, 1, N, D, D_in, 1.0f, m->d_F_in, P + m->off_W_geo, 0.0f, m->d_G_emb);
    ac_k_add_bias(m->d_G_emb, P + m->off_b_geo, N, D);

    /* 2. Stacked GeoTransolver Physics-Attention Slice Blocks */
    float *H_in = m->d_H0;
    for (int l = 0; l < L; ++l) {
        gt_layer_off_t *lo = &m->loff[l];
        gt_layer_act_t *la = &m->lact[l];

        /* Pre-LN 1 */
        ac_k_layernorm_fwd(H_in, P + lo->g1, P + lo->b1, la->U1, la->m1, la->r1, N, D);

        /* Slice projection & area-weighted Physics-Attention tokens [N x M] */
        ac_gpu_sgemm(m->ctx, 0, 1, N, M, D, 1.0f, la->U1, P + lo->W_slice, 0.0f, la->S_log);
        ac_k_add_bias(la->S_log, P + lo->b_slice, N, M);
        ac_k_softmax_fwd(la->S_log, la->W_p, N, M);
        ac_k_area_weight_slices_fwd(la->W_p, m->d_area, inv_mean_area, la->W_a, N, M);

        /* Point value projection [N x D] */
        ac_gpu_sgemm(m->ctx, 0, 1, N, D, D, 1.0f, la->U1, P + lo->W_val, 0.0f, la->V_pts);
        ac_k_add_bias(la->V_pts, P + lo->b_val, N, D);

        /* Area-conservative Slice aggregation: Z_raw = W_a^T @ V_pts [M x D], normalized by area sums */
        ac_gpu_sgemm(m->ctx, 1, 0, M, D, N, 1.0f, la->W_a, la->V_pts, 0.0f, la->Z_raw);
        ac_k_slice_norm_fwd(la->W_a, la->Z_raw, la->S_sum, la->Z, N, M, D);

        /* Multi-Head Self-Attention across M physics tokens */
        ac_gpu_sgemm(m->ctx, 0, 1, M, D, D, 1.0f, la->Z, P + lo->W_q, 0.0f, la->Q);
        ac_gpu_sgemm(m->ctx, 0, 1, M, D, D, 1.0f, la->Z, P + lo->W_k, 0.0f, la->K);
        ac_gpu_sgemm(m->ctx, 0, 1, M, D, D, 1.0f, la->Z, P + lo->W_v, 0.0f, la->V);
        ac_k_mha_fwd(la->Q, la->K, la->V, la->Scores, la->Attn, la->Z_att, M, D, H);
        ac_gpu_sgemm(m->ctx, 0, 1, M, D, D, 1.0f, la->Z_att, P + lo->W_o, 0.0f, la->Z_out);
        ac_k_add_bias(la->Z_out, P + lo->b_o, M, D);

        /* Deslice [N x M] @ [M x D] + geometry reinjection + Depthwise 3D Upwind/Downwind PDE Advection! */
        ac_gpu_sgemm(m->ctx, 0, 0, N, D, M, 1.0f, la->W_p, la->Z_out, 0.0f, la->H_deslice);
        ac_k_geo_reinject_fwd(H_in, la->H_deslice, m->d_G_emb, P + lo->gate_geo, la->H_mid, N, D);
        ac_k_manifold_upwind_fwd(la->U1, m->d_nbr, m->d_w_up, m->d_w_dn, la->H_up, la->H_dn, N, D);
        ac_k_depthwise_upwind_add_fwd(la->H_up, la->H_dn, P + lo->W_up, P + lo->W_dn, la->H_mid, N, D);

        /* Pre-LN 2 + GELU FFN + residual */
        ac_k_layernorm_fwd(la->H_mid, P + lo->g2, P + lo->b2, la->U2, la->m2, la->r2, N, D);
        ac_gpu_sgemm(m->ctx, 0, 1, N, D_ff, D, 1.0f, la->U2, P + lo->W_ff1, 0.0f, la->FF1_pre);
        ac_k_add_bias(la->FF1_pre, P + lo->b_ff1, N, D_ff);
        ac_k_gelu_fwd(la->FF1_pre, la->FF1, N * D_ff);
        ac_gpu_sgemm(m->ctx, 0, 1, N, D, D_ff, 1.0f, la->FF1, P + lo->W_ff2, 0.0f, la->FF2);
        ac_k_add_bias(la->FF2, P + lo->b_ff2, N, D);
        ac_k_vec_add(la->H_mid, la->FF2, la->H_out, N * D);

        H_in = la->H_out;
    }

    /* 3. Final LayerNorm + Surface Field Head [N x 4] */
    ac_k_layernorm_fwd(H_in, P + m->off_gf, P + m->off_bf, m->d_H_fin, m->d_mf, m->d_rf, N, D);
    ac_gpu_sgemm(m->ctx, 0, 1, N, 4, D, 1.0f, m->d_H_fin, P + m->off_W_surf, 0.0f, m->d_Y_surf);
    ac_k_add_bias(m->d_Y_surf, P + m->off_b_surf, N, 4);

    /* 4. PURE Differentiable Physics Surface Force Integration + 3-scalar discretization offset */
    ac_k_force_integrate_fwd(
        N, m->d_Y_surf,
        m->d_px, m->d_pz, m->d_nx, m->d_ny, m->d_nz, m->d_area,
        surf->a_ref, surf->l_ref, surf->cor[0], surf->cor[2],
        m->d_forces
    );

    float area_sum = 0.0f;
    for (int i = 0; i < N; ++i) area_sum += surf->area[i];
    float inv_ta = (area_sum > 1e-6f) ? (1.0f / area_sum) : (1.0f / 18.5f);
    ac_k_area_pool_embedding(m->d_H_fin, m->d_area, inv_ta, m->d_emb, N, D);

    float h_surf_f[6] = {0}, h_cal[3] = {0};
    ac_gpu_d2h(h_surf_f, m->d_forces, 6);
    ac_gpu_d2h(h_cal, P + m->off_b_force_cal, 3);

    h_forces[0] = h_surf_f[0] + h_cal[0]; /* Pure physics Cd_surf + scalar patch bias */
    h_forces[1] = h_surf_f[1] + h_cal[1]; /* Pure physics Cl_surf + scalar patch bias */
    h_forces[5] = h_surf_f[5] + h_cal[2]; /* Pure physics Cm_surf + scalar patch bias */
    h_forces[2] = 0.5f * h_forces[1] + h_forces[5];
    h_forces[3] = 0.5f * h_forces[1] - h_forces[5];
    h_forces[4] = h_surf_f[4];
    return AC_OK;
}

/* Exact backward pass starting from d_dY_surf [N x 4] + 3 scalar force calibration grads. */
static ac_status_t gt_run_backward_internal(
    ac_geotransolver_t *m,
    const float h_d_cal[3],
    int update_weight_grads,
    int compute_coord_grads
) {
    int N    = m->arch.n_points;
    int D    = m->arch.d_model;
    int M    = m->arch.n_slices;
    int H    = m->arch.n_heads;
    int L    = m->arch.n_layers;
    int D_in = m->arch.d_in;
    int D_ff = m->arch.d_ff;
    float *P = m->d_params;
    float *G = m->d_grads;

    /* 1. Surface Head backward -> d_dH_next */
    if (update_weight_grads) {
        ac_gpu_sgemm(m->ctx, 1, 0, 4, D, N, 1.0f, m->d_dY_surf, m->d_H_fin, 1.0f, G + m->off_W_surf);
        ac_k_bias_grad(m->d_dY_surf, G + m->off_b_surf, N, 4);
        if (h_d_cal) {
            float cur_g[3] = {0};
            ac_gpu_d2h(cur_g, G + m->off_b_force_cal, 3);
            cur_g[0] += h_d_cal[0];
            cur_g[1] += h_d_cal[1];
            cur_g[2] += h_d_cal[2];
            ac_gpu_h2d(G + m->off_b_force_cal, cur_g, 3);
        }
    }
    ac_gpu_sgemm(m->ctx, 0, 0, N, D, 4, 1.0f, m->d_dY_surf, P + m->off_W_surf, 0.0f, m->d_dH_next);

    /* Final LayerNorm backward -> d_dH_cur */
    float *H_last = (L > 0) ? m->lact[L - 1].H_out : m->d_H0;
    float *dg_f = update_weight_grads ? (G + m->off_gf) : m->d_emb; /* scratch unused if !update */
    float *db_f = update_weight_grads ? (G + m->off_bf) : m->d_emb;
    if (!update_weight_grads) {
        /* Avoid modifying G during adjoint-only call */
        ac_k_layernorm_bwd(H_last, P + m->off_gf, m->d_mf, m->d_rf, m->d_dH_next, m->d_dH_cur, m->d_dU1, m->d_dU2, N, D, 0);
    } else {
        ac_k_layernorm_bwd(H_last, P + m->off_gf, m->d_mf, m->d_rf, m->d_dH_next, m->d_dH_cur, dg_f, db_f, N, D, 0);
    }

    ac_gpu_zero(m->d_dG_emb, (size_t)N * (size_t)D);

    /* 2. Reverse pass through all GeoTransolver Physics-Attention Layers */
    for (int l = L - 1; l >= 0; --l) {
        gt_layer_off_t *lo = &m->loff[l];
        gt_layer_act_t *la = &m->lact[l];
        float *H_in = (l == 0) ? m->d_H0 : m->lact[l - 1].H_out;

        /* FFN backward */
        if (update_weight_grads) {
            ac_gpu_sgemm(m->ctx, 1, 0, D, D_ff, N, 1.0f, m->d_dH_cur, la->FF1, 1.0f, G + lo->W_ff2);
            ac_k_bias_grad(m->d_dH_cur, G + lo->b_ff2, N, D);
        }
        ac_gpu_sgemm(m->ctx, 0, 0, N, D_ff, D, 1.0f, m->d_dH_cur, P + lo->W_ff2, 0.0f, m->d_dFF1);
        ac_k_gelu_bwd(la->FF1_pre, m->d_dFF1, m->d_dFF1_pre, N * D_ff);

        if (update_weight_grads) {
            ac_gpu_sgemm(m->ctx, 1, 0, D_ff, D, N, 1.0f, m->d_dFF1_pre, la->U2, 1.0f, G + lo->W_ff1);
            ac_k_bias_grad(m->d_dFF1_pre, G + lo->b_ff1, N, D_ff);
        }
        ac_gpu_sgemm(m->ctx, 0, 0, N, D, D_ff, 1.0f, m->d_dFF1_pre, P + lo->W_ff1, 0.0f, m->d_dU2);

        /* Residual 2: dH_mid = dH_cur + LN2_bwd(dU2) */
        ac_gpu_d2d(m->d_dH_mid, m->d_dH_cur, (size_t)N * (size_t)D);
        if (update_weight_grads) {
            ac_k_layernorm_bwd(la->H_mid, P + lo->g2, la->m2, la->r2, m->d_dU2, m->d_dH_mid, G + lo->g2, G + lo->b2, N, D, 1);
        } else {
            ac_k_layernorm_bwd(la->H_mid, P + lo->g2, la->m2, la->r2, m->d_dU2, m->d_dH_mid, m->d_dU1, m->d_dFF1, N, D, 1);
        }

        /* GeoTransolver Geometry-Reinjection + Residual 1 skip path */
        ac_gpu_d2d(m->d_dH_next, m->d_dH_mid, (size_t)N * (size_t)D);
        if (update_weight_grads) {
            ac_k_geo_reinject_bwd(m->d_dH_mid, m->d_G_emb, P + lo->gate_geo, m->d_dG_emb, G + lo->gate_geo, N, D);
        } else {
            ac_k_geo_reinject_bwd(m->d_dH_mid, m->d_G_emb, P + lo->gate_geo, m->d_dG_emb, m->d_dU1, N, D);
        }

        /* Deslice backward: H_deslice = W_p @ Z_out */
        ac_gpu_sgemm(m->ctx, 1, 0, M, D, N, 1.0f, la->W_p, m->d_dH_mid, 0.0f, m->d_dZ_out);
        ac_gpu_sgemm(m->ctx, 0, 1, N, M, D, 1.0f, m->d_dH_mid, la->Z_out, 0.0f, m->d_dW_p);

        /* MHA output projection backward */
        if (update_weight_grads) {
            ac_gpu_sgemm(m->ctx, 1, 0, D, D, M, 1.0f, m->d_dZ_out, la->Z_att, 1.0f, G + lo->W_o);
            ac_k_bias_grad(m->d_dZ_out, G + lo->b_o, M, D);
        }
        ac_gpu_sgemm(m->ctx, 0, 0, M, D, D, 1.0f, m->d_dZ_out, P + lo->W_o, 0.0f, m->d_dZ_att);

        /* MHA attention backward */
        ac_k_mha_bwd(
            la->Q, la->K, la->V, la->Attn,
            m->d_dZ_att, m->d_dAttn, m->d_dScores,
            m->d_dQ, m->d_dK, m->d_dV, M, D, H
        );

        if (update_weight_grads) {
            ac_gpu_sgemm(m->ctx, 1, 0, D, D, M, 1.0f, m->d_dQ, la->Z, 1.0f, G + lo->W_q);
            ac_gpu_sgemm(m->ctx, 1, 0, D, D, M, 1.0f, m->d_dK, la->Z, 1.0f, G + lo->W_k);
            ac_gpu_sgemm(m->ctx, 1, 0, D, D, M, 1.0f, m->d_dV, la->Z, 1.0f, G + lo->W_v);
        }
        ac_gpu_sgemm(m->ctx, 0, 0, M, D, D, 1.0f, m->d_dQ, P + lo->W_q, 0.0f, m->d_dZ);
        ac_gpu_sgemm(m->ctx, 0, 0, M, D, D, 1.0f, m->d_dK, P + lo->W_k, 1.0f, m->d_dZ);
        ac_gpu_sgemm(m->ctx, 0, 0, M, D, D, 1.0f, m->d_dV, P + lo->W_v, 1.0f, m->d_dZ);

        /* Area-weighted Slice normalization & aggregation backward */
        ac_k_slice_norm_bwd(m->d_dZ, la->Z, la->S_sum, m->d_dZ_raw, m->d_dS_sum, M, D);
        ac_gpu_sgemm(m->ctx, 0, 0, N, D, M, 1.0f, la->W_a, m->d_dZ_raw, 0.0f, m->d_dV_pts);
        ac_gpu_sgemm(m->ctx, 0, 1, N, M, D, 1.0f, la->V_pts, m->d_dZ_raw, 0.0f, m->d_dW_a);
        ac_k_add_row_vec(m->d_dW_a, m->d_dS_sum, N, M);
        ac_k_area_weight_slices_bwd(m->d_dW_a, m->d_area, m->last_inv_mean_area, m->d_dW_p, N, M);

        /* Slice Softmax backward */
        ac_k_softmax_bwd(la->W_p, m->d_dW_p, m->d_dS_log, N, M);

        /* Slice & Value projections backward -> dU1 */
        if (update_weight_grads) {
            ac_gpu_sgemm(m->ctx, 1, 0, M, D, N, 1.0f, m->d_dS_log, la->U1, 1.0f, G + lo->W_slice);
            ac_k_bias_grad(m->d_dS_log, G + lo->b_slice, N, M);
            ac_gpu_sgemm(m->ctx, 1, 0, D, D, N, 1.0f, m->d_dV_pts, la->U1, 1.0f, G + lo->W_val);
            ac_k_bias_grad(m->d_dV_pts, G + lo->b_val, N, D);
        }
        ac_gpu_sgemm(m->ctx, 0, 0, N, D, M, 1.0f, m->d_dS_log, P + lo->W_slice, 0.0f, m->d_dU1);
        ac_gpu_sgemm(m->ctx, 0, 0, N, D, D, 1.0f, m->d_dV_pts, P + lo->W_val,   1.0f, m->d_dU1);

        /* Depthwise 3D Upwind / Downwind PDE Advection exact backward -> accumulates into dU1! */
        ac_k_depthwise_upwind_add_bwd(
            m->d_dH_mid, la->H_up, la->H_dn, P + lo->W_up, P + lo->W_dn,
            m->d_dH_up, m->d_dH_dn,
            update_weight_grads ? (G + lo->W_up) : NULL,
            update_weight_grads ? (G + lo->W_dn) : NULL,
            N, D
        );
        ac_k_manifold_upwind_bwd(m->d_dH_up, m->d_dH_dn, m->d_nbr, m->d_w_up, m->d_w_dn, m->d_dU1, N, D);

        /* Pre-LN 1 backward accumulates into d_dH_next (which holds residual 1) */
        if (update_weight_grads) {
            ac_k_layernorm_bwd(H_in, P + lo->g1, la->m1, la->r1, m->d_dU1, m->d_dH_next, G + lo->g1, G + lo->b1, N, D, 1);
        } else {
            ac_k_layernorm_bwd(H_in, P + lo->g1, la->m1, la->r1, m->d_dU1, m->d_dH_next, m->d_dU2, m->d_dFF1, N, D, 1);
        }

        /* Propagate to previous layer */
        ac_gpu_d2d(m->d_dH_cur, m->d_dH_next, (size_t)N * (size_t)D);
    }

    /* 3. Input Encoder backward */
    ac_k_gelu_bwd(m->d_H0_pre, m->d_dH_cur, m->d_dH0_pre, N * D);
    if (update_weight_grads) {
        ac_gpu_sgemm(m->ctx, 1, 0, D, D_in, N, 1.0f, m->d_dH0_pre, m->d_F_in, 1.0f, G + m->off_W_in);
        ac_k_bias_grad(m->d_dH0_pre, G + m->off_b_in, N, D);
        ac_gpu_sgemm(m->ctx, 1, 0, D, D_in, N, 1.0f, m->d_dG_emb,  m->d_F_in, 1.0f, G + m->off_W_geo);
        ac_k_bias_grad(m->d_dG_emb, G + m->off_b_geo, N, D);
    }

    /* 4. Exact Surface-Coordinate Chain Rule (FIA Article F4.7.5a(v) Adjoint!) */
    if (compute_coord_grads) {
        ac_gpu_sgemm(m->ctx, 0, 0, N, D_in, D, 1.0f, m->d_dH0_pre, P + m->off_W_in,  0.0f, m->d_dF_in);
        ac_gpu_sgemm(m->ctx, 0, 0, N, D_in, D, 1.0f, m->d_dG_emb,  P + m->off_W_geo, 1.0f, m->d_dF_in);
        ac_k_encode_features_bwd(
            N, m->arch.fourier_bands, D_in,
            m->d_px, m->d_py, m->d_pz, m->d_bbox, m->d_dF_in,
            m->d_dpx, m->d_dpy, m->d_dpz
        );
    }
    return AC_OK;
}

extern "C" {

ac_status_t ac_gt_create(
    ac_geotransolver_t **out_model,
    ac_gpu_ctx_t *ctx,
    const ac_config_t *cfg
) {
    if (!out_model || !ctx || !cfg) return AC_ERR_INVALID;
    if (cfg->n_layers < 1 || cfg->n_layers > GT_MAX_LAYERS) return AC_ERR_INVALID;
    if (cfg->d_model % cfg->n_heads != 0) return AC_ERR_INVALID;

    ac_geotransolver_t *m = (ac_geotransolver_t *)calloc(1, sizeof(ac_geotransolver_t));
    if (!m) return AC_ERR_ALLOC;

    m->ctx = ctx;
    m->arch.n_points      = cfg->n_points;
    m->arch.d_model       = cfg->d_model;
    m->arch.n_slices      = cfg->n_slices;
    m->arch.n_heads       = cfg->n_heads;
    m->arch.n_layers      = cfg->n_layers;
    m->arch.fourier_bands = cfg->fourier_bands;
    m->arch.d_in          = 14 + 6 * cfg->fourier_bands;
    m->arch.d_ff          = 2 * cfg->d_model;

    int N    = m->arch.n_points;
    int D    = m->arch.d_model;
    int M    = m->arch.n_slices;
    int H    = m->arch.n_heads;
    int L    = m->arch.n_layers;
    int D_in = m->arch.d_in;
    int D_ff = m->arch.d_ff;

    /* Layout flattened parameter offsets */
    size_t cur = 0;
    m->off_W_in  = alloc_off(&cur, (size_t)D * D_in);
    m->off_b_in  = alloc_off(&cur, (size_t)D);
    m->off_W_geo = alloc_off(&cur, (size_t)D * D_in);
    m->off_b_geo = alloc_off(&cur, (size_t)D);

    for (int l = 0; l < L; ++l) {
        gt_layer_off_t *lo = &m->loff[l];
        lo->g1       = alloc_off(&cur, (size_t)D);
        lo->b1       = alloc_off(&cur, (size_t)D);
        lo->W_slice  = alloc_off(&cur, (size_t)M * D);
        lo->b_slice  = alloc_off(&cur, (size_t)M);
        lo->W_val    = alloc_off(&cur, (size_t)D * D);
        lo->b_val    = alloc_off(&cur, (size_t)D);
        lo->W_q      = alloc_off(&cur, (size_t)D * D);
        lo->W_k      = alloc_off(&cur, (size_t)D * D);
        lo->W_v      = alloc_off(&cur, (size_t)D * D);
        lo->W_o      = alloc_off(&cur, (size_t)D * D);
        lo->b_o      = alloc_off(&cur, (size_t)D);
        lo->W_up     = alloc_off(&cur, (size_t)D);
        lo->W_dn     = alloc_off(&cur, (size_t)D);
        lo->gate_geo = alloc_off(&cur, (size_t)D);
        lo->g2       = alloc_off(&cur, (size_t)D);
        lo->b2       = alloc_off(&cur, (size_t)D);
        lo->W_ff1    = alloc_off(&cur, (size_t)D_ff * D);
        lo->b_ff1    = alloc_off(&cur, (size_t)D_ff);
        lo->W_ff2    = alloc_off(&cur, (size_t)D * D_ff);
        lo->b_ff2    = alloc_off(&cur, (size_t)D);
    }

    m->off_gf          = alloc_off(&cur, (size_t)D);
    m->off_bf          = alloc_off(&cur, (size_t)D);
    m->off_W_surf      = alloc_off(&cur, (size_t)4 * D);
    m->off_b_surf      = alloc_off(&cur, (size_t)4);
    m->off_b_force_cal = alloc_off(&cur, 3u);
    m->n_params        = cur;

    /* Allocate flat GPU weights, grads, AdamW moments, and SWA accumulator */
    m->d_params     = gpu_alloc_tracked(m->n_params, &m->vram_bytes);
    m->d_grads      = gpu_alloc_tracked(m->n_params, &m->vram_bytes);
    m->d_adam_m     = gpu_alloc_tracked(m->n_params, &m->vram_bytes);
    m->d_adam_v     = gpu_alloc_tracked(m->n_params, &m->vram_bytes);
    m->d_swa_params = gpu_alloc_tracked(m->n_params, &m->vram_bytes);
    m->swa_count    = 0;

    /* Deterministic Xavier initialization on host -> upload once */
    float *h_init = (float *)calloc(m->n_params, sizeof(float));
    if (!h_init || !m->d_params || !m->d_grads || !m->d_adam_m || !m->d_adam_v) {
        free(h_init);
        ac_gt_destroy(m);
        return AC_ERR_ALLOC;
    }

    ac_rng_t rng;
    ac_rng_seed(&rng, cfg->seed);
    init_xavier_uniform(&rng, h_init + m->off_W_in,  (size_t)D_in, (size_t)D, 1.0f);
    init_xavier_uniform(&rng, h_init + m->off_W_geo, (size_t)D_in, (size_t)D, 0.5f);

    float res_gain = 1.0f / sqrtf(2.0f * (float)L);
    for (int l = 0; l < L; ++l) {
        gt_layer_off_t *lo = &m->loff[l];
        for (int d = 0; d < D; ++d) {
            h_init[lo->g1 + d] = 1.0f;
            h_init[lo->g2 + d] = 1.0f;
            h_init[lo->gate_geo + d] = 0.1f;
        }
        init_xavier_uniform(&rng, h_init + lo->W_slice, (size_t)D, (size_t)M, 1.0f);
        init_xavier_uniform(&rng, h_init + lo->W_val,   (size_t)D, (size_t)D, 1.0f);
        init_xavier_uniform(&rng, h_init + lo->W_q,     (size_t)D, (size_t)D, 1.0f);
        init_xavier_uniform(&rng, h_init + lo->W_k,     (size_t)D, (size_t)D, 1.0f);
        init_xavier_uniform(&rng, h_init + lo->W_v,     (size_t)D, (size_t)D, 1.0f);
        init_xavier_uniform(&rng, h_init + lo->W_o,     (size_t)D, (size_t)D, res_gain);
        for (int d = 0; d < D; ++d) {
            h_init[lo->W_up + d] = 0.10f;
            h_init[lo->W_dn + d] = 0.10f;
        }
        init_xavier_uniform(&rng, h_init + lo->W_ff1,   (size_t)D, (size_t)D_ff, 1.0f);
        init_xavier_uniform(&rng, h_init + lo->W_ff2,   (size_t)D_ff, (size_t)D, res_gain);
    }
    for (int d = 0; d < D; ++d) h_init[m->off_gf + d] = 1.0f;
    init_xavier_uniform(&rng, h_init + m->off_W_surf,  (size_t)D, 4u, 0.08f);
    h_init[m->off_b_surf + 0] = -0.20f; /* Physical mean surface Cp prior */

    ac_gpu_h2d(m->d_params, h_init, m->n_params);
    free(h_init);
    ac_gpu_zero(m->d_grads,      m->n_params);
    ac_gpu_zero(m->d_adam_m,     m->n_params);
    ac_gpu_zero(m->d_adam_v,     m->n_params);
    ac_gpu_zero(m->d_swa_params, m->n_params);

    /* Allocate input & activation buffers */
    m->d_px    = gpu_alloc_tracked((size_t)N, &m->vram_bytes);
    m->d_py    = gpu_alloc_tracked((size_t)N, &m->vram_bytes);
    m->d_pz    = gpu_alloc_tracked((size_t)N, &m->vram_bytes);
    m->d_nx    = gpu_alloc_tracked((size_t)N, &m->vram_bytes);
    m->d_ny    = gpu_alloc_tracked((size_t)N, &m->vram_bytes);
    m->d_nz    = gpu_alloc_tracked((size_t)N, &m->vram_bytes);
    m->d_area     = gpu_alloc_tracked((size_t)N, &m->vram_bytes);
    m->d_curv     = gpu_alloc_tracked((size_t)N, &m->vram_bytes);
    m->d_bbox     = gpu_alloc_tracked(6,         &m->vram_bytes);
    cudaMalloc((void **)&m->d_nbr, (size_t)N * GT_KNN_K * sizeof(int32_t));
    m->vram_bytes += (size_t)N * GT_KNN_K * sizeof(int32_t);
    m->d_w_up     = gpu_alloc_tracked((size_t)N * GT_KNN_K, &m->vram_bytes);
    m->d_w_dn     = gpu_alloc_tracked((size_t)N * GT_KNN_K, &m->vram_bytes);
    m->knn_active_slot = -1;
    m->d_cp_gt = gpu_alloc_tracked((size_t)N, &m->vram_bytes);
    m->d_tx_gt = gpu_alloc_tracked((size_t)N, &m->vram_bytes);
    m->d_ty_gt = gpu_alloc_tracked((size_t)N, &m->vram_bytes);
    m->d_tz_gt = gpu_alloc_tracked((size_t)N, &m->vram_bytes);

    m->d_F_in   = gpu_alloc_tracked((size_t)N * D_in, &m->vram_bytes);
    m->d_H0_pre = gpu_alloc_tracked((size_t)N * D,    &m->vram_bytes);
    m->d_H0     = gpu_alloc_tracked((size_t)N * D,    &m->vram_bytes);
    m->d_G_emb  = gpu_alloc_tracked((size_t)N * D,    &m->vram_bytes);

    for (int l = 0; l < L; ++l) {
        gt_layer_act_t *la = &m->lact[l];
        la->U1        = gpu_alloc_tracked((size_t)N * D, &m->vram_bytes);
        la->m1        = gpu_alloc_tracked((size_t)N,     &m->vram_bytes);
        la->r1        = gpu_alloc_tracked((size_t)N,     &m->vram_bytes);
        la->S_log     = gpu_alloc_tracked((size_t)N * M, &m->vram_bytes);
        la->W_p       = gpu_alloc_tracked((size_t)N * M, &m->vram_bytes);
        la->W_a       = gpu_alloc_tracked((size_t)N * M, &m->vram_bytes);
        la->V_pts     = gpu_alloc_tracked((size_t)N * D, &m->vram_bytes);
        la->Z_raw     = gpu_alloc_tracked((size_t)M * D, &m->vram_bytes);
        la->S_sum     = gpu_alloc_tracked((size_t)M,     &m->vram_bytes);
        la->Z         = gpu_alloc_tracked((size_t)M * D, &m->vram_bytes);
        la->Q         = gpu_alloc_tracked((size_t)M * D, &m->vram_bytes);
        la->K         = gpu_alloc_tracked((size_t)M * D, &m->vram_bytes);
        la->V         = gpu_alloc_tracked((size_t)M * D, &m->vram_bytes);
        la->Scores    = gpu_alloc_tracked((size_t)H * M * M, &m->vram_bytes);
        la->Attn      = gpu_alloc_tracked((size_t)H * M * M, &m->vram_bytes);
        la->Z_att     = gpu_alloc_tracked((size_t)M * D, &m->vram_bytes);
        la->Z_out     = gpu_alloc_tracked((size_t)M * D, &m->vram_bytes);
        la->H_deslice = gpu_alloc_tracked((size_t)N * D, &m->vram_bytes);
        la->H_up      = gpu_alloc_tracked((size_t)N * D, &m->vram_bytes);
        la->H_dn      = gpu_alloc_tracked((size_t)N * D, &m->vram_bytes);
        la->H_mid     = gpu_alloc_tracked((size_t)N * D, &m->vram_bytes);
        la->U2        = gpu_alloc_tracked((size_t)N * D, &m->vram_bytes);
        la->m2        = gpu_alloc_tracked((size_t)N,     &m->vram_bytes);
        la->r2        = gpu_alloc_tracked((size_t)N,     &m->vram_bytes);
        la->FF1_pre   = gpu_alloc_tracked((size_t)N * D_ff, &m->vram_bytes);
        la->FF1       = gpu_alloc_tracked((size_t)N * D_ff, &m->vram_bytes);
        la->FF2       = gpu_alloc_tracked((size_t)N * D, &m->vram_bytes);
        la->H_out     = gpu_alloc_tracked((size_t)N * D, &m->vram_bytes);
    }

    m->d_H_fin   = gpu_alloc_tracked((size_t)N * D, &m->vram_bytes);
    m->d_mf      = gpu_alloc_tracked((size_t)N,     &m->vram_bytes);
    m->d_rf      = gpu_alloc_tracked((size_t)N,     &m->vram_bytes);
    m->d_Y_surf  = gpu_alloc_tracked((size_t)N * 4, &m->vram_bytes);
    m->d_forces  = gpu_alloc_tracked(6,  &m->vram_bytes);
    m->d_emb     = gpu_alloc_tracked((size_t)D, &m->vram_bytes);
    cudaMalloc((void **)&m->d_metrics, 6 * sizeof(double));
    m->vram_bytes += 6 * sizeof(double);

    /* Backward scratch buffers */
    m->d_dY_surf  = gpu_alloc_tracked((size_t)N * 4,    &m->vram_bytes);
    m->d_dH_cur   = gpu_alloc_tracked((size_t)N * D,    &m->vram_bytes);
    m->d_dH_mid   = gpu_alloc_tracked((size_t)N * D,    &m->vram_bytes);
    m->d_dH_next  = gpu_alloc_tracked((size_t)N * D,    &m->vram_bytes);
    m->d_dH_up    = gpu_alloc_tracked((size_t)N * D,    &m->vram_bytes);
    m->d_dH_dn    = gpu_alloc_tracked((size_t)N * D,    &m->vram_bytes);
    m->d_dG_emb   = gpu_alloc_tracked((size_t)N * D,    &m->vram_bytes);
    m->d_dU1      = gpu_alloc_tracked((size_t)N * D,    &m->vram_bytes);
    m->d_dU2      = gpu_alloc_tracked((size_t)N * D,    &m->vram_bytes);
    m->d_dFF1     = gpu_alloc_tracked((size_t)N * D_ff, &m->vram_bytes);
    m->d_dFF1_pre = gpu_alloc_tracked((size_t)N * D_ff, &m->vram_bytes);
    m->d_dZ_out   = gpu_alloc_tracked((size_t)M * D,    &m->vram_bytes);
    m->d_dZ_att   = gpu_alloc_tracked((size_t)M * D,    &m->vram_bytes);
    m->d_dZ       = gpu_alloc_tracked((size_t)M * D,    &m->vram_bytes);
    m->d_dZ_raw   = gpu_alloc_tracked((size_t)M * D,    &m->vram_bytes);
    m->d_dS_sum   = gpu_alloc_tracked((size_t)M,        &m->vram_bytes);
    m->d_dQ       = gpu_alloc_tracked((size_t)M * D,    &m->vram_bytes);
    m->d_dK       = gpu_alloc_tracked((size_t)M * D,    &m->vram_bytes);
    m->d_dV       = gpu_alloc_tracked((size_t)M * D,    &m->vram_bytes);
    m->d_dAttn    = gpu_alloc_tracked((size_t)H * M * M, &m->vram_bytes);
    m->d_dScores  = gpu_alloc_tracked((size_t)H * M * M, &m->vram_bytes);
    m->d_dW_p     = gpu_alloc_tracked((size_t)N * M,    &m->vram_bytes);
    m->d_dW_a     = gpu_alloc_tracked((size_t)N * M,    &m->vram_bytes);
    m->d_dS_log   = gpu_alloc_tracked((size_t)N * M,    &m->vram_bytes);
    m->d_dV_pts   = gpu_alloc_tracked((size_t)N * D,    &m->vram_bytes);
    m->d_dH0_pre  = gpu_alloc_tracked((size_t)N * D,    &m->vram_bytes);
    m->d_dF_in    = gpu_alloc_tracked((size_t)N * D_in, &m->vram_bytes);
    m->d_dpx      = gpu_alloc_tracked((size_t)N,        &m->vram_bytes);
    m->d_dpy      = gpu_alloc_tracked((size_t)N,        &m->vram_bytes);
    m->d_dpz      = gpu_alloc_tracked((size_t)N,        &m->vram_bytes);
    m->d_norm_sq  = gpu_alloc_tracked(1,                &m->vram_bytes);

    if (!m->d_norm_sq || !m->d_dF_in) {
        ac_gt_destroy(m);
        return AC_ERR_ALLOC;
    }

    *out_model = m;
    return AC_OK;
}

void ac_gt_destroy(ac_geotransolver_t *m) {
    if (!m) return;
    ac_gpu_free(m->d_params); ac_gpu_free(m->d_grads);
    ac_gpu_free(m->d_adam_m); ac_gpu_free(m->d_adam_v); ac_gpu_free(m->d_swa_params);
    ac_gpu_free(m->d_px); ac_gpu_free(m->d_py); ac_gpu_free(m->d_pz);
    ac_gpu_free(m->d_nx); ac_gpu_free(m->d_ny); ac_gpu_free(m->d_nz);
    ac_gpu_free(m->d_area); ac_gpu_free(m->d_curv); ac_gpu_free(m->d_bbox);
    ac_gpu_free(m->d_nbr); ac_gpu_free(m->d_w_up); ac_gpu_free(m->d_w_dn);
    for (int s = 0; s < m->knn_cache_count; ++s) {
        free(m->knn_cache[s].nbr); free(m->knn_cache[s].w_up); free(m->knn_cache[s].w_dn);
    }
    ac_gpu_free(m->d_cp_gt); ac_gpu_free(m->d_tx_gt); ac_gpu_free(m->d_ty_gt); ac_gpu_free(m->d_tz_gt);
    ac_gpu_free(m->d_F_in); ac_gpu_free(m->d_H0_pre); ac_gpu_free(m->d_H0); ac_gpu_free(m->d_G_emb);
    for (int l = 0; l < m->arch.n_layers; ++l) {
        gt_layer_act_t *la = &m->lact[l];
        ac_gpu_free(la->U1); ac_gpu_free(la->m1); ac_gpu_free(la->r1);
        ac_gpu_free(la->S_log); ac_gpu_free(la->W_p); ac_gpu_free(la->W_a); ac_gpu_free(la->V_pts);
        ac_gpu_free(la->Z_raw); ac_gpu_free(la->S_sum); ac_gpu_free(la->Z);
        ac_gpu_free(la->Q); ac_gpu_free(la->K); ac_gpu_free(la->V);
        ac_gpu_free(la->Scores); ac_gpu_free(la->Attn); ac_gpu_free(la->Z_att); ac_gpu_free(la->Z_out);
        ac_gpu_free(la->H_deslice); ac_gpu_free(la->H_up); ac_gpu_free(la->H_dn); ac_gpu_free(la->H_mid);
        ac_gpu_free(la->U2); ac_gpu_free(la->m2); ac_gpu_free(la->r2);
        ac_gpu_free(la->FF1_pre); ac_gpu_free(la->FF1); ac_gpu_free(la->FF2); ac_gpu_free(la->H_out);
    }
    ac_gpu_free(m->d_H_fin); ac_gpu_free(m->d_mf); ac_gpu_free(m->d_rf);
    ac_gpu_free(m->d_Y_surf); ac_gpu_free(m->d_forces); ac_gpu_free(m->d_emb);
    ac_gpu_free(m->d_metrics);
    ac_gpu_free(m->d_dY_surf); ac_gpu_free(m->d_dH_cur); ac_gpu_free(m->d_dH_mid); ac_gpu_free(m->d_dH_next);
    ac_gpu_free(m->d_dH_up); ac_gpu_free(m->d_dH_dn);
    ac_gpu_free(m->d_dG_emb); ac_gpu_free(m->d_dU1); ac_gpu_free(m->d_dU2);
    ac_gpu_free(m->d_dFF1); ac_gpu_free(m->d_dFF1_pre);
    ac_gpu_free(m->d_dZ_out); ac_gpu_free(m->d_dZ_att); ac_gpu_free(m->d_dZ); ac_gpu_free(m->d_dZ_raw);
    ac_gpu_free(m->d_dS_sum); ac_gpu_free(m->d_dQ); ac_gpu_free(m->d_dK); ac_gpu_free(m->d_dV);
    ac_gpu_free(m->d_dAttn); ac_gpu_free(m->d_dScores); ac_gpu_free(m->d_dW_p); ac_gpu_free(m->d_dW_a); ac_gpu_free(m->d_dS_log);
    ac_gpu_free(m->d_dV_pts); ac_gpu_free(m->d_dH0_pre); ac_gpu_free(m->d_dF_in);
    ac_gpu_free(m->d_dpx); ac_gpu_free(m->d_dpy); ac_gpu_free(m->d_dpz); ac_gpu_free(m->d_norm_sq);
    free(m);
}

/* 22D Core F1 / Bluff-Body Aerodynamic Physics Invariants (ZERO geo_parameters_all.csv!):
 * Group 1 [0..10]: Global scales, Gauss-divergence prismatic volume fullness & Buckingham-Pi form/base drag
 * Group 2 [11..21]: Ground-relative fastback/deck separation, F1 underbody/diffuser, boat-tail & windshield */
void ac_compute_mesh_invariants(const ac_surface_t *s, float out[AC_MESH_INV_DIM]) {
    if (!s || !out || s->n_points <= 0) return;
    float xmin = s->px[0], xmax = s->px[0];
    float ymax = fabsf(s->py[0]);
    float zmin = s->pz[0], zmax = s->pz[0];
    double sum_a = 0.0, vol3 = 0.0;
    for (int32_t i = 0; i < s->n_points; ++i) {
        if (s->px[i] < xmin) xmin = s->px[i];
        if (s->px[i] > xmax) xmax = s->px[i];
        float ay = fabsf(s->py[i]);
        if (ay > ymax) ymax = ay;
        if (s->pz[i] < zmin) zmin = s->pz[i];
        if (s->pz[i] > zmax) zmax = s->pz[i];
        double a = (double)s->area[i];
        sum_a += a;
        vol3 += ((double)s->px[i] * s->nx[i] + (double)s->py[i] * s->ny[i] + (double)s->pz[i] * s->nz[i]) * a;
    }
    double L = (double)fmaxf(0.5f, xmax - xmin);
    double H = (double)fmaxf(0.2f, zmax - zmin);
    if (ymax < 0.2f) ymax = 0.2f;
    double aref = (s->a_ref > 0.1f) ? (double)s->a_ref : 2.17;

    double a_f = 0.0, a_r = 0.0, n_f = 0.0, n_r = 0.0, a_b = 0.0;
    double z_bk_s = 0.0, nx_bk_s = 0.0, w_bk = 0.0;
    double z_dk_s = 0.0, w_dk = 0.0;
    double z_ff_s = 0.0, w_ff = 0.0, z_fm_s = 0.0, w_fm = 0.0, z_fr_s = 0.0, w_fr = 0.0;
    double z_df_s = 0.0, nx_df_s = 0.0, w_df = 0.0;
    double y_md_s = 0.0, w_md = 0.0, y_rr_s = 0.0, w_rr = 0.0;
    double nx_ws_s = 0.0, w_ws = 0.0, z_hd_s = 0.0, w_hd = 0.0;

    for (int32_t i = 0; i < s->n_points; ++i) {
        double a  = (double)s->area[i];
        double x  = (double)s->px[i];
        double ay = (double)fabsf(s->py[i]);
        double z  = (double)s->pz[i];
        double zr = z - (double)zmin;
        double xn = (x - (double)xmin) / L;
        double zn = zr / H;
        double nx = (double)s->nx[i];
        double nz = (double)s->nz[i];

        if (nx < 0.0) {
            double p = -nx;
            a_f += p * a;
            n_f += (p * p * p) * a;
        } else {
            double p = nx;
            a_r += p * a;
            n_r += (p * p * p) * a;
        }
        if (xn > 0.85 && nx > 0.30) a_b += nx * a;

        if (xn > 0.60 && xn < 0.82 && nz > 0.15 && zn > 0.45) {
            z_bk_s += zr * a; nx_bk_s += nx * a; w_bk += a;
        }
        if (xn > 0.82 && nz > 0.15 && zn > 0.35) {
            z_dk_s += zr * a; w_dk += a;
        }
        if (nz < -0.40 && ay < 0.60 * (double)ymax) {
            if (xn > 0.15 && xn < 0.38) { z_ff_s += zr * a; w_ff += a; }
            if (xn > 0.38 && xn < 0.68) { z_fm_s += zr * a; w_fm += a; }
            if (xn > 0.68 && xn < 0.85) { z_fr_s += zr * a; w_fr += a; }
        }
        if (xn > 0.82 && nz < -0.15 && ay < 0.65 * (double)ymax) {
            z_df_s += zr * a; nx_df_s += nx * a; w_df += a;
        }
        if (zn > 0.20 && zn < 0.70) {
            if (xn > 0.40 && xn < 0.65) { y_md_s += ay * a; w_md += a; }
            if (xn > 0.82)              { y_rr_s += ay * a; w_rr += a; }
        }
        if (xn > 0.22 && xn < 0.44 && nz > 0.20 && nx < -0.15 && zn > 0.50) {
            nx_ws_s += nx * a; w_ws += a;
        }
        if (xn > 0.08 && xn < 0.28 && nz > 0.35 && zn > 0.30) {
            z_hd_s += zr * a; w_hd += a;
        }
    }

    double y_mid = (w_md > 1e-6) ? (y_md_s / w_md) : (0.80 * (double)ymax);
    double y_rr  = (w_rr > 1e-6) ? (y_rr_s / w_rr) : (0.70 * (double)ymax);

    /* Group 1 [0..10]: Global scales, Gauss enclosed volume & Buckingham-Pi drag areas */
    out[0]  = (float)aref;
    out[1]  = (float)L;
    out[2]  = ymax;
    out[3]  = (float)H;
    out[4]  = (float)(sum_a / aref);
    out[5]  = (float)((vol3 / 3.0) / (aref * L));
    out[6]  = (float)(a_f / aref);
    out[7]  = (float)(a_r / aref);
    out[8]  = (float)(n_f / aref);
    out[9]  = (float)(n_r / aref);
    out[10] = (float)(a_b / aref);

    /* Group 2 [11..21]: Fastback/deck wake separation, F1 underbody/diffuser, boat-tail & windshield */
    out[11] = (w_bk > 1e-6) ? (float)(z_bk_s  / w_bk) : (float)(0.80 * H);
    out[12] = (w_bk > 1e-6) ? (float)(nx_bk_s / w_bk) : 0.30f;
    out[13] = (w_dk > 1e-6) ? (float)(z_dk_s  / w_dk) : (float)(0.65 * H);
    out[14] = (w_ff > 1e-6) ? (float)(z_ff_s  / w_ff) : 0.15f;
    out[15] = (w_fm > 1e-6) ? (float)(z_fm_s  / w_fm) : 0.15f;
    out[16] = (w_fr > 1e-6) ? (float)(z_fr_s  / w_fr) : 0.15f;
    out[17] = (w_df > 1e-6) ? (float)(z_df_s  / w_df) : 0.25f;
    out[18] = (w_df > 1e-6) ? (float)(nx_df_s / w_df) : 0.15f;
    out[19] = (float)(y_rr / (y_mid > 0.1 ? y_mid : 0.1));
    out[20] = (w_ws > 1e-6) ? (float)(nx_ws_s / w_ws) : -0.45f;
    out[21] = (w_hd > 1e-6) ? (float)(z_hd_s  / w_hd) : (float)(0.55 * H);
}

/* 57D Continuous 3D Outer-Mold-Line (OML) Aerodynamic Profile (ZERO geo_parameters_all.csv!):
 * Group 1 [0..30]: 7 global scales + 8 longitudinal stations x (top elevation, top nx-slope, floor clearance)
 * Group 2 [31..56]: 8 stations x (side-flank width, Sears-Haack windward & leeward area) + Newtonian drag */
void ac_compute_oml_profile(const ac_surface_t *s, float out[AC_OML_PROF_DIM]) {
    if (!s || !out || s->n_points <= 0) return;
    float xmin = s->px[0], xmax = s->px[0];
    float ymax = fabsf(s->py[0]);
    float zmin = s->pz[0], zmax = s->pz[0];
    double sum_a = 0.0;
    for (int32_t i = 0; i < s->n_points; ++i) {
        if (s->px[i] < xmin) xmin = s->px[i];
        if (s->px[i] > xmax) xmax = s->px[i];
        float ay = fabsf(s->py[i]);
        if (ay > ymax) ymax = ay;
        if (s->pz[i] < zmin) zmin = s->pz[i];
        if (s->pz[i] > zmax) zmax = s->pz[i];
        sum_a += (double)s->area[i];
    }
    float L = fmaxf(0.5f, xmax - xmin);
    float H = fmaxf(0.2f, zmax - zmin);
    if (ymax < 0.2f) ymax = 0.2f;
    double aref = (s->a_ref > 0.1f) ? (double)s->a_ref : 2.17;
    const double c_ref = 2.17;

    enum { NB = 8 };
    double tz_s[NB] = {0}, tn_s[NB] = {0}, t_w[NB] = {0};
    double uz_s[NB] = {0}, u_w[NB]  = {0};
    double fy_s[NB] = {0}, f_w[NB]  = {0};
    double aw_s[NB] = {0}, al_s[NB] = {0};
    double newt_f = 0.0, newt_r = 0.0;

    for (int32_t i = 0; i < s->n_points; ++i) {
        double a = (double)s->area[i];
        float x = s->px[i], ay = fabsf(s->py[i]), z = s->pz[i];
        float xn = (x - xmin) / L;
        float zn = (z - zmin) / H;
        float nx = s->nx[i], nz = s->nz[i];
        int b = (int)(xn * (float)NB);
        if (b < 0) b = 0;
        if (b >= NB) b = NB - 1;

        if (nz > 0.15f && zn > 0.25f) {
            tz_s[b] += (double)z  * a;
            tn_s[b] += (double)nx * a;
            t_w[b]  += a;
        }
        if (nz < -0.35f && ay < 0.65f * ymax) {
            uz_s[b] += (double)z * a;
            u_w[b]  += a;
        }
        if (zn > 0.20f && zn < 0.70f) {
            fy_s[b] += (double)ay * a;
            f_w[b]  += a;
        }
        if (nx < 0.0f) {
            double p = (double)(-nx);
            aw_s[b] += p * a;
            newt_f  += (p * p * p) * a;
        } else {
            double p = (double)nx;
            al_s[b] += p * a;
            newt_r  += (p * p * p) * a;
        }
    }

    out[0] = (float)aref;
    out[1] = L;
    out[2] = ymax;
    out[3] = H;
    out[4] = xmin;
    out[5] = xmax;
    out[6] = (float)(sum_a / c_ref);
    int p1 = 7;
    for (int b = 0; b < NB; ++b) {
        out[p1++] = (t_w[b] > 1e-6) ? (float)(tz_s[b] / t_w[b]) : 0.50f;
        out[p1++] = (t_w[b] > 1e-6) ? (float)(tn_s[b] / t_w[b]) : 0.00f;
        out[p1++] = (u_w[b] > 1e-6) ? (float)(uz_s[b] / u_w[b]) : -0.15f;
    }
    int p2 = 31;
    for (int b = 0; b < NB; ++b) {
        out[p2++] = (f_w[b] > 1e-6) ? (float)(fy_s[b] / f_w[b]) : 0.75f;
        out[p2++] = (float)(aw_s[b] / c_ref);
        out[p2++] = (float)(al_s[b] / c_ref);
    }
    out[55] = (float)(newt_f / c_ref);
    out[56] = (float)(newt_r / c_ref);
}

void ac_gt_get_arch(const ac_geotransolver_t *m, ac_gt_arch_t *out_arch) {
    if (m && out_arch) *out_arch = m->arch;
}
size_t ac_gt_param_count(const ac_geotransolver_t *m) { return m ? m->n_params : 0; }
size_t ac_gt_vram_bytes(const ac_geotransolver_t *m)  { return m ? m->vram_bytes : 0; }

ac_status_t ac_gt_forward(
    ac_geotransolver_t *m,
    const ac_surface_t *surf,
    ac_gt_eval_out_t *out_eval,
    float *out_cp,
    float *out_tau,
    float *out_embedding
) {
    if (!m || !surf || surf->n_points != m->arch.n_points) return AC_ERR_INVALID;
    upload_surface_to_gpu(m, surf, out_eval != NULL, 0);

    float h_f[6] = {0};
    ac_status_t st = gt_run_forward_internal(m, surf, h_f);
    if (st != AC_OK) return st;

    if (out_eval) {
        memset(out_eval, 0, sizeof(*out_eval));
        out_eval->pred_forces.cd  = h_f[0];
        out_eval->pred_forces.cl  = h_f[1];
        out_eval->pred_forces.clf = h_f[2];
        out_eval->pred_forces.clr = h_f[3];
        out_eval->pred_forces.cs  = h_f[4];
        out_eval->pred_forces.cm  = h_f[5];
        out_eval->pred_forces.balance_front_pct =
            (fabsf(h_f[1]) > 1e-4f) ? (100.0f * h_f[2] / h_f[1]) : 50.0f;

        cudaMemset(m->d_metrics, 0, 6 * sizeof(double));
        ac_k_loss_and_force_bwd(
            m->arch.n_points, m->d_Y_surf,
            m->d_cp_gt, m->d_tx_gt, m->d_ty_gt, m->d_tz_gt,
            m->d_px, m->d_pz, m->d_nx, m->d_ny, m->d_nz, m->d_area,
            surf->a_ref, surf->l_ref, surf->cor[0], surf->cor[2],
            1.0f, 1.0f, 0.0f, 0.0f, 0.0f,
            m->d_dY_surf, NULL, NULL, m->d_metrics
        );
        double met[6] = {0};
        cudaMemcpy(met, m->d_metrics, 6 * sizeof(double), cudaMemcpyDeviceToHost);
        double invN = 1.0 / (double)m->arch.n_points;
        double cp_mse_d  = met[0] * invN;
        double cp_wmse_d = met[4] * invN;
        double tau_mse_d = met[2] * invN / 3.0;
        out_eval->cp_mse  = (float)cp_mse_d;
        out_eval->tau_mse = (float)tau_mse_d;
        out_eval->cp_rel_l2_pct  = (float)(100.0 * sqrt(met[0] / (met[1] + 1e-12)));
        out_eval->tau_rel_l2_pct = (float)(100.0 * sqrt(met[2] / (met[3] + 1e-12)));

        double dcd = (double)h_f[0] - (double)surf->cd_gt;
        double dcl = (double)h_f[1] - (double)surf->cl_gt;
        double cm_gt = 0.5 * ((double)surf->clf_gt - (double)surf->clr_gt);
        double dcm = (double)h_f[5] - cm_gt;
        /* Inverse-variance F1 Drag/Lift/Pitch force-loss parity (std(Cl)/std(Cd) ~ 3.4 -> 10x Cd weight!) */
        double force_mse_d = (6.0 * dcd * dcd + 0.6 * dcl * dcl + 1.5 * dcm * dcm) / 8.1;
        out_eval->force_mse = (float)force_mse_d;
        out_eval->total_loss_f64 = cp_wmse_d + 0.25 * tau_mse_d + 2.0 * force_mse_d;
        out_eval->total_loss = (float)out_eval->total_loss_f64;
    }

    if (out_cp || out_tau) {
        int N = m->arch.n_points;
        float *h_y = (float *)malloc((size_t)N * 4u * sizeof(float));
        if (!h_y) return AC_ERR_ALLOC;
        ac_gpu_d2h(h_y, m->d_Y_surf, (size_t)N * 4u);
        for (int i = 0; i < N; ++i) {
            if (out_cp) out_cp[i] = h_y[4 * i + 0];
            if (out_tau) {
                out_tau[3 * i + 0] = h_y[4 * i + 1] * 0.01f;
                out_tau[3 * i + 1] = h_y[4 * i + 2] * 0.01f;
                out_tau[3 * i + 2] = h_y[4 * i + 3] * 0.01f;
            }
        }
        free(h_y);
    }

    if (out_embedding) {
        ac_gpu_d2h(out_embedding, m->d_emb, (size_t)m->arch.d_model);
    }

    return AC_OK;
}

ac_status_t ac_gt_forward_sym(
    ac_geotransolver_t *m,
    const ac_surface_t *surf,
    ac_gt_eval_out_t *out_eval,
    float *out_cp,
    float *out_tau
) {
    if (!m || !surf || surf->n_points != m->arch.n_points) return AC_ERR_INVALID;
    int N = m->arch.n_points;
    float *h_y0 = (float *)malloc((size_t)N * 4u * sizeof(float));
    float *h_y1 = (float *)malloc((size_t)N * 4u * sizeof(float));
    if (!h_y0 || !h_y1) { free(h_y0); free(h_y1); return AC_ERR_ALLOC; }

    float f0[6] = {0}, f1[6] = {0};
    upload_surface_to_gpu(m, surf, 0, 0);
    ac_status_t st = gt_run_forward_internal(m, surf, f0);
    if (st != AC_OK) { free(h_y0); free(h_y1); return st; }
    ac_gpu_d2h(h_y0, m->d_Y_surf, (size_t)N * 4u);

    upload_surface_to_gpu(m, surf, 0, 1);
    st = gt_run_forward_internal(m, surf, f1);
    if (st != AC_OK) { free(h_y0); free(h_y1); return st; }
    ac_gpu_d2h(h_y1, m->d_Y_surf, (size_t)N * 4u);

    double cp_se = 0.0, cp_r2 = 0.0, tau_se = 0.0, tau_r2 = 0.0;
    for (int i = 0; i < N; ++i) {
        float cp = 0.5f * (h_y0[4 * i + 0] + h_y1[4 * i + 0]);
        float tx = 0.5f * (h_y0[4 * i + 1] + h_y1[4 * i + 1]) * 0.01f;
        float ty = 0.5f * (h_y0[4 * i + 2] - h_y1[4 * i + 2]) * 0.01f;
        float tz = 0.5f * (h_y0[4 * i + 3] + h_y1[4 * i + 3]) * 0.01f;
        if (out_cp) out_cp[i] = cp;
        if (out_tau) {
            out_tau[3 * i + 0] = tx;
            out_tau[3 * i + 1] = ty;
            out_tau[3 * i + 2] = tz;
        }
        if (out_eval) {
            double ec = (double)cp - (double)surf->cp[i];
            cp_se += ec * ec;
            cp_r2 += (double)surf->cp[i] * (double)surf->cp[i];
            double ex = (double)tx - (double)surf->taux[i];
            double ey = (double)ty - (double)surf->tauy[i];
            double ez = (double)tz - (double)surf->tauz[i];
            tau_se += ex * ex + ey * ey + ez * ez;
            tau_r2 += (double)surf->taux[i] * surf->taux[i] +
                      (double)surf->tauy[i] * surf->tauy[i] +
                      (double)surf->tauz[i] * surf->tauz[i];
        }
    }
    free(h_y0); free(h_y1);

    if (out_eval) {
        memset(out_eval, 0, sizeof(*out_eval));
        float cd  = 0.5f * (f0[0] + f1[0]);
        float cl  = 0.5f * (f0[1] + f1[1]);
        float clf = 0.5f * (f0[2] + f1[2]);
        float clr = 0.5f * (f0[3] + f1[3]);
        float cs  = 0.5f * (f0[4] - f1[4]);
        float cm  = 0.5f * (f0[5] + f1[5]);
        out_eval->pred_forces.cd  = cd;
        out_eval->pred_forces.cl  = cl;
        out_eval->pred_forces.clf = clf;
        out_eval->pred_forces.clr = clr;
        out_eval->pred_forces.cs  = cs;
        out_eval->pred_forces.cm  = cm;
        out_eval->pred_forces.balance_front_pct =
            (fabsf(cl) > 1e-4f) ? (100.0f * clf / cl) : 50.0f;
        out_eval->cp_mse         = (float)(cp_se / (double)N);
        out_eval->tau_mse        = (float)(tau_se / (3.0 * (double)N));
        out_eval->cp_rel_l2_pct  = (float)(100.0 * sqrt(cp_se / (cp_r2 + 1e-12)));
        out_eval->tau_rel_l2_pct = (float)(100.0 * sqrt(tau_se / (tau_r2 + 1e-12)));
        double dcd = (double)cd - (double)surf->cd_gt;
        double dcl = (double)cl - (double)surf->cl_gt;
        double cm_gt = 0.5 * ((double)surf->clf_gt - (double)surf->clr_gt);
        double dcm = (double)cm - cm_gt;
        out_eval->force_mse  = (float)((dcd * dcd + dcl * dcl + dcm * dcm) / 3.0);
        out_eval->total_loss = out_eval->cp_mse + 0.25f * out_eval->tau_mse + 2.0f * out_eval->force_mse;
        out_eval->total_loss_f64 = (double)out_eval->total_loss;
    }
    return AC_OK;
}

ac_status_t ac_gt_zero_grad(ac_geotransolver_t *m) {
    if (!m) return AC_ERR_INVALID;
    return ac_gpu_zero(m->d_grads, m->n_params);
}

ac_status_t ac_gt_forward_backward(
    ac_geotransolver_t *m,
    const ac_surface_t *surf,
    float loss_scale,
    float lambda_cp,
    float lambda_tau,
    float lambda_force,
    int flip_y,
    ac_gt_eval_out_t *out_eval
) {
    if (!m || !surf || surf->n_points != m->arch.n_points) return AC_ERR_INVALID;
    upload_surface_to_gpu(m, surf, 1, flip_y);

    float h_f[6] = {0};
    ac_status_t st = gt_run_forward_internal(m, surf, h_f);
    if (st != AC_OK) return st;

    float dcd = h_f[0] - surf->cd_gt;
    float dcl = h_f[1] - surf->cl_gt;
    float cm_gt = 0.5f * (surf->clf_gt - surf->clr_gt);
    float dcm = h_f[5] - cm_gt;

    /* Inverse-variance F1 Drag/Lift/Pitch force-loss parity (matches ac_gt_forward exactly for gradcheck!) */
    float force_mse = (6.0f * dcd * dcd + 0.6f * dcl * dcl + 1.5f * dcm * dcm) / 8.1f;
    float dL_dCd = loss_scale * lambda_force * (12.0f / 8.1f) * dcd;
    float dL_dCl = loss_scale * lambda_force * (1.2f  / 8.1f) * dcl;
    float dL_dCm = loss_scale * lambda_force * (3.0f  / 8.1f) * dcm;

    cudaMemset(m->d_metrics, 0, 6 * sizeof(double));
    ac_k_loss_and_force_bwd(
        m->arch.n_points, m->d_Y_surf,
        m->d_cp_gt, m->d_tx_gt, m->d_ty_gt, m->d_tz_gt,
        m->d_px, m->d_pz, m->d_nx, m->d_ny, m->d_nz, m->d_area,
        surf->a_ref, surf->l_ref, surf->cor[0], surf->cor[2],
        loss_scale * lambda_cp, loss_scale * lambda_tau,
        dL_dCd, dL_dCl, dL_dCm,
        m->d_dY_surf, NULL, NULL, m->d_metrics
    );

    float h_cal_grad[3] = { dL_dCd, dL_dCl, dL_dCm };
    st = gt_run_backward_internal(m, h_cal_grad, 1, 0);
    if (st != AC_OK) return st;

    if (out_eval) {
        double met[6] = {0};
        cudaMemcpy(met, m->d_metrics, 6 * sizeof(double), cudaMemcpyDeviceToHost);
        double invN = 1.0 / (double)m->arch.n_points;
        memset(out_eval, 0, sizeof(*out_eval));
        out_eval->cp_mse  = (float)(met[0] * invN);
        out_eval->tau_mse = (float)(met[2] * invN / 3.0);
        out_eval->force_mse = force_mse;
        out_eval->total_loss_f64 = (double)lambda_cp * (met[4] * invN)
                                 + (double)lambda_tau * (met[2] * invN / 3.0)
                                 + (double)lambda_force * (double)force_mse;
        out_eval->total_loss = (float)out_eval->total_loss_f64;
        out_eval->cp_rel_l2_pct  = (float)(100.0 * sqrt(met[0] / (met[1] + 1e-12)));
        out_eval->tau_rel_l2_pct = (float)(100.0 * sqrt(met[2] / (met[3] + 1e-12)));
        out_eval->pred_forces.cd  = h_f[0];
        out_eval->pred_forces.cl  = h_f[1];
        out_eval->pred_forces.clf = h_f[2];
        out_eval->pred_forces.clr = h_f[3];
        out_eval->pred_forces.cs  = h_f[4];
        out_eval->pred_forces.cm  = h_f[5];
        out_eval->pred_forces.balance_front_pct =
            (fabsf(h_f[1]) > 1e-4f) ? (100.0f * h_f[2] / h_f[1]) : 50.0f;
    }

    return AC_OK;
}

ac_status_t ac_gt_adamw_step(
    ac_geotransolver_t *m,
    float lr,
    float weight_decay,
    float grad_clip
) {
    if (!m) return AC_ERR_INVALID;
    m->step_count++;

    float clip_scale = 1.0f;
    if (grad_clip > 0.0f) {
        ac_gpu_zero(m->d_norm_sq, 1);
        ac_k_grad_norm_sq(m->d_grads, m->d_norm_sq, (int)m->n_params);
        float h_nsq = 0.0f;
        ac_gpu_d2h(&h_nsq, m->d_norm_sq, 1);
        float norm = sqrtf(h_nsq);
        if (norm > grad_clip) clip_scale = grad_clip / (norm + 1e-8f);
    }

    const float b1 = 0.9f, b2 = 0.999f;
    float bc1 = 1.0f - powf(b1, (float)m->step_count);
    float bc2 = 1.0f - powf(b2, (float)m->step_count);
    ac_k_adamw_update(
        m->d_params, m->d_grads, m->d_adam_m, m->d_adam_v,
        (int)m->n_params, lr, weight_decay, clip_scale, b1, b2, bc1, bc2
    );
    return AC_OK;
}

ac_status_t ac_gt_swa_reset(ac_geotransolver_t *m) {
    if (!m) return AC_ERR_INVALID;
    m->swa_count = 0;
    return ac_gpu_zero(m->d_swa_params, m->n_params);
}

ac_status_t ac_gt_swa_accum(ac_geotransolver_t *m) {
    if (!m) return AC_ERR_INVALID;
    ac_k_swa_accum(m->d_swa_params, m->d_params, (int)m->n_params);
    m->swa_count++;
    return AC_OK;
}

ac_status_t ac_gt_swa_apply(ac_geotransolver_t *m) {
    if (!m || m->swa_count <= 0) return AC_ERR_INVALID;
    ac_k_swa_apply(m->d_params, m->d_swa_params, 1.0f / (float)m->swa_count, (int)m->n_params);
    return AC_OK;
}

ac_status_t ac_gt_compute_coord_gradients(
    ac_geotransolver_t *m,
    const ac_surface_t *surf,
    float w_cd,
    float w_cl,
    float w_clf,
    float *out_dpx,
    float *out_dpy,
    float *out_dpz,
    ac_aero_forces_t *out_pred_forces
) {
    if (!m || !surf || !out_dpx || !out_dpy || !out_dpz) return AC_ERR_INVALID;
    if (surf->n_points != m->arch.n_points) return AC_ERR_INVALID;

    upload_surface_to_gpu(m, surf, 0, 0);

    float h_f[6] = {0};
    ac_status_t st = gt_run_forward_internal(m, surf, h_f);
    if (st != AC_OK) return st;

    if (out_pred_forces) {
        out_pred_forces->cd  = h_f[0];
        out_pred_forces->cl  = h_f[1];
        out_pred_forces->clf = h_f[2];
        out_pred_forces->clr = h_f[3];
        out_pred_forces->cs  = h_f[4];
        out_pred_forces->cm  = h_f[5];
        out_pred_forces->balance_front_pct =
            (fabsf(h_f[1]) > 1e-4f) ? (100.0f * h_f[2] / h_f[1]) : 50.0f;
    }

    /* Scalar objective J = w_cd * Cd + w_cl * Cl + w_clf * Clf
     * Since Clf = 0.5*Cl + Cm -> dJ/dCl = w_cl + 0.5*w_clf, dJ/dCm = w_clf */
    float dJ_dCd = w_cd;
    float dJ_dCl = w_cl + 0.5f * w_clf;
    float dJ_dCm = w_clf;

    int N = m->arch.n_points;
    ac_gpu_zero(m->d_dpx, (size_t)N);
    ac_gpu_zero(m->d_dpy, (size_t)N);
    ac_gpu_zero(m->d_dpz, (size_t)N);

    ac_k_loss_and_force_bwd(
        N, m->d_Y_surf,
        NULL, NULL, NULL, NULL,
        m->d_px, m->d_pz, m->d_nx, m->d_ny, m->d_nz, m->d_area,
        surf->a_ref, surf->l_ref, surf->cor[0], surf->cor[2],
        0.0f, 0.0f, dJ_dCd, dJ_dCl, dJ_dCm,
        m->d_dY_surf, m->d_dpx, m->d_dpz, NULL
    );

    st = gt_run_backward_internal(m, NULL, 0, 1);
    if (st != AC_OK) return st;

    ac_gpu_d2h(out_dpx, m->d_dpx, (size_t)N);
    ac_gpu_d2h(out_dpy, m->d_dpy, (size_t)N);
    ac_gpu_d2h(out_dpz, m->d_dpz, (size_t)N);
    return AC_OK;
}

typedef struct {
    uint32_t     magic;
    uint32_t     version;
    ac_gt_arch_t arch;
    uint64_t     step_count;
    uint64_t     n_params;
} gt_ckpt_hdr_t;

ac_status_t ac_gt_save_checkpoint(const ac_geotransolver_t *m, const char *path) {
    if (!m || !path) return AC_ERR_INVALID;
    FILE *fp = fopen(path, "wb");
    if (!fp) return AC_ERR_IO;

    gt_ckpt_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic      = AC_CKPT_MAGIC;
    hdr.version    = AC_CKPT_VERSION;
    hdr.arch       = m->arch;
    hdr.step_count = m->step_count;
    hdr.n_params   = (uint64_t)m->n_params;

    float *h_p = (float *)malloc(m->n_params * sizeof(float));
    if (!h_p) {
        fclose(fp);
        return AC_ERR_ALLOC;
    }
    ac_gpu_d2h(h_p, m->d_params, m->n_params);

    int ok = (fwrite(&hdr, sizeof(hdr), 1, fp) == 1) &&
             (fwrite(h_p, sizeof(float), m->n_params, fp) == m->n_params);
    free(h_p);
    fclose(fp);
    return ok ? AC_OK : AC_ERR_IO;
}

ac_status_t ac_gt_load_checkpoint(ac_geotransolver_t *m, const char *path) {
    if (!m || !path) return AC_ERR_INVALID;
    FILE *fp = fopen(path, "rb");
    if (!fp) return AC_ERR_IO;

    gt_ckpt_hdr_t hdr;
    if (fread(&hdr, sizeof(hdr), 1, fp) != 1 ||
        hdr.magic != AC_CKPT_MAGIC ||
        hdr.version != AC_CKPT_VERSION ||
        hdr.n_params != (uint64_t)m->n_params) {
        fclose(fp);
        return AC_ERR_PARSE;
    }

    float *h_p = (float *)malloc(m->n_params * sizeof(float));
    if (!h_p) {
        fclose(fp);
        return AC_ERR_ALLOC;
    }
    size_t rd = fread(h_p, sizeof(float), m->n_params, fp);
    fclose(fp);
    if (rd != m->n_params) {
        free(h_p);
        return AC_ERR_IO;
    }

    m->step_count = hdr.step_count;
    ac_gpu_h2d(m->d_params, h_p, m->n_params);
    free(h_p);
    return AC_OK;
}

ac_status_t ac_gt_debug_get_param(const ac_geotransolver_t *m, size_t idx, float *val, float *grad) {
    if (!m || idx >= m->n_params) return AC_ERR_INVALID;
    if (val)  ac_gpu_d2h(val,  m->d_params + idx, 1);
    if (grad) ac_gpu_d2h(grad, m->d_grads  + idx, 1);
    return AC_OK;
}

ac_status_t ac_gt_debug_set_param(ac_geotransolver_t *m, size_t idx, float val) {
    if (!m || idx >= m->n_params) return AC_ERR_INVALID;
    return ac_gpu_h2d(m->d_params + idx, &val, 1);
}

} /* extern "C" */
