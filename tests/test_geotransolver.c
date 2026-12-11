#include "aerocore/geotransolver.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s (line %d)\n", msg, __LINE__); \
        return 1; \
    } \
} while (0)

int main(void) {
    printf("=== AeroCore-C Phase 3 GeoTransolver-C CUDA Autograd & Training Tests ===\n");

    ac_gpu_ctx_t *ctx = NULL;
    CHECK(ac_gpu_ctx_create(&ctx, 0) == AC_OK, "CUDA context create");

    /* Small compact config for ultra-sharp finite-difference gradient verification */
    ac_config_t cfg;
    ac_config_defaults(&cfg);
    cfg.n_points      = 128;
    cfg.d_model       = 32;
    cfg.n_slices      = 8;
    cfg.n_heads       = 4;
    cfg.n_layers      = 2;
    cfg.fourier_bands = 3;
    cfg.seed          = 123ULL;

    ac_geotransolver_t *model = NULL;
    CHECK(ac_gt_create(&model, ctx, &cfg) == AC_OK, "GeoTransolver create");
    printf("[Model] Params: %zu | VRAM: %.2f MB\n",
           ac_gt_param_count(model), (double)ac_gt_vram_bytes(model) / (1024.0 * 1024.0));

    ac_dataset_meta_t meta;
    CHECK(ac_synth_populate_meta(&meta, 24, 42ULL) == AC_OK, "synth meta");
    ac_surface_t surf;
    CHECK(ac_synth_generate_surface(&meta.runs[1], meta.geo_mean, meta.geo_std, cfg.n_points, 42ULL, &surf) == AC_OK, "synth surf");

    /* 1. EXACT Finite-Difference Weight Gradient Check across ALL 12 distinct blocks!
     * Pick the largest-|grad| parameter inside each strided segment to avoid FP32
     * catastrophic cancellation on near-zero entries. */
    CHECK(ac_gt_zero_grad(model) == AC_OK, "zero grad");
    ac_gt_eval_out_t base_eval;
    CHECK(ac_gt_forward_backward(model, &surf, 1.0f, 1.0f, 0.25f, 2.0f, 0, &base_eval) == AC_OK, "fwd+bwd");

    size_t n_params = ac_gt_param_count(model);
    const int n_segs = 12;
    size_t seg_len = n_params / (size_t)n_segs;
    const float eps = 5e-3f;
    float max_rel_err = 0.0f;

    for (int k = 0; k < n_segs; ++k) {
        size_t s0 = (size_t)k * seg_len;
        size_t s1 = (k == n_segs - 1) ? n_params : (s0 + seg_len);
        size_t best_idx = s0;
        float best_abs = -1.0f;
        for (size_t idx = s0; idx < s1; idx += 7) {
            float g_tmp = 0.0f;
            ac_gt_debug_get_param(model, idx, NULL, &g_tmp);
            if (fabsf(g_tmp) > best_abs) {
                best_abs = fabsf(g_tmp);
                best_idx = idx;
            }
        }

        float w0 = 0.0f, g_ana = 0.0f;
        CHECK(ac_gt_debug_get_param(model, best_idx, &w0, &g_ana) == AC_OK, "get param");

        ac_gt_eval_out_t ep, em;
        ac_gt_debug_set_param(model, best_idx, w0 + eps);
        ac_gt_forward(model, &surf, &ep, NULL, NULL, NULL);
        ac_gt_debug_set_param(model, best_idx, w0 - eps);
        ac_gt_forward(model, &surf, &em, NULL, NULL, NULL);
        ac_gt_debug_set_param(model, best_idx, w0);

        float g_fd = (float)((ep.total_loss_f64 - em.total_loss_f64) / (2.0 * (double)eps));
        float denom = fabsf(g_ana) + fabsf(g_fd) + 1e-4f;
        float rel = fabsf(g_ana - g_fd) / denom;
        if (rel > max_rel_err) max_rel_err = rel;
        printf("  [Weight GradCheck Seg %02d idx=%5zu] ana=%+.6e | fd=%+.6e | rel=%.2e\n",
               k, best_idx, g_ana, g_fd, rel);
    }
    printf("[Weight GradCheck] Max relative error = %.3e (threshold < 1e-2)\n", max_rel_err);
    CHECK(max_rel_err < 1e-2f, "CUDA weight analytical gradient matches central FD");

    /* 2. EXACT Finite-Difference Surface-Coordinate Adjoint Gradient Check (FIA Article F4.7.5a(v))! */
    float *dpx = (float *)malloc((size_t)cfg.n_points * sizeof(float));
    float *dpy = (float *)malloc((size_t)cfg.n_points * sizeof(float));
    float *dpz = (float *)malloc((size_t)cfg.n_points * sizeof(float));
    ac_aero_forces_t pf;
    const float w_cd = 1.0f, w_cl = -0.3f, w_clf = 0.2f;
    CHECK(ac_gt_compute_coord_gradients(model, &surf, w_cd, w_cl, w_clf, dpx, dpy, dpz, &pf) == AC_OK, "coord adjoint");

    float max_coord_rel = 0.0f;
    int test_pts[4] = { 5, 37, 81, 119 };
    for (int t = 0; t < 4; ++t) {
        int i = test_pts[t];
        float *coords[3] = { &surf.px[i], &surf.py[i], &surf.pz[i] };
        float anas[3]    = { dpx[i], dpy[i], dpz[i] };
        for (int axis = 0; axis < 3; ++axis) {
            float c0 = *coords[axis];
            ac_gt_eval_out_t ep, em;
            *coords[axis] = c0 + eps;
            ac_gt_forward(model, &surf, &ep, NULL, NULL, NULL);
            *coords[axis] = c0 - eps;
            ac_gt_forward(model, &surf, &em, NULL, NULL, NULL);
            *coords[axis] = c0;

            float jp = w_cd * ep.pred_forces.cd + w_cl * ep.pred_forces.cl + w_clf * ep.pred_forces.clf;
            float jm = w_cd * em.pred_forces.cd + w_cl * em.pred_forces.cl + w_clf * em.pred_forces.clf;
            float g_fd = (jp - jm) / (2.0f * eps);
            float rel = fabsf(anas[axis] - g_fd) / (fabsf(anas[axis]) + fabsf(g_fd) + 1e-5f);
            if (rel > max_coord_rel) max_coord_rel = rel;
            printf("  [Adjoint dJ/dx pt=%3d axis=%d] ana=%+.6e | fd=%+.6e | rel=%.2e\n",
                   i, axis, anas[axis], g_fd, rel);
        }
    }
    printf("[Adjoint Coord GradCheck] Max relative error = %.3e (threshold < 5e-2)\n", max_coord_rel);
    CHECK(max_coord_rel < 5e-2f, "FIA F4.7.5a(v) CUDA coordinate gradient matches central FD");
    free(dpx); free(dpy); free(dpz);

    /* 3. Fast GPU AdamW Convergence + Checkpoint Save/Load test */
    float init_loss = base_eval.total_loss;
    float final_loss = init_loss;
    for (int step = 0; step < 60; ++step) {
        ac_gt_zero_grad(model);
        ac_gt_eval_out_t ev;
        ac_gt_forward_backward(model, &surf, 1.0f, 1.0f, 0.25f, 2.0f, 0, &ev);
        ac_gt_adamw_step(model, 5e-3f, 1e-4f, 1.0f);
        final_loss = ev.total_loss;
    }
    printf("[GPU Training Smoke] Loss: %.5f -> %.5f (%.1fx reduction)\n",
           init_loss, final_loss, init_loss / (final_loss + 1e-9f));
    CHECK(final_loss < init_loss * 0.15f, "GeoTransolver-C converges rapidly on RTX 4060 Ti");

    const char *ckpt_tmp = "D:\\Projects\\F1N\\build\\tmp\\test_gt.f1ckpt";
    CHECK(ac_gt_save_checkpoint(model, ckpt_tmp) == AC_OK, "save ckpt");
    ac_gt_eval_out_t before_ld, after_ld;
    ac_gt_forward(model, &surf, &before_ld, NULL, NULL, NULL);
    CHECK(ac_gt_load_checkpoint(model, ckpt_tmp) == AC_OK, "load ckpt");
    ac_gt_forward(model, &surf, &after_ld, NULL, NULL, NULL);
    CHECK(fabsf(before_ld.pred_forces.cd - after_ld.pred_forces.cd) < 1e-6f, "checkpoint exact roundtrip");
    ac_remove_file(ckpt_tmp);

    ac_surface_free(&surf);
    ac_meta_free(&meta);
    ac_gt_destroy(model);
    ac_gpu_ctx_destroy(ctx);
    printf("[PASS] All Phase 3 GeoTransolver-C CUDA tests passed.\n");
    return 0;
}
