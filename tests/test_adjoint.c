#include "aerocore/adjoint.h"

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
    printf("=== AeroCore-C Phase 5 FIA F4.7.5a(v) Adjoint Morph Tests ===\n");

    ac_gpu_ctx_t *ctx = NULL;
    CHECK(ac_gpu_ctx_create(&ctx, 0) == AC_OK, "CUDA ctx");

    ac_config_t cfg;
    ac_config_defaults(&cfg);
    cfg.n_points = 256;
    cfg.d_model = 32;
    cfg.n_slices = 16;
    cfg.n_heads = 4;
    cfg.n_layers = 2;
    cfg.fourier_bands = 4;
    cfg.morph_step_mm = 2.0f;
    cfg.morph_max_mm  = 5.0f;
    cfg.smooth_iters  = 1;

    ac_geotransolver_t *model = NULL;
    CHECK(ac_gt_create(&model, ctx, &cfg) == AC_OK, "model create");

    ac_dataset_meta_t meta;
    CHECK(ac_synth_populate_meta(&meta, 24, 42ULL) == AC_OK, "synth meta");
    ac_surface_t surf;
    CHECK(ac_synth_generate_surface(&meta.runs[1], meta.geo_mean, meta.geo_std, cfg.n_points, 42ULL, &surf) == AC_OK, "synth surf");

    /* Quick 20-step warmup so network has physically meaningful pressure response */
    for (int i = 0; i < 20; ++i) {
        ac_gt_zero_grad(model);
        ac_gt_forward_backward(model, &surf, 1.0f, 1.0f, 0.25f, 2.0f, 0, NULL);
        ac_gt_adamw_step(model, 3e-3f, 1e-4f, 1.0f);
    }

    ac_adjoint_result_t res;
    CHECK(ac_adjoint_run_single_radg(model, &surf, &cfg, &res) == AC_OK, "adjoint single-RADG morph");
    ac_adjoint_print_summary(&res);

    CHECK(res.extra_radgs_consumed == 0, "FIA Article F4.7.5a(v) zero extra RADG");
    CHECK(res.max_outward_mm <= cfg.morph_max_mm + 1e-4f, "outward displacement bounded");
    CHECK(res.max_inward_mm  <= cfg.morph_max_mm + 1e-4f, "inward displacement bounded");
    CHECK(res.actual_dJ < 0.0f, "single-step adjoint morph strictly reduces drag objective J");
    CHECK(res.first_order_pred_dJ < 0.0f, "Taylor first-order descent direction negative");

    ac_adjoint_free(&res);
    ac_surface_free(&surf);
    ac_meta_free(&meta);
    ac_gt_destroy(model);
    ac_gpu_ctx_destroy(ctx);
    printf("[PASS] All Phase 5 FIA F4.7.5a(v) adjoint morph tests passed.\n");
    return 0;
}
