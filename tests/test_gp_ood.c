#include "aerocore/gp_ood.h"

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
    printf("=== AeroCore-C Phase 4 GPU Gaussian Process & OOD Tests ===\n");

    const int n_tr = 60, n_id = 30, n_ood = 30;
    const int d_nn = 8, d_geo = 4, D = d_nn + d_geo;

    ac_rng_t rng;
    ac_rng_seed(&rng, 777ULL);

    float *X_tr  = (float *)malloc((size_t)n_tr  * D * sizeof(float));
    float *y_tr  = (float *)malloc((size_t)n_tr  * sizeof(float));
    float *X_id  = (float *)malloc((size_t)n_id  * D * sizeof(float));
    float *y_id  = (float *)malloc((size_t)n_id  * sizeof(float));
    float *X_ood = (float *)malloc((size_t)n_ood * D * sizeof(float));

    for (int i = 0; i < n_tr; ++i) {
        float *row = X_tr + i * D;
        for (int d = 0; d < D; ++d) row[d] = ac_rng_normal_f32(&rng);
        y_tr[i] = 0.280f + 0.015f * row[0] - 0.012f * row[8] + 0.008f * row[1] * row[9];
    }
    for (int i = 0; i < n_id; ++i) {
        float *row = X_id + i * D;
        for (int d = 0; d < D; ++d) row[d] = ac_rng_normal_f32(&rng);
        y_id[i] = 0.280f + 0.015f * row[0] - 0.012f * row[8] + 0.008f * row[1] * row[9];
    }
    /* Far OOD distribution shifted by +3.5 sigma */
    for (int i = 0; i < n_ood; ++i) {
        float *row = X_ood + i * D;
        for (int d = 0; d < D; ++d) row[d] = ac_rng_normal_f32(&rng) + 3.5f;
    }

    ac_gp_model_t *gp = NULL;
    CHECK(ac_gp_create(&gp, d_nn, d_geo, 1.5f, 1.5f, 1.0f, 1e-4f) == AC_OK, "gp create");
    float best_lml = 0.0f;
    CHECK(ac_gp_fit(gp, X_tr, y_tr, n_tr, 24, &best_lml) == AC_OK, "cuSOLVER gp fit");
    printf("[cuSOLVER GP] Best Log Marginal Likelihood = %.3f\n", best_lml);

    ac_gp_pred_t *p_id  = (ac_gp_pred_t *)malloc((size_t)n_id * sizeof(ac_gp_pred_t));
    ac_gp_pred_t *p_ood = (ac_gp_pred_t *)malloc((size_t)n_ood * sizeof(ac_gp_pred_t));
    CHECK(ac_gp_predict(gp, X_id,  NULL, n_id,  2.0f, p_id)  == AC_OK, "gp predict ID");
    CHECK(ac_gp_predict(gp, X_ood, NULL, n_ood, 2.0f, p_ood) == AC_OK, "gp predict OOD");

    float id_mae = 0.0f, id_std = 0.0f, ood_std = 0.0f;
    float id_sc[30], ood_sc[30];
    for (int i = 0; i < n_id; ++i) {
        id_mae += fabsf(p_id[i].mean - y_id[i]);
        id_std += p_id[i].std;
        id_sc[i] = p_id[i].ood_score;
    }
    for (int i = 0; i < n_ood; ++i) {
        ood_std += p_ood[i].std;
        ood_sc[i] = p_ood[i].ood_score;
    }
    id_mae /= n_id; id_std /= n_id; ood_std /= n_ood;
    float auroc = ac_compute_auroc(id_sc, n_id, ood_sc, n_ood);
    printf("[GP OOD Check] ID MAE=%.2f cts | ID mean std=%.2f cts | OOD mean std=%.2f cts | OOD AUROC=%.4f\n",
           id_mae * 1000.0f, id_std * 1000.0f, ood_std * 1000.0f, auroc);

    CHECK(id_mae * 1000.0f < 10.0f, "GP ID accuracy < 10 drag counts");
    CHECK(ood_std > id_std * 1.25f, "GP uncertainty expands on OOD geometries");
    CHECK(auroc > 0.90f, "OOD detection AUROC > 0.90");

    /* Spearman check */
    float a[5] = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f };
    float b[5] = { 10.0f, 20.0f, 30.0f, 40.0f, 50.0f };
    CHECK(fabsf(ac_compute_spearman(a, b, 5) - 1.0f) < 1e-5f, "exact Spearman=1.0");

    free(X_tr); free(y_tr); free(X_id); free(y_id); free(X_ood);
    free(p_id); free(p_ood);
    ac_gp_destroy(gp);
    printf("[PASS] All Phase 4 GPU Gaussian Process & OOD tests passed.\n");
    return 0;
}
