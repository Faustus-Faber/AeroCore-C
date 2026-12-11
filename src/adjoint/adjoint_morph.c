#include "aerocore/adjoint.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void objective_weights(const char *obj, float *w_cd, float *w_cl, float *w_clf) {
    if (obj && strcmp(obj, "downforce_max") == 0) {
        *w_cd = 0.0f; *w_cl = 1.0f; *w_clf = 0.0f; /* Minimize +Cl => maximize downforce (-Cl) */
    } else if (obj && strcmp(obj, "ld_opt") == 0) {
        *w_cd = 1.0f; *w_cl = 0.35f; *w_clf = 0.0f; /* Minimize Cd + 0.35*Cl */
    } else {
        *w_cd = 1.0f; *w_cl = 0.0f; *w_clf = 0.0f; /* Default: minimize drag Cd */
    }
}

/* Spatial Gaussian Sobolev-style sensitivity smoothing with Y-symmetry preservation */
static void smooth_normal_sensitivity(
    const ac_surface_t *s,
    const float *raw,
    float *smoothed,
    int iters,
    float radius_m
) {
    int N = s->n_points;
    float *buf_a = (float *)malloc((size_t)N * sizeof(float));
    float *buf_b = (float *)malloc((size_t)N * sizeof(float));
    if (!buf_a || !buf_b) {
        memcpy(smoothed, raw, (size_t)N * sizeof(float));
        free(buf_a); free(buf_b);
        return;
    }
    memcpy(buf_a, raw, (size_t)N * sizeof(float));

    float inv_2sig2 = 1.0f / (2.0f * radius_m * radius_m);
    float cut2 = (2.5f * radius_m) * (2.5f * radius_m);

    for (int it = 0; it < iters; ++it) {
        for (int i = 0; i < N; ++i) {
            float xi = s->px[i], yi = fabsf(s->py[i]), zi = s->pz[i];
            double wsum = 0.0, vsum = 0.0;
            for (int j = 0; j < N; ++j) {
                float dx = s->px[j] - xi;
                if (fabsf(dx) > 2.5f * radius_m) continue;
                float dy = fabsf(s->py[j]) - yi; /* Symmetric across y=0 centerline! */
                float dz = s->pz[j] - zi;
                float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > cut2) continue;
                double w = exp(-(double)(d2 * inv_2sig2)) * (double)s->area[j];
                wsum += w;
                vsum += w * (double)buf_a[j];
            }
            buf_b[i] = (wsum > 1e-12) ? (float)(vsum / wsum) : buf_a[i];
        }
        memcpy(buf_a, buf_b, (size_t)N * sizeof(float));
    }

    memcpy(smoothed, buf_a, (size_t)N * sizeof(float));
    free(buf_a);
    free(buf_b);
}

static ac_status_t copy_surface(const ac_surface_t *src, ac_surface_t *dst) {
    ac_status_t st = ac_surface_alloc(dst, src->n_points);
    if (st != AC_OK) return st;
    dst->run_id = src->run_id;
    dst->source = src->source;
    dst->l_ref  = src->l_ref;
    dst->a_ref  = src->a_ref;
    memcpy(dst->cor, src->cor, sizeof(dst->cor));
    dst->q_inf = src->q_inf;
    dst->total_area = src->total_area;
    dst->cd_gt  = src->cd_gt;
    dst->cl_gt  = src->cl_gt;
    dst->clf_gt = src->clf_gt;
    dst->clr_gt = src->clr_gt;
    dst->cs_gt  = src->cs_gt;
    dst->cd_integrated_raw = src->cd_integrated_raw;
    dst->cl_integrated_raw = src->cl_integrated_raw;
    memcpy(dst->geo_params, src->geo_params, sizeof(dst->geo_params));

    size_t sz = (size_t)src->n_points * sizeof(float);
    memcpy(dst->px,   src->px,   sz); memcpy(dst->py,   src->py,   sz); memcpy(dst->pz,   src->pz,   sz);
    memcpy(dst->nx,   src->nx,   sz); memcpy(dst->ny,   src->ny,   sz); memcpy(dst->nz,   src->nz,   sz);
    memcpy(dst->area, src->area, sz); memcpy(dst->curv, src->curv, sz); memcpy(dst->cp,   src->cp,   sz);
    memcpy(dst->taux, src->taux, sz); memcpy(dst->tauy, src->tauy, sz); memcpy(dst->tauz, src->tauz, sz);
    return AC_OK;
}

ac_status_t ac_adjoint_run_single_radg(
    ac_geotransolver_t *model,
    const ac_surface_t *baseline,
    const ac_config_t *cfg,
    ac_adjoint_result_t *out
) {
    if (!model || !baseline || !cfg || !out) return AC_ERR_INVALID;
    memset(out, 0, sizeof(*out));

    int N = baseline->n_points;
    out->run_id = baseline->run_id;
    out->n_points = N;
    out->extra_radgs_consumed = 0; /* Exempt under FIA 2028+ Article F4.7.5a(v) */
    strncpy(out->objective, cfg->objective, sizeof(out->objective) - 1);

    out->dpx                = (float *)calloc((size_t)N, sizeof(float));
    out->dpy                = (float *)calloc((size_t)N, sizeof(float));
    out->dpz                = (float *)calloc((size_t)N, sizeof(float));
    out->sens_normal_raw    = (float *)calloc((size_t)N, sizeof(float));
    out->sens_normal_smooth = (float *)calloc((size_t)N, sizeof(float));
    out->disp_normal_mm     = (float *)calloc((size_t)N, sizeof(float));
    out->cp_baseline        = (float *)calloc((size_t)N, sizeof(float));
    out->cp_morphed         = (float *)calloc((size_t)N, sizeof(float));
    if (!out->dpx || !out->dpy || !out->dpz || !out->sens_normal_raw ||
        !out->sens_normal_smooth || !out->disp_normal_mm || !out->cp_baseline || !out->cp_morphed) {
        ac_adjoint_free(out);
        return AC_ERR_ALLOC;
    }

    /* 1. Capture baseline surface Cp prediction */
    ac_gt_eval_out_t base_ev;
    ac_status_t st = ac_gt_forward(model, baseline, &base_ev, out->cp_baseline, NULL, NULL);
    if (st != AC_OK) { ac_adjoint_free(out); return st; }

    /* 2. Exact GPU CUDA Adjoint Backpropagation: dJ/d(px, py, pz) on single baseline RADG */
    float w_cd = 1.0f, w_cl = 0.0f, w_clf = 0.0f;
    objective_weights(cfg->objective, &w_cd, &w_cl, &w_clf);

    st = ac_gt_compute_coord_gradients(
        model, baseline, w_cd, w_cl, w_clf,
        out->dpx, out->dpy, out->dpz, &out->baseline_forces
    );
    if (st != AC_OK) { ac_adjoint_free(out); return st; }

    /* 3. Project onto local outward normal + find ground-plane safety freeze threshold */
    float z_min = baseline->pz[0];
    for (int i = 0; i < N; ++i) {
        if (baseline->pz[i] < z_min) z_min = baseline->pz[i];
        out->sens_normal_raw[i] =
            out->dpx[i] * baseline->nx[i] +
            out->dpy[i] * baseline->ny[i] +
            out->dpz[i] * baseline->nz[i];
    }

    /* 4. Smooth surface sensitivity (Sobolev/Gaussian filter, symmetric across y=0) */
    if (cfg->smooth_iters > 0) {
        smooth_normal_sensitivity(baseline, out->sens_normal_raw, out->sens_normal_smooth, cfg->smooth_iters, 0.22f);
    } else {
        memcpy(out->sens_normal_smooth, out->sens_normal_raw, (size_t)N * sizeof(float));
    }

    /* Mask ground-contact zone so legal ground clearance is never violated */
    float max_abs_s = 1e-12f;
    for (int i = 0; i < N; ++i) {
        if (baseline->pz[i] < z_min + 0.03f) {
            out->sens_normal_smooth[i] = 0.0f;
        }
        float a = fabsf(out->sens_normal_smooth[i]);
        if (a > max_abs_s) max_abs_s = a;
    }

    /* 5. Build constrained morphed geometry: dx = -step * (s_smooth / max|s|) * n */
    st = copy_surface(baseline, &out->morphed_surf);
    if (st != AC_OK) { ac_adjoint_free(out); return st; }

    float step_m = cfg->morph_step_mm * 1e-3f;
    float max_m  = cfg->morph_max_mm * 1e-3f;
    double sum_disp2 = 0.0;
    double vol_delta_m3 = 0.0;
    double lin_dJ = 0.0;

    for (int i = 0; i < N; ++i) {
        float dn = -step_m * (out->sens_normal_smooth[i] / max_abs_s);
        if (dn >  max_m) dn =  max_m;
        if (dn < -max_m) dn = -max_m;

        float dx = dn * baseline->nx[i];
        float dy = dn * baseline->ny[i];
        float dz = dn * baseline->nz[i];

        out->morphed_surf.px[i] += dx;
        out->morphed_surf.py[i] += dy;
        out->morphed_surf.pz[i] += dz;

        float dn_mm = dn * 1000.0f;
        out->disp_normal_mm[i] = dn_mm;
        if (dn_mm >  0.05f) out->n_added_patches++;
        if (dn_mm < -0.05f) out->n_removed_patches++;
        if (dn_mm > out->max_outward_mm) out->max_outward_mm = dn_mm;
        if (-dn_mm > out->max_inward_mm) out->max_inward_mm = -dn_mm;
        sum_disp2 += (double)dn_mm * dn_mm;
        vol_delta_m3 += (double)dn * (double)baseline->area[i];
        lin_dJ += (double)out->dpx[i] * dx + (double)out->dpy[i] * dy + (double)out->dpz[i] * dz;
    }

    out->rms_disp_mm = (float)sqrt(sum_disp2 / (double)N);
    out->net_volume_delta_liters = (float)(vol_delta_m3 * 1000.0);
    out->first_order_pred_dJ = (float)lin_dJ;

    /* 6. Evaluate morphed geometry on GeoTransolver-C and verify directional objective gain */
    ac_gt_eval_out_t morph_ev;
    st = ac_gt_forward(model, &out->morphed_surf, &morph_ev, out->cp_morphed, NULL, NULL);
    if (st != AC_OK) { ac_adjoint_free(out); return st; }

    out->morphed_forces = morph_ev.pred_forces;
    out->delta_cd_counts = (out->morphed_forces.cd - out->baseline_forces.cd) * (float)AC_DRAG_COUNT_SCALE;
    out->delta_cl_points = (out->morphed_forces.cl - out->baseline_forces.cl) * (float)AC_DOWNFORCE_POINT_SCALE;
    out->delta_balance_pct = out->morphed_forces.balance_front_pct - out->baseline_forces.balance_front_pct;

    float j_base  = w_cd * out->baseline_forces.cd + w_cl * out->baseline_forces.cl + w_clf * out->baseline_forces.clf;
    float j_morph = w_cd * out->morphed_forces.cd  + w_cl * out->morphed_forces.cl  + w_clf * out->morphed_forces.clf;
    out->actual_dJ = j_morph - j_base;

    return AC_OK;
}

void ac_adjoint_free(ac_adjoint_result_t *res) {
    if (!res) return;
    free(res->dpx); free(res->dpy); free(res->dpz);
    free(res->sens_normal_raw);
    free(res->sens_normal_smooth);
    free(res->disp_normal_mm);
    free(res->cp_baseline);
    free(res->cp_morphed);
    ac_surface_free(&res->morphed_surf);
    memset(res, 0, sizeof(*res));
}

void ac_adjoint_print_summary(const ac_adjoint_result_t *r) {
    if (!r) return;
    printf("\n=== FIA Article F4.7.5a(v) Single-RADG Adjoint Morph Summary ===\n");
    printf("  Baseline Run : run_%d | Objective: %s | Extra RADGs Burned: %d (EXEMPT)\n",
           r->run_id, r->objective, r->extra_radgs_consumed);
    printf("  Forces Delta : dCd = %+.2f drag counts (%.4f -> %.4f) | dCl = %+.2f pts (%.4f -> %.4f)\n",
           r->delta_cd_counts, r->baseline_forces.cd, r->morphed_forces.cd,
           r->delta_cl_points, r->baseline_forces.cl, r->morphed_forces.cl);
    printf("  Taylor Check : Predicted dJ = %+.5f vs Actual dJ = %+.5f\n",
           r->first_order_pred_dJ, r->actual_dJ);
    printf("  Surface Diff : +%d added patches (max +%.2f mm) | -%d removed patches (max -%.2f mm) | RMS=%.2f mm | dVol=%+.2f L\n",
           r->n_added_patches, r->max_outward_mm, r->n_removed_patches, r->max_inward_mm,
           r->rms_disp_mm, r->net_volume_delta_liters);
}
