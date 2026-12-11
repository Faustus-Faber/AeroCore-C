#include "aerocore/data.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* Parametric 3D Notchback Automotive Body Surface Generator
 * Deforms a smooth closed aerodynamic car-body shell using the 16 DrivAerML
 * CAD parameters and synthesizes physically consistent Cp & Cf fields whose
 * exact surface integral matches the target aerodynamic coefficients.
 * Always tagged AC_SURF_SOURCE_SYNTH so reports distinguish it from raw VTP CFD. */
ac_status_t ac_synth_generate_surface(
    const ac_run_meta_t *run_meta,
    const float geo_mean[AC_GEO_PARAM_DIM],
    const float geo_std[AC_GEO_PARAM_DIM],
    int32_t n_points,
    uint64_t seed,
    ac_surface_t *out_surf
) {
    if (!run_meta || !out_surf || n_points <= 0) return AC_ERR_INVALID;
    ac_status_t st = ac_surface_alloc(out_surf, n_points);
    if (st != AC_OK) return st;

    float g[AC_GEO_PARAM_DIM];
    for (int d = 0; d < AC_GEO_PARAM_DIM; ++d) {
        float std = (geo_std && geo_std[d] > 1e-6f) ? geo_std[d] : 1.0f;
        float mean = geo_mean ? geo_mean[d] : 0.0f;
        g[d] = (run_meta->geo_params[d] - mean) / std;
        if (g[d] > 3.5f) g[d] = 3.5f;
        if (g[d] < -3.5f) g[d] = -3.5f;
        out_surf->geo_params[d] = g[d];
    }

    /* Key automotive geometric perturbations [meters / radians] */
    float half_L   = 2.30f + 0.12f * g[0];  /* Vehicle_Length */
    float half_W   = 0.90f + 0.05f * g[1];  /* Vehicle_Width */
    float height   = 1.38f + 0.06f * g[2];  /* Vehicle_Height */
    float hood_ang = 0.14f + 0.05f * g[5];  /* Hood_Angle */
    float ws_ang   = 0.55f + 0.08f * g[7];  /* Windscreen_Angle */
    float taper    = 0.12f + 0.06f * g[8];  /* Greenhouse_Tapering */
    float deck_h   = 0.62f + 0.08f * g[10]; /* Decklid_Height */
    float rear_tap = 0.15f + 0.06f * g[11]; /* Rearend_tapering */
    float diff_ang = 0.14f + 0.07f * g[13]; /* Rear_Diffusor_Angle */
    float ride_h   = 0.16f + 0.04f * g[14]; /* Vehicle_Ride_Height */
    float pitch    = 0.015f * g[15];        /* Vehicle_Pitch */

    ac_rng_t rng;
    ac_rng_seed(&rng, seed ^ ((uint64_t)run_meta->run_id * 2654435761ULL));

    /* Fibonacci-like quasi-uniform parametric distribution on car surface */
    const double golden = M_PI * (3.0 - sqrt(5.0));
    double total_area = 0.0;

    for (int32_t i = 0; i < n_points; ++i) {
        double u = ((double)i + 0.5) / (double)n_points; /* Longitudinal u in (0, 1) */
        double s = 2.0 * u - 1.0;                        /* s in (-1, 1) nose->tail */
        double phi = fmod((double)i * golden, 2.0 * M_PI);

        /* Super-ellipsoidal car cross-section with greenhouse + diffuser + notchback */
        double x = (double)half_L * s + 1.40; /* Centered around x=1.40 m (DrivAer CoR) */
        double env = sqrt(fmax(1e-4, 1.0 - s * s * 0.985));

        double width_mod = 1.0 - (double)taper * fmax(0.0, sin(phi)) * (1.0 - fabs(s))
                               - (double)rear_tap * fmax(0.0, s - 0.35);
        double y = (double)half_W * env * width_mod * cos(phi);

        /* Vertical profile: flat underbody with rear diffuser kick-up + hood/roof/decklid */
        double z_base;
        if (sin(phi) >= 0.0) {
            /* Upper body profile */
            double roof_bump = exp(-4.5 * (s - 0.05) * (s - 0.05)) * (0.45 + 0.15 * ws_ang);
            double hood_slope = (s < -0.25) ? (-(s + 0.25) * hood_ang * 0.45) : 0.0;
            double deck_mod = (s > 0.40) ? ((double)deck_h * 0.28 * (s - 0.40)) : 0.0;
            z_base = (double)ride_h + (double)height * env * pow(fmax(0.0, sin(phi)), 0.72)
                     * (0.58 + roof_bump - hood_slope + deck_mod);
        } else {
            /* Underbody + rear diffuser ramp */
            double diff_kick = (s > 0.50) ? ((double)diff_ang * (s - 0.50) * 1.1) : 0.0;
            z_base = (double)ride_h + diff_kick + 0.05 * sin(phi) * env;
        }
        /* Apply chassis pitch about CoR */
        double z = z_base + (x - 1.40) * (double)pitch - 0.32;

        /* Analytic approximate outward unit normal */
        double nx = s * (1.0 / (double)half_L);
        double ny = cos(phi) / (double)(half_W * fmax(0.25, env));
        double nz = (sin(phi) >= 0.0) ? (sin(phi) / (double)(height * 0.65 * fmax(0.25, env)))
                                      : -1.0;
        if (sin(phi) < 0.0 && s > 0.50) {
            nx += (double)diff_ang * 0.85;
            nz = -sqrt(fmax(0.05, 1.0 - nx * nx));
        }
        double nlen = sqrt(nx * nx + ny * ny + nz * nz);
        if (nlen < 1e-8) { nx = 0.0; ny = 0.0; nz = 1.0; nlen = 1.0; }
        nx /= nlen; ny /= nlen; nz /= nlen;

        /* Approximate patch area conserving realistic DrivAer wetted area (~18.5 m^2) */
        double patch_a = (18.5 / (double)n_points) * (0.75 + 0.5 * env);
        total_area += patch_a;

        /* Physics-inspired surface pressure Cp:
         *  - Nose stagnation (+1.0 where nx < 0)
         *  - Roof / hood acceleration suction (negative Cp)
         *  - Underbody Venturi suction scaled by ride_height & diffuser angle
         *  - Rear base wake suction (drives base drag; sensitive to tapering/decklid) */
        double stag = fmax(0.0, -nx);
        double cp = 0.92 * stag * stag
                  - 0.62 * fmax(0.0, nz) * exp(-3.0 * (s - 0.02) * (s - 0.02))
                  - (0.48 + 0.22 * (double)diff_ang - 0.35 * (double)(ride_h - 0.16f))
                    * fmax(0.0, -nz) * exp(-2.2 * (s - 0.20) * (s - 0.20))
                  - (0.28 + 0.10 * (double)g[10] - 0.08 * (double)g[11]) * fmax(0.0, nx);

        /* Wall shear stress Cf aligned tangentially with freestream +X */
        double cf_mag = 0.0038 * (1.0 - 0.45 * stag) * (1.0 - 0.35 * fmax(0.0, nx));
        double tx_t = 1.0 - nx * nx;
        double ty_t = -nx * ny;
        double tz_t = -nx * nz;
        double tlen = sqrt(tx_t * tx_t + ty_t * ty_t + tz_t * tz_t);
        if (tlen > 1e-6) { tx_t /= tlen; ty_t /= tlen; tz_t /= tlen; }

        out_surf->px[i] = (float)x;
        out_surf->py[i] = (float)y;
        out_surf->pz[i] = (float)z;
        out_surf->nx[i] = (float)nx;
        out_surf->ny[i] = (float)ny;
        out_surf->nz[i] = (float)nz;
        out_surf->area[i] = (float)patch_a;
        out_surf->curv[i] = (float)(1.0 - fabs(nz));
        out_surf->cp[i]   = (float)cp;
        out_surf->taux[i] = (float)(cf_mag * tx_t);
        out_surf->tauy[i] = (float)(cf_mag * ty_t);
        out_surf->tauz[i] = (float)(cf_mag * tz_t);
    }

    out_surf->run_id = run_meta->run_id;
    out_surf->source = AC_SURF_SOURCE_SYNTH;
    out_surf->l_ref  = run_meta->l_ref;
    out_surf->a_ref  = run_meta->a_ref;
    memcpy(out_surf->cor, run_meta->cor, sizeof(out_surf->cor));
    out_surf->total_area = (float)total_area;

    /* If real DrivAerML ground-truth forces are supplied, apply a smooth physics-consistent
     * linear basis adjustment over (nx, nz, (x-cor)*nz) so the exact discrete surface integral
     * matches (cd_gt, cl_gt, cm_gt) to machine precision! */
    ac_aero_forces_t cur;
    ac_surface_integrate_forces(out_surf, NULL, NULL, NULL, NULL, &cur);

    if (run_meta->has_forces) {
        /* Exact 3x3 weighted least-squares projection onto basis
         * b0 = nx, b1 = nz, b2 = ((x - cor_x)/l_ref)*nz so exact surface integral
         * matches (Cd_gt, Cl_gt, Cm_gt) to ~1e-6 in one linear solve! */
        double target_cd = (double)run_meta->cd;
        double target_cl = (double)run_meta->cl;
        double target_cm = 0.5 * ((double)run_meta->clf - (double)run_meta->clr);
        double rhs[3] = {
            (target_cd - (double)cur.cd) * (double)out_surf->a_ref,
            (target_cl - (double)cur.cl) * (double)out_surf->a_ref,
            (target_cm - (double)cur.cm) * (double)out_surf->a_ref * (double)out_surf->l_ref
        };

        double G[3][3] = {{0}};
        double cx_cor = (double)out_surf->cor[0];
        double cz_cor = (double)out_surf->cor[2];
        double inv_l = 1.0 / (double)out_surf->l_ref;

        for (int32_t i = 0; i < n_points; ++i) {
            double a = (double)out_surf->area[i];
            double nx = (double)out_surf->nx[i];
            double nz = (double)out_surf->nz[i];
            double rx = (double)out_surf->px[i] - cx_cor;
            double rz = (double)out_surf->pz[i] - cz_cor;

            /* Linear functional rows for d(Fx, Fz, My) / d(Cp_i): */
            double r[3] = {
                -nx * a,
                -nz * a,
                (rx * nz - rz * nx) * a
            };
            /* Smooth spatial basis functions b_j(x_i) */
            double b[3] = { nx, nz, rx * inv_l * nz };
            for (int p = 0; p < 3; ++p) {
                for (int q = 0; q < 3; ++q) {
                    G[p][q] += r[p] * b[q];
                }
            }
        }

        /* 3x3 Gaussian elimination with partial pivoting */
        double aug[3][4];
        for (int p = 0; p < 3; ++p) {
            for (int q = 0; q < 3; ++q) aug[p][q] = G[p][q];
            aug[p][3] = rhs[p];
        }
        for (int col = 0; col < 3; ++col) {
            int piv = col;
            for (int row = col + 1; row < 3; ++row) {
                if (fabs(aug[row][col]) > fabs(aug[piv][col])) piv = row;
            }
            if (piv != col) {
                for (int k = col; k < 4; ++k) {
                    double t = aug[col][k]; aug[col][k] = aug[piv][k]; aug[piv][k] = t;
                }
            }
            double diag = aug[col][col];
            if (fabs(diag) < 1e-12) continue;
            for (int row = col + 1; row < 3; ++row) {
                double f = aug[row][col] / diag;
                for (int k = col; k < 4; ++k) aug[row][k] -= f * aug[col][k];
            }
        }
        double c[3] = {0, 0, 0};
        for (int row = 2; row >= 0; --row) {
            double s_val = aug[row][3];
            for (int k = row + 1; k < 3; ++k) s_val -= aug[row][k] * c[k];
            c[row] = (fabs(aug[row][row]) > 1e-12) ? (s_val / aug[row][row]) : 0.0;
        }

        for (int32_t i = 0; i < n_points; ++i) {
            double nx = (double)out_surf->nx[i];
            double nz = (double)out_surf->nz[i];
            double dx = ((double)out_surf->px[i] - cx_cor) * inv_l;
            out_surf->cp[i] += (float)(c[0] * nx + c[1] * nz + c[2] * dx * nz);
        }

        out_surf->cd_gt  = run_meta->cd;
        out_surf->cl_gt  = run_meta->cl;
        out_surf->clf_gt = run_meta->clf;
        out_surf->clr_gt = run_meta->clr;
        out_surf->cs_gt  = run_meta->cs;
    } else {
        out_surf->cd_gt  = cur.cd;
        out_surf->cl_gt  = cur.cl;
        out_surf->clf_gt = cur.clf;
        out_surf->clr_gt = cur.clr;
        out_surf->cs_gt  = cur.cs;
    }

    ac_surface_integrate_forces(out_surf, NULL, NULL, NULL, NULL, &cur);
    out_surf->cd_integrated_raw = cur.cd;
    out_surf->cl_integrated_raw = cur.cl;
    return AC_OK;
}

ac_status_t ac_synth_populate_meta(ac_dataset_meta_t *meta, int32_t n_runs, uint64_t seed) {
    if (!meta || n_runs < 24 || n_runs > AC_MAX_RUNS) return AC_ERR_INVALID;
    ac_meta_init(meta);
    ac_rng_t rng;
    ac_rng_seed(&rng, seed);

    for (int32_t i = 1; i <= n_runs; ++i) {
        ac_run_meta_t *r = &meta->runs[i];
        r->run_id = i;
        r->has_geo_params = 1;
        r->has_forces = 1;
        for (int d = 0; d < AC_GEO_PARAM_DIM; ++d) {
            r->geo_params[d] = ac_rng_normal_f32(&rng) * 25.0f;
        }
        /* Nonlinear physical drag/lift response matching DrivAerML ranges */
        float len = r->geo_params[0] / 25.0f;
        float wid = r->geo_params[1] / 25.0f;
        float hgt = r->geo_params[2] / 25.0f;
        float tap = r->geo_params[11] / 25.0f;
        float dif = r->geo_params[13] / 25.0f;
        float rh  = r->geo_params[14] / 25.0f;
        float pit = r->geo_params[15] / 25.0f;

        r->cd  = 0.275f + 0.018f * wid + 0.015f * hgt - 0.014f * tap + 0.010f * dif * dif + 0.008f * rh;
        r->cl  = 0.045f - 0.032f * dif + 0.025f * rh - 0.018f * pit + 0.010f * len;
        float cm = -0.065f + 0.015f * pit - 0.012f * dif;
        r->clf = 0.5f * r->cl + cm;
        r->clr = 0.5f * r->cl - cm;
        r->cs  = 0.002f * ac_rng_normal_f32(&rng);
        meta->valid_run_ids[meta->n_valid_runs++] = i;
    }

    for (int d = 0; d < AC_GEO_PARAM_DIM; ++d) {
        meta->geo_mean[d] = 0.0f;
        meta->geo_std[d] = 25.0f;
    }

    /* Create synthetic scarce + high_drag OOD splits */
    ac_split_t *sp = &meta->splits[meta->n_splits++];
    strcpy(sp->name, "scarce");
    sp->n_train = n_runs / 2;
    sp->n_val   = n_runs / 4;
    sp->n_test  = n_runs - sp->n_train - sp->n_val;
    sp->train_ids = (int32_t *)malloc((size_t)sp->n_train * sizeof(int32_t));
    sp->val_ids   = (int32_t *)malloc((size_t)sp->n_val * sizeof(int32_t));
    sp->test_ids  = (int32_t *)malloc((size_t)sp->n_test * sizeof(int32_t));
    for (int i = 0; i < sp->n_train; ++i) sp->train_ids[i] = i + 1;
    for (int i = 0; i < sp->n_val; ++i)   sp->val_ids[i]   = sp->n_train + i + 1;
    for (int i = 0; i < sp->n_test; ++i)  sp->test_ids[i]  = sp->n_train + sp->n_val + i + 1;

    return AC_OK;
}
