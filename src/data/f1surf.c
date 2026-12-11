#include "aerocore/data.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t magic;
    uint32_t version;
    int32_t  run_id;
    int32_t  n_points;
    int32_t  source;
    float    l_ref;
    float    a_ref;
    float    cor[3];
    float    q_inf;
    float    total_area;
    float    cd_gt;
    float    cl_gt;
    float    clf_gt;
    float    clr_gt;
    float    cs_gt;
    float    cd_integrated_raw;
    float    cl_integrated_raw;
    float    geo_params[AC_GEO_PARAM_DIM];
} f1surf_file_header_t;

ac_status_t ac_surface_alloc(ac_surface_t *s, int32_t n_points) {
    if (!s || n_points <= 0) return AC_ERR_INVALID;
    memset(s, 0, sizeof(*s));
    s->n_points = n_points;
    s->q_inf = AC_DRIVAER_Q_INF;
    s->l_ref = 2.78618f;
    s->a_ref = 2.17f;
    s->cor[0] = 1.40009f;
    s->cor[1] = 0.0f;
    s->cor[2] = -0.3176f;

    size_t sz = (size_t)n_points * sizeof(float);
    s->px   = (float *)ac_aligned_alloc(64, sz);
    s->py   = (float *)ac_aligned_alloc(64, sz);
    s->pz   = (float *)ac_aligned_alloc(64, sz);
    s->nx   = (float *)ac_aligned_alloc(64, sz);
    s->ny   = (float *)ac_aligned_alloc(64, sz);
    s->nz   = (float *)ac_aligned_alloc(64, sz);
    s->area = (float *)ac_aligned_alloc(64, sz);
    s->curv = (float *)ac_aligned_alloc(64, sz);
    s->cp   = (float *)ac_aligned_alloc(64, sz);
    s->taux = (float *)ac_aligned_alloc(64, sz);
    s->tauy = (float *)ac_aligned_alloc(64, sz);
    s->tauz = (float *)ac_aligned_alloc(64, sz);

    if (!s->px || !s->py || !s->pz || !s->nx || !s->ny || !s->nz ||
        !s->area || !s->curv || !s->cp || !s->taux || !s->tauy || !s->tauz) {
        ac_surface_free(s);
        return AC_ERR_ALLOC;
    }

    memset(s->px,   0, sz); memset(s->py,   0, sz); memset(s->pz,   0, sz);
    memset(s->nx,   0, sz); memset(s->ny,   0, sz); memset(s->nz,   0, sz);
    memset(s->area, 0, sz); memset(s->curv, 0, sz); memset(s->cp,   0, sz);
    memset(s->taux, 0, sz); memset(s->tauy, 0, sz); memset(s->tauz, 0, sz);
    return AC_OK;
}

void ac_surface_free(ac_surface_t *s) {
    if (!s) return;
    ac_aligned_free(s->px);   ac_aligned_free(s->py);   ac_aligned_free(s->pz);
    ac_aligned_free(s->nx);   ac_aligned_free(s->ny);   ac_aligned_free(s->nz);
    ac_aligned_free(s->area); ac_aligned_free(s->curv); ac_aligned_free(s->cp);
    ac_aligned_free(s->taux); ac_aligned_free(s->tauy); ac_aligned_free(s->tauz);
    memset(s, 0, sizeof(*s));
}

ac_status_t ac_surface_save(const ac_surface_t *s, const char *path) {
    if (!s || !path || s->n_points <= 0) return AC_ERR_INVALID;
    FILE *fp = fopen(path, "wb");
    if (!fp) return AC_ERR_IO;

    f1surf_file_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = AC_F1SURF_MAGIC;
    hdr.version = AC_F1SURF_VERSION;
    hdr.run_id = s->run_id;
    hdr.n_points = s->n_points;
    hdr.source = (int32_t)s->source;
    hdr.l_ref = s->l_ref;
    hdr.a_ref = s->a_ref;
    memcpy(hdr.cor, s->cor, sizeof(hdr.cor));
    hdr.q_inf = s->q_inf;
    hdr.total_area = s->total_area;
    hdr.cd_gt = s->cd_gt;
    hdr.cl_gt = s->cl_gt;
    hdr.clf_gt = s->clf_gt;
    hdr.clr_gt = s->clr_gt;
    hdr.cs_gt = s->cs_gt;
    hdr.cd_integrated_raw = s->cd_integrated_raw;
    hdr.cl_integrated_raw = s->cl_integrated_raw;
    memcpy(hdr.geo_params, s->geo_params, sizeof(hdr.geo_params));

    size_t n = (size_t)s->n_points;
    int ok = 1;
    ok &= (fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
    ok &= (fwrite(s->px,   sizeof(float), n, fp) == n);
    ok &= (fwrite(s->py,   sizeof(float), n, fp) == n);
    ok &= (fwrite(s->pz,   sizeof(float), n, fp) == n);
    ok &= (fwrite(s->nx,   sizeof(float), n, fp) == n);
    ok &= (fwrite(s->ny,   sizeof(float), n, fp) == n);
    ok &= (fwrite(s->nz,   sizeof(float), n, fp) == n);
    ok &= (fwrite(s->area, sizeof(float), n, fp) == n);
    ok &= (fwrite(s->curv, sizeof(float), n, fp) == n);
    ok &= (fwrite(s->cp,   sizeof(float), n, fp) == n);
    ok &= (fwrite(s->taux, sizeof(float), n, fp) == n);
    ok &= (fwrite(s->tauy, sizeof(float), n, fp) == n);
    ok &= (fwrite(s->tauz, sizeof(float), n, fp) == n);
    fclose(fp);
    return ok ? AC_OK : AC_ERR_IO;
}

ac_status_t ac_surface_load(ac_surface_t *s, const char *path) {
    if (!s || !path) return AC_ERR_INVALID;
    FILE *fp = fopen(path, "rb");
    if (!fp) return AC_ERR_IO;

    f1surf_file_header_t hdr;
    if (fread(&hdr, sizeof(hdr), 1, fp) != 1 ||
        hdr.magic != AC_F1SURF_MAGIC ||
        hdr.version != AC_F1SURF_VERSION ||
        hdr.n_points <= 0 || hdr.n_points > 1000000) {
        fclose(fp);
        return AC_ERR_PARSE;
    }

    ac_status_t st = ac_surface_alloc(s, hdr.n_points);
    if (st != AC_OK) {
        fclose(fp);
        return st;
    }

    s->run_id = hdr.run_id;
    s->source = (ac_surf_source_t)hdr.source;
    s->l_ref = hdr.l_ref;
    s->a_ref = hdr.a_ref;
    memcpy(s->cor, hdr.cor, sizeof(hdr.cor));
    s->q_inf = hdr.q_inf;
    s->total_area = hdr.total_area;
    s->cd_gt = hdr.cd_gt;
    s->cl_gt = hdr.cl_gt;
    s->clf_gt = hdr.clf_gt;
    s->clr_gt = hdr.clr_gt;
    s->cs_gt = hdr.cs_gt;
    s->cd_integrated_raw = hdr.cd_integrated_raw;
    s->cl_integrated_raw = hdr.cl_integrated_raw;
    memcpy(s->geo_params, hdr.geo_params, sizeof(hdr.geo_params));

    size_t n = (size_t)hdr.n_points;
    int ok = 1;
    ok &= (fread(s->px,   sizeof(float), n, fp) == n);
    ok &= (fread(s->py,   sizeof(float), n, fp) == n);
    ok &= (fread(s->pz,   sizeof(float), n, fp) == n);
    ok &= (fread(s->nx,   sizeof(float), n, fp) == n);
    ok &= (fread(s->ny,   sizeof(float), n, fp) == n);
    ok &= (fread(s->nz,   sizeof(float), n, fp) == n);
    ok &= (fread(s->area, sizeof(float), n, fp) == n);
    ok &= (fread(s->curv, sizeof(float), n, fp) == n);
    ok &= (fread(s->cp,   sizeof(float), n, fp) == n);
    ok &= (fread(s->taux, sizeof(float), n, fp) == n);
    ok &= (fread(s->tauy, sizeof(float), n, fp) == n);
    ok &= (fread(s->tauz, sizeof(float), n, fp) == n);
    fclose(fp);

    if (!ok) {
        ac_surface_free(s);
        return AC_ERR_IO;
    }
    return AC_OK;
}

void ac_surface_integrate_forces(
    const ac_surface_t *s,
    const float *cp_override,
    const float *taux_override,
    const float *tauy_override,
    const float *tauz_override,
    ac_aero_forces_t *out
) {
    if (!s || !out) return;
    memset(out, 0, sizeof(*out));

    const float *cp   = cp_override   ? cp_override   : s->cp;
    const float *taux = taux_override ? taux_override : s->taux;
    const float *tauy = tauy_override ? tauy_override : s->tauy;
    const float *tauz = tauz_override ? tauz_override : s->tauz;

    /* Force per unit q_inf on face i:
     *   dF / q_inf = ( -Cp * n_outward + Cf_wall_on_body ) * dA
     * Convention: outward normal points from body into fluid; freestream along +X,
     * lift along +Z, side force along +Y.
     * Pitching moment about CoR (y-axis, nose-up positive):
     *   dMy = (z - z_cor)*dFx - (x - x_cor)*dFz
     * Front/rear lift split: Clf = 0.5*Cl + Cm, Clr = 0.5*Cl - Cm
     */
    double fx = 0.0, fy = 0.0, fz = 0.0, my = 0.0;
    double cx = (double)s->cor[0];
    double cz = (double)s->cor[2];

    for (int32_t i = 0; i < s->n_points; ++i) {
        double a  = (double)s->area[i];
        double p  = (double)cp[i];
        double dfx = (-p * (double)s->nx[i] + (double)taux[i]) * a;
        double dfy = (-p * (double)s->ny[i] + (double)tauy[i]) * a;
        double dfz = (-p * (double)s->nz[i] + (double)tauz[i]) * a;
        fx += dfx;
        fy += dfy;
        fz += dfz;
        my += ((double)s->pz[i] - cz) * dfx - ((double)s->px[i] - cx) * dfz;
    }

    double inv_a = (s->a_ref > 1e-6f) ? (1.0 / (double)s->a_ref) : 1.0;
    double inv_al = (s->l_ref > 1e-6f) ? (inv_a / (double)s->l_ref) : inv_a;

    out->cd = (float)(fx * inv_a);
    out->cs = (float)(fy * inv_a);
    out->cl = (float)(fz * inv_a);
    out->cm = (float)(my * inv_al);
    out->clf = 0.5f * out->cl + out->cm;
    out->clr = 0.5f * out->cl - out->cm;
    if (fabsf(out->cl) > 1e-4f) {
        out->balance_front_pct = 100.0f * (out->clf / out->cl);
    } else {
        out->balance_front_pct = 50.0f;
    }
}
