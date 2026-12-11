#ifndef AEROCORE_ADJOINT_H
#define AEROCORE_ADJOINT_H

#include "aerocore/core.h"
#include "aerocore/data.h"
#include "aerocore/geotransolver.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t run_id;
    char    objective[64];
    int     n_points;

    /* Baseline vs Morphed aerodynamic deltas (Willem Toet format) */
    ac_aero_forces_t baseline_forces;
    ac_aero_forces_t morphed_forces;
    float delta_cd_counts;       /* (Cd_morphed - Cd_base) * 1000 */
    float delta_cl_points;       /* (Cl_morphed - Cl_base) * 100 */
    float delta_balance_pct;     /* Front balance shift */
    float first_order_pred_dJ;   /* Linear Taylor prediction sum(g . dx) */
    float actual_dJ;             /* Actual GeoTransolver delta J */

    /* Geometry diff summary (added vs removed surface) */
    int   n_added_patches;
    int   n_removed_patches;
    float max_outward_mm;
    float max_inward_mm;
    float rms_disp_mm;
    float net_volume_delta_liters;

    /* FIA Article F4.7.5a(v) compliance ledger */
    int   extra_radgs_consumed;  /* Strictly 0 for exempt single-RADG morph */

    /* Per-point sensitivity & morph displacement arrays (owned by caller / freed via ac_adjoint_free) */
    float *dpx;
    float *dpy;
    float *dpz;
    float *sens_normal_raw;      /* g . n */
    float *sens_normal_smooth;   /* Sobolev/Gaussian smoothed normal sensitivity */
    float *disp_normal_mm;       /* Applied normal displacement [mm], +outward / -inward */
    float *cp_baseline;
    float *cp_morphed;
    ac_surface_t morphed_surf;
} ac_adjoint_result_t;

/* Execute FIA Article F4.7.5a(v)-compliant single-RADG adjoint sensitivity + constrained morph step */
ac_status_t ac_adjoint_run_single_radg(
    ac_geotransolver_t *model,
    const ac_surface_t *baseline,
    const ac_config_t *cfg,
    ac_adjoint_result_t *out
);

void ac_adjoint_free(ac_adjoint_result_t *res);
void ac_adjoint_print_summary(const ac_adjoint_result_t *res);

#ifdef __cplusplus
}
#endif

#endif /* AEROCORE_ADJOINT_H */
