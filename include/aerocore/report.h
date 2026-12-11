#ifndef AEROCORE_REPORT_H
#define AEROCORE_REPORT_H

#include "aerocore/core.h"
#include "aerocore/data.h"
#include "aerocore/geotransolver.h"
#include "aerocore/gp_ood.h"
#include "aerocore/adjoint.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const ac_config_t         *cfg;
    const ac_gt_arch_t        *arch;
    size_t                     param_count;
    size_t                     vram_bytes;
    const char                *gpu_name;
    int                        n_real_vtp_runs;
    int                        n_total_split_runs;

    const ac_train_log_t      *train_logs;
    int                        n_train_logs;

    const ac_eval_metrics_t   *split_metrics; /* [0]=ID test, [1..4]=OOD splits */
    int                        n_split_metrics;

    /* Scatter data from ID + OOD combined for Predicted vs GT Cd SVG plot */
    const float               *scatter_cd_gt;
    const float               *scatter_cd_pred;
    const float               *scatter_ood_cts;
    const int                 *scatter_is_ood;
    int                        n_scatter;

    const ac_adjoint_result_t *adjoint;
    const ac_fia_power_budget_t *power_budget;
} ac_report_bundle_t;

/* Pure-C ParaView .vtp Exporter (Baseline + Predicted Cp + Adjoint Sensitivity + Morph Diff) */
ac_status_t ac_vtp_write_adjoint_result(
    const char *path,
    const ac_surface_t *baseline,
    const ac_adjoint_result_t *adj
);

/* Pure-C Standalone Willem Toet HTML + Inline SVG Motorsport Telemetry Report (Zero Python/JS) */
ac_status_t ac_report_write_html(const char *path, const ac_report_bundle_t *b);

/* Machine-readable CSV summary of all splits */
ac_status_t ac_report_write_csv(const char *path, const ac_eval_metrics_t *metrics, int count);

#ifdef __cplusplus
}
#endif

#endif /* AEROCORE_REPORT_H */
