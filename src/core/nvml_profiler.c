#include "aerocore/core.h"

#include <nvml.h>
#include <stdio.h>
#include <string.h>

ac_status_t ac_nvml_init(ac_nvml_t *nv, int device_index) {
    if (!nv) return AC_ERR_INVALID;
    memset(nv, 0, sizeof(*nv));
    nv->device_index = device_index;

    nvmlReturn_t r = nvmlInit_v2();
    if (r != NVML_SUCCESS) {
        return AC_ERR_CUDA;
    }

    nvmlDevice_t dev;
    r = nvmlDeviceGetHandleByIndex_v2((unsigned int)device_index, &dev);
    if (r != NVML_SUCCESS) {
        nvmlShutdown();
        return AC_ERR_CUDA;
    }

    nvmlDeviceGetName(dev, nv->gpu_name, sizeof(nv->gpu_name));

    unsigned int limit_mw = 0;
    if (nvmlDeviceGetEnforcedPowerLimit(dev, &limit_mw) == NVML_SUCCESS) {
        nv->power_limit_watts = (double)limit_mw / 1000.0;
    }

    nvmlMemory_t mem;
    if (nvmlDeviceGetMemoryInfo(dev, &mem) == NVML_SUCCESS) {
        nv->total_vram_mb = (double)mem.total / (1024.0 * 1024.0);
    }

    nv->initialized = 1;
    return AC_OK;
}

ac_status_t ac_nvml_sample(const ac_nvml_t *nv, ac_nvml_sample_t *out) {
    if (!nv || !nv->initialized || !out) return AC_ERR_INVALID;
    memset(out, 0, sizeof(*out));

    nvmlDevice_t dev;
    if (nvmlDeviceGetHandleByIndex_v2((unsigned int)nv->device_index, &dev) != NVML_SUCCESS) {
        return AC_ERR_CUDA;
    }

    unsigned int mw = 0;
    if (nvmlDeviceGetPowerUsage(dev, &mw) == NVML_SUCCESS) {
        out->power_watts = (double)mw / 1000.0;
    }

    nvmlMemory_t mem;
    if (nvmlDeviceGetMemoryInfo(dev, &mem) == NVML_SUCCESS) {
        out->vram_used_mb = (double)mem.used / (1024.0 * 1024.0);
        out->vram_total_mb = (double)mem.total / (1024.0 * 1024.0);
    }

    unsigned int temp = 0;
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4996)
#endif
    if (nvmlDeviceGetTemperature(dev, NVML_TEMPERATURE_GPU, &temp) == NVML_SUCCESS) {
        out->temp_c = temp;
    }
#ifdef _MSC_VER
#pragma warning(pop)
#endif

    nvmlUtilization_t util;
    if (nvmlDeviceGetUtilizationRates(dev, &util) == NVML_SUCCESS) {
        out->gpu_util_pct = util.gpu;
        out->mem_util_pct = util.memory;
    }

    return AC_OK;
}

void ac_nvml_shutdown(ac_nvml_t *nv) {
    if (!nv || !nv->initialized) return;
    nvmlShutdown();
    nv->initialized = 0;
}

void ac_fia_compute_power_budget(
    const ac_config_t *cfg,
    double avg_watts,
    double peak_vram_mb,
    double latency_ms_per_car,
    ac_fia_power_budget_t *out
) {
    if (!cfg || !out) return;
    memset(out, 0, sizeof(*out));

    double cap_w = (cfg->fia_ttdp_kw > 0.0) ? (cfg->fia_ttdp_kw * 1000.0) : AC_FIA_TTDP_CAP_WATTS;
    double w = (avg_watts > 0.0) ? avg_watts : cfg->gpu_tdp_watts;

    out->measured_avg_watts = w;
    out->measured_peak_vram_mb = peak_vram_mb;
    out->latency_ms_per_car = latency_ms_per_car;

    /* Energy per inference in millijoules: Watts * ms = mJ */
    out->energy_mj_per_car = w * latency_ms_per_car;
    /* 1 kWh = 3.6e9 mJ */
    out->cars_per_kwh = (out->energy_mj_per_car > 1e-9) ? (3.6e9 / out->energy_mj_per_car) : 0.0;
    out->local_pct_of_125kw = 100.0 * (cfg->gpu_tdp_watts / cap_w);

    /* Reference F1 AI cluster pool (e.g. 16x H100 @ 700W inside 125 kW TTDP cap) */
    double pool_w = (double)cfg->cluster_gpu_count * cfg->ref_gpu_tdp_watts;
    out->ref_pool_kw = pool_w / 1000.0;
    out->ref_pool_pct_of_125kw = 100.0 * (pool_w / cap_w);
    double rem_frac = 1.0 - (pool_w / cap_w);
    out->ref_pool_breakeven_speedup = (rem_frac > 1e-6) ? (1.0 / rem_frac) : 0.0;
}
