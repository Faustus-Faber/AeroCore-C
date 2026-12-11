#include "aerocore/core.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char *trim_inplace(char *s) {
    while (*s && isspace((unsigned char)*s)) ++s;
    size_t len = strlen(s);
    while (len > 0 && isspace((unsigned char)s[len - 1])) {
        s[--len] = '\0';
    }
    return s;
}

static void copy_str(char *dst, size_t dst_sz, const char *src) {
    if (!dst || dst_sz == 0) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t n = strlen(src);
    if (n >= dst_sz) n = dst_sz - 1;
    memcpy(dst, src, n);
    dst[n] = '\0';
}

void ac_config_defaults(ac_config_t *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    copy_str(cfg->meta_dir, sizeof(cfg->meta_dir), "D:\\Projects\\F1N\\data\\meta");
    copy_str(cfg->surf_dir, sizeof(cfg->surf_dir), "E:\\F1N_data\\surf");
    copy_str(cfg->tmp_dir,  sizeof(cfg->tmp_dir),  "E:\\F1N_data\\tmp");
    copy_str(cfg->out_dir,  sizeof(cfg->out_dir),  "D:\\Projects\\F1N\\outputs");
    copy_str(cfg->ckpt_dir, sizeof(cfg->ckpt_dir), "D:\\Projects\\F1N\\checkpoints");

    copy_str(cfg->split_name, sizeof(cfg->split_name), "scarce");
    cfg->n_points = 2048;
    cfg->stream_limit = 0;
    cfg->delete_raw_vtp = 1;

    cfg->d_model = 64;
    cfg->n_slices = 32;
    cfg->n_heads = 4;
    cfg->n_layers = 3;
    cfg->fourier_bands = 6;

    cfg->seed = 42ULL;
    cfg->epochs = 80;
    cfg->batch_size = 4;
    cfg->lr = 1.5e-3f;
    cfg->weight_decay = 1e-4f;
    cfg->grad_clip = 1.0f;
    cfg->lambda_cp = 1.0f;
    cfg->lambda_tau = 0.25f;
    cfg->lambda_force = 2.0f;

    cfg->lengthscale = 1.5f;
    cfg->signal_var = 1.0f;
    cfg->noise_var = 4e-4f;
    cfg->opt_steps = 40;
    cfg->sigma_mult = 2.0f;

    cfg->morph_step_mm = 2.0f;
    cfg->morph_max_mm = 5.0f;
    cfg->smooth_iters = 2;
    copy_str(cfg->objective, sizeof(cfg->objective), "drag_min");

    cfg->fia_ttdp_kw = 125.0;
    cfg->gpu_tdp_watts = 160.0;
    cfg->cluster_gpu_count = 16;
    cfg->ref_gpu_tdp_watts = 700.0;
}

ac_status_t ac_config_load_ini(ac_config_t *cfg, const char *ini_path) {
    if (!cfg || !ini_path) return AC_ERR_INVALID;
    ac_config_defaults(cfg);

    FILE *fp = fopen(ini_path, "r");
    if (!fp) return AC_ERR_IO;

    char line[1024];
    char section[64] = "";

    while (fgets(line, sizeof(line), fp)) {
        char *comment = strpbrk(line, "#;");
        if (comment) *comment = '\0';
        char *s = trim_inplace(line);
        if (!*s) continue;

        if (s[0] == '[') {
            char *end = strchr(s, ']');
            if (!end) continue;
            *end = '\0';
            copy_str(section, sizeof(section), trim_inplace(s + 1));
            continue;
        }

        char *eq = strchr(s, '=');
        if (!eq) continue;
        *eq = '\0';
        char *key = trim_inplace(s);
        char *val = trim_inplace(eq + 1);

        if (strcmp(section, "paths") == 0) {
            if (strcmp(key, "meta_dir") == 0)      copy_str(cfg->meta_dir, sizeof(cfg->meta_dir), val);
            else if (strcmp(key, "surf_dir") == 0) copy_str(cfg->surf_dir, sizeof(cfg->surf_dir), val);
            else if (strcmp(key, "tmp_dir") == 0)  copy_str(cfg->tmp_dir,  sizeof(cfg->tmp_dir),  val);
            else if (strcmp(key, "out_dir") == 0)  copy_str(cfg->out_dir,  sizeof(cfg->out_dir),  val);
            else if (strcmp(key, "ckpt_dir") == 0) copy_str(cfg->ckpt_dir, sizeof(cfg->ckpt_dir), val);
        } else if (strcmp(section, "dataset") == 0) {
            if (strcmp(key, "split_name") == 0)          copy_str(cfg->split_name, sizeof(cfg->split_name), val);
            else if (strcmp(key, "n_points") == 0)       cfg->n_points = atoi(val);
            else if (strcmp(key, "stream_limit") == 0)   cfg->stream_limit = atoi(val);
            else if (strcmp(key, "delete_raw_vtp") == 0) cfg->delete_raw_vtp = atoi(val);
        } else if (strcmp(section, "model") == 0) {
            if (strcmp(key, "d_model") == 0)            cfg->d_model = atoi(val);
            else if (strcmp(key, "n_slices") == 0)      cfg->n_slices = atoi(val);
            else if (strcmp(key, "n_heads") == 0)       cfg->n_heads = atoi(val);
            else if (strcmp(key, "n_layers") == 0)      cfg->n_layers = atoi(val);
            else if (strcmp(key, "fourier_bands") == 0) cfg->fourier_bands = atoi(val);
        } else if (strcmp(section, "training") == 0) {
            if (strcmp(key, "seed") == 0)              cfg->seed = strtoull(val, NULL, 10);
            else if (strcmp(key, "epochs") == 0)       cfg->epochs = atoi(val);
            else if (strcmp(key, "batch_size") == 0)   cfg->batch_size = atoi(val);
            else if (strcmp(key, "lr") == 0)           cfg->lr = (float)atof(val);
            else if (strcmp(key, "weight_decay") == 0) cfg->weight_decay = (float)atof(val);
            else if (strcmp(key, "grad_clip") == 0)    cfg->grad_clip = (float)atof(val);
            else if (strcmp(key, "lambda_cp") == 0)    cfg->lambda_cp = (float)atof(val);
            else if (strcmp(key, "lambda_tau") == 0)   cfg->lambda_tau = (float)atof(val);
            else if (strcmp(key, "lambda_force") == 0) cfg->lambda_force = (float)atof(val);
        } else if (strcmp(section, "gp_ood") == 0) {
            if (strcmp(key, "lengthscale") == 0)     cfg->lengthscale = (float)atof(val);
            else if (strcmp(key, "signal_var") == 0) cfg->signal_var = (float)atof(val);
            else if (strcmp(key, "noise_var") == 0)  cfg->noise_var = (float)atof(val);
            else if (strcmp(key, "opt_steps") == 0)  cfg->opt_steps = atoi(val);
            else if (strcmp(key, "sigma_mult") == 0) cfg->sigma_mult = (float)atof(val);
        } else if (strcmp(section, "adjoint") == 0) {
            if (strcmp(key, "morph_step_mm") == 0)      cfg->morph_step_mm = (float)atof(val);
            else if (strcmp(key, "morph_max_mm") == 0)  cfg->morph_max_mm = (float)atof(val);
            else if (strcmp(key, "smooth_iters") == 0)  cfg->smooth_iters = atoi(val);
            else if (strcmp(key, "objective") == 0)     copy_str(cfg->objective, sizeof(cfg->objective), val);
        } else if (strcmp(section, "fia") == 0) {
            if (strcmp(key, "fia_ttdp_kw") == 0)             cfg->fia_ttdp_kw = atof(val);
            else if (strcmp(key, "gpu_tdp_watts") == 0)      cfg->gpu_tdp_watts = atof(val);
            else if (strcmp(key, "cluster_gpu_count") == 0)  cfg->cluster_gpu_count = atoi(val);
            else if (strcmp(key, "ref_gpu_tdp_watts") == 0)  cfg->ref_gpu_tdp_watts = atof(val);
        }
    }

    fclose(fp);
    return AC_OK;
}

void ac_config_print(const ac_config_t *cfg) {
    if (!cfg) return;
    printf("[AeroCore-C Config]\n");
    printf("  meta_dir=%s | surf_dir=%s | out_dir=%s\n", cfg->meta_dir, cfg->surf_dir, cfg->out_dir);
    printf("  split=%s | n_points=%d | GeoTransolver(d=%d, slices=%d, heads=%d, layers=%d)\n",
           cfg->split_name, cfg->n_points, cfg->d_model, cfg->n_slices, cfg->n_heads, cfg->n_layers);
    printf("  train(seed=%llu, epochs=%d, bs=%d, lr=%.5f) | FIA TTDP=%.1f kW\n",
           (unsigned long long)cfg->seed, cfg->epochs, cfg->batch_size, cfg->lr, cfg->fia_ttdp_kw);
}
