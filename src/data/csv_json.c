#include "aerocore/data.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void ac_meta_init(ac_dataset_meta_t *meta) {
    if (!meta) return;
    memset(meta, 0, sizeof(*meta));
    for (int i = 0; i <= AC_MAX_RUNS; ++i) {
        meta->runs[i].run_id = i;
        meta->runs[i].l_ref = 2.78618f;
        meta->runs[i].a_ref = 2.17f;
        meta->runs[i].cor[0] = 1.40009f;
        meta->runs[i].cor[1] = 0.0f;
        meta->runs[i].cor[2] = -0.3176f;
    }
    for (int d = 0; d < AC_GEO_PARAM_DIM; ++d) {
        meta->geo_mean[d] = 0.0f;
        meta->geo_std[d] = 1.0f;
    }
}

void ac_meta_free(ac_dataset_meta_t *meta) {
    if (!meta) return;
    for (int i = 0; i < meta->n_splits; ++i) {
        free(meta->splits[i].train_ids);
        free(meta->splits[i].val_ids);
        free(meta->splits[i].test_ids);
    }
    memset(meta, 0, sizeof(*meta));
}

static void recompute_valid_and_stats(ac_dataset_meta_t *meta) {
    meta->n_valid_runs = 0;
    double sum[AC_GEO_PARAM_DIM];
    double sum_sq[AC_GEO_PARAM_DIM];
    memset(sum, 0, sizeof(sum));
    memset(sum_sq, 0, sizeof(sum_sq));
    int geo_count = 0;

    for (int i = 1; i <= AC_MAX_RUNS; ++i) {
        if (meta->runs[i].has_forces) {
            meta->valid_run_ids[meta->n_valid_runs++] = i;
        }
        if (meta->runs[i].has_geo_params) {
            geo_count++;
            for (int d = 0; d < AC_GEO_PARAM_DIM; ++d) {
                double v = (double)meta->runs[i].geo_params[d];
                sum[d] += v;
                sum_sq[d] += v * v;
            }
        }
    }

    if (geo_count > 1) {
        for (int d = 0; d < AC_GEO_PARAM_DIM; ++d) {
            double m = sum[d] / (double)geo_count;
            double var = sum_sq[d] / (double)geo_count - m * m;
            meta->geo_mean[d] = (float)m;
            meta->geo_std[d] = (var > 1e-8) ? (float)sqrt(var) : 1.0f;
        }
    }
}

ac_status_t ac_meta_load_force_csv(ac_dataset_meta_t *meta, const char *csv_path) {
    if (!meta || !csv_path) return AC_ERR_INVALID;
    FILE *fp = fopen(csv_path, "r");
    if (!fp) return AC_ERR_IO;

    char line[1024];
    int row = 0;
    while (fgets(line, sizeof(line), fp)) {
        if (row++ == 0 && !isdigit((unsigned char)line[0])) continue; /* header */
        int run_id = 0;
        float cd = 0, cl = 0, clf = 0, clr = 0, cs = 0;
        int parsed = sscanf(line, "%d,%f,%f,%f,%f,%f", &run_id, &cd, &cl, &clf, &clr, &cs);
        if (parsed >= 5 && run_id >= 1 && run_id <= AC_MAX_RUNS) {
            ac_run_meta_t *r = &meta->runs[run_id];
            r->run_id = run_id;
            r->has_forces = 1;
            r->cd = cd;
            r->cl = cl;
            r->clf = clf;
            r->clr = clr;
            r->cs = (parsed >= 6) ? cs : 0.0f;
        }
    }
    fclose(fp);
    recompute_valid_and_stats(meta);
    return (meta->n_valid_runs > 0) ? AC_OK : AC_ERR_PARSE;
}

ac_status_t ac_meta_load_geo_csv(ac_dataset_meta_t *meta, const char *csv_path) {
    if (!meta || !csv_path) return AC_ERR_INVALID;
    FILE *fp = fopen(csv_path, "r");
    if (!fp) return AC_ERR_IO;

    char line[2048];
    int row = 0;
    int loaded = 0;
    while (fgets(line, sizeof(line), fp)) {
        if (row++ == 0 && isalpha((unsigned char)line[0])) continue;
        char *p = line;
        char *end = NULL;
        long run_id = strtol(p, &end, 10);
        if (end == p || run_id < 1 || run_id > AC_MAX_RUNS) continue;
        p = end;

        float vals[AC_GEO_PARAM_DIM];
        int ok = 1;
        for (int d = 0; d < AC_GEO_PARAM_DIM; ++d) {
            while (*p == ',' || *p == ' ' || *p == '\t') ++p;
            vals[d] = strtof(p, &end);
            if (end == p) {
                ok = 0;
                break;
            }
            p = end;
        }
        if (ok) {
            ac_run_meta_t *r = &meta->runs[run_id];
            r->run_id = (int32_t)run_id;
            r->has_geo_params = 1;
            memcpy(r->geo_params, vals, sizeof(vals));
            loaded++;
        }
    }
    fclose(fp);
    recompute_valid_and_stats(meta);
    return (loaded > 0) ? AC_OK : AC_ERR_PARSE;
}

ac_status_t ac_meta_load_geo_ref_csv(const char *csv_path, float *l_ref, float *a_ref, float cor[3]) {
    if (!csv_path) return AC_ERR_INVALID;
    FILE *fp = fopen(csv_path, "r");
    if (!fp) return AC_ERR_IO;

    char line[1024];
    int row = 0;
    ac_status_t st = AC_ERR_PARSE;
    while (fgets(line, sizeof(line), fp)) {
        if (row++ == 0 && isalpha((unsigned char)line[0])) continue;
        float lr = 0.0f, ar = 0.0f, cx = 0.0f, cy = 0.0f, cz = 0.0f;
        /* Format: 2.972,2.223,(1.49299 0 -0.3176),... */
        if (sscanf(line, "%f,%f,(%f %f %f)", &lr, &ar, &cx, &cy, &cz) == 5) {
            if (l_ref) *l_ref = lr;
            if (a_ref) *a_ref = ar;
            if (cor) { cor[0] = cx; cor[1] = cy; cor[2] = cz; }
            st = AC_OK;
            break;
        }
    }
    fclose(fp);
    return st;
}

static ac_split_t *find_or_create_split(ac_dataset_meta_t *meta, const char *base_name) {
    for (int i = 0; i < meta->n_splits; ++i) {
        if (strcmp(meta->splits[i].name, base_name) == 0) {
            return &meta->splits[i];
        }
    }
    if (meta->n_splits >= AC_MAX_SPLITS) return NULL;
    ac_split_t *sp = &meta->splits[meta->n_splits++];
    memset(sp, 0, sizeof(*sp));
    strncpy(sp->name, base_name, sizeof(sp->name) - 1);
    return sp;
}

static int32_t *parse_json_run_id_array(const char **cursor, int32_t *out_count) {
    const char *p = *cursor;
    while (*p && *p != '[') ++p;
    if (*p != '[') return NULL;
    ++p;

    int32_t cap = 64;
    int32_t cnt = 0;
    int32_t *arr = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    if (!arr) return NULL;

    while (*p && *p != ']') {
        if (isdigit((unsigned char)*p)) {
            char *end = NULL;
            long val = strtol(p, &end, 10);
            if (cnt >= cap) {
                cap *= 2;
                int32_t *grown = (int32_t *)realloc(arr, (size_t)cap * sizeof(int32_t));
                if (!grown) {
                    free(arr);
                    return NULL;
                }
                arr = grown;
            }
            arr[cnt++] = (int32_t)val;
            p = end;
        } else {
            ++p;
        }
    }
    if (*p == ']') ++p;
    *cursor = p;
    *out_count = cnt;
    return arr;
}

ac_status_t ac_meta_load_manifest_json(ac_dataset_meta_t *meta, const char *json_path) {
    if (!meta || !json_path) return AC_ERR_INVALID;
    FILE *fp = fopen(json_path, "rb");
    if (!fp) return AC_ERR_IO;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0 || sz > 16 * 1024 * 1024) {
        fclose(fp);
        return AC_ERR_IO;
    }

    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) {
        fclose(fp);
        return AC_ERR_ALLOC;
    }
    size_t rd = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    buf[rd] = '\0';

    const char *p = buf;
    while (*p) {
        const char *q1 = strchr(p, '"');
        if (!q1) break;
        const char *q2 = strchr(q1 + 1, '"');
        if (!q2) break;

        size_t klen = (size_t)(q2 - q1 - 1);
        const char *after = q2 + 1;
        while (*after && isspace((unsigned char)*after)) ++after;
        if (*after == ':' && klen > 0 && klen < 64) {
            char key[64];
            memcpy(key, q1 + 1, klen);
            key[klen] = '\0';

            const char *val_start = after + 1;
            while (*val_start && isspace((unsigned char)*val_start)) ++val_start;

            if (*val_start == '[') {
                int32_t count = 0;
                int32_t *ids = parse_json_run_id_array(&val_start, &count);
                p = val_start;
                if (!ids) continue;

                const char *suffix = NULL;
                int role = -1; /* 0=train, 1=val, 2=test */
                if (klen > 6 && strcmp(key + klen - 6, "_train") == 0) {
                    suffix = key + klen - 6; role = 0;
                } else if (klen > 4 && strcmp(key + klen - 4, "_val") == 0) {
                    suffix = key + klen - 4; role = 1;
                } else if (klen > 5 && strcmp(key + klen - 5, "_test") == 0) {
                    suffix = key + klen - 5; role = 2;
                }

                if (role >= 0 && suffix) {
                    char base[32];
                    size_t blen = (size_t)(suffix - key);
                    if (blen >= sizeof(base)) blen = sizeof(base) - 1;
                    memcpy(base, key, blen);
                    base[blen] = '\0';

                    ac_split_t *sp = find_or_create_split(meta, base);
                    if (sp) {
                        if (role == 0) { free(sp->train_ids); sp->train_ids = ids; sp->n_train = count; }
                        else if (role == 1) { free(sp->val_ids); sp->val_ids = ids; sp->n_val = count; }
                        else { free(sp->test_ids); sp->test_ids = ids; sp->n_test = count; }
                    } else {
                        free(ids);
                    }
                } else {
                    free(ids);
                }
                continue;
            }
        }
        p = q2 + 1;
    }

    free(buf);
    return (meta->n_splits > 0) ? AC_OK : AC_ERR_PARSE;
}

ac_status_t ac_meta_load_dir(ac_dataset_meta_t *meta, const char *meta_dir) {
    if (!meta || !meta_dir) return AC_ERR_INVALID;
    ac_meta_init(meta);

    char p_force[AC_PATH_MAX], p_geo[AC_PATH_MAX], p_man[AC_PATH_MAX];
    snprintf(p_force, sizeof(p_force), "%s\\force_mom_all.csv", meta_dir);
    snprintf(p_geo,   sizeof(p_geo),   "%s\\geo_parameters_all.csv", meta_dir);
    snprintf(p_man,   sizeof(p_man),   "%s\\manifest.json", meta_dir);

    ac_status_t st = ac_meta_load_force_csv(meta, p_force);
    if (st != AC_OK) return st;
    st = ac_meta_load_geo_csv(meta, p_geo);
    if (st != AC_OK) return st;
    st = ac_meta_load_manifest_json(meta, p_man);
    return st;
}

const ac_split_t *ac_meta_find_split(const ac_dataset_meta_t *meta, const char *name) {
    if (!meta || !name) return NULL;
    for (int i = 0; i < meta->n_splits; ++i) {
        if (strcmp(meta->splits[i].name, name) == 0) {
            return &meta->splits[i];
        }
    }
    return NULL;
}
