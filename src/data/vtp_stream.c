#include "aerocore/data.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* --------------------------------------------------------------------------
 * Fast Bare-C NumPy .npy v1/v2 Reader (1D Little-Endian Float32 / Float64)
 * -------------------------------------------------------------------------- */
ac_status_t ac_npy_load_f32_1d(const char *path, float **out_data, size_t *out_count) {
    if (!path || !out_data || !out_count) return AC_ERR_INVALID;
    *out_data = NULL;
    *out_count = 0;

    FILE *fp = fopen(path, "rb");
    if (!fp) return AC_ERR_IO;

    uint8_t magic[10];
    if (fread(magic, 1, 10, fp) != 10 ||
        magic[0] != 0x93 || memcmp(magic + 1, "NUMPY", 5) != 0) {
        fclose(fp);
        return AC_ERR_PARSE;
    }

    uint32_t hdr_len = 0;
    if (magic[6] == 1) {
        hdr_len = (uint32_t)magic[8] | ((uint32_t)magic[9] << 8u);
    } else if (magic[6] == 2 || magic[6] == 3) {
        uint8_t extra[2];
        if (fread(extra, 1, 2, fp) != 2) {
            fclose(fp);
            return AC_ERR_PARSE;
        }
        hdr_len = (uint32_t)magic[8] | ((uint32_t)magic[9] << 8u) |
                  ((uint32_t)extra[0] << 16u) | ((uint32_t)extra[1] << 24u);
    } else {
        fclose(fp);
        return AC_ERR_PARSE;
    }

    if (hdr_len > 65536) {
        fclose(fp);
        return AC_ERR_PARSE;
    }

    char *hdr = (char *)malloc((size_t)hdr_len + 1);
    if (!hdr) {
        fclose(fp);
        return AC_ERR_ALLOC;
    }
    if (fread(hdr, 1, hdr_len, fp) != hdr_len) {
        free(hdr);
        fclose(fp);
        return AC_ERR_IO;
    }
    hdr[hdr_len] = '\0';

    const char *sh = strstr(hdr, "'shape'");
    if (!sh) sh = strstr(hdr, "\"shape\"");
    if (!sh) { free(hdr); fclose(fp); return AC_ERR_PARSE; }
    const char *lp = strchr(sh, '(');
    if (!lp) { free(hdr); fclose(fp); return AC_ERR_PARSE; }
    unsigned long long n_elems = strtoull(lp + 1, NULL, 10);
    int is_f64 = (strstr(hdr, "<f8") != NULL);
    free(hdr);

    if (n_elems == 0 || n_elems > 200000000ULL) {
        fclose(fp);
        return AC_ERR_PARSE;
    }

    float *arr = (float *)malloc((size_t)n_elems * sizeof(float));
    if (!arr) {
        fclose(fp);
        return AC_ERR_ALLOC;
    }

    if (!is_f64) {
        if (fread(arr, sizeof(float), (size_t)n_elems, fp) != (size_t)n_elems) {
            free(arr);
            fclose(fp);
            return AC_ERR_IO;
        }
    } else {
        double *tmp = (double *)malloc((size_t)n_elems * sizeof(double));
        if (!tmp) {
            free(arr);
            fclose(fp);
            return AC_ERR_ALLOC;
        }
        size_t got = fread(tmp, sizeof(double), (size_t)n_elems, fp);
        for (size_t i = 0; i < got; ++i) arr[i] = (float)tmp[i];
        free(tmp);
        if (got != (size_t)n_elems) {
            free(arr);
            fclose(fp);
            return AC_ERR_IO;
        }
    }

    fclose(fp);
    *out_data = arr;
    *out_count = (size_t)n_elems;
    return AC_OK;
}

/* --------------------------------------------------------------------------
 * Streaming Base64 Decoder for Uncompressed VTK XML PolyData (.vtp)
 * -------------------------------------------------------------------------- */
static const int8_t B64_LUT[256] = {
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
    52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
    -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
    15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
    -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
    41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
};

static int extract_xml_attr(const char *tag, const char *attr, char *out, size_t out_sz) {
    char pat1[64], pat2[64];
    snprintf(pat1, sizeof(pat1), "%s='", attr);
    snprintf(pat2, sizeof(pat2), "%s=\"", attr);
    const char *p = strstr(tag, pat1);
    char quote = '\'';
    if (!p) { p = strstr(tag, pat2); quote = '"'; }
    if (!p) return 0;
    p += strlen(attr) + 2;
    const char *end = strchr(p, quote);
    if (!end) return 0;
    size_t n = (size_t)(end - p);
    if (n >= out_sz) n = out_sz - 1;
    memcpy(out, p, n);
    out[n] = '\0';
    return 1;
}

typedef struct {
    FILE    *fp;
    uint8_t *buf;
    size_t   cap;
    size_t   pos;
    size_t   len;
} stream_reader_t;

static int sr_init(stream_reader_t *sr, FILE *fp, size_t cap) {
    sr->fp = fp;
    sr->buf = (uint8_t *)malloc(cap);
    sr->cap = cap;
    sr->pos = 0;
    sr->len = 0;
    return sr->buf != NULL;
}

static void sr_free(stream_reader_t *sr) {
    free(sr->buf);
    sr->buf = NULL;
}

static inline int sr_getc(stream_reader_t *sr) {
    if (sr->pos >= sr->len) {
        sr->len = fread(sr->buf, 1, sr->cap, sr->fp);
        sr->pos = 0;
        if (sr->len == 0) return EOF;
    }
    return (int)sr->buf[sr->pos++];
}

static int sr_next_tag(stream_reader_t *sr, char *tag_buf, size_t tag_cap) {
    int c;
    while ((c = sr_getc(sr)) != EOF) {
        if (c == '<') break;
    }
    if (c == EOF) return 0;
    size_t n = 0;
    tag_buf[n++] = '<';
    while ((c = sr_getc(sr)) != EOF) {
        if (n + 2 < tag_cap) tag_buf[n++] = (char)c;
        if (c == '>') break;
    }
    tag_buf[n] = '\0';
    return 1;
}

static ac_status_t sr_decode_b64_array(
    stream_reader_t *sr,
    int header_bytes,
    int want_store,
    uint8_t **out_bytes,
    size_t *out_len
) {
    if (out_bytes) *out_bytes = NULL;
    if (out_len) *out_len = 0;

    uint8_t hdr_buf[8] = {0};
    int hdr_filled = 0;
    uint64_t expected_bytes = 0;
    uint8_t *dst = NULL;
    size_t written = 0;

    uint32_t acc = 0;
    int vals_in_q = 0;
    int pad = 0;
    int c;

    while ((c = sr_getc(sr)) != EOF) {
        if (c == '<') {
            if (sr->pos > 0) sr->pos--;
            break;
        }
        int8_t v = B64_LUT[(uint8_t)c];
        if (v == -1) continue;
        if (v == -2) {
            acc <<= 6u;
            pad++;
            vals_in_q++;
        } else {
            acc = (acc << 6u) | (uint32_t)v;
            vals_in_q++;
        }

        if (vals_in_q == 4) {
            uint8_t out3[3];
            out3[0] = (uint8_t)((acc >> 16u) & 0xFFu);
            out3[1] = (uint8_t)((acc >> 8u)  & 0xFFu);
            out3[2] = (uint8_t)(acc & 0xFFu);
            int n_out = 3 - pad;

            for (int k = 0; k < n_out; ++k) {
                if (hdr_filled < header_bytes) {
                    hdr_buf[hdr_filled++] = out3[k];
                    if (hdr_filled == header_bytes) {
                        if (header_bytes == 8) {
                            memcpy(&expected_bytes, hdr_buf, 8);
                        } else {
                            uint32_t u32 = 0;
                            memcpy(&u32, hdr_buf, 4);
                            expected_bytes = (uint64_t)u32;
                        }
                        if (want_store && expected_bytes > 0) {
                            if (expected_bytes > 2ULL * 1024ULL * 1024ULL * 1024ULL) {
                                return AC_ERR_PARSE;
                            }
                            dst = (uint8_t *)malloc((size_t)expected_bytes);
                            if (!dst) return AC_ERR_ALLOC;
                        }
                    }
                } else if (want_store && dst && written < (size_t)expected_bytes) {
                    dst[written++] = out3[k];
                }
            }
            acc = 0;
            vals_in_q = 0;
            pad = 0;
        }
    }

    if (want_store && out_bytes && out_len) {
        *out_bytes = dst;
        *out_len = written;
    } else {
        free(dst);
    }
    return AC_OK;
}

static int is_pressure_field(const char *name) {
    return (strcmp(name, "pMeanTrim") == 0 || strcmp(name, "pMean") == 0 ||
            strcmp(name, "Cp") == 0 || strcmp(name, "cp") == 0 || strcmp(name, "p") == 0);
}

static int is_shear_field(const char *name) {
    return (strcmp(name, "wallShearStressMeanTrim") == 0 ||
            strcmp(name, "wallShearStressMean") == 0 ||
            strcmp(name, "wallShearStress") == 0 ||
            strcmp(name, "Cf") == 0);
}

static inline int64_t get_idx(const uint8_t *buf, int is_i64, size_t k) {
    if (is_i64) {
        int64_t v;
        memcpy(&v, buf + k * 8, 8);
        return v;
    } else {
        int32_t v;
        memcpy(&v, buf + k * 4, 4);
        return (int64_t)v;
    }
}

/* --------------------------------------------------------------------------
 * Exact Conservative 3D Spatial Macro-Patch Hash Table
 * Aggregates ALL 8.83M OpenFOAM faces into K conservative spatial surface
 * macro-patches preserving area-weighted centroids, projected area vectors
 * S_v = sum(A_f * n_f), curvature proxy (1 - |S_v|/A_wet), and exact mean Cp/Cf.
 * -------------------------------------------------------------------------- */
typedef struct {
    uint64_t key;
    uint32_t count;
    double   area_wet;
    double   sx, sy, sz;     /* Projected area vector sum(A_f * n_f) */
    double   cx, cy, cz;     /* Area-weighted centroid sum(A_f * x_f) */
    double   cp_sum;         /* Area-weighted Cp sum(A_f * Cp_f) */
    double   tx_sum, ty_sum, tz_sum;
} voxel_acc_t;

static inline uint64_t hash64(uint64_t x) {
    x ^= x >> 33u;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33u;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33u;
    return x;
}

static inline uint64_t make_voxel_key(int ix, int iy, int iz, int orient_bin) {
    /* Quantize spatial cell + coarse normal octant (0..5) so opposite sides of thin
     * panels (mirrors, underbody splitter, wheel arches) NEVER cancel normals! */
    uint64_t ux = (uint64_t)((uint32_t)(ix + 32768) & 0xFFFFu);
    uint64_t uy = (uint64_t)((uint32_t)(iy + 32768) & 0xFFFFu);
    uint64_t uz = (uint64_t)((uint32_t)(iz + 32768) & 0xFFFFu);
    uint64_t uo = (uint64_t)(orient_bin & 7);
    uint64_t k  = (uo << 48u) | (ux << 32u) | (uy << 16u) | uz;
    return (k == 0) ? 1ULL : k;
}

static inline int normal_dominant_axis(double nx, double ny, double nz) {
    double ax = fabs(nx), ay = fabs(ny), az = fabs(nz);
    if (ax >= ay && ax >= az) return (nx >= 0.0) ? 0 : 1;
    if (ay >= ax && ay >= az) return (ny >= 0.0) ? 2 : 3;
    return (nz >= 0.0) ? 4 : 5;
}

static int cmp_voxel_spatial(const void *a, const void *b) {
    const voxel_acc_t *va = (const voxel_acc_t *)a;
    const voxel_acc_t *vb = (const voxel_acc_t *)b;
    /* Canonical spatial ordering (x -> y -> z) so patch indices align across cars! */
    double xa = va->cx / va->area_wet, xb = vb->cx / vb->area_wet;
    if (xa < xb) return -1;
    if (xa > xb) return 1;
    double ya = va->cy / va->area_wet, yb = vb->cy / vb->area_wet;
    if (ya < yb) return -1;
    if (ya > yb) return 1;
    return 0;
}

static int cmp_voxel_area_desc(const void *a, const void *b) {
    const voxel_acc_t *va = (const voxel_acc_t *)a;
    const voxel_acc_t *vb = (const voxel_acc_t *)b;
    if (va->area_wet > vb->area_wet) return -1;
    if (va->area_wet < vb->area_wet) return 1;
    return 0;
}

ac_status_t ac_vtp_stream_parse_to_surface(
    const char *vtp_path,
    const char *area_npy_path,
    const ac_run_meta_t *run_meta,
    int32_t target_points,
    uint64_t seed,
    ac_surface_t *out_surf
) {
    (void)seed;
    if (!vtp_path || !run_meta || !out_surf || target_points <= 0) return AC_ERR_INVALID;

    FILE *fp = fopen(vtp_path, "rb");
    if (!fp) return AC_ERR_IO;

    stream_reader_t sr;
    if (!sr_init(&sr, fp, 4 * 1024 * 1024)) {
        fclose(fp);
        return AC_ERR_ALLOC;
    }

    int header_bytes = 8;
    int64_t n_pts = 0, n_polys = 0;
    int in_points = 0, in_polys = 0, in_celldata = 0, in_pointdata = 0;

    float   *pts = NULL;
    uint8_t *conn_raw = NULL; int conn_i64 = 0; size_t conn_bytes = 0;
    uint8_t *offs_raw = NULL; int offs_i64 = 0; size_t offs_bytes = 0;
    float   *p_arr = NULL;    int p_on_cells = 1; int p_is_cp = 0;
    float   *tau_arr = NULL;  int tau_on_cells = 1;

    char tag[2048];
    ac_status_t st = AC_OK;

    while (sr_next_tag(&sr, tag, sizeof(tag))) {
        if (strncmp(tag, "<VTKFile", 8) == 0) {
            char ht[32] = {0};
            if (extract_xml_attr(tag, "header_type", ht, sizeof(ht)) && strcmp(ht, "UInt32") == 0) {
                header_bytes = 4;
            }
            char comp[64] = {0};
            if (extract_xml_attr(tag, "compressor", comp, sizeof(comp)) && comp[0] != '\0') {
                st = AC_ERR_PARSE;
                break;
            }
        } else if (strncmp(tag, "<Piece", 6) == 0) {
            char s1[32] = {0}, s2[32] = {0};
            if (extract_xml_attr(tag, "NumberOfPoints", s1, sizeof(s1))) n_pts = strtoll(s1, NULL, 10);
            if (extract_xml_attr(tag, "NumberOfPolys",  s2, sizeof(s2))) n_polys = strtoll(s2, NULL, 10);
        } else if (strncmp(tag, "<Points", 7) == 0)      { in_points = 1; }
        else if (strncmp(tag, "</Points", 8) == 0)       { in_points = 0; }
        else if (strncmp(tag, "<Polys", 6) == 0)         { in_polys = 1; }
        else if (strncmp(tag, "</Polys", 7) == 0)        { in_polys = 0; }
        else if (strncmp(tag, "<CellData", 9) == 0)      { in_celldata = 1; }
        else if (strncmp(tag, "</CellData", 10) == 0)    { in_celldata = 0; }
        else if (strncmp(tag, "<PointData", 10) == 0)    { in_pointdata = 1; }
        else if (strncmp(tag, "</PointData", 11) == 0)   { in_pointdata = 0; }
        else if (strncmp(tag, "<DataArray", 10) == 0) {
            char name[64] = {0}, type[32] = {0}, fmt[32] = {0};
            extract_xml_attr(tag, "Name", name, sizeof(name));
            extract_xml_attr(tag, "type", type, sizeof(type));
            extract_xml_attr(tag, "format", fmt, sizeof(fmt));
            if (strcmp(fmt, "binary") != 0) continue;

            int is_i64 = (strcmp(type, "Int64") == 0 || strcmp(type, "UInt64") == 0);
            int is_f64 = (strcmp(type, "Float64") == 0);

            int want = 0, slot = 0;
            if (in_points && !pts) { want = 1; slot = 1; }
            else if (in_polys && strcmp(name, "connectivity") == 0 && !conn_raw) { want = 1; slot = 2; }
            else if (in_polys && strcmp(name, "offsets") == 0 && !offs_raw)      { want = 1; slot = 3; }
            else if ((in_celldata || in_pointdata) && is_pressure_field(name) && !p_arr) {
                want = 1; slot = 4; p_on_cells = in_celldata;
                p_is_cp = (strcmp(name, "Cp") == 0 || strcmp(name, "cp") == 0);
            } else if ((in_celldata || in_pointdata) && is_shear_field(name) && !tau_arr) {
                want = 1; slot = 5; tau_on_cells = in_celldata;
            }

            uint8_t *raw = NULL;
            size_t rlen = 0;
            st = sr_decode_b64_array(&sr, header_bytes, want, &raw, &rlen);
            if (st != AC_OK) break;

            if (want && raw) {
                if (slot == 1) {
                    if (is_f64) {
                        size_t nf = rlen / 8;
                        pts = (float *)malloc(nf * sizeof(float));
                        double *d = (double *)raw;
                        if (pts) for (size_t i = 0; i < nf; ++i) pts[i] = (float)d[i];
                        free(raw);
                    } else pts = (float *)raw;
                } else if (slot == 2) { conn_raw = raw; conn_i64 = is_i64; conn_bytes = rlen; }
                else if (slot == 3)   { offs_raw = raw; offs_i64 = is_i64; offs_bytes = rlen; }
                else if (slot == 4) {
                    if (is_f64) {
                        size_t nf = rlen / 8;
                        p_arr = (float *)malloc(nf * sizeof(float));
                        double *d = (double *)raw;
                        if (p_arr) for (size_t i = 0; i < nf; ++i) p_arr[i] = (float)d[i];
                        free(raw);
                    } else p_arr = (float *)raw;
                } else if (slot == 5) {
                    if (is_f64) {
                        size_t nf = rlen / 8;
                        tau_arr = (float *)malloc(nf * sizeof(float));
                        double *d = (double *)raw;
                        if (tau_arr) for (size_t i = 0; i < nf; ++i) tau_arr[i] = (float)d[i];
                        free(raw);
                    } else tau_arr = (float *)raw;
                }
            }
        }
    }

    sr_free(&sr);
    fclose(fp);

    if (st != AC_OK || !pts || !conn_raw || !offs_raw || n_pts <= 0 || n_polys <= 0) {
        free(pts); free(conn_raw); free(offs_raw); free(p_arr); free(tau_arr);
        return (st != AC_OK) ? st : AC_ERR_PARSE;
    }

    float *npy_areas = NULL;
    size_t npy_count = 0;
    if (area_npy_path && ac_file_exists(area_npy_path)) {
        if (ac_npy_load_f32_1d(area_npy_path, &npy_areas, &npy_count) != AC_OK ||
            (int64_t)npy_count != n_polys) {
            free(npy_areas);
            npy_areas = NULL;
        }
    }

    size_t n_conn_max = conn_bytes / (conn_i64 ? 8u : 4u);
    size_t n_offs_max = offs_bytes / (offs_i64 ? 8u : 4u);
    int64_t n_faces = (n_polys < (int64_t)n_offs_max) ? n_polys : (int64_t)n_offs_max;

    const double q_kin = 0.5 * (double)AC_DRIVAER_U_INF * (double)AC_DRIVAER_U_INF;
    const double inv_q_kin = 1.0 / q_kin;

    /* Small mesh fast path (e.g. unit test cube where n_faces <= target_points) */
    int use_voxel_merge = (n_faces > (int64_t)target_points * 2);

    /* Open-addressing hash table for conservative 3D spatial macro-patches (~65K slots) */
    const size_t HT_CAP = 65536u;
    const size_t HT_MASK = HT_CAP - 1u;
    voxel_acc_t *ht = NULL;
    size_t n_voxels = 0;
    /* Pitch tuned so DrivAer car yields ~3.5k-5k voxels; any excess is merged (never dropped!) */
    double voxel_pitch = (target_points >= 3500) ? 0.092 : 0.130;
    double inv_pitch = 1.0 / voxel_pitch;

    if (use_voxel_merge) {
        ht = (voxel_acc_t *)calloc(HT_CAP, sizeof(voxel_acc_t));
        if (!ht) {
            free(pts); free(conn_raw); free(offs_raw); free(p_arr); free(tau_arr); free(npy_areas);
            return AC_ERR_ALLOC;
        }
    } else {
        st = ac_surface_alloc(out_surf, (int32_t)n_faces);
        if (st != AC_OK) {
            free(pts); free(conn_raw); free(offs_raw); free(p_arr); free(tau_arr); free(npy_areas);
            return st;
        }
    }

    double sum_area = 0.0;
    double fx_p_pos = 0.0, fz_p_pos = 0.0;
    double fx_t_pos = 0.0, fz_t_pos = 0.0;

    int64_t start = 0;
    int32_t direct_idx = 0;
    for (int64_t f = 0; f < n_faces; ++f) {
        int64_t end = get_idx(offs_raw, offs_i64, (size_t)f);
        if (end < start || (size_t)end > n_conn_max) { start = end; continue; }
        int64_t nv = end - start;
        if (nv < 3) { start = end; continue; }

        int64_t i0 = get_idx(conn_raw, conn_i64, (size_t)start);
        if (i0 < 0 || i0 >= n_pts) { start = end; continue; }
        double x0 = pts[3 * i0 + 0], y0 = pts[3 * i0 + 1], z0 = pts[3 * i0 + 2];
        double cx = x0, cy = y0, cz = z0;
        double nx = 0.0, ny = 0.0, nz = 0.0;

        for (int64_t j = 1; j < nv; ++j) {
            int64_t ij = get_idx(conn_raw, conn_i64, (size_t)(start + j));
            if (ij < 0 || ij >= n_pts) continue;
            cx += pts[3 * ij + 0]; cy += pts[3 * ij + 1]; cz += pts[3 * ij + 2];
            if (j + 1 < nv) {
                int64_t ik = get_idx(conn_raw, conn_i64, (size_t)(start + j + 1));
                if (ik < 0 || ik >= n_pts) continue;
                double ax = pts[3 * ij + 0] - x0, ay = pts[3 * ij + 1] - y0, az = pts[3 * ij + 2] - z0;
                double bx = pts[3 * ik + 0] - x0, by = pts[3 * ik + 1] - y0, bz = pts[3 * ik + 2] - z0;
                nx += 0.5 * (ay * bz - az * by);
                ny += 0.5 * (az * bx - ax * bz);
                nz += 0.5 * (ax * by - ay * bx);
            }
        }
        double inv_nv = 1.0 / (double)nv;
        cx *= inv_nv; cy *= inv_nv; cz *= inv_nv;

        double geom_area = sqrt(nx * nx + ny * ny + nz * nz);
        double area = npy_areas ? (double)npy_areas[f] : geom_area;
        if (geom_area > 1e-12) { nx /= geom_area; ny /= geom_area; nz /= geom_area; }
        else { nx = 0.0; ny = 0.0; nz = 1.0; }
        if (area <= 0.0) { start = end; continue; }
        sum_area += area;

        double pval = 0.0;
        if (p_arr) {
            if (p_on_cells) pval = (double)p_arr[f];
            else {
                for (int64_t j = 0; j < nv; ++j) {
                    int64_t ij = get_idx(conn_raw, conn_i64, (size_t)(start + j));
                    if (ij >= 0 && ij < n_pts) pval += (double)p_arr[ij];
                }
                pval *= inv_nv;
            }
        }
        double tx = 0.0, ty = 0.0, tz = 0.0;
        if (tau_arr) {
            if (tau_on_cells) {
                tx = (double)tau_arr[3 * f + 0];
                ty = (double)tau_arr[3 * f + 1];
                tz = (double)tau_arr[3 * f + 2];
            } else {
                for (int64_t j = 0; j < nv; ++j) {
                    int64_t ij = get_idx(conn_raw, conn_i64, (size_t)(start + j));
                    if (ij >= 0 && ij < n_pts) {
                        tx += (double)tau_arr[3 * ij + 0];
                        ty += (double)tau_arr[3 * ij + 1];
                        tz += (double)tau_arr[3 * ij + 2];
                    }
                }
                tx *= inv_nv; ty *= inv_nv; tz *= inv_nv;
            }
        }

        double cp_val = p_is_cp ? pval : (pval * inv_q_kin);
        double cfx = tx * inv_q_kin, cfy = ty * inv_q_kin, cfz = tz * inv_q_kin;

        fx_p_pos += cp_val * nx * area;
        fz_p_pos += cp_val * nz * area;
        fx_t_pos += cfx * area;
        fz_t_pos += cfz * area;

        if (use_voxel_merge) {
            int ix = (int)floor(cx * inv_pitch);
            int iy = (int)floor(cy * inv_pitch);
            int iz = (int)floor(cz * inv_pitch);
            int ob = normal_dominant_axis(nx, ny, nz);
            uint64_t key = make_voxel_key(ix, iy, iz, ob);
            size_t slot = (size_t)(hash64(key) & HT_MASK);
            for (size_t probe = 0; probe < HT_CAP; ++probe) {
                size_t idx = (slot + probe) & HT_MASK;
                if (ht[idx].key == 0) {
                    ht[idx].key = key;
                    n_voxels++;
                }
                if (ht[idx].key == key) {
                    ht[idx].count++;
                    ht[idx].area_wet += area;
                    ht[idx].sx += nx * area;
                    ht[idx].sy += ny * area;
                    ht[idx].sz += nz * area;
                    ht[idx].cx += cx * area;
                    ht[idx].cy += cy * area;
                    ht[idx].cz += cz * area;
                    ht[idx].cp_sum += cp_val * area;
                    ht[idx].tx_sum += cfx * area;
                    ht[idx].ty_sum += cfy * area;
                    ht[idx].tz_sum += cfz * area;
                    break;
                }
            }
        } else {
            out_surf->px[direct_idx] = (float)cx; out_surf->py[direct_idx] = (float)cy; out_surf->pz[direct_idx] = (float)cz;
            out_surf->nx[direct_idx] = (float)nx; out_surf->ny[direct_idx] = (float)ny; out_surf->nz[direct_idx] = (float)nz;
            out_surf->area[direct_idx] = (float)area;
            out_surf->curv[direct_idx] = (float)(1.0 - fabs(nz));
            out_surf->cp[direct_idx]   = (float)cp_val;
            out_surf->taux[direct_idx] = (float)cfx; out_surf->tauy[direct_idx] = (float)cfy; out_surf->tauz[direct_idx] = (float)cfz;
            direct_idx++;
        }

        start = end;
    }

    /* Detect outward normal orientation & static-Pa vs kinematic-m^2/s^2 pressure scaling */
    double cd_pos_norm = (-fx_p_pos + fx_t_pos) / (double)run_meta->a_ref;
    double cd_neg_norm = ( fx_p_pos - fx_t_pos) / (double)run_meta->a_ref;
    double sign = (cd_neg_norm > cd_pos_norm && cd_pos_norm < 0.0) ? -1.0 : 1.0;

    double raw_cd = (sign > 0.0) ? cd_pos_norm : cd_neg_norm;
    double raw_cl = (sign > 0.0) ? ((-fz_p_pos + fz_t_pos) / (double)run_meta->a_ref)
                                 : (( fz_p_pos - fz_t_pos) / (double)run_meta->a_ref);
    double p_scale = 1.0;
    if (!p_is_cp && run_meta->has_forces && run_meta->cd > 0.05f &&
        fabs(raw_cd / (double)run_meta->cd - (double)AC_DRIVAER_RHO) < 0.15) {
        p_scale = 1.0 / (double)AC_DRIVAER_RHO;
        raw_cd *= p_scale;
        raw_cl *= p_scale;
    }

    if (use_voxel_merge) {
        /* Compact non-empty voxels into dense array */
        voxel_acc_t *vlist = (voxel_acc_t *)malloc(n_voxels * sizeof(voxel_acc_t));
        if (!vlist) {
            free(ht); free(pts); free(conn_raw); free(offs_raw); free(p_arr); free(tau_arr); free(npy_areas);
            return AC_ERR_ALLOC;
        }
        size_t vc = 0;
        for (size_t i = 0; i < HT_CAP; ++i) {
            if (ht[i].key != 0 && ht[i].area_wet > 1e-12) vlist[vc++] = ht[i];
        }
        free(ht);

        /* Sort largest area voxels first; MERGE any excess small voxels (> target_points)
         * into their nearest spatial + same-orientation neighbor so ZERO faces are dropped! */
        qsort(vlist, vc, sizeof(voxel_acc_t), cmp_voxel_area_desc);
        size_t keep = (vc > (size_t)target_points) ? (size_t)target_points : vc;

        if (vc > keep) {
            /* Precompute kept centroids + orientation bins for fast exact merging */
            double *kx = (double *)malloc(keep * sizeof(double));
            double *ky = (double *)malloc(keep * sizeof(double));
            double *kz = (double *)malloc(keep * sizeof(double));
            uint8_t *ko = (uint8_t *)malloc(keep);
            for (size_t k = 0; k < keep; ++k) {
                double inv = 1.0 / vlist[k].area_wet;
                kx[k] = vlist[k].cx * inv; ky[k] = vlist[k].cy * inv; kz[k] = vlist[k].cz * inv;
                ko[k] = (uint8_t)((vlist[k].key >> 48u) & 7u);
            }
            for (size_t e = keep; e < vc; ++e) {
                double inv = 1.0 / vlist[e].area_wet;
                double ex = vlist[e].cx * inv, ey = vlist[e].cy * inv, ez = vlist[e].cz * inv;
                uint8_t eo = (uint8_t)((vlist[e].key >> 48u) & 7u);
                size_t best_k = 0;
                double best_d2 = 1e30;
                for (size_t k = 0; k < keep; ++k) {
                    if (ko[k] != eo) continue;
                    double dx = kx[k] - ex, dy = ky[k] - ey, dz = kz[k] - ez;
                    double d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < best_d2) { best_d2 = d2; best_k = k; }
                }
                vlist[best_k].count    += vlist[e].count;
                vlist[best_k].area_wet += vlist[e].area_wet;
                vlist[best_k].sx       += vlist[e].sx;
                vlist[best_k].sy       += vlist[e].sy;
                vlist[best_k].sz       += vlist[e].sz;
                vlist[best_k].cx       += vlist[e].cx;
                vlist[best_k].cy       += vlist[e].cy;
                vlist[best_k].cz       += vlist[e].cz;
                vlist[best_k].cp_sum   += vlist[e].cp_sum;
                vlist[best_k].tx_sum   += vlist[e].tx_sum;
                vlist[best_k].ty_sum   += vlist[e].ty_sum;
                vlist[best_k].tz_sum   += vlist[e].tz_sum;
            }
            free(kx); free(ky); free(kz); free(ko);
        }

        qsort(vlist, keep, sizeof(voxel_acc_t), cmp_voxel_spatial);

        st = ac_surface_alloc(out_surf, target_points);
        if (st != AC_OK) {
            free(vlist); free(pts); free(conn_raw); free(offs_raw); free(p_arr); free(tau_arr); free(npy_areas);
            return st;
        }

        for (int32_t k = 0; k < target_points; ++k) {
            const voxel_acc_t *v = &vlist[(k < (int32_t)keep) ? k : (int32_t)(keep - 1)];
            double inv_aw = 1.0 / v->area_wet;
            double sx = sign * v->sx, sy = sign * v->sy, sz = sign * v->sz;
            double s_mag = sqrt(sx * sx + sy * sy + sz * sz);
            double nx = (s_mag > 1e-12) ? (sx / s_mag) : 0.0;
            double ny = (s_mag > 1e-12) ? (sy / s_mag) : 0.0;
            double nz = (s_mag > 1e-12) ? (sz / s_mag) : 1.0;

            double eff_area = (k < (int32_t)keep) ? s_mag : 0.0;
            double curv_proxy = 1.0 - fmin(1.0, s_mag * inv_aw);

            out_surf->px[k]   = (float)(v->cx * inv_aw);
            out_surf->py[k]   = (float)(v->cy * inv_aw);
            out_surf->pz[k]   = (float)(v->cz * inv_aw);
            out_surf->nx[k]   = (float)nx;
            out_surf->ny[k]   = (float)ny;
            out_surf->nz[k]   = (float)nz;
            out_surf->area[k] = (float)eff_area;
            out_surf->curv[k] = (float)curv_proxy;
            out_surf->cp[k]   = (float)(v->cp_sum * inv_aw * p_scale);
            double shear_corr = (s_mag > 1e-12) ? (v->area_wet / s_mag) : 1.0;
            if (shear_corr > 4.0) shear_corr = 4.0;
            out_surf->taux[k] = (float)(sign * v->tx_sum * inv_aw * p_scale * shear_corr);
            out_surf->tauy[k] = (float)(sign * v->ty_sum * inv_aw * p_scale * shear_corr);
            out_surf->tauz[k] = (float)(sign * v->tz_sum * inv_aw * p_scale * shear_corr);
        }
        free(vlist);
    } else {
        for (int32_t k = 0; k < direct_idx; ++k) {
            out_surf->nx[k]   = (float)(sign * out_surf->nx[k]);
            out_surf->ny[k]   = (float)(sign * out_surf->ny[k]);
            out_surf->nz[k]   = (float)(sign * out_surf->nz[k]);
            out_surf->cp[k]   = (float)(p_scale * out_surf->cp[k]);
            out_surf->taux[k] = (float)(sign * p_scale * out_surf->taux[k]);
            out_surf->tauy[k] = (float)(sign * p_scale * out_surf->tauy[k]);
            out_surf->tauz[k] = (float)(sign * p_scale * out_surf->tauz[k]);
        }
    }

    out_surf->run_id = run_meta->run_id;
    out_surf->source = AC_SURF_SOURCE_DRIVAERML_VTP;
    out_surf->l_ref  = run_meta->l_ref;
    out_surf->a_ref  = run_meta->a_ref;
    memcpy(out_surf->cor, run_meta->cor, sizeof(out_surf->cor));
    out_surf->q_inf = AC_DRIVAER_Q_INF;
    out_surf->total_area = (float)sum_area;
    out_surf->cd_gt  = run_meta->has_forces ? run_meta->cd  : (float)raw_cd;
    out_surf->cl_gt  = run_meta->has_forces ? run_meta->cl  : (float)raw_cl;
    out_surf->clf_gt = run_meta->has_forces ? run_meta->clf : (float)(0.5 * raw_cl);
    out_surf->clr_gt = run_meta->has_forces ? run_meta->clr : (float)(0.5 * raw_cl);
    out_surf->cs_gt  = run_meta->has_forces ? run_meta->cs  : 0.0f;
    out_surf->cd_integrated_raw = (float)raw_cd;
    out_surf->cl_integrated_raw = (float)raw_cl;

    free(pts);
    free(conn_raw);
    free(offs_raw);
    free(p_arr);
    free(tau_arr);
    free(npy_areas);
    return AC_OK;
}
