#include "aerocore/data.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s (line %d)\n", msg, __LINE__); \
        return 1; \
    } \
} while (0)

/* Tiny Base64 encoder solely for self-contained unit test of the streaming VTP parser */
static void b64_encode_block(const uint8_t *in, size_t len, FILE *fp) {
    static const char T[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = ((uint32_t)in[i]) << 16u;
        int rem = (int)(len - i);
        if (rem > 1) v |= ((uint32_t)in[i + 1]) << 8u;
        if (rem > 2) v |= ((uint32_t)in[i + 2]);
        fputc(T[(v >> 18u) & 63u], fp);
        fputc(T[(v >> 12u) & 63u], fp);
        fputc((rem > 1) ? T[(v >> 6u) & 63u] : '=', fp);
        fputc((rem > 2) ? T[v & 63u] : '=', fp);
    }
}

static void write_vtp_b64_array(FILE *fp, const void *data, uint64_t nbytes) {
    uint8_t *tmp = (uint8_t *)malloc((size_t)(8 + nbytes));
    memcpy(tmp, &nbytes, 8);
    memcpy(tmp + 8, data, (size_t)nbytes);
    b64_encode_block(tmp, (size_t)(8 + nbytes), fp);
    free(tmp);
}

int main(void) {
    printf("=== AeroCore-C Phase 2 Data Engine Tests ===\n");

    /* 1. Synthetic metadata + surface generation + exact force-integration check */
    ac_dataset_meta_t meta;
    CHECK(ac_synth_populate_meta(&meta, 32, 42ULL) == AC_OK, "synth populate meta");
    CHECK(meta.n_valid_runs == 32, "32 valid synthetic runs");

    ac_surface_t s1, s2;
    CHECK(ac_synth_generate_surface(&meta.runs[1], meta.geo_mean, meta.geo_std, 1024, 42ULL, &s1) == AC_OK, "generate synth surface");
    ac_aero_forces_t f1;
    ac_surface_integrate_forces(&s1, NULL, NULL, NULL, NULL, &f1);
    printf("[Synth Force Check] Cd_gt=%.5f vs Cd_int=%.5f | Cl_gt=%.5f vs Cl_int=%.5f\n",
           s1.cd_gt, f1.cd, s1.cl_gt, f1.cl);
    CHECK(fabsf(f1.cd - s1.cd_gt) < 1e-4f, "exact synthetic Cd integration");
    CHECK(fabsf(f1.cl - s1.cl_gt) < 1e-4f, "exact synthetic Cl integration");

    /* 2. Binary .f1surf roundtrip on D:\Projects\F1N\build\tmp (zero C: usage) */
    ac_mkdir_p("D:\\Projects\\F1N\\build\\tmp");
    const char *surf_tmp = "D:\\Projects\\F1N\\build\\tmp\\unit_test.f1surf";
    CHECK(ac_surface_save(&s1, surf_tmp) == AC_OK, "save .f1surf");
    CHECK(ac_surface_load(&s2, surf_tmp) == AC_OK, "load .f1surf");
    CHECK(s2.n_points == s1.n_points && s2.run_id == s1.run_id, "f1surf header match");
    CHECK(fabsf(s2.cp[500] - s1.cp[500]) < 1e-6f && fabsf(s2.area[123] - s1.area[123]) < 1e-6f, "f1surf array match");
    ac_surface_free(&s1);
    ac_surface_free(&s2);
    ac_remove_file(surf_tmp);

    /* 3. Streaming Zero-Zlib Base64 VTP Parser test on analytic unit cube (exact drag = 2.0 on 1x1 face!) */
    const char *vtp_tmp = "D:\\Projects\\F1N\\build\\tmp\\unit_cube.vtp";
    FILE *fp = fopen(vtp_tmp, "wb");
    CHECK(fp != NULL, "create temp vtp");

    /* Two 1m x 1m vertical faces: front face (normal -X, Cp=+1.0 -> dFx=+1.0), rear face (normal +X, Cp=-0.5 -> dFx=+0.5) */
    float pts[8 * 3] = {
        0,0,0,  0,0,1,  0,1,1,  0,1,0, /* Front face: outward normal (-1,0,0) */
        1,0,0,  1,1,0,  1,1,1,  1,0,1  /* Rear face:  outward normal (+1,0,0) */
    };
    int32_t conn[8] = { 0,1,2,3,  4,5,6,7 };
    int32_t offs[2] = { 4, 8 };
    /* OpenFOAM kinematic pressure p/rho = Cp * (0.5 * U_inf^2) */
    float q_kin = 0.5f * AC_DRIVAER_U_INF * AC_DRIVAER_U_INF;
    float p_mean[2] = { 1.0f * q_kin, -0.5f * q_kin };
    float tau_mean[6] = { 0,0,0,  0,0,0 };

    fprintf(fp, "<?xml version='1.0'?>\n<VTKFile type='PolyData' version='0.1' byte_order='LittleEndian' header_type='UInt64'>\n");
    fprintf(fp, "<PolyData><Piece NumberOfPoints='8' NumberOfPolys='2'>\n");
    fprintf(fp, "<Points><DataArray type='Float32' Name='Points' NumberOfComponents='3' format='binary'>\n");
    write_vtp_b64_array(fp, pts, sizeof(pts));
    fprintf(fp, "\n</DataArray></Points>\n<Polys>\n");
    fprintf(fp, "<DataArray type='Int32' Name='connectivity' format='binary'>\n");
    write_vtp_b64_array(fp, conn, sizeof(conn));
    fprintf(fp, "\n</DataArray>\n<DataArray type='Int32' Name='offsets' format='binary'>\n");
    write_vtp_b64_array(fp, offs, sizeof(offs));
    fprintf(fp, "\n</DataArray>\n</Polys>\n<CellData>\n");
    fprintf(fp, "<DataArray type='Float32' Name='pMeanTrim' format='binary'>\n");
    write_vtp_b64_array(fp, p_mean, sizeof(p_mean));
    fprintf(fp, "\n</DataArray>\n<DataArray type='Float32' Name='wallShearStressMeanTrim' NumberOfComponents='3' format='binary'>\n");
    write_vtp_b64_array(fp, tau_mean, sizeof(tau_mean));
    fprintf(fp, "\n</DataArray>\n</CellData>\n</Piece></PolyData></VTKFile>\n");
    fclose(fp);

    ac_run_meta_t cube_meta;
    memset(&cube_meta, 0, sizeof(cube_meta));
    cube_meta.run_id = 1;
    cube_meta.a_ref = 1.0f;
    cube_meta.l_ref = 1.0f;

    ac_surface_t vtp_surf;
    CHECK(ac_vtp_stream_parse_to_surface(vtp_tmp, NULL, &cube_meta, 2, 42ULL, &vtp_surf) == AC_OK, "parse streaming VTP");
    printf("[VTP Unit Cube Check] total_area=%.4f (exp 2.0) | Cd_int=%.4f (exp 1.5000)\n",
           vtp_surf.total_area, vtp_surf.cd_integrated_raw);
    CHECK(fabsf(vtp_surf.total_area - 2.0f) < 1e-4f, "VTP area exact");
    CHECK(fabsf(vtp_surf.cd_integrated_raw - 1.5f) < 1e-4f, "VTP pressure force integration exact");
    ac_surface_free(&vtp_surf);
    ac_remove_file(vtp_tmp);

    /* 4. Live test of DrivAerML metadata fetch (~165 KB total onto D:\Projects\F1N\data\meta) */
    const char *meta_dir = "D:\\Projects\\F1N\\data\\meta";
    if (ac_drivaer_fetch_metadata(meta_dir, 1) == AC_OK) {
        ac_dataset_meta_t real_meta;
        CHECK(ac_meta_load_dir(&real_meta, meta_dir) == AC_OK, "load real DrivAerML metadata");
        printf("[Real DrivAerML Meta] Valid runs: %d | Splits loaded: %d\n",
               real_meta.n_valid_runs, real_meta.n_splits);
        CHECK(real_meta.n_valid_runs == 484, "all 484 public DrivAerML runs loaded");
        CHECK(real_meta.n_splits == 8, "all 8 official DrivAerML splits loaded");
        const ac_split_t *sc = ac_meta_find_split(&real_meta, "scarce");
        const ac_split_t *hd = ac_meta_find_split(&real_meta, "high_drag");
        CHECK(sc && sc->n_train == 67 && sc->n_test == 50, "official scarce split (67/34/50)");
        CHECK(hd && hd->n_train == 339 && hd->n_test == 97, "official high_drag OOD split (339/48/97)");
        ac_meta_free(&real_meta);
    } else {
        printf("[Meta] Network unavailable; skipped live 165 KB metadata download.\n");
    }

    ac_meta_free(&meta);
    printf("[PASS] All Phase 2 data engine tests passed.\n");
    return 0;
}
