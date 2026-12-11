#include "aerocore/report.h"

#include <stdio.h>
#include <stdlib.h>

static void write_ascii_scalar(FILE *fp, const char *name, const float *arr, int n) {
    fprintf(fp, "        <DataArray type=\"Float32\" Name=\"%s\" format=\"ascii\">\n          ", name);
    for (int i = 0; i < n; ++i) {
        fprintf(fp, "%.6g%s", arr[i], ((i + 1) % 8 == 0) ? "\n          " : " ");
    }
    fprintf(fp, "\n        </DataArray>\n");
}

ac_status_t ac_vtp_write_adjoint_result(
    const char *path,
    const ac_surface_t *baseline,
    const ac_adjoint_result_t *adj
) {
    if (!path || !baseline || !adj) return AC_ERR_INVALID;
    FILE *fp = fopen(path, "w");
    if (!fp) return AC_ERR_IO;

    int N = baseline->n_points;
    fprintf(fp, "<?xml version=\"1.0\"?>\n");
    fprintf(fp, "<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\">\n");
    fprintf(fp, "  <PolyData>\n");
    fprintf(fp, "    <Piece NumberOfPoints=\"%d\" NumberOfVerts=\"%d\" NumberOfLines=\"0\" NumberOfStrips=\"0\" NumberOfPolys=\"0\">\n", N, N);

    /* PointData: Cp GT, Cp Pred, Cp Error, Adjoint Normal Sensitivity, Morph Displacement [mm], Delta Cp */
    fprintf(fp, "      <PointData Scalars=\"Adjoint_Sens_Normal\" Vectors=\"Morph_Vector_mm\">\n");
    write_ascii_scalar(fp, "Cp_GroundTruth",        baseline->cp,            N);
    write_ascii_scalar(fp, "Cp_Predicted_Baseline", adj->cp_baseline,        N);
    write_ascii_scalar(fp, "Cp_Predicted_Morphed",  adj->cp_morphed,         N);
    write_ascii_scalar(fp, "Adjoint_Sens_Normal",   adj->sens_normal_smooth, N);
    write_ascii_scalar(fp, "Morph_Displacement_mm", adj->disp_normal_mm,     N);
    write_ascii_scalar(fp, "Patch_Area_m2",         baseline->area,          N);

    fprintf(fp, "        <DataArray type=\"Float32\" Name=\"Cp_Error\" format=\"ascii\">\n          ");
    for (int i = 0; i < N; ++i) {
        fprintf(fp, "%.6g%s", adj->cp_baseline[i] - baseline->cp[i], ((i + 1) % 8 == 0) ? "\n          " : " ");
    }
    fprintf(fp, "\n        </DataArray>\n");

    fprintf(fp, "        <DataArray type=\"Float32\" Name=\"Delta_Cp_Morph\" format=\"ascii\">\n          ");
    for (int i = 0; i < N; ++i) {
        fprintf(fp, "%.6g%s", adj->cp_morphed[i] - adj->cp_baseline[i], ((i + 1) % 8 == 0) ? "\n          " : " ");
    }
    fprintf(fp, "\n        </DataArray>\n");

    fprintf(fp, "        <DataArray type=\"Float32\" Name=\"Morph_Vector_mm\" NumberOfComponents=\"3\" format=\"ascii\">\n");
    for (int i = 0; i < N; ++i) {
        float d = adj->disp_normal_mm[i];
        fprintf(fp, "          %.5g %.5g %.5g\n", d * baseline->nx[i], d * baseline->ny[i], d * baseline->nz[i]);
    }
    fprintf(fp, "        </DataArray>\n");
    fprintf(fp, "      </PointData>\n");

    /* Points (baseline 3D surface coordinates) */
    fprintf(fp, "      <Points>\n");
    fprintf(fp, "        <DataArray type=\"Float32\" NumberOfComponents=\"3\" format=\"ascii\">\n");
    for (int i = 0; i < N; ++i) {
        fprintf(fp, "          %.6g %.6g %.6g\n", baseline->px[i], baseline->py[i], baseline->pz[i]);
    }
    fprintf(fp, "        </DataArray>\n");
    fprintf(fp, "      </Points>\n");

    /* Verts so ParaView renders every point directly with glyph/point-gaussian */
    fprintf(fp, "      <Verts>\n");
    fprintf(fp, "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n          ");
    for (int i = 0; i < N; ++i) {
        fprintf(fp, "%d%s", i, ((i + 1) % 16 == 0) ? "\n          " : " ");
    }
    fprintf(fp, "\n        </DataArray>\n");
    fprintf(fp, "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n          ");
    for (int i = 1; i <= N; ++i) {
        fprintf(fp, "%d%s", i, (i % 16 == 0) ? "\n          " : " ");
    }
    fprintf(fp, "\n        </DataArray>\n");
    fprintf(fp, "      </Verts>\n");

    fprintf(fp, "    </Piece>\n  </PolyData>\n</VTKFile>\n");
    fclose(fp);
    return AC_OK;
}
