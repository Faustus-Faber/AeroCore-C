#include "aerocore/tensor.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

struct ac_gpu_ctx {
    int            device_id;
    cublasHandle_t cublas;
};

extern "C" {

ac_status_t ac_gpu_ctx_create(ac_gpu_ctx_t **out_ctx, int device_id) {
    if (!out_ctx) return AC_ERR_INVALID;
    *out_ctx = NULL;

    cudaError_t ce = cudaSetDevice(device_id);
    if (ce != cudaSuccess) {
        fprintf(stderr, "[CUDA] cudaSetDevice(%d) failed: %s\n", device_id, cudaGetErrorString(ce));
        return AC_ERR_CUDA;
    }

    ac_gpu_ctx_t *ctx = (ac_gpu_ctx_t *)calloc(1, sizeof(ac_gpu_ctx_t));
    if (!ctx) return AC_ERR_ALLOC;
    ctx->device_id = device_id;

    cublasStatus_t cs = cublasCreate(&ctx->cublas);
    if (cs != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[cuBLAS] cublasCreate failed (%d)\n", (int)cs);
        free(ctx);
        return AC_ERR_CUDA;
    }
    /* Strict FP32 math mode for exact analytical vs finite-difference gradient precision */
    cublasSetMathMode(ctx->cublas, CUBLAS_DEFAULT_MATH);

    *out_ctx = ctx;
    return AC_OK;
}

void ac_gpu_ctx_destroy(ac_gpu_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->cublas) cublasDestroy(ctx->cublas);
    free(ctx);
}

ac_status_t ac_gpu_sync(ac_gpu_ctx_t *ctx) {
    (void)ctx;
    cudaError_t ce = cudaDeviceSynchronize();
    return (ce == cudaSuccess) ? AC_OK : AC_ERR_CUDA;
}

ac_status_t ac_gpu_mem_info(size_t *free_bytes, size_t *total_bytes) {
    size_t f = 0, t = 0;
    cudaError_t ce = cudaMemGetInfo(&f, &t);
    if (ce != cudaSuccess) return AC_ERR_CUDA;
    if (free_bytes)  *free_bytes = f;
    if (total_bytes) *total_bytes = t;
    return AC_OK;
}

float *ac_gpu_malloc_f32(size_t count) {
    if (count == 0) count = 1;
    float *ptr = NULL;
    if (cudaMalloc((void **)&ptr, count * sizeof(float)) != cudaSuccess) {
        return NULL;
    }
    return ptr;
}

void ac_gpu_free(void *ptr) {
    if (ptr) cudaFree(ptr);
}

ac_status_t ac_gpu_zero(float *d_ptr, size_t count) {
    if (!d_ptr || count == 0) return AC_OK;
    return (cudaMemset(d_ptr, 0, count * sizeof(float)) == cudaSuccess) ? AC_OK : AC_ERR_CUDA;
}

ac_status_t ac_gpu_h2d(float *d_dst, const float *h_src, size_t count) {
    if (!d_dst || !h_src || count == 0) return AC_ERR_INVALID;
    return (cudaMemcpy(d_dst, h_src, count * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess)
           ? AC_OK : AC_ERR_CUDA;
}

ac_status_t ac_gpu_d2h(float *h_dst, const float *d_src, size_t count) {
    if (!h_dst || !d_src || count == 0) return AC_ERR_INVALID;
    return (cudaMemcpy(h_dst, d_src, count * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess)
           ? AC_OK : AC_ERR_CUDA;
}

ac_status_t ac_gpu_d2d(float *d_dst, const float *d_src, size_t count) {
    if (!d_dst || !d_src || count == 0) return AC_ERR_INVALID;
    return (cudaMemcpy(d_dst, d_src, count * sizeof(float), cudaMemcpyDeviceToDevice) == cudaSuccess)
           ? AC_OK : AC_ERR_CUDA;
}

/* Row-major SGEMM via transposed col-major cuBLAS identity: C^T = op(B)^T * op(A)^T */
ac_status_t ac_gpu_sgemm(
    ac_gpu_ctx_t *ctx,
    int transA, int transB,
    int M, int N, int K,
    float alpha, const float *A, const float *B,
    float beta, float *C
) {
    if (!ctx || !A || !B || !C) return AC_ERR_INVALID;
    cublasOperation_t op_b = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_a = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
    int ldb = transB ? K : N;
    int lda = transA ? M : K;
    int ldc = N;

    cublasStatus_t cs = cublasSgemm(
        ctx->cublas,
        op_b, op_a,
        N, M, K,
        &alpha,
        B, ldb,
        A, lda,
        &beta,
        C, ldc
    );
    return (cs == CUBLAS_STATUS_SUCCESS) ? AC_OK : AC_ERR_CUDA;
}

} /* extern "C" */

/* ==========================================================================
 * Fused Bare-CUDA Kernels (Forward + Exact Analytical Backward)
 * Exported as C-linkage launcher functions for geotransolver.cu
 * ========================================================================== */

/* STRICT 100% 3D MESH-ONLY Surface Feature Encoder (ZERO CAD parameter leakage!)
 * Encodes 14 pure local+global mesh geometry channels + 6*B_f multi-scale Fourier channels:
 *   [0..2]  normalized (x, |y|, z)
 *   [3..5]  outward unit normal (nx, |ny|, nz)
 *   [6..7]  normalized patch area, local geometric curvature
 *   [8..13] relative position inside this car's own 3D mesh bounding box:
 *           (x - xmin)/L, (xmax - x)/L, |y|/halfW, (z - zmin)/H, (zmax - z)/H,
 *           and signed y (preserves asymmetry if any, zero-mean under Y-flip)
 *   [14..]  multi-scale Fourier positional encoding of (x, |y|, z) */
__global__ void k_encode_surface_features(
    int N, int B_f, int D_in,
    const float *px, const float *py, const float *pz,
    const float *nx, const float *ny, const float *nz,
    const float *area, const float *curv,
    const float *mesh_bbox, /* [6]: xmin, xmax, halfW, zmin, zmax, flip_y_sign */
    float inv_mean_area,
    float *F_in /* [N x D_in] */
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float *row = F_in + (size_t)i * D_in;
    float flip = mesh_bbox[5]; /* +1.0 or -1.0 */
    float py_f = py[i] * flip;
    float ny_f = ny[i] * flip;

    float x = (px[i] - 1.43f) * 0.48f;
    float y = py_f * 0.92f;
    float z = (pz[i] - 0.28f) * 1.15f;

    float xmin = mesh_bbox[0], xmax = mesh_bbox[1], halfW = mesh_bbox[2];
    float zmin = mesh_bbox[3], zmax = mesh_bbox[4];
    float invL = 1.0f / fmaxf(0.5f, xmax - xmin);
    float invW = 1.0f / fmaxf(0.2f, halfW);
    float invH = 1.0f / fmaxf(0.2f, zmax - zmin);

    float ux = 2.0f * (px[i] - xmin) * invL - 1.0f; /* [-1, +1] nose-to-tail canonical */
    float uy = fabsf(py_f) * invW;                  /* [ 0, +1] centerline-to-flank canonical */
    float uz = 2.0f * (pz[i] - zmin) * invH - 1.0f; /* [-1, +1] ground-to-roof canonical */

    row[0]  = x;
    row[1]  = fabsf(y);
    row[2]  = z;
    row[3]  = nx[i];
    row[4]  = fabsf(ny_f);
    row[5]  = nz[i];
    row[6]  = area[i] * inv_mean_area - 1.0f;
    row[7]  = curv[i];
    row[8]  = (px[i] - xmin) * invL;
    row[9]  = (xmax - px[i]) * invL;
    row[10] = uy;
    row[11] = (pz[i] - zmin) * invH;
    row[12] = (zmax - pz[i]) * invH;
    row[13] = y;

    /* Canonical car-relative Fourier harmonics (eliminates overhang/wheelbase phase aliasing!) */
    int off = 14;
    float freq = 1.0f;
    for (int b = 0; b < B_f; ++b) {
        row[off + 0] = sinf(freq * ux);
        row[off + 1] = cosf(freq * ux);
        row[off + 2] = sinf(freq * uy);
        row[off + 3] = cosf(freq * uy);
        row[off + 4] = sinf(freq * uz);
        row[off + 5] = cosf(freq * uz);
        off += 6;
        freq *= 1.8f;
    }
}

__global__ void k_encode_surface_features_bwd(
    int N, int B_f, int D_in,
    const float *px, const float *py, const float *pz,
    const float *mesh_bbox,
    const float *dF_in, /* [N x D_in] */
    float *dpx, float *dpy, float *dpz /* accumulated */
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const float *drow = dF_in + (size_t)i * D_in;
    float flip = mesh_bbox[5];
    float py_f = py[i] * flip;
    float sgn_y = (py_f >= 0.0f) ? 1.0f : -1.0f;

    float xmin = mesh_bbox[0], xmax = mesh_bbox[1], halfW = mesh_bbox[2];
    float zmin = mesh_bbox[3], zmax = mesh_bbox[4];
    float invL = 1.0f / fmaxf(0.5f, xmax - xmin);
    float invW = 1.0f / fmaxf(0.2f, halfW);
    float invH = 1.0f / fmaxf(0.2f, zmax - zmin);

    float ux = 2.0f * (px[i] - xmin) * invL - 1.0f;
    float uy = fabsf(py_f) * invW;
    float uz = 2.0f * (pz[i] - zmin) * invH - 1.0f;

    float gux = 0.0f, guy = 0.0f, guz = 0.0f;
    int off = 14;
    float freq = 1.0f;
    for (int b = 0; b < B_f; ++b) {
        float sx = sinf(freq * ux), cx = cosf(freq * ux);
        float sy = sinf(freq * uy), cy = cosf(freq * uy);
        float sz = sinf(freq * uz), cz = cosf(freq * uz);
        gux += freq * (drow[off + 0] * cx - drow[off + 1] * sx);
        guy += freq * (drow[off + 2] * cy - drow[off + 3] * sy);
        guz += freq * (drow[off + 4] * cz - drow[off + 5] * sz);
        off += 6;
        freq *= 1.8f;
    }

    /* Exact chain rule through world coords + canonical car-relative Fourier & bbox coords */
    dpx[i] += drow[0] * 0.48f + (drow[8] - drow[9] + 2.0f * gux) * invL;
    dpy[i] += flip * ((drow[1] * sgn_y + drow[13]) * 0.92f + (drow[10] + guy) * sgn_y * invW);
    dpz[i] += drow[2] * 1.15f + (drow[11] - drow[12] + 2.0f * guz) * invH;
}

__global__ void k_add_bias(float *Y, const float *b, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx >= total) return;
    Y[idx] += b[idx % cols];
}

__global__ void k_bias_grad(const float *dY, float *db, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float sum = 0.0f;
    for (int r = 0; r < rows; ++r) {
        sum += dY[(size_t)r * cols + c];
    }
    db[c] += sum;
}

/* Exact GELU (tanh approx) forward & backward */
__global__ void k_gelu_fwd(const float *X, float *Y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = X[i];
    const float c = 0.7978845608f; /* sqrt(2/pi) */
    float inner = c * (x + 0.044715f * x * x * x);
    Y[i] = 0.5f * x * (1.0f + tanhf(inner));
}

__global__ void k_gelu_bwd(const float *X, const float *dY, float *dX, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = X[i];
    const float c = 0.7978845608f;
    float inner = c * (x + 0.044715f * x * x * x);
    float t = tanhf(inner);
    float sech2 = 1.0f - t * t;
    float d_inner = c * (1.0f + 3.0f * 0.044715f * x * x);
    float deriv = 0.5f * (1.0f + t) + 0.5f * x * sech2 * d_inner;
    dX[i] = dY[i] * deriv;
}

/* Row-wise LayerNorm forward & backward (1 block per row or 1 thread per row for D <= 128) */
__global__ void k_layernorm_fwd(
    const float *X, const float *gamma, const float *beta,
    float *Y, float *mean_out, float *rstd_out,
    int rows, int D
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float *xr = X + (size_t)r * D;
    float *yr = Y + (size_t)r * D;

    float m = 0.0f;
    for (int d = 0; d < D; ++d) m += xr[d];
    m /= (float)D;

    float v = 0.0f;
    for (int d = 0; d < D; ++d) {
        float diff = xr[d] - m;
        v += diff * diff;
    }
    v /= (float)D;
    float rstd = rsqrtf(v + 1e-5f);
    mean_out[r] = m;
    rstd_out[r] = rstd;

    for (int d = 0; d < D; ++d) {
        float xhat = (xr[d] - m) * rstd;
        yr[d] = xhat * gamma[d] + beta[d];
    }
}

__global__ void k_layernorm_bwd_dx(
    const float *X, const float *gamma, const float *mean, const float *rstd,
    const float *dY, float *dX,
    int rows, int D, int accumulate
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float *xr  = X  + (size_t)r * D;
    const float *dyr = dY + (size_t)r * D;
    float *dxr       = dX + (size_t)r * D;
    float m = mean[r];
    float rs = rstd[r];

    float sum_dyg = 0.0f;
    float sum_dyg_xhat = 0.0f;
    for (int d = 0; d < D; ++d) {
        float xhat = (xr[d] - m) * rs;
        float dyg = dyr[d] * gamma[d];
        sum_dyg += dyg;
        sum_dyg_xhat += dyg * xhat;
    }
    float invD = 1.0f / (float)D;
    for (int d = 0; d < D; ++d) {
        float xhat = (xr[d] - m) * rs;
        float dyg = dyr[d] * gamma[d];
        float val = rs * (dyg - invD * sum_dyg - invD * xhat * sum_dyg_xhat);
        if (accumulate) dxr[d] += val;
        else dxr[d] = val;
    }
}

__global__ void k_layernorm_bwd_gb(
    const float *X, const float *mean, const float *rstd,
    const float *dY, float *dgamma, float *dbeta,
    int rows, int D
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float dg = 0.0f, db = 0.0f;
    for (int r = 0; r < rows; ++r) {
        float dy = dY[(size_t)r * D + d];
        float xhat = (X[(size_t)r * D + d] - mean[r]) * rstd[r];
        dg += dy * xhat;
        db += dy;
    }
    dgamma[d] += dg;
    dbeta[d]  += db;
}

/* Row-wise Softmax forward & backward (works for both [N x M] slices and [H*M x M] attention) */
__global__ void k_softmax_fwd(const float *X, float *P, int rows, int cols) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float *xr = X + (size_t)r * cols;
    float *pr = P + (size_t)r * cols;

    float mx = xr[0];
    for (int c = 1; c < cols; ++c) {
        if (xr[c] > mx) mx = xr[c];
    }
    float sum = 0.0f;
    for (int c = 0; c < cols; ++c) {
        float e = expf(xr[c] - mx);
        pr[c] = e;
        sum += e;
    }
    float inv = 1.0f / sum;
    for (int c = 0; c < cols; ++c) pr[c] *= inv;
}

__global__ void k_softmax_bwd(const float *P, const float *dP, float *dX, int rows, int cols) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float *pr  = P  + (size_t)r * cols;
    const float *dpr = dP + (size_t)r * cols;
    float *dxr       = dX + (size_t)r * cols;

    float dot = 0.0f;
    for (int c = 0; c < cols; ++c) dot += pr[c] * dpr[c];
    for (int c = 0; c < cols; ++c) dxr[c] = pr[c] * (dpr[c] - dot);
}

/* Physics Slice column normalization:
 * S_sum[m] = sum_i W[i, m] + 1e-5; Z[m, d] = Z_raw[m, d] / S_sum[m] */
__global__ void k_slice_colsum(const float *W, float *S_sum, int N, int M) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    float s = 1e-5f;
    for (int i = 0; i < N; ++i) s += W[(size_t)i * M + m];
    S_sum[m] = s;
}

__global__ void k_slice_norm_fwd(const float *Z_raw, const float *S_sum, float *Z, int M, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int m = idx / D;
    Z[idx] = Z_raw[idx] / S_sum[m];
}

__global__ void k_slice_norm_bwd(
    const float *dZ, const float *Z, const float *S_sum,
    float *dZ_raw, float *dS_sum,
    int M, int D
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    float inv_s = 1.0f / S_sum[m];
    float ds = 0.0f;
    for (int d = 0; d < D; ++d) {
        int idx = m * D + d;
        float dz = dZ[idx];
        dZ_raw[idx] = dz * inv_s;
        ds -= dz * Z[idx] * inv_s;
    }
    dS_sum[m] = ds;
}

__global__ void k_add_row_vec(float *A, const float *v, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;
    A[idx] += v[idx % cols];
}

/* Multi-Head Self-Attention on M physics tokens (M <= 64, tiny & exact!) */
__global__ void k_mha_scores_fwd(
    const float *Q, const float *K, float *Scores,
    int M, int D, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = H * M * M;
    if (idx >= total) return;
    int dh = D / H;
    int h = idx / (M * M);
    int rem = idx % (M * M);
    int i = rem / M;
    int j = rem % M;

    const float *qi = Q + i * D + h * dh;
    const float *kj = K + j * D + h * dh;
    float dot = 0.0f;
    for (int d = 0; d < dh; ++d) dot += qi[d] * kj[d];
    Scores[idx] = dot * rsqrtf((float)dh);
}

__global__ void k_mha_apply_fwd(
    const float *Attn, const float *V, float *Out,
    int M, int D, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int dh = D / H;
    int i = idx / D;
    int col = idx % D;
    int h = col / dh;
    int d_local = col % dh;

    const float *ai = Attn + (h * M + i) * M;
    float sum = 0.0f;
    for (int j = 0; j < M; ++j) {
        sum += ai[j] * V[j * D + h * dh + d_local];
    }
    Out[idx] = sum;
}

__global__ void k_mha_bwd_attn_v(
    const float *Attn, const float *V, const float *dOut,
    float *dAttn, float *dV,
    int M, int D, int H
) {
    int dh = D / H;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < H * M * M) {
        int h = idx / (M * M);
        int rem = idx % (M * M);
        int i = rem / M;
        int j = rem % M;
        float dot = 0.0f;
        for (int d = 0; d < dh; ++d) {
            dot += dOut[i * D + h * dh + d] * V[j * D + h * dh + d];
        }
        dAttn[idx] = dot;
    }
    if (idx < M * D) {
        int j = idx / D;
        int col = idx % D;
        int h = col / dh;
        int d_local = col % dh;
        float sum = 0.0f;
        for (int i = 0; i < M; ++i) {
            sum += Attn[(h * M + i) * M + j] * dOut[i * D + h * dh + d_local];
        }
        dV[idx] = sum;
    }
}

__global__ void k_mha_bwd_qk(
    const float *Q, const float *K, const float *dScores,
    float *dQ, float *dK,
    int M, int D, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int dh = D / H;
    float scale = rsqrtf((float)dh);
    int pos = idx / D;
    int col = idx % D;
    int h = col / dh;
    int d_local = col % dh;

    float dq = 0.0f;
    float dk = 0.0f;
    for (int j = 0; j < M; ++j) {
        dq += dScores[(h * M + pos) * M + j] * K[j * D + h * dh + d_local];
        dk += dScores[(h * M + j) * M + pos] * Q[j * D + h * dh + d_local];
    }
    dQ[idx] = dq * scale;
    dK[idx] = dk * scale;
}

/* GeoTransolver Residual + Geometry-Reinjection Gate:
 * H_mid[i, d] = H_in[i, d] + H_deslice[i, d] + gate[d] * G_emb[i, d] */
__global__ void k_geo_reinject_fwd(
    const float *H_in, const float *H_deslice, const float *G_emb, const float *gate,
    float *H_mid, int N, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * D) return;
    int d = idx % D;
    H_mid[idx] = H_in[idx] + H_deslice[idx] + gate[d] * G_emb[idx];
}

__global__ void k_geo_reinject_bwd_gate(
    const float *dH_mid, const float *G_emb, float *dgate, int N, int D
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float s = 0.0f;
    for (int i = 0; i < N; ++i) s += dH_mid[(size_t)i * D + d] * G_emb[(size_t)i * D + d];
    dgate[d] += s;
}

__global__ void k_geo_reinject_bwd_gemb(
    const float *dH_mid, const float *gate, float *dG_emb, int N, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * D) return;
    dG_emb[idx] += dH_mid[idx] * gate[idx % D];
}

__global__ void k_vec_add(const float *A, const float *B, float *C, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) C[i] = A[i] + B[i];
}

__global__ void k_vec_add_inplace(float *A, const float *B, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) A[i] += B[i];
}

/* Differentiable Physics Surface Force Integration (GPU):
 * Y_surf [N x 4] = [Cp, Cfx, Cfy, Cfz]
 * Computes scalars [Cd, Cl, Clf, Clr, Cs, Cm] on GPU (single block reduction for determinism!) */
__global__ void k_force_integrate_fwd(
    int N,
    const float *Y_surf,
    const float *px, const float *pz,
    const float *nx, const float *ny, const float *nz,
    const float *area,
    float a_ref, float l_ref, float cor_x, float cor_z,
    float *out_forces /* [6]: Cd, Cl, Clf, Clr, Cs, Cm */
) {
    __shared__ double s_fx[256], s_fy[256], s_fz[256], s_my[256];
    int tid = threadIdx.x;
    double fx = 0.0, fy = 0.0, fz = 0.0, my = 0.0;

    for (int i = tid; i < N; i += blockDim.x) {
        double a  = (double)area[i];
        double cp = (double)Y_surf[4 * i + 0];
        /* Network outputs 100*Cf so shear matches O(1) Cp scale; convert back to physical Cf */
        double tx = (double)Y_surf[4 * i + 1] * 0.01;
        double ty = (double)Y_surf[4 * i + 2] * 0.01;
        double tz = (double)Y_surf[4 * i + 3] * 0.01;
        double dfx = (-cp * (double)nx[i] + tx) * a;
        double dfy = (-cp * (double)ny[i] + ty) * a;
        double dfz = (-cp * (double)nz[i] + tz) * a;
        fx += dfx;
        fy += dfy;
        fz += dfz;
        my += ((double)pz[i] - (double)cor_z) * dfx - ((double)px[i] - (double)cor_x) * dfz;
    }
    s_fx[tid] = fx; s_fy[tid] = fy; s_fz[tid] = fz; s_my[tid] = my;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_fx[tid] += s_fx[tid + stride];
            s_fy[tid] += s_fy[tid + stride];
            s_fz[tid] += s_fz[tid + stride];
            s_my[tid] += s_my[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        double inv_a = 1.0 / (double)a_ref;
        double inv_al = inv_a / (double)l_ref;
        double cd = s_fx[0] * inv_a;
        double cs = s_fy[0] * inv_a;
        double cl = s_fz[0] * inv_a;
        double cm = s_my[0] * inv_al;
        out_forces[0] = (float)cd;
        out_forces[1] = (float)cl;
        out_forces[2] = (float)(0.5 * cl + cm);
        out_forces[3] = (float)(0.5 * cl - cm);
        out_forces[4] = (float)cs;
        out_forces[5] = (float)cm;
    }
}

/* Joint Physics-Consistent Loss Gradient w.r.t. Y_surf [N x 4] (and optionally dpx/dpz for adjoint!) */
__global__ void k_loss_and_force_bwd(
    int N,
    const float *Y_surf,
    const float *cp_gt, const float *tx_gt, const float *ty_gt, const float *tz_gt,
    const float *px, const float *pz,
    const float *nx, const float *ny, const float *nz,
    const float *area,
    float a_ref, float l_ref, float cor_x, float cor_z,
    float w_cp, float w_tau,
    float dL_dCd, float dL_dCl, float dL_dCm,
    float *dY_surf,
    float *dpx, float *dpz, /* NULL during training, non-NULL for adjoint */
    double *partial_metrics /* [6]: cp_se, cp_ref2, tau_se, tau_ref2, 0, 0 */
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float cp = Y_surf[4 * i + 0];
    float tx = Y_surf[4 * i + 1];
    float ty = Y_surf[4 * i + 2];
    float tz = Y_surf[4 * i + 3];

    float inv_N = 1.0f / (float)N;
    float dcp = 0.0f, dtx = 0.0f, dty = 0.0f, dtz = 0.0f;

    if (w_cp > 0.0f && cp_gt != NULL) {
        /* Physics-weighted surface pressure loss: emphasizes drag/lift-carrying faces
         * (|nx|, |nz|) proportionally to area so surface Cp directly drives exact Cd/Cl! */
        float phys_w = 1.0f + 2.5f * fabsf(nx[i]) + 1.5f * fabsf(nz[i]);
        double e = (double)cp - (double)cp_gt[i];
        dcp += (2.0f * w_cp * phys_w * inv_N) * (float)e;
        if (partial_metrics) {
            atomicAdd(&partial_metrics[0], e * e);
            atomicAdd(&partial_metrics[1], (double)cp_gt[i] * (double)cp_gt[i]);
            atomicAdd(&partial_metrics[4], (double)phys_w * e * e);
        }
    }
    if (w_tau > 0.0f && tx_gt != NULL) {
        /* Compare in scaled 100*Cf space so shear has O(1) gradient parity with Cp */
        double ex = (double)tx - (double)tx_gt[i] * 100.0;
        double ey = (double)ty - (double)ty_gt[i] * 100.0;
        double ez = (double)tz - (double)tz_gt[i] * 100.0;
        float scale = (2.0f * w_tau * inv_N) / 3.0f;
        dtx += scale * (float)ex;
        dty += scale * (float)ey;
        dtz += scale * (float)ez;
        if (partial_metrics) {
            double gx = (double)tx_gt[i] * 100.0;
            double gy = (double)ty_gt[i] * 100.0;
            double gz = (double)tz_gt[i] * 100.0;
            atomicAdd(&partial_metrics[2], ex * ex + ey * ey + ez * ez);
            atomicAdd(&partial_metrics[3], gx * gx + gy * gy + gz * gz);
        }
    }

    /* Exact derivative of integrated (Cd, Cl, Cm) w.r.t. (cp, 100*tx, 100*ty, 100*tz) */
    float inv_a = 1.0f / a_ref;
    float inv_al = inv_a / l_ref;
    float a = area[i];
    float rx = px[i] - cor_x;
    float rz = pz[i] - cor_z;

    float dL_ddfx = dL_dCd * inv_a + dL_dCm * inv_al * rz;
    float dL_ddfz = dL_dCl * inv_a - dL_dCm * inv_al * rx;

    dcp += (dL_ddfx * (-nx[i]) + dL_ddfz * (-nz[i])) * a;
    dtx += dL_ddfx * a * 0.01f;
    dtz += dL_ddfz * a * 0.01f;

    dY_surf[4 * i + 0] = dcp;
    dY_surf[4 * i + 1] = dtx;
    dY_surf[4 * i + 2] = dty;
    dY_surf[4 * i + 3] = dtz;

    /* Moment-arm coordinate derivative for FIA F4.7.5a(v) adjoint exactness */
    if (dpx && dpz) {
        float dfx = (-cp * nx[i] + tx * 0.01f) * a;
        float dfz = (-cp * nz[i] + tz * 0.01f) * a;
        dpx[i] += -dL_dCm * inv_al * dfz;
        dpz[i] +=  dL_dCm * inv_al * dfx;
    }
}

/* Area-weighted pooled car embedding + backward scatter for Dual-Head Global Token Readout */
__global__ void k_area_pool_embedding(
    const float *H, const float *area, float inv_total_area,
    float *emb, int N, int D
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float s = 0.0f;
    for (int i = 0; i < N; ++i) {
        s += H[(size_t)i * D + d] * area[i];
    }
    emb[d] = s * inv_total_area;
}

__global__ void k_area_pool_bwd(
    const float *d_emb, const float *area, float inv_total_area,
    float *dH, int N, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * D) return;
    int i = idx / D;
    int d = idx % D;
    dH[idx] += d_emb[d] * (area[i] * inv_total_area);
}

__global__ void k_concat_vec(const float *a, int na, const float *b, int nb, float *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < na) out[i] = a[i];
    else if (i < na + nb) out[i] = b[i - na];
}

/* Bare-CUDA Upwind / Downwind 3D Surface Manifold Convection Kernels (K=8 neighbors):
 * Computes exact local streamwise UPWIND (boundary-layer history) & DOWNWIND (wake recovery)
 * feature differences directly on the 3D vehicle surface manifold! */
__global__ void k_manifold_upwind_fwd(
    const float *U,        /* [N x D] */
    const int32_t *nbr,    /* [N x 8] */
    const float *w_up,     /* [N x 8] */
    const float *w_dn,     /* [N x 8] */
    float *H_up,           /* [N x D] */
    float *H_dn,           /* [N x D] */
    int N, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * D) return;
    int i = idx / D;
    int d = idx % D;
    float u0 = U[idx];
    const int32_t *nb = nbr  + (size_t)i * 8u;
    const float   *wu = w_up + (size_t)i * 8u;
    const float   *wd = w_dn + (size_t)i * 8u;
    float su = 0.0f, sd = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int j = nb[k];
        float uj = U[(size_t)j * D + d];
        su += wu[k] * uj;
        sd += wd[k] * uj;
    }
    H_up[idx] = su - u0;
    H_dn[idx] = sd - u0;
}

__global__ void k_manifold_upwind_bwd(
    const float *dH_up,    /* [N x D] */
    const float *dH_dn,    /* [N x D] */
    const int32_t *nbr,    /* [N x 8] */
    const float *w_up,     /* [N x 8] */
    const float *w_dn,     /* [N x 8] */
    float *dU,             /* [N x D] accumulated */
    int N, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * D) return;
    int i = idx / D;
    int d = idx % D;
    float gu = dH_up[idx];
    float gd = dH_dn[idx];
    atomicAdd(&dU[idx], -(gu + gd));
    const int32_t *nb = nbr  + (size_t)i * 8u;
    const float   *wu = w_up + (size_t)i * 8u;
    const float   *wd = w_dn + (size_t)i * 8u;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float val = wu[k] * gu + wd[k] * gd;
        if (val != 0.0f) {
            int j = nb[k];
            atomicAdd(&dU[(size_t)j * D + d], val);
        }
    }
}

/* Depthwise Channel-Gated PDE Upwind/Downwind Advection:
 * H_mid[i, d] += alpha_up[d] * H_up[i, d] + alpha_dn[d] * H_dn[i, d]
 * Only 2*D params/layer (exact channel-wise finite-volume advection, ZERO 64x64 overfitting!) */
__global__ void k_depthwise_upwind_add_fwd(
    const float *H_up, const float *H_dn,
    const float *alpha_up, const float *alpha_dn,
    float *H_mid, int N, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * D) return;
    int d = idx % D;
    H_mid[idx] += alpha_up[d] * H_up[idx] + alpha_dn[d] * H_dn[idx];
}

__global__ void k_depthwise_upwind_add_bwd_alpha(
    const float *dH_mid, const float *H_up, const float *H_dn,
    float *dalpha_up, float *dalpha_dn, int N, int D
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float gu = 0.0f, gd = 0.0f;
    for (int i = 0; i < N; ++i) {
        size_t idx = (size_t)i * D + d;
        float dm = dH_mid[idx];
        gu += dm * H_up[idx];
        gd += dm * H_dn[idx];
    }
    dalpha_up[d] += gu;
    dalpha_dn[d] += gd;
}

__global__ void k_depthwise_upwind_add_bwd_h(
    const float *dH_mid, const float *alpha_up, const float *alpha_dn,
    float *dH_up, float *dH_dn, int N, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * D) return;
    int d = idx % D;
    float dm = dH_mid[idx];
    dH_up[idx] = dm * alpha_up[d];
    dH_dn[idx] = dm * alpha_dn[d];
}

/* Area-weighted Physics-Attention Slice weights: balances large aero surfaces & separation edges */
__global__ void k_area_weight_slices_fwd(
    const float *W_p, const float *area, float inv_mean_area, float *W_a, int N, int M
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * M) return;
    int i = idx / M;
    float aw = area[i] * inv_mean_area;
    if (aw < 0.20f) aw = 0.20f;
    if (aw > 4.00f) aw = 4.00f;
    W_a[idx] = W_p[idx] * powf(aw, 0.75f);
}

__global__ void k_area_weight_slices_bwd(
    const float *dW_a, const float *area, float inv_mean_area, float *dW_p, int N, int M
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * M) return;
    int i = idx / M;
    float aw = area[i] * inv_mean_area;
    if (aw < 0.20f) aw = 0.20f;
    if (aw > 4.00f) aw = 4.00f;
    dW_p[idx] += dW_a[idx] * powf(aw, 0.75f);
}

__global__ void k_swa_accum(float *swa, const float *params, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) swa[idx] += params[idx];
}

__global__ void k_swa_apply(float *params, const float *swa, float inv_cnt, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) params[idx] = swa[idx] * inv_cnt;
}

/* Global gradient L2 norm + AdamW update */
__global__ void k_grad_norm_sq(const float *grad, float *out_sq, int n) {
    __shared__ float smem[256];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    float v = 0.0f;
    for (int i = idx; i < n; i += blockDim.x * gridDim.x) {
        float g = grad[i];
        v += g * g;
    }
    smem[tid] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out_sq, smem[0]);
}

__global__ void k_adamw_update(
    float *W, float *G, float *M, float *V,
    int n, float lr, float wd, float clip_scale,
    float beta1, float beta2, float bc1, float bc2
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = G[i] * clip_scale;
    float m = beta1 * M[i] + (1.0f - beta1) * g;
    float v = beta2 * V[i] + (1.0f - beta2) * g * g;
    M[i] = m;
    V[i] = v;
    float mhat = m / bc1;
    float vhat = v / bc2;
    W[i] = W[i] * (1.0f - lr * wd) - lr * mhat / (sqrtf(vhat) + 1e-8f);
}

/* ==========================================================================
 * C-Linkage Kernel Launch Wrappers (called from geotransolver.cu)
 * ========================================================================== */
static inline int grid_for(int n, int bs) { return (n + bs - 1) / bs; }

extern "C" {

void ac_k_encode_features(
    int N, int B_f, int D_in,
    const float *px, const float *py, const float *pz,
    const float *nx, const float *ny, const float *nz,
    const float *area, const float *curv, const float *mesh_bbox,
    float inv_mean_area, float *F_in
) {
    k_encode_surface_features<<<grid_for(N, 256), 256>>>(
        N, B_f, D_in, px, py, pz, nx, ny, nz, area, curv, mesh_bbox, inv_mean_area, F_in
    );
}

void ac_k_encode_features_bwd(
    int N, int B_f, int D_in,
    const float *px, const float *py, const float *pz,
    const float *mesh_bbox,
    const float *dF_in, float *dpx, float *dpy, float *dpz
) {
    k_encode_surface_features_bwd<<<grid_for(N, 256), 256>>>(
        N, B_f, D_in, px, py, pz, mesh_bbox, dF_in, dpx, dpy, dpz
    );
}

void ac_k_add_bias(float *Y, const float *b, int rows, int cols) {
    k_add_bias<<<grid_for(rows * cols, 256), 256>>>(Y, b, rows, cols);
}

void ac_k_bias_grad(const float *dY, float *db, int rows, int cols) {
    k_bias_grad<<<grid_for(cols, 128), 128>>>(dY, db, rows, cols);
}

void ac_k_gelu_fwd(const float *X, float *Y, int n) {
    k_gelu_fwd<<<grid_for(n, 256), 256>>>(X, Y, n);
}

void ac_k_gelu_bwd(const float *X, const float *dY, float *dX, int n) {
    k_gelu_bwd<<<grid_for(n, 256), 256>>>(X, dY, dX, n);
}

void ac_k_layernorm_fwd(
    const float *X, const float *gamma, const float *beta,
    float *Y, float *mean_out, float *rstd_out, int rows, int D
) {
    k_layernorm_fwd<<<grid_for(rows, 256), 256>>>(X, gamma, beta, Y, mean_out, rstd_out, rows, D);
}

void ac_k_layernorm_bwd(
    const float *X, const float *gamma, const float *mean, const float *rstd,
    const float *dY, float *dX, float *dgamma, float *dbeta,
    int rows, int D, int accumulate_dx
) {
    k_layernorm_bwd_dx<<<grid_for(rows, 256), 256>>>(X, gamma, mean, rstd, dY, dX, rows, D, accumulate_dx);
    k_layernorm_bwd_gb<<<grid_for(D, 128), 128>>>(X, mean, rstd, dY, dgamma, dbeta, rows, D);
}

void ac_k_softmax_fwd(const float *X, float *P, int rows, int cols) {
    k_softmax_fwd<<<grid_for(rows, 256), 256>>>(X, P, rows, cols);
}

void ac_k_softmax_bwd(const float *P, const float *dP, float *dX, int rows, int cols) {
    k_softmax_bwd<<<grid_for(rows, 256), 256>>>(P, dP, dX, rows, cols);
}

void ac_k_slice_norm_fwd(const float *W, const float *Z_raw, float *S_sum, float *Z, int N, int M, int D) {
    k_slice_colsum<<<grid_for(M, 64), 64>>>(W, S_sum, N, M);
    k_slice_norm_fwd<<<grid_for(M * D, 256), 256>>>(Z_raw, S_sum, Z, M, D);
}

void ac_k_slice_norm_bwd(
    const float *dZ, const float *Z, const float *S_sum,
    float *dZ_raw, float *dS_sum, int M, int D
) {
    k_slice_norm_bwd<<<grid_for(M, 64), 64>>>(dZ, Z, S_sum, dZ_raw, dS_sum, M, D);
}

void ac_k_add_row_vec(float *A, const float *v, int rows, int cols) {
    k_add_row_vec<<<grid_for(rows * cols, 256), 256>>>(A, v, rows, cols);
}

void ac_k_mha_fwd(
    const float *Q, const float *K, const float *V,
    float *Scores, float *Attn, float *Out,
    int M, int D, int H
) {
    k_mha_scores_fwd<<<grid_for(H * M * M, 256), 256>>>(Q, K, Scores, M, D, H);
    k_softmax_fwd<<<grid_for(H * M, 128), 128>>>(Scores, Attn, H * M, M);
    k_mha_apply_fwd<<<grid_for(M * D, 256), 256>>>(Attn, V, Out, M, D, H);
}

void ac_k_mha_bwd(
    const float *Q, const float *K, const float *V, const float *Attn,
    const float *dOut, float *dAttn, float *dScores,
    float *dQ, float *dK, float *dV,
    int M, int D, int H
) {
    int max_n = (H * M * M > M * D) ? (H * M * M) : (M * D);
    k_mha_bwd_attn_v<<<grid_for(max_n, 256), 256>>>(Attn, V, dOut, dAttn, dV, M, D, H);
    k_softmax_bwd<<<grid_for(H * M, 128), 128>>>(Attn, dAttn, dScores, H * M, M);
    k_mha_bwd_qk<<<grid_for(M * D, 256), 256>>>(Q, K, dScores, dQ, dK, M, D, H);
}

void ac_k_geo_reinject_fwd(
    const float *H_in, const float *H_deslice, const float *G_emb, const float *gate,
    float *H_mid, int N, int D
) {
    k_geo_reinject_fwd<<<grid_for(N * D, 256), 256>>>(H_in, H_deslice, G_emb, gate, H_mid, N, D);
}

void ac_k_geo_reinject_bwd(
    const float *dH_mid, const float *G_emb, const float *gate,
    float *dG_emb, float *dgate, int N, int D
) {
    k_geo_reinject_bwd_gate<<<grid_for(D, 128), 128>>>(dH_mid, G_emb, dgate, N, D);
    k_geo_reinject_bwd_gemb<<<grid_for(N * D, 256), 256>>>(dH_mid, gate, dG_emb, N, D);
}

void ac_k_vec_add(const float *A, const float *B, float *C, int n) {
    k_vec_add<<<grid_for(n, 256), 256>>>(A, B, C, n);
}

void ac_k_vec_add_inplace(float *A, const float *B, int n) {
    k_vec_add_inplace<<<grid_for(n, 256), 256>>>(A, B, n);
}

void ac_k_force_integrate_fwd(
    int N, const float *Y_surf,
    const float *px, const float *pz,
    const float *nx, const float *ny, const float *nz,
    const float *area,
    float a_ref, float l_ref, float cor_x, float cor_z,
    float *out_forces
) {
    k_force_integrate_fwd<<<1, 256>>>(
        N, Y_surf, px, pz, nx, ny, nz, area, a_ref, l_ref, cor_x, cor_z, out_forces
    );
}

void ac_k_loss_and_force_bwd(
    int N, const float *Y_surf,
    const float *cp_gt, const float *tx_gt, const float *ty_gt, const float *tz_gt,
    const float *px, const float *pz,
    const float *nx, const float *ny, const float *nz,
    const float *area,
    float a_ref, float l_ref, float cor_x, float cor_z,
    float w_cp, float w_tau,
    float dL_dCd, float dL_dCl, float dL_dCm,
    float *dY_surf, float *dpx, float *dpz, double *partial_metrics
) {
    k_loss_and_force_bwd<<<grid_for(N, 256), 256>>>(
        N, Y_surf, cp_gt, tx_gt, ty_gt, tz_gt,
        px, pz, nx, ny, nz, area, a_ref, l_ref, cor_x, cor_z,
        w_cp, w_tau, dL_dCd, dL_dCl, dL_dCm, dY_surf, dpx, dpz, partial_metrics
    );
}

void ac_k_area_pool_embedding(
    const float *H, const float *area, float inv_total_area,
    float *emb, int N, int D
) {
    k_area_pool_embedding<<<grid_for(D, 128), 128>>>(H, area, inv_total_area, emb, N, D);
}

void ac_k_area_pool_bwd(
    const float *d_emb, const float *area, float inv_total_area,
    float *dH, int N, int D
) {
    k_area_pool_bwd<<<grid_for(N * D, 256), 256>>>(d_emb, area, inv_total_area, dH, N, D);
}

void ac_k_concat_vec(const float *a, int na, const float *b, int nb, float *out) {
    k_concat_vec<<<grid_for(na + nb, 128), 128>>>(a, na, b, nb, out);
}

void ac_k_grad_norm_sq(const float *grad, float *out_sq, int n) {
    int blocks = grid_for(n, 256);
    if (blocks > 256) blocks = 256;
    k_grad_norm_sq<<<blocks, 256>>>(grad, out_sq, n);
}

void ac_k_manifold_upwind_fwd(
    const float *U, const int32_t *nbr, const float *w_up, const float *w_dn,
    float *H_up, float *H_dn, int N, int D
) {
    k_manifold_upwind_fwd<<<grid_for(N * D, 256), 256>>>(U, nbr, w_up, w_dn, H_up, H_dn, N, D);
}

void ac_k_manifold_upwind_bwd(
    const float *dH_up, const float *dH_dn, const int32_t *nbr, const float *w_up, const float *w_dn,
    float *dU, int N, int D
) {
    k_manifold_upwind_bwd<<<grid_for(N * D, 256), 256>>>(dH_up, dH_dn, nbr, w_up, w_dn, dU, N, D);
}

void ac_k_depthwise_upwind_add_fwd(
    const float *H_up, const float *H_dn,
    const float *alpha_up, const float *alpha_dn,
    float *H_mid, int N, int D
) {
    k_depthwise_upwind_add_fwd<<<grid_for(N * D, 256), 256>>>(H_up, H_dn, alpha_up, alpha_dn, H_mid, N, D);
}

void ac_k_depthwise_upwind_add_bwd(
    const float *dH_mid, const float *H_up, const float *H_dn,
    const float *alpha_up, const float *alpha_dn,
    float *dH_up, float *dH_dn, float *dalpha_up, float *dalpha_dn, int N, int D
) {
    if (dalpha_up && dalpha_dn) {
        k_depthwise_upwind_add_bwd_alpha<<<grid_for(D, 128), 128>>>(dH_mid, H_up, H_dn, dalpha_up, dalpha_dn, N, D);
    }
    k_depthwise_upwind_add_bwd_h<<<grid_for(N * D, 256), 256>>>(dH_mid, alpha_up, alpha_dn, dH_up, dH_dn, N, D);
}

void ac_k_area_weight_slices_fwd(
    const float *W_p, const float *area, float inv_mean_area, float *W_a, int N, int M
) {
    k_area_weight_slices_fwd<<<grid_for(N * M, 256), 256>>>(W_p, area, inv_mean_area, W_a, N, M);
}

void ac_k_area_weight_slices_bwd(
    const float *dW_a, const float *area, float inv_mean_area, float *dW_p, int N, int M
) {
    k_area_weight_slices_bwd<<<grid_for(N * M, 256), 256>>>(dW_a, area, inv_mean_area, dW_p, N, M);
}

void ac_k_swa_accum(float *swa, const float *params, int n) {
    k_swa_accum<<<grid_for(n, 256), 256>>>(swa, params, n);
}

void ac_k_swa_apply(float *params, const float *swa, float inv_cnt, int n) {
    k_swa_apply<<<grid_for(n, 256), 256>>>(params, swa, inv_cnt, n);
}

void ac_k_adamw_update(
    float *W, float *G, float *M, float *V,
    int n, float lr, float wd, float clip_scale,
    float beta1, float beta2, float bc1, float bc2
) {
    k_adamw_update<<<grid_for(n, 256), 256>>>(
        W, G, M, V, n, lr, wd, clip_scale, beta1, beta2, bc1, bc2
    );
}

} /* extern "C" */
