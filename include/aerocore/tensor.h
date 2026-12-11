#ifndef AEROCORE_TENSOR_H
#define AEROCORE_TENSOR_H

#include "aerocore/core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque GPU context wrapping cuBLAS + cuSOLVER handles (zero C++ exposure in .c files) */
typedef struct ac_gpu_ctx ac_gpu_ctx_t;

ac_status_t ac_gpu_ctx_create(ac_gpu_ctx_t **out_ctx, int device_id);
void        ac_gpu_ctx_destroy(ac_gpu_ctx_t *ctx);
ac_status_t ac_gpu_sync(ac_gpu_ctx_t *ctx);
ac_status_t ac_gpu_mem_info(size_t *free_bytes, size_t *total_bytes);

/* Raw GPU float32 buffer helpers */
float      *ac_gpu_malloc_f32(size_t count);
void        ac_gpu_free(void *ptr);
ac_status_t ac_gpu_zero(float *d_ptr, size_t count);
ac_status_t ac_gpu_h2d(float *d_dst, const float *h_src, size_t count);
ac_status_t ac_gpu_d2h(float *h_dst, const float *d_src, size_t count);
ac_status_t ac_gpu_d2d(float *d_dst, const float *d_src, size_t count);

/* Row-major SGEMM wrapper around cuBLAS:
 * C[M x N] = alpha * op(A)[M x K] * op(B)[K x N] + beta * C[M x N] */
ac_status_t ac_gpu_sgemm(
    ac_gpu_ctx_t *ctx,
    int transA, int transB,
    int M, int N, int K,
    float alpha, const float *A, const float *B,
    float beta, float *C
);

#ifdef __cplusplus
}
#endif

#endif /* AEROCORE_TENSOR_H */
