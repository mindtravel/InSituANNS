#ifndef COARSE_FP16_CUH
#define COARSE_FP16_CUH

#include "utils/pch.h"
#include <cuda_fp16.h>

/**
 * 粗筛 fp16：half 矩阵乘（GemmEx + Tensor Core 优先）产出 float 内积。
 * query / 中心范数可分别为 f32 或 f16 缓冲任意组合；内部升为 float 再 fusion。
 * fp16_coarse 管线典型为 d_query_norm_f32 + d_centers_norm_fp16（与 half 中心一致）。
 */
void coarse_stage_fp16(
    const __half* d_query_fp16,
    const __half* d_centers_fp16,
    const __half* d_query_norm_fp16,
    const __half* d_centers_norm_fp16,
    int n_query,
    int n_dim,
    int n_total_clusters,
    int n_probes,
    float* d_top_nprobe_dist,
    idx_t* d_top_nprobe_index,
    int distance_mode,
    const float* d_query_norm_f32,
    const float* d_centers_norm_f32,
    float* d_inner_product_f32,
    cublasHandle_t cublas_handle,
    cudaStream_t stream
);

#endif
