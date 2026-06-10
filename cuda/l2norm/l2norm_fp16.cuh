#ifndef L2NORM_FP16_CUH
#define L2NORM_FP16_CUH

#include <cuda_runtime.h>
#include <cuda_fp16.h>

/**
 * fp16 向量 L2 范数（用于粗筛 query/centers 的 fp16 路径）
 * 输入输出均为 half*，命名清晰与 l2norm.cuh 的 fp32 版本区分。
 */
void compute_l2_norm_fp16_gpu(
    const __half* vectors,
    __half* vector_l2_norm,
    int n_batch,
    int n_dim,
    cudaStream_t stream = nullptr
);

#endif
