/**
 * fp16 L2 范数：粗筛用 query/centers 的 half 范数，独立文件命名清晰。
 */
#include "l2norm_fp16.cuh"
#include "utils/pch.h"

namespace {

__global__ void l2_norm_fp16_kernel(
    const __half* __restrict__ vectors,
    __half* __restrict__ vector_l2_norm,
    int n_batch,
    int n_dim
) {
    const int bid = blockIdx.x;
    if (bid >= n_batch) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid / 32;
    const int n_warps = (blockDim.x + 31) / 32;

    const __half* vec_ptr = vectors + (size_t)bid * n_dim;
    float sum = 0.f;
    const int elems_per_thread = (n_dim + blockDim.x - 1) / blockDim.x;
    for (int i = 0; i < elems_per_thread; i++) {
        int idx = tid + i * blockDim.x;
        if (idx < n_dim) {
            float v = __half2float(__ldg(vec_ptr + idx));
            sum += v * v;
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, offset);

    extern __shared__ float sdata[];
    if (lane == 0) sdata[warp_id] = sum;
    __syncthreads();
    if (warp_id == 0) {
        sum = (lane < n_warps) ? sdata[lane] : 0.f;
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        if (lane == 0)
            vector_l2_norm[bid] = __float2half_rn(sqrtf(sum));
    }
}

} // namespace

void compute_l2_norm_fp16_gpu(
    const __half* vectors,
    __half* vector_l2_norm,
    int n_batch,
    int n_dim,
    cudaStream_t stream
) {
    if (!vectors || !vector_l2_norm || n_batch <= 0 || n_dim <= 0) return;
    const int block_size = 256;
    const int n_warps = (block_size + 31) / 32;
    const size_t shmem = n_warps * sizeof(float);
    if (stream)
        l2_norm_fp16_kernel<<<n_batch, block_size, shmem, stream>>>(
            vectors, vector_l2_norm, n_batch, n_dim);
    else
        l2_norm_fp16_kernel<<<n_batch, block_size, shmem>>>(
            vectors, vector_l2_norm, n_batch, n_dim);
}
