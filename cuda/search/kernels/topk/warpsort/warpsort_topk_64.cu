#include "warpsort_kernels_impl.cuh"

namespace insituann {
namespace warpsort_topk {

// 显式实例化定义 - 仅 Capacity=64
template __global__ void select_k_kernel<64, true, float, int>(
    const float* __restrict__ input,
    int batch_size,
    int len,
    int k,
    float* __restrict__ output_vals,
    int* __restrict__ output_idx);

template __global__ void select_k_kernel<64, false, float, int>(
    const float* __restrict__ input,
    int batch_size,
    int len,
    int k,
    float* __restrict__ output_vals,
    int* __restrict__ output_idx);

template __global__ void select_k_kernel<64, true, float, uint32_t>(
    const float* __restrict__ input,
    int batch_size,
    int len,
    int k,
    float* __restrict__ output_vals,
    uint32_t* __restrict__ output_idx);

template __global__ void select_k_kernel<64, false, float, uint32_t>(
    const float* __restrict__ input,
    int batch_size,
    int len,
    int k,
    float* __restrict__ output_vals,
    uint32_t* __restrict__ output_idx);

template __global__ void select_k_kernel<64, true, float, idx_t>(
    const float* __restrict__ input,
    int batch_size,
    int len,
    int k,
    float* __restrict__ output_vals,
    idx_t* __restrict__ output_idx);

template __global__ void select_k_kernel<64, false, float, idx_t>(
    const float* __restrict__ input,
    int batch_size,
    int len,
    int k,
    float* __restrict__ output_vals,
    idx_t* __restrict__ output_idx);

// 辅助函数模板实现
template<typename IdxT>
void launch_select_k_kernel_64(bool select_min, bool ascending,
    const float* input, int batch_size, int len, int k,
    float* output_vals, IdxT* output_idx, dim3 grid, dim3 block, cudaStream_t stream)
{
    (void)ascending;
    if (select_min) {
        select_k_kernel<64, true, float, IdxT>
            <<<grid, block, 0, stream>>>(input, batch_size, len, k, output_vals, output_idx);
    } else {
        select_k_kernel<64, false, float, IdxT>
            <<<grid, block, 0, stream>>>(input, batch_size, len, k, output_vals, output_idx);
    }
}

// 显式实例化辅助函数
template void launch_select_k_kernel_64<int>(bool, bool, const float*, int, int, int, float*, int*, dim3, dim3, cudaStream_t);
template void launch_select_k_kernel_64<uint32_t>(bool, bool, const float*, int, int, int, float*, uint32_t*, dim3, dim3, cudaStream_t);
template void launch_select_k_kernel_64<idx_t>(bool, bool, const float*, int, int, int, float*, idx_t*, dim3, dim3, cudaStream_t);

// 显式实例化短行 kernel
template __global__ void select_k_short_row_kernel<float, int, true>(
    const float* __restrict__ input,
    int batch_size,
    int len,
    int k,
    float* __restrict__ output_vals,
    int* __restrict__ output_idx);

template __global__ void select_k_short_row_kernel<float, int, false>(
    const float* __restrict__ input,
    int batch_size,
    int len,
    int k,
    float* __restrict__ output_vals,
    int* __restrict__ output_idx);

template __global__ void select_k_short_row_kernel<float, uint32_t, true>(
    const float* __restrict__ input,
    int batch_size,
    int len,
    int k,
    float* __restrict__ output_vals,
    uint32_t* __restrict__ output_idx);

template __global__ void select_k_short_row_kernel<float, uint32_t, false>(
    const float* __restrict__ input,
    int batch_size,
    int len,
    int k,
    float* __restrict__ output_vals,
    uint32_t* __restrict__ output_idx);

template __global__ void select_k_short_row_kernel<float, idx_t, true>(
    const float* __restrict__ input,
    int batch_size,
    int len,
    int k,
    float* __restrict__ output_vals,
    idx_t* __restrict__ output_idx);

template __global__ void select_k_short_row_kernel<float, idx_t, false>(
    const float* __restrict__ input,
    int batch_size,
    int len,
    int k,
    float* __restrict__ output_vals,
    idx_t* __restrict__ output_idx);

} // namespace warpsort_topk
} // namespace insituann
