#ifndef WARPSORT_KERNELS_DECL_CUH
#define WARPSORT_KERNELS_DECL_CUH

#include <cuda_runtime.h>
#include <cstdint>

namespace insituann {
namespace warpsort_topk {

// 前向声明：短行kernel
template<typename T, typename IdxT, bool Ascending>
__global__ void select_k_short_row_kernel(
    const T* __restrict__ input,
    int batch_size,
    int len,
    int k,
    T* __restrict__ output_vals,
    IdxT* __restrict__ output_idx);

// 前向声明：主kernel
template<int Capacity, bool Ascending, typename T, typename IdxT>
__global__ void select_k_kernel(
    const T* __restrict__ input,
    int batch_size,
    int len,
    int k,
    T* __restrict__ output_vals,
    IdxT* __restrict__ output_idx);

// extern template 声明 - 告诉编译器这些实例在其他文件中定义
#define DECLARE_SELECT_K_EXTERN(CAP) \
    extern template __global__ void select_k_kernel<CAP, true, float, int>( \
        const float* __restrict__, int, int, int, float* __restrict__, int* __restrict__); \
    extern template __global__ void select_k_kernel<CAP, false, float, int>( \
        const float* __restrict__, int, int, int, float* __restrict__, int* __restrict__); \
    extern template __global__ void select_k_kernel<CAP, true, float, uint32_t>( \
        const float* __restrict__, int, int, int, float* __restrict__, uint32_t* __restrict__); \
    extern template __global__ void select_k_kernel<CAP, false, float, uint32_t>( \
        const float* __restrict__, int, int, int, float* __restrict__, uint32_t* __restrict__);

DECLARE_SELECT_K_EXTERN(64)
DECLARE_SELECT_K_EXTERN(128)
DECLARE_SELECT_K_EXTERN(256)
DECLARE_SELECT_K_EXTERN(512)
DECLARE_SELECT_K_EXTERN(1024)

#undef DECLARE_SELECT_K_EXTERN

// 辅助函数声明 - 模板化以支持 int 和 uint32_t
template<typename IdxT>
void launch_select_k_kernel_64(bool select_min, bool ascending,
    const float* input, int batch_size, int len, int k,
    float* output_vals, IdxT* output_idx, dim3 grid, dim3 block, cudaStream_t stream);

template<typename IdxT>
void launch_select_k_kernel_128(bool select_min, bool ascending,
    const float* input, int batch_size, int len, int k,
    float* output_vals, IdxT* output_idx, dim3 grid, dim3 block, cudaStream_t stream);

template<typename IdxT>
void launch_select_k_kernel_256(bool select_min, bool ascending,
    const float* input, int batch_size, int len, int k,
    float* output_vals, IdxT* output_idx, dim3 grid, dim3 block, cudaStream_t stream);

template<typename IdxT>
void launch_select_k_kernel_512(bool select_min, bool ascending,
    const float* input, int batch_size, int len, int k,
    float* output_vals, IdxT* output_idx, dim3 grid, dim3 block, cudaStream_t stream);

template<typename IdxT>
void launch_select_k_kernel_1024(bool select_min, bool ascending,
    const float* input, int batch_size, int len, int k,
    float* output_vals, IdxT* output_idx, dim3 grid, dim3 block, cudaStream_t stream);

// 显式实例化声明 - 辅助函数
extern template void launch_select_k_kernel_64<int>(bool, bool, const float*, int, int, int, float*, int*, dim3, dim3, cudaStream_t);
extern template void launch_select_k_kernel_64<uint32_t>(bool, bool, const float*, int, int, int, float*, uint32_t*, dim3, dim3, cudaStream_t);
extern template void launch_select_k_kernel_128<int>(bool, bool, const float*, int, int, int, float*, int*, dim3, dim3, cudaStream_t);
extern template void launch_select_k_kernel_128<uint32_t>(bool, bool, const float*, int, int, int, float*, uint32_t*, dim3, dim3, cudaStream_t);
extern template void launch_select_k_kernel_256<int>(bool, bool, const float*, int, int, int, float*, int*, dim3, dim3, cudaStream_t);
extern template void launch_select_k_kernel_256<uint32_t>(bool, bool, const float*, int, int, int, float*, uint32_t*, dim3, dim3, cudaStream_t);
extern template void launch_select_k_kernel_512<int>(bool, bool, const float*, int, int, int, float*, int*, dim3, dim3, cudaStream_t);
extern template void launch_select_k_kernel_512<uint32_t>(bool, bool, const float*, int, int, int, float*, uint32_t*, dim3, dim3, cudaStream_t);
extern template void launch_select_k_kernel_1024<int>(bool, bool, const float*, int, int, int, float*, int*, dim3, dim3, cudaStream_t);
extern template void launch_select_k_kernel_1024<uint32_t>(bool, bool, const float*, int, int, int, float*, uint32_t*, dim3, dim3, cudaStream_t);

} // namespace warpsort_topk
} // namespace insituann

#endif // WARPSORT_KERNELS_DECL_CUH
