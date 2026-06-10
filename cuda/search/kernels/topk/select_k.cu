#include <limits>
#include <type_traits>
#include <math_constants.h>

#include "l2norm/l2norm.cuh"
#include "utils/pch.h"

// warpsort 头文件 - 其他模块依赖这些类型定义
#include "warpsort/warpsort_utils.cuh"
#include "warpsort/warpsort.cuh"
#include "warpsort/bitonic.cuh"
#include "heap_sort_select_k.cuh"
#include "warpsort/warpsort_kernels_decl.cuh"

#include "search/kernels/coarse/fusion/fusion_dist_topk.cuh"

namespace insituann {
namespace warpsort_topk {

using namespace warpsort_utils;
using namespace warpsort;

/**
 * Host function to launch top-k selection.
 * 现在统一使用 cuVS 版本的 select_k_cuvs 实现。
 */
template<typename T, typename IdxT>
cudaError_t select_k(
    const T* input,
    int batch_size,
    int len,
    int k,
    T* output_vals,
    IdxT* output_idx,
    bool select_min,
    cudaStream_t stream)
{
    // 参数验证
    if (k <= 0) {
        return cudaErrorInvalidValue;
    }
    if (batch_size <= 0) {
        return cudaErrorInvalidValue;
    }
    if (len <= 0) {
        return cudaErrorInvalidValue;
    }
    if (input == nullptr || output_vals == nullptr || output_idx == nullptr) {
        return cudaErrorInvalidValue;
    }

    // 统一使用 cuVS 版本的 select_k_cuvs
    return insituann::fusion_dist_topk_cuvs::select_k_cuvs<T, IdxT>(
        input, batch_size, len, k, output_vals, output_idx, select_min, stream);
}

// Explicit instantiations
template cudaError_t select_k<float, int>(
    const float*, int, int, int, float*, int*, bool, cudaStream_t);

template cudaError_t select_k<float, uint32_t>(
    const float*, int, int, int, float*, uint32_t*, bool, cudaStream_t);

template cudaError_t select_k<float, idx_t>(
    const float*, int, int, int, float*, idx_t*, bool, cudaStream_t);

} // namespace warpsort_topk
} // namespace insituann
