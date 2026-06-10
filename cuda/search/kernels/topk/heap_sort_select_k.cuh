#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace insituann {
namespace heap_sort_topk {

template <typename T, typename IdxT>
cudaError_t select_k(
    const T* input,
    int batch_size,
    int len,
    int k,
    T* output_vals,
    IdxT* output_idx,
    bool select_min,
    cudaStream_t stream = 0);

} // namespace heap_sort_topk
} // namespace insituann
