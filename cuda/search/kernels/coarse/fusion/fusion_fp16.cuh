#ifndef FUSION_FP16_CUH
#define FUSION_FP16_CUH

#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace insituann {
namespace fusion_dist_topk_warpsort {

cudaError_t fusion_cos_topk_warpsort_fp16(
    const __half* d_query_norm,
    const __half* d_data_norm,
    const __half* d_inner_product,
    int batch_size, int len, int k,
    __half* output_vals,
    idx_t* output_idx,
    bool select_min,
    cudaStream_t stream
);

cudaError_t fusion_l2_topk_warpsort_fp16(
    const __half* d_query_norm,
    const __half* d_data_norm,
    const __half* d_inner_product,
    int batch_size, int len, int k,
    __half* output_vals,
    idx_t* output_idx,
    bool select_min,
    cudaStream_t stream
);

} // namespace fusion_dist_topk_warpsort
} // namespace insituann

#endif
