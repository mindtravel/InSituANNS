#ifndef INSITUANN_COARSE_TILING_TOPK_CUH
#define INSITUANN_COARSE_TILING_TOPK_CUH

#include "utils/pch.h"

namespace insituann {
namespace coarse {

void add_cluster_tile_offset(
    idx_t* d_index,
    int n_query,
    int stride,
    int cluster_offset,
    cudaStream_t stream);

void merge_tile_topk(
    float* d_global_dist,
    idx_t* d_global_index,
    const float* d_tile_dist,
    const idx_t* d_tile_index,
    int n_query,
    int global_k,
    int tile_k,
    cudaStream_t stream);

}  // namespace coarse
}  // namespace insituann

#endif  // INSITUANN_COARSE_TILING_TOPK_CUH
