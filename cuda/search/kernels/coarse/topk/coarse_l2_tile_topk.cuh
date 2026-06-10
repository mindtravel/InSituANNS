#ifndef INSITUANN_COARSE_L2_TILE_TOPK_CUH
#define INSITUANN_COARSE_L2_TILE_TOPK_CUH

#include <cstddef>

#include "utils/pch.h"

namespace insituann {
namespace coarse {

#ifndef INSITUANN_COARSE_L2_TILE_TOPK_TILE_SIZE
#define INSITUANN_COARSE_L2_TILE_TOPK_TILE_SIZE 4096
#endif

constexpr int kCoarseL2TileTopKTileSize = INSITUANN_COARSE_L2_TILE_TOPK_TILE_SIZE;
constexpr int kCoarseL2TileTopKMaxK = 2048;

size_t l2_tile_topk_heap_scratch_elements(int max_query, int n_centroids, int k);

bool l2_tile_topk_heap(
    const float* d_inner_product,
    const float* d_query_norm,
    const float* d_centroid_norm,
    int n_query,
    int n_centroids,
    int k,
    float* d_out_dist,
    idx_t* d_out_idx,
    float* d_scratch_dist,
    idx_t* d_scratch_idx,
    cudaStream_t stream);

size_t l2_tile_topk_cub_scratch_elements(int max_query, int n_centroids, int k);

bool l2_tile_topk_cub(
    const float* d_inner_product,
    const float* d_query_norm,
    const float* d_centroid_norm,
    int n_query,
    int n_centroids,
    int k,
    float* d_out_dist,
    idx_t* d_out_idx,
    float* d_scratch_dist,
    idx_t* d_scratch_idx,
    cudaStream_t stream);

}  // namespace coarse
}  // namespace insituann

#endif  // INSITUANN_COARSE_L2_TILE_TOPK_CUH
