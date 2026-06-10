#include "search/kernels/coarse/topk/coarse_tiling_topk.cuh"

#include <cfloat>

#include "utils/check_cuda_error.cuh"

namespace {

__global__ void add_cluster_tile_offset_kernel(
    idx_t* idx,
    int n_query,
    int stride,
    int cluster_offset)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_query * stride;
    if (tid < total && idx[tid] >= 0) {
        idx[tid] += static_cast<idx_t>(cluster_offset);
    }
}

__global__ void merge_tile_topk_kernel(
    float* global_dist,
    idx_t* global_idx,
    const float* tile_dist,
    const idx_t* tile_idx,
    int n_query,
    int global_k,
    int tile_k)
{
    int q = blockIdx.x;
    if (q >= n_query || threadIdx.x != 0) return;

    float* gdist = global_dist + (size_t)q * global_k;
    idx_t* gidx = global_idx + (size_t)q * global_k;
    const float* ldist = tile_dist + (size_t)q * tile_k;
    const idx_t* lidx = tile_idx + (size_t)q * tile_k;

    for (int i = 0; i < tile_k; ++i) {
        float cand_dist = ldist[i];
        idx_t cand_idx = lidx[i];
        if (cand_idx < 0 || !(cand_dist < FLT_MAX)) continue;

        int worst_pos = 0;
        float worst_dist = gdist[0];
        for (int j = 1; j < global_k; ++j) {
            if (gdist[j] > worst_dist) {
                worst_dist = gdist[j];
                worst_pos = j;
            }
        }
        if (cand_dist < worst_dist) {
            gdist[worst_pos] = cand_dist;
            gidx[worst_pos] = cand_idx;
        }
    }
}

}  // namespace

namespace insituann {
namespace coarse {

void add_cluster_tile_offset(
    idx_t* d_index,
    int n_query,
    int stride,
    int cluster_offset,
    cudaStream_t stream)
{
    int total = n_query * stride;
    if (!d_index || total <= 0) return;
    int blocks = (total + 255) / 256;
    add_cluster_tile_offset_kernel<<<blocks, 256, 0, stream>>>(
        d_index, n_query, stride, cluster_offset);
    CUDA_LAUNCH_CHECK("add_cluster_tile_offset_kernel");
}

void merge_tile_topk(
    float* d_global_dist,
    idx_t* d_global_index,
    const float* d_tile_dist,
    const idx_t* d_tile_index,
    int n_query,
    int global_k,
    int tile_k,
    cudaStream_t stream)
{
    if (!d_global_dist || !d_global_index || !d_tile_dist || !d_tile_index ||
        n_query <= 0 || global_k <= 0 || tile_k <= 0) {
        return;
    }
    merge_tile_topk_kernel<<<n_query, 1, 0, stream>>>(
        d_global_dist, d_global_index, d_tile_dist, d_tile_index,
        n_query, global_k, tile_k);
    CUDA_LAUNCH_CHECK("merge_tile_topk_kernel");
}

}  // namespace coarse
}  // namespace insituann
