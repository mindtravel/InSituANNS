#include "search/kernels/coarse/topk/coarse_l2_tile_topk.cuh"

#include <algorithm>
#include <cfloat>

#include <cub/cub.cuh>

#include "utils/check_cuda_error.cuh"

namespace {

using insituann::coarse::kCoarseL2TileTopKMaxK;
using insituann::coarse::kCoarseL2TileTopKTileSize;
constexpr int kThreadsPerBlock = 128;

constexpr int kCubTileThreads = 256;
constexpr int kCubTileItems = kCoarseL2TileTopKTileSize / kCubTileThreads;
static_assert(kCubTileThreads * kCubTileItems == kCoarseL2TileTopKTileSize,
              "tile size must match CUB block shape");

__global__ void cub_tile_select_l2_topk_kernel(
    const float* __restrict__ inner,
    const float* __restrict__ query_norm,
    const float* __restrict__ centroid_norm,
    int n_query,
    int n_centroids,
    int k,
    int n_tiles,
    float* __restrict__ tile_dist,
    idx_t* __restrict__ tile_idx)
{
    using BlockSort = cub::BlockRadixSort<float, kCubTileThreads, kCubTileItems, idx_t>;
    __shared__ typename BlockSort::TempStorage sort_storage;

    float keys[kCubTileItems];
    idx_t vals[kCubTileItems];

    const int tile = blockIdx.x;
    const int q = blockIdx.y;
    if (q >= n_query || tile >= n_tiles) return;

    const int begin = tile * kCoarseL2TileTopKTileSize;
    const float qn = query_norm[q];
    const float qn2 = qn * qn;
    const float* row_inner = inner + static_cast<size_t>(q) * n_centroids;

#pragma unroll
    for (int item = 0; item < kCubTileItems; ++item) {
        const int local = threadIdx.x * kCubTileItems + item;
        const int c = begin + local;
        if (c < n_centroids) {
            const float cn = centroid_norm[c];
            keys[item] = qn2 + cn * cn - 2.0f * row_inner[c];
            vals[item] = static_cast<idx_t>(c);
        } else {
            keys[item] = FLT_MAX;
            vals[item] = static_cast<idx_t>(-1);
        }
    }

    BlockSort(sort_storage).Sort(keys, vals);

    const size_t out_base = (static_cast<size_t>(q) * n_tiles + tile) * k;
#pragma unroll
    for (int item = 0; item < kCubTileItems; ++item) {
        const int rank = threadIdx.x * kCubTileItems + item;
        if (rank < k) {
            tile_dist[out_base + rank] = keys[item];
            tile_idx[out_base + rank] = vals[item];
        }
    }
}

__global__ void cub_tile_merge_topk_kernel(
    const float* __restrict__ in_dist,
    const idx_t* __restrict__ in_idx,
    int n_query,
    int in_count,
    int k,
    int n_tiles,
    float* __restrict__ out_dist,
    idx_t* __restrict__ out_idx)
{
    using BlockSort = cub::BlockRadixSort<float, kCubTileThreads, kCubTileItems, idx_t>;
    __shared__ typename BlockSort::TempStorage sort_storage;

    float keys[kCubTileItems];
    idx_t vals[kCubTileItems];

    const int tile = blockIdx.x;
    const int q = blockIdx.y;
    if (q >= n_query || tile >= n_tiles) return;

    const int begin = tile * kCoarseL2TileTopKTileSize;
    const size_t row_base = static_cast<size_t>(q) * in_count;
#pragma unroll
    for (int item = 0; item < kCubTileItems; ++item) {
        const int local = threadIdx.x * kCubTileItems + item;
        const int pos = begin + local;
        if (pos < in_count) {
            keys[item] = in_dist[row_base + pos];
            vals[item] = in_idx[row_base + pos];
        } else {
            keys[item] = FLT_MAX;
            vals[item] = static_cast<idx_t>(-1);
        }
    }

    BlockSort(sort_storage).Sort(keys, vals);

    const size_t out_base = (static_cast<size_t>(q) * n_tiles + tile) * k;
#pragma unroll
    for (int item = 0; item < kCubTileItems; ++item) {
        const int rank = threadIdx.x * kCubTileItems + item;
        if (rank < k) {
            out_dist[out_base + rank] = keys[item];
            out_idx[out_base + rank] = vals[item];
        }
    }
}

bool launch_cub_tile_topk(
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
    cudaStream_t stream)
{
    const int n_tiles = (n_centroids + kCoarseL2TileTopKTileSize - 1) / kCoarseL2TileTopKTileSize;
    const size_t one_buffer_elems = static_cast<size_t>(n_query) * static_cast<size_t>(n_tiles) * static_cast<size_t>(k);
    float* buf_a_dist = d_scratch_dist;
    idx_t* buf_a_idx = d_scratch_idx;
    float* buf_b_dist = d_scratch_dist + one_buffer_elems;
    idx_t* buf_b_idx = d_scratch_idx + one_buffer_elems;

    cub_tile_select_l2_topk_kernel<<<dim3(n_tiles, n_query), kCubTileThreads, 0, stream>>>(
        d_inner_product,
        d_query_norm,
        d_centroid_norm,
        n_query,
        n_centroids,
        k,
        n_tiles,
        buf_a_dist,
        buf_a_idx);
    CUDA_LAUNCH_CHECK("cub_tile_select_l2_topk_kernel");

    const float* cur_dist = buf_a_dist;
    const idx_t* cur_idx = buf_a_idx;
    float* next_dist = buf_b_dist;
    idx_t* next_idx = buf_b_idx;
    int in_count = n_tiles * k;
    while (in_count > k) {
        const int merge_tiles = (in_count + kCoarseL2TileTopKTileSize - 1) / kCoarseL2TileTopKTileSize;
        cub_tile_merge_topk_kernel<<<dim3(merge_tiles, n_query), kCubTileThreads, 0, stream>>>(
            cur_dist,
            cur_idx,
            n_query,
            in_count,
            k,
            merge_tiles,
            next_dist,
            next_idx);
        CUDA_LAUNCH_CHECK("cub_tile_merge_topk_kernel");
        cur_dist = next_dist;
        cur_idx = next_idx;
        next_dist = (next_dist == buf_a_dist) ? buf_b_dist : buf_a_dist;
        next_idx = (next_idx == buf_a_idx) ? buf_b_idx : buf_a_idx;
        in_count = merge_tiles * k;
    }

    cudaMemcpyAsync(d_out_dist, cur_dist, static_cast<size_t>(n_query) * k * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(d_out_idx, cur_idx, static_cast<size_t>(n_query) * k * sizeof(idx_t), cudaMemcpyDeviceToDevice, stream);
    CUDA_LAUNCH_CHECK("cub_tile_topk_copy");
    return true;
}



}  // namespace

namespace insituann {
namespace coarse {

size_t l2_tile_topk_cub_scratch_elements(int max_query, int n_centroids, int k) {
    if (max_query <= 0 || n_centroids <= 0 || k <= 0 || k > kCoarseL2TileTopKMaxK) return 0;
    const int n_tiles = (n_centroids + kCoarseL2TileTopKTileSize - 1) / kCoarseL2TileTopKTileSize;
    const size_t one_buffer = static_cast<size_t>(max_query) * static_cast<size_t>(n_tiles) * static_cast<size_t>(k);
    return 2 * one_buffer;
}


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
    cudaStream_t stream)
{
    if (!d_inner_product || !d_query_norm || !d_centroid_norm || !d_out_dist || !d_out_idx ||
        !d_scratch_dist || !d_scratch_idx || n_query <= 0 || n_centroids <= 0 ||
        k <= 0 || k > kCoarseL2TileTopKMaxK) {
        return false;
    }
    return launch_cub_tile_topk(
        d_inner_product, d_query_norm, d_centroid_norm, n_query, n_centroids, k,
        d_out_dist, d_out_idx, d_scratch_dist, d_scratch_idx, stream);
}


}  // namespace coarse
}  // namespace insituann
