#include "search/kernels/coarse/topk/coarse_l2_tile_topk.cuh"

#include <algorithm>
#include <cfloat>

#include "utils/check_cuda_error.cuh"
#include "search/kernels/topk/fixed_topk.cuh"

namespace {

using insituann::coarse::kCoarseL2TileTopKTileSize;
using insituann::search::topk_detail::init_topk_fixed;
using insituann::search::topk_detail::insert_topk;

constexpr int kThreadsPerBlock = 128;

template <int LOCAL_K>
__device__ __forceinline__ void sift_down_max_heap(float* dist, int* idx, int heap_size, int root)
{
    int pos = root;
    while (true) {
        const int left = pos * 2 + 1;
        const int right = left + 1;
        int largest = pos;
        if (left < heap_size && dist[left] > dist[largest]) largest = left;
        if (right < heap_size && dist[right] > dist[largest]) largest = right;
        if (largest == pos) break;
        const float td = dist[pos];
        dist[pos] = dist[largest];
        dist[largest] = td;
        const int ti = idx[pos];
        idx[pos] = idx[largest];
        idx[largest] = ti;
        pos = largest;
    }
}

template <int LOCAL_K>
__device__ __forceinline__ void write_heap_topk_sorted_ascending(
    const float* in_dist,
    const int* in_idx,
    int k,
    float* out_dist,
    idx_t* out_idx)
{
    float work_dist[LOCAL_K];
    int work_idx[LOCAL_K];
#pragma unroll
    for (int i = 0; i < LOCAL_K; ++i) {
        work_dist[i] = in_dist[i];
        work_idx[i] = in_idx[i];
    }
    int heap_size = LOCAL_K;
    for (int drop = LOCAL_K; drop > k; --drop) {
        --heap_size;
        work_dist[0] = work_dist[heap_size];
        work_idx[0] = work_idx[heap_size];
        sift_down_max_heap<LOCAL_K>(work_dist, work_idx, heap_size, 0);
    }
    for (int out = k - 1; out >= 0; --out) {
        out_dist[out] = work_dist[0];
        out_idx[out] = static_cast<idx_t>(work_idx[0]);
        --heap_size;
        work_dist[0] = work_dist[heap_size];
        work_idx[0] = work_idx[heap_size];
        sift_down_max_heap<LOCAL_K>(work_dist, work_idx, heap_size, 0);
    }
}

template <int LOCAL_K>
__device__ __forceinline__ void write_heap_topk_sorted_ascending_int(
    const float* in_dist,
    const int* in_idx,
    int k,
    float* out_dist,
    int* out_idx)
{
    float work_dist[LOCAL_K];
    int work_idx[LOCAL_K];
#pragma unroll
    for (int i = 0; i < LOCAL_K; ++i) {
        work_dist[i] = in_dist[i];
        work_idx[i] = in_idx[i];
    }
    int heap_size = LOCAL_K;
    for (int drop = LOCAL_K; drop > k; --drop) {
        --heap_size;
        work_dist[0] = work_dist[heap_size];
        work_idx[0] = work_idx[heap_size];
        sift_down_max_heap<LOCAL_K>(work_dist, work_idx, heap_size, 0);
    }
    for (int out = k - 1; out >= 0; --out) {
        out_dist[out] = work_dist[0];
        out_idx[out] = work_idx[0];
        --heap_size;
        work_dist[0] = work_dist[heap_size];
        work_idx[0] = work_idx[heap_size];
        sift_down_max_heap<LOCAL_K>(work_dist, work_idx, heap_size, 0);
    }
}


template <int LOCAL_K>
__device__ __forceinline__ void warp_min_pair(float& value, int& index, int& owner_lane)
{
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_value = __shfl_down_sync(0xffffffff, value, offset);
        const int other_index = __shfl_down_sync(0xffffffff, index, offset);
        const int other_owner = __shfl_down_sync(0xffffffff, owner_lane, offset);
        if (other_value < value || (other_value == value && other_index < index)) {
            value = other_value;
            index = other_index;
            owner_lane = other_owner;
        }
    }
}

template <int LOCAL_K>
__device__ __forceinline__ void write_warp_merged_topk_idx_t(
    float* lane_heap_dist,
    int* lane_heap_idx,
    float* lane_dist,
    int* lane_idx,
    float* selected_dist,
    int* selected_idx,
    float* out_dist,
    idx_t* out_idx,
    size_t out_base,
    int k)
{
    const int lane = threadIdx.x & 31;
    write_heap_topk_sorted_ascending_int<LOCAL_K>(
        lane_heap_dist,
        lane_heap_idx,
        LOCAL_K,
        lane_dist + static_cast<size_t>(lane) * LOCAL_K,
        lane_idx + static_cast<size_t>(lane) * LOCAL_K);
    __syncwarp();

    int cursor = 0;
    for (int out = 0; out < k; ++out) {
        float candidate_dist = (cursor < LOCAL_K)
            ? lane_dist[static_cast<size_t>(lane) * LOCAL_K + cursor]
            : FLT_MAX;
        int candidate_idx = (cursor < LOCAL_K)
            ? lane_idx[static_cast<size_t>(lane) * LOCAL_K + cursor]
            : -1;
        int owner_lane = lane;
        warp_min_pair<LOCAL_K>(candidate_dist, candidate_idx, owner_lane);
        candidate_dist = __shfl_sync(0xffffffff, candidate_dist, 0);
        candidate_idx = __shfl_sync(0xffffffff, candidate_idx, 0);
        owner_lane = __shfl_sync(0xffffffff, owner_lane, 0);
        if (lane == 0) {
            selected_dist[out] = candidate_dist;
            selected_idx[out] = candidate_idx;
        }
        if (lane == owner_lane) {
            ++cursor;
        }
    }
    __syncwarp();
    if (lane < k) {
        out_dist[out_base + lane] = selected_dist[lane];
        out_idx[out_base + lane] = static_cast<idx_t>(selected_idx[lane]);
    }
#pragma unroll
    for (int base = 32; base < LOCAL_K; base += 32) {
        if (lane + base < k) {
            out_dist[out_base + lane + base] = selected_dist[lane + base];
            out_idx[out_base + lane + base] = static_cast<idx_t>(selected_idx[lane + base]);
        }
    }
}


template <int LOCAL_K, int THREAD_K>
__global__ void tile_select_l2_topk_kernel(
    const float* __restrict__ inner,
    const float* __restrict__ query_norm,
    const float* __restrict__ centroid_norm,
    int n_query,
    int n_centroids,
    int n_tiles,
    float* __restrict__ tile_dist,
    idx_t* __restrict__ tile_idx)
{
    const int q = blockIdx.x;
    const int tile = blockIdx.y;
    const int tid = threadIdx.x;
    if (q >= n_query || tile >= n_tiles) return;

    __shared__ float shared_dist[kThreadsPerBlock * THREAD_K];
    __shared__ int shared_idx[kThreadsPerBlock * THREAD_K];

    float local_dist[THREAD_K];
    int local_idx[THREAD_K];
    init_topk_fixed<THREAD_K>(local_dist, local_idx);

    const int begin = tile * kCoarseL2TileTopKTileSize;
    const int end = min(begin + kCoarseL2TileTopKTileSize, n_centroids);
    const float qn = query_norm[q];
    const float qn2 = qn * qn;
    const float* row_inner = inner + static_cast<size_t>(q) * n_centroids;

    for (int c = begin + tid; c < end; c += blockDim.x) {
        const float cn = centroid_norm[c];
        const float dist = qn2 + cn * cn - 2.0f * row_inner[c];
        insert_topk(dist, c, THREAD_K, local_dist, local_idx);
    }

#pragma unroll
    for (int i = 0; i < THREAD_K; ++i) {
        const int pos = tid * THREAD_K + i;
        shared_dist[pos] = local_dist[i];
        shared_idx[pos] = local_idx[i];
    }
    __syncthreads();

    const size_t out_base = (static_cast<size_t>(q) * n_tiles + tile) * LOCAL_K;
    if (tid < 32) {
        float block_dist[LOCAL_K];
        int block_idx[LOCAL_K];
        init_topk_fixed<LOCAL_K>(block_dist, block_idx);

        const int total_candidates = blockDim.x * THREAD_K;
        for (int pos = tid; pos < total_candidates; pos += 32) {
            insert_topk(shared_dist[pos], shared_idx[pos], LOCAL_K, block_dist, block_idx);
        }

        __shared__ float lane_dist[32 * LOCAL_K];
        __shared__ int lane_idx[32 * LOCAL_K];
        __shared__ float selected_dist[LOCAL_K];
        __shared__ int selected_idx[LOCAL_K];
        write_warp_merged_topk_idx_t<LOCAL_K>(
            block_dist,
            block_idx,
            lane_dist,
            lane_idx,
            selected_dist,
            selected_idx,
            tile_dist,
            tile_idx,
            out_base,
            LOCAL_K);
    }
}

template <int LOCAL_K, int THREAD_K>
__global__ void tile_merge_l2_topk_kernel(
    const float* __restrict__ tile_dist,
    const idx_t* __restrict__ tile_idx,
    int n_query,
    int n_tiles,
    int k,
    float* __restrict__ out_dist,
    idx_t* __restrict__ out_idx)
{
    const int q = blockIdx.x;
    const int tid = threadIdx.x;
    if (q >= n_query) return;

    float local_dist[THREAD_K];
    int local_idx[THREAD_K];
    init_topk_fixed<THREAD_K>(local_dist, local_idx);

    const int total_candidates = n_tiles * LOCAL_K;
    const size_t base = static_cast<size_t>(q) * total_candidates;
    for (int pos = tid; pos < total_candidates; pos += blockDim.x) {
        const idx_t idx = tile_idx[base + pos];
        insert_topk(tile_dist[base + pos], static_cast<int>(idx), THREAD_K, local_dist, local_idx);
    }

    __shared__ float shared_dist[kThreadsPerBlock * THREAD_K];
    __shared__ int shared_idx[kThreadsPerBlock * THREAD_K];
#pragma unroll
    for (int i = 0; i < THREAD_K; ++i) {
        const int pos = tid * THREAD_K + i;
        shared_dist[pos] = local_dist[i];
        shared_idx[pos] = local_idx[i];
    }
    __syncthreads();

    if (tid < 32) {
        float block_dist[LOCAL_K];
        int block_idx[LOCAL_K];
        init_topk_fixed<LOCAL_K>(block_dist, block_idx);

        const int shared_candidates = blockDim.x * THREAD_K;
        for (int pos = tid; pos < shared_candidates; pos += 32) {
            insert_topk(shared_dist[pos], shared_idx[pos], LOCAL_K, block_dist, block_idx);
        }

        __shared__ float lane_dist[32 * LOCAL_K];
        __shared__ int lane_idx[32 * LOCAL_K];
        __shared__ float selected_dist[LOCAL_K];
        __shared__ int selected_idx[LOCAL_K];
        write_warp_merged_topk_idx_t<LOCAL_K>(
            block_dist,
            block_idx,
            lane_dist,
            lane_idx,
            selected_dist,
            selected_idx,
            out_dist,
            out_idx,
            static_cast<size_t>(q) * k,
            k);
    }
}

template <int LOCAL_K, int THREAD_K>
bool launch_tile_topk(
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
    tile_select_l2_topk_kernel<LOCAL_K, THREAD_K>
        <<<dim3(n_query, n_tiles), kThreadsPerBlock, 0, stream>>>(
            d_inner_product,
            d_query_norm,
            d_centroid_norm,
            n_query,
            n_centroids,
            n_tiles,
            d_scratch_dist,
            d_scratch_idx);
    CUDA_LAUNCH_CHECK("tile_select_l2_topk_kernel");

    tile_merge_l2_topk_kernel<LOCAL_K, THREAD_K>
        <<<n_query, kThreadsPerBlock, 0, stream>>>(
            d_scratch_dist,
            d_scratch_idx,
            n_query,
            n_tiles,
            k,
            d_out_dist,
            d_out_idx);
    CUDA_LAUNCH_CHECK("tile_merge_l2_topk_kernel");
    return true;
}



}  // namespace

namespace insituann {
namespace coarse {

size_t l2_tile_topk_heap_scratch_elements(int max_query, int n_centroids, int k) {
    if (max_query <= 0 || n_centroids <= 0 || k <= 0 || k > 32) return 0;
    const int local_k = (k <= 1) ? 1 : ((k <= 2) ? 2 : ((k <= 4) ? 4 : ((k <= 8) ? 8 : ((k <= 16) ? 16 : 32))));
    const int n_tiles = (n_centroids + kCoarseL2TileTopKTileSize - 1) / kCoarseL2TileTopKTileSize;
    return static_cast<size_t>(max_query) * static_cast<size_t>(n_tiles) * static_cast<size_t>(local_k);
}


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
    cudaStream_t stream)
{
    if (!d_inner_product || !d_query_norm || !d_centroid_norm || !d_out_dist || !d_out_idx ||
        !d_scratch_dist || !d_scratch_idx || n_query <= 0 || n_centroids <= 0 ||
        k <= 0 || k > 32) {
        return false;
    }

    if (k <= 1) {
        return launch_tile_topk<1, 1>(
            d_inner_product, d_query_norm, d_centroid_norm, n_query, n_centroids, k,
            d_out_dist, d_out_idx, d_scratch_dist, d_scratch_idx, stream);
    }
    if (k <= 2) {
        return launch_tile_topk<2, 1>(
            d_inner_product, d_query_norm, d_centroid_norm, n_query, n_centroids, k,
            d_out_dist, d_out_idx, d_scratch_dist, d_scratch_idx, stream);
    }
    if (k <= 4) {
        return launch_tile_topk<4, 2>(
            d_inner_product, d_query_norm, d_centroid_norm, n_query, n_centroids, k,
            d_out_dist, d_out_idx, d_scratch_dist, d_scratch_idx, stream);
    }
    if (k <= 8) {
        return launch_tile_topk<8, 2>(
            d_inner_product, d_query_norm, d_centroid_norm, n_query, n_centroids, k,
            d_out_dist, d_out_idx, d_scratch_dist, d_scratch_idx, stream);
    }
    if (k <= 16) {
        return launch_tile_topk<16, 4>(
            d_inner_product, d_query_norm, d_centroid_norm, n_query, n_centroids, k,
            d_out_dist, d_out_idx, d_scratch_dist, d_scratch_idx, stream);
    }
    return launch_tile_topk<32, 8>(
        d_inner_product, d_query_norm, d_centroid_norm, n_query, n_centroids, k,
        d_out_dist, d_out_idx, d_scratch_dist, d_scratch_idx, stream);
}


}  // namespace coarse
}  // namespace insituann
