#include "search/ivfpq/stage/coarse_rpq_metadata.cuh"

#include <cfloat>

#include "utils/check_cuda_error.cuh"

namespace {

__device__ __forceinline__ int rpq_extra_source_count(
    idx_t cid_idx,
    const int* __restrict__ cluster_source_offsets,
    int n_total_clusters)
{
    if (!cluster_source_offsets || cid_idx < 0 || cid_idx >= n_total_clusters) return 0;
    const int cid = static_cast<int>(cid_idx);
    return max(0, cluster_source_offsets[cid + 1] - cluster_source_offsets[cid] - 1);
}

__global__ void merge_tile_topk_with_rpq_source_counts_kernel(
    float* __restrict__ global_dist,
    idx_t* __restrict__ global_idx,
    const float* __restrict__ tile_dist,
    const idx_t* __restrict__ tile_idx,
    const int* __restrict__ cluster_source_offsets,
    int n_query,
    int global_k,
    int tile_k,
    int n_total_clusters,
    int cluster_offset,
    int* __restrict__ rpq_source_counts)
{
    const int q = blockIdx.x;
    if (q >= n_query || threadIdx.x != 0) return;

    float* gdist = global_dist + (size_t)q * global_k;
    idx_t* gidx = global_idx + (size_t)q * global_k;
    const float* ldist = tile_dist + (size_t)q * tile_k;
    const idx_t* lidx = tile_idx + (size_t)q * tile_k;
    int* counts = rpq_source_counts ? rpq_source_counts + (size_t)q * global_k : nullptr;

    for (int i = 0; i < tile_k; ++i) {
        const float cand_dist = ldist[i];
        idx_t cand_idx = lidx[i];
        if (cand_idx < 0 || !(cand_dist < FLT_MAX)) continue;
        cand_idx += static_cast<idx_t>(cluster_offset);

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
            if (counts) {
                counts[worst_pos] = rpq_extra_source_count(
                    cand_idx, cluster_source_offsets, n_total_clusters);
            }
        }
    }
}

__global__ void build_rpq_source_counts_from_topnprobe_kernel(
    const idx_t* __restrict__ top_nprobe,
    const int* __restrict__ cluster_source_offsets,
    int n_query,
    int n_total_clusters,
    int n_probes,
    int* __restrict__ source_counts)
{
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_query * n_probes;
    if (pos >= total) return;
    source_counts[pos] = rpq_extra_source_count(
        top_nprobe[pos], cluster_source_offsets, n_total_clusters);
    if (pos == total - 1) source_counts[total] = 0;
}

}  // namespace

namespace insituann {
namespace coarse {

void merge_tile_topk_with_rpq_source_counts(
    float* d_global_dist,
    idx_t* d_global_index,
    const float* d_tile_dist,
    const idx_t* d_tile_index,
    const int* d_cluster_source_offsets,
    int n_query,
    int global_k,
    int tile_k,
    int n_total_clusters,
    int cluster_offset,
    int* d_rpq_source_counts,
    cudaStream_t stream)
{
    if (!d_global_dist || !d_global_index || !d_tile_dist || !d_tile_index ||
        n_query <= 0 || global_k <= 0 || tile_k <= 0) {
        return;
    }
    merge_tile_topk_with_rpq_source_counts_kernel<<<n_query, 1, 0, stream>>>(
        d_global_dist,
        d_global_index,
        d_tile_dist,
        d_tile_index,
        d_cluster_source_offsets,
        n_query,
        global_k,
        tile_k,
        n_total_clusters,
        cluster_offset,
        d_rpq_source_counts);
    CUDA_LAUNCH_CHECK("merge_tile_topk_with_rpq_source_counts_kernel");
}

void build_rpq_source_counts_from_topnprobe(
    const idx_t* d_top_nprobe,
    const int* d_cluster_source_offsets,
    int n_query,
    int n_total_clusters,
    int n_probes,
    int* d_rpq_source_counts,
    cudaStream_t stream)
{
    if (!d_top_nprobe || !d_cluster_source_offsets || !d_rpq_source_counts ||
        n_query <= 0 || n_probes <= 0) {
        return;
    }
    const int total = n_query * n_probes;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    build_rpq_source_counts_from_topnprobe_kernel<<<blocks, threads, 0, stream>>>(
        d_top_nprobe,
        d_cluster_source_offsets,
        n_query,
        n_total_clusters,
        n_probes,
        d_rpq_source_counts);
    CUDA_LAUNCH_CHECK("build_rpq_source_counts_from_topnprobe_kernel");
}

}  // namespace coarse
}  // namespace insituann
