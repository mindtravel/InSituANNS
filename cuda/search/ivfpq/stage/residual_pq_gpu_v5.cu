#include "search/ivfpq/stage/residual_pq_gpu.cuh"
#include "search/ivfpq/stage/residual_pq_gpu_detail.cuh"
#include "utils/check_cuda_error.cuh"

#include <cub/cub.cuh>

#include <algorithm>
#include <cfloat>
#include <cstdlib>

namespace {

using namespace insituann::search::rpq_detail;

static int v5_worker_blocks_default() {
    const char* env = std::getenv("INSITUANN_RPQ_WORKER_BLOCKS");
    if (!env || !*env) return 512;
    const int v = std::atoi(env);
    if (v < 1) return 512;
    return std::min(v, 8192);
}

__global__ void residual_pq_v5_count_extra_sources_kernel(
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
    int count = 0;
    const idx_t cid_idx = top_nprobe[pos];
    if (cid_idx >= 0 && cid_idx < n_total_clusters) {
        const int cid = (int)cid_idx;
        count = max(0, cluster_source_offsets[cid + 1] - cluster_source_offsets[cid] - 1);
    }
    source_counts[pos] = count;
    if (pos == total - 1) source_counts[total] = 0;
}

__global__ void residual_pq_v5_fill_extra_sources_kernel(
    const idx_t* __restrict__ top_nprobe,
    const int* __restrict__ cluster_source_offsets,
    const int4* __restrict__ physical_source_meta,
    const int* __restrict__ source_offsets,
    int n_query,
    int n_total_clusters,
    int n_probes,
    int4* __restrict__ source_meta)
{
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_query * n_probes;
    if (pos >= total) return;
    const int q = pos / n_probes;
    const idx_t cid_idx = top_nprobe[pos];
    if (cid_idx < 0 || cid_idx >= n_total_clusters) return;
    const int cid = (int)cid_idx;
    const int begin = cluster_source_offsets[cid] + 1;
    const int end = cluster_source_offsets[cid + 1];
    const int out = source_offsets[pos];
    for (int src = begin; src < end; ++src) {
        const int4 meta = physical_source_meta[src];
        source_meta[out + src - begin] = make_int4(q, meta.x, meta.y, meta.z);
    }
}

template <int PQ_M, int LOCAL_K, int WARPS_PER_BLOCK, int THREAD_K>
__global__ void residual_pq_v5_normal_topk_kernel(
    const float* __restrict__ queries,
    const float* __restrict__ centroids,
    const idx_t* __restrict__ top_nprobe,
    const uint8_t* __restrict__ pq_codes,
    const long long* __restrict__ cluster_offsets,
    const int* __restrict__ cluster_source_offsets,
    const int4* __restrict__ physical_source_meta,
    const float* __restrict__ codebook,
    int n_query,
    int dim,
    int n_total_clusters,
    int n_probes,
    int local_k,
    int* __restrict__ candidate_idx,
    float* __restrict__ candidate_dist)
{
    extern __shared__ float lut[];
    const int q = blockIdx.x;
    const int p = blockIdx.y;
    const int tid = threadIdx.x;
    if (q >= n_query || p >= n_probes) return;

    const size_t out_base = ((size_t)q * n_probes + p) * local_k;
    const idx_t cid_idx = top_nprobe[(size_t)q * n_probes + p];
    if (cid_idx < 0 || cid_idx >= n_total_clusters) {
        for (int i = tid; i < local_k; i += blockDim.x) {
            candidate_dist[out_base + i] = FLT_MAX;
            candidate_idx[out_base + i] = -1;
        }
        return;
    }

    const int cid = (int)cid_idx;
    const int src = cluster_source_offsets[cid];
    const int4 meta = physical_source_meta[src];
    const int begin = meta.y;
    const int end = meta.z;
    if (meta.x != cid || begin >= end) {
        for (int i = tid; i < local_k; i += blockDim.x) {
            candidate_dist[out_base + i] = FLT_MAX;
            candidate_idx[out_base + i] = -1;
        }
        return;
    }

    for (int x = tid; x < PQ_M * kResidualPqK; x += blockDim.x) {
        const int m = x / kResidualPqK;
        const int k = x - m * kResidualPqK;
        const float* qv = queries + (size_t)q * dim + (size_t)m * 8;
        const float* cv = centroids + (size_t)cid * dim + (size_t)m * 8;
        const float* cb = codebook + ((size_t)m * kResidualPqK + k) * 8;
        float acc = 0.0f;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            const float r = qv[d] - cv[d] - cb[d];
            acc = fmaf(r, r, acc);
        }
        lut[m * kResidualPqLutStride + k] = acc;
    }
    __syncthreads();

    constexpr int kWarpOutK = (LOCAL_K == 32 && WARPS_PER_BLOCK == 4) ? 16 : LOCAL_K;
    __shared__ float warp_dist[WARPS_PER_BLOCK * kWarpOutK];
    __shared__ int warp_idx[WARPS_PER_BLOCK * kWarpOutK];
    float local_dist[THREAD_K];
    int local_idx[THREAD_K];
    init_topk_fixed<THREAD_K>(local_dist, local_idx);

    const long long base = cluster_offsets[cid];
    for (int vi = begin + tid; vi < end; vi += blockDim.x) {
        const float dist = adc_lut<PQ_M>(lut, pq_codes, (size_t)base + (size_t)vi);
        insert_topk(dist, (int)(base + vi), THREAD_K, local_dist, local_idx);
    }

    sort_thread_candidates_across_warp<THREAD_K>(local_dist, local_idx);
    if constexpr (LOCAL_K == 32 && WARPS_PER_BLOCK == 2 && kWarpOutK == LOCAL_K) {
        write_warp_topk_from_sorted_thread_candidates_bitonic_pair<LOCAL_K, THREAD_K>(
            local_dist, local_idx, warp_dist, warp_idx);
    } else if constexpr (kWarpOutK == LOCAL_K) {
        write_warp_topk_from_sorted_thread_candidates<LOCAL_K, THREAD_K>(
            local_dist, local_idx, warp_dist, warp_idx);
    } else {
        write_warp_topk_from_sorted_thread_candidates_limited<kWarpOutK, THREAD_K>(
            local_dist, local_idx, warp_dist, warp_idx);
    }
    __syncwarp();
    __syncthreads();

    constexpr int kBlockMergeItems =
        ((WARPS_PER_BLOCK * kWarpOutK + 31) / 32 <= 2) ? 2 : 4;
    if (tid < 32) {
        if constexpr (LOCAL_K == 32 && WARPS_PER_BLOCK == 2 && kWarpOutK == LOCAL_K) {
            write_block_topk_from_2warp32_bitonic_candidates_linear<LOCAL_K>(
                warp_dist, warp_idx, out_base, candidate_dist, candidate_idx);
        } else if constexpr (kWarpOutK == LOCAL_K) {
                write_block_topk_from_warp_candidates_linear<
                    LOCAL_K, WARPS_PER_BLOCK, kBlockMergeItems>(
                    warp_dist, warp_idx, local_k, out_base, candidate_dist, candidate_idx);
        } else {
                write_block_topk_from_limited_warp_candidates_linear<
                    LOCAL_K, WARPS_PER_BLOCK, kWarpOutK, kBlockMergeItems>(
                    warp_dist, warp_idx, local_k, out_base, candidate_dist, candidate_idx);
        }
    }
}

template <int PQ_M, int LOCAL_K, int WARPS_PER_BLOCK, int THREAD_K>
__global__ void residual_pq_v5_extra_worker_kernel(
    const float* __restrict__ queries,
    const float* __restrict__ centroids,
    const uint8_t* __restrict__ pq_codes,
    const long long* __restrict__ cluster_offsets,
    const float* __restrict__ codebook,
    const int4* __restrict__ source_meta,
    const int* __restrict__ source_offsets,
    int* __restrict__ task_counter,
    int probe_entries,
    int normal_sources,
    int dim,
    int local_k,
    int* __restrict__ candidate_idx,
    float* __restrict__ candidate_dist)
{
    extern __shared__ float lut[];
    __shared__ int task_pos;
    constexpr int kWarpOutK = (LOCAL_K == 32 && WARPS_PER_BLOCK == 4) ? 16 : LOCAL_K;
    __shared__ float warp_dist[WARPS_PER_BLOCK * kWarpOutK];
    __shared__ int warp_idx[WARPS_PER_BLOCK * kWarpOutK];
    const int tid = threadIdx.x;
    while (true) {
        if (tid == 0) task_pos = atomicAdd(task_counter, 1);
        __syncthreads();
        const int pos = task_pos;
        if (pos >= probe_entries) return;

        const int begin_src = source_offsets[pos];
        const int end_src = source_offsets[pos + 1];
        if (begin_src >= end_src) {
            continue;
        }

        const int4 first_meta = source_meta[begin_src];
        const int q = first_meta.x;
        const int cid = first_meta.y;
        if (q < 0 || cid < 0) {
            continue;
        }

        for (int x = tid; x < PQ_M * kResidualPqK; x += blockDim.x) {
            const int m = x / kResidualPqK;
            const int k = x - m * kResidualPqK;
            const float* qv = queries + (size_t)q * dim + (size_t)m * 8;
            const float* cv = centroids + (size_t)cid * dim + (size_t)m * 8;
            const float* cb = codebook + ((size_t)m * kResidualPqK + k) * 8;
            float acc = 0.0f;
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const float r = qv[d] - cv[d] - cb[d];
                acc = fmaf(r, r, acc);
            }
            lut[m * kResidualPqLutStride + k] = acc;
        }
        __syncthreads();

        for (int src = begin_src; src < end_src; ++src) {
            const int4 meta = source_meta[src];
            const int begin = meta.z;
            const int end = meta.w;
            const size_t out_base = ((size_t)normal_sources + (size_t)src) * local_k;

            float local_dist[THREAD_K];
            int local_idx[THREAD_K];
            init_topk_fixed<THREAD_K>(local_dist, local_idx);

            const long long base = cluster_offsets[cid];
            for (int vi = begin + tid; vi < end; vi += blockDim.x) {
                const float dist = adc_lut<PQ_M>(lut, pq_codes, (size_t)base + (size_t)vi);
                insert_topk(dist, (int)(base + vi), THREAD_K, local_dist, local_idx);
            }

            sort_thread_candidates_across_warp<THREAD_K>(local_dist, local_idx);
            if constexpr (LOCAL_K == 32 && WARPS_PER_BLOCK == 2 && kWarpOutK == LOCAL_K) {
                write_warp_topk_from_sorted_thread_candidates_bitonic_pair<LOCAL_K, THREAD_K>(
                    local_dist, local_idx, warp_dist, warp_idx);
            } else if constexpr (kWarpOutK == LOCAL_K) {
                write_warp_topk_from_sorted_thread_candidates<LOCAL_K, THREAD_K>(
                    local_dist, local_idx, warp_dist, warp_idx);
            } else {
                write_warp_topk_from_sorted_thread_candidates_limited<kWarpOutK, THREAD_K>(
                    local_dist, local_idx, warp_dist, warp_idx);
            }
            __syncwarp();
            __syncthreads();

            constexpr int kBlockMergeItems =
                ((WARPS_PER_BLOCK * kWarpOutK + 31) / 32 <= 2) ? 2 : 4;
            if (tid < 32) {
                if constexpr (LOCAL_K == 32 && WARPS_PER_BLOCK == 2 && kWarpOutK == LOCAL_K) {
                    write_block_topk_from_2warp32_bitonic_candidates_linear<LOCAL_K>(
                        warp_dist, warp_idx, out_base, candidate_dist, candidate_idx);
                } else if constexpr (kWarpOutK == LOCAL_K) {
                        write_block_topk_from_warp_candidates_linear<
                            LOCAL_K, WARPS_PER_BLOCK, kBlockMergeItems>(
                            warp_dist, warp_idx, local_k, out_base, candidate_dist, candidate_idx);
                } else {
                        write_block_topk_from_limited_warp_candidates_linear<
                            LOCAL_K, WARPS_PER_BLOCK, kWarpOutK, kBlockMergeItems>(
                            warp_dist, warp_idx, local_k, out_base, candidate_dist, candidate_idx);
                }
            }
            __syncthreads();
        }
    }
}

template <int PQ_M, int LOCAL_K, int WARPS_PER_BLOCK>
static void launch_v5_normal_by_local_k(
    int thread_k,
    dim3 grid,
    size_t shmem,
    cudaStream_t stream,
    const float* d_queries,
    const float* d_centroids,
    const idx_t* d_top_nprobe,
    const uint8_t* d_pq_codes,
    const long long* d_cluster_offsets,
    const int* d_cluster_source_offsets,
    const int4* d_physical_source_meta,
    const float* d_codebook,
    int n_query,
    int dim,
    int n_total_clusters,
    int n_probes,
    int local_k,
    int* d_probe_candidate_idx,
    float* d_probe_candidate_dist)
{
    const int block_threads = WARPS_PER_BLOCK * 32;
    if (thread_k <= 4) {
        residual_pq_v5_normal_topk_kernel<PQ_M, LOCAL_K, WARPS_PER_BLOCK, 4>
            <<<grid, block_threads, shmem, stream>>>(
                d_queries, d_centroids, d_top_nprobe, d_pq_codes, d_cluster_offsets,
                d_cluster_source_offsets, d_physical_source_meta, d_codebook, n_query,
                dim, n_total_clusters, n_probes, local_k, d_probe_candidate_idx,
                d_probe_candidate_dist);
    } else if (thread_k <= 8) {
        residual_pq_v5_normal_topk_kernel<PQ_M, LOCAL_K, WARPS_PER_BLOCK, 8>
            <<<grid, block_threads, shmem, stream>>>(
                d_queries, d_centroids, d_top_nprobe, d_pq_codes, d_cluster_offsets,
                d_cluster_source_offsets, d_physical_source_meta, d_codebook, n_query,
                dim, n_total_clusters, n_probes, local_k, d_probe_candidate_idx,
                d_probe_candidate_dist);
    } else {
        residual_pq_v5_normal_topk_kernel<PQ_M, LOCAL_K, WARPS_PER_BLOCK, 16>
            <<<grid, block_threads, shmem, stream>>>(
                d_queries, d_centroids, d_top_nprobe, d_pq_codes, d_cluster_offsets,
                d_cluster_source_offsets, d_physical_source_meta, d_codebook, n_query,
                dim, n_total_clusters, n_probes, local_k, d_probe_candidate_idx,
                d_probe_candidate_dist);
    }
}

template <int PQ_M>
static void launch_v5_normal_by_m(
    const insituann::search::ResidualPQGpuSearchSpec& spec,
    dim3 grid,
    size_t shmem,
    cudaStream_t stream,
    const float* d_queries,
    const float* d_centroids,
    const idx_t* d_top_nprobe,
    const uint8_t* d_pq_codes,
    const long long* d_cluster_offsets,
    const int* d_cluster_source_offsets,
    const int4* d_physical_source_meta,
    const float* d_codebook,
    int n_query,
    int dim,
    int n_total_clusters,
    int n_probes,
    int* d_probe_candidate_idx,
    float* d_probe_candidate_dist)
{
    if (spec.local_k == 10) {
        launch_v5_normal_by_local_k<PQ_M, 10, 8>(
            spec.thread_k, grid, shmem, stream, d_queries, d_centroids, d_top_nprobe,
            d_pq_codes, d_cluster_offsets, d_cluster_source_offsets, d_physical_source_meta,
            d_codebook, n_query, dim, n_total_clusters, n_probes, spec.local_k,
            d_probe_candidate_idx, d_probe_candidate_dist);
    } else if (spec.local_k == 16) {
        launch_v5_normal_by_local_k<PQ_M, 16, 4>(
            spec.thread_k, grid, shmem, stream, d_queries, d_centroids, d_top_nprobe,
            d_pq_codes, d_cluster_offsets, d_cluster_source_offsets, d_physical_source_meta,
            d_codebook, n_query, dim, n_total_clusters, n_probes, spec.local_k,
            d_probe_candidate_idx, d_probe_candidate_dist);
    } else {
        launch_v5_normal_by_local_k<PQ_M, 32, 2>(
            spec.thread_k, grid, shmem, stream, d_queries, d_centroids, d_top_nprobe,
            d_pq_codes, d_cluster_offsets, d_cluster_source_offsets, d_physical_source_meta,
            d_codebook, n_query, dim, n_total_clusters, n_probes, spec.local_k,
            d_probe_candidate_idx, d_probe_candidate_dist);
    }
}

template <int PQ_M, int LOCAL_K, int WARPS_PER_BLOCK>
static void launch_v5_extra_by_local_k(
    int thread_k,
    int worker_blocks,
    int probe_entries,
    int normal_sources,
    size_t shmem,
    cudaStream_t stream,
    const float* d_queries,
    const float* d_centroids,
    const uint8_t* d_pq_codes,
    const long long* d_cluster_offsets,
    const float* d_codebook,
    const int4* d_source_meta,
    const int* d_source_offsets,
    int* d_task_counter,
    int dim,
    int local_k,
    int* d_probe_candidate_idx,
    float* d_probe_candidate_dist)
{
    const int block_threads = WARPS_PER_BLOCK * 32;
    if (thread_k <= 4) {
        residual_pq_v5_extra_worker_kernel<PQ_M, LOCAL_K, WARPS_PER_BLOCK, 4>
            <<<worker_blocks, block_threads, shmem, stream>>>(
                d_queries, d_centroids, d_pq_codes, d_cluster_offsets, d_codebook,
                d_source_meta, d_source_offsets, d_task_counter, probe_entries, normal_sources, dim,
                local_k, d_probe_candidate_idx, d_probe_candidate_dist);
    } else if (thread_k <= 8) {
        residual_pq_v5_extra_worker_kernel<PQ_M, LOCAL_K, WARPS_PER_BLOCK, 8>
            <<<worker_blocks, block_threads, shmem, stream>>>(
                d_queries, d_centroids, d_pq_codes, d_cluster_offsets, d_codebook,
                d_source_meta, d_source_offsets, d_task_counter, probe_entries, normal_sources, dim,
                local_k, d_probe_candidate_idx, d_probe_candidate_dist);
    } else {
        residual_pq_v5_extra_worker_kernel<PQ_M, LOCAL_K, WARPS_PER_BLOCK, 16>
            <<<worker_blocks, block_threads, shmem, stream>>>(
                d_queries, d_centroids, d_pq_codes, d_cluster_offsets, d_codebook,
                d_source_meta, d_source_offsets, d_task_counter, probe_entries, normal_sources, dim,
                local_k, d_probe_candidate_idx, d_probe_candidate_dist);
    }
}

template <int PQ_M>
static void launch_v5_extra_by_m(
    const insituann::search::ResidualPQGpuSearchSpec& spec,
    int worker_blocks,
    int probe_entries,
    int normal_sources,
    size_t shmem,
    cudaStream_t stream,
    const float* d_queries,
    const float* d_centroids,
    const uint8_t* d_pq_codes,
    const long long* d_cluster_offsets,
    const float* d_codebook,
    const int4* d_source_meta,
    const int* d_source_offsets,
    int* d_task_counter,
    int dim,
    int* d_probe_candidate_idx,
    float* d_probe_candidate_dist)
{
    if (spec.local_k == 10) {
        launch_v5_extra_by_local_k<PQ_M, 10, 8>(
            spec.thread_k, worker_blocks, probe_entries, normal_sources, shmem, stream,
            d_queries, d_centroids, d_pq_codes, d_cluster_offsets, d_codebook,
            d_source_meta, d_source_offsets, d_task_counter, dim, spec.local_k, d_probe_candidate_idx,
            d_probe_candidate_dist);
    } else if (spec.local_k == 16) {
        launch_v5_extra_by_local_k<PQ_M, 16, 4>(
            spec.thread_k, worker_blocks, probe_entries, normal_sources, shmem, stream,
            d_queries, d_centroids, d_pq_codes, d_cluster_offsets, d_codebook,
            d_source_meta, d_source_offsets, d_task_counter, dim, spec.local_k, d_probe_candidate_idx,
            d_probe_candidate_dist);
    } else {
        launch_v5_extra_by_local_k<PQ_M, 32, 2>(
            spec.thread_k, worker_blocks, probe_entries, normal_sources, shmem, stream,
            d_queries, d_centroids, d_pq_codes, d_cluster_offsets, d_codebook,
            d_source_meta, d_source_offsets, d_task_counter, dim, spec.local_k, d_probe_candidate_idx,
            d_probe_candidate_dist);
    }
}

}  // namespace

bool residual_pq_compact_worklist_v5_supported(
    const insituann::search::ResidualPQGpuSearchSpec& spec,
    int pq_codes_aosoa_tile,
    bool use_rowmajor,
    int n_probes,
    int max_sources_per_cluster)
{
    (void)n_probes;
    return spec.impl == insituann::search::ResidualPQGpuImpl::CompactWorklist &&
           use_rowmajor &&
           pq_codes_aosoa_tile == 0 &&
           max_sources_per_cluster >= 1 &&
           spec.max_splits_per_probe > 1 &&
           spec.global_k <= 256 &&
           spec.pq_k == 256 &&
           (spec.pq_m == 12 || spec.pq_m == 16 || spec.pq_m == 25) &&
           (spec.local_k == 10 || spec.local_k == 16 || spec.local_k == 32);
}

void residual_pq_compact_worklist_v5_gpu(
    const float* d_queries,
    const float* d_centroids,
    const idx_t* d_top_nprobe,
    const uint8_t* d_pq_codes,
    const long long* d_cluster_offsets,
    const int* d_cluster_source_offsets,
    const int4* d_physical_source_meta,
    const float* d_codebook,
    int n_query,
    int dim,
    int n_total_clusters,
    int n_probes,
    const insituann::search::ResidualPQGpuSearchSpec& spec,
    int* d_probe_candidate_idx,
    float* d_probe_candidate_dist,
    int* d_source_counts,
    int* d_source_offsets,
    int4* d_source_meta,
    void* d_scan_temp,
    size_t scan_temp_bytes,
    bool source_counts_valid,
    int* reduce_nprobes,
    cudaStream_t stream)
{
    const int probe_entries = n_query * n_probes;
    if (spec.global_k > 256) {
        throw std::invalid_argument(
            "residual_pq_compact_worklist_v5_gpu: compact worklist requires global_k <= 256");
    }
    if (!d_cluster_source_offsets || !d_physical_source_meta ||
        !d_source_counts || !d_source_offsets || !d_source_meta ||
        !d_scan_temp || scan_temp_bytes == 0) {
        throw std::runtime_error("residual_pq_compact_worklist_v5_gpu: workspace is not allocated");
    }

    const int threads = 256;
    const int blocks = (probe_entries + threads - 1) / threads;
    const int normal_sources = probe_entries;
    const int max_extra_sources = probe_entries * std::max(0, max(1, spec.max_splits_per_probe) - 1);
    const int worker_blocks = std::min(probe_entries, v5_worker_blocks_default());
    const size_t shmem = (size_t)spec.pq_m * kResidualPqLutStride * sizeof(float);
    const dim3 normal_grid(n_query, n_probes);

    if (spec.pq_m == 12) {
        launch_v5_normal_by_m<12>(
            spec, normal_grid, shmem, stream, d_queries, d_centroids, d_top_nprobe,
            d_pq_codes, d_cluster_offsets, d_cluster_source_offsets, d_physical_source_meta,
            d_codebook, n_query, dim, n_total_clusters, n_probes, d_probe_candidate_idx,
            d_probe_candidate_dist);
    } else if (spec.pq_m == 16) {
        launch_v5_normal_by_m<16>(
            spec, normal_grid, shmem, stream, d_queries, d_centroids, d_top_nprobe,
            d_pq_codes, d_cluster_offsets, d_cluster_source_offsets, d_physical_source_meta,
            d_codebook, n_query, dim, n_total_clusters, n_probes, d_probe_candidate_idx,
            d_probe_candidate_dist);
    } else {
        launch_v5_normal_by_m<25>(
            spec, normal_grid, shmem, stream, d_queries, d_centroids, d_top_nprobe,
            d_pq_codes, d_cluster_offsets, d_cluster_source_offsets, d_physical_source_meta,
            d_codebook, n_query, dim, n_total_clusters, n_probes, d_probe_candidate_idx,
            d_probe_candidate_dist);
    }
    CUDA_LAUNCH_CHECK("residual_pq_v5_normal_topk_kernel");

    if (!source_counts_valid) {
        residual_pq_v5_count_extra_sources_kernel<<<blocks, threads, 0, stream>>>(
            d_top_nprobe,
            d_cluster_source_offsets,
            n_query,
            n_total_clusters,
            n_probes,
            d_source_counts);
        CUDA_LAUNCH_CHECK("residual_pq_v5_count_extra_sources_kernel");
    } else {
        CUDA_CHECK(cudaMemsetAsync(d_source_counts + probe_entries, 0, sizeof(int), stream));
    }

    cub::DeviceScan::ExclusiveSum(
        d_scan_temp,
        scan_temp_bytes,
        d_source_counts,
        d_source_offsets,
        probe_entries + 1,
        stream);
    CUDA_CHECK(cudaGetLastError());

    if (reduce_nprobes) *reduce_nprobes = normal_sources + max_extra_sources;
    if (max_extra_sources <= 0) return;

    residual_pq_v5_fill_extra_sources_kernel<<<blocks, threads, 0, stream>>>(
        d_top_nprobe,
        d_cluster_source_offsets,
        d_physical_source_meta,
        d_source_offsets,
        n_query,
        n_total_clusters,
        n_probes,
        d_source_meta);
    CUDA_LAUNCH_CHECK("residual_pq_v5_fill_extra_sources_kernel");

    CUDA_CHECK(cudaMemsetAsync(d_source_counts + probe_entries, 0, sizeof(int), stream));
    if (spec.pq_m == 12) {
        launch_v5_extra_by_m<12>(
            spec, worker_blocks, probe_entries, normal_sources, shmem, stream,
            d_queries, d_centroids, d_pq_codes, d_cluster_offsets, d_codebook,
            d_source_meta, d_source_offsets, d_source_counts + probe_entries, dim, d_probe_candidate_idx,
            d_probe_candidate_dist);
    } else if (spec.pq_m == 16) {
        launch_v5_extra_by_m<16>(
            spec, worker_blocks, probe_entries, normal_sources, shmem, stream,
            d_queries, d_centroids, d_pq_codes, d_cluster_offsets, d_codebook,
            d_source_meta, d_source_offsets, d_source_counts + probe_entries, dim, d_probe_candidate_idx,
            d_probe_candidate_dist);
    } else {
        launch_v5_extra_by_m<25>(
            spec, worker_blocks, probe_entries, normal_sources, shmem, stream,
            d_queries, d_centroids, d_pq_codes, d_cluster_offsets, d_codebook,
            d_source_meta, d_source_offsets, d_source_counts + probe_entries, dim, d_probe_candidate_idx,
            d_probe_candidate_dist);
    }
    CUDA_LAUNCH_CHECK("residual_pq_v5_extra_worker_kernel");
}
