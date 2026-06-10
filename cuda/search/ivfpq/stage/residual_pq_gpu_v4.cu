#include "search/ivfpq/stage/residual_pq_gpu.cuh"
#include "search/ivfpq/stage/residual_pq_gpu_detail.cuh"
#include "utils/check_cuda_error.cuh"

#include <cub/cub.cuh>

#include <algorithm>
#include <cfloat>

namespace {

using namespace insituann::search::rpq_detail;

__global__ void residual_pq_v4_count_extra_sources_kernel(
    const idx_t* __restrict__ top_nprobe,
    const int* __restrict__ cluster_extra_splits,
    int n_query,
    int n_total_clusters,
    int n_probes,
    int* __restrict__ source_counts)
{
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_query * n_probes;
    if (pos >= total) return;
    const idx_t cid_idx = top_nprobe[pos];
    int extra = 0;
    if (cid_idx >= 0 && cid_idx < n_total_clusters) {
        extra = cluster_extra_splits[(int)cid_idx];
    }
    source_counts[pos] = extra;
    if (pos == total - 1) source_counts[total] = 0;
}

__global__ void residual_pq_v4_fill_extra_sources_kernel(
    const idx_t* __restrict__ top_nprobe,
    const int* __restrict__ cluster_counts,
    const int* __restrict__ cluster_extra_splits,
    const int* __restrict__ cluster_split_size,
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
    const int out = source_offsets[pos];
    const idx_t cid_idx = top_nprobe[pos];
    if (cid_idx < 0 || cid_idx >= n_total_clusters) {
        return;
    }
    const int cid = (int)cid_idx;
    const int count = cluster_counts[cid];
    const int extra = cluster_extra_splits[cid];
    if (extra <= 0) return;
    const int split_size = cluster_split_size[cid];
    for (int e = 0; e < extra; ++e) {
        const int s = e + 1;
        const int begin = s * split_size;
        const int end = min(count, begin + split_size);
        source_meta[out + e] = make_int4(q, cid, begin, end);
    }
}

template <int PQ_M, int LOCAL_K, int WARPS_PER_BLOCK, int THREAD_K>
__global__ void residual_pq_v4_normal_topk_kernel(
    const float* __restrict__ queries,
    const float* __restrict__ centroids,
    const idx_t* __restrict__ top_nprobe,
    const uint8_t* __restrict__ pq_codes,
    const long long* __restrict__ cluster_offsets,
    const int* __restrict__ cluster_counts,
    const int* __restrict__ cluster_extra_splits,
    const int* __restrict__ cluster_split_size,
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
    const int count = cluster_counts[cid];
    const int end = (cluster_extra_splits[cid] > 0) ? cluster_split_size[cid] : count;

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

    __shared__ float warp_dist[WARPS_PER_BLOCK * LOCAL_K];
    __shared__ int warp_idx[WARPS_PER_BLOCK * LOCAL_K];
    float local_dist[THREAD_K];
    int local_idx[THREAD_K];
    init_topk_fixed<THREAD_K>(local_dist, local_idx);

    const long long base = cluster_offsets[cid];
    for (int vi = tid; vi < end; vi += blockDim.x) {
        const float dist = adc_lut<PQ_M>(lut, pq_codes, (size_t)base + (size_t)vi);
        insert_topk(dist, (int)(base + vi), THREAD_K, local_dist, local_idx);
    }

    sort_thread_candidates_across_warp<THREAD_K>(local_dist, local_idx);
    write_warp_topk_from_sorted_thread_candidates<LOCAL_K, THREAD_K>(
        local_dist, local_idx, warp_dist, warp_idx);
    __syncwarp();
    __syncthreads();

    if (tid < 32) {
        constexpr int kBlockMergeItems =
            ((WARPS_PER_BLOCK * LOCAL_K + 31) / 32 <= 2) ? 2 : 4;
        write_block_topk_from_warp_candidates_linear<LOCAL_K, WARPS_PER_BLOCK, kBlockMergeItems>(
            warp_dist, warp_idx, local_k, out_base, candidate_dist, candidate_idx);
    }
}

template <int PQ_M, int LOCAL_K, int WARPS_PER_BLOCK, int THREAD_K>
__global__ void residual_pq_v4_extra_topk_kernel(
    const float* __restrict__ queries,
    const float* __restrict__ centroids,
    const uint8_t* __restrict__ pq_codes,
    const long long* __restrict__ cluster_offsets,
    const float* __restrict__ codebook,
    const int4* __restrict__ source_meta,
    int n_extra_sources,
    int normal_sources,
    int dim,
    int local_k,
    int* __restrict__ candidate_idx,
    float* __restrict__ candidate_dist)
{
    extern __shared__ float lut[];
    const int src = blockIdx.x;
    const int tid = threadIdx.x;
    if (src >= n_extra_sources) return;

    const int4 meta = source_meta[src];
    const int q = meta.x;
    const int cid = meta.y;
    const int begin = meta.z;
    const int end = meta.w;
    const size_t out_base = ((size_t)normal_sources + (size_t)src) * local_k;

    if (cid < 0 || begin >= end) {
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

    __shared__ float warp_dist[WARPS_PER_BLOCK * LOCAL_K];
    __shared__ int warp_idx[WARPS_PER_BLOCK * LOCAL_K];
    float local_dist[THREAD_K];
    int local_idx[THREAD_K];
    init_topk_fixed<THREAD_K>(local_dist, local_idx);

    const long long base = cluster_offsets[cid];
    for (int vi = begin + tid; vi < end; vi += blockDim.x) {
        const float dist = adc_lut<PQ_M>(lut, pq_codes, (size_t)base + (size_t)vi);
        insert_topk(dist, (int)(base + vi), THREAD_K, local_dist, local_idx);
    }

    sort_thread_candidates_across_warp<THREAD_K>(local_dist, local_idx);
    write_warp_topk_from_sorted_thread_candidates<LOCAL_K, THREAD_K>(
        local_dist, local_idx, warp_dist, warp_idx);
    __syncwarp();
    __syncthreads();

    if (tid < 32) {
        constexpr int kBlockMergeItems =
            ((WARPS_PER_BLOCK * LOCAL_K + 31) / 32 <= 2) ? 2 : 4;
        write_block_topk_from_warp_candidates_linear<LOCAL_K, WARPS_PER_BLOCK, kBlockMergeItems>(
            warp_dist, warp_idx, local_k, out_base, candidate_dist, candidate_idx);
    }
}

template <int PQ_M, int LOCAL_K, int WARPS_PER_BLOCK>
static void launch_v4_normal_by_local_k(
    int thread_k,
    dim3 grid,
    size_t shmem,
    cudaStream_t stream,
    const float* d_queries,
    const float* d_centroids,
    const idx_t* d_top_nprobe,
    const uint8_t* d_pq_codes,
    const long long* d_cluster_offsets,
    const int* d_cluster_counts,
    const int* d_cluster_extra_splits,
    const int* d_cluster_split_size,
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
        residual_pq_v4_normal_topk_kernel<PQ_M, LOCAL_K, WARPS_PER_BLOCK, 4>
            <<<grid, block_threads, shmem, stream>>>(
                d_queries, d_centroids, d_top_nprobe, d_pq_codes, d_cluster_offsets,
                d_cluster_counts, d_cluster_extra_splits, d_cluster_split_size, d_codebook,
                n_query, dim, n_total_clusters, n_probes, local_k,
                d_probe_candidate_idx, d_probe_candidate_dist);
    } else if (thread_k <= 8) {
        residual_pq_v4_normal_topk_kernel<PQ_M, LOCAL_K, WARPS_PER_BLOCK, 8>
            <<<grid, block_threads, shmem, stream>>>(
                d_queries, d_centroids, d_top_nprobe, d_pq_codes, d_cluster_offsets,
                d_cluster_counts, d_cluster_extra_splits, d_cluster_split_size, d_codebook,
                n_query, dim, n_total_clusters, n_probes, local_k,
                d_probe_candidate_idx, d_probe_candidate_dist);
    } else {
        residual_pq_v4_normal_topk_kernel<PQ_M, LOCAL_K, WARPS_PER_BLOCK, 16>
            <<<grid, block_threads, shmem, stream>>>(
                d_queries, d_centroids, d_top_nprobe, d_pq_codes, d_cluster_offsets,
                d_cluster_counts, d_cluster_extra_splits, d_cluster_split_size, d_codebook,
                n_query, dim, n_total_clusters, n_probes, local_k,
                d_probe_candidate_idx, d_probe_candidate_dist);
    }
}

template <int PQ_M>
static void launch_v4_normal_by_m(
    const insituann::search::ResidualPQGpuSearchSpec& spec,
    dim3 grid,
    size_t shmem,
    cudaStream_t stream,
    const float* d_queries,
    const float* d_centroids,
    const idx_t* d_top_nprobe,
    const uint8_t* d_pq_codes,
    const long long* d_cluster_offsets,
    const int* d_cluster_counts,
    const int* d_cluster_extra_splits,
    const int* d_cluster_split_size,
    const float* d_codebook,
    int n_query,
    int dim,
    int n_total_clusters,
    int n_probes,
    int* d_probe_candidate_idx,
    float* d_probe_candidate_dist)
{
    if (spec.local_k == 10) {
        launch_v4_normal_by_local_k<PQ_M, 10, 8>(
            spec.thread_k, grid, shmem, stream, d_queries, d_centroids, d_top_nprobe,
            d_pq_codes, d_cluster_offsets, d_cluster_counts, d_cluster_extra_splits,
            d_cluster_split_size, d_codebook, n_query, dim, n_total_clusters, n_probes,
            spec.local_k, d_probe_candidate_idx, d_probe_candidate_dist);
    } else if (spec.local_k == 16) {
        launch_v4_normal_by_local_k<PQ_M, 16, 4>(
            spec.thread_k, grid, shmem, stream, d_queries, d_centroids, d_top_nprobe,
            d_pq_codes, d_cluster_offsets, d_cluster_counts, d_cluster_extra_splits,
            d_cluster_split_size, d_codebook, n_query, dim, n_total_clusters, n_probes,
            spec.local_k, d_probe_candidate_idx, d_probe_candidate_dist);
    } else {
        launch_v4_normal_by_local_k<PQ_M, 32, 2>(
            spec.thread_k, grid, shmem, stream, d_queries, d_centroids, d_top_nprobe,
            d_pq_codes, d_cluster_offsets, d_cluster_counts, d_cluster_extra_splits,
            d_cluster_split_size, d_codebook, n_query, dim, n_total_clusters, n_probes,
            spec.local_k, d_probe_candidate_idx, d_probe_candidate_dist);
    }
}

template <int PQ_M, int LOCAL_K, int WARPS_PER_BLOCK>
static void launch_v4_extra_by_local_k(
    int thread_k,
    int n_extra_sources,
    int normal_sources,
    size_t shmem,
    cudaStream_t stream,
    const float* d_queries,
    const float* d_centroids,
    const uint8_t* d_pq_codes,
    const long long* d_cluster_offsets,
    const float* d_codebook,
    const int4* d_source_meta,
    int dim,
    int local_k,
    int* d_probe_candidate_idx,
    float* d_probe_candidate_dist)
{
    const int block_threads = WARPS_PER_BLOCK * 32;
    if (thread_k <= 4) {
        residual_pq_v4_extra_topk_kernel<PQ_M, LOCAL_K, WARPS_PER_BLOCK, 4>
            <<<n_extra_sources, block_threads, shmem, stream>>>(
                d_queries, d_centroids, d_pq_codes, d_cluster_offsets, d_codebook,
                d_source_meta, n_extra_sources, normal_sources, dim, local_k,
                d_probe_candidate_idx, d_probe_candidate_dist);
    } else if (thread_k <= 8) {
        residual_pq_v4_extra_topk_kernel<PQ_M, LOCAL_K, WARPS_PER_BLOCK, 8>
            <<<n_extra_sources, block_threads, shmem, stream>>>(
                d_queries, d_centroids, d_pq_codes, d_cluster_offsets, d_codebook,
                d_source_meta, n_extra_sources, normal_sources, dim, local_k,
                d_probe_candidate_idx, d_probe_candidate_dist);
    } else {
        residual_pq_v4_extra_topk_kernel<PQ_M, LOCAL_K, WARPS_PER_BLOCK, 16>
            <<<n_extra_sources, block_threads, shmem, stream>>>(
                d_queries, d_centroids, d_pq_codes, d_cluster_offsets, d_codebook,
                d_source_meta, n_extra_sources, normal_sources, dim, local_k,
                d_probe_candidate_idx, d_probe_candidate_dist);
    }
}

template <int PQ_M>
static void launch_v4_extra_by_m(
    const insituann::search::ResidualPQGpuSearchSpec& spec,
    int n_extra_sources,
    int normal_sources,
    size_t shmem,
    cudaStream_t stream,
    const float* d_queries,
    const float* d_centroids,
    const uint8_t* d_pq_codes,
    const long long* d_cluster_offsets,
    const float* d_codebook,
    const int4* d_source_meta,
    int dim,
    int* d_probe_candidate_idx,
    float* d_probe_candidate_dist)
{
    if (spec.local_k == 10) {
        launch_v4_extra_by_local_k<PQ_M, 10, 8>(
            spec.thread_k, n_extra_sources, normal_sources, shmem, stream,
            d_queries, d_centroids, d_pq_codes, d_cluster_offsets, d_codebook,
            d_source_meta, dim, spec.local_k, d_probe_candidate_idx, d_probe_candidate_dist);
    } else if (spec.local_k == 16) {
        launch_v4_extra_by_local_k<PQ_M, 16, 4>(
            spec.thread_k, n_extra_sources, normal_sources, shmem, stream,
            d_queries, d_centroids, d_pq_codes, d_cluster_offsets, d_codebook,
            d_source_meta, dim, spec.local_k, d_probe_candidate_idx, d_probe_candidate_dist);
    } else {
        launch_v4_extra_by_local_k<PQ_M, 32, 2>(
            spec.thread_k, n_extra_sources, normal_sources, shmem, stream,
            d_queries, d_centroids, d_pq_codes, d_cluster_offsets, d_codebook,
            d_source_meta, dim, spec.local_k, d_probe_candidate_idx, d_probe_candidate_dist);
    }
}

}  // namespace

bool residual_pq_probe_split_v4_supported(
    const insituann::search::ResidualPQGpuSearchSpec& spec,
    int pq_codes_aosoa_tile,
    bool use_rowmajor,
    int n_probes)
{
    (void)n_probes;
    return spec.impl == insituann::search::ResidualPQGpuImpl::ProbeSplit &&
           use_rowmajor &&
           pq_codes_aosoa_tile == 0 &&
           spec.max_splits_per_probe > 1 &&
           spec.pq_k == 256 &&
           (spec.pq_m == 12 || spec.pq_m == 16 || spec.pq_m == 25) &&
           (spec.local_k == 10 || spec.local_k == 16 || spec.local_k == 32);
}

void residual_pq_probe_split_v4_gpu(
    const float* d_queries,
    const float* d_centroids,
    const idx_t* d_top_nprobe,
    const uint8_t* d_pq_codes,
    const long long* d_cluster_offsets,
    const int* d_cluster_counts,
    const int* d_cluster_extra_splits,
    const int* d_cluster_split_size,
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
    int* reduce_nprobes,
    cudaStream_t stream)
{
    const int max_splits = max(1, spec.max_splits_per_probe);
    const int probe_entries = n_query * n_probes;
    if (spec.global_k > 256) {
        throw std::invalid_argument(
            "residual_pq_probe_split_v4_gpu: compact v4 requires global_k <= 256");
    }
    if (!d_cluster_extra_splits || !d_cluster_split_size ||
        !d_source_counts || !d_source_offsets || !d_source_meta || !d_scan_temp || scan_temp_bytes == 0) {
        throw std::runtime_error("residual_pq_probe_split_v4_gpu: compact workspace is not allocated");
    }

    const int threads = 256;
    const int blocks = (probe_entries + threads - 1) / threads;
    const int normal_sources = probe_entries;
    const dim3 normal_grid(n_query, n_probes);
    const size_t shmem = (size_t)spec.pq_m * kResidualPqLutStride * sizeof(float);

    if (spec.pq_m == 12) {
        launch_v4_normal_by_m<12>(
            spec, normal_grid, shmem, stream, d_queries, d_centroids, d_top_nprobe, d_pq_codes,
            d_cluster_offsets, d_cluster_counts, d_cluster_extra_splits, d_cluster_split_size,
            d_codebook, n_query, dim, n_total_clusters,
            n_probes, d_probe_candidate_idx, d_probe_candidate_dist);
    } else if (spec.pq_m == 16) {
        launch_v4_normal_by_m<16>(
            spec, normal_grid, shmem, stream, d_queries, d_centroids, d_top_nprobe, d_pq_codes,
            d_cluster_offsets, d_cluster_counts, d_cluster_extra_splits, d_cluster_split_size,
            d_codebook, n_query, dim, n_total_clusters,
            n_probes, d_probe_candidate_idx, d_probe_candidate_dist);
    } else {
        launch_v4_normal_by_m<25>(
            spec, normal_grid, shmem, stream, d_queries, d_centroids, d_top_nprobe, d_pq_codes,
            d_cluster_offsets, d_cluster_counts, d_cluster_extra_splits, d_cluster_split_size,
            d_codebook, n_query, dim, n_total_clusters,
            n_probes, d_probe_candidate_idx, d_probe_candidate_dist);
    }
    CUDA_LAUNCH_CHECK("residual_pq_v4_normal_topk_kernel");

    residual_pq_v4_count_extra_sources_kernel<<<blocks, threads, 0, stream>>>(
        d_top_nprobe,
        d_cluster_extra_splits,
        n_query,
        n_total_clusters,
        n_probes,
        d_source_counts);
    CUDA_LAUNCH_CHECK("residual_pq_v4_count_extra_sources_kernel");

    cub::DeviceScan::ExclusiveSum(
        d_scan_temp,
        scan_temp_bytes,
        d_source_counts,
        d_source_offsets,
        probe_entries + 1,
        stream);
    CUDA_CHECK(cudaGetLastError());

    int n_extra_sources = 0;
    CUDA_CHECK(cudaMemcpyAsync(
        &n_extra_sources,
        d_source_offsets + probe_entries,
        sizeof(int),
        cudaMemcpyDeviceToHost,
        stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (reduce_nprobes) *reduce_nprobes = normal_sources + n_extra_sources;
    if (n_extra_sources <= 0) return;

    residual_pq_v4_fill_extra_sources_kernel<<<blocks, threads, 0, stream>>>(
        d_top_nprobe,
        d_cluster_counts,
        d_cluster_extra_splits,
        d_cluster_split_size,
        d_source_offsets,
        n_query,
        n_total_clusters,
        n_probes,
        d_source_meta);
    CUDA_LAUNCH_CHECK("residual_pq_v4_fill_extra_sources_kernel");

    if (spec.pq_m == 12) {
        launch_v4_extra_by_m<12>(
            spec, n_extra_sources, normal_sources, shmem, stream, d_queries, d_centroids, d_pq_codes,
            d_cluster_offsets, d_codebook, d_source_meta, dim, d_probe_candidate_idx,
            d_probe_candidate_dist);
    } else if (spec.pq_m == 16) {
        launch_v4_extra_by_m<16>(
            spec, n_extra_sources, normal_sources, shmem, stream, d_queries, d_centroids, d_pq_codes,
            d_cluster_offsets, d_codebook, d_source_meta, dim, d_probe_candidate_idx,
            d_probe_candidate_dist);
    } else {
        launch_v4_extra_by_m<25>(
            spec, n_extra_sources, normal_sources, shmem, stream, d_queries, d_centroids, d_pq_codes,
            d_cluster_offsets, d_codebook, d_source_meta, dim, d_probe_candidate_idx,
            d_probe_candidate_dist);
    }
    CUDA_LAUNCH_CHECK("residual_pq_v4_extra_topk_kernel");
}
