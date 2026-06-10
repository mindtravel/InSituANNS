#include "search/ivfpq/stage/residual_pq_gpu.cuh"
#include "search/ivfpq/stage/residual_pq_gpu_detail.cuh"
#include "utils/check_cuda_error.cuh"

#include <cfloat>

namespace {

using namespace insituann::search::rpq_detail;

constexpr int kV2ProbesPerBlock = 4;

template <int PQ_M, int LOCAL_K, int WARPS_PER_BLOCK, int THREAD_K, int PROBES_PER_BLOCK>
__global__ void residual_pq_probe_chunk_topk_kernel(
    const float* __restrict__ queries,
    const float* __restrict__ centroids,
    const idx_t* __restrict__ top_nprobe,
    const uint8_t* __restrict__ pq_codes,
    const long long* __restrict__ cluster_offsets,
    const int* __restrict__ cluster_counts,
    const float* __restrict__ codebook,
    int n_query,
    int dim,
    int n_total_clusters,
    int n_probes,
    int local_k,
    int chunk_count,
    int* __restrict__ candidate_idx,
    float* __restrict__ candidate_dist)
{
    extern __shared__ float shmem[];
    float* lut = shmem;
    float* probe_dist = lut + PROBES_PER_BLOCK * PQ_M * kResidualPqLutStride;
    int* probe_idx = reinterpret_cast<int*>(probe_dist + PROBES_PER_BLOCK * LOCAL_K);

    const int q = blockIdx.x;
    const int chunk = blockIdx.y;
    const int tid = threadIdx.x;
    if (q >= n_query || chunk >= chunk_count) return;

    __shared__ float warp_dist[WARPS_PER_BLOCK * LOCAL_K];
    __shared__ int warp_idx[WARPS_PER_BLOCK * LOCAL_K];

    for (int cp = 0; cp < PROBES_PER_BLOCK; ++cp) {
        const int p = chunk * PROBES_PER_BLOCK + cp;
        float* local_lut = lut + cp * PQ_M * kResidualPqLutStride;
        const idx_t cid_idx = (p < n_probes)
            ? top_nprobe[(size_t)q * n_probes + p]
            : idx_t{-1};

        if (cid_idx >= 0 && cid_idx < n_total_clusters) {
            const int cid = static_cast<int>(cid_idx);
            for (int x = tid; x < PQ_M * kResidualPqK; x += blockDim.x) {
                const int m = x / kResidualPqK;
                const int k = x - m * kResidualPqK;
                const float* qv = queries + (size_t)q * dim + (size_t)m * 8;
                const float* cv = centroids + (size_t)cid * dim + (size_t)m * 8;
                const float* cb = codebook + ((size_t)m * kResidualPqK + k) * 8;
                float s = 0.0f;
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    const float r = qv[d] - cv[d] - cb[d];
                    s = fmaf(r, r, s);
                }
                local_lut[m * kResidualPqLutStride + k] = s;
            }
        }
    }
    __syncthreads();

    for (int cp = 0; cp < PROBES_PER_BLOCK; ++cp) {
        const int p = chunk * PROBES_PER_BLOCK + cp;
        const idx_t cid_idx = (p < n_probes)
            ? top_nprobe[(size_t)q * n_probes + p]
            : idx_t{-1};

        float local_dist[THREAD_K];
        int local_idx[THREAD_K];
        init_topk_fixed<THREAD_K>(local_dist, local_idx);

        if (cid_idx >= 0 && cid_idx < n_total_clusters) {
            const int cid = static_cast<int>(cid_idx);
            const long long base = cluster_offsets[cid];
            const int count = cluster_counts[cid];
            const float* local_lut = lut + cp * PQ_M * kResidualPqLutStride;
            for (int vi = tid; vi < count; vi += blockDim.x) {
                const float s = adc_lut<PQ_M>(local_lut, pq_codes, (size_t)base + (size_t)vi);
                insert_topk(s, (int)(base + vi), THREAD_K, local_dist, local_idx);
            }
        }

        sort_thread_candidates_across_warp<THREAD_K>(local_dist, local_idx);
        write_warp_topk_from_sorted_thread_candidates<LOCAL_K, THREAD_K>(
            local_dist, local_idx, warp_dist, warp_idx);
        __syncwarp();
        __syncthreads();

        if (tid < 32) {
            constexpr int kBlockMergeItems =
                ((WARPS_PER_BLOCK * LOCAL_K + 31) / 32 <= 2) ? 2 : 4;
            write_block_topk_from_warp_candidates<LOCAL_K, WARPS_PER_BLOCK, kBlockMergeItems>(
                warp_dist, warp_idx, local_k, 0, PROBES_PER_BLOCK, cp, probe_dist, probe_idx);
        }
        __syncthreads();
    }

    if (tid < 32) {
        constexpr int kChunkItems = PROBES_PER_BLOCK * LOCAL_K;
        constexpr int kItemsPerLane = (kChunkItems + 31) / 32;
        float merge_dist[kItemsPerLane];
        int merge_idx[kItemsPerLane];
#pragma unroll
        for (int i = 0; i < kItemsPerLane; ++i) {
            const int src = tid + i * 32;
            if (src < kChunkItems) {
                merge_dist[i] = probe_dist[src];
                merge_idx[i] = probe_idx[src];
            } else {
                merge_dist[i] = FLT_MAX;
                merge_idx[i] = -1;
            }
        }
        insituann::bitonic::Bitonic<kItemsPerLane>(true, 32).sort(merge_dist, merge_idx);
        if (tid < LOCAL_K) {
            const size_t out = ((size_t)q * chunk_count + chunk) * local_k + tid;
            candidate_dist[out] = merge_dist[0];
            candidate_idx[out] = merge_idx[0];
        }
    }
}

template <int PQ_M>
static void launch_probe_chunk_v2(
    dim3 grid,
    size_t shmem,
    cudaStream_t stream,
    const float* d_queries,
    const float* d_centroids,
    const idx_t* d_top_nprobe,
    const uint8_t* d_pq_codes,
    const long long* d_cluster_offsets,
    const int* d_cluster_counts,
    const float* d_codebook,
    int n_query,
    int dim,
    int n_total_clusters,
    int n_probes,
    int local_k,
    int chunk_count,
    int* d_probe_candidate_idx,
    float* d_probe_candidate_dist)
{
    CUDA_CHECK(cudaFuncSetAttribute(
        residual_pq_probe_chunk_topk_kernel<PQ_M, 32, 2, 8, kV2ProbesPerBlock>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)shmem));
    residual_pq_probe_chunk_topk_kernel<PQ_M, 32, 2, 8, kV2ProbesPerBlock>
        <<<grid, 64, shmem, stream>>>(
            d_queries,
            d_centroids,
            d_top_nprobe,
            d_pq_codes,
            d_cluster_offsets,
            d_cluster_counts,
            d_codebook,
            n_query,
            dim,
            n_total_clusters,
            n_probes,
            local_k,
            chunk_count,
            d_probe_candidate_idx,
            d_probe_candidate_dist);
}

}  // namespace

bool residual_pq_probe_chunk_v2_supported(
    const insituann::search::ResidualPQGpuSearchSpec& spec,
    int pq_codes_aosoa_tile,
    bool use_rowmajor,
    int n_probes)
{
    return spec.impl == insituann::search::ResidualPQGpuImpl::ProbeChunk &&
           use_rowmajor &&
           pq_codes_aosoa_tile == 0 &&
           spec.local_k == 32 &&
           spec.thread_k == 8 &&
           (spec.global_k == 128 || spec.global_k == 256) &&
           n_probes >= kV2ProbesPerBlock;
}

void residual_pq_probe_chunk_v2_gpu(
    const float* d_queries,
    const float* d_centroids,
    const idx_t* d_top_nprobe,
    const uint8_t* d_pq_codes,
    const long long* d_cluster_offsets,
    const int* d_cluster_counts,
    const float* d_codebook,
    int n_query,
    int dim,
    int n_total_clusters,
    int n_probes,
    const insituann::search::ResidualPQGpuSearchSpec& spec,
    int* d_probe_candidate_idx,
    float* d_probe_candidate_dist,
    int* reduce_nprobes,
    cudaStream_t stream)
{
    const int chunk_count = (n_probes + kV2ProbesPerBlock - 1) / kV2ProbesPerBlock;
    if (reduce_nprobes) *reduce_nprobes = chunk_count;

    const size_t shmem =
        (size_t)kV2ProbesPerBlock * (size_t)spec.pq_m * kResidualPqLutStride * sizeof(float) +
        (size_t)kV2ProbesPerBlock * (size_t)spec.local_k * (sizeof(float) + sizeof(int));
    const dim3 grid(n_query, chunk_count);

    if (spec.pq_m == 12) {
        launch_probe_chunk_v2<12>(
            grid, shmem, stream, d_queries, d_centroids, d_top_nprobe, d_pq_codes,
            d_cluster_offsets, d_cluster_counts, d_codebook, n_query, dim, n_total_clusters,
            n_probes, spec.local_k, chunk_count, d_probe_candidate_idx, d_probe_candidate_dist);
    } else if (spec.pq_m == 16) {
        launch_probe_chunk_v2<16>(
            grid, shmem, stream, d_queries, d_centroids, d_top_nprobe, d_pq_codes,
            d_cluster_offsets, d_cluster_counts, d_codebook, n_query, dim, n_total_clusters,
            n_probes, spec.local_k, chunk_count, d_probe_candidate_idx, d_probe_candidate_dist);
    } else {
        launch_probe_chunk_v2<25>(
            grid, shmem, stream, d_queries, d_centroids, d_top_nprobe, d_pq_codes,
            d_cluster_offsets, d_cluster_counts, d_codebook, n_query, dim, n_total_clusters,
            n_probes, spec.local_k, chunk_count, d_probe_candidate_idx, d_probe_candidate_dist);
    }
    CUDA_LAUNCH_CHECK("residual_pq_probe_chunk_topk_kernel");
}
