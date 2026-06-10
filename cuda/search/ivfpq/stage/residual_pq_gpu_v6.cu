#include "search/ivfpq/stage/residual_pq_gpu.cuh"
#include "search/ivfpq/stage/residual_pq_gpu_detail.cuh"
#include "search/kernels/topk/warpsort/warpsort.cuh"
#include "utils/check_cuda_error.cuh"

#include <cfloat>

namespace {

using namespace insituann::search::rpq_detail;

constexpr int kQueryChunkFusedProbesPerChunk = 16;

template <int LOCAL_K>
__device__ __forceinline__ void write_probe_top32_bitonic_to_pool(
    const float* warp_dist,
    const int* warp_idx,
    size_t out_base,
    float* chunk_dist,
    int* chunk_idx)
{
    static_assert(LOCAL_K == 32, "v6 probe merge is specialized for LOCAL_K=32");
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    if (warp_id == 0) {
        float merge_dist[2];
        int merge_idx[2];
        merge_dist[0] = warp_dist[lane];
        merge_idx[0] = warp_idx[lane];
        merge_dist[1] = warp_dist[32 + lane];
        merge_idx[1] = warp_idx[32 + lane];
        insituann::bitonic::Bitonic<2>(true, 32).merge(merge_dist, merge_idx);
        chunk_dist[out_base + lane] = merge_dist[0];
        chunk_idx[out_base + lane] = merge_idx[0];
    }
}

template <int PQ_M, int GLOBAL_K, int THREAD_K>
__global__ void residual_pq_query_chunk_fused_kernel(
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
    int* __restrict__ chunk_candidate_idx,
    float* __restrict__ chunk_candidate_dist)
{
    constexpr int kWarpsPerBlock = 2;
    constexpr int kBlockThreads = kWarpsPerBlock * 32;
    constexpr int kLocalK = 32;
    constexpr int kMergeCap = 512;
    constexpr int kChunkCandidateCap = kQueryChunkFusedProbesPerChunk * kLocalK;

    extern __shared__ float lut[];
    __shared__ float warp_dist[kWarpsPerBlock * kLocalK];
    __shared__ int warp_idx[kWarpsPerBlock * kLocalK];
    __shared__ float chunk_dist[kChunkCandidateCap];
    __shared__ int chunk_idx[kChunkCandidateCap];
    __shared__ float final_dist[GLOBAL_K];
    __shared__ int final_idx[GLOBAL_K];

    const int q = blockIdx.x;
    const int chunk = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    if (q >= n_query) return;

    for (int i = tid; i < kChunkCandidateCap; i += blockDim.x) {
        chunk_dist[i] = FLT_MAX;
        chunk_idx[i] = -1;
    }
    __syncthreads();

    const int probe_begin = chunk * kQueryChunkFusedProbesPerChunk;
    const int probe_end = min(n_probes, probe_begin + kQueryChunkFusedProbesPerChunk);
    for (int p = probe_begin; p < probe_end; ++p) {
        const idx_t cid_idx = top_nprobe[(size_t)q * n_probes + p];
        if (cid_idx < 0 || cid_idx >= n_total_clusters) {
            continue;
        }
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
            lut[m * kResidualPqLutStride + k] = s;
        }
        __syncthreads();

        float local_dist[THREAD_K];
        int local_idx[THREAD_K];
        init_topk_fixed<THREAD_K>(local_dist, local_idx);

        const long long base = cluster_offsets[cid];
        const int count = cluster_counts[cid];
        for (int vi = tid; vi < count; vi += blockDim.x) {
            const float s = adc_lut<PQ_M>(lut, pq_codes, (size_t)base + (size_t)vi);
            insert_topk(s, (int)(base + vi), THREAD_K, local_dist, local_idx);
        }

        sort_thread_candidates_across_warp<THREAD_K>(local_dist, local_idx);
        write_warp_topk_from_sorted_thread_candidates_bitonic_pair<kLocalK, THREAD_K>(
            local_dist, local_idx, warp_dist, warp_idx);
        __syncwarp();
        __syncthreads();

        if (tid < 32) {
            const int chunk_probe = p - probe_begin;
            const size_t probe_out_base = (size_t)chunk_probe * kLocalK;
            write_probe_top32_bitonic_to_pool<kLocalK>(
                warp_dist, warp_idx, probe_out_base, chunk_dist, chunk_idx);
        }
        __syncthreads();
    }

    const int chunk_probe_count = probe_end - probe_begin;
    const int chunk_candidate_count = chunk_probe_count * kLocalK;
    if (warp_id == 0) {
        insituann::warpsort::WarpSortFiltered<kMergeCap, true, float, int> queue(GLOBAL_K);
        for (int pos = lane; pos < chunk_candidate_count; pos += 32) {
            const float d = chunk_dist[pos];
            const int id = chunk_idx[pos];
            const bool keep = (id >= 0 && d < queue.threshold());
            queue.add(keep ? d : FLT_MAX, keep ? id : -1);
        }
        __syncwarp();
        queue.done();
        __syncwarp();
        queue.store(final_dist, final_idx);
    }
    __syncthreads();

    const int chunk_count = (n_probes + kQueryChunkFusedProbesPerChunk - 1) /
        kQueryChunkFusedProbesPerChunk;
    const size_t out_base = ((size_t)q * chunk_count + chunk) * GLOBAL_K;
    for (int i = tid; i < GLOBAL_K; i += blockDim.x) {
        chunk_candidate_dist[out_base + i] = final_dist[i];
        chunk_candidate_idx[out_base + i] = final_idx[i];
    }
}

template <int PQ_M, int GLOBAL_K, int THREAD_K>
__global__ void residual_pq_query_chunk_fused_gmem_lut_kernel(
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
    int* __restrict__ chunk_candidate_idx,
    float* __restrict__ chunk_candidate_dist)
{
    constexpr int kWarpsPerBlock = 2;
    constexpr int kBlockThreads = kWarpsPerBlock * 32;
    constexpr int kLocalK = 32;
    constexpr int kMergeCap = 512;
    constexpr int kChunkCandidateCap = kQueryChunkFusedProbesPerChunk * kLocalK;

    __shared__ float lut[kResidualPqLutElems];
    __shared__ float warp_dist[kWarpsPerBlock * kLocalK];
    __shared__ int warp_idx[kWarpsPerBlock * kLocalK];
    __shared__ float chunk_dist[kChunkCandidateCap];
    __shared__ int chunk_idx[kChunkCandidateCap];
    __shared__ float final_dist[GLOBAL_K];
    __shared__ int final_idx[GLOBAL_K];

    const int q = blockIdx.x;
    const int chunk = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    if (q >= n_query) return;

    for (int i = tid; i < kChunkCandidateCap; i += blockDim.x) {
        chunk_dist[i] = FLT_MAX;
        chunk_idx[i] = -1;
    }
    __syncthreads();

    const int probe_begin = chunk * kQueryChunkFusedProbesPerChunk;
    const int probe_end = min(n_probes, probe_begin + kQueryChunkFusedProbesPerChunk);
    for (int p = probe_begin; p < probe_end; ++p) {
        const idx_t cid_idx = top_nprobe[(size_t)q * n_probes + p];
        if (cid_idx < 0 || cid_idx >= n_total_clusters) {
            continue;
        }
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
            lut[m * kResidualPqLutStride + k] = s;
        }
        __syncthreads();

        float local_dist[THREAD_K];
        int local_idx[THREAD_K];
        init_topk_fixed<THREAD_K>(local_dist, local_idx);

        const long long base = cluster_offsets[cid];
        const int count = cluster_counts[cid];
        for (int vi = tid; vi < count; vi += blockDim.x) {
            const uint4 code = load_pq_code(pq_codes, (size_t)base + (size_t)vi);
            const float s = adc_lut(lut, code);
            insert_topk(s, (int)(base + vi), THREAD_K, local_dist, local_idx);
        }

        sort_thread_candidates_across_warp<THREAD_K>(local_dist, local_idx);
        write_warp_topk_from_sorted_thread_candidates_bitonic_pair<kLocalK, THREAD_K>(
            local_dist, local_idx, warp_dist, warp_idx);
        __syncwarp();
        __syncthreads();

        if (tid < 32) {
            const int chunk_probe = p - probe_begin;
            const size_t probe_out_base = (size_t)chunk_probe * kLocalK;
            write_probe_top32_bitonic_to_pool<kLocalK>(
                warp_dist, warp_idx, probe_out_base, chunk_dist, chunk_idx);
        }
        __syncthreads();
    }

    const int chunk_probe_count = probe_end - probe_begin;
    const int chunk_candidate_count = chunk_probe_count * kLocalK;
    if (warp_id == 0) {
        insituann::warpsort::WarpSortFiltered<kMergeCap, true, float, int> queue(GLOBAL_K);
        for (int pos = lane; pos < chunk_candidate_count; pos += 32) {
            const float d = chunk_dist[pos];
            const int id = chunk_idx[pos];
            const bool keep = (id >= 0 && d < queue.threshold());
            queue.add(keep ? d : FLT_MAX, keep ? id : -1);
        }
        __syncwarp();
        queue.done();
        __syncwarp();
        queue.store(final_dist, final_idx);
    }
    __syncthreads();

    const int chunk_count = (n_probes + kQueryChunkFusedProbesPerChunk - 1) /
        kQueryChunkFusedProbesPerChunk;
    const size_t out_base = ((size_t)q * chunk_count + chunk) * GLOBAL_K;
    for (int i = tid; i < GLOBAL_K; i += blockDim.x) {
        chunk_candidate_dist[out_base + i] = final_dist[i];
        chunk_candidate_idx[out_base + i] = final_idx[i];
    }
}

}  // namespace

bool residual_pq_query_chunk_v6_supported(
    const insituann::search::ResidualPQGpuSearchSpec& spec,
    int pq_codes_aosoa_tile,
    bool use_rowmajor,
    int n_probes)
{
    return spec.impl == insituann::search::ResidualPQGpuImpl::QueryChunkFused &&
           use_rowmajor &&
           pq_codes_aosoa_tile == 0 &&
           spec.pq_m == 16 &&
           spec.pq_k == 256 &&
           spec.local_k == 32 &&
           spec.thread_k == 8 &&
           spec.global_k == 256 &&
           n_probes > 0;
}

bool residual_pq_query_chunk_gmem_lut_v6_supported(
    const insituann::search::ResidualPQGpuSearchSpec& spec,
    int pq_codes_aosoa_tile,
    bool use_rowmajor,
    int n_probes)
{
    return spec.impl == insituann::search::ResidualPQGpuImpl::QueryChunkFusedGmemLut &&
           use_rowmajor &&
           pq_codes_aosoa_tile == 0 &&
           spec.pq_m == 16 &&
           spec.pq_k == 256 &&
           spec.local_k == 32 &&
           spec.thread_k == 8 &&
           spec.global_k == 256 &&
           n_probes > 0;
}

void residual_pq_query_chunk_v6_gpu(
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
    int* d_chunk_candidate_idx,
    float* d_chunk_candidate_dist,
    int* reduce_nprobes,
    cudaStream_t stream)
{
    if (n_query <= 0 || n_probes <= 0) return;
    const int chunk_count =
        (n_probes + kQueryChunkFusedProbesPerChunk - 1) / kQueryChunkFusedProbesPerChunk;
    if (reduce_nprobes) *reduce_nprobes = chunk_count;
    const size_t shmem = (size_t)spec.pq_m * kResidualPqLutStride * sizeof(float);
    dim3 grid(n_query, chunk_count);
    residual_pq_query_chunk_fused_kernel<16, 256, 8>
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
            d_chunk_candidate_idx,
            d_chunk_candidate_dist);
    CUDA_LAUNCH_CHECK("residual_pq_query_chunk_fused_kernel");
}

void residual_pq_query_chunk_gmem_lut_v6_gpu(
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
    int* d_chunk_candidate_idx,
    float* d_chunk_candidate_dist,
    int* reduce_nprobes,
    cudaStream_t stream)
{
    if (n_query <= 0 || n_probes <= 0) return;
    const int chunk_count =
        (n_probes + kQueryChunkFusedProbesPerChunk - 1) / kQueryChunkFusedProbesPerChunk;
    if (reduce_nprobes) *reduce_nprobes = chunk_count;
    dim3 grid(n_query, chunk_count);
    residual_pq_query_chunk_fused_gmem_lut_kernel<16, 256, 8>
        <<<grid, 64, 0, stream>>>(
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
            d_chunk_candidate_idx,
            d_chunk_candidate_dist);
    CUDA_LAUNCH_CHECK("residual_pq_query_chunk_fused_gmem_lut_kernel");
}
