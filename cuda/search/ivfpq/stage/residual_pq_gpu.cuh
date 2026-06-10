#ifndef INSITUANN_RESIDUAL_PQ_GPU_CUH
#define INSITUANN_RESIDUAL_PQ_GPU_CUH

#include "utils/pch.h"
#include "search/kernels/fine/fine_search_strategy.h"
#include "search/ivfpq/stage/residual_pq_gpu_combos.h"

#include <cuda_runtime.h>

struct ResidualPQGpuDebugTiming {
    float lut_build_ms = 0.0f;
    float adc_scan_ms = 0.0f;
    float global_reduce_ms = 0.0f;
    float probe_topk_ms = 0.0f;
    float desc_ms = 0.0f;
    float group_merge_ms = 0.0f;
    float final_merge_ms = 0.0f;
};

namespace insituann::search {

struct ResidualPQChunkDesc {
    int query = 0;
    int cluster = 0;
    int start = 0;
    int length = 0;
};

struct ResidualPQGroupDesc {
    int query = 0;
    int source_start = 0;
    int source_count = 0;
};

struct ResidualPQGroupedWorkspace {
    int* d_pair_counts = nullptr;
    int* d_pair_offsets = nullptr;
    int* d_query_counts = nullptr;
    int* d_query_starts = nullptr;
    int* d_next_counts = nullptr;
    int* d_next_starts = nullptr;
    ResidualPQChunkDesc* d_chunk_desc = nullptr;
    ResidualPQGroupDesc* d_group_desc = nullptr;
    float* d_merge_a_dist = nullptr;
    int* d_merge_a_idx = nullptr;
    float* d_merge_b_dist = nullptr;
    int* d_merge_b_idx = nullptr;
    void* d_scan_temp = nullptr;
    int* h_query_chunks = nullptr;
    size_t scan_temp_bytes = 0;
    int pair_capacity = 0;
    int query_capacity = 0;
    int chunk_capacity = 0;
    int group_capacity = 0;
    int merge_a_item_capacity = 0;
    int merge_b_item_capacity = 0;
    int host_query_capacity = 0;
};

void residual_pq_grouped_workspace_reserve(
    ResidualPQGroupedWorkspace* ws,
    int fine_query_tile,
    int nprobe,
    int max_chunks_per_probe,
    int group_chunks,
    int global_k);

void residual_pq_grouped_workspace_release(ResidualPQGroupedWorkspace* ws);

void residual_pq_grouped_chunk_search_gpu(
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
    const ResidualPQGpuSearchSpec& spec,
    int* d_global_candidate_idx,
    float* d_global_candidate_dist,
    cudaStream_t stream,
    ResidualPQGpuDebugTiming* timing,
    ResidualPQGroupedWorkspace* ws);

}  // namespace insituann::search

void residual_pq_reduce_candidates_gpu(
    const int* d_probe_candidate_idx,
    const float* d_probe_candidate_dist,
    int n_query,
    int n_probes,
    int local_k,
    int global_k,
    int* d_global_candidate_idx,
    float* d_global_candidate_dist,
    cudaStream_t stream);

void residual_pq_pad_queries_gpu(
    const float* d_queries,
    int n_query,
    int pq_m,
    int d_sub,
    int d_sub_padded,
    float* d_queries_padded,
    cudaStream_t stream);

// Production fused path: build residual LUT, scan PQ codes, and reduce to rerank candidates.
void residual_pq_search_gpu(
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
    int* d_global_candidate_idx,
    float* d_global_candidate_dist,
    cudaStream_t stream,
    ResidualPQGpuDebugTiming* timing = nullptr,
    insituann::search::ResidualPQGroupedWorkspace* grouped_workspace = nullptr);

#endif  // INSITUANN_RESIDUAL_PQ_GPU_CUH
