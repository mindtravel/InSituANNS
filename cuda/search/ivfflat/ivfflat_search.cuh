#ifndef INSITUANN_CUDA_IVFFLAT_SEARCH_CUH
#define INSITUANN_CUDA_IVFFLAT_SEARCH_CUH

#include "utils/pch.h"
#include "search/ivfflat/ivfflat_search_ctx.h"

void ivfflat_search(
    const float* h_queries,
    const int* h_cluster_sizes,
    const float* h_cluster_vectors,
    const float* h_cluster_centers,
    const idx_t* h_reordered_indices,
    int n_query,
    int n_dim,
    int n_total_cluster,
    int n_total_vectors,
    int n_probes,
    int k,
    int distance_mode,
    int query_batch_size,
    bool fp16_coarse,
    idx_t* h_topk_index_out,
    float* h_topk_dist_out,
    int* h_coarse_cluster_ids_out,
    const char* dataset_name = "DEFAULT",
    const float* h_cluster_norm_in = nullptr,
    const uint8_t* h_queries_u8 = nullptr,
    const uint8_t* h_cluster_vectors_u8 = nullptr,
    int benchmark_mode = IVF_SEARCH_BENCHMARK_FULL,
    IVFSearchBenchmarkResult* benchmark_result = nullptr,
    const char* cpu_fine_combo_name = "default",
    const float* h_cluster_vectors_aosoa = nullptr,
    const long long* h_cluster_offsets_aosoa = nullptr,
    int h_cluster_aosoa_tile = 16,
    bool cpu_batch_pipeline_overlap = false
);

#endif  // INSITUANN_CUDA_IVFFLAT_SEARCH_CUH
