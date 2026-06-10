#ifndef INSITUANN_CUDA_IVFPQ_SEARCH_CUH
#define INSITUANN_CUDA_IVFPQ_SEARCH_CUH

#include "utils/pch.h"
#include "search/ivfpq/stage/ivfpq_pq_storage.h"

struct IVFSearchBenchmarkResult;

typedef struct IVFPQSearchArg {
    const float* h_queries_fp32;
    const uint8_t* h_queries_u8;
    const int* h_cluster_sizes;
    const float* h_cluster_vectors_fp32;
    const uint8_t* h_cluster_vectors_u8;
    const float* h_cluster_centers;
    const idx_t* h_reordered_indices;
    const float* h_cluster_norm_in;
    const uint8_t* h_pq_codes;
    const insituann::cpu_fine::CpuPqCodeStorageView* h_pq_storage;
    const float* h_pq_codebook;

    int n_query;
    int n_dim;
    int n_total_cluster;
    int n_total_vectors;
    int n_probes;
    int k;
    int query_batch_size;
    int distance_mode;
    bool fp16_coarse;
    int pq_M;
    int pq_K;
    int pq_rerank_n;
    int pq_use_float_rerank;
    const char* rpq_gpu_combo_name;
    bool cpu_batch_pipeline_overlap;

    idx_t* h_topk_index_out;
    float* h_topk_dist_out;
    int* h_coarse_cluster_ids_out;

    /* SearchBenchmark 用：传 "sift1M"/"sift10M" 等可自动加载 GT 并打印 Recall@1/5/10 */
    const char* dataset_name;
    int benchmark_mode;  /* IVFSearchBenchmarkMode */
    int recall_method;   /* IVFRecallMethod */
} IVFPQSearchArg;

void ivfpq_search(const IVFPQSearchArg* arg, IVFSearchBenchmarkResult* benchmark_result = nullptr);

#endif // INSITUANN_CUDA_IVFPQ_SEARCH_CUH
