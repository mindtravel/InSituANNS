#ifndef INSITUANN_IVFPQ_SEARCH_CTX_H
#define INSITUANN_IVFPQ_SEARCH_CTX_H

#include "utils/pch.h"
#include "search/ivfpq/ivfpq_search.cuh"
#include "search/ivfflat/ivfflat_search_ctx.h"
#include "search/ivfpq/stage/ivfpq_pq_storage.h"
#include "search/kernels/fine/fine_search_strategy.h"
#include "search/ivfpq/stage/residual_pq_gpu.cuh"

#include <vector>

namespace insituann { class SearchBenchmark; }

struct IVFPQSearchCtx;
using IVFPQFineRunnerFn = void (*)(IVFPQSearchCtx*, int, int);

struct IVFPQCoarseCtx {
    const int* h_cluster_sizes = nullptr;
    const float* h_cluster_centers = nullptr;

    int query_batch_size = 0;
    int coarse_sub_batch_size = 0;
    int coarse_cluster_tile_size = 0;
    int coarse_l2_topk_policy = IVF_COARSE_L2_TOPK_WARPSORT;

    float* d_cluster_centers = nullptr;
    __half* d_cluster_centers_fp16 = nullptr;
    float* d_cluster_centers_norm = nullptr;
    __half* d_cluster_centers_norm_fp16 = nullptr;

    float* d_query_batch = nullptr;
    __half* d_query_fp16 = nullptr;
    float* d_query_norm = nullptr;
    __half* d_query_norm_fp16 = nullptr;
    float* d_inner_product = nullptr;
    float* d_top_nprobe_dist = nullptr;
    idx_t* d_top_nprobe_index = nullptr;
    float* d_tile_top_nprobe_dist = nullptr;
    idx_t* d_tile_top_nprobe_index = nullptr;
    float* d_coarse_l2_tile_topk_scratch_dist = nullptr;
    idx_t* d_coarse_l2_tile_topk_scratch_index = nullptr;

    cudaStream_t stream = 0;
    cublasHandle_t cublas_handle = nullptr;
};

struct IVFPQStandaloneFineCtx {
    const uint8_t* h_pq_codes = nullptr;
    insituann::cpu_fine::CpuPqCodeStorageView pq_storage;
    const float* h_pq_codebook = nullptr;
    const float* h_base_fp32 = nullptr;
    const uint8_t* h_base_u8 = nullptr;
    const float* h_queries_fp32 = nullptr;
    const uint8_t* h_queries_u8 = nullptr;
    const idx_t* h_reordered_indices = nullptr;
    const int* h_cluster_sizes = nullptr;
    const float* h_cluster_centers = nullptr;

    int pq_M = 0;
    int pq_K = 0;
    int pq_rerank_n = 0;
    int pq_local_k = 0;
    const insituann::search::ResidualPQGpuCombo* rpq_gpu_combo = nullptr;
    insituann::search::ResidualPQGpuSearchSpec residual_pq_gpu_spec;
    int pq_use_float_rerank = 0;

    long long* h_cluster_offsets = nullptr;
    idx_t* h_top_nprobe_batch = nullptr;
    int* h_topk_local_idx_batch = nullptr;
    float* d_pq_codebook = nullptr;
    float* d_pq_lut_batch = nullptr;
    float* d_query_padded = nullptr;
    float* d_cluster_centers_padded = nullptr;
    idx_t* d_top_nprobe_batch = nullptr;
    uint8_t* d_pq_codes = nullptr;
    long long* d_cluster_offsets = nullptr;
    int* d_cluster_counts = nullptr;
    int rpq_total_physical_sources = 0;
    int rpq_max_sources_per_cluster = 1;
    int* d_probe_candidate_idx = nullptr;
    float* d_probe_candidate_dist = nullptr;
    int* d_rerank_candidate_idx = nullptr;
    float* d_rerank_candidate_dist = nullptr;
    insituann::search::ResidualPQGroupedWorkspace rpq_grouped_workspace;
    cudaEvent_t ev_rpq_gpu_start = nullptr;
    cudaEvent_t ev_rpq_gpu_stop = nullptr;
    cudaEvent_t ev_rpq_d2h_start = nullptr;
    cudaEvent_t ev_rpq_d2h_stop = nullptr;
    int* h_rerank_candidate_idx = nullptr;
    int d_query_batch_valid = 0;
    int d_top_nprobe_batch_valid = 0;
    int h_top_nprobe_batch_valid = 0;
    float* h_pq_lut_batch = nullptr;
    size_t pq_lut_batch_capacity = 0;
    int use_gpu_lut = 0;
    int use_residual_pq_gpu = 0;
    int consume_probe_on_gpu = 0;
    int reuse_query_on_gpu = 0;
    int cpu_fine_num_threads = 0;
    int phase_log_enabled = 0;
    int rpq_kernel_breakdown = 0;
    IVFPQFineRunnerFn fine_runner = nullptr;
};

struct IVFPQSearchCtx {
    IVFPQSearchArg arg = {};
    IVFPQCoarseCtx coarse = {};
    IVFPQStandaloneFineCtx fine = {};
    insituann::SearchBenchmark* benchmark = nullptr;
    long long pq_scanned_codes_total = 0;
    long long pq_adc_lookups_total = 0;
    std::vector<uint8_t> owned_query_u8;
    std::vector<uint8_t> owned_base_u8;
};

#endif  // INSITUANN_IVFPQ_SEARCH_CTX_H
