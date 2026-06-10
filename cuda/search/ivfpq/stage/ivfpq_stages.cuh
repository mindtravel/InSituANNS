#ifndef INSITUANN_IVFPQ_STAGES_H
#define INSITUANN_IVFPQ_STAGES_H

#include "search/ivfpq/ivfpq_search_ctx.h"

struct IVFPQBatchView {
    int batch_id = 0;
    int batch_start = 0;
    int batch_n = 0;
    const float* h_queries_fp32 = nullptr;
    const uint8_t* h_queries_u8 = nullptr;
    float* h_topk_dist_out = nullptr;
    idx_t* h_topk_index_out = nullptr;
    idx_t* h_top_nprobe_batch = nullptr;
    int* h_rerank_candidate_idx = nullptr;
    int* h_topk_local_idx_batch = nullptr;
};

void ivfpq_prepare(IVFPQSearchCtx* ctx, const IVFPQSearchArg* user_arg);
void ivfpq_search_ctx_release(IVFPQSearchCtx* ctx);

void ivfpq_coarse(
    IVFPQSearchCtx* ctx,
    const float* h_query,
    int n_query,
    idx_t* h_top_nprobe_out);

void ivfpq_coarse_for_gpu(
    IVFPQSearchCtx* ctx,
    const float* h_query,
    int n_query);

void ivfpq_coarse_to_device(
    IVFPQSearchCtx* ctx,
    const float* h_query,
    int n_query,
    idx_t* d_top_nprobe_out);

void ivfpq_coarse_preload_query_batch(
    IVFPQSearchCtx* ctx,
    const float* h_query,
    int n_query);

void ivfpq_coarse_preloaded_to_device(
    IVFPQSearchCtx* ctx,
    int n_query,
    idx_t* d_top_nprobe_out);

void ivfpq_fine(
    IVFPQSearchCtx* ctx,
    int batch_start,
    int batch_n);

void ivfpq_fine_residual_pq_gpu(
    IVFPQSearchCtx* ctx,
    int batch_start,
    int batch_n);

void ivfpq_fine_residual_pq_gpu_candidates(
    IVFPQSearchCtx* ctx,
    const IVFPQBatchView& view);

void ivfpq_rerank_residual_pq_candidates_cpu(
    IVFPQSearchCtx* ctx,
    const IVFPQBatchView& view);

void ivfpq_prewarm_residual_pq_rerank_cpu(
    IVFPQSearchCtx* ctx,
    int batch_n);

void ivfpq_fine_gpu_lut_cpu_scan(
    IVFPQSearchCtx* ctx,
    int batch_start,
    int batch_n);

void ivfpq_fine_cpu_lut(
    IVFPQSearchCtx* ctx,
    int batch_start,
    int batch_n);

void ivfpq_map_ids(
    IVFPQSearchCtx* ctx,
    int batch_start,
    int batch_n);

void ivfpq_map_ids_view(
    IVFPQSearchCtx* ctx,
    const IVFPQBatchView& view);

#endif  // INSITUANN_IVFPQ_STAGES_H
