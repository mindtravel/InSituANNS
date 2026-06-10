#include "search/ivfpq/ivfpq_search_ctx.h"
#include "search/ivfpq/stage/ivfpq_stages.cuh"
#include "search/ivfpq/stage/ivfpq_cpu_rerank.h"
#include "search/ivfpq/stage/ivfpq_gpu_lut.cuh"
#include "utils/check_cuda_error.cuh"
#include "benchmark/search_benchmark.h"

#include <algorithm>
#include <chrono>

static const uint8_t* batch_query_u8_or_null(
    const IVFPQStandaloneFineCtx& fine,
    int batch_start,
    int dim)
{
    return fine.h_queries_u8 ? fine.h_queries_u8 + (size_t)batch_start * dim : nullptr;
}

static void fill_stage2_outputs(IVFPQStandaloneFineCtx& fine, int batch_n, int topk) {
    std::fill(
        fine.h_topk_local_idx_batch,
        fine.h_topk_local_idx_batch + (size_t)batch_n * topk,
        -1);
}

static void ivfpq_fine_cpu_lut_common(
    IVFPQSearchCtx* ctx,
    int batch_start,
    int batch_n,
    const float* precomputed_lut,
    double gpu_lut_build_ms,
    double gpu_lut_d2h_ms)
{
    const IVFPQSearchArg& arg = ctx->arg;
    IVFPQStandaloneFineCtx& fine = ctx->fine;
    const int dim = arg.n_dim;
    const int topk = arg.k;
    const int nprobe = arg.n_probes;
    const float* batch_query_fp32 = arg.h_queries_fp32 + (size_t)batch_start * dim;
    const uint8_t* batch_query_u8 = batch_query_u8_or_null(fine, batch_start, dim);
    float* batch_dist_out = arg.h_topk_dist_out + (size_t)batch_start * topk;
    const int num_threads = fine.cpu_fine_num_threads;

    insituann::cpu_fine::PQResidCpuLUTTiming pq_timing;
    (void)insituann::cpu_fine::cpu_fine_kernel_pq_resid_cpu_lut_timed(
        fine.h_base_u8,
        fine.h_cluster_offsets,
        fine.h_cluster_sizes,
        fine.pq_storage,
        fine.h_pq_codebook,
        fine.h_cluster_centers,
        batch_query_u8,
        batch_query_fp32,
        precomputed_lut,
        fine.h_base_fp32,
        fine.pq_use_float_rerank,
        fine.h_top_nprobe_batch,
        batch_n,
        dim,
        arg.n_total_cluster,
        nprobe,
        topk,
        fine.pq_rerank_n,
        fine.pq_M,
        fine.pq_K,
        num_threads,
        fine.h_topk_local_idx_batch,
        batch_dist_out,
        &pq_timing);
    if (precomputed_lut) {
        pq_timing.lut_build_ms = gpu_lut_build_ms;
        pq_timing.lut_d2h_ms = gpu_lut_d2h_ms;
    }
    if (ctx->benchmark) {
        ctx->benchmark->addStageTime("pq_workspace_alloc", pq_timing.workspace_ms);
        ctx->benchmark->addStageTime("pq_adc_lut_scan", pq_timing.adc_lut_scan_ms);
        ctx->benchmark->addStageTime("pq_residual", pq_timing.residual_ms);
        ctx->benchmark->addStageTime("pq_lut_build", pq_timing.lut_build_ms);
        ctx->benchmark->addStageTime("pq_lut_d2h", pq_timing.lut_d2h_ms);
        ctx->benchmark->addStageTime("pq_adc_lookup", pq_timing.adc_lookup_ms);
        ctx->benchmark->addStageTime("pq_heap_push", pq_timing.heap_push_ms);
        ctx->benchmark->addStageTime("pq_rerank", pq_timing.rerank_ms);
        ctx->benchmark->addField("pq_heap_pushes", (double)pq_timing.heap_pushes);
    }
    ctx->pq_scanned_codes_total += pq_timing.scanned_codes;
    ctx->pq_adc_lookups_total += pq_timing.adc_lookups;
}


void ivfpq_fine_gpu_lut_cpu_scan(
    IVFPQSearchCtx* ctx,
    int batch_start,
    int batch_n)
{
    const IVFPQSearchArg& arg = ctx->arg;
    IVFPQStandaloneFineCtx& fine = ctx->fine;
    const int dim = arg.n_dim;
    const int nprobe = arg.n_probes;
    const int topk = arg.k;
    const float* batch_query_fp32 = arg.h_queries_fp32 + (size_t)batch_start * dim;
    const size_t lut_elems =
        (size_t)batch_n * (size_t)nprobe * (size_t)fine.pq_M * (size_t)fine.pq_K;
    double gpu_lut_build_ms = 0.0;
    double gpu_lut_d2h_ms = 0.0;

    fill_stage2_outputs(fine, batch_n, topk);
    const auto lut_t0 = std::chrono::high_resolution_clock::now();
    CUDA_CHECK(cudaMemcpyAsync(
        ctx->coarse.d_query_batch,
        batch_query_fp32,
        (size_t)batch_n * dim * sizeof(float),
        cudaMemcpyHostToDevice,
        ctx->coarse.stream));
    CUDA_CHECK(cudaMemcpyAsync(
        fine.d_top_nprobe_batch,
        fine.h_top_nprobe_batch,
        (size_t)batch_n * nprobe * sizeof(idx_t),
        cudaMemcpyHostToDevice,
        ctx->coarse.stream));
    ivfpq_build_lut_gpu(
        ctx->coarse.d_query_batch,
        ctx->coarse.d_cluster_centers,
        fine.d_top_nprobe_batch,
        fine.d_pq_codebook,
        batch_n,
        dim,
        arg.n_total_cluster,
        nprobe,
        fine.pq_M,
        fine.pq_K,
        fine.d_pq_lut_batch,
        ctx->coarse.stream);
    const auto copy_t0 = std::chrono::high_resolution_clock::now();
    CUDA_CHECK(cudaMemcpyAsync(
        fine.h_pq_lut_batch,
        fine.d_pq_lut_batch,
        lut_elems * sizeof(float),
        cudaMemcpyDeviceToHost,
        ctx->coarse.stream));
    CUDA_SYNC_CHECK(ctx->coarse.stream, "ivfpq gpu lut d2h");
    const auto copy_t1 = std::chrono::high_resolution_clock::now();
    gpu_lut_build_ms = std::chrono::duration<double, std::milli>(copy_t1 - lut_t0).count();
    gpu_lut_d2h_ms = std::chrono::duration<double, std::milli>(copy_t1 - copy_t0).count();
    ivfpq_fine_cpu_lut_common(
        ctx,
        batch_start,
        batch_n,
        fine.h_pq_lut_batch,
        gpu_lut_build_ms,
        gpu_lut_d2h_ms);
}

void ivfpq_fine_cpu_lut(
    IVFPQSearchCtx* ctx,
    int batch_start,
    int batch_n)
{
    const int topk = ctx->arg.k;
    fill_stage2_outputs(ctx->fine, batch_n, topk);
    ivfpq_fine_cpu_lut_common(ctx, batch_start, batch_n, nullptr, 0.0, 0.0);
}

