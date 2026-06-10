#include "search/ivfpq/ivfpq_search_ctx.h"
#include "search/ivfpq/stage/ivfpq_stages.cuh"
#include "search/kernels/coarse/stage/coarse_stage_runner.cuh"
#include "l2norm/l2norm.cuh"
#include "l2norm/l2norm_fp16.cuh"
#include "utils/check_cuda_error.cuh"
#include "benchmark/search_benchmark.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cuda_fp16.h>
#include <vector>

namespace {

static bool ivfpq_detailed_timing_enabled() {
    const char* env = std::getenv("INSITUANN_IVFPQ_DETAILED_TIMING");
    return env && env[0] == '1';
}

static insituann::coarse::CoarseStageRunArgs make_coarse_run_args(
    IVFPQSearchCtx* ctx,
    int n_query)
{
    const IVFPQSearchArg& arg = ctx->arg;
    IVFPQCoarseCtx& coarse = ctx->coarse;

    insituann::coarse::CoarseStageRunArgs run_args;
    run_args.fp16_coarse = arg.fp16_coarse;
    run_args.distance_mode = arg.distance_mode;
    run_args.n_query = n_query;
    run_args.dim = arg.n_dim;
    run_args.nlist = arg.n_total_cluster;
    run_args.nprobe = arg.n_probes;
    run_args.cluster_tile_size = coarse.coarse_cluster_tile_size;
    run_args.l2_topk_policy = coarse.coarse_l2_topk_policy;
    run_args.d_query = coarse.d_query_batch;
    run_args.d_query_fp16 = coarse.d_query_fp16;
    run_args.d_query_norm = coarse.d_query_norm;
    run_args.d_query_norm_fp16 = coarse.d_query_norm_fp16;
    run_args.d_cluster_centers = coarse.d_cluster_centers;
    run_args.d_cluster_centers_fp16 = coarse.d_cluster_centers_fp16;
    run_args.d_cluster_centers_norm = coarse.d_cluster_centers_norm;
    run_args.d_cluster_centers_norm_fp16 = coarse.d_cluster_centers_norm_fp16;
    run_args.d_inner_product = coarse.d_inner_product;
    run_args.d_top_nprobe_dist = coarse.d_top_nprobe_dist;
    run_args.d_top_nprobe_index = coarse.d_top_nprobe_index;
    run_args.d_tile_top_nprobe_dist = coarse.d_tile_top_nprobe_dist;
    run_args.d_tile_top_nprobe_index = coarse.d_tile_top_nprobe_index;
    run_args.d_l2_topk_scratch_dist = coarse.d_coarse_l2_tile_topk_scratch_dist;
    run_args.d_l2_topk_scratch_index = coarse.d_coarse_l2_tile_topk_scratch_index;
    run_args.cublas_handle = coarse.cublas_handle;
    run_args.stream = coarse.stream;
    return run_args;
}

static void ivfpq_preprocess_query(
    IVFPQSearchCtx* ctx,
    const float* h_query,
    int n_query)
{
    const IVFPQSearchArg& arg = ctx->arg;
    IVFPQCoarseCtx& coarse = ctx->coarse;
    const int dim = arg.n_dim;

    CUDA_CHECK(cudaMemcpyAsync(
        coarse.d_query_batch,
        h_query,
        (size_t)n_query * dim * sizeof(float),
        cudaMemcpyHostToDevice,
        coarse.stream));
    compute_l2_norm_gpu(
        coarse.d_query_batch,
        coarse.d_query_norm,
        n_query,
        dim,
        L2NORM_AUTO,
        coarse.stream);

    if (arg.fp16_coarse) {
        std::vector<__half> h_query_fp16((size_t)n_query * dim);
        for (size_t i = 0; i < h_query_fp16.size(); ++i) {
            h_query_fp16[i] = __float2half_rn(h_query[i]);
        }
        CUDA_CHECK(cudaMemcpyAsync(
            coarse.d_query_fp16,
            h_query_fp16.data(),
            h_query_fp16.size() * sizeof(__half),
            cudaMemcpyHostToDevice,
            coarse.stream));
        compute_l2_norm_fp16_gpu(
            coarse.d_query_fp16,
            coarse.d_query_norm_fp16,
            n_query,
            dim,
            coarse.stream);
    }
}

static void ivfpq_coarse_impl(
    IVFPQSearchCtx* ctx,
    const float* h_query,
    bool query_preloaded,
    int n_query,
    idx_t* h_top_nprobe_out,
    idx_t* d_top_nprobe_out,
    bool copy_top_nprobe_to_host,
    bool sync_when_device_only)
{
    IVFPQCoarseCtx& coarse = ctx->coarse;
    const IVFPQSearchArg& arg = ctx->arg;
    const int nprobe = arg.n_probes;
    const bool detailed_timing = ivfpq_detailed_timing_enabled() && ctx->benchmark;

    if (!query_preloaded) {
        const auto prep_t0 = std::chrono::high_resolution_clock::now();
        ivfpq_preprocess_query(ctx, h_query, n_query);
        if (detailed_timing) {
            CUDA_SYNC_CHECK(coarse.stream, "ivfpq stage1 preprocess");
            const auto prep_t1 = std::chrono::high_resolution_clock::now();
            ctx->benchmark->addStageTime(
                "ivfpq_coarse_query_preprocess",
                std::chrono::duration<double, std::milli>(prep_t1 - prep_t0).count());
        }
    } else if (detailed_timing) {
        ctx->benchmark->addStageTime("ivfpq_coarse_query_preprocess", 0.0);
    }

    insituann::coarse::CoarseStageRunArgs run_args = make_coarse_run_args(ctx, n_query);
    insituann::coarse::CoarseStageTiming timing;
    insituann::coarse::run_coarse_stage(run_args, detailed_timing ? &timing : nullptr);
    if (detailed_timing) {
        ctx->benchmark->addStageTime("ivfpq_coarse_init_topk", timing.init_topk_ms);
        ctx->benchmark->addStageTime("ivfpq_coarse_tile_fill", timing.tile_fill_ms);
        ctx->benchmark->addStageTime("ivfpq_coarse_gemm", timing.gemm_ms);
        ctx->benchmark->addStageTime("ivfpq_coarse_topk", timing.topk_ms);
        ctx->benchmark->addStageTime("ivfpq_coarse_merge", timing.merge_ms);
    }

    if (d_top_nprobe_out) {
        CUDA_CHECK(cudaMemcpyAsync(
            d_top_nprobe_out,
            coarse.d_top_nprobe_index,
            (size_t)n_query * nprobe * sizeof(idx_t),
            cudaMemcpyDeviceToDevice,
            coarse.stream));
        if (sync_when_device_only) {
            CUDA_SYNC_CHECK(coarse.stream, "ivfpq stage1 coarse to device");
        }
        if (detailed_timing) {
            ctx->benchmark->addStageTime("ivfpq_coarse_d2h_topnprobe", 0.0);
        }
    } else if (copy_top_nprobe_to_host) {
        const auto copy_t0 = std::chrono::high_resolution_clock::now();
        CUDA_CHECK(cudaMemcpyAsync(
            h_top_nprobe_out,
            coarse.d_top_nprobe_index,
            (size_t)n_query * nprobe * sizeof(idx_t),
            cudaMemcpyDeviceToHost,
            coarse.stream));
        CUDA_SYNC_CHECK(coarse.stream, "ivfpq stage1 coarse");
        const auto copy_t1 = std::chrono::high_resolution_clock::now();
        if (detailed_timing) {
            ctx->benchmark->addStageTime(
                "ivfpq_coarse_d2h_topnprobe",
                std::chrono::duration<double, std::milli>(copy_t1 - copy_t0).count());
        }
    } else {
        if (sync_when_device_only) {
            CUDA_SYNC_CHECK(coarse.stream, "ivfpq stage1 coarse for gpu");
        }
        if (detailed_timing) {
            ctx->benchmark->addStageTime("ivfpq_coarse_d2h_topnprobe", 0.0);
        }
    }
}

}  // namespace

void ivfpq_coarse(
    IVFPQSearchCtx* ctx,
    const float* h_query,
    int n_query,
    idx_t* h_top_nprobe_out)
{
    ivfpq_coarse_impl(ctx, h_query, false, n_query, h_top_nprobe_out, nullptr, true, true);
}

void ivfpq_coarse_for_gpu(
    IVFPQSearchCtx* ctx,
    const float* h_query,
    int n_query)
{
    ivfpq_coarse_impl(ctx, h_query, false, n_query, nullptr, nullptr, false, false);
}

void ivfpq_coarse_to_device(
    IVFPQSearchCtx* ctx,
    const float* h_query,
    int n_query,
    idx_t* d_top_nprobe_out)
{
    ivfpq_coarse_impl(ctx, h_query, false, n_query, nullptr, d_top_nprobe_out, false, false);
}

void ivfpq_coarse_preload_query_batch(
    IVFPQSearchCtx* ctx,
    const float* h_query,
    int n_query)
{
    ivfpq_preprocess_query(ctx, h_query, n_query);
}

void ivfpq_coarse_preloaded_to_device(
    IVFPQSearchCtx* ctx,
    int n_query,
    idx_t* d_top_nprobe_out)
{
    IVFPQCoarseCtx& coarse = ctx->coarse;
    const IVFPQSearchArg& arg = ctx->arg;
    const int dim = arg.n_dim;
    const int nprobe = arg.n_probes;
    const int sub_batch = coarse.coarse_sub_batch_size > 0
        ? coarse.coarse_sub_batch_size
        : n_query;

    float* saved_query = coarse.d_query_batch;
    float* saved_query_norm = coarse.d_query_norm;
    __half* saved_query_fp16 = coarse.d_query_fp16;
    __half* saved_query_norm_fp16 = coarse.d_query_norm_fp16;

    for (int off = 0; off < n_query; off += sub_batch) {
        const int n_this = std::min(sub_batch, n_query - off);
        coarse.d_query_batch = saved_query + (size_t)off * dim;
        coarse.d_query_norm = saved_query_norm + off;
        if (saved_query_fp16) {
            coarse.d_query_fp16 = saved_query_fp16 + (size_t)off * dim;
        }
        if (saved_query_norm_fp16) {
            coarse.d_query_norm_fp16 = saved_query_norm_fp16 + off;
        }
        ivfpq_coarse_impl(
            ctx,
            nullptr,
            true,
            n_this,
            nullptr,
            d_top_nprobe_out + (size_t)off * nprobe,
            false,
            false);
    }

    coarse.d_query_batch = saved_query;
    coarse.d_query_norm = saved_query_norm;
    coarse.d_query_fp16 = saved_query_fp16;
    coarse.d_query_norm_fp16 = saved_query_norm_fp16;
}
