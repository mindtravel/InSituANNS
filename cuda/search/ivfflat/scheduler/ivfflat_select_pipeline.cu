#include "utils/pch.h"
#include "search/ivfflat/scheduler/ivfflat_scheduler.cuh"
#include "search/ivfflat/pipeline/ivfflat_pipeline.cuh"
#include "search/ivfflat/ivfflat_search.cuh"
#include "search/ivfflat/ivfflat_search_ctx.h"
#include "utils/utils.cuh"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>

// ============================================================
// 公开接口 - 只保留 CPU 精筛路径
// ============================================================
void ivfflat_select_pipeline(
    IVFSearchCtx*            ctx,
    bool                     serial,
    IVFSearchBenchmarkResult* benchmark_result
) {
    (void)serial;
    IVFFlatCoarseCtx* coarse = &ctx->flat_coarse;
    IVFFlatFineCtx* fine = &ctx->flat_fine;
    IVFSearchArg* arg = &ctx->arg;
    (void)coarse;

    float* h_topk_dist_out = fine->h_topk_dist_out;
    idx_t* h_topk_index_out = fine->h_topk_index_out;

    ivfflat_pipeline_cpu(ctx, benchmark_result);

    // cluster_vec_cache removed - not needed for CPU-only path
    (void)h_topk_dist_out;
    (void)h_topk_index_out;
}
