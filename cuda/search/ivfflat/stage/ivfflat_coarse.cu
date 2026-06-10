#include "utils/pch.h"
#include "search/ivfflat/ivfflat_search.cuh"
#include "search/ivfflat/stage/ivfflat_stages.cuh"
#include "search/kernels/coarse/stage/coarse_stage_runner.cuh"
#include "l2norm/l2norm.cuh"
#include "l2norm/l2norm_fp16.cuh"
#include "utils/cudatimer.h"
#include "utils/utils.cuh"

// ---------- Stage1: query norm + 粗筛（fp32 或 fp16 GEMM + topk） ----------
void ivfflat_coarse(IVFSearchCtx* ctx, int pid) {
    IVFFlatCoarseCtx* coarse = &ctx->flat_coarse;
    IVFFlatFineCtx* fine = &ctx->flat_fine;
    IVFSearchArg* arg = &ctx->arg;
    cudaStream_t stream = coarse->stream_0 ? coarse->stream_0 : 0;

    const int current_n_querys = coarse->current_n_querys;
    const int n_dim = arg->n_dim;
    const int n_probes = arg->n_probes;
    const int n_total_clusters = arg->n_total_clusters;

    insituann::coarse::CoarseStageRunArgs run_args;
    run_args.fp16_coarse = arg->fp16_coarse;
    run_args.distance_mode = arg->distance_mode;
    run_args.n_query = current_n_querys;
    run_args.dim = n_dim;
    run_args.nlist = n_total_clusters;
    run_args.nprobe = n_probes;
    run_args.cluster_tile_size = coarse->coarse_cluster_tile_size;
    run_args.l2_topk_policy = coarse->coarse_l2_topk_policy;
    run_args.d_query = coarse->d_pool_query_batch[pid];
    run_args.d_query_fp16 = coarse->d_pool_query_fp16[pid];
    run_args.d_query_norm = coarse->d_pool_query_norm[pid];
    run_args.d_query_norm_fp16 = coarse->d_pool_query_norm_fp16[pid];
    run_args.d_cluster_centers = coarse->d_cluster_centers;
    run_args.d_cluster_centers_fp16 = coarse->d_cluster_centers_fp16;
    run_args.d_cluster_centers_norm = coarse->d_cluster_centers_norm;
    run_args.d_cluster_centers_norm_fp16 = coarse->d_cluster_centers_norm_fp16;
    run_args.d_inner_product = coarse->d_pool_inner_product[pid];
    run_args.d_top_nprobe_dist = coarse->d_pool_top_nprobe_dist[pid];
    run_args.d_top_nprobe_index = coarse->d_top_nprobe_index[pid];
    run_args.d_tile_top_nprobe_dist = coarse->d_tile_top_nprobe_dist[pid];
    run_args.d_tile_top_nprobe_index = coarse->d_tile_top_nprobe_index[pid];
    run_args.d_l2_topk_scratch_dist = coarse->d_coarse_l2_tile_topk_scratch_dist[pid];
    run_args.d_l2_topk_scratch_index = coarse->d_coarse_l2_tile_topk_scratch_index[pid];
    run_args.cublas_handle = coarse->cublas_handle;
    run_args.stream = stream;
    run_args.cuvs_res = coarse->cuvs_res;

    NVTX_PUSH("IVFFlat_Coarse");
    CUDATimer timer("Step 1: Coarse Search", ENABLE_CUDA_TIMING);
    insituann::coarse::CoarseStageTiming timing;
    insituann::coarse::run_coarse_stage(run_args, &timing);
    coarse->debug_coarse_gemm_ms += timing.gemm_ms;
    coarse->debug_coarse_topk_ms += timing.topk_ms;
    NVTX_POP();

    (void)fine;
}
