/**
 * Stage3 CPU 精筛（精简版）
 * 仅保留 main 的 V3 / V3_U8 路径，弃用历史 legacy / top10 worker 分支。
 */

#include "utils/pch.h"
#include "search/ivfflat/stage/ivfflat_stages.cuh"
#include "search/kernels/fine/cpu_fine/cpu_fine.h"
#include "search/kernels/fine/cpu_fine/dispatch/cpu_ivf_kernel_combos.h"
#include "cpu/utils/cpu_affinity.h"
#include "search/kernels/fine/cpu_fine/schedulers/thread_stats.h"
#include "utils/nsight_nvtx.h"
#include "utils/perf_control.h"

#include <algorithm>
#include <stdexcept>
#include <chrono>

namespace cpu_stage3_detail {

static inline auto fine_now() {
    return std::chrono::high_resolution_clock::now();
}

static inline double fine_elapsed_ms(
    std::chrono::high_resolution_clock::time_point a,
    std::chrono::high_resolution_clock::time_point b)
{
    return std::chrono::duration<double, std::milli>(b - a).count();
}

static void map_local_idx_to_global(
    int current_n_querys,
    int topk,
    const int* h_topk_local_idx,
    const idx_t* h_reordered_indices,
    idx_t* h_topk_index_out)
{
    const size_t n_out = (size_t)current_n_querys * (size_t)topk;
    for (size_t i = 0; i < n_out; ++i) {
        int pos = h_topk_local_idx[i];
        h_topk_index_out[i] = (pos >= 0) ? h_reordered_indices[(size_t)pos] : (idx_t)-1;
    }
}


} // namespace cpu_stage3_detail

void ivfflat_fine_cpu(
    IVFSearchCtx* ctx,
    const insituann::cpu_fine::CpuFineBatchView& view)
{
    NVTX_PUSH("IVFFlat_Fine_CPU");

    const IVFSearchArg* arg = &ctx->arg;
    const IVFFlatFineCtx* owner_fine = &ctx->flat_fine;
    if (!owner_fine || !arg) {
        NVTX_POP();
        throw std::runtime_error("Stage3-CPU: invalid ctx/arg/fine");
    }
    if (!owner_fine->h_reordered_indices || !owner_fine->h_cluster_sizes) {
        NVTX_POP();
        throw std::runtime_error("Stage3-CPU: missing reordered indices or cluster sizes");
    }

    const int current_n_querys = view.n_query > 0 ? view.n_query : arg->n_query;
    const idx_t* h_top_nprobe = view.h_top_nprobe_batch;
    if (!h_top_nprobe) {
        NVTX_POP();
        throw std::runtime_error("Stage3-CPU: missing h_top_nprobe_batch scratch; prepare was not completed");
    }

    const int num_threads = insituann::resolve_cpu_fine_thread_count();
    insituann::cpu_fine::thread_stats_detail::clear_latest_fine_timing();
    if (!owner_fine->cached_combo || !owner_fine->cached_query_prepare || !owner_fine->cached_cluster_runner) {
        NVTX_POP();
        throw std::runtime_error(
            "Stage3-CPU: missing cached fine runner state in FineCtx; prepare must select it before Stage3");
    }

    int* h_topk_local_idx = view.h_topk_local_idx_batch;
    const size_t n_topk = (size_t)current_n_querys * (size_t)arg->k;
    if (!h_topk_local_idx) {
        throw std::runtime_error("Stage3-CPU: missing h_topk_local_idx_batch scratch; prepare was not completed");
    }
    auto outer_timing = insituann::cpu_fine::thread_stats_detail::get_latest_fine_timing();
    auto scratch_outer_t0 = cpu_stage3_detail::fine_now();
    std::fill(h_topk_local_idx, h_topk_local_idx + n_topk, -1);
    outer_timing.scratch_clear_ms += cpu_stage3_detail::fine_elapsed_ms(scratch_outer_t0, cpu_stage3_detail::fine_now());
    insituann::cpu_fine::thread_stats_detail::record_latest_fine_timing(outer_timing);
    const size_t v3_heap_elems = (size_t)num_threads * (size_t)current_n_querys * (size_t)arg->k;
    const size_t v3_touch_elems = (size_t)num_threads * (size_t)current_n_querys;
    if (!view.h_thread_dists || !view.h_thread_idxs ||
        !view.h_thread_sizes || !view.h_thread_touched ||
        view.h_thread_topk_capacity < v3_heap_elems ||
        view.h_thread_query_capacity < v3_touch_elems) {
        throw std::runtime_error("Stage3-CPU: missing V3 thread scratch; prepare was not completed");
    }

    auto query_t0 = cpu_stage3_detail::fine_now();
    const float* query_ptr = owner_fine->cached_query_prepare(&view, current_n_querys, arg->n_dim);
    auto query_timing = insituann::cpu_fine::thread_stats_detail::get_latest_fine_timing();
    query_timing.query_prepare_ms += cpu_stage3_detail::fine_elapsed_ms(query_t0, cpu_stage3_detail::fine_now());
    insituann::cpu_fine::thread_stats_detail::record_latest_fine_timing(query_timing);
    if (!query_ptr) {
        throw std::runtime_error("Stage3-CPU: selected query buffer unavailable for cached runner");
    }

    NVTX_PUSH(owner_fine->cached_combo->nvtx_tag);
    {
        const insituann::profiling::PerfControlScope perf_scope;
        auto runner_t0 = cpu_stage3_detail::fine_now();
        const insituann::cpu_fine::CpuFineRunArgs run_args{
            &owner_fine->cached_storage_view,
            query_ptr,
            h_top_nprobe,
            &view,
            arg->n_probes,
            arg->k,
            0, /* L2 */
            num_threads,
            owner_fine->h_numa_cluster_boundaries,
            owner_fine->h_numa_cluster_boundary_count};
        (void)owner_fine->cached_cluster_runner(run_args);
        auto timing = insituann::cpu_fine::thread_stats_detail::get_latest_fine_timing();
        timing.runner_ms += cpu_stage3_detail::fine_elapsed_ms(runner_t0, cpu_stage3_detail::fine_now());
        insituann::cpu_fine::thread_stats_detail::record_latest_fine_timing(timing);
    }
    NVTX_POP();

    auto map_t0 = cpu_stage3_detail::fine_now();
    cpu_stage3_detail::map_local_idx_to_global(
        current_n_querys, arg->k, h_topk_local_idx,
        owner_fine->h_reordered_indices, view.h_topk_index_out);
    auto timing = insituann::cpu_fine::thread_stats_detail::get_latest_fine_timing();
    timing.id_map_ms += cpu_stage3_detail::fine_elapsed_ms(map_t0, cpu_stage3_detail::fine_now());
    insituann::cpu_fine::thread_stats_detail::record_latest_fine_timing(timing);
    NVTX_POP();
}
