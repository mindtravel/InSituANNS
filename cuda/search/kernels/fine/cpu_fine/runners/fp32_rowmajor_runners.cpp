#include "search/kernels/fine/cpu_fine/runners/fp32_rowmajor_runners.h"

#include "search/kernels/fine/cpu_fine/executor/cpu_fine_batch_view.h"
#include "search/kernels/fine/cpu_fine/runners/fp32_rowmajor_evaluators.h"
#include "search/kernels/fine/cpu_fine/schedulers/cluster_based_v1.h"

#include <stdexcept>

namespace insituann {
namespace cpu_fine {

namespace {

void require_fp32_rowmajor_storage(const CpuIvfStorageView* storage) {
    if (!storage || storage->layout != CPU_FINE_LAYOUT_FP32_ROW_MAJOR ||
        !storage->fp32_row_major || !storage->row_major_offsets ||
        !storage->cluster_counts) {
        throw std::invalid_argument("CPU fine runner requires fp32 row-major storage");
    }
}

template <typename Evaluator>
long long run_cluster_scratch(const CpuFineRunArgs& args)
{
    require_fp32_rowmajor_storage(args.storage);
    const CpuFineBatchView* batch = args.batch;
    return cluster_based_v1_detail::cluster_based_v1_rowmajor_with_scratch<Evaluator>(
        args.storage->fp32_row_major,
        args.storage->row_major_offsets,
        args.storage->cluster_counts,
        args.query,
        args.top_nprobe,
        batch->n_query,
        args.storage->dim,
        args.storage->n_total_clusters,
        args.n_probes,
        args.topk,
        args.distance_mode,
        args.num_threads,
        batch->h_topk_local_idx_batch,
        batch->h_topk_dist_out,
        batch->h_thread_dists,
        batch->h_thread_idxs,
        batch->h_thread_sizes,
        batch->h_thread_touched);
}

template <typename Evaluator>
long long run_cluster_metadata(const CpuFineRunArgs& args)
{
    require_fp32_rowmajor_storage(args.storage);
    const CpuFineBatchView* batch = args.batch;
    return cluster_based_v1_detail::cluster_based_v1_rowmajor_with_metadata<Evaluator>(
        args.storage->fp32_row_major,
        args.storage->row_major_offsets,
        args.storage->cluster_counts,
        args.query,
        batch->h_cluster_query_offset_batch,
        batch->h_cluster_query_data_batch,
        batch->h_active_cluster_ids_batch,
        batch->active_cluster_count,
        batch->n_query,
        args.storage->dim,
        args.storage->n_total_clusters,
        args.n_probes,
        args.topk,
        args.distance_mode,
        args.num_threads,
        batch->h_topk_local_idx_batch,
        batch->h_topk_dist_out,
        batch->h_thread_dists,
        batch->h_thread_idxs,
        batch->h_thread_sizes,
        batch->h_thread_touched);
}

template <typename Evaluator>
long long run_cluster_compact_metadata(const CpuFineRunArgs& args)
{
    require_fp32_rowmajor_storage(args.storage);
    const CpuFineBatchView* batch = args.batch;
    return cluster_based_v1_detail::cluster_based_v1_rowmajor_with_compact_metadata<Evaluator>(
        args.storage->fp32_row_major,
        args.storage->row_major_offsets,
        args.storage->cluster_counts,
        args.query,
        batch->h_cluster_query_offset_batch,
        batch->h_cluster_query_data_batch,
        batch->h_active_cluster_ids_batch,
        batch->active_cluster_count,
        batch->n_query,
        args.storage->dim,
        args.storage->n_total_clusters,
        args.n_probes,
        args.topk,
        args.distance_mode,
        args.num_threads,
        batch->h_topk_local_idx_batch,
        batch->h_topk_dist_out,
        batch->h_thread_dists,
        batch->h_thread_idxs,
        batch->h_thread_sizes,
        batch->h_thread_touched);
}

}  // namespace

long long fp32_rowmajor_avx_cluster_dynamic_scratch(const CpuFineRunArgs& args) {
    return run_cluster_scratch<Fp32RowMajorAvxEvaluator>(args);
}

long long fp32_rowmajor_avx_cluster_dynamic_metadata(const CpuFineRunArgs& args) {
    return run_cluster_metadata<Fp32RowMajorAvxEvaluator>(args);
}

long long fp32_rowmajor_avx_cluster_dynamic_compact_metadata(const CpuFineRunArgs& args) {
    return run_cluster_compact_metadata<Fp32RowMajorAvxEvaluator>(args);
}

long long fp32_rowmajor_scalar_cluster_dynamic_scratch(const CpuFineRunArgs& args) {
    return run_cluster_scratch<Fp32RowMajorScalarEvaluator>(args);
}

long long fp32_rowmajor_scalar_cluster_dynamic_metadata(const CpuFineRunArgs& args) {
    return run_cluster_metadata<Fp32RowMajorScalarEvaluator>(args);
}

long long fp32_rowmajor_scalar_cluster_dynamic_compact_metadata(const CpuFineRunArgs& args) {
    return run_cluster_compact_metadata<Fp32RowMajorScalarEvaluator>(args);
}

long long fp32_rowmajor_naive_cluster_dynamic_scratch(const CpuFineRunArgs& args) {
    return run_cluster_scratch<Fp32RowMajorNaiveEvaluator>(args);
}

long long fp32_rowmajor_naive_cluster_dynamic_metadata(const CpuFineRunArgs& args) {
    return run_cluster_metadata<Fp32RowMajorNaiveEvaluator>(args);
}

}  // namespace cpu_fine
}  // namespace insituann
