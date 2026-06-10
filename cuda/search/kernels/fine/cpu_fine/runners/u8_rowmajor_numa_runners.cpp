#include "search/kernels/fine/cpu_fine/runners/u8_rowmajor_numa_runners.h"

#include "search/kernels/fine/cpu_fine/executor/cpu_fine_batch_view.h"
#include "search/kernels/fine/cpu_fine/kernels/kernel_u8_v3.h"
#include "search/kernels/fine/cpu_fine/schedulers/cluster_based_v1_u8_numa.h"

#include <stdexcept>

namespace insituann {
namespace cpu_fine {
namespace {

void require_u8_rowmajor_storage(const CpuIvfStorageView* storage) {
    if (!storage || storage->layout != CPU_FINE_LAYOUT_U8_ROW_MAJOR ||
        !storage->u8_row_major || !storage->u8_row_major_offsets || !storage->cluster_counts) {
        throw std::invalid_argument("CPU fine runner requires u8 row-major storage");
    }
}

using U8V3Evaluator = U8V3Kernel;

inline const uint8_t* query_u8(const CpuFineRunArgs& args) {
    return reinterpret_cast<const uint8_t*>(args.query);
}

template <typename Evaluator>
long long run_scratch(const CpuFineRunArgs& args) {
    require_u8_rowmajor_storage(args.storage);
    const CpuFineBatchView* batch = args.batch;
    return cluster_based_v1_u8_numa_detail::cluster_based_v1_u8_numa_with_scratch<Evaluator>(
        args.storage->u8_row_major,
        args.storage->u8_row_major_offsets,
        args.storage->cluster_counts,
        query_u8(args),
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
long long run_metadata(const CpuFineRunArgs& args) {
    require_u8_rowmajor_storage(args.storage);
    const CpuFineBatchView* batch = args.batch;
    return cluster_based_v1_u8_numa_detail::cluster_based_v1_u8_numa_with_metadata<Evaluator>(
        args.storage->u8_row_major,
        args.storage->u8_row_major_offsets,
        args.storage->cluster_counts,
        query_u8(args),
        batch->h_cluster_query_offset_batch,
        batch->h_cluster_query_data_batch,
        batch->h_active_cluster_ids_batch,
        batch->active_cluster_count,
        args.numa_cluster_boundaries,
        args.numa_cluster_boundary_count,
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
long long run_compact_metadata(const CpuFineRunArgs& args) {
    require_u8_rowmajor_storage(args.storage);
    const CpuFineBatchView* batch = args.batch;
    return cluster_based_v1_u8_numa_detail::cluster_based_v1_u8_numa_with_compact_metadata<Evaluator>(
        args.storage->u8_row_major,
        args.storage->u8_row_major_offsets,
        args.storage->cluster_counts,
        query_u8(args),
        batch->h_cluster_query_offset_batch,
        batch->h_cluster_query_data_batch,
        batch->h_active_cluster_ids_batch,
        batch->active_cluster_count,
        args.numa_cluster_boundaries,
        args.numa_cluster_boundary_count,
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

long long u8_rowmajor_cluster_dynamic_numa_scratch(const CpuFineRunArgs& args) {
    return run_scratch<U8V3Evaluator>(args);
}

long long u8_rowmajor_cluster_dynamic_numa_metadata(const CpuFineRunArgs& args) {
    return run_metadata<U8V3Evaluator>(args);
}

long long u8_rowmajor_cluster_dynamic_numa_compact_metadata(const CpuFineRunArgs& args) {
    return run_compact_metadata<U8V3Evaluator>(args);
}

}  // namespace cpu_fine
}  // namespace insituann
