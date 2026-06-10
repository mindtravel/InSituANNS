#ifndef INSITUANN_COARSE_RPQ_METADATA_CUH
#define INSITUANN_COARSE_RPQ_METADATA_CUH

#include "utils/pch.h"

namespace insituann {
namespace coarse {

void merge_tile_topk_with_rpq_source_counts(
    float* d_global_dist,
    idx_t* d_global_index,
    const float* d_tile_dist,
    const idx_t* d_tile_index,
    const int* d_cluster_source_offsets,
    int n_query,
    int global_k,
    int tile_k,
    int n_total_clusters,
    int cluster_offset,
    int* d_rpq_source_counts,
    cudaStream_t stream);

void build_rpq_source_counts_from_topnprobe(
    const idx_t* d_top_nprobe,
    const int* d_cluster_source_offsets,
    int n_query,
    int n_total_clusters,
    int n_probes,
    int* d_rpq_source_counts,
    cudaStream_t stream);

}  // namespace coarse
}  // namespace insituann

#endif  // INSITUANN_COARSE_RPQ_METADATA_CUH
