#include "search/ivfpq/stage/residual_pq_gpu_inst.h"
#include "search/ivfpq/stage/residual_pq_gpu_kernels.cuh"

void launch_residual_pq_probe_by_m12(
    int local_k,
    int thread_k,
    dim3 dense_grid,
    size_t shmem,
    cudaStream_t stream,
    const float* d_queries,
    const float* d_centroids,
    const idx_t* d_top_nprobe,
    const uint8_t* d_pq_codes,
    const long long* d_cluster_offsets,
    const int* d_cluster_counts,
    const float* d_codebook,
    int n_query,
    int dim,
    int n_total_clusters,
    int n_probes,
    int* d_probe_candidate_idx,
    float* d_probe_candidate_dist)
{
    insituann::search::rpq_kernels::launch_residual_pq_probe_by_m<12>(
        local_k, thread_k, dense_grid, shmem, stream, d_queries, d_centroids,
        d_top_nprobe, d_pq_codes, d_cluster_offsets, d_cluster_counts, d_codebook,
        n_query, dim, n_total_clusters, n_probes, d_probe_candidate_idx,
        d_probe_candidate_dist);
}
