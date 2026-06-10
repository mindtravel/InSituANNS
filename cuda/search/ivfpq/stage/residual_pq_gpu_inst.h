#ifndef INSITUANN_RESIDUAL_PQ_GPU_INST_H
#define INSITUANN_RESIDUAL_PQ_GPU_INST_H

#include "utils/pch.h"

#include <cuda_runtime.h>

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
    float* d_probe_candidate_dist);

void launch_residual_pq_probe_by_m16(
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
    float* d_probe_candidate_dist);

void launch_residual_pq_probe_by_m25(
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
    float* d_probe_candidate_dist);

#endif
