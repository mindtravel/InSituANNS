#ifndef INSITUANN_CUDA_CLUSTERING_KMEANS_MULTIGPU_ASSIGN_CUH
#define INSITUANN_CUDA_CLUSTERING_KMEANS_MULTIGPU_ASSIGN_CUH

#include "clustering/kmeans/kmeans_final_assign.cuh"

bool kmeans_assign_full_dataset_multigpu(
    const KMeansFinalAssignConfig& cfg,
    const KMeansCase& kmeans_cfg,
    const float* h_data,
    const float* d_centroids,
    idx_t* d_assign);

#endif  // INSITUANN_CUDA_CLUSTERING_KMEANS_MULTIGPU_ASSIGN_CUH
