#ifndef INSITUANN_CUDA_CLUSTERING_KMEANS_MULTIGPU_TRAIN_CUH
#define INSITUANN_CUDA_CLUSTERING_KMEANS_MULTIGPU_TRAIN_CUH

#include "clustering/kmeans/kmeans_final_assign.cuh"

bool kmeans_train_centroids_multigpu(
    const KMeansFinalAssignConfig& cfg,
    const KMeansCase& kmeans_cfg,
    const float* h_data,
    float* d_centroids,
    float* h_objective);

#endif  // INSITUANN_CUDA_CLUSTERING_KMEANS_MULTIGPU_TRAIN_CUH
