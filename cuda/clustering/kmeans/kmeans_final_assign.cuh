#ifndef INSITUANN_CUDA_CLUSTERING_KMEANS_FINAL_ASSIGN_CUH
#define INSITUANN_CUDA_CLUSTERING_KMEANS_FINAL_ASSIGN_CUH

#include "clustering/kmeans/kmeans.cuh"

struct KMeansFinalAssignConfig {
    KMeansFinalAssignStrategy strategy = KMeansFinalAssignStrategy::Exact;
    int device_id = 0;
    int max_gpus = 8;
    int batch_size = 1 << 15;
    int centroid_tile = 4096;
};

bool kmeans_assign_full_dataset(
    const KMeansFinalAssignConfig& cfg,
    const KMeansCase& kmeans_cfg,
    const float* h_data,
    const float* d_centroids,
    idx_t* d_assign);

#endif  // INSITUANN_CUDA_CLUSTERING_KMEANS_FINAL_ASSIGN_CUH
