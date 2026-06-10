#ifndef INSITUANN_CUDA_CLUSTERING_KMEANS_FAST_IVF_CUH
#define INSITUANN_CUDA_CLUSTERING_KMEANS_FAST_IVF_CUH

#include "clustering/clustering.cuh"
#include "clustering/kmeans/kmeans.cuh"

bool run_fast_ivf_kmeans_inplace(
    const ClusteringConfig& cfg,
    const KMeansCase& base_kmeans_cfg,
    float* h_data,
    int n,
    int dim,
    int k,
    float* d_centroids,
    idx_t* reordered_indices,
    ClusterInfo* cluster_info);

#endif  // INSITUANN_CUDA_CLUSTERING_KMEANS_FAST_IVF_CUH
