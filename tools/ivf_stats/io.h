#ifndef IVF_STATS_IO_H
#define IVF_STATS_IO_H

#include "cuda/clustering/kmeans/kmeans_stats.cuh"
#include <string>
#include <vector>

// 导出每个向量的残差到 CSV
void export_residuals(
    const float* h_data,
    const float* h_centroids,
    const int* h_assign,
    int n, int dim, int k,
    DistanceType dist_type,
    const std::string& filepath);

// 导出 meta.json
void export_meta(
    const std::string& dataset,
    const std::string& data_path,
    size_t n_vectors,
    int n_clusters_requested,
    int actual_k,
    int kmeans_iters,
    DistanceType dist_type,
    float kmeans_objective,
    double elapsed_ms,
    const std::string& filepath);

// 从 reordered_indices 反推 assignments（避免重复计算）
std::vector<int> derive_assignments_from_reordered_indices(
    const idx_t* reordered_indices,
    const int* cluster_counts,
    int n, int k);

// 导出向量残差到二进制文件（用于 Python PCA 分析）
// 格式：header[n, dim, k] + data[n vectors × dim floats] + assignments[n ints]
void export_vector_residuals_binary(
    const float* h_data,
    const float* h_centroids,
    const int* h_assign,
    int n, int dim, int k,
    const std::string& filepath);

#endif
