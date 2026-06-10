#include "io.h"
#include <fstream>
#include <iostream>
#include <cmath>
#include <thread>
#include <vector>
#include <algorithm>

// ---------------------------------------------------------------------------
// 从 reordered_indices 反推 assignments
//
// reordered_indices[i] = 重排后位置 i 上的向量来自原始数据的哪个索引
// 我们需要的是：每个原始向量被分配到哪个 cluster
// ---------------------------------------------------------------------------
std::vector<int> derive_assignments_from_reordered_indices(
    const idx_t* reordered_indices,
    const int* cluster_counts,
    int n, int k)
{
    std::vector<int> h_assign(n);
    int offset = 0;
    for (int cid = 0; cid < k; ++cid) {
        int cnt = cluster_counts[cid];
        for (int i = 0; i < cnt; ++i) {
            int original_idx = (int)reordered_indices[offset + i];
            h_assign[original_idx] = cid;
        }
        offset += cnt;
    }
    return h_assign;
}

// ---------------------------------------------------------------------------
// 导出残差
// ---------------------------------------------------------------------------
void export_residuals(
    const float* h_data,
    const float* h_centroids,
    const int* h_assign,
    int n, int dim, int k,
    DistanceType dist_type,
    const std::string& filepath)
{
    std::ofstream ofs(filepath);
    if (!ofs.is_open()) {
        std::cerr << "[ERROR] Failed to open " << filepath << std::endl;
        return;
    }
    ofs << "cluster_id,residual\n";

    for (int i = 0; i < n; ++i) {
        int cid = h_assign[i];
        if (cid < 0 || cid >= k) continue;
        const float* vec = h_data + (size_t)i * dim;
        const float* cent = h_centroids + (size_t)cid * dim;

        float dist = 0.0f;
        if (dist_type == L2_DISTANCE) {
            float sum = 0.0f;
            for (int d = 0; d < dim; ++d) {
                float diff = vec[d] - cent[d];
                sum += diff * diff;
            }
            dist = sum;
        } else {
            float dot = 0.0f, norm_a = 0.0f, norm_b = 0.0f;
            for (int d = 0; d < dim; ++d) {
                dot += vec[d] * cent[d];
                norm_a += vec[d] * vec[d];
                norm_b += cent[d] * cent[d];
            }
            float denom = std::sqrt(norm_a * norm_b);
            dist = (denom < 1e-8f) ? 1.0f : (1.0f - dot / denom);
        }
        ofs << cid << "," << dist << "\n";
    }
    ofs.close();
    std::printf("[Stats] Residuals exported to %s\n", filepath.c_str());
}

// ---------------------------------------------------------------------------
// 导出向量残差到二进制文件
//
// 文件格式：
//   Header (16 bytes):
//     - magic:     uint32 = 0x52455643 ("REVC")
//     - n_vectors: int32
//     - dim:       int32
//     - k:         int32
//   Data:
//     - residuals: [n_vectors, dim] float32 (row-major)
//     - assignments: [n_vectors] int32
//
// 残差 = 向量 - 对应聚类中心
// ---------------------------------------------------------------------------
void export_vector_residuals_binary(
    const float* h_data,
    const float* h_centroids,
    const int* h_assign,
    int n, int dim, int k,
    const std::string& filepath)
{
    std::ofstream ofs(filepath, std::ios::binary);
    if (!ofs.is_open()) {
        std::cerr << "[ERROR] Failed to open " << filepath << std::endl;
        return;
    }

    // Write header
    const uint32_t magic = 0x52455643; // "REVC"
    ofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    ofs.write(reinterpret_cast<const char*>(&n), sizeof(n));
    ofs.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
    ofs.write(reinterpret_cast<const char*>(&k), sizeof(k));

    // Write residuals: compute on-the-fly to avoid extra memory
    std::vector<float> residual_row(dim);
    for (int i = 0; i < n; ++i) {
        int cid = h_assign[i];
        const float* vec = h_data + (size_t)i * dim;
        const float* cent = h_centroids + (size_t)cid * dim;
        for (int d = 0; d < dim; ++d) {
            residual_row[d] = vec[d] - cent[d];
        }
        ofs.write(reinterpret_cast<const char*>(residual_row.data()), dim * sizeof(float));
    }

    // Write assignments
    ofs.write(reinterpret_cast<const char*>(h_assign), n * sizeof(int));

    ofs.close();
    std::printf("[Stats] Vector residuals exported to %s\n", filepath.c_str());
}

// ---------------------------------------------------------------------------
// 导出 meta.json
// ---------------------------------------------------------------------------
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
    const std::string& filepath)
{
    std::ofstream ofs(filepath);
    if (!ofs.is_open()) return;

    ofs << "{\n";
    ofs << "  \"dataset\": \"" << dataset << "\",\n";
    ofs << "  \"data_path\": \"" << data_path << "\",\n";
    ofs << "  \"n_vectors\": " << n_vectors << ",\n";
    ofs << "  \"n_clusters_requested\": " << n_clusters_requested << ",\n";
    ofs << "  \"n_clusters_actual\": " << actual_k << ",\n";
    ofs << "  \"kmeans_iters\": " << kmeans_iters << ",\n";
    ofs << "  \"dist_type\": \"" << (dist_type == L2_DISTANCE ? "l2" : "cosine") << "\",\n";
    ofs << "  \"kmeans_objective\": " << kmeans_objective << ",\n";
    ofs << "  \"elapsed_ms\": " << elapsed_ms << "\n";
    ofs << "}\n";
    ofs.close();
}
