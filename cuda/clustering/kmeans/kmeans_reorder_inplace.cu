// kmeans_reorder_inplace.cu
// In-place 版本的 K-means reorder 实现
#include "kmeans.cuh"
#include "reorder/reorder.cuh"
#include "utils/utils.cuh"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// ============================================================
// IVF K-means: In-place version (O(1) extra space for reordering)
// ============================================================

bool ivf_kmeans_inplace(
    const KMeansCase& cfg,
    float* h_data,                 // [n, dim] CPU in/out (in-place reorder)
    float* d_centroids,            // [k, dim] GPU (in/out)
    ClusterInfo* h_cluster_info,   // optional output
    bool use_minibatch,            // true for minibatch, false for Lloyd
    int device_id,
    int batch_size,
    float* h_objective,            // optional output
    idx_t* h_indices                 // [n] CPU 索引数组（可选，in-place reorder）
) {
    const int n = cfg.n, dim = cfg.dim, k = cfg.k;

    // 参数验证
    if (!h_data || !d_centroids || n <= 0 || dim <= 0 || k <= 0) {
        fprintf(stderr, "[ivf_kmeans_inplace] ERROR: Invalid parameters\n");
        return false;
    }

    // Step 1: 聚类，保留 d_assign 在 GPU 上
    idx_t* d_assign = nullptr;
    fprintf(stderr, "[ivf_kmeans_inplace] allocating host assignments: n=%d bytes=%zu\n",
            n, sizeof(idx_t) * (size_t)n);
    fflush(stderr);
    std::vector<idx_t> h_assign(n);
    fprintf(stderr, "[ivf_kmeans_inplace] host assignments allocated; entering ivf_kmeans_clustering\n");
    fflush(stderr);
    bool ok = ivf_kmeans_clustering(
        cfg,
        h_data,
        d_centroids,
        h_assign.data(),
        nullptr,
        use_minibatch,
        device_id,
        h_objective,
        &d_assign
    );
    fprintf(stderr, "[ivf_kmeans_inplace] ivf_kmeans_clustering returned ok=%d d_assign=%p\n",
            ok ? 1 : 0, (void*)d_assign);
    fflush(stderr);
    if (!ok) {
        if (d_assign) cudaFree(d_assign);
        return false;
    }

    // Step 2: 如果需要 ClusterInfo，直接用 GPU 上的 d_assign 构建（不生成 perm）
    if (h_cluster_info) {
        fprintf(stderr, "[ivf_kmeans_inplace] building cluster info on GPU\n");
        fflush(stderr);
        gpu_build_cluster_info(n, k, d_assign, h_cluster_info, device_id, 0);
        cudaDeviceSynchronize();
        CHECK_CUDA_ERRORS;
        fprintf(stderr, "[ivf_kmeans_inplace] cluster info built\n");
        fflush(stderr);
    }

    // Step 3: 基于 Cluster 的原地重排（American Flag）
    // 备份 h_assign，因为 cpu_cluster_reorder_vectors_inplace 会修改它
    fprintf(stderr, "[ivf_kmeans_inplace] copying host assignment backup\n");
    fflush(stderr);
    std::vector<idx_t> h_assign_backup = h_assign;
    fprintf(stderr, "[ivf_kmeans_inplace] starting CPU vector reorder\n");
    fflush(stderr);
    cpu_cluster_reorder_vectors_inplace(h_data, h_assign.data(), n, dim, k);
    fprintf(stderr, "[ivf_kmeans_inplace] CPU vector reorder done\n");
    fflush(stderr);

    // Step 4: 索引的原地重排（如果提供）
    if (h_indices) {
        fprintf(stderr, "[ivf_kmeans_inplace] starting CPU index reorder\n");
        fflush(stderr);
        cpu_cluster_reorder_indices_inplace(h_indices, h_assign_backup.data(), n, k);
        fprintf(stderr, "[ivf_kmeans_inplace] CPU index reorder done\n");
        fflush(stderr);
    }

    // 释放 d_assign
    if (d_assign) cudaFree(d_assign);

    return true;
}
