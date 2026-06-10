#include "clustering/kmeans/kmeans_fast_ivf.cuh"

#include "clustering/kmeans/kmeans_final_assign.cuh"
#include "clustering/kmeans/kmeans_multigpu_train.cuh"
#include "reorder/reorder.cuh"
#include "utils/check_cuda_error.cuh"
#include "utils/utils.cuh"

#include <cuvs/neighbors/cagra.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <rmm/cuda_stream_view.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

__global__ void kernel_u32_to_idx_t(const uint32_t* in, idx_t* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = static_cast<idx_t>(in[i]);
}

bool assign_all_data_cagra(
    const KMeansCase& cfg,
    const float* h_data,
    const float* d_centroids,
    idx_t* d_assign,
    int device_id) {
    const int n = cfg.n;
    const int dim = cfg.dim;
    const int k = cfg.k;
    fprintf(stderr, "[fast_ivf] CAGRA full assign begin: n=%d dim=%d k=%d\n", n, dim, k);
    fflush(stderr);

    cudaSetDevice(device_id);
    CHECK_CUDA_ERRORS;

    cudaStream_t stream = 0;
    raft::resources res;
    raft::resource::set_cuda_stream(res, rmm::cuda_stream_view(stream));

    auto centroid_view = raft::make_device_matrix_view<const float, int64_t, raft::row_major>(
        d_centroids, static_cast<int64_t>(k), static_cast<int64_t>(dim));
    cuvs::neighbors::cagra::index_params index_params;
    index_params.metric = cuvs::distance::DistanceType::L2Expanded;
    auto index = cuvs::neighbors::cagra::build(res, index_params, centroid_view);

    cuvs::neighbors::cagra::search_params search_params;
    search_params.itopk_size = 64;

    const int B = 1 << 15;
    float* d_query = nullptr;
    uint32_t* d_neighbors = nullptr;
    float* d_distances = nullptr;
    cudaError_t err = cudaMalloc(&d_query, sizeof(float) * static_cast<size_t>(B) * dim);
    if (err == cudaSuccess) err = cudaMalloc(&d_neighbors, sizeof(uint32_t) * static_cast<size_t>(B));
    if (err == cudaSuccess) err = cudaMalloc(&d_distances, sizeof(float) * static_cast<size_t>(B));
    if (err != cudaSuccess) {
        if (d_query) cudaFree(d_query);
        if (d_neighbors) cudaFree(d_neighbors);
        if (d_distances) cudaFree(d_distances);
        return false;
    }

    for (int base = 0; base < n; base += B) {
        const int curB = std::min(B, n - base);
        CUDA_CHECK(cudaMemcpy(
            d_query,
            h_data + static_cast<size_t>(base) * dim,
            sizeof(float) * static_cast<size_t>(curB) * dim,
            cudaMemcpyHostToDevice));
        auto query_view = raft::make_device_matrix_view<const float, int64_t, raft::row_major>(
            d_query, static_cast<int64_t>(curB), static_cast<int64_t>(dim));
        auto neigh_view = raft::make_device_matrix_view<uint32_t, int64_t, raft::row_major>(
            d_neighbors, static_cast<int64_t>(curB), int64_t{1});
        auto dist_view = raft::make_device_matrix_view<float, int64_t, raft::row_major>(
            d_distances, static_cast<int64_t>(curB), int64_t{1});
        cuvs::neighbors::cagra::search(res, search_params, index, query_view, neigh_view, dist_view);
        int threads = 256;
        int blocks = (curB + threads - 1) / threads;
        kernel_u32_to_idx_t<<<blocks, threads>>>(d_neighbors, d_assign + base, curB);
        CUDA_LAUNCH_CHECK("kernel_u32_to_idx_t");
    }
    raft::resource::sync_stream(res);

    cudaFree(d_query);
    cudaFree(d_neighbors);
    cudaFree(d_distances);
    fprintf(stderr, "[fast_ivf] CAGRA full assign done\n");
    fflush(stderr);
    return true;
}

bool assign_full_dataset(
    const ClusteringConfig& cfg,
    const KMeansCase& full_assign_cfg,
    float* h_data,
    float* d_centroids,
    idx_t* d_assign) {
    if (cfg.final_assign_strategy == KMeansFinalAssignStrategy::Cagra) {
        return assign_all_data_cagra(full_assign_cfg, h_data, d_centroids, d_assign, cfg.device_id);
    }
    KMeansFinalAssignConfig assign_cfg;
    assign_cfg.strategy = cfg.final_assign_strategy;
    assign_cfg.device_id = cfg.device_id;
    return kmeans_assign_full_dataset(assign_cfg, full_assign_cfg, h_data, d_centroids, d_assign);
}

}  // namespace

bool run_fast_ivf_kmeans_inplace(
    const ClusteringConfig& cfg,
    const KMeansCase& base_kmeans_cfg,
    float* h_data,
    int n,
    int dim,
    int k,
    float* d_centroids,
    idx_t* reordered_indices,
    ClusterInfo* cluster_info) {
    if (!h_data || !d_centroids || !reordered_indices || !cluster_info || n <= 0 || dim <= 0 || k <= 0) {
        return false;
    }

    const int default_train_n = 50000000;
    const int n_train = std::min(
        n,
        cfg.fast_ivf_train_samples > 0 ? cfg.fast_ivf_train_samples : default_train_n);
    if (n_train < k) {
        fprintf(stderr, "[fast_ivf] train sample count %d is smaller than k=%d\n", n_train, k);
        return false;
    }

    fprintf(stderr,
            "[fast_ivf] train prefix n=%d iters=%d final_assign=%s\n",
            n_train,
            cfg.max_iters,
            kmeans_final_assign_strategy_tag(cfg.final_assign_strategy));
    fflush(stderr);

    KMeansCase train_cfg = base_kmeans_cfg;
    train_cfg.n = n_train;
    train_cfg.iters = cfg.max_iters;
    train_cfg.minibatch_iters = cfg.max_iters * 4;

    KMeansFinalAssignConfig train_assign_cfg;
    train_assign_cfg.strategy = KMeansFinalAssignStrategy::Exact;
    train_assign_cfg.device_id = cfg.device_id;
    bool ok = kmeans_train_centroids_multigpu(
        train_assign_cfg,
        train_cfg,
        h_data,
        d_centroids,
        cfg.h_objective);
    if (!ok) return false;

    cudaSetDevice(cfg.device_id);
    CHECK_CUDA_ERRORS;
    idx_t* d_assign = nullptr;
    cudaError_t err = cudaMalloc(&d_assign, sizeof(idx_t) * static_cast<size_t>(n));
    if (err != cudaSuccess) return false;

    KMeansCase full_assign_cfg = base_kmeans_cfg;
    full_assign_cfg.n = n;
    ok = assign_full_dataset(cfg, full_assign_cfg, h_data, d_centroids, d_assign);
    if (!ok) {
        cudaFree(d_assign);
        return false;
    }

    fprintf(stderr, "[kmeans_inplace] build cluster_info begin\n");
    fflush(stderr);
    gpu_build_cluster_info(n, k, d_assign, cluster_info, cfg.device_id, 0);
    cudaDeviceSynchronize();
    CHECK_CUDA_ERRORS;
    if (cfg.cluster_only) {
        cudaFree(d_assign);
        fprintf(stderr, "[kmeans_inplace] cluster-only mode: skip assignment D2H and reorder\n");
        fflush(stderr);
        return true;
    }

    fprintf(stderr, "[kmeans_inplace] build cluster_info done; allocating host assign bytes=%zu\n",
            sizeof(idx_t) * static_cast<size_t>(n));
    fflush(stderr);

    std::vector<idx_t> h_assign(n);
    fprintf(stderr, "[kmeans_inplace] copy final assign D2H begin\n");
    fflush(stderr);
    err = cudaMemcpy(h_assign.data(), d_assign, sizeof(idx_t) * static_cast<size_t>(n), cudaMemcpyDeviceToHost);
    cudaFree(d_assign);
    fprintf(stderr, "[kmeans_inplace] copy final assign D2H done err=%s; d_assign freed\n",
            cudaGetErrorString(err));
    fflush(stderr);
    if (err != cudaSuccess) return false;

    fprintf(stderr, "[kmeans_inplace] backup assign begin bytes=%zu\n",
            sizeof(idx_t) * static_cast<size_t>(n));
    fflush(stderr);
    std::vector<idx_t> h_assign_backup = h_assign;
    fprintf(stderr, "[kmeans_inplace] vector reorder begin n=%d dim=%d k=%d\n", n, dim, k);
    fflush(stderr);
    cpu_cluster_reorder_vectors_inplace(h_data, h_assign.data(), n, dim, k);
    fprintf(stderr, "[kmeans_inplace] vector reorder done; index reorder begin\n");
    fflush(stderr);
    cpu_cluster_reorder_indices_inplace(reordered_indices, h_assign_backup.data(), n, k);
    fprintf(stderr, "[kmeans_inplace] index reorder done\n");
    fflush(stderr);
    return true;
}
