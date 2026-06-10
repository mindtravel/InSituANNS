#include "search/kernels/coarse/topk/coarse_probe_counts.cuh"

#include "l2norm/l2norm.cuh"
#include "search/kernels/coarse/topk/coarse_tiling_topk.cuh"
#include "search/kernels/coarse/fusion/fusion_dist_topk.cuh"
#include "utils/check_cuda_error.cuh"
#include "utils/cuda_fill.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <stdexcept>
#include <thread>

namespace insituann {
namespace coarse {

std::vector<long long> coarse_l2_probe_counts(
    const float* h_queries,
    int n_query,
    int dim,
    const float* h_centroids,
    int n_clusters,
    int n_probes,
    const CoarseProbeCountConfig& cfg) {
    if (!h_queries || !h_centroids || n_query <= 0 || dim <= 0 || n_clusters <= 0 || n_probes <= 0) {
        throw std::runtime_error("coarse_l2_probe_counts: invalid arguments");
    }
    n_probes = std::min(n_probes, n_clusters);
    const int query_batch = std::max(1, cfg.query_batch);
    const int cluster_tile = std::max(1, std::min(cfg.cluster_tile, n_clusters));
    const int tile_topk_cap = std::min(n_probes, cluster_tile);

    CUDA_CHECK(cudaSetDevice(cfg.device_id));
    cudaStream_t stream = 0;

    cublasHandle_t handle = nullptr;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("coarse_l2_probe_counts: cublasCreate failed");
    }
    cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH);

    float* d_centroids = nullptr;
    float* d_centroid_norm = nullptr;
    float* d_query = nullptr;
    float* d_query_norm = nullptr;
    float* d_inner = nullptr;
    float* d_top_dist = nullptr;
    idx_t* d_top_idx = nullptr;
    float* d_tile_dist = nullptr;
    idx_t* d_tile_idx = nullptr;

    try {
        CUDA_CHECK(cudaMalloc(&d_centroids, sizeof(float) * (size_t)n_clusters * dim));
        CUDA_CHECK(cudaMalloc(&d_centroid_norm, sizeof(float) * (size_t)n_clusters));
        CUDA_CHECK(cudaMalloc(&d_query, sizeof(float) * (size_t)query_batch * dim));
        CUDA_CHECK(cudaMalloc(&d_query_norm, sizeof(float) * (size_t)query_batch));
        CUDA_CHECK(cudaMalloc(&d_inner, sizeof(float) * (size_t)query_batch * cluster_tile));
        CUDA_CHECK(cudaMalloc(&d_top_dist, sizeof(float) * (size_t)query_batch * n_probes));
        CUDA_CHECK(cudaMalloc(&d_top_idx, sizeof(idx_t) * (size_t)query_batch * n_probes));
        CUDA_CHECK(cudaMalloc(&d_tile_dist, sizeof(float) * (size_t)query_batch * tile_topk_cap));
        CUDA_CHECK(cudaMalloc(&d_tile_idx, sizeof(idx_t) * (size_t)query_batch * tile_topk_cap));

        CUDA_CHECK(cudaMemcpy(
            d_centroids,
            h_centroids,
            sizeof(float) * (size_t)n_clusters * dim,
            cudaMemcpyHostToDevice));
        compute_l2_norm_gpu(d_centroids, d_centroid_norm, n_clusters, dim, L2NORM_AUTO, stream);
        CUDA_SYNC_CHECK(stream, "coarse_l2_probe_counts centroid norms");

        std::vector<long long> access_counts((size_t)n_clusters, 0);
        std::vector<idx_t> h_top_idx((size_t)query_batch * n_probes);
        const float alpha = 1.0f;
        const float beta = 0.0f;

        const bool full_cluster_tile = (cluster_tile >= n_clusters);
        const int stat_threads = std::max(1u, std::thread::hardware_concurrency());
        std::vector<std::vector<long long>> thread_counts(
            (size_t)stat_threads, std::vector<long long>((size_t)n_clusters, 0));

        for (int q0 = 0; q0 < n_query; q0 += query_batch) {
            const int cur_q = std::min(query_batch, n_query - q0);
            CUDA_CHECK(cudaMemcpy(
                d_query,
                h_queries + (size_t)q0 * dim,
                sizeof(float) * (size_t)cur_q * dim,
                cudaMemcpyHostToDevice));
            compute_l2_norm_gpu(d_query, d_query_norm, cur_q, dim, L2NORM_AUTO, stream);
            CUDA_SYNC_CHECK(stream, "coarse_l2_probe_counts query norms");

            if (full_cluster_tile) {
                fill_kernel<<<(cur_q * n_probes + 255) / 256, 256, 0, stream>>>(
                    d_tile_dist, FLT_MAX, cur_q * n_probes);
                insituann::cuda_utils::launch_fill_value(d_tile_idx, (idx_t)-1, cur_q * n_probes, stream);
                CUDA_LAUNCH_CHECK("coarse_l2_probe_counts fill full top buffers");

                const cublasStatus_t st = cublasSgemm(
                    handle,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n_clusters,
                    cur_q,
                    dim,
                    &alpha,
                    d_centroids,
                    dim,
                    d_query,
                    dim,
                    &beta,
                    d_inner,
                    n_clusters);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    throw std::runtime_error("coarse_l2_probe_counts: cublasSgemm failed");
                }
                CUDA_SYNC_CHECK(stream, "coarse_l2_probe_counts full GEMM");

                const cudaError_t topk_err =
                    insituann::fusion_dist_topk_warpsort::fusion_l2_topk_warpsort<float, idx_t>(
                        d_query_norm,
                        d_centroid_norm,
                        d_inner,
                        cur_q,
                        n_clusters,
                        n_probes,
                        d_tile_dist,
                        d_tile_idx,
                        true,
                        stream,
                        nullptr);
                CUDA_CHECK(topk_err);

                CUDA_CHECK(cudaMemcpy(
                    h_top_idx.data(),
                    d_tile_idx,
                    sizeof(idx_t) * (size_t)cur_q * n_probes,
                    cudaMemcpyDeviceToHost));
            } else {
                fill_kernel<<<(cur_q * n_probes + 255) / 256, 256, 0, stream>>>(
                    d_top_dist, FLT_MAX, cur_q * n_probes);
                insituann::cuda_utils::launch_fill_value(d_top_idx, (idx_t)-1, cur_q * n_probes, stream);
                CUDA_LAUNCH_CHECK("coarse_l2_probe_counts fill top buffers");

                for (int c0 = 0; c0 < n_clusters; c0 += cluster_tile) {
                    const int tile_len = std::min(cluster_tile, n_clusters - c0);
                    const int tile_k = std::min(n_probes, tile_len);
                    fill_kernel<<<(cur_q * tile_k + 255) / 256, 256, 0, stream>>>(
                        d_tile_dist, FLT_MAX, cur_q * tile_k);
                    insituann::cuda_utils::launch_fill_value(d_tile_idx, (idx_t)-1, cur_q * tile_k, stream);
                    CUDA_LAUNCH_CHECK("coarse_l2_probe_counts fill tile buffers");

                    const cublasStatus_t st = cublasSgemm(
                        handle,
                        CUBLAS_OP_T,
                        CUBLAS_OP_N,
                        tile_len,
                        cur_q,
                        dim,
                        &alpha,
                        d_centroids + (size_t)c0 * dim,
                        dim,
                        d_query,
                        dim,
                        &beta,
                        d_inner,
                        tile_len);
                    if (st != CUBLAS_STATUS_SUCCESS) {
                        throw std::runtime_error("coarse_l2_probe_counts: cublasSgemm failed");
                    }
                    CUDA_SYNC_CHECK(stream, "coarse_l2_probe_counts GEMM");

                    const cudaError_t topk_err =
                        insituann::fusion_dist_topk_warpsort::fusion_l2_topk_warpsort<float, idx_t>(
                            d_query_norm,
                            d_centroid_norm + c0,
                            d_inner,
                            cur_q,
                            tile_len,
                            tile_k,
                            d_tile_dist,
                            d_tile_idx,
                            true,
                            stream,
                            nullptr);
                    CUDA_CHECK(topk_err);
                    insituann::coarse::add_cluster_tile_offset(d_tile_idx, cur_q, tile_k, c0, stream);
                    insituann::coarse::merge_tile_topk(
                        d_top_dist,
                        d_top_idx,
                        d_tile_dist,
                        d_tile_idx,
                        cur_q,
                        n_probes,
                        tile_k,
                        stream);
                }

                CUDA_CHECK(cudaMemcpy(
                    h_top_idx.data(),
                    d_top_idx,
                    sizeof(idx_t) * (size_t)cur_q * n_probes,
                    cudaMemcpyDeviceToHost));
            }

            std::vector<std::thread> workers;
            workers.reserve((size_t)stat_threads);
            for (int tid = 0; tid < stat_threads; ++tid) {
                const int q_begin = (cur_q * tid) / stat_threads;
                const int q_end = (cur_q * (tid + 1)) / stat_threads;
                if (q_begin >= q_end) continue;
                workers.emplace_back([&, tid, q_begin, q_end]() {
                    auto& local_counts = thread_counts[(size_t)tid];
                    for (int q = q_begin; q < q_end; ++q) {
                        for (int p = 0; p < n_probes; ++p) {
                            const idx_t cid = h_top_idx[(size_t)q * n_probes + p];
                            if (cid >= 0 && cid < n_clusters) {
                                local_counts[(size_t)cid]++;
                            }
                        }
                    }
                });
            }
            for (auto& worker : workers) {
                worker.join();
            }
        }

        for (const auto& local_counts : thread_counts) {
            for (int cid = 0; cid < n_clusters; ++cid) {
                access_counts[(size_t)cid] += local_counts[(size_t)cid];
            }
        }

        cudaFree(d_centroids);
        cudaFree(d_centroid_norm);
        cudaFree(d_query);
        cudaFree(d_query_norm);
        cudaFree(d_inner);
        cudaFree(d_top_dist);
        cudaFree(d_top_idx);
        cudaFree(d_tile_dist);
        cudaFree(d_tile_idx);
        cublasDestroy(handle);
        return access_counts;
    } catch (...) {
        if (d_centroids) cudaFree(d_centroids);
        if (d_centroid_norm) cudaFree(d_centroid_norm);
        if (d_query) cudaFree(d_query);
        if (d_query_norm) cudaFree(d_query_norm);
        if (d_inner) cudaFree(d_inner);
        if (d_top_dist) cudaFree(d_top_dist);
        if (d_top_idx) cudaFree(d_top_idx);
        if (d_tile_dist) cudaFree(d_tile_dist);
        if (d_tile_idx) cudaFree(d_tile_idx);
        cublasDestroy(handle);
        throw;
    }
}

}  // namespace coarse
}  // namespace insituann
