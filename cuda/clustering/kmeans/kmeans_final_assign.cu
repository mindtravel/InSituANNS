#include "clustering/kmeans/kmeans_final_assign.cuh"

#include "clustering/kmeans/kmeans_multigpu_assign.cuh"
#include "l2norm/l2norm.cuh"
#include "utils/check_cuda_error.cuh"

#include <algorithm>
#include <cstdio>

namespace {

bool kmeans_assign_full_dataset_single_gpu(
    const KMeansFinalAssignConfig& cfg,
    const KMeansCase& kmeans_cfg,
    const float* h_data,
    const float* d_centroids,
    idx_t* d_assign) {
    cudaSetDevice(cfg.device_id);
    CHECK_CUDA_ERRORS;

    const int B = cfg.batch_size > 0 ? cfg.batch_size : (1 << 15);
    const int Ktile = cfg.centroid_tile > 0 ? cfg.centroid_tile : 4096;

    StreamEnv env;
    env.allocate(B, Ktile);

    cublasHandle_t handle = nullptr;
    cublasStatus_t status = cublasCreate(&handle);
    if (status != CUBLAS_STATUS_SUCCESS) {
        env.free();
        return false;
    }
    cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH);

    float* d_cnorm2 = nullptr;
    float* d_data_buf = nullptr;
    cudaError_t err = cudaMalloc(&d_cnorm2, sizeof(float) * static_cast<size_t>(kmeans_cfg.k));
    if (err == cudaSuccess) {
        err = cudaMalloc(&d_data_buf, sizeof(float) * static_cast<size_t>(B) * kmeans_cfg.dim);
    }
    if (err != cudaSuccess) {
        if (d_cnorm2) cudaFree(d_cnorm2);
        cublasDestroy(handle);
        env.free();
        return false;
    }

    perform_assignment_only(
        kmeans_cfg,
        h_data,
        d_assign,
        d_centroids,
        d_cnorm2,
        env,
        d_data_buf,
        0,
        handle,
        B,
        Ktile,
        kmeans_cfg.n,
        kmeans_cfg.dim,
        kmeans_cfg.k);

    cudaFree(d_data_buf);
    cudaFree(d_cnorm2);
    cublasDestroy(handle);
    env.free();
    return true;
}

int visible_gpu_count() {
    int n_gpus = 0;
    cudaError_t err = cudaGetDeviceCount(&n_gpus);
    if (err != cudaSuccess) return 0;
    return n_gpus;
}

}  // namespace

bool kmeans_assign_full_dataset(
    const KMeansFinalAssignConfig& cfg,
    const KMeansCase& kmeans_cfg,
    const float* h_data,
    const float* d_centroids,
    idx_t* d_assign) {
    if (!h_data || !d_centroids || !d_assign || kmeans_cfg.n <= 0 ||
        kmeans_cfg.dim <= 0 || kmeans_cfg.k <= 0) {
        return false;
    }
    if (cfg.strategy != KMeansFinalAssignStrategy::Exact) {
        std::fprintf(stderr,
                     "[kmeans_final_assign] only exact final assign is supported by the shared path\n");
        return false;
    }

    const int n_gpus = visible_gpu_count();
    if (n_gpus > 1 && cfg.max_gpus != 1) {
        return kmeans_assign_full_dataset_multigpu(cfg, kmeans_cfg, h_data, d_centroids, d_assign);
    }

    std::fprintf(stderr,
                 "[kmeans_final_assign] single GPU exact assign: n=%d dim=%d k=%d\n",
                 kmeans_cfg.n, kmeans_cfg.dim, kmeans_cfg.k);
    std::fflush(stderr);
    return kmeans_assign_full_dataset_single_gpu(cfg, kmeans_cfg, h_data, d_centroids, d_assign);
}
