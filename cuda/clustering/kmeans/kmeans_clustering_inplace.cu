// kmeans_clustering_inplace.cu
// KMeansClusteringInPlace: 原地重排实现，无额外 n*dim 内存分配
#include "clustering/clustering.cuh"
#include "clustering/kmeans/kmeans.cuh"
#include "clustering/kmeans/kmeans_progressive_prefix.cuh"
#include "clustering/kmeans/kmeans_fast_ivf.cuh"
#include "reorder/reorder.cuh"
#include "l2norm/l2norm.cuh"
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <random>
#include <algorithm>
#include <vector>

namespace {

void free_inplace_result_buffers(
    idx_t* reordered_indices,
    float* h_centroids,
    ClusterInfo* info
) {
    if (reordered_indices) std::free(reordered_indices);
    if (h_centroids) std::free(h_centroids);
    if (info) {
        if (info->offsets) std::free(info->offsets);
        if (info->counts) std::free(info->counts);
        info->offsets = nullptr;
        info->counts = nullptr;
        info->k = 0;
    }
}

/**
 * 随机采样数据用于训练
 * @param h_data 原始数据 [n, dim]
 * @param n 总样本数
 * @param dim 维度
 * @param n_train 训练样本数
 * @param seed 随机种子
 * @return 采样后的数据 [n_train, dim]，调用者需用 free 释放
 */
float* sample_training_data(
    const float* h_data,
    int n,
    int dim,
    int n_train,
    unsigned int seed
) {
    fprintf(stderr, "[sample_training_data] begin: n=%d dim=%d n_train=%d seed=%u\n",
            n, dim, n_train, seed);
    fflush(stderr);
    if (n_train >= n) {
        // 不需要采样，复制全量数据
        float* sampled = (float*)std::malloc((size_t)n * dim * sizeof(float));
        if (!sampled) return nullptr;
        std::memcpy(sampled, h_data, (size_t)n * dim * sizeof(float));
        fprintf(stderr, "[sample_training_data] copied full training data\n");
        fflush(stderr);
        return sampled;
    }

    // 分配采样数据内存
    float* sampled = (float*)std::malloc((size_t)n_train * dim * sizeof(float));
    if (!sampled) {
        fprintf(stderr, "[sample_training_data] malloc failed: bytes=%zu\n",
                (size_t)n_train * dim * sizeof(float));
        fflush(stderr);
        return nullptr;
    }

    // 不构造 n 长度的索引数组。100M 规模下 full shuffle 会额外消耗数百 MB
    // 且长时间没有进度输出；这里用确定性 stride + seed offset 做轻量采样。
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> offset_dist(0, std::max(0, n - 1));
    const int offset = offset_dist(rng);
    const int64_t stride = std::max<int64_t>(1, (int64_t)n / std::max(1, n_train));
    fprintf(stderr, "[sample_training_data] allocated: bytes=%zu offset=%d stride=%ld\n",
            (size_t)n_train * dim * sizeof(float), offset, (long)stride);
    fflush(stderr);

    // 复制采样的数据
    for (int i = 0; i < n_train; ++i) {
        int src_idx = (int)(((int64_t)offset + (int64_t)i * stride) % n);
        std::memcpy(
            sampled + (size_t)i * dim,
            h_data + (size_t)src_idx * dim,
            dim * sizeof(float)
        );
    }

    fprintf(stderr, "[sample_training_data] done\n");
    fflush(stderr);
    return sampled;
}

/**
 * 对全量数据进行分配（使用预训练的中心点）
 * @param cfg KMeans 配置
 * @param h_data 全量数据 [n, dim]
 * @param d_centroids 设备端中心点 [k, dim]
 * @param d_assign 输出：设备端分配结果 [n]
 * @param device_id GPU 设备 ID
 * @return 是否成功
 */


bool assign_all_data(
    const KMeansCase& cfg,
    const float* h_data,
    float* d_centroids,
    idx_t* d_assign,
    int device_id
) {
    const int n = cfg.n, dim = cfg.dim, k = cfg.k;
    fprintf(stderr, "[assign_all_data] begin: n=%d dim=%d k=%d\n", n, dim, k);
    fflush(stderr);

    // 创建 StreamEnv
    const int B = 1 << 15;
    const int Ktile = 4096;
    StreamEnv env;
    fprintf(stderr, "[assign_all_data] allocating StreamEnv B=%d Ktile=%d\n", B, Ktile);
    fflush(stderr);
    env.allocate(B, Ktile);

    // 创建 cuBLAS handle
    cublasHandle_t handle;
    cublasStatus_t status = cublasCreate(&handle);
    if (status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[assign_all_data] cublasCreate failed\n");
        return false;
    }
    cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH);
    fprintf(stderr, "[assign_all_data] cublas ready\n");
    fflush(stderr);

    // 计算 centroids 范数
    float* d_cnorm2 = nullptr;
    cudaError_t err = cudaMalloc(&d_cnorm2, sizeof(float) * (size_t)k);
    if (err != cudaSuccess) {
        fprintf(stderr, "[assign_all_data] cudaMalloc d_cnorm2 failed: %s\n", cudaGetErrorString(err));
        cublasDestroy(handle);
        env.free();
        return false;
    }
    // 分配数据缓冲区
    float* d_data_buf = nullptr;
    err = cudaMalloc(&d_data_buf, sizeof(float) * (size_t)B * dim);
    if (err != cudaSuccess) {
        fprintf(stderr, "[assign_all_data] cudaMalloc d_data_buf failed: %s\n", cudaGetErrorString(err));
        cudaFree(d_cnorm2);
        cublasDestroy(handle);
        env.free();
        return false;
    }

    perform_assignment_only(
        cfg,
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
        n,
        dim,
        k
    );

    // 清理
    cudaFree(d_data_buf);
    cudaFree(d_cnorm2);
    cublasDestroy(handle);
    env.free();

    fprintf(stderr, "[assign_all_data] done\n");
    fflush(stderr);
    return true;
}

} // namespace

void KMeansClusteringInPlace::fit(float* h_data, int n, int dim, const ClusteringConfig& cfg) {
    fprintf(stderr, "[KMeansClusteringInPlace::fit] begin: h_data=%p n=%d dim=%d k=%d iters=%d train_max_samples=%d ratio=%.3f\n",
            (void*)h_data, n, dim, cfg.n_clusters, cfg.max_iters, cfg.train_max_samples, cfg.train_sample_ratio);
    fflush(stderr);
    if (fitted_) {
        free_inplace_result_buffers(
            result_.reordered_indices,
            h_centroids_,
            &cluster_info_
        );
        result_ = ClusteringResult{};
        cluster_info_ = ClusterInfo{};
        h_centroids_ = nullptr;
        h_data_ = nullptr;
        fitted_ = false;
    }

    // 保存传入的数据指针，用于后续所有权转移
    h_data_ = h_data;

    const int k = cfg.n_clusters;
    const size_t centroid_size = (size_t)k * dim;

    idx_t* reordered_indices = (idx_t*)std::malloc((size_t)n * sizeof(idx_t));
    float* h_centroids = (float*)std::malloc(centroid_size * sizeof(float));
    if (!reordered_indices || !h_centroids) {
        fprintf(stderr, "[KMeansClusteringInPlace::fit] malloc failed: reordered_indices=%p h_centroids=%p\n",
                (void*)reordered_indices, (void*)h_centroids);
        fflush(stderr);
        free_inplace_result_buffers(reordered_indices, h_centroids, nullptr);
        throw std::bad_alloc();
    }
    fprintf(stderr, "[KMeansClusteringInPlace::fit] allocated reordered_indices=%p centroids=%p\n",
            (void*)reordered_indices, (void*)h_centroids);
    fflush(stderr);

    for (int i = 0; i < n; ++i) reordered_indices[i] = i;
    fprintf(stderr, "[KMeansClusteringInPlace::fit] initialized reordered_indices\n");
    fflush(stderr);

    // 计算训练样本数
    int n_train = n;
    bool use_sampling = false;
    float* h_train_data = h_data;

    if (cfg.train_sample_ratio < 1.0f || cfg.train_max_samples > 0) {
        int n_by_ratio = static_cast<int>(n * cfg.train_sample_ratio);
        if (cfg.train_max_samples > 0) {
            n_train = std::min({n_by_ratio, cfg.train_max_samples, n});
        } else {
            n_train = std::min(n_by_ratio, n);
        }

        if (n_train < n) {
            use_sampling = true;
            std::printf("[KMeansClusteringInPlace] Using sampling: n_train=%d (%.1f%% of n=%d)\n",
                        n_train, 100.0f * n_train / n, n);

            h_train_data = sample_training_data(h_data, n, dim, n_train, cfg.seed);
            if (!h_train_data) {
                free_inplace_result_buffers(reordered_indices, h_centroids, nullptr);
                throw std::runtime_error("sample_training_data failed");
            }
        }
    }

    KMeansCase kmeans_cfg;
    kmeans_cfg.n = n_train;  // 使用训练样本数
    kmeans_cfg.dim = dim;
    kmeans_cfg.k = k;
    kmeans_cfg.iters = cfg.max_iters;
    kmeans_cfg.minibatch_iters = cfg.max_iters * 4;
    kmeans_cfg.seed = cfg.seed;
    kmeans_cfg.dist = cfg.distance_mode;
    kmeans_cfg.precision = cfg.compute_precision;
    kmeans_cfg.use_flash_assign = kmeans_uses_flash_assign(cfg.assign_operator);

    const bool use_progressive_prefix =
        cfg.train_strategy == KMeansTrainStrategy::ProgressivePrefix;
    const bool use_fast_ivf =
        cfg.train_strategy == KMeansTrainStrategy::FastIVF;
    if (use_progressive_prefix) {
        initialize_progressive_prefix_centroids(h_data, n, dim, k, h_centroids);
        fprintf(stderr, "[KMeansClusteringInPlace::fit] progressive prefix init from first k vectors done\n");
    } else if (use_fast_ivf) {
        KMeansCase init_cfg = kmeans_cfg;
        init_cfg.n = std::min(n, cfg.fast_ivf_train_samples > 0 ? cfg.fast_ivf_train_samples : 50000000);
        init_centroids_by_sampling(init_cfg, h_data, h_centroids);
        fprintf(stderr, "[KMeansClusteringInPlace::fit] FastIVF init from training prefix done\n");
    } else {
        init_centroids_by_sampling(kmeans_cfg, h_train_data, h_centroids);
        fprintf(stderr, "[KMeansClusteringInPlace::fit] init_centroids_by_sampling done\n");
    }
    fflush(stderr);

    float* d_centroids = nullptr;
    cudaError_t err = cudaMalloc(&d_centroids, centroid_size * sizeof(float));
    if (err != cudaSuccess) {
        if (use_sampling && h_train_data) std::free(h_train_data);
        free_inplace_result_buffers(reordered_indices, h_centroids, nullptr);
        throw std::runtime_error("cudaMalloc centroids failed");
    }
    cudaMemcpy(d_centroids, h_centroids, centroid_size * sizeof(float), cudaMemcpyHostToDevice);
    fprintf(stderr, "[KMeansClusteringInPlace::fit] d_centroids ready\n");
    fflush(stderr);

    cluster_info_.offsets = nullptr;
    cluster_info_.counts = nullptr;
    cluster_info_.k = 0;

    bool ok = false;

    if (use_progressive_prefix) {
        ok = run_progressive_prefix_kmeans_inplace(
            cfg,
            kmeans_cfg,
            h_data,
            n,
            dim,
            k,
            d_centroids,
            reordered_indices,
            &cluster_info_);
        if (!ok) {
            cudaFree(d_centroids);
            free_inplace_result_buffers(reordered_indices, h_centroids, &cluster_info_);
            throw std::runtime_error("run_progressive_prefix_kmeans_inplace failed");
        }
    } else if (use_fast_ivf) {
        ok = run_fast_ivf_kmeans_inplace(
            cfg,
            kmeans_cfg,
            h_data,
            n,
            dim,
            k,
            d_centroids,
            reordered_indices,
            &cluster_info_);
        if (!ok) {
            cudaFree(d_centroids);
            free_inplace_result_buffers(reordered_indices, h_centroids, &cluster_info_);
            throw std::runtime_error("run_fast_ivf_kmeans_inplace failed");
        }
    } else if (use_sampling) {
        // 采样训练流程：
        // 1. 用采样的数据训练得到中心点
        // 2. 用中心点对全量数据进行分配
        // 3. 原地重排全量数据

        // Step 1: 用采样的数据训练
        idx_t* d_assign_train = nullptr;
        std::vector<idx_t> h_assign_train(n_train);
        ok = ivf_kmeans_clustering(
            kmeans_cfg,
            h_train_data,
            d_centroids,
            h_assign_train.data(),
            nullptr,
            cfg.use_minibatch,
            cfg.device_id,
            cfg.h_objective,
            &d_assign_train
        );
        fprintf(stderr, "[KMeansClusteringInPlace::fit] sampled kmeans training returned ok=%d\n", ok ? 1 : 0);
        fflush(stderr);

        if (d_assign_train) cudaFree(d_assign_train);
        std::free(h_train_data);  // 释放采样数据

        if (!ok) {
            cudaFree(d_centroids);
            free_inplace_result_buffers(reordered_indices, h_centroids, &cluster_info_);
            throw std::runtime_error("ivf_kmeans_clustering (sampling) failed");
        }

        // Step 2: 用训练好的中心点对全量数据进行分配
        idx_t* d_assign = nullptr;
        err = cudaMalloc(&d_assign, sizeof(idx_t) * (size_t)n);
        if (err != cudaSuccess) {
            cudaFree(d_centroids);
            free_inplace_result_buffers(reordered_indices, h_centroids, &cluster_info_);
            throw std::runtime_error(std::string("cudaMalloc d_assign failed: ") + cudaGetErrorString(err));
        }
        fprintf(stderr, "[KMeansClusteringInPlace::fit] d_assign allocated for full assignment\n");
        fflush(stderr);

        kmeans_cfg.n = n;  // 恢复为全量数据
        ok = assign_all_data(kmeans_cfg, h_data, d_centroids, d_assign, cfg.device_id);
        fprintf(stderr, "[KMeansClusteringInPlace::fit] assign_all_data returned ok=%d\n", ok ? 1 : 0);
        fflush(stderr);

        if (!ok) {
            cudaFree(d_assign);
            cudaFree(d_centroids);
            free_inplace_result_buffers(reordered_indices, h_centroids, &cluster_info_);
            throw std::runtime_error("assign_all_data failed");
        }

        // Step 3: 构建 ClusterInfo
        gpu_build_cluster_info(n, k, d_assign, &cluster_info_, cfg.device_id, 0);
        cudaDeviceSynchronize();
        fprintf(stderr, "[KMeansClusteringInPlace::fit] cluster_info built: k=%d\n", cluster_info_.k);
        fflush(stderr);
        if (cfg.cluster_only) {
            cudaFree(d_assign);
            fprintf(stderr, "[KMeansClusteringInPlace::fit] cluster-only mode: skip assignment D2H and reorder\n");
            fflush(stderr);
        } else {

        // Step 4: 拷贝分配结果到 CPU 并原地重排
        std::vector<idx_t> h_assign(n);
        fprintf(stderr, "[KMeansClusteringInPlace::fit] h_assign allocated, copying assignments\n");
        fflush(stderr);
        err = cudaMemcpy(h_assign.data(), d_assign, sizeof(idx_t) * (size_t)n, cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) {
            cudaFree(d_assign);
            cudaFree(d_centroids);
            free_inplace_result_buffers(reordered_indices, h_centroids, &cluster_info_);
            throw std::runtime_error(std::string("cudaMemcpy d_assign failed: ") + cudaGetErrorString(err));
        }
        cudaFree(d_assign);

        // 备份 h_assign，因为 cpu_cluster_reorder_vectors_inplace 会修改它
        std::vector<idx_t> h_assign_backup = h_assign;
        fprintf(stderr, "[KMeansClusteringInPlace::fit] assignments copied; starting CPU reorder\n");
        fflush(stderr);

        cpu_cluster_reorder_vectors_inplace(h_data, h_assign.data(), n, dim, k);
        fprintf(stderr, "[KMeansClusteringInPlace::fit] vector reorder done; starting index reorder\n");
        fflush(stderr);
        cpu_cluster_reorder_indices_inplace(reordered_indices, h_assign_backup.data(), n, k);
        fprintf(stderr, "[KMeansClusteringInPlace::fit] index reorder done\n");
        fflush(stderr);
        }

    } else {
        // 全量训练流程（原有逻辑）
        fprintf(stderr, "[KMeansClusteringInPlace::fit] entering full ivf_kmeans_inplace\n");
        fflush(stderr);
        ok = ivf_kmeans_inplace(
            kmeans_cfg,
            h_data,
            d_centroids,
            &cluster_info_,
            cfg.use_minibatch,
            cfg.device_id,
            cfg.batch_size,
            cfg.h_objective,
            reordered_indices
        );
        fprintf(stderr, "[KMeansClusteringInPlace::fit] full ivf_kmeans_inplace returned ok=%d\n", ok ? 1 : 0);
        fflush(stderr);

        if (!ok) {
            cudaFree(d_centroids);
            free_inplace_result_buffers(reordered_indices, h_centroids, &cluster_info_);
            throw std::runtime_error("ivf_kmeans_inplace failed");
        }
    }

    cudaMemcpy(h_centroids, d_centroids, centroid_size * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_centroids);
    fprintf(stderr, "[KMeansClusteringInPlace::fit] copied centroids back and finishing\n");
    fflush(stderr);

    h_centroids_ = h_centroids;

    result_.centroids = h_centroids_;
    result_.assignments = nullptr;
    result_.cluster_sizes = cluster_info_.counts;
    result_.reordered_data = cfg.cluster_only ? nullptr : h_data;
    result_.reordered_indices = reordered_indices;
    result_.cluster_info = &cluster_info_;
    result_.n_vectors = n;
    result_.dim = dim;
    result_.reordered_data_owned = false;
    fitted_ = true;
    fprintf(stderr, "[KMeansClusteringInPlace::fit] done\n");
    fflush(stderr);
}

ClusteringResult KMeansClusteringInPlace::get_result() {
    return result_;
}

float* KMeansClusteringInPlace::release_reordered_data() {
    if (!result_.reordered_data) {
        return nullptr;
    }
    float* ptr = h_data_;
    h_data_ = nullptr;
    return ptr;
}

KMeansClusteringInPlace::~KMeansClusteringInPlace() {
    if (!fitted_) return;
    free_inplace_result_buffers(
        result_.reordered_indices,
        h_centroids_,
        &cluster_info_
    );
}
