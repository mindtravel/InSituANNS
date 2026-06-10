/**
 * KMeans 残差统计测试
 *
 * 支持数据集: SIFT, DEEP, TEXT
 * 支持规模: 1M, 10M, 100M
 *
 * 运行: ./test_kmeans_stats <dataset> <size> [n_clusters] [kmeans_iters]
 *   dataset: sift | deep | text
 *   size: 1m | 10m | 100m
 *
 * 示例:
 *   ./test_kmeans_stats sift 1m
 *   ./test_kmeans_stats deep 10m 1024 10
 *   ./test_kmeans_stats text 100m 10240 5
 */

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>
#include <string>
#include <memory>

#include "cuda/utils/pch.h"
#include "cuda/dataset/dataset.cuh"
#include "cuda/dataset/sift/sift_dataset.h"
#include "cuda/dataset/deep/deep_dataset.h"
#include "cuda/dataset/text/text_dataset.h"
#include "cuda/clustering/kmeans/kmeans_stats.cuh"
#include "common/test_utils.cuh"

using namespace insituann;
using namespace insituann::dataset;

// ============================================================
// 数据集配置
// ============================================================
struct DatasetConfig {
    std::string name;           // "sift", "deep", "text"
    std::string size_str;       // "1M", "10M", "100M"
    size_t n_vectors;
    int dim;
    std::string data_root;
    std::string base_filename;
    std::string dataset_name;   // 用于缓存key
};

static DatasetConfig get_dataset_config(const std::string& dataset, const std::string& size) {
    DatasetConfig cfg;
    cfg.name = dataset;

    // 统一 size_str 格式
    std::string size_upper = size;
    for (char& c : size_upper) c = std::toupper(c);
    if (size_upper == "1M" || size_upper == "1") size_upper = "1M";
    else if (size_upper == "10M" || size_upper == "10") size_upper = "10M";
    else if (size_upper == "100M" || size_upper == "100") size_upper = "100M";
    cfg.size_str = size_upper;

    if (dataset == "sift") {
        cfg.dim = 128;
        cfg.data_root = "/data/raw_dataset/sift1b";
        cfg.base_filename = "bigann_base.bvecs";
        cfg.dataset_name = "SIFT" + size_upper + "-128-euclidean";
    } else if (dataset == "deep") {
        cfg.dim = 96;
        cfg.data_root = "/data/raw_dataset/deep1b";
        cfg.base_filename = "base.1B.fbin";
        cfg.dataset_name = "DEEP" + size_upper + "-96-euclidean";
    } else if (dataset == "text") {
        cfg.dim = 100;
        cfg.data_root = "/data/raw_dataset/text1b";
        cfg.base_filename = "base.1B.fbin";
        cfg.dataset_name = "TEXT" + size_upper + "-100-euclidean";
    } else {
        throw std::invalid_argument("Unknown dataset: " + dataset);
    }

    // 向量数
    if (size_upper == "1M") cfg.n_vectors = 1000000;
    else if (size_upper == "10M") cfg.n_vectors = 10000000;
    else if (size_upper == "100M") cfg.n_vectors = 100000000;
    else throw std::invalid_argument("Unknown size: " + size);

    return cfg;
}

// ============================================================
// 数据加载接口（统一封装，使用普通内存替代 pinned memory）
// ============================================================
struct LoadedData {
    float* h_base = nullptr;
    size_t n_total = 0;
    std::string dataset_name;
    int dim = 0;

    void free() {
        if (h_base) {
            delete[] h_base;
            h_base = nullptr;
        }
    }
};

static LoadedData load_dataset(const DatasetConfig& cfg) {
    LoadedData data;
    data.dataset_name = cfg.dataset_name;
    data.dim = cfg.dim;

    std::string base_path = cfg.data_root + "/" + cfg.base_filename;
    std::printf("[Step 1] Loading %s %s base data from %s...\n",
                cfg.name.c_str(), cfg.size_str.c_str(), base_path.c_str());
    auto t0 = std::chrono::high_resolution_clock::now();

    if (cfg.name == "sift") {
        // SIFT bvecs 格式：每个向量前有一个 dim 的 int 前缀
        FILE* f = fopen(base_path.c_str(), "rb");
        if (!f) throw std::runtime_error("Cannot open file: " + base_path);

        // 读取第一个向量的维度
        int file_dim = 0;
        if (fread(&file_dim, sizeof(int), 1, f) != 1) {
            fclose(f);
            throw std::runtime_error("Failed to read dim from: " + base_path);
        }
        rewind(f);

        const int bytes_per_vec = 1 + file_dim;  // 1 byte prefix + dim bytes
        fseek(f, 0, SEEK_END);
        long file_size = ftell(f);
        size_t n_total = file_size / bytes_per_vec;
        size_t n = std::min(cfg.n_vectors, n_total);
        fclose(f);

        data.h_base = new float[n * file_dim];
        data.n_total = n;

        f = fopen(base_path.c_str(), "rb");
        std::vector<uint8_t> raw_buffer(file_dim);
        for (size_t i = 0; i < n; ++i) {
            int d;
            fread(&d, sizeof(int), 1, f);  // 读取 dim 前缀
            fread(raw_buffer.data(), 1, file_dim, f);
            for (int j = 0; j < file_dim; ++j) {
                data.h_base[i * file_dim + j] = static_cast<float>(raw_buffer[j]);
            }
        }
        fclose(f);
    } else if (cfg.name == "deep" || cfg.name == "text") {
        // fbin 格式：前 8 字节是 n 和 dim，后面是 float 数据
        FILE* f = fopen(base_path.c_str(), "rb");
        if (!f) throw std::runtime_error("Cannot open file: " + base_path);

        uint32_t n_file, dim;
        if (fread(&n_file, sizeof(uint32_t), 1, f) != 1 ||
            fread(&dim, sizeof(uint32_t), 1, f) != 1) {
            fclose(f);
            throw std::runtime_error("Failed to read header from: " + base_path);
        }

        size_t n = std::min(cfg.n_vectors, static_cast<size_t>(n_file));
        data.h_base = new float[n * dim];
        data.n_total = n;

        size_t n_to_read = n * dim;
        if (fread(data.h_base, sizeof(float), n_to_read, f) != n_to_read) {
            fclose(f);
            data.free();
            throw std::runtime_error("Failed to read data from: " + base_path);
        }
        fclose(f);
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("  Loaded %zu vectors (dim=%d) in %.2f ms\n\n",
                data.n_total, data.dim, load_ms);

    return data;
}

// ============================================================
// 残差导出
// ============================================================
static void export_residuals_per_cluster(
    const float* h_data,
    const float* h_centroids,
    const int* h_assign,
    int n,
    int dim,
    int k,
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
    std::printf("[Stats] Per-vector residuals exported to %s\n", filepath.c_str());
}

// ============================================================
// Main
// ============================================================
int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("Usage: %s <dataset> <size> [n_clusters] [kmeans_iters]\n", argv[0]);
        std::printf("  dataset: sift | deep | text\n");
        std::printf("  size: 1m | 10m | 100m\n");
        std::printf("  n_clusters: default 10240\n");
        std::printf("  kmeans_iters: default 10\n");
        return 1;
    }

    cudaSetDevice(0);
    (void)cudaGetLastError();

    std::string dataset_name = argv[1];
    std::string size_str = argv[2];
    int n_clusters = (argc > 3) ? std::stoi(argv[3]) : 10240;
    int kmeans_iters = (argc > 4) ? std::stoi(argv[4]) : 10;
    DistanceType dist = L2_DISTANCE;

    // 获取数据集配置
    DatasetConfig cfg = get_dataset_config(dataset_name, size_str);

    std::printf("========================================\n");
    std::printf("KMeans Stats Test on %s %s\n", cfg.name.c_str(), cfg.size_str.c_str());
    std::printf("  n_vectors=%zu  dim=%d  n_clusters=%d  iters=%d\n",
                cfg.n_vectors, cfg.dim, n_clusters, kmeans_iters);
    std::printf("========================================\n\n");

    // ====================================================================
    // 1. 加载数据
    // ====================================================================
    LoadedData data = load_dataset(cfg);

    // ====================================================================
    // 2. 运行 K-means 聚类
    // ====================================================================
    std::printf("[Step 2] Running K-means clustering...\n");
    auto t0 = std::chrono::high_resolution_clock::now();

    ClusterDataset dataset;
    float kmeans_objective = 0.0f;

    dataset.init_with_kmeans(
        (int)data.n_total,
        data.dim,
        n_clusters,
        &kmeans_objective,
        data.h_base,
        kmeans_iters,
        false,           // use_minibatch
        dist,
        1234,            // seed
        (1 << 20),       // batch_size
        0,               // device_id
        insituann::ownership::BufferOwner::Borrowed,
        1.0f,            // train_sample_ratio
        0                // train_max_samples
    );

    auto t1 = std::chrono::high_resolution_clock::now();
    double kmeans_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("  K-means completed: objective=%.4f  time=%.2f ms\n", kmeans_objective, kmeans_ms);
    std::printf("  Actual clusters: %d\n\n", dataset.cluster_info.k);

    // ====================================================================
    // 3. 计算残差统计
    // ====================================================================
    std::printf("[Step 3] Computing residual statistics...\n");
    t0 = std::chrono::high_resolution_clock::now();

    int* h_assign = new int[data.n_total];
    {
        for (int i = 0; i < (int)data.n_total; ++i) {
            const float* vec = data.h_base + (size_t)i * data.dim;
            float best_dist = 1e30f;
            int best_cid = 0;
            for (int c = 0; c < dataset.cluster_info.k; ++c) {
                const float* cent = dataset.centroids + (size_t)c * data.dim;
                float dist_val = 0.0f;
                for (int d = 0; d < data.dim; ++d) {
                    float diff = vec[d] - cent[d];
                    dist_val += diff * diff;
                }
                if (dist_val < best_dist) {
                    best_dist = dist_val;
                    best_cid = c;
                }
            }
            h_assign[i] = best_cid;
        }
    }

    KMeansStatsResult stats_result;
    compute_kmeans_residual_stats(
        data.h_base,
        dataset.centroids,
        h_assign,
        (int)data.n_total,
        data.dim,
        dataset.cluster_info.k,
        dist,
        &stats_result,
        50   // num_bins
    );

    t1 = std::chrono::high_resolution_clock::now();
    double stats_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("  Stats computed in %.2f ms\n\n", stats_ms);

    // ====================================================================
    // 4. 打印并导出结果
    // ====================================================================
    print_kmeans_stats(stats_result);

    std::string out_dir = "tests/unit/stats/output";
    system(("mkdir -p " + out_dir).c_str());

    std::string csv_path = out_dir + "/kmeans_stats_" + cfg.name + cfg.size_str + ".csv";
    export_kmeans_stats_to_csv(stats_result, csv_path);

    std::string residual_csv_path = out_dir + "/kmeans_residuals_" + cfg.name + cfg.size_str + ".csv";
    export_residuals_per_cluster(
        data.h_base, dataset.centroids, h_assign,
        (int)data.n_total, data.dim, dataset.cluster_info.k, dist,
        residual_csv_path);

    // ====================================================================
    // 5. 清理
    // ====================================================================
    delete[] h_assign;
    dataset.release();
    data.free();

    std::printf("\nDone! CSV files:\n");
    std::printf("  - %s  (统计汇总)\n", csv_path.c_str());
    std::printf("  - %s  (每个向量的残差，供 Python 绘图)\n", residual_csv_path.c_str());

    return 0;
}
