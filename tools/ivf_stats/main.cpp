/**
 * ivf_stats - IVF 聚类残差统计工具
 *
 * 支持数据集: sift, deep, text
 * 支持规模: 1M, 10M, 100M, 1B
 *
 * 用法:
 *   ./ivf_stats [options]
 *
 * 选项:
 *   --dataset <name>        数据集名称: sift, deep, text (默认: sift)
 *   --data-path <path>      数据文件路径
 *   --size <S>              数据规模: 1M, 10M, 100M, 1B (默认: 1M)
 *   --n-clusters <K>        聚类数量 (默认: 1024)
 *   --kmeans-iters <I>      KMeans 迭代次数 (默认: 10)
 *   --dist-type <type>      距离类型: l2 (默认), cosine
 *   --output-dir <dir>      输出目录 (默认: auto-generated)
 *   --help                  显示帮助
 *
 * 示例:
 *   ./ivf_stats --dataset sift --size 10M --n-clusters 1024
 *   ./ivf_stats --dataset deep --size 1M --n-clusters 1024
 *   ./ivf_stats --dataset text --size 100M --n-clusters 10240
 */

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "cuda/utils/pch.h"
#include "cuda/dataset/dataset.cuh"
#include "cuda/dataset/sift/sift_dataset.h"
#include "cuda/dataset/deep/deep_dataset.h"
#include "cuda/dataset/text/text_dataset.h"
#include "cuda/clustering/kmeans/kmeans_stats.cuh"
#include "args.h"
#include "io.h"

using namespace insituann;
using namespace insituann::dataset;

// ---------------------------------------------------------------------------
// 主函数
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);

    cudaSetDevice(0);
    (void)cudaGetLastError();

    std::printf("========================================\n");
    std::printf("IVF Stats Tool\n");
    std::printf("  dataset=%s  size=%zu  clusters=%d  iters=%d\n",
                args.dataset.c_str(), args.n_vectors, args.n_clusters, args.kmeans_iters);
    std::printf("  output_dir=%s\n", args.output_dir.c_str());
    std::printf("========================================\n\n");

    system(("mkdir -p " + args.output_dir).c_str());

    // ========================================================================
    // 1. 加载数据（使用 pinned memory）
    // ========================================================================
    std::printf("[Step 1] Loading dataset...\n");
    auto t0 = std::chrono::high_resolution_clock::now();

    float* h_base = nullptr;
    size_t n_total = 0;
    int dim = 0;

    if (args.dataset == "sift") {
        auto info = SIFTDataset::load_bvecs_pinned(args.data_path, &h_base, args.n_vectors);
        n_total = info.n;
        dim = info.dim;
    } else if (args.dataset == "deep") {
        auto info = DEEPDataset::load_fbin_pinned(args.data_path, &h_base, args.n_vectors);
        n_total = info.n;
        dim = info.dim;
    } else if (args.dataset == "text") {
        auto info = TEXTDataset::load_fbin_pinned(args.data_path, &h_base, args.n_vectors);
        n_total = info.n;
        dim = info.dim;
    } else {
        std::fprintf(stderr, "[ERROR] Unsupported dataset: %s\n", args.dataset.c_str());
        return 1;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("  Loaded %zu vectors (dim=%d) in %.2f ms\n\n", n_total, dim, load_ms);

    // ========================================================================
    // 2. K-means 聚类
    // ========================================================================
    std::printf("[Step 2] Running K-means clustering...\n");
    t0 = std::chrono::high_resolution_clock::now();

    ClusterDataset dataset;
    float kmeans_objective = 0.0f;
    dataset.init_with_kmeans(
        (int)n_total, dim, args.n_clusters,
        &kmeans_objective,
        h_base,
        args.kmeans_iters,
        false,
        args.dist_type,
        1234,
        (1 << 20),
        0,
        insituann::ownership::BufferOwner::Borrowed,
        1.0f, 0
    );

    t1 = std::chrono::high_resolution_clock::now();
    double kmeans_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("  K-means: objective=%.4f  time=%.2f ms  clusters=%d\n\n",
                kmeans_objective, kmeans_ms, dataset.cluster_info.k);

    // ========================================================================
    // 3. 从聚类结果反推 assignments（避免重复计算）
    // ========================================================================
    std::printf("[Step 3] Deriving assignments from clustering result...\n");
    t0 = std::chrono::high_resolution_clock::now();

    std::vector<int> h_assign = derive_assignments_from_reordered_indices(
        dataset.reordered_indices, dataset.cluster_info.counts,
        (int)n_total, dataset.cluster_info.k);

    t1 = std::chrono::high_resolution_clock::now();
    double assign_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("  Assignments derived in %.2f ms\n\n", assign_ms);

    // ========================================================================
    // 4. 残差统计（多线程已在 kmeans_stats.cu 中实现）
    // ========================================================================
    std::printf("[Step 4] Computing residual statistics...\n");
    t0 = std::chrono::high_resolution_clock::now();

    KMeansStatsResult stats_result;
    compute_kmeans_residual_stats(
        h_base, dataset.centroids, h_assign.data(),
        (int)n_total, dim, dataset.cluster_info.k,
        args.dist_type, &stats_result, 50);

    t1 = std::chrono::high_resolution_clock::now();
    double stats_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("  Stats computed in %.2f ms\n\n", stats_ms);

    // ========================================================================
    // 5. 导出结果
    // ========================================================================
    print_kmeans_stats(stats_result);

    export_kmeans_stats_to_csv(stats_result, args.output_dir + "/stats.csv");
    export_residuals(h_base, dataset.centroids, h_assign.data(),
                     (int)n_total, dim, dataset.cluster_info.k,
                     args.dist_type, args.output_dir + "/residuals.csv");
    export_vector_residuals_binary(h_base, dataset.centroids, h_assign.data(),
                                   (int)n_total, dim, dataset.cluster_info.k,
                                   args.output_dir + "/residuals_vec.bin");

    double total_ms = load_ms + kmeans_ms + assign_ms + stats_ms;
    export_meta(args.dataset, args.data_path, n_total,
                args.n_clusters, dataset.cluster_info.k,
                args.kmeans_iters, args.dist_type,
                kmeans_objective, total_ms,
                args.output_dir + "/meta.json");

    // ========================================================================
    // 6. 清理
    // ========================================================================
    dataset.release();
    if (args.dataset == "sift") {
        SIFTDataset::free_pinned(h_base);
    } else if (args.dataset == "deep") {
        DEEPDataset::free_pinned(h_base);
    } else if (args.dataset == "text") {
        TEXTDataset::free_pinned(h_base);
    }

    std::printf("\nDone! Output in: %s\n", args.output_dir.c_str());
    return 0;
}
