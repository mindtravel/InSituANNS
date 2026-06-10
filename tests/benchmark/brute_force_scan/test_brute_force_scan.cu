/**
 * Brute Force Scan 单元测试
 * 测试分块暴力扫描 - 支持数据集大于显存
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

#include "cuda/utils/pch.h"
#include "cuda/utils/utils.cuh"
#include "cpu/utils/cpu_array_utils.h"
#include "cuda/search/kernels/brute_force/brute_force_scan.h"
#include "common/test_utils.cuh"
#include "cpu/cpu_utils.h"
#include "cpu/search/cpu_brute_force_scan.h"

#define EPSILON 1e-2

// ============================================================
// Test Configuration
// ============================================================
struct BruteForceScanCase {
    int n_query;
    int n_data;
    int n_dim;
    int k;
    DistanceType dist;
};

// ============================================================
// Run Chunked Case: 分块暴力扫描测试（支持大数据集）
// ============================================================
static std::vector<double> run_chunked_case(const BruteForceScanCase& cfg, size_t max_chunk_size_mb = 100) {
    const int n_query = cfg.n_query, n_data = cfg.n_data, n_dim = cfg.n_dim, k = cfg.k;

    if (!QUIET) {
        COUT_ENDL("========================================");
        COUT_VAL("Brute Force Scan Chunked: n_query=", cfg.n_query,
                " n_data=", cfg.n_data, " n_dim=", cfg.n_dim, " k=", cfg.k,
                " dist=", (cfg.dist == L2_DISTANCE ? "L2" : "COSINE"),
                " chunk_mb=", max_chunk_size_mb);
    }

    // 1. 生成随机数据
    float* h_query = (float*)malloc(static_cast<size_t>(n_query) * n_dim * sizeof(float));
    float* h_data = (float*)malloc(static_cast<size_t>(n_data) * n_dim * sizeof(float));

    init_array_multithreaded(h_query, static_cast<size_t>(n_query) * n_dim, 1234, -1.0f, 1.0f);
    init_array_multithreaded(h_data, static_cast<size_t>(n_data) * n_dim, 5678, -1.0f, 1.0f);

    // 2. 分配输出数组（使用二维数组格式以便使用相同的比较函数）
    float** h_topk_dist_chunked = malloc_vector_list<float>(n_query, k);
    idx_t** h_topk_index_chunked = malloc_vector_list<idx_t>(n_query, k);
    float** h_topk_dist_cpu = malloc_vector_list<float>(n_query, k);
    idx_t** h_topk_index_cpu = malloc_vector_list<idx_t>(n_query, k);

    // 3. 运行分块GPU暴力扫描
    double chunked_ms = 0.0;
    MEASURE_MS_AND_SAVE("Chunked GPU 搜索耗时:", chunked_ms,
        brute_force_scan_chunked(
            h_query, h_data,
            n_query, n_data, n_dim, k,
            cfg.dist,
            h_topk_dist_chunked[0], h_topk_index_chunked[0],
            max_chunk_size_mb,
            !QUIET
        );
    );

    // 4. 运行 CPU 暴力扫描进行验证
    double cpu_ms = 0.0;
    MEASURE_MS_AND_SAVE("CPU 搜索耗时:", cpu_ms,
        cpu_brute_force_scan(
            h_query, h_data,
            n_query, n_data, n_dim, k,
            cfg.dist,
            h_topk_dist_cpu[0], h_topk_index_cpu[0]
        );
    );

    // 5. 验证结果
    std::vector<MismatchInfo> mismatches;
    mismatches = (cfg.dist == L2_DISTANCE)
        ? compare_set_2D_with_mismatches_relative<float>(
            h_topk_dist_cpu, h_topk_dist_chunked,
            h_topk_index_cpu, h_topk_index_chunked,
            n_query, k, 5e-2f)
        : compare_set_2D_with_mismatches<float>(
            h_topk_dist_cpu, h_topk_dist_chunked,
            h_topk_index_cpu, h_topk_index_chunked,
            n_query, k, 1e-4f);
    bool pass = mismatches.empty();
    int mismatch_count = mismatches.size();
    double pass_rate = pass ? 1.0 : 0.0;
    double speedup = (chunked_ms > 1e-6) ? (cpu_ms / chunked_ms) : 0.0;

    // 计算 GFLOPS
    const long long flops = static_cast<long long>(n_query) * n_data * n_dim * 2;
    const double gflops = static_cast<double>(flops) / chunked_ms / 1e6;

    if (!QUIET) {
        COUT_ENDL("----- Brute Force Scan Chunked Verify -----");
        COUT_VAL("pass=", (pass ? 1 : 0), " mismatch_count=", mismatch_count);
        COUT_VAL("cpu_ms=", cpu_ms, " chunked_ms=", chunked_ms, " speedup=", speedup, " gflops=", gflops);
    }

    // 7. 清理资源
    free_vector_list((void**)h_topk_dist_chunked);
    free_vector_list((void**)h_topk_index_chunked);
    free_vector_list((void**)h_topk_dist_cpu);
    free_vector_list((void**)h_topk_index_cpu);
    std::free(h_query);
    std::free(h_data);

    return {pass_rate, cpu_ms, chunked_ms, speedup, gflops, (double)mismatch_count};
}

// ============================================================
// Main
// ============================================================
#ifdef __CUDACC__
__host__
#endif
int main(int argc, char** argv) {
    (void)argc;
    (void)argv;

    if (!QUIET) {
        COUT_ENDL("=== Brute Force Scan Chunked Unit Test ===");
    }

    MetricsCollector chunked_metrics;
    chunked_metrics.set_columns("pass_rate", "n_query", "n_data", "n_dim", "k", "dist",
                                "cpu_ms", "chunked_ms", "speedup", "gflops", "mismatch_count");
    chunked_metrics.set_num_repeats(1);

    // 使用较小的chunk size来模拟大数据集场景
    size_t test_chunk_sizes[] = {50};  // MB

    // 简化的测试参数
    int test_n_query[] = {100};
    int test_n_data[] = {10000000};  // 先测试小数据集
    int test_n_dim[] = {128};
    int test_k[] = {10};
    DistanceType test_dist[] = {L2_DISTANCE};

    for (int n_query : test_n_query) {
        for (int n_data : test_n_data) {
            for (int n_dim : test_n_dim) {
                for (int k : test_k) {
                    for (DistanceType dist : test_dist) {
                        BruteForceScanCase cfg;
                        cfg.n_query = n_query;
                        cfg.n_data = n_data;
                        cfg.n_dim = n_dim;
                        cfg.k = k;
                        cfg.dist = dist;

                        // 使用不同的chunk size测试
                        for (size_t chunk_mb : test_chunk_sizes) {
                            auto r = run_chunked_case(cfg, chunk_mb);
                            chunked_metrics.add_row(
                                r[0], (double)cfg.n_query, (double)cfg.n_data, (double)cfg.n_dim, (double)cfg.k, (double)cfg.dist,
                                r[1], r[2], r[3], r[4], r[5]
                            );
                        }
                    }
                }
            }
        }
    }

    cudaDeviceSynchronize();
    CHECK_CUDA_ERRORS;

    chunked_metrics.print_table();
    chunked_metrics.export_csv("brute_force_scan_chunked_metrics.csv");
    if (!QUIET) COUT_ENDL("Brute Force Scan Chunked tests completed successfully!");

    return 0;
}
