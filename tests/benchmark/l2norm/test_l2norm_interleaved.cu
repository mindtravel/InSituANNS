/**
 * l2norm_interleaved 单元测试
 *
 * 验证 compute_l2_norm_gpu_interleaved 与 CPU 参考（row-major 范数）一致。
 * 使用 pack_rowmajor_to_interleaved 将 row-major 转为 interleaved 后调用 GPU kernel。
 */

#include "cuda/utils/pch.h"
#include "cuda/l2norm/l2norm.cuh"
#include "cuda/layout/ivf_interleaved_layout.cuh"
#include "cuda/utils/cudatimer.h"
#include "common/test_utils.cuh"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>

#define EPSILON 1e-4f

/// CPU 参考：L2 范数
static void cpu_l2_norm(const float* row_major, float* norms, int n_vec, int n_dim) {
    for (int i = 0; i < n_vec; ++i) {
        float sum = 0.0f;
        for (int d = 0; d < n_dim; ++d) {
            float v = row_major[(size_t)i * n_dim + d];
            sum += v * v;
        }
        norms[i] = std::sqrt(sum);
    }
}

/// 运行单组测试，返回 {pass, cpu_ms, gpu_ms}
static std::vector<double> run_case(int n_vec, int n_dim) {
    float* h_row = (float*)std::malloc((size_t)n_vec * n_dim * sizeof(float));
    float* h_interleaved = (float*)std::malloc(insituann::interleaved_storage_bytes(n_vec, n_dim));
    float* h_cpu_norm = (float*)std::malloc((size_t)n_vec * sizeof(float));
    float* h_gpu_norm = (float*)std::malloc((size_t)n_vec * sizeof(float));

    std::srand(42);
    for (size_t i = 0; i < (size_t)n_vec * n_dim; ++i)
        h_row[i] = (float)std::rand() / RAND_MAX * 2.0f - 1.0f;

    insituann::pack_rowmajor_to_interleaved(h_row, h_interleaved, n_vec, n_dim);
    cpu_l2_norm(h_row, h_cpu_norm, n_vec, n_dim);

    float *d_interleaved = nullptr, *d_norm = nullptr;
    cudaMalloc(&d_interleaved, insituann::interleaved_storage_bytes(n_vec, n_dim));
    cudaMalloc(&d_norm, (size_t)n_vec * sizeof(float));

    cudaMemcpy(d_interleaved, h_interleaved, insituann::interleaved_storage_bytes(n_vec, n_dim), cudaMemcpyHostToDevice);

    double cpu_ms = 0.0;
    MEASURE_MS_AND_SAVE("cpu", cpu_ms, cpu_l2_norm(h_row, h_cpu_norm, n_vec, n_dim); (void)0);

    /* 使用 CUDATimer (cudaEvent) 精确测量 GPU 耗时；多次重复取平均以测量亚毫秒级 kernel */
    const int n_warmup = 3;
    const int n_repeat = 100;
    for (int i = 0; i < n_warmup; ++i) {
        compute_l2_norm_gpu_interleaved(d_interleaved, d_norm, n_vec, n_dim, 0);
    }
    cudaDeviceSynchronize();
    double gpu_ms = 0.0;
    {
        CUDATimer timer("gpu_interleaved", true, true);
        for (int i = 0; i < n_repeat; ++i) {
            compute_l2_norm_gpu_interleaved(d_interleaved, d_norm, n_vec, n_dim, 0);
        }
        gpu_ms = timer.stop() / n_repeat;  /* 单次 kernel 平均耗时 */
    }
    cudaMemcpy(h_gpu_norm, d_norm, (size_t)n_vec * sizeof(float), cudaMemcpyDeviceToHost);

    bool pass = compare_1D(h_cpu_norm, h_gpu_norm, n_vec, EPSILON);
    double pass_rate = pass ? 1.0 : 0.0;
    double speedup = (gpu_ms > 1e-6) ? (cpu_ms / gpu_ms) : 0.0;

    cudaFree(d_interleaved);
    cudaFree(d_norm);
    std::free(h_row);
    std::free(h_interleaved);
    std::free(h_cpu_norm);
    std::free(h_gpu_norm);

    return {pass_rate, cpu_ms, gpu_ms, speedup};
}

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    MetricsCollector metrics;
    metrics.set_columns("pass_rate", "n_vec", "n_dim", "cpu_ms", "gpu_ms", "speedup");
    metrics.set_num_repeats(1);

    cudaSetDevice(0);

    COUT_ENDL("开始 l2norm_interleaved 单元测试...");

    PARAM_2D(n_vec, (32, 256, 1024, 4096),
             n_dim, (64, 128, 256))
    {
        auto r = run_case(n_vec, n_dim);
        metrics.add_row(r[0], (double)n_vec, (double)n_dim, r[1], r[2], r[3]);
    }

    cudaDeviceSynchronize();

    metrics.print_table();
    metrics.export_csv("l2norm_interleaved_metrics.csv");

    bool all_pass = true;
    for (size_t i = 0; i < metrics.size(); ++i) {
        auto row = metrics.get_row(i);
        if (row.size() > 0 && row[0] < 1.0) all_pass = false;
    }
    COUT_ENDL(all_pass ? "all_test_passed ✅" : "some tests failed ❌");
    return all_pass ? 0 : 1;
}
