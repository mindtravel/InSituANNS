/**
 * L2Norm 单元测试
 * 验证 compute_l2_norm_gpu 与 CPU 参考一致
 */


#include "cuda/utils/pch.h"
#include "cuda/utils/utils.cuh"
#include "cpu/utils/cpu_array_utils.h"
#include "cuda/l2norm/l2norm.cuh"
#include "cpu/utils/l2norm_cpu.h"
#include "common/test_utils.cuh"

#define EPSILON 1e-4f

// ============================================================
// Test Configuration
// ============================================================
struct L2NormCase {
    int n_vec;
    int n_dim;
};

// ============================================================
// Run Case
// ============================================================
static std::vector<double> run_case(const L2NormCase& cfg) {
    const int n_vec = cfg.n_vec, n_dim = cfg.n_dim;

    if (QUIET) {
        COUT_ENDL("========================================");
        COUT_VAL("L2Norm: n_vec=", n_vec, " n_dim=", n_dim);
    }

    // 1. 生成随机数据
    float* h_row = (float*)malloc(static_cast<size_t>(n_vec) * n_dim * sizeof(float));
    float* h_cpu_norm = (float*)malloc(static_cast<size_t>(n_vec) * sizeof(float));
    float* h_gpu_norm = (float*)malloc(static_cast<size_t>(n_vec) * sizeof(float));

    init_array_multithreaded(h_row, static_cast<size_t>(n_vec) * n_dim, 1234, -1.0f, 1.0f);

    // CPU 计算范数
    insituann::compute_l2_norm_cpu_rowmajor(h_row, h_cpu_norm, n_vec, n_dim);

    // 2. 分配设备内存并上传数据
    float* d_row = nullptr;
    float* d_norm = nullptr;

    const size_t row_size = static_cast<size_t>(n_vec) * n_dim;

    cudaMalloc(&d_row, row_size * sizeof(float));
    cudaMalloc(&d_norm, static_cast<size_t>(n_vec) * sizeof(float));
    CHECK_CUDA_ERRORS;

    cudaMemcpy(d_row, h_row, row_size * sizeof(float), cudaMemcpyHostToDevice);
    CHECK_CUDA_ERRORS;

    // 3. 运行 GPU L2Norm
    double gpu_ms = 0.0;
    MEASURE_MS_AND_SAVE("GPU 计算耗时:", gpu_ms,
        compute_l2_norm_gpu(d_row, d_norm, n_vec, n_dim);
        cudaDeviceSynchronize();
        CHECK_CUDA_ERRORS;
    );

    // 4. 复制结果回主机
    cudaMemcpy(h_gpu_norm, d_norm, static_cast<size_t>(n_vec) * sizeof(float), cudaMemcpyDeviceToHost);
    CHECK_CUDA_ERRORS;

    // 5. 运行 CPU 计算进行验证
    double cpu_ms = 0.0;
    if (n_vec <= 100000) {
        MEASURE_MS_AND_SAVE("CPU 计算耗时:", cpu_ms,
            insituann::compute_l2_norm_cpu_rowmajor(h_row, h_cpu_norm, n_vec, n_dim);
        );
    }

    // 6. 验证结果
    bool pass = true;
    if (n_vec <= 100000) {
        pass = compare_1D(h_cpu_norm, h_gpu_norm, n_vec, EPSILON);
    } else {
        pass = compare_1D(h_cpu_norm, h_gpu_norm, 100000, EPSILON);
    }
    double pass_rate = pass ? 1.0 : 0.0;
    double speedup = (gpu_ms > 1e-6 && cpu_ms > 0) ? (cpu_ms / gpu_ms) : 0.0;

    // 计算 GFLOPS
    const long long flops = static_cast<long long>(n_vec) * n_dim * 2;
    const double gflops = static_cast<double>(flops) / gpu_ms / 1e6;

    if (QUIET) {
        COUT_ENDL("----- L2Norm Verify -----");
        COUT_VAL("pass=", (pass ? 1 : 0));
        COUT_VAL("cpu_ms=", cpu_ms, " gpu_ms=", gpu_ms, " speedup=", speedup, " gflops=", gflops);
    }

    // 7. 清理资源
    cudaFree(d_row);
    cudaFree(d_norm);
    std::free(h_row);
    std::free(h_cpu_norm);
    std::free(h_gpu_norm);

    return {pass_rate, cpu_ms, gpu_ms, speedup, gflops};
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

    MetricsCollector metrics;
    metrics.set_columns("pass_rate", "n_vec", "n_dim", "cpu_ms", "gpu_ms", "speedup", "gflops");
    metrics.set_num_repeats(1);

    int device_count = 0;
    cudaGetDeviceCount(&device_count);
    if (device_count > 0) {
        cudaSetDevice(0);
        cudaGetLastError();
    } else {
        std::cout << "No CUDA devices available, skipping test." << std::endl;
        return 0;
    }

    if (!QUIET) {
        COUT_ENDL("=== L2Norm Unit Test ===");
    }

    // 使用 PARAM_2D 宏组织测试用例
    PARAM_2D(n_vec, (32, 256, 1024, 4096, 100000, 2000000, 10000000),
            //  n_dim, (64, 128, 256, 768, 1024))
             n_dim, (256))
    {
        L2NormCase cfg;
        cfg.n_vec = n_vec;
        cfg.n_dim = n_dim;

        auto row = metrics.add_row_averaged([&]() -> std::vector<double> {
            auto r = run_case(cfg);
            return {
                r[0], (double)cfg.n_vec, (double)cfg.n_dim,
                r[1], r[2], r[3], r[4],
            };
        });
    }

    cudaDeviceSynchronize();
    CHECK_CUDA_ERRORS;

    metrics.print_table();
    metrics.export_csv("l2norm_metrics.csv");
    if (!QUIET) COUT_ENDL("L2Norm tests completed successfully!");
    return 0;
}
