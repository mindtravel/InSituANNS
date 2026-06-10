#include "common/test_utils.cuh"
#include "cpu/utils/cpu_array_utils.h"
#include <cuda_runtime.h>
#include <iostream>
#include <chrono>

const size_t TEST_SIZE = 256 * 1024 * 1024;
const int NUM_ITERATIONS = 10;

double measure_h2d_bandwidth(float* h_pinned, float* d_ptr, size_t size) {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < NUM_ITERATIONS; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(d_ptr, h_pinned, size, cudaMemcpyHostToDevice, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto end = std::chrono::high_resolution_clock::now();

    CUDA_CHECK(cudaStreamDestroy(stream));

    double elapsed = std::chrono::duration<double>(end - start).count();
    double total_bytes = static_cast<double>(size) * NUM_ITERATIONS;
    return (total_bytes / (1024 * 1024 * 1024)) / elapsed;
}

double measure_d2h_bandwidth(float* h_pinned, float* d_ptr, size_t size) {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < NUM_ITERATIONS; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(h_pinned, d_ptr, size, cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto end = std::chrono::high_resolution_clock::now();

    CUDA_CHECK(cudaStreamDestroy(stream));

    double elapsed = std::chrono::duration<double>(end - start).count();
    double total_bytes = static_cast<double>(size) * NUM_ITERATIONS;
    return (total_bytes / (1024 * 1024 * 1024)) / elapsed;
}

double measure_overlap_bandwidth(float* h_pinned1, float* h_pinned2, float* d_ptr1, float* d_ptr2, size_t size) {
    cudaStream_t stream1 = nullptr;
    cudaStream_t stream2 = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream1));
    CUDA_CHECK(cudaStreamCreate(&stream2));

    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < NUM_ITERATIONS; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(d_ptr1, h_pinned1, size, cudaMemcpyHostToDevice, stream1));
        CUDA_CHECK(cudaMemcpyAsync(h_pinned2, d_ptr2, size, cudaMemcpyDeviceToHost, stream2));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream1));
    CUDA_CHECK(cudaStreamSynchronize(stream2));
    auto end = std::chrono::high_resolution_clock::now();

    CUDA_CHECK(cudaStreamDestroy(stream1));
    CUDA_CHECK(cudaStreamDestroy(stream2));

    double elapsed = std::chrono::duration<double>(end - start).count();
    double total_bytes = static_cast<double>(size) * NUM_ITERATIONS * 2;
    return (total_bytes / (1024 * 1024 * 1024)) / elapsed;
}

int main() {
    insituann::test::TestContext ctx("pcie_bandwidth", insituann::test::TestKind::Benchmark);
    ctx.add_tag("cuda");
    ctx.add_tag("pcie");
    ctx.add_tag("bandwidth");

    size_t size = TEST_SIZE;
    size_t num_elements = size / sizeof(float);
    ctx.add_param("buffer_mb", static_cast<int>(size / (1024 * 1024)));
    ctx.add_param("iterations", NUM_ITERATIONS);

    float* h_pinned1 = nullptr;
    float* h_pinned2 = nullptr;
    float* d_ptr1 = nullptr;
    float* d_ptr2 = nullptr;

    ctx.run_case("transfer_bandwidth", [&] {
        CUDA_CHECK(cudaMallocHost(&h_pinned1, size));
        CUDA_CHECK(cudaMallocHost(&h_pinned2, size));
        CUDA_CHECK(cudaMalloc(&d_ptr1, size));
        CUDA_CHECK(cudaMalloc(&d_ptr2, size));

        init_array_multithreaded(h_pinned1, num_elements, 1234, -1.0f, 1.0f);
        init_array_multithreaded(h_pinned2, num_elements, 5678, -1.0f, 1.0f);

        double h2d_bw = measure_h2d_bandwidth(h_pinned1, d_ptr1, size);
        double d2h_bw = measure_d2h_bandwidth(h_pinned1, d_ptr1, size);
        double overlap_bw = measure_overlap_bandwidth(h_pinned1, h_pinned2, d_ptr1, d_ptr2, size);

        ctx.add_metric("h2d_gbps", h2d_bw);
        ctx.add_metric("d2h_gbps", d2h_bw);
        ctx.add_metric("overlap_gbps", overlap_bw);
        ctx.check(h2d_bw > 0.0, "H2D bandwidth is positive");
        ctx.check(d2h_bw > 0.0, "D2H bandwidth is positive");
        ctx.check(overlap_bw > 0.0, "overlap bandwidth is positive");

        CUDA_CHECK(cudaFreeHost(h_pinned1));
        CUDA_CHECK(cudaFreeHost(h_pinned2));
        CUDA_CHECK(cudaFree(d_ptr1));
        CUDA_CHECK(cudaFree(d_ptr2));
    });

    return ctx.exit_code();
}
