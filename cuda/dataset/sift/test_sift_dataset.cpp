/**
 * SIFT Dataset Reader Test
 *
 * 用法: ./test_sift_dataset <bvecs_file> [max_vectors]
 *
 * 示例: ./test_sift_dataset /data/raw_dataset/sift1b/bigann_base.bvecs 1000000
 */

#include "sift_dataset.h"
#include <cstdio>
#include <cstdlib>
#include <chrono>

using namespace insituann::dataset;

void print_usage(const char* prog) {
    printf("Usage: %s <bvecs_file> [max_vectors]\n", prog);
    printf("  bvecs_file:  Path to .bvecs file\n");
    printf("  max_vectors: Maximum number of vectors to load (0 = all)\n");
}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    const char* filepath = argv[1];
    size_t n_max = 0;

    if (argc >= 3) {
        n_max = static_cast<size_t>(std::atoll(argv[2]));
    }

    printf("=== SIFT Dataset Reader Test ===\n");
    printf("File: %s\n", filepath);
    if (n_max > 0) {
        printf("Max vectors: %zu\n", n_max);
    } else {
        printf("Max vectors: all\n");
    }
    printf("\n");

    // 1. 获取文件信息
    printf("1. Getting file info...\n");
    try {
        auto info = SIFTDataset::get_file_info(filepath);
        printf("   Total vectors: %zu\n", info.n);
        printf("   Dimension: %d\n", info.dim);
        printf("   Data size: %.2f GB\n", info.data_size / (1024.0 * 1024.0 * 1024.0));
    } catch (const std::exception& e) {
        printf("   Error: %s\n", e.what());
        return 1;
    }
    printf("\n");

    // 2. 加载到 pinned memory
    printf("2. Loading to pinned memory...\n");
    float* h_data = nullptr;
    SIFTDataset::DatasetInfo info;

    auto start = std::chrono::high_resolution_clock::now();

    try {
        info = SIFTDataset::load_bvecs_pinned(filepath, &h_data, n_max);
    } catch (const std::exception& e) {
        printf("   Error: %s\n", e.what());
        return 1;
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;

    printf("   Loaded: %zu vectors\n", info.n);
    printf("   Dimension: %d\n", info.dim);
    printf("   Data size: %.2f GB\n", info.data_size / (1024.0 * 1024.0 * 1024.0));
    printf("   Pinned memory address: %p\n", (void*)h_data);
    printf("   Time: %.2f seconds\n", elapsed.count());
    printf("   Throughput: %.2f MB/s\n",
           (info.data_size / (1024.0 * 1024.0)) / elapsed.count());
    printf("\n");

    // 3. 验证数据
    printf("3. Verifying data...\n");
    printf("   First vector (first 10 dims): ");
    for (int i = 0; i < std::min(10, info.dim); ++i) {
        printf("%.1f ", h_data[i]);
    }
    printf("\n");

    printf("   Last vector (first 10 dims): ");
    size_t last_idx = (info.n - 1) * info.dim;
    for (int i = 0; i < std::min(10, info.dim); ++i) {
        printf("%.1f ", h_data[last_idx + i]);
    }
    printf("\n\n");

    // 4. 测试异步传输到 GPU (可选)
    printf("4. Testing async H2D transfer...\n");
    float* d_data = nullptr;
    cudaError_t err = cudaMalloc(&d_data, info.data_size);
    if (err == cudaSuccess) {
        cudaStream_t stream;
        cudaStreamCreate(&stream);

        start = std::chrono::high_resolution_clock::now();
        err = cudaMemcpyAsync(d_data, h_data, info.data_size, cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);
        end = std::chrono::high_resolution_clock::now();

        if (err == cudaSuccess) {
            elapsed = end - start;
            printf("   H2D transfer: %.2f seconds\n", elapsed.count());
            printf("   Bandwidth: %.2f GB/s\n",
                   (info.data_size / (1024.0 * 1024.0 * 1024.0)) / elapsed.count());
        } else {
            printf("   H2D transfer failed: %s\n", cudaGetErrorString(err));
        }

        cudaStreamDestroy(stream);
        cudaFree(d_data);
    } else {
        printf("   GPU memory allocation failed: %s\n", cudaGetErrorString(err));
    }
    printf("\n");

    // 5. 释放内存
    printf("5. Freeing pinned memory...\n");
    SIFTDataset::free_pinned(h_data);
    printf("   Done.\n");

    printf("\n=== Test completed successfully ===\n");
    return 0;
}
