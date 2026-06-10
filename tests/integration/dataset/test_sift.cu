/**
 * SIFT10M 数据集读取测试
 *
 * 测试从 /data/raw_dataset/sift1b/ 读取 SIFT10M 数据集到 Pinned Memory
 *
 * 编译: nvcc -o test_sift test_sift.cu cuda/dataset/sift/sift_dataset.cu -I../.. -Icuda/dataset/sift -lcudart
 * 运行: ./test_sift
 */

#include "sift_dataset.h"
#include "common/test_context.cuh"
#include "utils/check_cuda_error.cuh"
#include <cstdio>
#include <chrono>

using namespace insituann::dataset;

int main() {
    insituann::test::TestContext ctx("sift_dataset_io", insituann::test::TestKind::Integration);
    ctx.add_tag("dataset");
    ctx.add_tag("io");
    ctx.add_tag("sift");

    // 数据集路径
    const char* train_file = "/data/raw_dataset/sift1b/bigann_base.bvecs";
    const char* query_file = "/data/raw_dataset/sift1b/bigann_query.bvecs";
    const char* gt_file = "/data/raw_dataset/sift1b/gnd/idx_10M.ivecs";

    const size_t N_TRAIN = 10000000;  // 10M
    const size_t N_QUERY = 10000;     // 10K
    ctx.add_param("train_file", train_file);
    ctx.add_param("query_file", query_file);
    ctx.add_param("gt_file", gt_file);
    ctx.add_param("n_train", static_cast<long long>(N_TRAIN));
    ctx.add_param("n_query", static_cast<long long>(N_QUERY));

    // 1. 测试读取训练集
    float* h_train = nullptr;
    SIFTDataset::DatasetInfo train_info;
    float* h_query = nullptr;
    SIFTDataset::DatasetInfo query_info;
    int* h_gt = nullptr;
    SIFTDataset::DatasetInfo gt_info;

    ctx.run_case("load_train", [&] {
        auto start = std::chrono::high_resolution_clock::now();
        train_info = SIFTDataset::load_bvecs_pinned(train_file, &h_train, N_TRAIN);
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed = end - start;

        ctx.check_eq(train_info.n, N_TRAIN, "train vector count");
        ctx.check_eq(train_info.dim, 128, "SIFT dimension");
        ctx.check(h_train != nullptr, "train pinned buffer allocated");
        ctx.add_metric("train_load_seconds", elapsed.count());
        ctx.add_metric("train_load_mbps", (train_info.data_size / (1024.0 * 1024.0)) / elapsed.count());
    });

    ctx.run_case("load_query", [&] {
        auto start = std::chrono::high_resolution_clock::now();
        query_info = SIFTDataset::load_bvecs_pinned(query_file, &h_query, N_QUERY);
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed = end - start;

        ctx.check_eq(query_info.n, N_QUERY, "query vector count");
        ctx.check_eq(query_info.dim, 128, "query dimension");
        ctx.check(h_query != nullptr, "query pinned buffer allocated");
        ctx.add_metric("query_load_seconds", elapsed.count());
    });

    ctx.run_case("load_ground_truth", [&] {
        try {
            gt_info = SIFTDataset::load_ivecs_pinned(gt_file, &h_gt, 0);
            ctx.check(gt_info.n > 0, "ground truth query count");
            ctx.check(gt_info.dim > 0, "ground truth neighbor count");
            ctx.add_metric("ground_truth_queries", static_cast<double>(gt_info.n));
            ctx.add_metric("ground_truth_dim", static_cast<double>(gt_info.dim));
        } catch (const std::exception& e) {
            ctx.skip(std::string("ground truth optional: ") + e.what());
        }
    });

    ctx.run_case("h2d_transfer", [&] {
        INSITUANN_REQUIRE(ctx, h_train != nullptr);
        float* d_train = nullptr;
        CUDA_CHECK(cudaMalloc(&d_train, train_info.data_size));

        cudaStream_t stream = nullptr;
        CUDA_CHECK(cudaStreamCreate(&stream));

        auto start = std::chrono::high_resolution_clock::now();
        CUDA_CHECK(cudaMemcpyAsync(d_train, h_train, train_info.data_size, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto end = std::chrono::high_resolution_clock::now();

        std::chrono::duration<double> elapsed = end - start;
        ctx.add_metric("h2d_seconds", elapsed.count());
        ctx.add_metric("h2d_gbps", (train_info.data_size / (1024.0 * 1024.0 * 1024.0)) / elapsed.count());
        ctx.check(elapsed.count() > 0.0, "H2D transfer completed");

        CUDA_CHECK(cudaStreamDestroy(stream));
        CUDA_CHECK(cudaFree(d_train));
    });

    if (h_train) SIFTDataset::free_pinned(h_train);
    if (h_query) SIFTDataset::free_pinned(h_query);
    if (h_gt) SIFTDataset::free_pinned(h_gt);

    return ctx.exit_code();
}
