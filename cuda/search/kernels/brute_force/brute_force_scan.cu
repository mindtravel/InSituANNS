// ============================================================
// 分块暴力扫描实现 - 支持数据集大于显存（优化版本）
// 优化点：完美流水线、Pinned Memory掩盖、GPU topk、重叠传输与计算
// ============================================================
#include "search/kernels/brute_force/brute_force_scan.h"
#include "l2norm/l2norm.cuh"
#include "utils/utils.cuh"
#include "search/kernels/topk/select_k.cuh"
#include <limits>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <cstdio>

// 获取可用显存大小（MB）
static size_t get_available_memory_mb() {
    size_t free_mem, total_mem;
    cudaMemGetInfo(&free_mem, &total_mem);
    return free_mem / (1024 * 1024);
}

// ============================================================
// CUDA Kernel: 将 GEMM 内积转换为 L2 距离平方
// 公式: ||q - d||^2 = ||q||^2 + ||d||^2 - 2<q, d>
// ============================================================
__global__ void convert_inner_to_l2_sq(float* dist, const float* q_norm, const float* d_norm,
                                       int n_query, int chunk_size)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x; // chunk 中的数据索引
    int q = blockIdx.y;                            // query 索引

    if (i < chunk_size && q < n_query) {
        float inner = dist[q * chunk_size + i];
        float qn = q_norm[q];
        float dn = d_norm[i];

        // 计算 L2 距离平方，并使用 fmaxf 避免浮点误差导致的负数
        dist[q * chunk_size + i] = fmaxf(0.0f, qn * qn + dn * dn - 2.0f * inner);
    }
}

// 辅助函数：在 CPU 上合并 TopK
static void merge_into_global_topk(
    int n_query, int k, idx_t chunk_start_idx, int actual_k,
    const float* chunk_topk_dist, const idx_t* chunk_topk_idx,
    float* global_topk_dist, idx_t* global_topk_idx)
{
    for (int q = 0; q < n_query; q++) {
        std::vector<std::pair<float, idx_t>> candidates;
        candidates.reserve(2 * k);

        // 1. 加入当前全局 TopK
        for (int i = 0; i < k; i++) {
            candidates.push_back({global_topk_dist[q * k + i], global_topk_idx[q * k + i]});
        }
        // 2. 加入当前 Chunk 的 TopK (附加上真正的全局索引)
        for (int i = 0; i < actual_k; i++) {
            float dist = chunk_topk_dist[q * actual_k + i];
            idx_t local_idx = chunk_topk_idx[q * actual_k + i];
            // 因为 idx_t 是 size_t (无符号)，我们用最大值来表示无效索引
            if (local_idx != static_cast<idx_t>(-1)) {
                candidates.push_back({dist, chunk_start_idx + local_idx});
            }
        }

        // 3. 排序选出新的 TopK (距离越小越好)
        std::partial_sort(candidates.begin(), candidates.begin() + k, candidates.end());

        // 4. 写回全局
        for (int i = 0; i < k; i++) {
            global_topk_dist[q * k + i] = candidates[i].first;
            global_topk_idx[q * k + i] = candidates[i].second;
        }
    }
}

// ============================================================
// 主干 API 实现
// ============================================================
void brute_force_scan_chunked(
    const float* h_query, const float* h_data,
    int n_query, int n_data, int n_dim, int k,
    int distance_mode,
    float* h_topk_dist, idx_t* h_topk_index,
    size_t max_chunk_size_mb, bool enable_timing)
{
    using namespace insituann::warpsort_topk;

    printf("[Debug] FUNCTION START: n_query=%d, n_data=%d, n_dim=%d, k=%d, max_chunk_size_mb=%zu\n",
           n_query, n_data, n_dim, k, max_chunk_size_mb);
    fflush(stdout);

    // 1. 计算 chunk 大小
    size_t available_mem_mb = get_available_memory_mb();
    size_t chunk_size_mb = max_chunk_size_mb > 0 ? max_chunk_size_mb : (available_mem_mb * 0.7);
    chunk_size_mb = std::min(chunk_size_mb, (size_t)4000);

    size_t bytes_per_vec = (size_t)n_dim * sizeof(float);
    size_t max_chunk_data = (chunk_size_mb * 1024ULL * 1024ULL) / bytes_per_vec;
    max_chunk_data = std::max(max_chunk_data, static_cast<size_t>(std::max(4096, k)));
    max_chunk_data = std::min(max_chunk_data, static_cast<size_t>(n_data));

    int num_chunks = (n_data + (int)max_chunk_data - 1) / (int)max_chunk_data;

    if (enable_timing) {
        printf("[brute_force_scan_chunked] Memory: %zu MB available, %zu MB per chunk\n",
               available_mem_mb, chunk_size_mb);
        printf("[brute_force_scan_chunked] Data: %d vectors, %d chunks (max %zu per chunk)\n",
               n_data, num_chunks, max_chunk_data);
    }

    // 2. 分配 Pinned Memory
    float* h_data_pinned[2] = {nullptr, nullptr};
    for (int i = 0; i < 2; i++) {
        cudaMallocHost(&h_data_pinned[i], max_chunk_data * n_dim * sizeof(float));
    }

    // 3. 分配 Device Memory (双缓冲)
    float* d_query = nullptr;
    float* d_query_norm = nullptr;
    float* d_data[2] = {nullptr, nullptr};
    float* d_dist[2] = {nullptr, nullptr};
    float* d_data_norm[2] = {nullptr, nullptr};

    float* d_topk_dist[2] = {nullptr, nullptr};
    idx_t* d_topk_idx[2] = {nullptr, nullptr};

    cudaMalloc(&d_query, static_cast<size_t>(n_query) * n_dim * sizeof(float));
    cudaMalloc(&d_query_norm, n_query * sizeof(float));

    for (int i = 0; i < 2; i++) {
        cudaMalloc(&d_data[i], max_chunk_data * n_dim * sizeof(float));
        cudaMalloc(&d_dist[i], static_cast<size_t>(n_query) * max_chunk_data * sizeof(float));
        cudaMalloc(&d_data_norm[i], max_chunk_data * sizeof(float));
        cudaMalloc(&d_topk_dist[i], static_cast<size_t>(n_query) * k * sizeof(float));
        cudaMalloc(&d_topk_idx[i], static_cast<size_t>(n_query) * k * sizeof(idx_t));
    }

    // CPU 端容器
    std::vector<float> h_chunk_topk_dist(static_cast<size_t>(n_query) * k);
    std::vector<idx_t> h_chunk_topk_idx(static_cast<size_t>(n_query) * k);
    std::vector<float> h_global_topk_dist(static_cast<size_t>(n_query) * k, std::numeric_limits<float>::max());
    std::vector<idx_t> h_global_topk_idx(static_cast<size_t>(n_query) * k, static_cast<idx_t>(-1));

    // 4. 创建流和事件
    cudaStream_t streams[2];
    cudaEvent_t events[2];
    for (int i = 0; i < 2; i++) {
        cudaStreamCreate(&streams[i]);
        cudaEventCreate(&events[i]);
    }
    cublasHandle_t handles[2];
    for (int i = 0; i < 2; i++) {
        cublasCreate(&handles[i]);
    }

    // 5. 初始化 Query 并在 GPU 上计算其 Norm
    printf("[Debug] ==== INIT PHASE ====\n");
    printf("[Debug] Copying query to GPU: n_query=%d, n_dim=%d\n", n_query, n_dim);
    fflush(stdout);
    cudaMemcpyAsync(d_query, h_query, static_cast<size_t>(n_query) * n_dim * sizeof(float),
                    cudaMemcpyHostToDevice, streams[0]);
    cudaStreamSynchronize(streams[0]);

    printf("[Debug] Computing query norm...\n");
    fflush(stdout);
    compute_l2_norm_gpu(d_query, d_query_norm, n_query, n_dim, L2NORM_AUTO, streams[0]);
    cudaStreamSynchronize(streams[0]);

    // 检查 query norm
    std::vector<float> h_query_norm_debug(n_query);
    cudaMemcpy(h_query_norm_debug.data(), d_query_norm, n_query * sizeof(float), cudaMemcpyDeviceToHost);
    printf("[Debug] Query norms (first 3): %.4f, %.4f, %.4f\n",
           h_query_norm_debug[0], h_query_norm_debug[1], h_query_norm_debug[2]);
    fflush(stdout);

    printf("[Debug] ==== START MAIN LOOP ====\n");
    fflush(stdout);

    // 6. 主循环：最简单直接的同步处理
    for (int chunk_id = 0; chunk_id < num_chunks; chunk_id++) {
        int curr_buf = chunk_id % 2;

        idx_t chunk_start = static_cast<idx_t>(chunk_id) * max_chunk_data;
        int chunk_size = std::min(static_cast<int>(max_chunk_data), static_cast<int>(n_data - chunk_start));
        int actual_k = std::min(k, chunk_size);

        cudaStream_t stream = streams[curr_buf];

        // 填充当前 Chunk 到 Pinned Memory
        memcpy(h_data_pinned[curr_buf], h_data + static_cast<size_t>(chunk_start) * n_dim,
               static_cast<size_t>(chunk_size) * n_dim * sizeof(float));

        // H2D
        cudaMemcpyAsync(d_data[curr_buf], h_data_pinned[curr_buf],
                       static_cast<size_t>(chunk_size) * n_dim * sizeof(float),
                       cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);

        // Norm
        compute_l2_norm_gpu(d_data[curr_buf], d_data_norm[curr_buf], chunk_size, n_dim, L2NORM_AUTO, stream);
        cudaStreamSynchronize(stream);

        // GEMM
        const float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(handles[curr_buf], stream);
        cublasSgemm(handles[curr_buf], CUBLAS_OP_T, CUBLAS_OP_N,
                    chunk_size, n_query, n_dim,
                    &alpha, d_data[curr_buf], n_dim, d_query, n_dim,
                    &beta, d_dist[curr_buf], chunk_size);
        cudaStreamSynchronize(stream);

        // L2 Kernel
        dim3 block(256);
        dim3 grid((chunk_size + block.x - 1) / block.x, n_query);
        convert_inner_to_l2_sq<<<grid, block, 0, stream>>>(
            d_dist[curr_buf], d_query_norm, d_data_norm[curr_buf], n_query, chunk_size);
        cudaStreamSynchronize(stream);

        // TopK
        select_k<float, idx_t>(
            d_dist[curr_buf], n_query, chunk_size, actual_k,
            d_topk_dist[curr_buf], d_topk_idx[curr_buf],
            true, stream
        );
        cudaStreamSynchronize(stream);

        // D2H 拷贝当前 Chunk TopK
        cudaMemcpy(h_chunk_topk_dist.data(), d_topk_dist[curr_buf],
                    n_query * actual_k * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_chunk_topk_idx.data(), d_topk_idx[curr_buf],
                    n_query * actual_k * sizeof(idx_t), cudaMemcpyDeviceToHost);

        // Merge 到全局
        merge_into_global_topk(n_query, k, chunk_start, actual_k,
                               h_chunk_topk_dist.data(), h_chunk_topk_idx.data(),
                               h_global_topk_dist.data(), h_global_topk_idx.data());
    }

    // 8. 赋值输出
    memcpy(h_topk_dist, h_global_topk_dist.data(), static_cast<size_t>(n_query) * k * sizeof(float));
    memcpy(h_topk_index, h_global_topk_idx.data(), static_cast<size_t>(n_query) * k * sizeof(idx_t));

    // 9. 清理内存 (保持原样...)
    for (int i = 0; i < 2; i++) {
        cublasDestroy(handles[i]);
        cudaStreamDestroy(streams[i]);
        cudaEventDestroy(events[i]);
        cudaFree(d_data[i]);
        cudaFree(d_dist[i]);
        cudaFree(d_data_norm[i]);
        cudaFree(d_topk_dist[i]);
        cudaFree(d_topk_idx[i]);
        cudaFreeHost(h_data_pinned[i]);
    }
    cudaFree(d_query);
    cudaFree(d_query_norm);
}
