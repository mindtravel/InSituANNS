#include "search/ivfpq/stage/residual_pq_gpu.cuh"
#include "utils/check_cuda_error.cuh"
#include "utils/pch.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

namespace {

struct Args {
    int batch_size = 1;
    int nprobe = 1;
    int pq_m = 16;
    int pq_k = 256;
    int dim = 128;
    int local_k = 32;
    int thread_k = 8;
    int global_k = 32;
    int rounds = 20;
    int warmup = 5;
    int seed = 1234;
    std::vector<int> counts = {256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192};
};

static std::vector<int> parse_list(const char* s, std::vector<int> fallback) {
    if (!s || !*s) return fallback;
    std::vector<int> out;
    const char* p = s;
    while (*p) {
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end != p && v > 0) out.push_back((int)v);
        p = (*end == ',') ? end + 1 : end;
        if (!*end) break;
    }
    return out.empty() ? fallback : out;
}

static Args parse_args(int argc, char** argv) {
    Args a;
    if (argc > 1) a.batch_size = std::atoi(argv[1]);
    if (argc > 2) a.nprobe = std::atoi(argv[2]);
    if (argc > 3) a.rounds = std::atoi(argv[3]);
    if (argc > 4) a.counts = parse_list(argv[4], a.counts);
    a.batch_size = 1;
    a.nprobe = 1;
    a.rounds = std::max(1, a.rounds);
    a.warmup = std::max(1, std::min(a.warmup, a.rounds));
    a.global_k = std::min(a.global_k, a.local_k);
    return a;
}

template <typename T>
static T* upload(const std::vector<T>& h) {
    T* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

static float time_search_ms(
    const Args& a,
    const float* d_queries,
    const float* d_centroids,
    const idx_t* d_top_nprobe,
    const uint8_t* d_pq_codes,
    const long long* d_cluster_offsets,
    const int* d_cluster_counts,
    const float* d_codebook,
    int* d_probe_candidate_idx,
    float* d_probe_candidate_dist,
    int* d_global_candidate_idx,
    float* d_global_candidate_dist,
    cudaStream_t stream) {
    insituann::search::ResidualPQGpuSearchSpec spec;
    spec.topk = 10;
    spec.local_k = a.local_k;
    spec.thread_k = a.thread_k;
    spec.global_k = a.global_k;
    spec.pq_m = a.pq_m;
    spec.pq_k = a.pq_k;
    spec.impl = insituann::search::ResidualPQGpuImpl::Dense;

    for (int r = 0; r < a.warmup; ++r) {
        residual_pq_search_gpu(
            d_queries,
            d_centroids,
            d_top_nprobe,
            d_pq_codes,
            d_cluster_offsets,
            d_cluster_counts,
            d_codebook,
            a.batch_size,
            a.dim,
            a.nprobe,
            a.nprobe,
            spec,
            d_probe_candidate_idx,
            d_probe_candidate_dist,
            d_global_candidate_idx,
            d_global_candidate_dist,
            stream,
            nullptr);
    }
    CUDA_SYNC_CHECK(stream, "rpq balance crossover warmup");

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, stream));
    for (int r = 0; r < a.rounds; ++r) {
        residual_pq_search_gpu(
            d_queries,
            d_centroids,
            d_top_nprobe,
            d_pq_codes,
            d_cluster_offsets,
            d_cluster_counts,
            d_codebook,
            a.batch_size,
            a.dim,
            a.nprobe,
            a.nprobe,
            spec,
            d_probe_candidate_idx,
            d_probe_candidate_dist,
            d_global_candidate_idx,
            d_global_candidate_dist,
            stream,
            nullptr);
    }
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms / (float)a.rounds;
}

}  // namespace

int main(int argc, char** argv) {
    Args a = parse_args(argc, argv);
    CUDA_CHECK(cudaSetDevice(0));
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    std::mt19937 rng(a.seed);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> cdist(0, 255);

    std::vector<float> h_queries((size_t)a.batch_size * a.dim);
    std::vector<float> h_centroids((size_t)a.nprobe * a.dim);
    std::vector<float> h_codebook((size_t)a.pq_m * a.pq_k * 8);
    for (float& x : h_queries) x = fdist(rng);
    for (float& x : h_centroids) x = fdist(rng);
    for (float& x : h_codebook) x = fdist(rng) * 0.1f;

    std::vector<idx_t> h_top_nprobe((size_t)a.batch_size * a.nprobe);
    for (int q = 0; q < a.batch_size; ++q) {
        for (int p = 0; p < a.nprobe; ++p) {
            h_top_nprobe[(size_t)q * a.nprobe + p] = p;
        }
    }

    float* d_queries = upload(h_queries);
    float* d_centroids = upload(h_centroids);
    float* d_codebook = upload(h_codebook);
    idx_t* d_top_nprobe = upload(h_top_nprobe);

    std::cout << "[insituann:rpq_balance_crossover:env]"
              << " batch_size=" << a.batch_size
              << " nprobe=" << a.nprobe
              << " mode=dense_single_query_single_cluster"
              << " rounds=" << a.rounds
              << " local_k=" << a.local_k
              << " thread_k=" << a.thread_k
              << " global_k=" << a.global_k
              << std::endl;

    for (int count : a.counts) {
        const int n_clusters = a.nprobe;
        const size_t n_codes = (size_t)n_clusters * (size_t)count;
        const size_t candidate_count =
            (size_t)a.batch_size * (size_t)a.nprobe * (size_t)a.local_k;

        std::vector<int> h_counts(n_clusters, count);
        std::vector<long long> h_offsets((size_t)n_clusters + 1);
        for (int i = 0; i <= n_clusters; ++i) h_offsets[i] = (long long)i * count;
        std::vector<uint8_t> h_codes(n_codes * (size_t)a.pq_m);
        for (uint8_t& x : h_codes) x = static_cast<uint8_t>(cdist(rng));

        int* d_counts = upload(h_counts);
        long long* d_offsets = upload(h_offsets);
        uint8_t* d_codes = upload(h_codes);

        int* d_probe_candidate_idx = nullptr;
        float* d_probe_candidate_dist = nullptr;
        int* d_global_candidate_idx = nullptr;
        float* d_global_candidate_dist = nullptr;
        CUDA_CHECK(cudaMalloc(&d_probe_candidate_idx, candidate_count * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_probe_candidate_dist, candidate_count * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_global_candidate_idx, (size_t)a.batch_size * a.global_k * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_global_candidate_dist, (size_t)a.batch_size * a.global_k * sizeof(float)));

        const float dense_ms = time_search_ms(
            a,
            d_queries,
            d_centroids,
            d_top_nprobe,
            d_codes,
            d_offsets,
            d_counts,
            d_codebook,
            d_probe_candidate_idx,
            d_probe_candidate_dist,
            d_global_candidate_idx,
            d_global_candidate_dist,
            stream);

        std::cout << "[insituann:rpq_balance_crossover:variant]"
                  << " cluster_count=" << count
                  << " dense_ms=" << dense_ms
                  << std::endl;

        cudaFree(d_counts);
        cudaFree(d_offsets);
        cudaFree(d_codes);
        cudaFree(d_probe_candidate_idx);
        cudaFree(d_probe_candidate_dist);
        cudaFree(d_global_candidate_idx);
        cudaFree(d_global_candidate_dist);
    }

    cudaFree(d_queries);
    cudaFree(d_centroids);
    cudaFree(d_codebook);
    cudaFree(d_top_nprobe);
    cudaStreamDestroy(stream);
    return 0;
}
