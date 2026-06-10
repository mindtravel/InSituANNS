#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "search/kernels/coarse/topk/coarse_l2_tile_topk.cuh"
#include "search/kernels/coarse/fusion/fusion_dist_topk.cuh"
#include <raft/core/resources.hpp>
#include "utils/pch.h"

namespace {

#define CUDA_CHECK_LOCAL(expr) do { \
    cudaError_t err__ = (expr); \
    if (err__ != cudaSuccess) { \
        std::cerr << "CUDA error: " << cudaGetErrorString(err__) \
                  << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        std::exit(2); \
    } \
} while (0)

std::vector<int> parse_ints(const std::string& s, const std::vector<int>& defaults) {
    if (s.empty() || s == "default" || s == "all") return defaults;
    std::vector<int> out;
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t comma = s.find(',', pos);
        std::string token = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (!token.empty()) out.push_back(std::stoi(token));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out.empty() ? defaults : out;
}

double elapsed_ms(cudaEvent_t start, cudaEvent_t stop) {
    float ms = 0.0f;
    CUDA_CHECK_LOCAL(cudaEventElapsedTime(&ms, start, stop));
    return static_cast<double>(ms);
}

uint64_t checksum_indices(const std::vector<idx_t>& idx) {
    uint64_t h = 1469598103934665603ull;
    for (idx_t v : idx) {
        h ^= static_cast<uint64_t>(v + 0x9e3779b97f4a7c15ull);
        h *= 1099511628211ull;
    }
    return h;
}

struct Result {
    std::string algo;
    int batch = 0;
    int nlist = 0;
    int nprobe = 0;
    double ms = 0.0;
    double min_ms = 0.0;
    int repeats = 0;
    uint64_t checksum = 0;
};

__global__ void init_rowwise_index_kernel(idx_t* index, int batch, int len) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(batch) * len;
    if (tid < total) {
        index[tid] = static_cast<idx_t>(tid % len);
    }
}

Result run_once(
    const std::string& algo,
    const float* d_inner,
    const float* d_qnorm,
    const float* d_cnorm,
    int batch,
    int nlist,
    int nprobe,
    float* d_out_dist,
    idx_t* d_out_idx,
    float* d_scratch_dist,
    idx_t* d_scratch_idx,
    idx_t* d_index,
    cudaStream_t stream,
    raft::resources* cuvs_res)
{
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CUDA_CHECK_LOCAL(cudaEventCreate(&start));
    CUDA_CHECK_LOCAL(cudaEventCreate(&stop));

    CUDA_CHECK_LOCAL(cudaEventRecord(start, stream));
    bool ok = true;
    if (algo == "warpsort") {
        cudaError_t err = insituann::fusion_dist_topk_warpsort::fusion_l2_topk_warpsort<float, idx_t>(
            d_qnorm, d_cnorm, d_inner, batch, nlist, nprobe,
            d_out_dist, d_out_idx, true, stream, nullptr);
        CUDA_CHECK_LOCAL(err);
    } else if (algo == "tile") {
        ok = insituann::coarse::l2_tile_topk_heap(
            d_inner, d_qnorm, d_cnorm, batch, nlist, nprobe,
            d_out_dist, d_out_idx, d_scratch_dist, d_scratch_idx, stream);
    } else if (algo == "cub_tile") {
        ok = insituann::coarse::l2_tile_topk_cub(
            d_inner, d_qnorm, d_cnorm, batch, nlist, nprobe,
            d_out_dist, d_out_idx, d_scratch_dist, d_scratch_idx, stream);
    } else if (algo == "cuvs") {
        cudaError_t err = insituann::fusion_dist_topk_cuvs::fusion_l2_topk_cuvs<float, idx_t>(
            d_qnorm, d_cnorm, d_inner, d_index, batch, nlist, nprobe,
            d_out_dist, d_out_idx, true, stream, cuvs_res);
        CUDA_CHECK_LOCAL(err);
    } else {
        std::cerr << "unknown algo: " << algo << std::endl;
        std::exit(2);
    }
    if (!ok) {
        Result r;
        r.algo = algo;
        r.batch = batch;
        r.nlist = nlist;
        r.nprobe = nprobe;
        r.ms = -1.0;
        return r;
    }
    CUDA_CHECK_LOCAL(cudaEventRecord(stop, stream));
    CUDA_CHECK_LOCAL(cudaEventSynchronize(stop));
    CUDA_CHECK_LOCAL(cudaGetLastError());

    std::vector<idx_t> h_idx(static_cast<size_t>(batch) * nprobe);
    CUDA_CHECK_LOCAL(cudaMemcpy(h_idx.data(), d_out_idx, h_idx.size() * sizeof(idx_t), cudaMemcpyDeviceToHost));

    Result r;
    r.algo = algo;
    r.batch = batch;
    r.nlist = nlist;
    r.nprobe = nprobe;
    r.ms = elapsed_ms(start, stop);
    r.checksum = checksum_indices(h_idx);

    CUDA_CHECK_LOCAL(cudaEventDestroy(start));
    CUDA_CHECK_LOCAL(cudaEventDestroy(stop));
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    const int nlist = argc > 1 ? std::stoi(argv[1]) : 131072;
    const std::vector<int> batches = parse_ints(argc > 2 ? argv[2] : "", {8, 32, 256});
    const std::vector<int> nprobes = parse_ints(argc > 3 ? argv[3] : "", {16, 32, 64, 128, 256, 512, 1024, 1536, 2048});
    const std::vector<int> repeats_vec = parse_ints(argc > 4 ? argv[4] : "", {5});
    const int repeats = repeats_vec.empty() ? 5 : repeats_vec.front();
    const std::vector<std::string> algos = {"warpsort", "tile", "cub_tile", "cuvs"};

    int max_batch = *std::max_element(batches.begin(), batches.end());
    int max_k = *std::max_element(nprobes.begin(), nprobes.end());

    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> h_inner(static_cast<size_t>(max_batch) * nlist);
    std::vector<float> h_qnorm(max_batch);
    std::vector<float> h_cnorm(nlist);
    for (float& v : h_inner) v = dist(rng);
    for (float& v : h_qnorm) v = 1.0f + 0.1f * dist(rng);
    for (float& v : h_cnorm) v = 1.0f + 0.1f * dist(rng);

    float* d_inner = nullptr;
    float* d_qnorm = nullptr;
    float* d_cnorm = nullptr;
    float* d_out_dist = nullptr;
    idx_t* d_out_idx = nullptr;
    float* d_scratch_dist = nullptr;
    idx_t* d_scratch_idx = nullptr;
    idx_t* d_index = nullptr;
    CUDA_CHECK_LOCAL(cudaMalloc(&d_inner, h_inner.size() * sizeof(float)));
    CUDA_CHECK_LOCAL(cudaMalloc(&d_qnorm, h_qnorm.size() * sizeof(float)));
    CUDA_CHECK_LOCAL(cudaMalloc(&d_cnorm, h_cnorm.size() * sizeof(float)));
    CUDA_CHECK_LOCAL(cudaMalloc(&d_out_dist, static_cast<size_t>(max_batch) * max_k * sizeof(float)));
    CUDA_CHECK_LOCAL(cudaMalloc(&d_out_idx, static_cast<size_t>(max_batch) * max_k * sizeof(idx_t)));
    CUDA_CHECK_LOCAL(cudaMalloc(&d_index, static_cast<size_t>(max_batch) * nlist * sizeof(idx_t)));
    CUDA_CHECK_LOCAL(cudaMemcpy(d_inner, h_inner.data(), h_inner.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK_LOCAL(cudaMemcpy(d_qnorm, h_qnorm.data(), h_qnorm.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK_LOCAL(cudaMemcpy(d_cnorm, h_cnorm.data(), h_cnorm.size() * sizeof(float), cudaMemcpyHostToDevice));
    init_rowwise_index_kernel<<<(static_cast<size_t>(max_batch) * nlist + 255) / 256, 256>>>(d_index, max_batch, nlist);
    CUDA_CHECK_LOCAL(cudaGetLastError());

    size_t scratch = std::max(
        insituann::coarse::l2_tile_topk_heap_scratch_elements(max_batch, nlist, std::min(max_k, 32)),
        insituann::coarse::l2_tile_topk_cub_scratch_elements(max_batch, nlist, max_k));
    CUDA_CHECK_LOCAL(cudaMalloc(&d_scratch_dist, scratch * sizeof(float)));
    CUDA_CHECK_LOCAL(cudaMalloc(&d_scratch_idx, scratch * sizeof(idx_t)));

    cudaStream_t stream = nullptr;
    CUDA_CHECK_LOCAL(cudaStreamCreate(&stream));
    raft::resources cuvs_res;

    std::cout << "algo,batch_size,nlist,nprobe,ms_avg,ms_min,repeats,batches_per_s,checksum,status\n";
    for (int batch : batches) {
        for (int nprobe : nprobes) {
            for (const auto& algo : algos) {
                if (algo == "warpsort" && nprobe > 256) {
                    std::cout << algo << ',' << batch << ',' << nlist << ',' << nprobe
                              << ",-1,-1,0,0,0,unsupported\n";
                    continue;
                }
                if (algo == "tile" && nprobe > 32) {
                    std::cout << algo << ',' << batch << ',' << nlist << ',' << nprobe
                              << ",-1,-1,0,0,0,unsupported\n";
                    continue;
                }
                if (algo == "cub_tile" && nprobe > insituann::coarse::kCoarseL2TileTopKMaxK) {
                    std::cout << algo << ',' << batch << ',' << nlist << ',' << nprobe
                              << ",-1,-1,0,0,0,unsupported\n";
                    continue;
                }
                Result result;
                result.algo = algo;
                result.batch = batch;
                result.nlist = nlist;
                result.nprobe = nprobe;
                result.min_ms = 1e100;
                double sum_ms = 0.0;
                bool ok = true;
                for (int rep = 0; rep < repeats; ++rep) {
                    Result r = run_once(algo, d_inner, d_qnorm, d_cnorm, batch, nlist, nprobe,
                                        d_out_dist, d_out_idx, d_scratch_dist, d_scratch_idx,
                                        d_index, stream, &cuvs_res);
                    if (r.ms < 0) { ok = false; break; }
                    sum_ms += r.ms;
                    if (r.ms < result.min_ms) result.min_ms = r.ms;
                    result.checksum = r.checksum;
                    result.repeats += 1;
                }
                if (!ok || result.repeats == 0) {
                    std::cout << algo << ',' << batch << ',' << nlist << ',' << nprobe
                              << ",-1,-1,0,0,0,unsupported\n";
                } else {
                    result.ms = sum_ms / static_cast<double>(result.repeats);
                    const double batches_per_s = result.ms > 0.0 ? 1000.0 / result.ms : 0.0;
                    std::cout << result.algo << ',' << result.batch << ',' << result.nlist << ',' << result.nprobe
                              << ',' << result.ms << ',' << result.min_ms << ',' << result.repeats
                              << ',' << batches_per_s << ',' << result.checksum << ",ok\n";
                }
            }
        }
    }

    CUDA_CHECK_LOCAL(cudaStreamDestroy(stream));
    CUDA_CHECK_LOCAL(cudaFree(d_inner));
    CUDA_CHECK_LOCAL(cudaFree(d_qnorm));
    CUDA_CHECK_LOCAL(cudaFree(d_cnorm));
    CUDA_CHECK_LOCAL(cudaFree(d_out_dist));
    CUDA_CHECK_LOCAL(cudaFree(d_out_idx));
    CUDA_CHECK_LOCAL(cudaFree(d_index));
    CUDA_CHECK_LOCAL(cudaFree(d_scratch_dist));
    CUDA_CHECK_LOCAL(cudaFree(d_scratch_idx));
    return 0;
}
