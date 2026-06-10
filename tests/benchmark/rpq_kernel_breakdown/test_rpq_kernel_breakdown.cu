#include "search/ivfpq/stage/residual_pq_gpu_detail.cuh"
#include "utils/check_cuda_error.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

namespace {

using namespace insituann::search::rpq_detail;

struct Args {
    int count = 65536;
    int rounds = 20;
    int warmup = 5;
    int local_k = 32;
    int thread_k = 8;
    int seed = 1234;
};

template <typename T>
static T* device_alloc(size_t n) {
    T* ptr = nullptr;
    CUDA_CHECK(cudaMalloc(&ptr, sizeof(T) * n));
    return ptr;
}

template <typename T>
static T* upload_vector(const std::vector<T>& v) {
    T* ptr = device_alloc<T>(v.size());
    CUDA_CHECK(cudaMemcpy(ptr, v.data(), sizeof(T) * v.size(), cudaMemcpyHostToDevice));
    return ptr;
}

static Args parse_args(int argc, char** argv) {
    Args a;
    if (argc > 1) a.count = std::max(1, std::atoi(argv[1]));
    if (argc > 2) a.rounds = std::max(1, std::atoi(argv[2]));
    if (argc > 3) a.warmup = std::max(1, std::atoi(argv[3]));
    if (argc > 4) a.thread_k = std::max(1, std::atoi(argv[4]));
    return a;
}

template <int THREAD_K>
__global__ void rpq_rowmajor_adc_kernel(
    const float* __restrict__ lut_gmem,
    const uint8_t* __restrict__ pq_codes,
    int count,
    float* __restrict__ out_dist,
    int* __restrict__ out_idx)
{
    extern __shared__ float lut[];
    const int tid = threadIdx.x;
    for (int i = tid; i < kResidualPqLutElems; i += blockDim.x) {
        lut[i] = lut_gmem[i];
    }
    __syncthreads();

    float local_dist[THREAD_K];
    int local_idx[THREAD_K];
    init_topk_fixed<THREAD_K>(local_dist, local_idx);

    for (int row = tid; row < count; row += blockDim.x) {
        const float s = adc_lut<kResidualPqM>(lut, pq_codes, (size_t)row);
        insert_topk(s, row, THREAD_K, local_dist, local_idx);
    }

    float checksum = 0.0f;
    int checkidx = 0;
#pragma unroll
    for (int i = 0; i < THREAD_K; ++i) {
        checksum += local_dist[i];
        checkidx ^= local_idx[i];
    }
    if (tid == 0) {
        out_dist[0] = checksum;
        out_idx[0] = checkidx;
    }
}

template <int THREAD_K>
__global__ void rpq_rowmajor_code_only_kernel(
    const uint8_t* __restrict__ pq_codes,
    int count,
    float* __restrict__ out_dist,
    int* __restrict__ out_idx)
{
    const int tid = threadIdx.x;
    float local_dist[THREAD_K];
    int local_idx[THREAD_K];
    init_topk_fixed<THREAD_K>(local_dist, local_idx);

    for (int row = tid; row < count; row += blockDim.x) {
        const uint4 code = load_pq_code(pq_codes, (size_t)row);
        const uint8_t* c = reinterpret_cast<const uint8_t*>(&code);
        float s = 0.0f;
#pragma unroll
        for (int m = 0; m < kResidualPqM; ++m) {
            s += (float)c[m];
        }
        insert_topk(-s, row, THREAD_K, local_dist, local_idx);
    }

    float checksum = 0.0f;
    int checkidx = 0;
#pragma unroll
    for (int i = 0; i < THREAD_K; ++i) {
        checksum += local_dist[i];
        checkidx ^= local_idx[i];
    }
    if (tid == 0) {
        out_dist[0] = checksum;
        out_idx[0] = checkidx;
    }
}

template <int THREAD_K>
__global__ void rpq_rowmajor_lut_only_kernel(
    const float* __restrict__ lut_gmem,
    const uint8_t* __restrict__ probe_codes,
    int count,
    float* __restrict__ out_dist,
    int* __restrict__ out_idx)
{
    extern __shared__ float lut[];
    const int tid = threadIdx.x;
    for (int i = tid; i < kResidualPqLutElems; i += blockDim.x) {
        lut[i] = lut_gmem[i];
    }
    __syncthreads();

    float local_dist[THREAD_K];
    int local_idx[THREAD_K];
    init_topk_fixed<THREAD_K>(local_dist, local_idx);

    for (int row = tid; row < count; row += blockDim.x) {
        float s = 0.0f;
        const uint8_t* c = probe_codes + (size_t)row * kResidualPqM;
#pragma unroll
        for (int m = 0; m < kResidualPqM; ++m) {
            s += lut[m * kResidualPqLutStride + c[m]];
        }
        insert_topk(s, row, THREAD_K, local_dist, local_idx);
    }

    float checksum = 0.0f;
    int checkidx = 0;
#pragma unroll
    for (int i = 0; i < THREAD_K; ++i) {
        checksum += local_dist[i];
        checkidx ^= local_idx[i];
    }
    if (tid == 0) {
        out_dist[0] = checksum;
        out_idx[0] = checkidx;
    }
}

template <int THREAD_K>
__global__ void rpq_rowmajor_lut_only_gmem_kernel(
    const float* __restrict__ lut_gmem,
    const uint8_t* __restrict__ probe_codes,
    int count,
    float* __restrict__ out_dist,
    int* __restrict__ out_idx)
{
    const int tid = threadIdx.x;
    float local_dist[THREAD_K];
    int local_idx[THREAD_K];
    init_topk_fixed<THREAD_K>(local_dist, local_idx);

    for (int row = tid; row < count; row += blockDim.x) {
        float s = 0.0f;
        const uint8_t* c = probe_codes + (size_t)row * kResidualPqM;
#pragma unroll
        for (int m = 0; m < kResidualPqM; ++m) {
            s += __ldg(lut_gmem + m * kResidualPqLutStride + c[m]);
        }
        insert_topk(s, row, THREAD_K, local_dist, local_idx);
    }

    float checksum = 0.0f;
    int checkidx = 0;
#pragma unroll
    for (int i = 0; i < THREAD_K; ++i) {
        checksum += local_dist[i];
        checkidx ^= local_idx[i];
    }
    if (tid == 0) {
        out_dist[0] = checksum;
        out_idx[0] = checkidx;
    }
}

template <int THREAD_K>
__global__ void rpq_rowmajor_adc_barrier_kernel(
    const float* __restrict__ lut_gmem,
    const uint8_t* __restrict__ pq_codes,
    int count,
    float* __restrict__ out_dist,
    int* __restrict__ out_idx)
{
    extern __shared__ float lut[];
    const int tid = threadIdx.x;
    for (int i = tid; i < kResidualPqLutElems; i += blockDim.x) {
        lut[i] = lut_gmem[i];
    }
    __syncthreads();

    __shared__ float warp_dist[2 * 32];
    __shared__ int warp_idx[2 * 32];

    float local_dist[THREAD_K];
    int local_idx[THREAD_K];
    init_topk_fixed<THREAD_K>(local_dist, local_idx);

    for (int row = tid; row < count; row += blockDim.x) {
        const float s = adc_lut<kResidualPqM>(lut, pq_codes, (size_t)row);
        insert_topk(s, row, THREAD_K, local_dist, local_idx);
    }

    sort_thread_candidates_across_warp<THREAD_K>(local_dist, local_idx);
    write_warp_topk_from_sorted_thread_candidates<32, THREAD_K>(
        local_dist, local_idx, warp_dist, warp_idx);
    __syncwarp();
    __syncthreads();

    if (tid < 32) {
        write_block_topk_from_warp_candidates_linear<32, 2, 2>(
            warp_dist, warp_idx, 32, 0, out_dist, out_idx);
    }
}

template <int THREAD_K>
__global__ void rpq_rowmajor_adc_gmem_lut_kernel(
    const float* __restrict__ lut_gmem,
    const uint8_t* __restrict__ pq_codes,
    int count,
    float* __restrict__ out_dist,
    int* __restrict__ out_idx)
{
    const int tid = threadIdx.x;
    float local_dist[THREAD_K];
    int local_idx[THREAD_K];
    init_topk_fixed<THREAD_K>(local_dist, local_idx);

    for (int row = tid; row < count; row += blockDim.x) {
        const uint4 code = load_pq_code(pq_codes, (size_t)row);
        const auto* c = reinterpret_cast<const uint8_t*>(&code);
        float s0 = 0.0f;
        float s1 = 0.0f;
        float s2 = 0.0f;
        float s3 = 0.0f;
#pragma unroll
        for (int m = 0; m < kResidualPqM; m += 4) {
            s0 += __ldg(lut_gmem + (m + 0) * kResidualPqLutStride + c[m + 0]);
            s1 += __ldg(lut_gmem + (m + 1) * kResidualPqLutStride + c[m + 1]);
            s2 += __ldg(lut_gmem + (m + 2) * kResidualPqLutStride + c[m + 2]);
            s3 += __ldg(lut_gmem + (m + 3) * kResidualPqLutStride + c[m + 3]);
        }
        insert_topk((s0 + s1) + (s2 + s3), row, THREAD_K, local_dist, local_idx);
    }

    float checksum = 0.0f;
    int checkidx = 0;
#pragma unroll
    for (int i = 0; i < THREAD_K; ++i) {
        checksum += local_dist[i];
        checkidx ^= local_idx[i];
    }
    if (tid == 0) {
        out_dist[0] = checksum;
        out_idx[0] = checkidx;
    }
}

template <int THREAD_K>
__global__ void rpq_aosoa32_adc_kernel(
    const float* __restrict__ lut_gmem,
    const uint8_t* __restrict__ pq_codes_aosoa,
    int count,
    float* __restrict__ out_dist,
    int* __restrict__ out_idx)
{
    constexpr int kTile = 32;
    extern __shared__ float lut[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int warps_per_block = blockDim.x >> 5;

    for (int i = tid; i < kResidualPqLutElems; i += blockDim.x) {
        lut[i] = lut_gmem[i];
    }
    __syncthreads();

    float local_dist[THREAD_K];
    int local_idx[THREAD_K];
    init_topk_fixed<THREAD_K>(local_dist, local_idx);

    const int groups = (count + kTile - 1) / kTile;
    for (int g = warp_id; g < groups; g += warps_per_block) {
        const int row = g * kTile + lane;
        float s = 0.0f;
        const uint8_t* group_base = pq_codes_aosoa + (size_t)g * kResidualPqM * kTile + lane;
#pragma unroll
        for (int m = 0; m < kResidualPqM; ++m) {
            const uint8_t code = group_base[m * kTile];
            s += lut[m * kResidualPqLutStride + code];
        }
        if (row < count) {
            insert_topk(s, row, THREAD_K, local_dist, local_idx);
        }
    }

    float checksum = 0.0f;
    int checkidx = 0;
#pragma unroll
    for (int i = 0; i < THREAD_K; ++i) {
        checksum += local_dist[i];
        checkidx ^= local_idx[i];
    }
    if (tid == 0) {
        out_dist[0] = checksum;
        out_idx[0] = checkidx;
    }
}

template <int LOCAL_K, int WARPS_PER_BLOCK, int ITEMS_PER_LANE>
__global__ void rpq_merge_only_kernel(
    const float* __restrict__ warp_dist_in,
    const int* __restrict__ warp_idx_in,
    float* __restrict__ candidate_dist,
    int* __restrict__ candidate_idx)
{
    __shared__ float warp_dist[WARPS_PER_BLOCK * LOCAL_K];
    __shared__ int warp_idx[WARPS_PER_BLOCK * LOCAL_K];
    const int tid = threadIdx.x;
    for (int i = tid; i < WARPS_PER_BLOCK * LOCAL_K; i += blockDim.x) {
        warp_dist[i] = warp_dist_in[i];
        warp_idx[i] = warp_idx_in[i];
    }
    __syncthreads();
    if (tid < 32) {
        write_block_topk_from_warp_candidates_linear<LOCAL_K, WARPS_PER_BLOCK, ITEMS_PER_LANE>(
            warp_dist, warp_idx, LOCAL_K, 0, candidate_dist, candidate_idx);
    }
}

template <typename F>
static float time_kernel_ms(F launch, int warmup, int rounds) {
    for (int i = 0; i < warmup; ++i) launch();
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < rounds; ++i) launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms / (float)rounds;
}

}  // namespace

int main(int argc, char** argv) {
    const Args a = parse_args(argc, argv);
    CUDA_CHECK(cudaSetDevice(0));

    constexpr int kBlockThreads = 64;
    constexpr int kWarpsPerBlock = 2;
    constexpr int kItemsPerLane = 2;
    const size_t lut_shmem = (size_t)kResidualPqLutElems * sizeof(float);

    std::mt19937 rng(a.seed);
    std::uniform_real_distribution<float> fdist(0.0f, 1.0f);
    std::uniform_int_distribution<int> cdist(0, 255);

    std::vector<float> h_lut(kResidualPqLutElems);
    std::vector<uint8_t> h_codes((size_t)a.count * kResidualPqM);
    std::vector<uint8_t> h_probe_codes((size_t)a.count * kResidualPqM);
    std::vector<uint8_t> h_codes_aosoa((size_t)((a.count + 31) / 32) * kResidualPqM * 32, 0);
    std::vector<float> h_warp_dist(kWarpsPerBlock * a.local_k);
    std::vector<int> h_warp_idx(kWarpsPerBlock * a.local_k);

    for (float& x : h_lut) x = fdist(rng);
    for (uint8_t& x : h_codes) x = (uint8_t)cdist(rng);
    for (uint8_t& x : h_probe_codes) x = (uint8_t)cdist(rng);
    for (int row = 0; row < a.count; ++row) {
        const int g = row / 32;
        const int lane = row % 32;
        for (int m = 0; m < kResidualPqM; ++m) {
            h_codes_aosoa[(size_t)g * kResidualPqM * 32 + (size_t)m * 32 + lane] =
                h_codes[(size_t)row * kResidualPqM + m];
        }
    }
    for (int w = 0; w < kWarpsPerBlock; ++w) {
        for (int i = 0; i < a.local_k; ++i) {
            h_warp_dist[(size_t)w * a.local_k + i] = (float)(i + w * a.local_k);
            h_warp_idx[(size_t)w * a.local_k + i] = i + w * a.local_k;
        }
    }

    float* d_lut = upload_vector(h_lut);
    uint8_t* d_codes = upload_vector(h_codes);
    uint8_t* d_probe_codes = upload_vector(h_probe_codes);
    uint8_t* d_codes_aosoa = upload_vector(h_codes_aosoa);
    float* d_warp_dist = upload_vector(h_warp_dist);
    int* d_warp_idx = upload_vector(h_warp_idx);
    float* d_out_dist = device_alloc<float>(a.local_k);
    int* d_out_idx = device_alloc<int>(a.local_k);

    const float rowmajor_code_only_ms = time_kernel_ms(
        [&]() {
            if (a.thread_k <= 2) {
                rpq_rowmajor_code_only_kernel<2><<<1, kBlockThreads>>>(
                    d_codes, a.count, d_out_dist, d_out_idx);
            } else if (a.thread_k <= 4) {
                rpq_rowmajor_code_only_kernel<4><<<1, kBlockThreads>>>(
                    d_codes, a.count, d_out_dist, d_out_idx);
            } else if (a.thread_k <= 8) {
                rpq_rowmajor_code_only_kernel<8><<<1, kBlockThreads>>>(
                    d_codes, a.count, d_out_dist, d_out_idx);
            } else {
                rpq_rowmajor_code_only_kernel<16><<<1, kBlockThreads>>>(
                    d_codes, a.count, d_out_dist, d_out_idx);
            }
        },
        a.warmup,
        a.rounds);
    CUDA_CHECK(cudaDeviceSynchronize());

    float rowmajor_code_only_checksum = 0.0f;
    int rowmajor_code_only_checkidx = 0;
    CUDA_CHECK(cudaMemcpy(
        &rowmajor_code_only_checksum, d_out_dist, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        &rowmajor_code_only_checkidx, d_out_idx, sizeof(int), cudaMemcpyDeviceToHost));

    const float rowmajor_lut_only_ms = time_kernel_ms(
        [&]() {
            if (a.thread_k <= 2) {
                rpq_rowmajor_lut_only_kernel<2><<<1, kBlockThreads, lut_shmem>>>(
                    d_lut, d_probe_codes, a.count, d_out_dist, d_out_idx);
            } else if (a.thread_k <= 4) {
                rpq_rowmajor_lut_only_kernel<4><<<1, kBlockThreads, lut_shmem>>>(
                    d_lut, d_probe_codes, a.count, d_out_dist, d_out_idx);
            } else if (a.thread_k <= 8) {
                rpq_rowmajor_lut_only_kernel<8><<<1, kBlockThreads, lut_shmem>>>(
                    d_lut, d_probe_codes, a.count, d_out_dist, d_out_idx);
            } else {
                rpq_rowmajor_lut_only_kernel<16><<<1, kBlockThreads, lut_shmem>>>(
                    d_lut, d_probe_codes, a.count, d_out_dist, d_out_idx);
            }
        },
        a.warmup,
        a.rounds);
    CUDA_CHECK(cudaDeviceSynchronize());

    float rowmajor_lut_only_checksum = 0.0f;
    int rowmajor_lut_only_checkidx = 0;
    CUDA_CHECK(cudaMemcpy(
        &rowmajor_lut_only_checksum, d_out_dist, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        &rowmajor_lut_only_checkidx, d_out_idx, sizeof(int), cudaMemcpyDeviceToHost));

    const float rowmajor_lut_only_gmem_ms = time_kernel_ms(
        [&]() {
            if (a.thread_k <= 2) {
                rpq_rowmajor_lut_only_gmem_kernel<2><<<1, kBlockThreads>>>(
                    d_lut, d_probe_codes, a.count, d_out_dist, d_out_idx);
            } else if (a.thread_k <= 4) {
                rpq_rowmajor_lut_only_gmem_kernel<4><<<1, kBlockThreads>>>(
                    d_lut, d_probe_codes, a.count, d_out_dist, d_out_idx);
            } else if (a.thread_k <= 8) {
                rpq_rowmajor_lut_only_gmem_kernel<8><<<1, kBlockThreads>>>(
                    d_lut, d_probe_codes, a.count, d_out_dist, d_out_idx);
            } else {
                rpq_rowmajor_lut_only_gmem_kernel<16><<<1, kBlockThreads>>>(
                    d_lut, d_probe_codes, a.count, d_out_dist, d_out_idx);
            }
        },
        a.warmup,
        a.rounds);
    CUDA_CHECK(cudaDeviceSynchronize());

    float rowmajor_lut_only_gmem_checksum = 0.0f;
    int rowmajor_lut_only_gmem_checkidx = 0;
    CUDA_CHECK(cudaMemcpy(
        &rowmajor_lut_only_gmem_checksum, d_out_dist, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        &rowmajor_lut_only_gmem_checkidx, d_out_idx, sizeof(int), cudaMemcpyDeviceToHost));

    const float rowmajor_ms = time_kernel_ms(
        [&]() {
            if (a.thread_k <= 2) {
                rpq_rowmajor_adc_kernel<2><<<1, kBlockThreads, lut_shmem>>>(
                    d_lut, d_codes, a.count, d_out_dist, d_out_idx);
            } else if (a.thread_k <= 4) {
                rpq_rowmajor_adc_kernel<4><<<1, kBlockThreads, lut_shmem>>>(
                    d_lut, d_codes, a.count, d_out_dist, d_out_idx);
            } else if (a.thread_k <= 8) {
                rpq_rowmajor_adc_kernel<8><<<1, kBlockThreads, lut_shmem>>>(
                    d_lut, d_codes, a.count, d_out_dist, d_out_idx);
            } else {
                rpq_rowmajor_adc_kernel<16><<<1, kBlockThreads, lut_shmem>>>(
                    d_lut, d_codes, a.count, d_out_dist, d_out_idx);
            }
        },
        a.warmup,
        a.rounds);
    CUDA_CHECK(cudaDeviceSynchronize());

    float rowmajor_checksum = 0.0f;
    int rowmajor_checkidx = 0;
    CUDA_CHECK(cudaMemcpy(&rowmajor_checksum, d_out_dist, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&rowmajor_checkidx, d_out_idx, sizeof(int), cudaMemcpyDeviceToHost));

    const float rowmajor_gmem_lut_ms = time_kernel_ms(
        [&]() {
            if (a.thread_k <= 2) {
                rpq_rowmajor_adc_gmem_lut_kernel<2><<<1, kBlockThreads>>>(
                    d_lut, d_codes, a.count, d_out_dist, d_out_idx);
            } else if (a.thread_k <= 4) {
                rpq_rowmajor_adc_gmem_lut_kernel<4><<<1, kBlockThreads>>>(
                    d_lut, d_codes, a.count, d_out_dist, d_out_idx);
            } else if (a.thread_k <= 8) {
                rpq_rowmajor_adc_gmem_lut_kernel<8><<<1, kBlockThreads>>>(
                    d_lut, d_codes, a.count, d_out_dist, d_out_idx);
            } else {
                rpq_rowmajor_adc_gmem_lut_kernel<16><<<1, kBlockThreads>>>(
                    d_lut, d_codes, a.count, d_out_dist, d_out_idx);
            }
        },
        a.warmup,
        a.rounds);
    CUDA_CHECK(cudaDeviceSynchronize());

    float rowmajor_gmem_lut_checksum = 0.0f;
    int rowmajor_gmem_lut_checkidx = 0;
    CUDA_CHECK(cudaMemcpy(
        &rowmajor_gmem_lut_checksum, d_out_dist, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        &rowmajor_gmem_lut_checkidx, d_out_idx, sizeof(int), cudaMemcpyDeviceToHost));

    const float rowmajor_barrier_ms = time_kernel_ms(
        [&]() {
            if (a.thread_k <= 2) {
                rpq_rowmajor_adc_barrier_kernel<2><<<1, kBlockThreads, lut_shmem>>>(
                    d_lut, d_codes, a.count, d_out_dist, d_out_idx);
            } else if (a.thread_k <= 4) {
                rpq_rowmajor_adc_barrier_kernel<4><<<1, kBlockThreads, lut_shmem>>>(
                    d_lut, d_codes, a.count, d_out_dist, d_out_idx);
            } else if (a.thread_k <= 8) {
                rpq_rowmajor_adc_barrier_kernel<8><<<1, kBlockThreads, lut_shmem>>>(
                    d_lut, d_codes, a.count, d_out_dist, d_out_idx);
            } else {
                rpq_rowmajor_adc_barrier_kernel<16><<<1, kBlockThreads, lut_shmem>>>(
                    d_lut, d_codes, a.count, d_out_dist, d_out_idx);
            }
        },
        a.warmup,
        a.rounds);
    CUDA_CHECK(cudaDeviceSynchronize());

    float rowmajor_barrier_checksum = 0.0f;
    int rowmajor_barrier_checkidx = 0;
    CUDA_CHECK(cudaMemcpy(
        &rowmajor_barrier_checksum, d_out_dist, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        &rowmajor_barrier_checkidx, d_out_idx, sizeof(int), cudaMemcpyDeviceToHost));

    const float aosoa_ms = time_kernel_ms(
        [&]() {
            if (a.thread_k <= 2) {
                rpq_aosoa32_adc_kernel<2><<<1, kBlockThreads, lut_shmem>>>(
                    d_lut, d_codes_aosoa, a.count, d_out_dist, d_out_idx);
            } else if (a.thread_k <= 4) {
                rpq_aosoa32_adc_kernel<4><<<1, kBlockThreads, lut_shmem>>>(
                    d_lut, d_codes_aosoa, a.count, d_out_dist, d_out_idx);
            } else if (a.thread_k <= 8) {
                rpq_aosoa32_adc_kernel<8><<<1, kBlockThreads, lut_shmem>>>(
                    d_lut, d_codes_aosoa, a.count, d_out_dist, d_out_idx);
            } else {
                rpq_aosoa32_adc_kernel<16><<<1, kBlockThreads, lut_shmem>>>(
                    d_lut, d_codes_aosoa, a.count, d_out_dist, d_out_idx);
            }
        },
        a.warmup,
        a.rounds);
    CUDA_CHECK(cudaDeviceSynchronize());

    float aosoa_checksum = 0.0f;
    int aosoa_checkidx = 0;
    CUDA_CHECK(cudaMemcpy(&aosoa_checksum, d_out_dist, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&aosoa_checkidx, d_out_idx, sizeof(int), cudaMemcpyDeviceToHost));

    const float merge_ms = time_kernel_ms(
        [&]() {
            rpq_merge_only_kernel<32, kWarpsPerBlock, kItemsPerLane>
                <<<1, kBlockThreads>>>(d_warp_dist, d_warp_idx, d_out_dist, d_out_idx);
        },
        a.warmup,
        a.rounds);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_merge_dist(a.local_k);
    std::vector<int> h_merge_idx(a.local_k);
    CUDA_CHECK(cudaMemcpy(
        h_merge_dist.data(), d_out_dist, sizeof(float) * a.local_k, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        h_merge_idx.data(), d_out_idx, sizeof(int) * a.local_k, cudaMemcpyDeviceToHost));

    const double rowmajor_mvec_per_s = (double)a.count / (rowmajor_ms * 1.0e-3) / 1.0e6;
    const double aosoa_mvec_per_s = (double)a.count / (aosoa_ms * 1.0e-3) / 1.0e6;
    const double rowmajor_code_only_mvec_per_s =
        (double)a.count / (rowmajor_code_only_ms * 1.0e-3) / 1.0e6;
    const double rowmajor_lut_only_mvec_per_s =
        (double)a.count / (rowmajor_lut_only_ms * 1.0e-3) / 1.0e6;
    const double rowmajor_lut_only_gmem_mvec_per_s =
        (double)a.count / (rowmajor_lut_only_gmem_ms * 1.0e-3) / 1.0e6;
    const double rowmajor_barrier_mvec_per_s =
        (double)a.count / (rowmajor_barrier_ms * 1.0e-3) / 1.0e6;
    const double rowmajor_gmem_lut_mvec_per_s =
        (double)a.count / (rowmajor_gmem_lut_ms * 1.0e-3) / 1.0e6;

    std::cout << "[insituann:rpq_kernel_breakdown:summary]"
              << " kind=rowmajor_lut_only"
              << " count=" << a.count
              << " thread_k=" << a.thread_k
              << " block_threads=" << kBlockThreads
              << " ms=" << rowmajor_lut_only_ms
              << " mvec_per_s=" << rowmajor_lut_only_mvec_per_s
              << " checksum=" << rowmajor_lut_only_checksum
              << " checkidx=" << rowmajor_lut_only_checkidx
              << std::endl;

    std::cout << "[insituann:rpq_kernel_breakdown:summary]"
              << " kind=rowmajor_lut_only_gmem"
              << " count=" << a.count
              << " thread_k=" << a.thread_k
              << " block_threads=" << kBlockThreads
              << " ms=" << rowmajor_lut_only_gmem_ms
              << " mvec_per_s=" << rowmajor_lut_only_gmem_mvec_per_s
              << " shared_vs_gmem=" << (rowmajor_lut_only_ms / rowmajor_lut_only_gmem_ms)
              << " checksum=" << rowmajor_lut_only_gmem_checksum
              << " checkidx=" << rowmajor_lut_only_gmem_checkidx
              << std::endl;

    std::cout << "[insituann:rpq_kernel_breakdown:summary]"
              << " kind=rowmajor_adc"
              << " count=" << a.count
              << " thread_k=" << a.thread_k
              << " block_threads=" << kBlockThreads
              << " ms=" << rowmajor_ms
              << " mvec_per_s=" << rowmajor_mvec_per_s
              << " checksum=" << rowmajor_checksum
              << " checkidx=" << rowmajor_checkidx
              << std::endl;

    std::cout << "[insituann:rpq_kernel_breakdown:summary]"
              << " kind=rowmajor_adc_gmem_lut"
              << " count=" << a.count
              << " thread_k=" << a.thread_k
              << " block_threads=" << kBlockThreads
              << " ms=" << rowmajor_gmem_lut_ms
              << " mvec_per_s=" << rowmajor_gmem_lut_mvec_per_s
              << " shared_vs_gmem=" << (rowmajor_ms / rowmajor_gmem_lut_ms)
              << " checksum=" << rowmajor_gmem_lut_checksum
              << " checkidx=" << rowmajor_gmem_lut_checkidx
              << std::endl;

    std::cout << "[insituann:rpq_kernel_breakdown:summary]"
              << " kind=compare"
              << " count=" << a.count
              << " thread_k=" << a.thread_k
              << " lut_shared_vs_gmem=" << (rowmajor_lut_only_ms / rowmajor_lut_only_gmem_ms)
              << " adc_shared_vs_gmem=" << (rowmajor_ms / rowmajor_gmem_lut_ms)
              << " code_only_ms=" << rowmajor_code_only_ms
              << " barrier_over_adc=" << (rowmajor_barrier_ms / rowmajor_ms)
              << " rowmajor_vs_aosoa=" << (rowmajor_ms / aosoa_ms)
              << " merge_ms=" << merge_ms
              << std::endl;

    CUDA_CHECK(cudaFree(d_lut));
    CUDA_CHECK(cudaFree(d_codes));
    CUDA_CHECK(cudaFree(d_probe_codes));
    CUDA_CHECK(cudaFree(d_codes_aosoa));
    CUDA_CHECK(cudaFree(d_warp_dist));
    CUDA_CHECK(cudaFree(d_warp_idx));
    CUDA_CHECK(cudaFree(d_out_dist));
    CUDA_CHECK(cudaFree(d_out_idx));
    return 0;
}
