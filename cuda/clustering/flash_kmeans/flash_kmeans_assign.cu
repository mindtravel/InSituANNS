#include "clustering/flash_kmeans/flash_kmeans_assign.cuh"
#include "clustering/flash_kmeans/flash_kmeans_assign_kernel.cuh"
#include "clustering/flash_kmeans/flash_kmeans_assign_v2_kernel.cuh"
#include "clustering/flash_kmeans/flash_kmeans_assign_v6.cuh"
#include "clustering/flash_kmeans/flash_kmeans_assign_v7.cuh"
#include "clustering/flash_kmeans/flash_kmeans_assign_v8.cuh"
#include "clustering/flash_kmeans/flash_kmeans_assign_v9.cuh"
#include "utils/check_cuda_error.cuh"

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"

#include <iostream>
#include <limits>

namespace insituann {
namespace clustering {
namespace kmeans {

namespace {

int next_pow2_at_least_one(int v) {
    int out = 1;
    while (out < v) out <<= 1;
    return out;
}

int flash_assign_pad_d(int dim) {
    const int pow2 = next_pow2_at_least_one(dim);
    return pow2 < 16 ? 16 : pow2;
}

__global__ void flash_assign_l2_norm_kernel(
    const float* __restrict__ values,
    int rows,
    int dim,
    float* __restrict__ norm2)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= rows) return;

    __shared__ float smem[256];
    float sum = 0.0f;
    const float* v = values + (size_t)row * dim;
    for (int d = tid; d < dim; d += blockDim.x) {
        const float x = v[d];
        sum += x * x;
    }
    smem[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    if (tid == 0) norm2[row] = smem[0];
}

__global__ void init_packed_partials_kernel(
    unsigned long long* partial,
    size_t count)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        partial[i] = 0x7f7fffffull << 32;
    }
}

__global__ void final_min_from_packed_partials_kernel(
    const unsigned long long* __restrict__ partial,
    int n,
    int n_tiles,
    idx_t* __restrict__ best_idx,
    float* __restrict__ best_dist)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= n) return;

    unsigned long long best = 0x7f7fffffull << 32;
    for (int tile = tid; tile < n_tiles; tile += blockDim.x) {
        const unsigned long long candidate = partial[(size_t)row * n_tiles + tile];
        if (candidate < best) best = candidate;
    }

    __shared__ unsigned long long s_pack[256];
    s_pack[tid] = best;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride && s_pack[tid + stride] < s_pack[tid]) {
            s_pack[tid] = s_pack[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const unsigned long long packed = s_pack[0];
        best_dist[row] = __uint_as_float((unsigned int)(packed >> 32));
        best_idx[row] = (idx_t)(packed & 0xffffffffull);
    }
}

__global__ void final_min_from_packed_partials_small_kernel(
    const unsigned long long* __restrict__ partial,
    int n,
    int n_tiles,
    idx_t* __restrict__ best_idx,
    float* __restrict__ best_dist)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    unsigned long long best = 0x7f7fffffull << 32;
    const unsigned long long* row_partial = partial + (size_t)row * n_tiles;
    for (int tile = 0; tile < n_tiles; ++tile) {
        const unsigned long long candidate = row_partial[tile];
        if (candidate < best) best = candidate;
    }

    best_dist[row] = __uint_as_float((unsigned int)(best >> 32));
    best_idx[row] = (idx_t)(best & 0xffffffffull);
}

template <int BN, int BK>
size_t flash_assign_v2_shared_bytes(int d_pad) {
    constexpr int WMMA_M = 16;
    constexpr int WMMA_N = 16;
    constexpr int WARPS_M = BN / WMMA_M;
    constexpr int WARPS_N = BK / WMMA_N;
    constexpr int WARPS_PER_BLOCK = WARPS_M * WARPS_N;
    return sizeof(float) * ((size_t)BN * d_pad + (size_t)d_pad * BK +
                            (size_t)WARPS_PER_BLOCK * WMMA_M * WMMA_N +
                            (size_t)WARPS_PER_BLOCK * WMMA_M +
                            (size_t)BN + (size_t)BK +
                            (size_t)BN) +
        sizeof(int) * ((size_t)BN + (size_t)WARPS_PER_BLOCK * WMMA_M);
}

template <int BN, int BK, int KTILE>
bool try_launch_flash_assign_v2(
    const float* d_data,
    const float* d_centroids,
    const float* d_x_sq,
    const float* d_c_sq,
    int n,
    int k,
    int dim,
    int d_pad,
    idx_t* d_best_idx,
    float* d_best_dist,
    cudaStream_t stream,
    const char* launch_name)
{
    const size_t shmem = flash_assign_v2_shared_bytes<BN, BK>(d_pad);
    cudaDeviceProp prop{};
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    const int max_optin = prop.sharedMemPerBlockOptin > 0
        ? prop.sharedMemPerBlockOptin
        : prop.sharedMemPerBlock;
    if (shmem > (size_t)max_optin) {
        std::cerr << "[flash_assign_v2] skip " << launch_name
                  << ": shmem=" << shmem
                  << " max_optin=" << max_optin << std::endl;
        return false;
    }

    const dim3 block((BN / 16) * (BK / 16) * 32, 1, 1);
    if (block.x > (unsigned)prop.maxThreadsPerBlock) {
        std::cerr << "[flash_assign_v2] skip " << launch_name
                  << ": block_threads=" << block.x
                  << " max_threads_per_block=" << prop.maxThreadsPerBlock
                  << std::endl;
        return false;
    }
    const dim3 grid((n + BN - 1) / BN, 1, 1);
    cudaError_t attr_status = cudaFuncSetAttribute(
        flash_assign_l2_v2_wmma_kernel<BN, BK, KTILE>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)shmem);
    if (attr_status != cudaSuccess) {
        std::cerr << "[flash_assign_v2] skip " << launch_name
                  << ": cudaFuncSetAttribute failed: "
                  << cudaGetErrorString(attr_status)
                  << " shmem=" << shmem
                  << " max_optin=" << max_optin << std::endl;
        return false;
    }
    flash_assign_l2_v2_wmma_kernel<BN, BK, KTILE><<<grid, block, shmem, stream>>>(
        d_data,
        d_centroids,
        d_x_sq,
        d_c_sq,
        n,
        k,
        dim,
        d_pad,
        d_best_idx,
        d_best_dist);
    CUDA_LAUNCH_CHECK(launch_name);
    return true;
}

template <int BN, int BK, int KTILE>
bool try_launch_flash_assign_v2_direct(
    const float* d_data,
    const float* d_centroids,
    const float* d_x_sq,
    const float* d_c_sq,
    int n,
    int k,
    int dim,
    idx_t* d_best_idx,
    float* d_best_dist,
    cudaStream_t stream,
    const char* launch_name)
{
    if ((n % BN) != 0 || (k % BK) != 0 || (dim % KTILE) != 0) {
        std::cerr << "[flash_assign_v2] skip " << launch_name
                  << ": direct WMMA path requires n%BN==0, k%BK==0, dim%KTILE==0"
                  << std::endl;
        return false;
    }
    constexpr int WMMA_M = 16;
    constexpr int WMMA_N = 16;
    constexpr int WARPS_M = BN / WMMA_M;
    constexpr int WARPS_N = BK / WMMA_N;
    constexpr int WARPS_PER_BLOCK = WARPS_M * WARPS_N;
    const size_t shmem =
        sizeof(float) * ((size_t)WARPS_PER_BLOCK * WMMA_M * WMMA_N +
                         (size_t)WARPS_PER_BLOCK * WMMA_M +
                         (size_t)BN) +
        sizeof(int) * ((size_t)BN + (size_t)WARPS_PER_BLOCK * WMMA_M);

    cudaDeviceProp prop{};
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    const int max_optin = prop.sharedMemPerBlockOptin > 0
        ? prop.sharedMemPerBlockOptin
        : prop.sharedMemPerBlock;
    if (shmem > (size_t)max_optin) {
        std::cerr << "[flash_assign_v2] skip " << launch_name
                  << ": shmem=" << shmem
                  << " max_optin=" << max_optin << std::endl;
        return false;
    }
    const dim3 block(WARPS_PER_BLOCK * 32, 1, 1);
    if (block.x > (unsigned)prop.maxThreadsPerBlock) {
        std::cerr << "[flash_assign_v2] skip " << launch_name
                  << ": block_threads=" << block.x
                  << " max_threads_per_block=" << prop.maxThreadsPerBlock
                  << std::endl;
        return false;
    }
    const dim3 grid((n + BN - 1) / BN, 1, 1);
    CUDA_CHECK(cudaFuncSetAttribute(
        flash_assign_l2_v2_wmma_direct_kernel<BN, BK, KTILE>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)shmem));
    flash_assign_l2_v2_wmma_direct_kernel<BN, BK, KTILE><<<grid, block, shmem, stream>>>(
        d_data,
        d_centroids,
        d_x_sq,
        d_c_sq,
        n,
        k,
        dim,
        d_best_idx,
        d_best_dist);
    CUDA_LAUNCH_CHECK(launch_name);
    return true;
}

}  // namespace

void reserve_flash_kmeans_assign_workspace(
    FlashKMeansAssignWorkspace& workspace,
    int n,
    int k,
    const FlashKMeansAssignConfig& config)
{
    if (n <= 0 || k <= 0) return;
    const bool needs_norm =
        (config.variant == 2 && config.point_tile == 128 && config.centroid_tile == 64) ||
        config.variant == 6 ||
        config.variant == 7 ||
        config.variant == 8 ||
        config.variant == 9;
    if (needs_norm && workspace.n_capacity < n) {
        if (workspace.d_x_sq) CUDA_CHECK(cudaFree(workspace.d_x_sq));
        CUDA_CHECK(cudaMalloc(&workspace.d_x_sq, sizeof(float) * (size_t)n));
        workspace.n_capacity = n;
    }
    if (needs_norm && workspace.k_capacity < k) {
        if (workspace.d_c_sq) CUDA_CHECK(cudaFree(workspace.d_c_sq));
        CUDA_CHECK(cudaMalloc(&workspace.d_c_sq, sizeof(float) * (size_t)k));
        workspace.k_capacity = k;
    }
    if (config.variant == 6 || config.variant == 7 || config.variant == 8 || config.variant == 9) {
        const int v6_ctile = (config.centroid_tile == 128) ? 128 : 256;
        const int partial_tiles = (k + v6_ctile - 1) / v6_ctile;
        const size_t required = (size_t)n * (size_t)partial_tiles;
        const size_t capacity =
            (size_t)workspace.n_capacity * (size_t)workspace.partial_tiles_capacity;
        if (workspace.d_partial_packed == nullptr || capacity < required) {
            if (workspace.d_partial_packed) CUDA_CHECK(cudaFree(workspace.d_partial_packed));
            CUDA_CHECK(cudaMalloc(
                &workspace.d_partial_packed,
                sizeof(unsigned long long) * required));
            workspace.partial_tiles_capacity = partial_tiles;
            if (workspace.n_capacity < n) workspace.n_capacity = n;
        }
    }
}

void reserve_flash_kmeans_assign_scratch_workspace(
    FlashKMeansAssignWorkspace& workspace,
    int n,
    int k,
    const FlashKMeansAssignConfig& config)
{
    if (n <= 0 || k <= 0) return;
    if (!(config.variant == 6 || config.variant == 7 ||
          config.variant == 8 || config.variant == 9)) {
        return;
    }
    const int v6_ctile = (config.centroid_tile == 128) ? 128 : 256;
    const int partial_tiles = (k + v6_ctile - 1) / v6_ctile;
    const size_t required = (size_t)n * (size_t)partial_tiles;
    const size_t capacity =
        (size_t)workspace.n_capacity * (size_t)workspace.partial_tiles_capacity;
    if (workspace.d_partial_packed == nullptr || capacity < required) {
        if (workspace.d_partial_packed) CUDA_CHECK(cudaFree(workspace.d_partial_packed));
        CUDA_CHECK(cudaMalloc(
            &workspace.d_partial_packed,
            sizeof(unsigned long long) * required));
        workspace.n_capacity = n;
        workspace.partial_tiles_capacity = partial_tiles;
    }
}

void release_flash_kmeans_assign_workspace(FlashKMeansAssignWorkspace& workspace)
{
    if (workspace.d_partial_packed) CUDA_CHECK(cudaFree(workspace.d_partial_packed));
    if (workspace.d_c_sq) CUDA_CHECK(cudaFree(workspace.d_c_sq));
    if (workspace.d_x_sq) CUDA_CHECK(cudaFree(workspace.d_x_sq));
    workspace = FlashKMeansAssignWorkspace{};
}

FlashKMeansAssignResult flash_kmeans_assign_l2_precomputed_norms(
    const float* d_data,
    const float* d_centroids,
    const float* d_xnorm2,
    const float* d_cnorm2,
    int n,
    int k,
    int dim,
    idx_t* d_best_idx,
    float* d_best_dist,
    const FlashKMeansAssignConfig& config,
    FlashKMeansAssignWorkspace& workspace,
    cudaStream_t stream)
{
    FlashKMeansAssignResult result;
    if (!d_data || !d_centroids || !d_xnorm2 || !d_cnorm2 ||
        !d_best_idx || !d_best_dist ||
        n <= 0 || k <= 0 || dim <= 0) {
        return result;
    }

    const int point_tile = config.point_tile;
    const int centroid_tile = config.centroid_tile;
    result.variant = config.variant;
    result.point_tile = point_tile;
    result.centroid_tile = centroid_tile;

    unsigned long long* d_partial_packed_workspace = nullptr;
    const int v6_ctile = (config.centroid_tile == 128) ? 128 : 256;
    const int v7_ptile = (config.point_tile == 64) ? 64 : 128;
    const int partial_tiles = (k + v6_ctile - 1) / v6_ctile;
    if (config.variant == 6 || config.variant == 7 || config.variant == 8 || config.variant == 9) {
        if (!workspace.d_partial_packed ||
            workspace.n_capacity < n ||
            workspace.partial_tiles_capacity < partial_tiles) {
            CUDA_CHECK(cudaErrorInvalidValue);
        }
        d_partial_packed_workspace = workspace.d_partial_packed;
    }

    cudaEvent_t start{};
    cudaEvent_t after_norm{};
    cudaEvent_t after_init{};
    cudaEvent_t after_gemm{};
    cudaEvent_t after_partial_reduce{};
    cudaEvent_t stop{};
    if (config.collect_timing) {
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&after_norm));
        CUDA_CHECK(cudaEventCreate(&after_init));
        CUDA_CHECK(cudaEventCreate(&after_gemm));
        CUDA_CHECK(cudaEventCreate(&after_partial_reduce));
        CUDA_CHECK(cudaEventCreate(&stop));
        CUDA_CHECK(cudaEventRecord(start, stream));
    }

    if (config.variant == 6 || config.variant == 7 || config.variant == 8 || config.variant == 9) {
        result.point_tile = (config.variant == 7 || config.variant == 8 || config.variant == 9) ? v7_ptile : 128;
        result.centroid_tile = v6_ctile;
        init_packed_partials_kernel<<<
            ((size_t)n * partial_tiles + 255) / 256,
            256,
            0,
            stream>>>(
            d_partial_packed_workspace,
            (size_t)n * partial_tiles);
        CUDA_LAUNCH_CHECK("flash_assign_v6_init_packed_partials_kernel");
        if (config.collect_timing) {
            CUDA_CHECK(cudaEventRecord(after_norm, stream));
            CUDA_CHECK(cudaEventRecord(after_init, stream));
        }
        if (config.variant == 9) {
            launch_flash_assign_min_gemm_v9(
                d_data,
                d_centroids,
                d_xnorm2,
                d_cnorm2,
                n,
                k,
                dim,
                partial_tiles,
                v7_ptile,
                v6_ctile,
                config.cutlass_k_tile,
                config.cutlass_stages,
                config.shared_reduce_min_tiles,
                d_partial_packed_workspace,
                stream);
        } else if (config.variant == 8) {
            launch_flash_assign_min_gemm_v8(
                d_data,
                d_centroids,
                d_xnorm2,
                d_cnorm2,
                n,
                k,
                dim,
                partial_tiles,
                v7_ptile,
                v6_ctile,
                config.cutlass_k_tile,
                config.cutlass_stages,
                config.shared_reduce_min_tiles,
                d_partial_packed_workspace,
                stream);
        } else if (config.variant == 7) {
            launch_flash_assign_min_gemm_v7(
                d_data,
                d_centroids,
                d_xnorm2,
                d_cnorm2,
                n,
                k,
                dim,
                partial_tiles,
                v7_ptile,
                v6_ctile,
                config.cutlass_k_tile,
                config.cutlass_stages,
                config.shared_reduce_min_tiles,
                d_partial_packed_workspace,
                stream);
        } else {
            launch_flash_assign_min_gemm_v6(
                d_data,
                d_centroids,
                d_xnorm2,
                d_cnorm2,
                n,
                k,
                dim,
                partial_tiles,
                v6_ctile,
                config.cutlass_k_tile,
                config.cutlass_stages,
                config.shared_reduce_min_tiles,
                d_partial_packed_workspace,
                stream);
        }
        if (config.collect_timing) {
            CUDA_CHECK(cudaEventRecord(after_gemm, stream));
        }
        if (partial_tiles <= config.small_reduce_max_tiles) {
            final_min_from_packed_partials_small_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
                d_partial_packed_workspace,
                n,
                partial_tiles,
                d_best_idx,
                d_best_dist);
            CUDA_LAUNCH_CHECK("flash_assign_v6_final_min_from_packed_partials_small_kernel");
        } else {
            final_min_from_packed_partials_kernel<<<n, 256, 0, stream>>>(
                d_partial_packed_workspace,
                n,
                partial_tiles,
                d_best_idx,
                d_best_dist);
            CUDA_LAUNCH_CHECK("flash_assign_v6_final_min_from_packed_partials_kernel");
        }
    } else if (config.variant == 2 && point_tile == 128 && centroid_tile == 64) {
        constexpr int KTILE = 8;
        const int d_pad = flash_assign_pad_d(dim);
        if (config.collect_timing) {
            CUDA_CHECK(cudaEventRecord(after_norm, stream));
        }

        bool launched = try_launch_flash_assign_v2_direct<128, 64, KTILE>(
            d_data,
            d_centroids,
            d_xnorm2,
            d_cnorm2,
            n,
            k,
            dim,
            d_best_idx,
            d_best_dist,
            stream,
            "flash_assign_l2_v2_wmma_direct_kernel<128,64,8>");
        if (launched) {
            result.point_tile = 128;
            result.centroid_tile = 64;
        } else {
            launched = try_launch_flash_assign_v2<64, 64, KTILE>(
                d_data,
                d_centroids,
                d_xnorm2,
                d_cnorm2,
                n,
                k,
                dim,
                d_pad,
                d_best_idx,
                d_best_dist,
                stream,
                "flash_assign_l2_v2_wmma_kernel<64,64,8>");
            if (!launched) {
                CUDA_CHECK(cudaErrorInvalidConfiguration);
            }
            result.point_tile = 64;
            result.centroid_tile = 64;
        }
    } else {
        if (config.collect_timing) {
            CUDA_CHECK(cudaEventRecord(after_norm, stream));
        }
    }

    if (!(config.variant == 2 && point_tile == 128 && centroid_tile == 64) &&
        config.variant != 6 &&
        config.variant != 7 &&
        config.variant != 8 &&
        config.variant != 9) {
        if (point_tile == 8 && centroid_tile == 32) {
        constexpr int BN = 8;
        constexpr int BK = 32;
        const dim3 block(32, BN, 1);
        const dim3 grid((n + BN - 1) / BN, 1, 1);
        const size_t shmem = sizeof(float) * (size_t)BK * dim;
        flash_assign_l2_tiled_kernel<BN, BK><<<grid, block, shmem, stream>>>(
            d_data,
            d_centroids,
            n,
            k,
            dim,
            d_best_idx,
            d_best_dist);
        CUDA_LAUNCH_CHECK("flash_assign_l2_tiled_kernel<8,32>");
        } else {
        result.variant = 1;
        result.point_tile = 8;
        result.centroid_tile = 32;
        constexpr int BN = 8;
        constexpr int BK = 32;
        const dim3 block(32, BN, 1);
        const dim3 grid((n + BN - 1) / BN, 1, 1);
        const size_t shmem = sizeof(float) * (size_t)BK * dim;
        flash_assign_l2_tiled_kernel<BN, BK><<<grid, block, shmem, stream>>>(
            d_data,
            d_centroids,
            n,
            k,
            dim,
            d_best_idx,
            d_best_dist);
        CUDA_LAUNCH_CHECK("flash_assign_l2_tiled_kernel<default>");
        }
    }

    if (config.collect_timing) {
        CUDA_CHECK(cudaEventRecord(stop, stream));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&result.ms, start, stop));
        CUDA_CHECK(cudaEventElapsedTime(&result.norm_ms, start, after_norm));
        CUDA_CHECK(cudaEventElapsedTime(&result.assign_ms, after_norm, stop));
        if (config.variant == 6 || config.variant == 7 || config.variant == 8 || config.variant == 9) {
            CUDA_CHECK(cudaEventElapsedTime(&result.cutlass_gemm_ms, after_init, after_gemm));
            CUDA_CHECK(cudaEventElapsedTime(&result.reduce_ms, after_gemm, stop));
            result.final_reduce_ms = result.reduce_ms;
        }
        CUDA_CHECK(cudaEventDestroy(stop));
        CUDA_CHECK(cudaEventDestroy(after_partial_reduce));
        CUDA_CHECK(cudaEventDestroy(after_gemm));
        CUDA_CHECK(cudaEventDestroy(after_init));
        CUDA_CHECK(cudaEventDestroy(after_norm));
        CUDA_CHECK(cudaEventDestroy(start));
    }
    return result;
}

FlashKMeansAssignResult flash_kmeans_assign_l2(
    const float* d_data,
    const float* d_centroids,
    int n,
    int k,
    int dim,
    idx_t* d_best_idx,
    float* d_best_dist,
    const FlashKMeansAssignConfig& config,
    FlashKMeansAssignWorkspace& workspace,
    cudaStream_t stream)
{
    if ((config.variant == 2 && config.point_tile == 128 && config.centroid_tile == 64) ||
        config.variant == 6 ||
        config.variant == 7 ||
        config.variant == 8 ||
        config.variant == 9) {
        if (!workspace.d_x_sq || !workspace.d_c_sq ||
            workspace.n_capacity < n || workspace.k_capacity < k) {
            CUDA_CHECK(cudaErrorInvalidValue);
        }
        flash_assign_l2_norm_kernel<<<n, 256, 0, stream>>>(
            d_data,
            n,
            dim,
            workspace.d_x_sq);
        CUDA_LAUNCH_CHECK("flash_assign_l2_norm_kernel<x>");
        flash_assign_l2_norm_kernel<<<k, 256, 0, stream>>>(
            d_centroids,
            k,
            dim,
            workspace.d_c_sq);
        CUDA_LAUNCH_CHECK("flash_assign_l2_norm_kernel<c>");
    }
    return flash_kmeans_assign_l2_precomputed_norms(
        d_data,
        d_centroids,
        workspace.d_x_sq,
        workspace.d_c_sq,
        n,
        k,
        dim,
        d_best_idx,
        d_best_dist,
        config,
        workspace,
        stream);
}

}  // namespace kmeans
}  // namespace clustering
}  // namespace insituann
