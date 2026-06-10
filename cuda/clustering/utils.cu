// clustering/utils.cu
#include "utils.cuh"
#include "utils/utils.cuh"
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

// ============================================================
// GPU Kernels Implementation
// ============================================================

// 为 int64_t 类型添加原子操作支持（前置声明）
// __device__ __forceinline__ idx_t atomicAdd(idx_t* address, idx_t val);

__global__ void kernel_count_clusters(const idx_t* __restrict__ assign,
                                      int* __restrict__ counts,
                                      int n, int k,
                                      unsigned int* __restrict__ invalid_counter) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int c = assign[i];
        if (c >= 0 && c < k) {
            atomicAdd(&counts[c], 1);
        } else {
            if (invalid_counter) atomicAdd(invalid_counter, 1u);
        }
    }
}

// 为 int64_t 类型添加原子操作支持
__device__ __forceinline__ idx_t atomicAdd(idx_t* address, idx_t val) {
    return atomicAdd(reinterpret_cast<unsigned long long*>(address), static_cast<unsigned long long>(val));
}

__global__ void kernel_compute_positions(const idx_t* __restrict__ assign,
                                         idx_t* __restrict__ write_ptr,
                                         idx_t* __restrict__ out_pos,
                                         int n, int k,
                                         unsigned int* __restrict__ invalid_counter) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int c = assign[i];
        if (c >= 0 && c < k) {
            idx_t p = atomicAdd(&write_ptr[c], (idx_t)1);
            out_pos[i] = p;
        } else {
            out_pos[i] = ~(idx_t)0;
            if (invalid_counter) atomicAdd(invalid_counter, 1u);
        }
    }
}

__global__ void kernel_scatter_perm(const idx_t* __restrict__ pos,
                                   idx_t* __restrict__ perm,
                                   int base, int curB, idx_t n,
                                   unsigned int* __restrict__ oob_counter) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < curB) {
        idx_t p = pos[i];
        if (p < n) {
            perm[p] = base + i;
        } else {
            if (oob_counter) atomicAdd(oob_counter, 1u);
        }
    }
}

// ============================================================
// GPU Permutation Builder Implementation
// ============================================================

void gpu_build_permutation_by_cluster(
    int n,
    int k,
    const idx_t* d_assign,
    idx_t* h_perm_out,
    ClusterInfo* h_cluster_info,
    int device_id,
    int B,
    cudaStream_t stream
) {
    if (n <= 0 || k <= 0) return;

    cudaSetDevice(device_id);
    CHECK_CUDA_ERRORS;

    // Device buffers
    int* d_counts = nullptr;
    idx_t* d_writeptr = nullptr;
    idx_t* d_pos_b[2] = {nullptr, nullptr};
    idx_t* d_perm = nullptr;

    unsigned int* d_invalid = nullptr;
    unsigned int* d_oob = nullptr;

    cudaMalloc(&d_counts, sizeof(int) * (size_t)k);
    cudaMalloc(&d_writeptr, sizeof(idx_t) * (size_t)k);
    cudaMalloc(&d_perm, sizeof(idx_t) * (size_t)n);
    CHECK_CUDA_ERRORS;

    cudaMalloc(&d_invalid, sizeof(unsigned int));
    cudaMalloc(&d_oob, sizeof(unsigned int));
    cudaMemsetAsync(d_invalid, 0, sizeof(unsigned int), stream);
    cudaMemsetAsync(d_oob, 0, sizeof(unsigned int), stream);
    CHECK_CUDA_ERRORS;

    for (int t = 0; t < 2; ++t) {
        cudaMalloc(&d_pos_b[t], sizeof(idx_t) * (size_t)B);
    }
    CHECK_CUDA_ERRORS;

    // PASS 1: count clusters
    cudaMemsetAsync(d_counts, 0, sizeof(int) * (size_t)k, stream);
    CHECK_CUDA_ERRORS;

    int cur_buf = 0;
    for (int base = 0; base < n; base += B) {
        int curB = std::min(B, n - base);
        int buf = cur_buf;

        const idx_t* d_assign_batch = d_assign + base;

        int threads = 256;
        int blocks = (curB + threads - 1) / threads;
        kernel_count_clusters<<<blocks, threads, 0, stream>>>(
            d_assign_batch, d_counts, curB, k, d_invalid);
        CHECK_CUDA_ERRORS;

        cur_buf = 1 - cur_buf;
    }

    cudaStreamSynchronize(stream);
    CHECK_CUDA_ERRORS;

    // Build offsets on host
    std::vector<int> h_counts(k);
    cudaMemcpy(h_counts.data(), d_counts, sizeof(int) * (size_t)k,
               cudaMemcpyDeviceToHost);
    CHECK_CUDA_ERRORS;

    std::vector<idx_t> h_offsets;
    idx_t total = 0;
    build_offsets_host(h_counts, h_offsets, total);

    if (total != (idx_t)n) {
        fprintf(stderr,
                "[reorder] WARNING: total counts (%lld) != n (%d). "
                "Some assignments are invalid/out-of-range.\n",
                (long long)total, n);
    }

    // Init write_ptr = offsets
    cudaMemcpy(d_writeptr, h_offsets.data(),
               sizeof(idx_t) * (size_t)k,
               cudaMemcpyHostToDevice);
    CHECK_CUDA_ERRORS;

    // Optional: output cluster info
    if (h_cluster_info) {
        h_cluster_info->k = k;
        h_cluster_info->counts = (int*)std::malloc(sizeof(int) * (size_t)k);
        h_cluster_info->offsets = (idx_t*)std::malloc(sizeof(idx_t) * (size_t)k);
        if (!h_cluster_info->counts || !h_cluster_info->offsets) {
            fprintf(stderr, "[reorder] ERROR: malloc failed for cluster_info.\n");
            std::abort();
        }
        std::memcpy(h_cluster_info->counts, h_counts.data(), sizeof(int) * (size_t)k);
        std::memcpy(h_cluster_info->offsets, h_offsets.data(), sizeof(idx_t) * (size_t)k);
    }

    // PASS 2: compute positions + scatter permutation
    cur_buf = 0;
    for (int base = 0; base < n; base += B) {
        int curB = std::min(B, n - base);
        int buf = cur_buf;

        const idx_t* d_assign_batch = d_assign + base;

        int threads = 256;
        int blocks = (curB + threads - 1) / threads;

        kernel_compute_positions<<<blocks, threads, 0, stream>>>(
            d_assign_batch, d_writeptr, d_pos_b[buf], curB, k, d_invalid);
        CHECK_CUDA_ERRORS;

        kernel_scatter_perm<<<blocks, threads, 0, stream>>>(
            d_pos_b[buf], d_perm, base, curB, (idx_t)n, d_oob);
        CHECK_CUDA_ERRORS;

        cur_buf = 1 - cur_buf;
    }

    cudaStreamSynchronize(stream);
    CHECK_CUDA_ERRORS;

    // Check invalid/oob counters
    unsigned int h_invalid = 0, h_oob = 0;
    cudaMemcpy(&h_invalid, d_invalid, sizeof(unsigned int),
               cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_oob, d_oob, sizeof(unsigned int),
               cudaMemcpyDeviceToHost);
    CHECK_CUDA_ERRORS;
    if (h_invalid != 0 || h_oob != 0) {
        fprintf(stderr, "[reorder] WARNING: invalid_assign=%u, oob_scatter=%u\n",
                h_invalid, h_oob);
    }

    // Copy perm back if requested
    if (h_perm_out) {
        cudaMemcpy(h_perm_out, d_perm, sizeof(idx_t) * (size_t)n,
                   cudaMemcpyDeviceToHost);
        CHECK_CUDA_ERRORS;
    }

    // Cleanup
    for (int t = 0; t < 2; ++t) {
        cudaFree(d_pos_b[t]);
    }
    cudaFree(d_counts);
    cudaFree(d_writeptr);
    cudaFree(d_perm);
    if (d_invalid) cudaFree(d_invalid);
    cudaFree(d_oob);
}

// ============================================================
// GPU ClusterInfo Builder (no perm)
// ============================================================

void gpu_build_cluster_info(
    int n,
    int k,
    const idx_t* d_assign,
    ClusterInfo* h_cluster_info,
    int device_id,
    cudaStream_t stream
) {
    if (n <= 0 || k <= 0 || !d_assign || !h_cluster_info) return;

    fprintf(stderr,
            "[gpu_build_cluster_info] begin n=%d k=%d d_assign=%p device=%d stream=%p\n",
            n, k, (const void*)d_assign, device_id, (void*)stream);
    fflush(stderr);

    cudaSetDevice(device_id);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        fprintf(stderr, "[gpu_build_cluster_info] pre-existing CUDA error after cudaSetDevice: %s\n",
                cudaGetErrorString(status));
    }

    int* d_counts = nullptr;
    idx_t* d_offsets = nullptr;
    unsigned int* d_invalid = nullptr;
    void* d_scan_temp = nullptr;
    size_t scan_temp_bytes = 0;

    cudaError_t err = cudaMalloc(&d_counts, sizeof(int) * (size_t)k);
    fprintf(stderr, "[gpu_build_cluster_info] cudaMalloc d_counts=%p err=%s bytes=%zu\n",
            (void*)d_counts, cudaGetErrorString(err), sizeof(int) * (size_t)k);
    if (err == cudaSuccess) status = cudaSuccess; else status = err;

    if (status == cudaSuccess) {
        err = cudaMalloc(&d_offsets, sizeof(idx_t) * (size_t)k);
        fprintf(stderr, "[gpu_build_cluster_info] cudaMalloc d_offsets=%p err=%s bytes=%zu\n",
                (void*)d_offsets, cudaGetErrorString(err), sizeof(idx_t) * (size_t)k);
        status = err;
    }
    if (status == cudaSuccess) {
        err = cudaMalloc(&d_invalid, sizeof(unsigned int));
        fprintf(stderr, "[gpu_build_cluster_info] cudaMalloc d_invalid=%p err=%s\n",
                (void*)d_invalid, cudaGetErrorString(err));
        status = err;
    }
    fflush(stderr);

    if (status == cudaSuccess) {
        err = cudaMemsetAsync(d_counts, 0, sizeof(int) * (size_t)k, stream);
        fprintf(stderr, "[gpu_build_cluster_info] memset counts err=%s\n", cudaGetErrorString(err));
        status = err;
    }
    if (status == cudaSuccess) {
        err = cudaMemsetAsync(d_invalid, 0, sizeof(unsigned int), stream);
        fprintf(stderr, "[gpu_build_cluster_info] memset invalid err=%s\n", cudaGetErrorString(err));
        status = err;
    }
    fflush(stderr);

    if (status == cudaSuccess) {
        int threads = 256;
        int blocks = (n + threads - 1) / threads;
        fprintf(stderr, "[gpu_build_cluster_info] launch kernel_count_clusters blocks=%d threads=%d\n",
                blocks, threads);
        fflush(stderr);
        kernel_count_clusters<<<blocks, threads, 0, stream>>>(
            d_assign, d_counts, n, k, d_invalid);
        err = cudaGetLastError();
        fprintf(stderr, "[gpu_build_cluster_info] kernel_count_clusters launch err=%s\n",
                cudaGetErrorString(err));
        status = err;
    }

    if (status == cudaSuccess) {
        err = cudaStreamSynchronize(stream);
        fprintf(stderr, "[gpu_build_cluster_info] after count synchronize err=%s\n",
                cudaGetErrorString(err));
        status = err;
    }

    unsigned int h_invalid_debug = 0;
    if (status == cudaSuccess) {
        err = cudaMemcpy(&h_invalid_debug, d_invalid, sizeof(unsigned int), cudaMemcpyDeviceToHost);
        fprintf(stderr, "[gpu_build_cluster_info] invalid_after_count=%u memcpy err=%s\n",
                h_invalid_debug, cudaGetErrorString(err));
        status = err;
    }
    fflush(stderr);

    if (status == cudaSuccess) {
        err = cub::DeviceScan::ExclusiveSum(nullptr, scan_temp_bytes,
                                            d_counts, d_offsets, k, stream);
        fprintf(stderr, "[gpu_build_cluster_info] scan size err=%s temp_bytes=%zu\n",
                cudaGetErrorString(err), scan_temp_bytes);
        status = err;
    }
    if (status == cudaSuccess) {
        err = cudaMalloc(&d_scan_temp, scan_temp_bytes);
        fprintf(stderr, "[gpu_build_cluster_info] cudaMalloc d_scan_temp=%p err=%s bytes=%zu\n",
                d_scan_temp, cudaGetErrorString(err), scan_temp_bytes);
        status = err;
    }
    if (status == cudaSuccess) {
        err = cub::DeviceScan::ExclusiveSum(d_scan_temp, scan_temp_bytes,
                                            d_counts, d_offsets, k, stream);
        fprintf(stderr, "[gpu_build_cluster_info] scan launch err=%s\n", cudaGetErrorString(err));
        status = err;
    }
    if (status == cudaSuccess) {
        err = cudaStreamSynchronize(stream);
        fprintf(stderr, "[gpu_build_cluster_info] after scan synchronize err=%s\n",
                cudaGetErrorString(err));
        status = err;
    }
    fflush(stderr);

    if (status == cudaSuccess) {
        h_cluster_info->k = k;
        h_cluster_info->counts = (int*)std::malloc(sizeof(int) * (size_t)k);
        h_cluster_info->offsets = (idx_t*)std::malloc(sizeof(idx_t) * (size_t)k);
        fprintf(stderr, "[gpu_build_cluster_info] host malloc counts=%p offsets=%p\n",
                (void*)h_cluster_info->counts, (void*)h_cluster_info->offsets);
        if (!h_cluster_info->counts || !h_cluster_info->offsets) {
            fprintf(stderr, "[gpu_build_cluster_info] ERROR: malloc failed for cluster_info.\n");
            std::abort();
        }
    }

    if (status == cudaSuccess) {
        err = cudaMemcpy(h_cluster_info->counts, d_counts, sizeof(int) * (size_t)k,
                         cudaMemcpyDeviceToHost);
        fprintf(stderr, "[gpu_build_cluster_info] memcpy counts err=%s\n", cudaGetErrorString(err));
        status = err;
    }
    if (status == cudaSuccess) {
        long long count_sum = 0;
        int min_count = k > 0 ? h_cluster_info->counts[0] : 0;
        int max_count = min_count;
        for (int c = 0; c < k; ++c) {
            const int count = h_cluster_info->counts[c];
            count_sum += count;
            min_count = std::min(min_count, count);
            max_count = std::max(max_count, count);
        }
        fprintf(stderr,
                "[gpu_build_cluster_info] counts summary sum=%lld expected=%d min=%d max=%d\n",
                count_sum, n, min_count, max_count);
    }

    if (status == cudaSuccess) {
        err = cudaMemcpy(h_cluster_info->offsets, d_offsets, sizeof(idx_t) * (size_t)k,
                         cudaMemcpyDeviceToHost);
        fprintf(stderr, "[gpu_build_cluster_info] memcpy offsets err=%s\n", cudaGetErrorString(err));
        status = err;
    }
    if (status == cudaSuccess && k > 0) {
        const idx_t last_end = h_cluster_info->offsets[k - 1] + h_cluster_info->counts[k - 1];
        fprintf(stderr,
                "[gpu_build_cluster_info] offsets summary first=%lld last=%lld last_end=%lld expected=%d\n",
                (long long)h_cluster_info->offsets[0],
                (long long)h_cluster_info->offsets[k - 1],
                (long long)last_end,
                n);
    }

    unsigned int h_invalid = 0;
    if (status == cudaSuccess) {
        err = cudaMemcpy(&h_invalid, d_invalid, sizeof(unsigned int), cudaMemcpyDeviceToHost);
        fprintf(stderr, "[gpu_build_cluster_info] invalid_final=%u memcpy err=%s\n",
                h_invalid, cudaGetErrorString(err));
        if (h_invalid != 0) {
            fprintf(stderr, "[gpu_build_cluster_info] WARNING: invalid_assign=%u\n", h_invalid);
        }
    }

    if (status != cudaSuccess) {
        fprintf(stderr, "[gpu_build_cluster_info] ERROR exit err=%s\n", cudaGetErrorString(status));
    } else {
        fprintf(stderr, "[gpu_build_cluster_info] done\n");
    }
    fflush(stderr);

    if (d_counts) cudaFree(d_counts);
    if (d_offsets) cudaFree(d_offsets);
    if (d_invalid) cudaFree(d_invalid);
    if (d_scan_temp) cudaFree(d_scan_temp);
}

// ============================================================
// Utility Functions Implementation
// ============================================================

void free_cluster_info(ClusterInfo* info, bool is_device) {
    if (!info) return;
    if (is_device) {
        if (info->offsets) cudaFree(info->offsets);
        if (info->counts) cudaFree(info->counts);
    } else {
        if (info->offsets) std::free(info->offsets);
        if (info->counts) std::free(info->counts);
    }
    info->offsets = nullptr;
    info->counts = nullptr;
    info->k = 0;
}
