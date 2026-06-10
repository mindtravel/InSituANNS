#ifndef IVF_CLUSTERING_UTILS_CUH
#define IVF_CLUSTERING_UTILS_CUH

#include "clustering/clustering.cuh"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

// ============================================================
// cuBLAS 错误检查
// ============================================================

static inline void cublas_check(cublasStatus_t st, const char* msg) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cublas error %d at %s\n", (int)st, msg);
        std::abort();
    }
}

// ============================================================
// GPU Kernels
// ============================================================

__global__ void kernel_count_clusters(const idx_t* __restrict__ assign,
                                      int* __restrict__ counts,
                                      int n, int k,
                                      unsigned int* __restrict__ invalid_counter);

__global__ void kernel_compute_positions(const idx_t* __restrict__ assign,
                                         idx_t* __restrict__ write_ptr,
                                         idx_t* __restrict__ out_pos,
                                         int n, int k,
                                         unsigned int* __restrict__ invalid_counter);

__global__ void kernel_scatter_perm(const idx_t* __restrict__ pos,
                                   idx_t* __restrict__ perm,
                                   int base, int curB, idx_t n,
                                   unsigned int* __restrict__ oob_counter);

// ============================================================
// GPU Permutation Builder
// ============================================================

void gpu_build_permutation_by_cluster(
    int n,
    int k,
    const idx_t* d_assign,
    idx_t* h_perm_out,
    ClusterInfo* h_cluster_info,
    int device_id = 0,
    int B = 1 << 20,
    cudaStream_t stream = 0
);

// ============================================================
// Host 端构建 offsets 数组
// ============================================================

static inline void build_offsets_host(const std::vector<int>& counts,
                                      std::vector<idx_t>& offsets,
                                      idx_t& total) {
    const int k = (int)counts.size();
    offsets.resize(k);
    total = 0;
    for (int c = 0; c < k; ++c) {
        offsets[c] = total;
        total += counts[c];
    }
}

// ============================================================
// GPU ClusterInfo Builder (no perm)
// ============================================================

/**
 * GPU 上直接构建 ClusterInfo（counts + offsets），不生成 permutation 数组。
 *
 * 相比 gpu_build_permutation_by_cluster：
 * - 不分配 d_perm[n]，节省 n×sizeof(int) 显存
 * - 不输出 perm，只输出 ClusterInfo
 * - 使用 CUB DeviceScan::ExclusiveSum 计算 offsets
 *
 * @param n            向量数量
 * @param k            cluster 数量
 * @param d_assign     设备端 assign 数组 [n]
 * @param h_cluster_info 输出：host 端 ClusterInfo（内部 malloc counts/offsets）
 * @param device_id    GPU 设备 ID
 * @param stream       CUDA stream
 */
void gpu_build_cluster_info(
    int n,
    int k,
    const idx_t* d_assign,
    ClusterInfo* h_cluster_info,
    int device_id = 0,
    cudaStream_t stream = 0
);

// ============================================================
// Utility Functions
// ============================================================

void free_cluster_info(ClusterInfo* info, bool is_device = false);

#endif // IVF_CLUSTERING_UTILS_CUH
