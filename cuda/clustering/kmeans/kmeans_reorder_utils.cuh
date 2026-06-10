#ifndef KMEANS_REORDER_UTILS_CUH
#define KMEANS_REORDER_UTILS_CUH

#include "clustering/utils.cuh"
#include <cuda_runtime.h>
#include <cstdint>

// ============================================================
// GPU Kernels
// ============================================================

/** Pass1: 统计每个cluster的向量数量 */
__global__ void kernel_count_clusters(const int* __restrict__ assign,
                                      int* __restrict__ counts,
                                      int n, int k,
                                      unsigned int* __restrict__ invalid_counter);

/** Pass2: 计算每个向量在重排后的输出位置（uint64 原子操作） */
__global__ void kernel_compute_positions_u64(const int* __restrict__ assign,
                                            unsigned long long* __restrict__ write_ptr,
                                            unsigned long long* __restrict__ out_pos,
                                            int n, int k,
                                            unsigned int* __restrict__ invalid_counter);

/** Pass3: 将全局索引 scatter 到 permutation 数组 */
__global__ void kernel_scatter_perm(const unsigned long long* __restrict__ pos,
                                   int* __restrict__ perm,
                                   int base, int curB, unsigned long long n,
                                   unsigned int* __restrict__ oob_counter);

#endif // KMEANS_REORDER_UTILS_CUH
