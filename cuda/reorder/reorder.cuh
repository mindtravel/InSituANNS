#ifndef IVF_REORDER_REORDER_CUH
#define IVF_REORDER_REORDER_CUH

#include "clustering/clustering.cuh"
#include "clustering/utils.cuh"
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

// ============================================================
// CPU Reorder Functions
// ============================================================

/**
 * 根据 permutation 数组重排向量（多线程 CPU 实现）
 * out[p] = in[perm[p]]
 */
void cpu_reorder_vectors_by_permutation(
    const float* h_data_in,
    const idx_t*   h_perm,
    float*       h_data_out,
    int n, int dim
);

/**
 * 根据 permutation 数组重排索引（多线程 CPU 实现）
 * out[p] = in[perm[p]]
 */
void cpu_reorder_indices_by_permutation(
    const idx_t* h_indices_in,
    const idx_t* h_perm,
    idx_t*       h_indices_out,
    int n
);

struct NumaReorderConfig {
    int numa_nodes = 0;      // 0: auto-detect
    int threads = 0;         // 0: default worker thread count
    bool pin_threads = true;
};

/**
 * NUMA-aware out-of-place vector reorder.
 *
 * This path writes cluster-contiguous output ranges from threads pinned to the
 * owning NUMA node, so Linux first-touch places output pages on that node.
 * It only reorders vector data; reordered indices should keep using
 * cpu_reorder_indices_by_permutation.
 */
void cpu_reorder_vectors_by_cluster_ranges_numa(
    const float* h_data_in,
    const idx_t* h_perm,
    float* h_data_out,
    const idx_t* h_cluster_offsets,
    const int* h_cluster_counts,
    int n,
    int dim,
    int n_clusters,
    const NumaReorderConfig& config = {}
);

// ============================================================
// In-Place Reorder Functions (O(1) extra space)
// ============================================================

/**
 * In-place 重排向量（Cycle Leader 算法，O(1) 额外空间）
 *
 * 算法思路：
 * 1. 遍历每个位置 i，如果 perm[i] != i，说明这是一个循环的起点
 * 2. 沿着循环移动：保存 data[i]，然后 data[i] = data[perm[i]]，依此类推
 * 3. 直到回到起点，将保存的值放入最后一个位置
 *
 * @param h_data  [in/out] 向量数据，会被原地重排
 * @param h_perm  [in] permutation 数组，定义了重排规则
 *                h_perm[dst] = src 表示 dst 位置应该放 src 位置的元素
 * @param n       向量数量
 * @param dim     向量维度
 */
void cpu_reorder_vectors_inplace(
    float* h_data,
    const idx_t* h_perm,
    int n, int dim
);

/**
 * In-place 重排索引（Cycle Leader 算法，O(1) 额外空间）
 *
 * @param h_indices  [in/out] 索引数组，会被原地重排
 * @param h_perm     [in] permutation 数组
 * @param n          元素数量
 */
void cpu_reorder_indices_inplace(
    int* h_indices,
    const idx_t* h_perm,
    int n
);

// ============================================================
// Cluster-based In-Place Reorder (American Flag / Bucket Permutation)
// ============================================================

/**
 * 基于 Cluster 的原地重排（American Flag / In-Place Bucket Permutation）
 *
 * 算法特点：
 * - 严格 in-place，不需要 perm[n]
 * - 不需要 visited[n] bitmap
 * - 额外内存仅 O(k)，k 为 cluster 数量
 * - 专为 "按 cluster 分桶" 问题优化
 *
 * 核心思路：
 * 1. 计算 counts[c]：每个 cluster 的大小
 * 2. 计算 offsets[c]：每个 cluster 的起始位置
 * 3. 维护 next_free[c]：每个 cluster 的下一个可放位置
 * 4. 原地 swap 分桶
 *
 * @param h_data     [in/out] 向量数据，会被原地重排
 * @param h_cluster_id [in] 每个向量的 cluster_id [n]
 * @param n          向量数量
 * @param dim        向量维度
 * @param k          cluster 数量
 */
void cpu_cluster_reorder_vectors_inplace(
    float* h_data,
    idx_t* h_cluster_id,
    int n, int dim, int k
);

/**
 * 基于 Cluster 的原地重排（索引版）
 *
 * @param h_indices  [in/out] 索引数组，会被原地重排
 * @param h_cluster_id [in/out] 每个向量的 cluster_id [n]，会被原地更新
 * @param n          元素数量
 * @param k          cluster 数量
 */
void cpu_cluster_reorder_indices_inplace(
    idx_t* h_indices,
    idx_t* h_cluster_id,
    int n, int k
);

#endif // IVF_REORDER_REORDER_CUH
