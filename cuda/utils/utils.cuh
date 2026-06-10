#ifndef INSITUANN_CUDA_UTILS_CUH
#define INSITUANN_CUDA_UTILS_CUH

#include "pch.h"
#include "utils/cuda_fill.cuh"
#include "utils/cuda_scan.cuh"

/**
 * Kernel: 并行统计每个cluster被多少个query使用
 *
 * 线程模型：
 * - gridDim.x = n_query (每个block处理一个query)
 * - blockDim.x = k (每个block的线程数，对应每个query的k个probe)
 * - 每个线程处理一个query的一个probe
 *
 * 使用原子操作来统计每个cluster的query数量
 */
__global__ void count_cluster_queries_kernel(
    const idx_t* d_topk_index,  // [n_query * k] 粗筛结果：每个query的topk cluster索引
    int* d_cluster_query_count,  // [n_total_clusters] 输出：每个cluster的query数量
    int n_query,
    int k,
    int n_total_clusters
);

/**
 * Kernel: 构建cluster-query映射的CSR格式数据
 *
 * 线程模型：
 * - gridDim.x = n_query (每个block处理一个query)
 * - blockDim.x = k (每个block的线程数，对应每个query的k个probe)
 * - 每个线程处理一个query的一个probe
 *
 * 使用原子操作来确定每个cluster-query对的写入位置
 */
__global__ void build_cluster_query_mapping_kernel(
    const idx_t* d_topk_index,  // [n_query * k] 粗筛结果
    const int* d_cluster_query_offset,  // [n_total_clusters + 1] CSR格式的offset
    int* d_cluster_query_data,  // [total_entries] CSR格式的data：query_id
    int* d_cluster_query_probe_indices,  // [total_entries] probe在query中的索引
    int* d_cluster_write_pos,  // [n_total_clusters] 每个cluster的当前写入位置（临时数组）
    int n_query,
    int k,
    int n_total_clusters
);

__global__ void build_active_cluster_ids_from_offsets_kernel(
    const int* d_cluster_query_offset,
    int* d_active_cluster_ids,
    int* d_active_cluster_count,
    int n_total_clusters
);

__global__ void build_active_cluster_compact_kernel(
    const int* d_cluster_query_count,
    int* d_active_cluster_ids,
    int* d_active_cluster_count,
    int* d_cluster_to_active_pos,
    int* d_compact_cluster_query_count,
    int n_total_clusters
);

__global__ void build_compact_cluster_query_mapping_kernel(
    const idx_t* d_topk_index,
    const int* d_cluster_to_active_pos,
    const int* d_compact_cluster_query_offset,
    int* d_compact_cluster_query_data,
    int* d_compact_cluster_write_pos,
    int n_query,
    int k,
    int n_total_clusters
);

/**
 * Kernel: 初始化输出内存为无效值（FLT_MAX 和 -1）
 *
 * 用于初始化 top-k 结果缓冲区，将距离初始化为 FLT_MAX，索引初始化为 -1
 *
 * 线程模型：
 * - 一维 grid，每个线程处理一个元素
 * - total_size = n_query * n_probes * k（或类似的总元素数）
 */
__global__ void init_invalid_values_kernel(
    float* __restrict__ d_topk_dist_probe,  // [total_size] - 输出，初始化为 FLT_MAX
    idx_t* __restrict__ d_topk_index_probe,  // [total_size] - 输出，初始化为 -1
    int total_size  // 总元素数
);

/**
 * Kernel: 对指定 entry 范围的输出 slot 的索引加上 base_offset（producer-consumer 用）
 * 仅对 >= 0 的索引加 offset，-1 保持不变
 */
__global__ void add_base_offset_to_block_slots_kernel(
    const int* d_entry_queries,
    const int* d_entry_probe_indices,
    const int* d_entry_query_start,
    const int* d_entry_query_count,
    int entry_start,
    int entry_count,
    idx_t base_offset,
    idx_t* d_topk_index,
    int n_probe_slots,
    int k
);

/**
 * Kernel: 映射候选索引回原始向量索引
 *
 * 将 select_k 返回的候选数组位置索引映射回原始向量索引
 *
 * 线程模型：
 * - 一维 grid，每个线程处理一个 top-k 结果位置
 * - total = n_query * k
 */
__global__ void map_candidate_indices_kernel(
    const idx_t* __restrict__ d_candidate_indices,  // [n_query][n_probes * k] 原始索引数组
    idx_t* __restrict__ d_topk_index,  // [n_query][k] - 输入是候选位置，输出是原始索引
    int n_query,
    int n_probes,
    int k
);

/**
 * Kernel: 计算每个cluster会产生多少个entry（第一阶段：计算entry数量）
 *
 * 线程模型：
 * - gridDim.x = n_total_clusters (每个block处理一个cluster)
 * - blockDim.x = 1 (单个线程)
 */
__global__ void count_entries_per_cluster_kernel(
    const int* d_cluster_query_offset,  // [n_total_clusters + 1] CSR格式的offset
    int* d_entry_count_per_cluster,  // [n_total_clusters] 输出：每个cluster产生的entry数量
    int n_total_clusters,
    int kQueriesPerBlock);

/**
 * Kernel: 构建entry数据（第二阶段：填充entry数组）
 *
 * 线程模型：
 * - gridDim.x = n_total_clusters (每个block处理一个cluster)
 * - blockDim.x = 1 (单个线程)
 */
__global__ void build_entry_data_kernel(
    const int* d_cluster_query_offset,  // [n_total_clusters + 1] CSR格式的offset
    const int* d_cluster_query_data,  // [total_entries] CSR格式的data：query_id
    const int* d_cluster_query_probe_indices,  // [total_entries] probe在query中的索引
    const int* d_entry_offset,  // [n_total_clusters + 1] entry的offset（CSR格式）
    const int* d_entry_query_offset,  // [n_total_clusters + 1] 每个cluster在d_entry_queries中的起始位置
    int* d_entry_cluster_id,  // [n_entry] 输出：每个entry对应的cluster_id
    int* d_entry_query_start,  // [n_entry] 输出：每个entry的query起始位置（在d_entry_queries中的偏移）
    int* d_entry_query_count,  // [n_entry] 输出：每个entry的query数量
    int* d_entry_queries,  // [total_queries_in_entries] 输出：所有entry的query列表
    int* d_entry_probe_indices,  // [total_queries_in_entries] 输出：所有entry的probe_indices
    int n_total_clusters,
    int kQueriesPerBlock);

/**
 * Kernel: 回表操作 - 将重排后的索引转换为原始索引
 *
 * 线程模型：
 * - 一维 grid，每个线程处理一个 top-k 结果位置
 * - total = n_query * k
 *
 * @param d_reordered_indices  device 指针：重排后的索引映射数组 [n_total_vectors]
 * @param d_reordered_index_in  device 指针：输入的重排后索引 [n_query * k]
 * @param d_original_index_out  device 指针：输出的原始索引 [n_query * k]
 * @param n_query               查询数量
 * @param k                     top-k 数量
 */
__global__ void lookup_original_indices_kernel(
    const idx_t* __restrict__ d_reordered_indices,
    const idx_t* __restrict__ d_reordered_index_in,
    idx_t* __restrict__ d_original_index_out,
    int n_query,
    int k,
    int n_total_vectors
);

/**
 * 回表：将重排后的索引转换为原始索引（内部实现，供 ivf_search 管线使用）
 *
 * @param d_reordered_indices  device 指针：重排后的索引映射数组 [n_total_vectors]
 * @param d_reordered_index_in  device 指针：输入的重排后索引 [n_query * k]
 * @param d_original_index_out  device 指针：输出的原始索引 [n_query * k]
 * @param n_query               查询数量
 * @param k                     top-k 数量
 * @param n_total_vectors       向量总数（用于边界检查）
 */
void ivf_lookup_reordered_to_original(
    const idx_t* d_reordered_indices,
    const idx_t* d_reordered_index_in,
    idx_t* d_original_index_out,
    int n_query,
    int k,
    int n_total_vectors
);

#endif // INSITUANN_CUDA_UTILS_CUH
