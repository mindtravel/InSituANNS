/**
 * CUDA Utility Kernels Implementation
 *
 * Common utility kernels used across multiple modules in insituann.
 */

#include "pch.h"
#include "utils.cuh"
#include <cfloat>
#include <cstdlib>
#include <iomanip>
#include <algorithm>
#include <vector>

#if IVF_DEBUG_INDEX_RANGE
// 全局运行期开关，默认 false；可通过环境变量 IVF_DEBUG_INDEX_RANGE=1 或代码直接赋值开启
bool g_ivf_debug_index_range = ([]() -> bool {
    const char* env = std::getenv("IVF_DEBUG_INDEX_RANGE");
    return env && env[0] == '1';
})();
#endif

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
    int n_total_clusters)
{
    // 2D grid 支持：blockIdx.x = query_id, blockIdx.y = probe_block_id
    const int query_id = blockIdx.x;
    const int probe_block_id = blockIdx.y;
    const int probe_local_id = probe_block_id * blockDim.x + threadIdx.x;

    if (query_id >= n_query || probe_local_id >= k) return;

    const int idx = query_id * k + probe_local_id;
    idx_t cluster_id = d_topk_index[idx];

    // 边界检查：只统计有效的cluster
    if (cluster_id >= 0 && cluster_id < n_total_clusters) {
        atomicAdd(&d_cluster_query_count[static_cast<int>(cluster_id)], 1);
    }
}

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
    int n_total_clusters)
{
    // 使用 2D grid 支持：blockIdx.x = query, blockIdx.y = probe block, threadIdx.x = probe in block
    const int query_id = blockIdx.x;
    if (query_id >= n_query) return;

    const int rank = blockIdx.y * blockDim.x + threadIdx.x;
    if (rank >= k) return;

    idx_t cluster_id = d_topk_index[query_id * k + rank];

    // 边界检查：只处理有效的cluster
    if (cluster_id >= 0 && cluster_id < n_total_clusters) {
        // 使用原子操作获取写入位置
        int write_pos = atomicAdd(&d_cluster_write_pos[static_cast<int>(cluster_id)], 1);
        d_cluster_query_data[write_pos] = query_id;
        if (d_cluster_query_probe_indices) {
            d_cluster_query_probe_indices[write_pos] = rank;  // rank就是probe_index_in_query
        }
    }
}

__global__ void build_active_cluster_ids_from_offsets_kernel(
    const int* d_cluster_query_offset,
    int* d_active_cluster_ids,
    int* d_active_cluster_count,
    int n_total_clusters)
{
    const int cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= n_total_clusters) return;
    if (d_cluster_query_offset[cid] == d_cluster_query_offset[cid + 1]) return;
    const int pos = atomicAdd(d_active_cluster_count, 1);
    d_active_cluster_ids[pos] = cid;
}

__global__ void build_active_cluster_compact_kernel(
    const int* d_cluster_query_count,
    int* d_active_cluster_ids,
    int* d_active_cluster_count,
    int* d_cluster_to_active_pos,
    int* d_compact_cluster_query_count,
    int n_total_clusters)
{
    const int cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= n_total_clusters) return;
    const int count = d_cluster_query_count[cid];
    if (count <= 0) return;
    const int pos = atomicAdd(d_active_cluster_count, 1);
    d_active_cluster_ids[pos] = cid;
    d_cluster_to_active_pos[cid] = pos;
    d_compact_cluster_query_count[pos] = count;
}

__global__ void build_compact_cluster_query_mapping_kernel(
    const idx_t* d_topk_index,
    const int* d_cluster_to_active_pos,
    const int* d_compact_cluster_query_offset,
    int* d_compact_cluster_query_data,
    int* d_compact_cluster_write_pos,
    int n_query,
    int k,
    int n_total_clusters)
{
    const int query_id = blockIdx.x;
    if (query_id >= n_query) return;
    const int rank = blockIdx.y * blockDim.x + threadIdx.x;
    if (rank >= k) return;
    const idx_t cluster_id_raw = d_topk_index[(size_t)query_id * (size_t)k + (size_t)rank];
    if (cluster_id_raw < 0 || cluster_id_raw >= n_total_clusters) return;
    const int cid = static_cast<int>(cluster_id_raw);
    const int active_pos = d_cluster_to_active_pos[cid];
    if (active_pos < 0) return;
    const int write_pos = atomicAdd(&d_compact_cluster_write_pos[active_pos], 1);
    d_compact_cluster_query_data[write_pos] = query_id;
}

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
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_size) return;

    d_topk_dist_probe[idx] = FLT_MAX;
    d_topk_index_probe[idx] = static_cast<idx_t>(-1);
}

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
) {
    const int entry_id = blockIdx.x;
    if (entry_id >= entry_count) return;
    int q_start = d_entry_query_start[entry_start + entry_id];
    int q_count = d_entry_query_count[entry_start + entry_id];
    for (int i = threadIdx.x; i < q_count * k; i += blockDim.x) {
        int qi = i / k, ki = i % k;
        int eq_idx = q_start + qi;
        int query_id = d_entry_queries[eq_idx];
        int probe_idx = d_entry_probe_indices[eq_idx];
        int pos = (query_id * n_probe_slots + probe_idx) * k + ki;
        idx_t v = d_topk_index[pos];
        if (v >= 0) d_topk_index[pos] = v + base_offset;
    }
}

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
) {
    int max_candidates_per_query = n_probes * k;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_query * k;
    if (idx >= total) return;

    int query_id = idx / k;

    idx_t candidate_pos = d_topk_index[idx];
    if (candidate_pos >= 0 && candidate_pos < max_candidates_per_query) {
        idx_t original_idx = d_candidate_indices[query_id * max_candidates_per_query + static_cast<int>(candidate_pos)];
#if IVF_DEBUG_INDEX_RANGE
        if (original_idx < -1 || original_idx > 200000000) {
            printf("[map_candidate DEBUG] idx=%d query=%d rank=%d candidate_pos=%lld -> original_idx=%lld (SUSPICIOUS)\n",
                idx, query_id, idx % k, (long long)candidate_pos, (long long)original_idx);
        }
#endif
        d_topk_index[idx] = original_idx;
    } else {
        d_topk_index[idx] = static_cast<idx_t>(-1);
    }
}

/**
 * Kernel: 计算每个cluster会产生多少个entry（第一阶段：计算entry数量）
 *
 * 线程模型：
 * - gridDim.x = n_total_clusters (每个block处理一个cluster)
 * - blockDim.x = 1 (单个线程)
 *
 * 对于每个cluster，计算其query数量，然后计算需要多少个entry（每组kQueriesPerBlock个query）
 */
__global__ void count_entries_per_cluster_kernel(
    const int* d_cluster_query_offset,  // [n_total_clusters + 1] CSR格式的offset
    int* d_entry_count_per_cluster,  // [n_total_clusters] 输出：每个cluster产生的entry数量
    int n_total_clusters,
    int kQueriesPerBlock)
{
    const int cluster_id = blockIdx.x;
    if (cluster_id >= n_total_clusters) return;

    int query_start = d_cluster_query_offset[cluster_id];
    int query_end = d_cluster_query_offset[cluster_id + 1];
    int n_queries = query_end - query_start;

    // 计算这个cluster需要多少个entry（每组kQueriesPerBlock个query）
    int n_entries = (n_queries > 0) ? (n_queries + kQueriesPerBlock - 1) / kQueriesPerBlock : 0;
    d_entry_count_per_cluster[cluster_id] = n_entries;
}

/**
 * Kernel: 构建entry数据（第二阶段：填充entry数组）
 *
 * 线程模型：
 * - gridDim.x = n_total_clusters (每个block处理一个cluster)
 * - blockDim.x = 1 (单个线程)
 *
 * 对于每个cluster，将其query分组为entry，并写入entry数组
 *
 * 注意：d_entry_queries 是扁平化的数组，包含所有 entry 的 query（按 entry 顺序排列）
 * 需要计算每个 cluster 在 d_entry_queries 中的起始位置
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
    int kQueriesPerBlock)
{
    const int cluster_id = blockIdx.x;
    if (cluster_id >= n_total_clusters) return;

    int query_start = d_cluster_query_offset[cluster_id];
    int query_end = d_cluster_query_offset[cluster_id + 1];
    int n_queries = query_end - query_start;

    if (n_queries == 0) return;  // 跳过没有query的cluster

    int entry_start = d_entry_offset[cluster_id];
    int entry_idx = entry_start;

    // 计算这个cluster在entry queries数组中的起始位置
    int cluster_entry_query_start = d_entry_query_offset[cluster_id];
    int current_query_offset = cluster_entry_query_start;

    // 将query分组为entry（每组kQueriesPerBlock个）
    for (int batch_start = 0; batch_start < n_queries; batch_start += kQueriesPerBlock) {
        int batch_size = min(kQueriesPerBlock, n_queries - batch_start);

        // 写入entry元数据
        d_entry_cluster_id[entry_idx] = cluster_id;
        d_entry_query_start[entry_idx] = current_query_offset;
        d_entry_query_count[entry_idx] = batch_size;

        // 写入这个entry的query和probe_indices
        for (int i = 0; i < batch_size; ++i) {
            int query_idx = query_start + batch_start + i;
            d_entry_queries[current_query_offset + i] = d_cluster_query_data[query_idx];
            d_entry_probe_indices[current_query_offset + i] = d_cluster_query_probe_indices[query_idx];
        }

        current_query_offset += batch_size;
        entry_idx++;
    }
}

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
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_query * k;

    if (idx < total) {
        idx_t reordered_idx = d_reordered_index_in[idx];
        if (reordered_idx >= 0 && reordered_idx < n_total_vectors) {
            d_original_index_out[idx] = d_reordered_indices[static_cast<int>(reordered_idx)];
        } else {
            d_original_index_out[idx] = static_cast<idx_t>(-1);
        }
    }
}

/**
 * 回表：将重排后的索引转换为原始索引（内部实现）
 */
void ivf_lookup_reordered_to_original(
    const idx_t* d_reordered_indices,
    const idx_t* d_reordered_index_in,
    idx_t* d_original_index_out,
    int n_query,
    int k,
    int n_total_vectors
) {
    if (!d_reordered_indices || !d_reordered_index_in || !d_original_index_out) {
        fprintf(stderr, "[ERROR] ivf_lookup_reordered_to_original: 输入指针为null\n");
        throw std::invalid_argument("input pointers must not be null");
    }

    if (n_query <= 0 || k <= 0) {
        fprintf(stderr, "[ERROR] ivf_lookup_reordered_to_original: 无效参数 - n_query=%d, k=%d\n", n_query, k);
        throw std::invalid_argument("invalid parameters");
    }

    // 启动 GPU kernel
    dim3 block_size(256);
    dim3 grid_size((n_query * k + block_size.x - 1) / block_size.x);

    lookup_original_indices_kernel<<<grid_size, block_size>>>(
        d_reordered_indices,
        d_reordered_index_in,
        d_original_index_out,
        n_query,
        k,
        n_total_vectors
    );

    cudaDeviceSynchronize();
    CHECK_CUDA_ERRORS;
}
