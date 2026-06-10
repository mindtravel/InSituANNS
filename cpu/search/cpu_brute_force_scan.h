#ifndef CPU_BRUTE_FORCE_SCAN_H
#define CPU_BRUTE_FORCE_SCAN_H

#include <vector>
#include <thread>
#include <algorithm>
#include <cmath>
#include <queue>
#include "cpu/utils/cpu_distance.h"
#include "cpu/utils/cpu_affinity.h"

/**
 * CPU 暴力扫描实现（多线程，使用优先队列优化内存）
 *
 * 直接计算所有 query 与所有 data 向量的距离，并选择 topk
 * 使用最小堆维护 topk 个元素，避免存储所有 (dist, index) 对
 *
 * @param h_query 查询向量 [n_query, n_dim]
 * @param h_data 数据向量 [n_data, n_dim]
 * @param n_query 查询数量
 * @param n_data 数据数量
 * @param n_dim 维度
 * @param k 要选择的 topk 数量
 * @param distance_mode 距离类型 (L2_DISTANCE 或 COSINE_DISTANCE)
 * @param h_topk_dist 输出：topk 距离 [n_query, k]
 * @param h_topk_index 输出：topk 索引 [n_query, k]
 */
inline void cpu_brute_force_scan(
    const float* h_query,
    const float* h_data,
    int n_query,
    int n_data,
    int n_dim,
    int k,
    int distance_mode,
    float* h_topk_dist,
    idx_t* h_topk_index)
{
    // 1. 预计算所有向量的 L2 范数，避免重复计算
    std::vector<float> query_norms(n_query);
    std::vector<float> data_norms(n_data);

    for (int q = 0; q < n_query; ++q) {
        float norm = 0.0f;
        for (int i = 0; i < n_dim; ++i) {
            float v = h_query[q * n_dim + i];
            norm += v * v;
        }
        query_norms[q] = norm;
    }

    for (int d = 0; d < n_data; ++d) {
        float norm = 0.0f;
        for (int i = 0; i < n_dim; ++i) {
            float v = h_data[d * n_dim + i];
            norm += v * v;
        }
        data_norms[d] = norm;
    }

    // 2. 使用物理核心并行，并绑定CPU亲和性
    insituann::parallel_chunk_on_physical_cores(n_query,
        [&](int start, int end, int core_id) {
            (void)core_id;
            for (int q = start; q < end; ++q) {
                // 使用最大堆（存储距离的相反数）来维护最小的 k 个元素
                std::priority_queue<std::pair<float, idx_t>> heap;

                const float* q_vec = h_query + q * n_dim;
                const float q_norm = query_norms[q];

                for (int d = 0; d < n_data; ++d) {
                    const float* d_vec = h_data + d * n_dim;
                    const float d_norm = data_norms[d];

                    // 计算 dot product
                    float dot = 0.0f;
                    for (int i = 0; i < n_dim; ++i) {
                        dot += q_vec[i] * d_vec[i];
                    }

                    float dist;
                    if (distance_mode == L2_DISTANCE) {
                        dist = q_norm + d_norm - 2.0f * dot;
                    } else {
                        float cos_sim = dot / (std::sqrt(q_norm) * std::sqrt(d_norm));
                        dist = 1.0f - cos_sim;
                    }

                    // 维护 topk
                    if (static_cast<int>(heap.size()) < k) {
                        heap.emplace(dist, static_cast<idx_t>(d));
                    } else if (dist < heap.top().first) {
                        heap.pop();
                        heap.emplace(dist, static_cast<idx_t>(d));
                    }
                }

                // 从堆中提取结果（堆是最大堆，需要逆序）
                for (int i = k - 1; i >= 0 && !heap.empty(); --i) {
                    auto& item = heap.top();
                    h_topk_dist[q * k + i] = item.first;
                    h_topk_index[q * k + i] = item.second;
                    heap.pop();
                }
            }
        });
}

#endif // CPU_BRUTE_FORCE_SCAN_H
