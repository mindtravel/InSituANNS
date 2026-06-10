// cluster_reorder.cu
// 基于 Cluster 的原地重排（American Flag / In-Place Bucket Permutation）
#include "reorder/reorder.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// ============================================================
// 基于 Cluster 的原地重排（向量版）
// ============================================================

void cpu_cluster_reorder_vectors_inplace(
    float* h_data,
    idx_t* h_cluster_id,
    int n, int dim, int k
) {
    if (n <= 0 || dim <= 0 || k <= 0) {
        return;
    }

    // Step 1: 计算 counts[c]
    std::vector<int> counts(k, 0);
    for (int i = 0; i < n; ++i) {
        int c = h_cluster_id[i];
        if (c >= 0 && c < k) {
            counts[c]++;
        }
    }

    // Step 2: 计算 offsets[c] 和 next_free[c]
    std::vector<int> offsets(k, 0);
    std::vector<int> next_free(k, 0);
    for (int c = 1; c < k; ++c) {
        offsets[c] = offsets[c-1] + counts[c-1];
    }
    for (int c = 0; c < k; ++c) {
        next_free[c] = offsets[c];
    }

    // Step 3: 原地分桶
    for (int c = 0; c < k; ++c) {
        int start = offsets[c];
        int end = start + counts[c];

        for (int i = start; i < end; ++i) {
            int current_c = h_cluster_id[i];

            // 如果当前元素已经在正确的 bucket 里，跳过
            if (current_c == c) {
                continue;
            }

            // 否则，把它 swap 到正确的 bucket 里
            // 直到当前位置 i 终于放进了属于当前 bucket 的元素
            while (true) {
                int dst = next_free[current_c];

                // 交换数据 - 使用 64-bit 索引避免溢出
                size_t i_base = (size_t)i * dim;
                size_t dst_base = (size_t)dst * dim;
                for (int d = 0; d < dim; ++d) {
                    float tmp = h_data[i_base + d];
                    h_data[i_base + d] = h_data[dst_base + d];
                    h_data[dst_base + d] = tmp;
                }

                // 同步交换 cluster_id
                int tmp_c = h_cluster_id[i];
                h_cluster_id[i] = h_cluster_id[dst];
                h_cluster_id[dst] = tmp_c;

                // 更新 next_free
                next_free[current_c]++;

                // 现在检查被 swap 回来的元素的 cluster_id
                current_c = h_cluster_id[i];

                // 如果它属于当前 bucket，说明当前位置 i 终于放对了，跳出
                if (current_c == c) {
                    break;
                }
            }
        }
    }
}

// ============================================================
// 基于 Cluster 的原地重排（索引版）
// ============================================================

void cpu_cluster_reorder_indices_inplace(
    idx_t* h_indices,
    idx_t* h_cluster_id,
    int n, int k
) {
    if (n <= 0 || k <= 0) {
        return;
    }

    // Step 1: 计算 counts[c]
    std::vector<int> counts(k, 0);
    for (int i = 0; i < n; ++i) {
        int c = h_cluster_id[i];
        if (c >= 0 && c < k) {
            counts[c]++;
        }
    }

    // Step 2: 计算 offsets[c] 和 next_free[c]
    std::vector<int> offsets(k, 0);
    std::vector<int> next_free(k, 0);
    for (int c = 1; c < k; ++c) {
        offsets[c] = offsets[c-1] + counts[c-1];
    }
    for (int c = 0; c < k; ++c) {
        next_free[c] = offsets[c];
    }

    // Step 3: 原地分桶
    for (int c = 0; c < k; ++c) {
        int start = offsets[c];
        int end = start + counts[c];

        for (int i = start; i < end; ++i) {
            int current_c = h_cluster_id[i];

            // 如果当前元素已经在正确的 bucket 里，跳过
            if (current_c == c) {
                continue;
            }

            // 否则，把它 swap 到正确的 bucket 里
            // 直到当前位置 i 终于放进了属于当前 bucket 的元素
            while (true) {
                int dst = next_free[current_c];

                // 交换索引
                idx_t tmp = h_indices[i];
                h_indices[i] = h_indices[dst];
                h_indices[dst] = tmp;

                // 同步交换 cluster_id
                int tmp_c = h_cluster_id[i];
                h_cluster_id[i] = h_cluster_id[dst];
                h_cluster_id[dst] = tmp_c;

                // 更新 next_free
                next_free[current_c]++;

                // 现在检查被 swap 回来的元素的 cluster_id
                current_c = h_cluster_id[i];

                // 如果它属于当前 bucket，说明当前位置 i 终于放对了，跳出
                if (current_c == c) {
                    break;
                }
            }
        }
    }
}
