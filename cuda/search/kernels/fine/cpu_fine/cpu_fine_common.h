#ifndef INSITUANN_CPU_FINE_COMMON_H
#define INSITUANN_CPU_FINE_COMMON_H

/**
 * CPU fine search 内部共用：
 *   - TopK 最小/最大堆
 *   - 变体统一的外层循环（OpenMP + top-k 维护）
 *
 * kernel 开发者只需要实现 distance kernel（标量 / SIMD / tiled / AoSoA），
 * 外层循环统一封装在 run_cpu_fine_host<> 模板中。
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "cpu_fine.h"

namespace insituann {
namespace cpu_fine {

/** Max-heap-of-topk：维护最小的 K 个 (dist, idx)。
 *  push 是 O(log K)，对 K=10 开销极低。
 */
struct TopKHeap {
    int k;
    int size = 0;
    float* dists;   /* heap root = 当前第 K 近中最差的 */
    int*   idxs;

    void init(int k_, float* dist_buf, int* idx_buf) {
        k = k_;
        size = 0;
        dists = dist_buf;
        idxs = idx_buf;
    }

    static inline void sift_down(float* d, int* i, int n, int pos) {
        while (true) {
            int l = 2 * pos + 1;
            int r = 2 * pos + 2;
            int largest = pos;
            if (l < n && d[l] > d[largest]) largest = l;
            if (r < n && d[r] > d[largest]) largest = r;
            if (largest == pos) break;
            std::swap(d[pos], d[largest]);
            std::swap(i[pos], i[largest]);
            pos = largest;
        }
    }

    static inline void sift_up(float* d, int* i, int pos) {
        while (pos > 0) {
            int parent = (pos - 1) / 2;
            if (d[parent] >= d[pos]) break;
            std::swap(d[pos], d[parent]);
            std::swap(i[pos], i[parent]);
            pos = parent;
        }
    }

    inline void push(float dist, int idx) {
        if (size < k) {
            dists[size] = dist;
            idxs[size] = idx;
            ++size;
            sift_up(dists, idxs, size - 1);
        } else if (dist < dists[0]) {
            dists[0] = dist;
            idxs[0] = idx;
            sift_down(dists, idxs, size, 0);
        }
    }

    inline float worst() const {
        return size > 0 ? dists[0] : std::numeric_limits<float>::infinity();
    }

    /** 原地排序：升序（按 dist 升序）。heap 被破坏，但我们不再使用它。
     *  对 topk 很小（≤ 几十）时，插入排序比 std::sort 更快且无分配。 */
    inline void sort_ascending() {
        for (int i = 1; i < size; ++i) {
            float d = dists[i];
            int   x = idxs[i];
            int j = i - 1;
            while (j >= 0 && dists[j] > d) {
                dists[j + 1] = dists[j];
                idxs[j + 1]  = idxs[j];
                --j;
            }
            dists[j + 1] = d;
            idxs[j + 1]  = x;
        }
    }
};

/** 填充输出：如果 heap 没攒够 k 个候选，用 (+inf, -1) 补齐。 */
inline void finalize_topk(TopKHeap& h, float* out_dist, int* out_idx, int k) {
    h.sort_ascending();
    for (int j = h.size; j < k; ++j) {
        h.dists[j] = std::numeric_limits<float>::infinity();
        h.idxs[j] = -1;
    }
    if (out_dist != h.dists) std::memcpy(out_dist, h.dists, k * sizeof(float));
    if (out_idx  != h.idxs)  std::memcpy(out_idx,  h.idxs,  k * sizeof(int));
}

}  // namespace cpu_fine
}  // namespace insituann

#endif  /* INSITUANN_CPU_FINE_COMMON_H */
