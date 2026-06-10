/**
 * Stage3 CPU L2 距离搜索 Worker (SIMD 优化 + Early Abandon)
 */

#include "search/ivfflat/stage/ivfflat_fine_cpu_kernels.h"
#include "cpu/utils/cpu_affinity.h"
#include "utils/nsight_nvtx.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <atomic>
#include <stdexcept>

namespace cpu_stage3_detail {

void fine_search_worker_l2(
    int thread_id,
    int chunk_size,
    int n_dim,
    int n_probes,
    int k,
    const float* h_queries,
    const float* h_vectors,
    const int* h_cluster_sizes,
    const int* h_pvo_compact,
    const idx_t* h_top_nprobe_index,
    const idx_t* h_reordered_indices,
    float* h_topk_dist_out,
    idx_t* h_topk_index_out,
    std::atomic<int>& next_query,
    int query_batch_size)
{
    if (k != 10) {
        throw std::runtime_error("Stage3-CPU L2 version currently requires k == 10");
    }

    TopK10 topk;

    while (true) {
        int q_start = next_query.fetch_add(chunk_size, std::memory_order_relaxed);
        if (q_start >= query_batch_size) break;
        int q_end = std::min(q_start + chunk_size, query_batch_size);

        for (int q = q_start; q < q_end; ++q) {
            const float* qq = h_queries + (size_t)q * n_dim;
            topk.reset();

            for (int p = 0; p < n_probes; ++p) {
                const idx_t ci = h_top_nprobe_index[(size_t)q * n_probes + p];
                if (ci < 0) continue;

                const int n_vec = h_cluster_sizes[ci];
                const int offset = h_pvo_compact[ci];
                const float* cluster_vectors = h_vectors + (size_t)offset * n_dim;

                for (int v = 0; v < n_vec; ++v) {
                    const int compact_id = offset + v;
                    const float* vv = cluster_vectors + (size_t)v * n_dim;
                    const float upper_bound = topk.threshold();
                    float dist = cpu_simd::l2_sqr_early_abandon_avx2(qq, vv, n_dim, upper_bound);
                    topk.push(dist, compact_id);
                }
            }

            topk.sort_ascending();

            float* out_d = h_topk_dist_out + (size_t)q * k;
            idx_t* out_i   = h_topk_index_out + (size_t)q * k;

            for (int i = 0; i < k; ++i) {
                if (i < topk.size) {
                    out_d[i] = topk.dist[i];
                    out_i[i] = h_reordered_indices[topk.id[i]];
                } else {
                    out_d[i] = FLT_MAX;
                    out_i[i] = -1;
                }
            }
        }
    }
}

} // namespace cpu_stage3_detail
