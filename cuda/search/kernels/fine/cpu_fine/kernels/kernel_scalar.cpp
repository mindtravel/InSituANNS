#include "search/kernels/fine/cpu_fine/kernels/kernel_scalar.h"
#include "search/kernels/fine/cpu_fine/cpu_fine_common.h"
#include "search/kernels/fine/cpu_fine/topk_local.h"

#include <omp.h>

#include <algorithm>
#include <cstddef>
#include <vector>

namespace insituann {
namespace cpu_fine {

static constexpr int kPrefetchAhead = 8;

static inline void prefetch_vec_T0(const float* p, int dim) {
    for (int i = 0; i < dim; i += 16) {
        __builtin_prefetch(p + i, 0, 3);
    }
}

static inline void l2_sq_scalar_q4(
    const float* q0, const float* q1, const float* q2, const float* q3,
    const float* v, int dim,
    float& o0, float& o1, float& o2, float& o3
) {
    o0 = o1 = o2 = o3 = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float a0 = q0[i] - v[i]; o0 += a0 * a0;
        float a1 = q1[i] - v[i]; o1 += a1 * a1;
        float a2 = q2[i] - v[i]; o2 += a2 * a2;
        float a3 = q3[i] - v[i]; o3 += a3 * a3;
    }
}

static inline float l2_sq_scalar_q1(const float* q, const float* v, int dim) {
    float out = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float d = q[i] - v[i];
        out += d * d;
    }
    return out;
}

struct ClusterTask {
    int cid;
    int qlist_start;
    int qlist_end;
};

static long long cpu_fine_kernel_v7_scalar_impl(
    const float* h_base,
    const long long* h_cluster_offsets,
    const int* h_cluster_counts,
    const float* h_query,
    const idx_t* h_coarse_cluster_ids,
    const int* h_cluster_query_offsets,
    const int* h_cluster_query_list,
    int n_query,
    int dim,
    int n_total_clusters,
    int n_probes,
    int topk,
    int distance_mode,
    int num_threads,
    int* h_topk_local_idx,
    float* h_topk_dist,
    float* scratch_thread_dists,
    int* scratch_thread_idxs,
    int* scratch_thread_sizes,
    uint8_t* scratch_thread_touched
) {
    (void)distance_mode;
    if (num_threads <= 0) num_threads = omp_get_max_threads();

    std::vector<int> owned_cluster_query_offset;
    std::vector<int> owned_cluster_query_list;
    const int* cluster_query_offset_ptr = h_cluster_query_offsets;
    const int* cluster_query_list_ptr = h_cluster_query_list;
    if (!cluster_query_offset_ptr || !cluster_query_list_ptr) {
        std::vector<int> cluster_query_count(n_total_clusters, 0);
        for (int qi = 0; qi < n_query; ++qi) {
            for (int pi = 0; pi < n_probes; ++pi) {
                int cid = static_cast<int>(h_coarse_cluster_ids[(size_t)qi * n_probes + pi]);
                if (cid >= 0 && cid < n_total_clusters) cluster_query_count[cid]++;
            }
        }
        owned_cluster_query_offset.assign((size_t)n_total_clusters + 1, 0);
        for (int c = 0; c < n_total_clusters; ++c) {
            owned_cluster_query_offset[c + 1] = owned_cluster_query_offset[c] + cluster_query_count[c];
        }
        owned_cluster_query_list.resize(owned_cluster_query_offset[n_total_clusters]);
        std::vector<int> wpos(n_total_clusters, 0);
        for (int qi = 0; qi < n_query; ++qi) {
            for (int pi = 0; pi < n_probes; ++pi) {
                int cid = static_cast<int>(h_coarse_cluster_ids[(size_t)qi * n_probes + pi]);
                if (cid >= 0 && cid < n_total_clusters) {
                    int pos = owned_cluster_query_offset[cid] + wpos[cid]++;
                    owned_cluster_query_list[pos] = qi;
                }
            }
        }
        cluster_query_offset_ptr = owned_cluster_query_offset.data();
        cluster_query_list_ptr = owned_cluster_query_list.data();
    }

    int T = num_threads;
    const size_t touch_elems = (size_t)T * (size_t)n_query;
    float* th_dists = scratch_thread_dists;
    int* th_idxs = scratch_thread_idxs;
    int* th_sizes = scratch_thread_sizes;
    uint8_t* th_touched = scratch_thread_touched;
    std::fill(th_touched, th_touched + touch_elems, (uint8_t)0);

    std::vector<ClusterTask> tasks;
    tasks.reserve(std::min(n_total_clusters, n_query * n_probes));
    for (int cid = 0; cid < n_total_clusters; ++cid) {
        int qlist_start = cluster_query_offset_ptr[cid];
        int qlist_end = cluster_query_offset_ptr[cid + 1];
        if (qlist_start == qlist_end) continue;
        if (h_cluster_counts[cid] <= 0) continue;
        tasks.push_back({cid, qlist_start, qlist_end});
    }

    long long total_fma = 0;
    #pragma omp parallel num_threads(T) reduction(+:total_fma)
    {
        int tid = omp_get_thread_num();
        float* my_dists = th_dists + (size_t)tid * n_query * topk;
        int* my_idxs = th_idxs + (size_t)tid * n_query * topk;
        int* my_sizes = th_sizes + (size_t)tid * n_query;
        uint8_t* my_touched = th_touched + (size_t)tid * n_query;

        auto push_local = [&](int qid, float d, int gidx) {
            LocalTopK h{0, my_dists + (size_t)qid * topk, my_idxs + (size_t)qid * topk};
            if (!my_touched[qid]) {
                my_touched[qid] = 1;
                my_sizes[qid] = 0;
            }
            h.size = my_sizes[qid];
            h.push(d, gidx, topk);
            my_sizes[qid] = h.size;
        };

        const int task_count = static_cast<int>(tasks.size());
        #pragma omp for schedule(dynamic, 1)
        for (int task_id = 0; task_id < task_count; ++task_id) {
            const ClusterTask& task = tasks[(size_t)task_id];
            const int cid = task.cid;
            const int qlist_size = task.qlist_end - task.qlist_start;
            const long long base_off = h_cluster_offsets[cid];
            const int count = h_cluster_counts[cid];
            const int* qlist = cluster_query_list_ptr + task.qlist_start;

            int qi = 0;
            for (; qi + 4 <= qlist_size; qi += 4) {
                int q0 = qlist[qi + 0], q1 = qlist[qi + 1], q2 = qlist[qi + 2], q3 = qlist[qi + 3];
                const float* pq0 = h_query + (size_t)q0 * dim;
                const float* pq1 = h_query + (size_t)q1 * dim;
                const float* pq2 = h_query + (size_t)q2 * dim;
                const float* pq3 = h_query + (size_t)q3 * dim;
                int pf_end = std::min(kPrefetchAhead, count);
                for (int vi = 0; vi < pf_end; ++vi) prefetch_vec_T0(h_base + ((size_t)base_off + vi) * dim, dim);
                for (int vi = 0; vi < count; ++vi) {
                    int pf_vi = vi + kPrefetchAhead;
                    if (pf_vi < count) prefetch_vec_T0(h_base + ((size_t)base_off + pf_vi) * dim, dim);
                    const float* v = h_base + ((size_t)base_off + vi) * dim;
                    float d0, d1, d2, d3;
                    l2_sq_scalar_q4(pq0, pq1, pq2, pq3, v, dim, d0, d1, d2, d3);
                    int gidx = (int)(base_off + vi);
                    push_local(q0, d0, gidx);
                    push_local(q1, d1, gidx);
                    push_local(q2, d2, gidx);
                    push_local(q3, d3, gidx);
                }
                total_fma += (long long)count * dim * 4;
            }
            for (; qi < qlist_size; ++qi) {
                int qid = qlist[qi];
                const float* q = h_query + (size_t)qid * dim;
                int pf_end = std::min(kPrefetchAhead, count);
                for (int vi = 0; vi < pf_end; ++vi) prefetch_vec_T0(h_base + ((size_t)base_off + vi) * dim, dim);
                for (int vi = 0; vi < count; ++vi) {
                    int pf_vi = vi + kPrefetchAhead;
                    if (pf_vi < count) prefetch_vec_T0(h_base + ((size_t)base_off + pf_vi) * dim, dim);
                    const float* v = h_base + ((size_t)base_off + vi) * dim;
                    float d = l2_sq_scalar_q1(q, v, dim);
                    push_local(qid, d, (int)(base_off + vi));
                }
                total_fma += (long long)count * dim;
            }
        }
    }

    #pragma omp parallel for schedule(dynamic, 64) num_threads(T)
    for (int qi = 0; qi < n_query; ++qi) {
        float out_dist[1024];
        int out_idx[1024];
        TopKHeap g;
        g.init(topk, out_dist, out_idx);
        for (int t = 0; t < T; ++t) {
            if (!th_touched[(size_t)t * n_query + qi]) continue;
            int sz = th_sizes[(size_t)t * n_query + qi];
            const float* td = th_dists + ((size_t)t * n_query + qi) * topk;
            const int* ti = th_idxs + ((size_t)t * n_query + qi) * topk;
            for (int j = 0; j < sz; ++j) g.push(td[j], ti[j]);
        }
        finalize_topk(g, h_topk_dist + (size_t)qi * topk, h_topk_local_idx + (size_t)qi * topk, topk);
    }
    return total_fma;
}

long long cpu_fine_kernel_v7_scalar_with_scratch(
    const float* h_base,
    const float* /*h_base_aosoa*/,
    const long long* /*h_aosoa_offsets*/,
    const long long* h_cluster_offsets,
    const int* h_cluster_counts,
    const float* h_query,
    const idx_t* h_coarse_cluster_ids,
    int n_query,
    int dim,
    int n_total_clusters,
    int n_probes,
    int topk,
    int distance_mode,
    int num_threads,
    int* h_topk_local_idx,
    float* h_topk_dist,
    float* scratch_thread_dists,
    int* scratch_thread_idxs,
    int* scratch_thread_sizes,
    uint8_t* scratch_thread_touched
) {
    return cpu_fine_kernel_v7_scalar_impl(
        h_base, h_cluster_offsets, h_cluster_counts, h_query, h_coarse_cluster_ids,
        nullptr, nullptr, n_query, dim, n_total_clusters, n_probes, topk, distance_mode,
        num_threads, h_topk_local_idx, h_topk_dist,
        scratch_thread_dists, scratch_thread_idxs, scratch_thread_sizes, scratch_thread_touched);
}

long long cpu_fine_kernel_v7_scalar_with_metadata(
    const float* h_base,
    const long long* h_cluster_offsets,
    const int* h_cluster_counts,
    const float* h_query,
    const int* h_cluster_query_offsets,
    const int* h_cluster_query_list,
    int n_query,
    int dim,
    int n_total_clusters,
    int n_probes,
    int topk,
    int distance_mode,
    int num_threads,
    int* h_topk_local_idx,
    float* h_topk_dist,
    float* scratch_thread_dists,
    int* scratch_thread_idxs,
    int* scratch_thread_sizes,
    uint8_t* scratch_thread_touched
) {
    return cpu_fine_kernel_v7_scalar_impl(
        h_base, h_cluster_offsets, h_cluster_counts, h_query, nullptr,
        h_cluster_query_offsets, h_cluster_query_list,
        n_query, dim, n_total_clusters, n_probes, topk, distance_mode,
        num_threads, h_topk_local_idx, h_topk_dist,
        scratch_thread_dists, scratch_thread_idxs, scratch_thread_sizes, scratch_thread_touched);
}

}  // namespace cpu_fine
}  // namespace insituann

