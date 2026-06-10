#ifndef INSITUANN_KERNEL_V7_SCALAR_H
#define INSITUANN_KERNEL_V7_SCALAR_H

#include "utils/pch.h"

namespace insituann {
namespace cpu_fine {

#if defined(__GNUC__) || defined(__clang__)
#define INSITUANN_SCALAR_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define INSITUANN_SCALAR_ALWAYS_INLINE inline
#endif

static INSITUANN_SCALAR_ALWAYS_INLINE void scalar_kernel_prefetch_vec_T0(const float* p, int dim) {
    for (int i = 0; i < dim; i += 16) {
        __builtin_prefetch(p + i, 0, 3);
    }
}

static INSITUANN_SCALAR_ALWAYS_INLINE void scalar_kernel_l2_q4(
    const float* q0,
    const float* q1,
    const float* q2,
    const float* q3,
    const float* v,
    int dim,
    float& out0,
    float& out1,
    float& out2,
    float& out3) {
    out0 = out1 = out2 = out3 = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float a0 = q0[i] - v[i]; out0 += a0 * a0;
        float a1 = q1[i] - v[i]; out1 += a1 * a1;
        float a2 = q2[i] - v[i]; out2 += a2 * a2;
        float a3 = q3[i] - v[i]; out3 += a3 * a3;
    }
}

static INSITUANN_SCALAR_ALWAYS_INLINE float scalar_kernel_l2_q1(const float* q, const float* v, int dim) {
    float out = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float d = q[i] - v[i];
        out += d * d;
    }
    return out;
}

long long cpu_fine_kernel_v7_scalar_with_scratch(
    const float* h_base,
    const float* h_base_aosoa,
    const long long* h_aosoa_offsets,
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
    uint8_t* scratch_thread_touched);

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
    uint8_t* scratch_thread_touched);

}  // namespace cpu_fine
}  // namespace insituann

#undef INSITUANN_SCALAR_ALWAYS_INLINE

#endif  // INSITUANN_KERNEL_V7_SCALAR_H

