/**
 * gemv_batch_kernel.cuh
 *
 * 多 entry 并行精筛 kernel 及 launch wrapper，供 stage3_batch.cu 和
 * stage3_cached.cu 共用。
 *
 * 包含此头文件前需已 include：
 *   - pch.h
 *   - search/kernels/topk/warpsort_utils.cuh
 *   - search/kernels/topk/warpsort_topk.cu
 *   - layout/ivf_interleaved_layout.cuh
 *   - utils.cuh（fill_kernel, select_k, map_candidate_indices_kernel）
 */
#pragma once

#ifndef kWarpSize
#define kWarpSize 32
#endif

using namespace insituann::warpsort_utils;
using namespace insituann::warpsort;
using namespace insituann::warpsort_topk;

/* ============================================================================
 * Kernel: 多 entry 并行精筛，inline L2 norm，inline WarpSort topk
 * ============================================================================ */

template<int Capacity, bool Ascending, int QueriesPerBlock>
__global__ __launch_bounds__(256, 2)
void gemv_batch_l2_topk_kernel(
    const float* __restrict__ d_query,
    const float* __restrict__ d_vectors,
    const int*   __restrict__ d_probe_vec_offset,
    const int*   __restrict__ d_probe_vec_offset_compact,
    const int*   __restrict__ d_probe_vec_count,
    const int*   __restrict__ d_entry_cluster_id,
    const int*   __restrict__ d_entry_query_start,
    const int*   __restrict__ d_entry_query_count,
    const int*   __restrict__ d_entry_queries,
    const int*   __restrict__ d_entry_probe_indices,
    const float* __restrict__ d_query_norm,
    int n_entry,
    int n_probes,
    int n_dim,
    int k,
    float* __restrict__ d_topk_dist,
    idx_t*   __restrict__ d_topk_index
) {
    const int entry_id = blockIdx.x;
    if (entry_id >= n_entry) return;

    const int cluster_id   = d_entry_cluster_id[entry_id];
    const int vec_offset   = d_probe_vec_offset[cluster_id];
    const int compact_off  = d_probe_vec_offset_compact[cluster_id];
    const int vec_count    = d_probe_vec_count[cluster_id];

    const int eq_start = d_entry_query_start[entry_id];
    const int eq_count = d_entry_query_count[entry_id];

    const int local_qid = threadIdx.x / kWarpSize;
    const int lane      = threadIdx.x % kWarpSize;
    const bool active   = (local_qid < eq_count);

    __shared__ float s_query_norm[QueriesPerBlock];

    int query_gid = -1;
    int probe_slot = -1;
    if (active) {
        const int idx = eq_start + local_qid;
        query_gid  = d_entry_queries[idx];
        probe_slot = d_entry_probe_indices[idx];
        if (lane == 0)
            s_query_norm[local_qid] = d_query_norm[query_gid];
    }
    __syncthreads();
    if (!active) return;

    const float* q_ptr = d_query + (size_t)query_gid * n_dim;

    constexpr int kG = insituann::kInterleavedGroupSize;
    const size_t wpb = (size_t)kG * n_dim;
    const float* cluster_base = d_vectors + (size_t)(vec_offset / kG) * wpb;

    using WarpSortBase = WarpSort<Capacity, Ascending, float, idx_t>;
    const float dummy_val = WarpSortBase::kDummy();
    WarpSortFiltered<Capacity, Ascending, float, idx_t> queue(k);

    const int n_iter = (vec_count + kWarpSize - 1) / kWarpSize;
    const int dimBlocks = (n_dim / kWarpSize) * kWarpSize;

    for (int iter = 0; iter < n_iter; ++iter) {
        const idx_t vid_padded = vec_offset + iter * kWarpSize + lane;
        const bool valid = (iter * kWarpSize + lane) < vec_count;

        const float* data = cluster_base + (size_t)iter * wpb;

        float dot = 0.0f;
        float vnorm_sq = 0.0f;

        for (int dBase = 0; dBase < dimBlocks; dBase += kWarpSize) {
            const float qReg = q_ptr[dBase + lane];
            #pragma unroll 8
            for (int i = 0; i < kWarpSize / 4; ++i, data += 4 * kG) {
                float v0 = data[0 * kG + lane];
                float v1 = data[1 * kG + lane];
                float v2 = data[2 * kG + lane];
                float v3 = data[3 * kG + lane];
                float q0 = __shfl_sync(0xffffffff, qReg, i * 4 + 0);
                float q1 = __shfl_sync(0xffffffff, qReg, i * 4 + 1);
                float q2 = __shfl_sync(0xffffffff, qReg, i * 4 + 2);
                float q3 = __shfl_sync(0xffffffff, qReg, i * 4 + 3);
                dot += q0 * v0 + q1 * v1 + q2 * v2 + q3 * v3;
                vnorm_sq += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
            }
        }
        if (dimBlocks < n_dim) {
            const int dLeft = n_dim - dimBlocks;
            const float qReg = (lane < dLeft) ? q_ptr[dimBlocks + lane] : 0.0f;
            for (int i = 0; i < (dLeft + 3) / 4; ++i, data += 4 * kG) {
                const int d0 = i * 4;
                float v0 = (d0 + 0 < dLeft) ? data[0 * kG + lane] : 0.0f;
                float v1 = (d0 + 1 < dLeft) ? data[1 * kG + lane] : 0.0f;
                float v2 = (d0 + 2 < dLeft) ? data[2 * kG + lane] : 0.0f;
                float v3 = (d0 + 3 < dLeft) ? data[3 * kG + lane] : 0.0f;
                dot += __shfl_sync(0xffffffff, qReg, d0 + 0) * v0;
                dot += __shfl_sync(0xffffffff, qReg, d0 + 1) * v1;
                dot += __shfl_sync(0xffffffff, qReg, d0 + 2) * v2;
                dot += __shfl_sync(0xffffffff, qReg, d0 + 3) * v3;
                vnorm_sq += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
            }
        }

        if (valid) {
            float qn = s_query_norm[local_qid];
            float l2 = qn * qn + vnorm_sq - 2.0f * dot;
            idx_t compact_idx = compact_off + vid_padded - vec_offset;
            queue.add(l2, compact_idx);
        } else {
            queue.add(dummy_val, (idx_t)-1);
        }
    }

    float* row_dist = d_topk_dist  + ((size_t)query_gid * n_probes + probe_slot) * k;
    idx_t*   row_idx  = d_topk_index + ((size_t)query_gid * n_probes + probe_slot) * k;
    __syncwarp();
    queue.done();
    __syncwarp();
    queue.store(row_dist, row_idx);
}

/* ============================================================================
 * Host-side launch wrapper（inline，每个 .cu 各自实例化）
 * ============================================================================ */

inline void launch_gemv_batch_l2(
    int n_dim, int n_entry, int n_probes, int k,
    const float* d_query, const float* d_vectors,
    const int* d_pvo, const int* d_pvoc, const int* d_pvc,
    const int* d_ecid, const int* d_eqs, const int* d_eqc,
    const int* d_eq, const int* d_epi,
    const float* d_qnorm,
    float* d_topk_dist, idx_t* d_topk_index,
    cudaStream_t stream
) {
    if (n_entry <= 0) return;
    constexpr int QPB = 8;
    dim3 grid(n_entry);
    dim3 block(QPB * kWarpSize);

    #define LAUNCH_K(Cap) \
        gemv_batch_l2_topk_kernel<Cap, true, QPB><<<grid, block, 0, stream>>>( \
            d_query, d_vectors, d_pvo, d_pvoc, d_pvc, \
            d_ecid, d_eqs, d_eqc, d_eq, d_epi, d_qnorm, \
            n_entry, n_probes, n_dim, k, d_topk_dist, d_topk_index)

    if      (k <= 64)  { LAUNCH_K(64);  }
    else if (k <= 128) { LAUNCH_K(128); }
    else               { LAUNCH_K(256); }
    #undef LAUNCH_K
}
