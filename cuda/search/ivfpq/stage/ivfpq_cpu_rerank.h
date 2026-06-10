#ifndef INSITUANN_IVFPQ_CPU_RERANK_H
#define INSITUANN_IVFPQ_CPU_RERANK_H

/**
 * Residual Product Quantization (IVFPQ-style) fine kernel.
 *
 * 两阶段 fine：
 *   Stage 1 (PQ scan)：
 *     - per (query, probed cluster c):
 *         q_resid = q - centroids[c]
 *         LUT[m][k] = ||q_resid_seg_m - codebook[m][k]||²   (m=0..M-1, k=0..K-1)
 *         for each base vec in cluster c:
 *             pq = pq_codes[vec]   (M bytes)
 *             dist_approx = Σ_m LUT[m][pq[m]]
 *             push_topN(dist_approx, vec)
 *   Stage 2 (rerank)：
 *     - per query：按 rerank 输入候选顺序读原始向量 → exact L2 → 取 topK
 *
 * 数据布局约定：
 *   - centroids       : [n_total_clusters, dim]        float32   （IVF centroid，和 coarse 用的一致）
 *   - codebook        : [M, K, d_sub]                  float32   （residual PQ 码本，M*d_sub=dim，K=256）
 *   - pq_codes        : [N, M]                         uint8     （按 cluster-reorder 顺序排，和 h_base_u8 对齐）
 *   - h_base_u8       : [N, dim]                       uint8     （u8 rerank 用）
 *   - h_base_fp32     : [N, dim]                       float32   （float rerank 用，可为 nullptr）
 *   - h_query_u8      : [n_query, dim]                 uint8     （u8 rerank 用）
 *   - h_query_fp32    : [n_query, dim]                 float32   （LUT 构建用）
 *   - h_coarse_cluster_ids : [n_query, n_probes]       idx_t     （coarse 输出）
 *   - h_cluster_offsets    : [n_total_clusters+1]      int64     （每 cluster 在 reorder 中的起始偏移）
 *   - h_cluster_counts     : [n_total_clusters]        int32     （每 cluster 的向量数）
 *
 * 计时：函数内部不计时；调用方用 wall-clock 包住调用。
 */

#include <cstdint>
#include "utils/pch.h"
#include "search/ivfpq/stage/ivfpq_pq_storage.h"

#ifdef __cplusplus
namespace insituann {
namespace cpu_fine {

/**
 * Residual PQ + rerank fine kernel.
 *
 * @param h_base_u8        [N, dim] uint8    用于 rerank（已按 cluster reorder）
 * @param h_cluster_offsets[n_total_clusters+1] 每 cluster 在 reorder 中的起始偏移
 * @param h_cluster_counts [n_total_clusters]    每 cluster 的向量数
 * @param pq_storage       residual PQ codes storage view（row-major 或 AoSoA）
 * @param h_codebook       [M, K, d_sub] float32   residual PQ 码本
 * @param h_centroids      [n_total_clusters, dim] float32   IVF centroids（做 q - c 用）
 * @param h_query_u8       [n_query, dim] uint8    rerank 用
 * @param h_query_fp32     [n_query, dim] float32  LUT 构建用
 * @param h_base_fp32      [N, dim] float32  float rerank 用；为 nullptr 时走 u8 rerank
 * @param use_float_rerank 非 0 时 Stage 2 exact rerank 使用 fp32 base/query
 * @param h_coarse_cluster_ids [n_query, n_probes] idx_t
 * @param n_query
 * @param dim
 * @param n_total_clusters
 * @param n_probes
 * @param topk             最终 top-k（通常 10）
 * @param rerank_n         Stage 1 输出的候选数（N ≥ topk，典型 50~500）
 * @param pq_M             PQ 段数（= dim / d_sub，典型 16）
 * @param pq_K             每段 code 数（典型 256，要求 ≤ 256）
 * @param num_threads      OpenMP 线程数（0 = max）
 * @param[out] h_topk_local_idx [n_query, topk] cluster-reorder 下的 index
 * @param[out] h_topk_dist      [n_query, topk] exact L2^2 (float)
 * @param[out] out_stage1_ms    可 nullptr：Stage 1 总墙钟时间（ms）
 * @param[out] out_stage2_ms    可 nullptr：Stage 2 rerank 墙钟时间（ms）
 * @return 返回 Stage 1 的 FMA 近似总次数，用于 Roofline。
 */
long long cpu_fine_kernel_pq_resid_cpu_lut(
    const uint8_t* h_base_u8,
    const long long* h_cluster_offsets,
    const int* h_cluster_counts,
    const CpuPqCodeStorageView& pq_storage,
    const float* h_codebook,
    const float* h_centroids,
    const uint8_t* h_query_u8,
    const float* h_query_fp32,
    const float* h_precomputed_lut,
    const float* h_base_fp32,
    int use_float_rerank,
    const idx_t* h_coarse_cluster_ids,
    int n_query,
    int dim,
    int n_total_clusters,
    int n_probes,
    int topk,
    int rerank_n,
    int pq_M,
    int pq_K,
    int num_threads,
    int* h_topk_local_idx,
    float* h_topk_dist,
    double* out_stage1_ms,
    double* out_stage2_ms
);

struct PQResidCpuLUTTiming {
    double workspace_ms = 0.0;
    double adc_lut_scan_ms = 0.0;
    double residual_ms = 0.0;
    double lut_build_ms = 0.0;
    double lut_d2h_ms = 0.0;
    double adc_lookup_ms = 0.0;
    double heap_push_ms = 0.0;
    double rerank_ms = 0.0;
    long long scanned_codes = 0;
    long long adc_lookups = 0;
    long long heap_pushes = 0;
};

long long cpu_fine_kernel_pq_resid_cpu_lut_timed(
    const uint8_t* h_base_u8,
    const long long* h_cluster_offsets,
    const int* h_cluster_counts,
    const CpuPqCodeStorageView& pq_storage,
    const float* h_codebook,
    const float* h_centroids,
    const uint8_t* h_query_u8,
    const float* h_query_fp32,
    const float* h_precomputed_lut,
    const float* h_base_fp32,
    int use_float_rerank,
    const idx_t* h_coarse_cluster_ids,
    int n_query,
    int dim,
    int n_total_clusters,
    int n_probes,
    int topk,
    int rerank_n,
    int pq_M,
    int pq_K,
    int num_threads,
    int* h_topk_local_idx,
    float* h_topk_dist,
    PQResidCpuLUTTiming* timing
);

}  // namespace cpu_fine
}  // namespace insituann
#endif  /* __cplusplus */

#endif  /* INSITUANN_CPU_FINE_PQ_RESID_H */
