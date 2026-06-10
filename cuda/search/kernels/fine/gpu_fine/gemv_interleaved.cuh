/**
 * Interleaved 精筛（仅 4 个对外入口）
 *
 * - **Query**：row-major `[n_query, n_dim]`。
 * - **待查向量 / 簇向量**：interleaved（`[block][dim][lane]`）。
 *
 * 1. `launch_gemm_interleaved_cos` / `launch_gemm_interleaved_l2`：Query×单组 interleaved 候选矩阵（**单测 / 小工具**）。
 * 2. `launch_gemv_interleaved_cos_topk_kernel` / `launch_gemv_interleaved_l2_topk_kernel`：entry-based top-k（**整条 IVF 查询链路**）。
 * 3. `launch_gemv_interleaved_*_topk_chunk_kernel`：分块 / 懒上传（**实现**在 `cuda/search/kernels/fine/gpu_fine/chunk/gemv_interleaved_{cos,l2}.cu`）。
 */

#ifndef INSITUANN_GEMV_INTERLEAVED_CUH
#define INSITUANN_GEMV_INTERLEAVED_CUH

#include "utils/pch.h"
#include <cuda_runtime.h>

/**
 * 计算 Query × Interleaved 矩阵：d_out = query @ interleaved^T（内积或余弦距离）
 */
void launch_gemm_interleaved_cos(
    const float* d_query,
    const float* d_interleaved,
    const float* d_query_norm,
    const float* d_vec_norm,
    int n_query,
    int n_vec,
    int n_dim,
    float* d_out,
    cudaStream_t stream = 0);

/**
 * 计算 Query × Interleaved 矩阵：d_out[q][v] = L2 距离平方（||q||^2 + ||v||^2 - 2*q·v）
 */
void launch_gemm_interleaved_l2(
    const float* d_query,
    const float* d_interleaved,
    const float* d_query_norm,
    const float* d_vec_norm,
    int n_query,
    int n_vec,
    int n_dim,
    float* d_out,
    cudaStream_t stream = 0);

/**
 * Entry-based interleaved 精筛：余弦距离
 */
template<int Capacity, bool Ascending, int QueriesPerBlock>
void launch_gemv_interleaved_cos_topk_kernel(
    dim3 block,
    int n_dim,
    float* d_query_group,
    float* d_cluster_vector,
    int* d_probe_vector_offset,
    int* d_probe_vector_offset_compact,
    int* d_probe_vector_count,
    int* d_entry_cluster_id,
    int* d_entry_query_start,
    int* d_entry_query_count,
    int* d_entry_queries,
    int* d_entry_probe_indices,
    float* d_query_norm,
    float* d_cluster_vector_norm,
    int n_entry,
    int n_probes,
    int k,
    float* d_topk_dist,
    idx_t* d_topk_index,
    cudaStream_t stream);

/**
 * Entry-based interleaved 精筛：L2 距离
 */
template<int Capacity, bool Ascending, int QueriesPerBlock>
void launch_gemv_interleaved_l2_topk_kernel(
    dim3 block,
    int n_dim,
    float* d_query_group,
    float* d_cluster_vector,
    int* d_probe_vector_offset,
    int* d_probe_vector_offset_compact,
    int* d_probe_vector_count,
    int* d_entry_cluster_id,
    int* d_entry_query_start,
    int* d_entry_query_count,
    int* d_entry_queries,
    int* d_entry_probe_indices,
    float* d_query_norm,
    float* d_cluster_vector_norm,
    int n_entry,
    int n_probes,
    int k,
    float* d_topk_dist,
    idx_t* d_topk_index,
    cudaStream_t stream);

/**
 * 懒上传：当前 cluster 的一段 interleaved 块在 d_chunk_vector，与 d_topk 行合并续算。
 * 模板实例化与 kernel 定义见 `cuda/search/kernels/fine/gpu_fine/chunk/gemv_interleaved_cos.cu`。
 */
template<int Capacity, bool Ascending, int QueriesPerBlock>
void launch_gemv_interleaved_l2_topk_chunk_kernel(
    dim3 block,
    int n_dim,
    float* d_query_group,
    float* d_chunk_vector,
    float* d_chunk_norm,
    int* d_probe_vector_offset,
    int* d_probe_vector_offset_compact,
    int* d_probe_vector_count,
    int* d_entry_cluster_id,
    int* d_entry_query_start,
    int* d_entry_query_count,
    int* d_entry_queries,
    int* d_entry_probe_indices,
    float* d_query_norm,
    int n_entry,
    int n_probes,
    int k,
    int chunk_first_block,
    int chunk_num_blocks,
    float* d_topk_dist,
    idx_t* d_topk_index,
    cudaStream_t stream);

/** 同上（L2）；实现见 `cuda/search/kernels/fine/gpu_fine/chunk/gemv_interleaved_l2.cu`。 */
template<int Capacity, bool Ascending, int QueriesPerBlock>
void launch_gemv_interleaved_l2_topk_chunk_kernel(
    dim3 block,
    int n_dim,
    float* d_query_group,
    float* d_chunk_vector,
    float* d_chunk_norm,
    int* d_probe_vector_offset,
    int* d_probe_vector_offset_compact,
    int* d_probe_vector_count,
    int* d_entry_cluster_id,
    int* d_entry_query_start,
    int* d_entry_query_count,
    int* d_entry_queries,
    int* d_entry_probe_indices,
    float* d_query_norm,
    int n_entry,
    int n_probes,
    int k,
    int chunk_first_block_in_cluster,
    int chunk_num_blocks,
    float* d_topk_dist,
    idx_t* d_topk_index,
    cudaStream_t stream);

/**
 * 懒上传 chunk top-k：按 `k` 推导 WarpSort 容量（32 起倍增直至 `>=k`，再 `min(..., kMaxCapacity)`），
 * 分派到已实例化的 `launch_gemv_interleaved_*_topk_chunk_kernel<64|128|256, true, 8>`。
 */
void launch_gemv_interleaved_cos_topk_chunk(
    dim3 block,
    int n_dim,
    float* d_query_group,
    float* d_chunk_vector,
    float* d_chunk_norm,
    int* d_probe_vector_offset,
    int* d_probe_vector_offset_compact,
    int* d_probe_vector_count,
    int* d_entry_cluster_id,
    int* d_entry_query_start,
    int* d_entry_query_count,
    int* d_entry_queries,
    int* d_entry_probe_indices,
    float* d_query_norm,
    int n_entry,
    int n_probes,
    int k,
    int chunk_first_block_in_cluster,
    int chunk_num_blocks,
    float* d_topk_dist,
    idx_t* d_topk_index,
    cudaStream_t stream);

void launch_gemv_interleaved_l2_topk_chunk(
    dim3 block,
    int n_dim,
    float* d_query_group,
    float* d_chunk_vector,
    float* d_chunk_norm,
    int* d_probe_vector_offset,
    int* d_probe_vector_offset_compact,
    int* d_probe_vector_count,
    int* d_entry_cluster_id,
    int* d_entry_query_start,
    int* d_entry_query_count,
    int* d_entry_queries,
    int* d_entry_probe_indices,
    float* d_query_norm,
    int n_entry,
    int n_probes,
    int k,
    int chunk_first_block_in_cluster,
    int chunk_num_blocks,
    float* d_topk_dist,
    idx_t* d_topk_index,
    cudaStream_t stream);

#endif /* INSITUANN_GEMV_INTERLEAVED_CUH */
