/**
 * Interleaved FP16 精筛接口声明
 * Query 仍为 FP32，cluster/interleaved 数据为 __half*。
 *
 * **构建**：`gemv_lib` 仅编译 `fine/chunk/gemv_interleaved_{cos,l2}_fp16.cu`（含常驻 topk + **懒上传 chunk** `launch_*_chunk_fp16_kernel`）。
 * **源码**：`fine/gemv_interleaved_*_fp16.cu` 保留作对照，勿与 chunk 同库重复链接。
 */
#ifndef INSITUANN_INDEXED_GEMM_INTERLEAVED_FP16_CUH
#define INSITUANN_INDEXED_GEMM_INTERLEAVED_FP16_CUH

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "layout/ivf_interleaved_layout.cuh"

/** FP16 interleaved 元素个数（与 FP32 布局一致，元素类型为 __half） */
inline size_t interleaved_storage_half_elements(int n_vec, int n_dim) {
    int num_blocks = (n_vec + insituann::kInterleavedGroupSize - 1) / insituann::kInterleavedGroupSize;
    return (size_t)num_blocks * insituann::kInterleavedGroupSize * n_dim;
}

/** FP16 interleaved 简化接口：Query × Interleaved（FP16）→ 内积/余弦距离 */
void launch_gemm_interleaved_cos_fp16(
    const float* d_query,
    const __half* d_interleaved,
    const float* d_query_norm,
    const float* d_vec_norm,
    int n_query,
    int n_vec,
    int n_dim,
    float* d_out,
    cudaStream_t stream = 0);

/** FP16 interleaved 简化接口：Query × Interleaved（FP16）→ L2 距离平方 */
void launch_gemm_interleaved_l2_fp16(
    const float* d_query,
    const __half* d_interleaved,
    const float* d_query_norm,
    const float* d_vec_norm,
    int n_query,
    int n_vec,
    int n_dim,
    float* d_out,
    cudaStream_t stream = 0);

/** Entry-based 余弦距离 FP16 */
template<int Capacity, bool Ascending, int QueriesPerBlock>
void launch_gemv_interleaved_cos_topk_fp16_kernel(
    dim3 block,
    int n_dim,
    float* d_query_group,
    __half* d_cluster_vector,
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

/** Entry-based L2 距离 FP16 */
template<int Capacity, bool Ascending, int QueriesPerBlock>
void launch_gemv_interleaved_l2_topk_fp16_kernel(
    dim3 block,
    int n_dim,
    float* d_query_group,
    __half* d_cluster_vector,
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

/** 懒上传 chunk：余弦；实现见 `fine/chunk/gemv_interleaved_cos_fp16.cu` */
template<int Capacity, bool Ascending, int QueriesPerBlock>
void launch_gemv_interleaved_l2_topk_chunk_fp16_kernel(
    dim3 block,
    int n_dim,
    float* d_query_group,
    const __half* d_chunk_vector,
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

/** 懒上传 chunk：L2；实现见 `fine/chunk/gemv_interleaved_l2_fp16.cu` */
template<int Capacity, bool Ascending, int QueriesPerBlock>
void launch_gemv_interleaved_l2_topk_chunk_fp16_kernel(
    dim3 block,
    int n_dim,
    float* d_query_group,
    const __half* d_chunk_vector,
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

/** FP16 chunk：同上，按 `k` 分派到 `<64|128|256, true, 8>` 实例。 */
void launch_gemv_interleaved_cos_topk_chunk_fp16(
    dim3 block,
    int n_dim,
    float* d_query_group,
    const __half* d_chunk_vector,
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

void launch_gemv_interleaved_l2_topk_chunk_fp16(
    dim3 block,
    int n_dim,
    float* d_query_group,
    const __half* d_chunk_vector,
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

#endif
