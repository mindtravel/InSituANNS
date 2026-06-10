/**
 * Interleaved 向量存储布局（32 个向量一组）
 *
 * 参考 Rummy/Faiss GPU 的 IVFBase.cuh 与 IVFAppend.cu：
 * - 布局：[vector/32][dim][vector%32]，即同一维度的 32 个分量连续存放
 * - 内存序：(v0 d0)(v1 d0)...(v31 d0)(v0 d1)(v1 d1)...(v31 dD-1)(v32 d0)...
 * - 目的：warp 内 32 线程读同一维度的 32 个向量分量，实现 coalesced 访问
 *
 * Host 打包：pack_rowmajor_to_interleaved / pack_rowmajor_to_interleaved_at_vec_offset；
 * 多线程变体：pack_rowmajor_to_interleaved_mt / pack_rowmajor_to_interleaved_at_vec_offset_mt（实现见 .cpp）。
 */

#ifndef INSITUANN_IVF_INTERLEAVED_LAYOUT_CUH
#define INSITUANN_IVF_INTERLEAVED_LAYOUT_CUH

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
namespace insituann {

/// 每组向量数量（与 warp size 对齐）
constexpr int kInterleavedGroupSize = 32;

/**
 * 计算 interleaved 布局下存储 n_vec 个 d 维 float 向量所需的字节数。
 * 不足 32 的倍数会 padding 到下一组。
 */
inline size_t interleaved_storage_bytes(int n_vec, int n_dim) {
    int num_blocks = (n_vec + kInterleavedGroupSize - 1) / kInterleavedGroupSize;
    // 每块：32 向量 × n_dim 维 × sizeof(float)
    return (size_t)num_blocks * kInterleavedGroupSize * n_dim * sizeof(float);
}

/**
 * 计算 interleaved 布局下存储 n_vec 个向量的 float 元素个数（含 padding）。
 */
inline size_t interleaved_storage_floats(int n_vec, int n_dim) {
    int num_blocks = (n_vec + kInterleavedGroupSize - 1) / kInterleavedGroupSize;
    return (size_t)num_blocks * kInterleavedGroupSize * n_dim;
}

/**
 * 给定 (vec_id, dim_id)，返回在 interleaved 缓冲区中的偏移（float 索引）。
 *
 * 布局：[block][dim][lane]
 *   block = vec_id / 32
 *   lane  = vec_id % 32
 *   offset = block * (32 * n_dim) + dim_id * 32 + lane
 */
inline size_t interleaved_offset(int vec_id, int dim_id, int n_dim) {
    int block = vec_id / kInterleavedGroupSize;
    int lane = vec_id % kInterleavedGroupSize;
    return (size_t)block * kInterleavedGroupSize * n_dim + (size_t)dim_id * kInterleavedGroupSize + lane;
}

/**
 * 给定 block 和 dim，返回该 (block,dim) 块在缓冲区中的起始 float 索引。
 * 该块内 lane 0..31 对应 32 个向量的同一维度分量。
 */
inline size_t interleaved_block_dim_offset(int block, int dim_id, int n_dim) {
    return (size_t)block * kInterleavedGroupSize * n_dim + (size_t)dim_id * kInterleavedGroupSize;
}

/**
 * 将 row-major [n_vec][n_dim] 转为 interleaved 布局。
 * 输入：row_major[i*n_dim + j] = 向量 i 的第 j 维
 * 输出：interleaved 按 [block][dim][lane] 排列
 *
 * @param row_major   输入，连续 [n_vec * n_dim] float
 * @param interleaved 输出，调用方分配 interleaved_storage_floats(n_vec, n_dim)
 */
void pack_rowmajor_to_interleaved(
    const float* row_major,
    float* interleaved,
    int n_vec,
    int n_dim);

/**
 * 将连续 row-major 的 n_vec 条向量写入 interleaved 大缓冲中 **全局逻辑向量下标**
 * [vec_offset_global, vec_offset_global + n_vec) 对应的位置。
 *
 * 用于聚类 reorder：各簇 compact 数据在 row-major 中连续，但写入全局 interleaved 时需按
 * per-cluster 32 对齐后的起始下标（与 _build_interleaved_aligned_from_compact 一致）。
 *
 * 注意：不整缓冲 memset；若存在 padding lane 需为 0，调用方应先对整块 interleaved 内存 memset，
 * 或保证未写入的槽位已被清零。
 */
void pack_rowmajor_to_interleaved_at_vec_offset(
    const float* row_major,
    float* interleaved,
    int n_vec,
    int n_dim,
    int vec_offset_global);

/**
 * 将 float row-major → interleaved __half；全局逻辑向量下标与 `pack_rowmajor_to_interleaved_at_vec_offset` 一致。
 */
void pack_rowmajor_to_interleaved_at_vec_offset_fp16(
    const float* row_major,
    __half* interleaved,
    int n_vec,
    int n_dim,
    int vec_offset_global);

/**
 * 将 interleaved 布局转回 row-major。
 *
 * @param interleaved 输入，interleaved 布局
 * @param row_major   输出，连续 [n_vec * n_dim] float
 */
void unpack_interleaved_to_rowmajor(
    const float* interleaved,
    float* row_major,
    int n_vec,
    int n_dim);

}  // namespace insituann

#endif /* INSITUANN_IVF_INTERLEAVED_LAYOUT_CUH */
