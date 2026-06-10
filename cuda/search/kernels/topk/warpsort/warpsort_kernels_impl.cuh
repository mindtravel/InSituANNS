#ifndef WARPSORT_KERNELS_CUH
#define WARPSORT_KERNELS_CUH

#include <cuda_runtime.h>
#include <cstdint>
#include "warpsort_utils.cuh"
#include "warpsort.cuh"

namespace insituann {
namespace warpsort_topk {

using namespace warpsort_utils;
using namespace warpsort;

/**
 * len < k：不存在「再筛 top-k」的必要，按原行顺序写出前 len 个，余下填哨兵。
 */
template<typename T, typename IdxT, bool Ascending>
__global__ void select_k_short_row_kernel(
    const T* __restrict__ input,
    int batch_size,
    int len,
    int k,
    T* __restrict__ output_vals,
    IdxT* __restrict__ output_idx) {

    const int row = blockIdx.x;
    if (row >= batch_size || threadIdx.x != 0)
        return;

    // 使用 size_t 避免大矩阵偏移溢出
    const size_t row_offset = static_cast<size_t>(row) * len;
    const size_t out_offset = static_cast<size_t>(row) * k;

    const T* row_in = input + row_offset;
    T* out_v = output_vals + out_offset;
    IdxT* out_i = output_idx + out_offset;

    for (int j = 0; j < len; ++j) {
        out_v[j] = row_in[j];
        out_i[j] = static_cast<IdxT>(j);
    }

    const T pad = Ascending ? upper_bound<T>() : lower_bound<T>();
    for (int j = len; j < k; ++j) {
        out_v[j] = pad;
        out_i[j] = static_cast<IdxT>(-1);
    }
}

/**
 * 从矩阵每一行中选取 top-k。
 */
template<int Capacity, bool Ascending, typename T, typename IdxT>
__global__ void select_k_kernel(
    const T* __restrict__ input,
    int batch_size,
    int len,
    int k,
    T* __restrict__ output_vals,
    IdxT* __restrict__ output_idx)
{
    const int row = blockIdx.x;
    if (row >= batch_size) return;

    const int warp_id = threadIdx.x / kWarpSize;
    const int lane = laneId();
    const int n_warps = blockDim.x / kWarpSize;

    /* 在一个warp中，建立一个长度为k的队列 */
    WarpSortFiltered<Capacity, Ascending, T, IdxT> queue(k);

    /* 初始同步 */
    __syncwarp();

    /* 计算最大迭代次数 */
    int max_iter = (len + n_warps * kWarpSize - 1) / (n_warps * kWarpSize);

    /* 行输入指针，使用 size_t 偏移 */
    const T* row_input = input + static_cast<size_t>(row) * len;

    for (int iter = 0; iter < max_iter; iter++) {
        // 关键：保持 warp 同步，确保 WarpSortFiltered 内部同步逻辑正确
        __syncwarp();

        int i = warp_id * kWarpSize + lane + iter * n_warps * kWarpSize;

        T val;
        IdxT idx;

        // 优化点：先准备数据，合并调用点
        if (i < len) {
            val = row_input[i];
            idx = static_cast<IdxT>(i);
        } else {
            // 这里的 dummy 获取是编译时确定的，不会产生额外分支开销
            using BaseWarpSort = WarpSort<Capacity, Ascending, T, IdxT>;
            val = BaseWarpSort::kDummy();
            idx = static_cast<IdxT>(-1);
        }

        // 核心优化：全 Kernel 只有一个 queue.add 调用点
        // 这极大减小了内联后的 PTX 代码规模，有助于 ptxas 快速完成寄存器分配
        queue.add(val, idx);
    }

    /* 刷新最后的数据 */
    queue.done();

    /* 存储结果前同步 */
    __syncwarp();

    const size_t out_row_offset = static_cast<size_t>(row) * k;
    T* row_out_val = output_vals + out_row_offset;
    IdxT* row_out_idx = output_idx + out_row_offset;

    // 统一存储
    queue.store(row_out_val, row_out_idx);
}

} // namespace warpsort_topk
} // namespace insituann

#endif // WARPSORT_KERNELS_CUH
