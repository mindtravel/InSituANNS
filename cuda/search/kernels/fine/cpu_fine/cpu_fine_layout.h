#ifndef INSITUANN_CPU_FINE_LAYOUT_H
#define INSITUANN_CPU_FINE_LAYOUT_H

/**
 * CPU Fine Search：row-major ↔ AoSoA 布局转换工具
 *
 * AoSoA<kTile> 布局（per cluster）：
 *   每个 cluster 的 M 个向量（已按 cluster 重排）被 pad 成 M' = ceil(M / kTile) * kTile。
 *   cluster 的 AoSoA 缓冲区大小：M' * dim 个 float。
 *   结构：groups × [dim * kTile]，其中 groups = M' / kTile。
 *     group g 里 dim 个 "lane"，每 lane 有 kTile 个 float（即 kTile 个向量在该维度上的值）。
 *
 * 为什么这样存：
 *   对于 1 个 query，我们遍历 dim 次：广播 q[d]，加载 kTile 个连续 float（一个 lane），
 *   做 `_mm512_fmadd_ps(diff, diff, acc)`。这样 kTile 个距离同时算完，全程无 gather。
 *
 * Padding：
 *   M 不是 kTile 的倍数时，最后一个 group 里的 [M % kTile .. kTile) 个槽位是 padding。
 *   这些槽对应不存在的向量；我们在 kernel 里通过 `valid_in_last_group = M - (groups-1)*kTile`
 *   跳过 padding 输出。不对 padding 写入任何值，内存里是 0，也不 push 到 heap。
 */

#include <cstddef>
#include <cstdint>

#include "search/kernels/fine/cpu_fine/cpu_fine.h"

namespace insituann {
namespace cpu_fine {

/**
 * 计算 AoSoA 布局所需的总 float 数和各 cluster 在缓冲区的起始 float 偏移。
 *
 * @param h_cluster_counts  [n_total_clusters]
 * @param n_total_clusters  cluster 数
 * @param dim               向量维度
 * @param tile              AoSoA tile 大小
 * @param aosoa_offsets_out [n_total_clusters+1] 输出：每 cluster 的 float-起始偏移
 * @return 总 float 数
 */
long long plan_aosoa_layout(
    const int* h_cluster_counts,
    int n_total_clusters,
    int dim,
    int tile,
    long long* aosoa_offsets_out
);

/**
 * 将 row-major base（已按 cluster 重排）转换为 AoSoA<tile> 布局。
 * 使用 OpenMP 并行 per cluster。
 *
 * @param h_base_rowmajor    [n_total_vectors, dim] row-major
 * @param h_cluster_offsets  [n_total_clusters+1]   row-major 每 cluster 起点（vec index）
 * @param h_cluster_counts   [n_total_clusters]     每 cluster 实际向量数
 * @param aosoa_offsets      [n_total_clusters+1]   由 plan_aosoa_layout 给出
 * @param n_total_clusters
 * @param dim
 * @param tile
 * @param h_base_aosoa_out   输出 AoSoA 缓冲区，长度 = aosoa_offsets[n_total_clusters]
 * @param num_threads        0 = OpenMP 默认
 */
void convert_rowmajor_to_aosoa(
    const float* h_base_rowmajor,
    const long long* h_cluster_offsets,
    const int* h_cluster_counts,
    const long long* aosoa_offsets,
    int n_total_clusters,
    int dim,
    int tile,
    float* h_base_aosoa_out,
    int num_threads
);

long long plan_pq_codes_aosoa_layout(
    const int* h_cluster_counts,
    int n_total_clusters,
    int pq_m,
    int tile,
    long long* aosoa_offsets_out
);

void convert_pq_codes_rowmajor_to_aosoa(
    const uint8_t* h_pq_codes_rowmajor,
    const long long* h_cluster_offsets,
    const int* h_cluster_counts,
    const long long* aosoa_offsets,
    int n_total_clusters,
    int pq_m,
    int tile,
    uint8_t* h_pq_codes_aosoa_out,
    int num_threads
);

}  // namespace cpu_fine
}  // namespace insituann

#endif  /* INSITUANN_CPU_FINE_LAYOUT_H */
