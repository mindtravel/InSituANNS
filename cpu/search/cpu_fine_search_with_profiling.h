/**
 * 带带宽分析的CPU精筛
 *
 * 在原有CPU精筛基础上增加内存带宽监控功能
 */

#pragma once

#include "search/ivfflat_search.cuh"
#include "cpu/utils/bandwidth_profiler.h"

namespace insituann {
namespace cpu {

/**
 * 带性能分析的CPU精筛
 *
 * @param ctx IVF搜索上下文
 * @param pid pool slot id
 * @param out_stats 输出带宽统计信息（可选）
 */
void ivfflat_fine_cpu_with_profiling(
    IVFSearchCtx* ctx,
    int pid,
    BandwidthStats* out_stats = nullptr);

/**
 * 获取CPU精筛的理论内存带宽
 * 首次调用会自动运行STREAM测试
 */
double get_cpu_fine_search_theoretical_bandwidth();

/**
 * 计算CPU精筛的预期带宽利用率
 *
 * @param n_dim 向量维度
 * @param n_candidates 候选向量数
 * @param actual_bw_gb_s 实际测量的带宽
 * @return 带宽利用率百分比
 */
double estimate_fine_search_bandwidth_utilization(
    int n_dim,
    int n_candidates,
    double actual_bw_gb_s);

} // namespace cpu
} // namespace insituann
