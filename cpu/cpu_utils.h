#ifndef CPU_UTILS_H
#define CPU_UTILS_H

/**
 * CPU工具函数库 - 统一入口
 *
 * 该文件提供向后兼容性，包含所有拆分的模块
 * 新代码建议直接包含具体的模块头文件：
 *   - utils/cpu_distance.h: 距离计算函数
 *   - utils/cpu_array_utils.h: 数组工具函数
 *   - clustering/cpu_kmeans.h: K-means参考实现
 *   - search/cpu_search.h: 搜索参考实现
 *   - search/cpu_fine.h: 精筛参考（interleaved 候选等）
 */

#include "utils/cpu_distance.h"
#include "utils/cpu_sort.h"
#include "clustering/cpu_kmeans.h"
#include "search/cpu_search.h"
#include "search/cpu_fine.h"

#endif // CPU_UTILS_H

