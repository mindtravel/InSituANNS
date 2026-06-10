// pch.h
#ifndef PCH_H
#define PCH_H

// Standard library headers (must come before CUDA headers for Thrust compatibility)
#ifndef __STDC_LIMIT_MACROS
#define __STDC_LIMIT_MACROS
#endif
#ifndef __STDC_CONSTANT_MACROS
#define __STDC_CONSTANT_MACROS
#endif
#include <limits.h>
#include <climits>
#include <limits>
#include <cstddef>
#include <cstdint>

// 统一索引类型定义
using idx_t = int64_t;

// CUDA headers
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <optional>
#include "cudatimer.h"

// Standard library headers
#include <iostream>
#include <cmath>
#include <math.h>
#include <vector>
#include <string>
#include <assert.h>
#include <chrono>
#include <algorithm>
#include <time.h>
#include "utils/check_cuda_error.cuh"
#include "utils/nsight_nvtx.h"

// 默认启用 CUDA 计时（可在编译时覆盖）
#ifndef ENABLE_CUDA_TIMING
#define ENABLE_CUDA_TIMING 0
#endif

#ifndef INSITUANN_DISTANCE_TYPE_DEFINED
#define INSITUANN_DISTANCE_TYPE_DEFINED
enum DistanceType {
    L2_DISTANCE = 0,
    COSINE_DISTANCE = 1
};
#endif

enum CpuFineVectorLayout {
    CPU_FINE_LAYOUT_UNSPECIFIED = 0,
    CPU_FINE_LAYOUT_FP32_ROW_MAJOR = 1,
    CPU_FINE_LAYOUT_FP32_AOSOA = 2,
    CPU_FINE_LAYOUT_U8_ROW_MAJOR = 3,
};

enum CpuFineKernelKind {
    CPU_FINE_KERNEL_UNSPECIFIED = 0,
    CPU_FINE_KERNEL_FP32_NAIVE = 1,
    CPU_FINE_KERNEL_FP32_SCALAR = 2,
    CPU_FINE_KERNEL_FP32_AVX = 3,
    CPU_FINE_KERNEL_FP32_AOSOA_V5 = 4,
    CPU_FINE_KERNEL_FP32_AOSOA_V6 = 5,
    CPU_FINE_KERNEL_U8 = 6,
};

enum CpuFineSchedulePolicy {
    CPU_FINE_SCHEDULE_POLICY_UNSPECIFIED = 0,
    CPU_FINE_SCHEDULE_POLICY_CLUSTER_DYNAMIC = 1,
    CPU_FINE_SCHEDULE_POLICY_CLUSTER_DYNAMIC_NUMA = 3,
};

// FINE_SEARCH_STRATEGY removed - only CPU_FP32_FINE_SEARCH is supported now

/**
 * IVF_DEBUG_INDEX_RANGE: 控制 Stage3/Stage4 的索引范围检查日志
 *
 * 编译期宏（默认 1，始终编译进去）：
 *   - 1: 日志代码编译进二进制，运行时由 g_ivf_debug_index_range 控制是否输出
 *   - 0: 完全裁掉，零开销（发布构建用）
 *
 * 运行期开关：
 *   extern bool g_ivf_debug_index_range;
 *   g_ivf_debug_index_range = true;   // 开启
 *   g_ivf_debug_index_range = false;  // 关闭（默认）
 *
 * 环境变量（优先级最高，程序启动时自动读取）：
 *   IVF_DEBUG_INDEX_RANGE=1 ./your_binary
 */
#ifndef IVF_DEBUG_INDEX_RANGE
#define IVF_DEBUG_INDEX_RANGE 1
#endif

#if IVF_DEBUG_INDEX_RANGE
#ifdef __cplusplus
extern bool g_ivf_debug_index_range;
#define IVF_DBG_IDX_RANGE (g_ivf_debug_index_range)
#endif
#else
#define IVF_DBG_IDX_RANGE (false)
#endif

#endif //PCH_H
