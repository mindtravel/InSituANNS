#ifndef INSITUANN_CPU_FINE_H
#define INSITUANN_CPU_FINE_H

/**
 * CPU Fine Search —— 消融实验入口
 *
 * 本模块实现"GPU 粗筛 + CPU 精筛"混合搜索架构的 CPU 精筛部分。
 * 为配合对 CPU 侧各项优化做消融实验（见 cpu优化to_do_list.md），
 * 我们提供 6 个递进式变体 V0..V5：
 *
 *   V0  标量 FP32 + 关闭向量化 (-O0)              Absolute baseline
 *   V1  V0 源码 + -O3 -march=native -ffast-math   编译器自动向量化
 *   V2  显式 AVX-512 + FMA intrinsics              手写内联
 *   V3  V2 + Register-level Query Tiling          每条 base 向量 vs 多 query
 *   V4  V3 + _mm_prefetch 软件预取                 掩藏 DRAM 延迟
 *   V5  V4 + AoSoA<kTile> 内存布局                 避免 gather
 *
 * 所有变体共享同一 orchestration：GPU 做粗筛 (GEMM + fused warpsort)
 * 得到 [n_query, n_probes] 个 cluster id，cudaMemcpy 回 host，
 * 然后 OpenMP 多线程在 CPU 上跑精筛 + top-k 合并。
 *
 * 输入数据要求：
 *   - V0..V4：row-major [n_total_vectors, dim]（已按 cluster 重排）
 *   - V5：   AoSoA<kTile>（由 cpu_fine_layout.h 的工具转换）
 *
 * 维度约束：V2..V5 要求 dim % 16 == 0（AVX-512 宽度）。
 * SIFT (dim=128)、BERT-like (dim=768) 都满足。
 */

#include <cstdint>
#include "utils/pch.h"

#ifdef __cplusplus
extern "C" {
#endif

/** 变体枚举；V0/V5/V6 等枚举值保留但已无独立 kernel（dispatch 返回 nullptr） */
typedef enum {
    CPU_FINE_V0 = 0,  /* 已废弃：旧独立实现已删 */
    CPU_FINE_V1 = 1,  /* 标量 FP32，-O3 -march=native */
    CPU_FINE_V2 = 2,  /* 显式 AVX-512 FMA */
    CPU_FINE_V3 = 3,  /* V2 + Query Tiling */
    CPU_FINE_V4 = 4,  /* V3 + Prefetch */
    CPU_FINE_V5 = 5,  /* 已废弃：旧独立 kernel 已删，dispatch 返回 nullptr */
    CPU_FINE_V6 = 6,  /* 同上 */
    CPU_FINE_V3_U8 = 7,  /* 保留枚举；U8 精筛走 combo / runners，非本 dispatch */
    CPU_FINE_PQ_RESID = 8,  /* Residual PQ + rerank：LUT 加速粗筛 + u8 精排 */
    CPU_FINE_N_VARIANTS = 9
} CpuFineVariant;

/** 调度信息：给 test driver 打印对比表用 */
typedef struct {
    double coarse_ms;     /* GPU 粗筛（GEMM + warpsort）wall time */
    double h2d_ms;        /* query H2D 拷贝 */
    double d2h_ms;        /* cluster id + 辅助数据 D2H 拷贝 */
    double fine_ms;       /* CPU 精筛 + top-k 合并 wall time */
    double total_ms;      /* 端到端 wall time */
    long long n_fma;      /* 实际完成的 FMA 次数（精筛）*/
} CpuFineStats;

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus

namespace insituann {
namespace cpu_fine {

/** AoSoA tile 大小：AVX-512 取 16，AVX2 取 8，NEON 取 4 */
#ifndef INSITUANN_CPU_FINE_TILE
#define INSITUANN_CPU_FINE_TILE 16
#endif
constexpr int kTile = INSITUANN_CPU_FINE_TILE;

/**
 * CPU 精筛 kernel 统一签名
 * 每个变体实现一个：cpu_fine_kernel_vN
 *
 * 输入：
 *   h_base          row-major [n_total_vectors, dim]，V5 时使用 h_base_aosoa
 *   h_base_aosoa    AoSoA 布局，仅 V5 使用（其他传 nullptr）
 *   h_aosoa_offsets [n_total_clusters+1] V5 使用；每 cluster 在 AoSoA 缓冲区的起始元素索引
 *   h_query         [n_query, dim]
 *   h_cluster_offsets [n_total_clusters+1] row-major 中每 cluster 起点（V0..V4）
 *   h_cluster_counts  [n_total_clusters]   实际向量数（无 AoSoA 填充）
 *   h_coarse_cluster_ids [n_query, n_probes] 粗筛结果
 *
 * 输出（允许写入空值以示"无 topk 记录"）：
 *   h_topk_index    [n_query, topk]
 *   h_topk_dist     [n_query, topk]
 *
 * 返回实际完成的 FMA 次数（用于 Roofline 分析；在外部做带宽/算力对比）
 */
typedef long long (*CpuFineKernelFn)(
    const float* h_base,
    const float* h_base_aosoa,
    const long long* h_aosoa_offsets,
    const long long* h_cluster_offsets,
    const int* h_cluster_counts,
    const float* h_query,
    const idx_t* h_coarse_cluster_ids,
    int n_query,
    int dim,
    int n_total_clusters,
    int n_probes,
    int topk,
    int distance_mode,    /* 0=L2, 1=COSINE */
    int num_threads,
    int* h_topk_local_idx,     /* [n_query, topk] cluster-内-绝对重排位置 */
    float* h_topk_dist         /* [n_query, topk] */
);

long long cpu_fine_kernel_v1(
    const float*, const float*, const long long*,
    const long long*, const int*,
    const float*, const idx_t*, int, int, int, int, int, int, int, int*, float*);
long long cpu_fine_kernel_v2(
    const float*, const float*, const long long*,
    const long long*, const int*,
    const float*, const idx_t*, int, int, int, int, int, int, int, int*, float*);
long long cpu_fine_kernel_v4(
    const float*, const float*, const long long*,
    const long long*, const int*,
    const float*, const idx_t*, int, int, int, int, int, int, int, int*, float*);

/** 变体→kernel 函数指针 */
CpuFineKernelFn dispatch(CpuFineVariant v);

/** 返回变体可读名字 */
const char* variant_name(CpuFineVariant v);

}  // namespace cpu_fine
}  // namespace insituann


/**
 * 完整 GPU-coarse + CPU-fine 搜索。
 *
 * 本函数不做 KMeans 和重排（调用者已完成），也不做 GPU 侧的精筛。
 * 在内部只：
 *   1. 将 h_query 上传到 GPU（d_query）；
 *   2. 复用 cuBLAS GEMM + fused_l2/cos_topk_warpsort 得到粗筛 cluster id；
 *   3. cudaMemcpy 回 host；
 *   4. 调用指定变体的 CPU 精筛 kernel；
 *   5. 如果提供 h_reordered_indices，将 cluster-内重排位置映射为原始索引。
 *
 * @param d_centers       [n_total_clusters, dim] 已上传的聚类中心
 * @param d_centers_norm  [n_total_clusters]      预先计算的 L2 norm
 *                        如果为 nullptr，内部会临时计算并释放
 *                        （SIFT-1B 里为避免反复算，建议预先算好并常驻）
 * @param h_base_rowmajor row-major base（V0..V4 使用）
 * @param h_base_aosoa    AoSoA base（V5 使用，可 nullptr）
 * @param h_aosoa_offsets [n_total_clusters+1]（V5 使用，可 nullptr）
 */
void ivf_search_cpu_fine(
    /* GPU-resident index（粗筛用） */
    const float* d_centers,
    const float* d_centers_norm,     /* 可为 nullptr */
    int n_total_clusters,
    int dim,
    /* Host-resident base（精筛用） */
    const float* h_base_rowmajor,
    const float* h_base_aosoa,
    const long long* h_aosoa_offsets,
    const long long* h_cluster_offsets,
    const int* h_cluster_counts,
    const int* h_reordered_indices,  /* [n_total_vectors] 可为 nullptr */
    int n_total_vectors,
    /* Query */
    const float* h_query,
    int n_query,
    int n_probes,
    int topk,
    int distance_mode,               /* 0=L2, 1=COSINE */
    /* 变体控制 */
    CpuFineVariant variant,
    int num_threads,                 /* 0 = OpenMP 默认 */
    /* 输出 */
    int* h_topk_index,               /* [n_query, topk] 原始索引（若 h_reordered_indices 非空）或重排位置 */
    float* h_topk_dist,              /* [n_query, topk] */
    CpuFineStats* stats              /* 可 nullptr */
);


/* =========================================================================
 * 持久化 coarse handle：避免在 batch-loop 场景里重复 cudaMalloc / memcpy centers。
 *
 * 典型使用方法（offline batch 循环）：
 *   CoarseHandle h;
 *   coarse_handle_init(&h, d_centers, nlist, dim);
 *   for (batch b: ...) {
 *       coarse_search(&h, h_query_batch, n_batch, nprobe, L2,
 *                     h_cluster_ids_batch, &t_coarse, &t_d2h);
 *   }
 *   coarse_handle_release(&h);
 *
 * d_centers 由调用方持有（本 handle 不做 free）；d_centers_norm 由 handle
 * 自己分配和释放（在 init 时一次性计算）。
 * ========================================================================= */
struct CoarseHandle {
    const float* d_centers;          /* 外部 owned，只借引用 */
    float*       d_centers_norm;     /* handle owned */
    void*        cublas_handle;      /* cublasHandle_t，void* 避免头文件污染 */
    int          n_total_clusters;
    int          dim;
    int          distance_mode_cached; /* 上次计算 norm 时用的 mode（仅 L2 需要 norm） */
};

void coarse_handle_init(
    CoarseHandle* h,
    const float* d_centers,
    int n_total_clusters,
    int dim
);

void coarse_handle_release(CoarseHandle* h);

/**
 * 做一次 GPU 粗筛，把 cluster id 拉回 host。
 * 内部 cudaMalloc/cudaFree 仅 per-batch 的 scratch（query / inner-product / seq），
 * 不碰 centers / norm；多次调用复用同一个 handle。
 */
void coarse_search(
    const CoarseHandle* h,
    const float* h_query,            /* [n_query_batch, dim] */
    int n_query_batch,
    int n_probes,
    int distance_mode,               /* 0=L2, 1=COSINE */
    int* h_cluster_ids_out,          /* [n_query_batch, n_probes] */
    double* out_coarse_ms,           /* 可 nullptr */
    double* out_h2d_ms,              /* 可 nullptr */
    double* out_d2h_ms               /* 可 nullptr */
);

/**
 * 纯 CPU fine（不含 coarse），用于和 coarse_search 配合做 cross-batch 累积。
 * h_coarse_cluster_ids 布局 [n_query_accum, n_probes]。
 */
void fine_search_cpu(
    CpuFineVariant variant,
    const float* h_base_rowmajor,
    const float* h_base_aosoa,
    const long long* h_aosoa_offsets,
    const long long* h_cluster_offsets,
    const int* h_cluster_counts,
    const int* h_reordered_indices,  /* 可 nullptr */
    int n_total_clusters,
    int dim,
    const float* h_query,
    const idx_t* h_coarse_cluster_ids,
    int n_query_accum,
    int n_probes,
    int topk,
    int distance_mode,
    int num_threads,
    int* h_topk_index,               /* [n_query_accum, topk] */
    float* h_topk_dist,              /* [n_query_accum, topk] */
    double* out_fine_ms,             /* 可 nullptr */
    long long* out_n_fma             /* 可 nullptr */
);

#endif /* __cplusplus */

#endif  /* INSITUANN_CPU_FINE_H */
