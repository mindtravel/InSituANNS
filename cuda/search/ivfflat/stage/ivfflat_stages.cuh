#ifndef INSITUANN_IVFFLAT_STAGES_H
#define INSITUANN_IVFFLAT_STAGES_H

#include "search/ivfflat/ivfflat_search.cuh"
#include "search/ivfflat/ivfflat_search_ctx.h"
#include "search/kernels/fine/cpu_fine/executor/cpu_fine_batch_view.h"

/**
 * 完整搜索管线（基于 coarse/fine/arg 的结构化接口）
 * 粗筛阶段读取 coarse 上下文的 device/stream；精筛阶段读取 fine 上下文；搜索维度由 arg 提供。
 */
void ivfflat_prepare(IVFSearchCtx* ctx);

/**
 * Stage1: query norm + 粗筛（fp32 或 fp16 GEMM + topk）
 * @param pid pool slot id (0 或 1，当前统一使用 0)
 */
void ivfflat_coarse(IVFSearchCtx* ctx, int pid);

/**
 * Stage2: 将 cluster id 展开为 entry data
 * @param pid pool slot id (0 或 1，当前统一使用 0)
 */
void ivfflat_metadata(IVFSearchCtx* ctx, int pid);
void ivfflat_metadata_compact(IVFSearchCtx* ctx, int pid);

/** Stage3 CPU: host 多线程精筛（已包含回表，输出原始索引） */
void ivfflat_fine_cpu(IVFSearchCtx* ctx, const insituann::cpu_fine::CpuFineBatchView& view);

#endif /* INSITUANN_IVFFLAT_STAGES_H */
