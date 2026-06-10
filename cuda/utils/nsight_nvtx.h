/**
 * @file nsight_nvtx.h
 *
 * Nsight Systems / NVTX 公共宏（`USE_NVTX` 由 CMake `INSITUANN_USE_NVTX` 注入；关闭时为 no-op）。
 * IVF Stage、单测等共用，避免多处重复 `#if USE_NVTX`。
 *
 * - NVTX_PUSH / NVTX_POP：区间（时间线横条，主要在 **CPU 线程** 轨道）
 * - NVTX_MARK：时间点标记（竖线，对应 nvtxMarkA）
 * - NVTX_NAME_CUDA_STREAM / NVTX_NAME_CUDA_EVENT：给 **CUDA stream / event** 起名；
 *   Nsight Systems 在 **CUDA HW** 时间线里会按 stream 名称分列，便于看 **H2D 与 kernel 在不同 stream 上的重叠**。
 *   需包含本头且链接 `nvToolsExt`；`nvToolsExtCudaRt.h` 随 CUDA Toolkit（部分版本在 `nvtx3/` 子目录，请保证 include 路径）。
 *   注意：`nvtxNameCudaStreamA` / `nvtxNameCudaEventA` **不复制** `name` 字符串，须指向**静态或永久**存储（字符串字面量等），勿传栈上临时缓冲。
 */
#ifndef INSITUANN_NSIGHT_NVTX_H
#define INSITUANN_NSIGHT_NVTX_H

#if defined(USE_NVTX) && USE_NVTX
#include <nvtx3/nvToolsExt.h>
#define NVTX_PUSH(name) nvtxRangePushA(name)
#define NVTX_POP() nvtxRangePop()
#define NVTX_MARK(name) nvtxMarkA(name)
#if defined(__CUDACC__) || defined(__CUDA__)
/* 多 stream 可视化：在 Nsight 中展开 CUDA GPU → Streams，或 Timeline 中按 stream 着色
 * 注意：使用 nvtx3 版本的 CUDA Runtime 头文件，避免与旧版 nvToolsExt.h 冲突 */
#include <nvtx3/nvToolsExtCudaRt.h>
#define NVTX_NAME_CUDA_STREAM(stream, name) nvtxNameCudaStreamA((stream), (name))
#define NVTX_NAME_CUDA_EVENT(ev, name) nvtxNameCudaEventA((ev), (name))
#else
#define NVTX_NAME_CUDA_STREAM(stream, name) ((void)0)
#define NVTX_NAME_CUDA_EVENT(ev, name) ((void)0)
#endif
#else
#define NVTX_PUSH(name) ((void)0)
#define NVTX_POP() ((void)0)
#define NVTX_MARK(name) ((void)0)
#define NVTX_NAME_CUDA_STREAM(stream, name) ((void)0)
#define NVTX_NAME_CUDA_EVENT(ev, name) ((void)0)
#endif

#endif /* INSITUANN_NSIGHT_NVTX_H */
