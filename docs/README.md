# InSituANN 文档

本文是文档索引。判断项目当前事实时，优先看“当前入口”和“当前主题文档”；历史/研究笔记可帮助理解演进背景，但不一定反映当前代码。

## 当前入口

- [00-AI Entry](00-ai-entry.md)：给 AI/新协作者的最短可信上下文
- [项目根 README](../README.md)：仓库总入口、构建入口、当前硬约束
- [09-文档维护规则](09-maintenance.md)：human-AI 协作下的文档同步规则

## 当前主题文档

- [01-概述](01-overview.md)：项目简介、主路径和系统要求
- [02-架构](02-architecture.md)：GPU coarse + CPU fine 的模块边界和数据流
- [03-快速开始](03-quickstart.md)：环境、构建、E2E 运行
- [04-API参考](04-api.md)：C++ API 说明
- [05-性能优化](05-performance.md)：nprobe、batch、CPU fine、NUMA 和图表口径
- [06-数据集](06-datasets.md)：SIFT/DEEP/TEXT 文件格式与数据位置
- [07-单测与 Benchmark](07-unit-tests.md)：IVF-Flat 单测参数矩阵、计时和 recall 口径
- [08-CPU Fine 分层与 Combo](08-cpu-fine.md)：layout/kernel/schedule preset、Stage3 派发和线程 resolver
- [10-Nsight Systems 工作流](10-profiling-nsys.md)：统一 nsys 采集脚本和报告结构
- [11-Kernel Profiling Loop](11-kernel-profiling-loop.md)：人-AI 协作的 nsys/ncu kernel 优化闭环

## 毕设与实验文档

- [bishe/README.md](../bishe/README.md)：毕业设计材料总说明
- [bishe/01_experiments/plan.md](../bishe/01_experiments/plan.md)：论文实验缩小复刻计划
- [software_testing/README.md](../software_testing/README.md)：软件测试导论作业文档和测试结果记录
- [experiments/README.md](../experiments/README.md)：探索性实验区说明

实验结果分为两类：`raw_results/`、日志和临时文件是本地中间产物；`processed/` 与 `figures/` 是论文面向产物。

## 历史/研究笔记

以下文档允许保留旧名、旧目录设想或未完成方案，不应直接当作当前事实：

- [Nsight使用说明](Nsight使用说明.md)：早期 ann-benchmarks/Nsight 工作流说明
- [架构设计与目录结构方案](架构设计与目录结构方案.md)：旧 IVF-Tensor 阶段的目录设计草案
- [cluster-cache-restore-future-optimizations](cluster-cache-restore-future-optimizations.md)
- [cluster_edge_vector_analysis](cluster_edge_vector_analysis.md)
- [gt_neighbor_dispersion_analysis](gt_neighbor_dispersion_analysis.md)
- [trying/routeIVF](trying/routeIVF.md)
- [todolist](todolist.md)：未完成事项，不代表当前已实现能力

## 当前核心事实

| 主题 | 当前事实 |
|------|----------|
| 项目名 | InSituANN / `insituann`，旧 `ivftensor` 兼容已移除 |
| CUDA | 固定 `/usr/local/cuda-12.6`，CMake 只接受 12.6.x |
| Conda | 环境名 `insituann` |
| HDF5 | 当前主路径不使用 |
| 搜索主路径 | GPU coarse search + CPU Stage3 fine search |
| CPU fine 默认 | SIFT 使用 `u8_cluster_dynamic`；DEEP/TEXT 使用 `fp32_avx_cluster_dynamic`；NUMA 路径显式开启 |
| 线程数 | `INSITUANN_CPU_FINE_THREADS` > `OMP_NUM_THREADS` > 物理核数 |
| 稳定实验产物 | `bishe/01_experiments/processed/` 和 `figures/` |
