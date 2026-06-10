# InSituANN 概述

## 简介

InSituANN 是面向海量高维向量数据的近似最近邻（ANN）搜索系统，当前主路径采用 GPU 粗筛与 CPU 精筛的异构流水线。项目当前服务两类工作：根目录核心代码用于系统实现与验证，`bishe/` 用于毕业设计/论文实验整理，`experiments/` 用于探索新 idea。

## 核心特性

### 1. 高性能 IVF 索引
- **倒排文件索引**：将向量空间划分为 K 个聚类
- **两级搜索**：粗筛选 + 精筛选，平衡速度与精度
- **异构搜索流水线**：GPU 执行 coarse search，CPU 执行 exact fine search，减少 query-time 大规模向量传输

### 2. 灵活的聚类算法
| 算法 | 适用场景 | 特点 |
|------|----------|------|
| Lloyd | 中小数据集 | 精度高，收敛快 |
| Mini-batch | 大数据集 | 内存友好，适合 10M+ |

### 3. 多种 CPU Fine 组合
- **FP32 row-major**：DEEP/TEXT 当前默认路径
- **U8 row-major**：SIFT 当前默认路径
- **AoSoA**：用于消融和布局实验
- **NUMA schedule**：当前默认 preset 使用 NUMA-aware cluster dynamic 调度

### 4. Host 侧内存与流水线设计
- 支持 Pinned Memory，降低 CPU-GPU 查询与中间结果传输开销
- 当前主路径通过 C++/CUDA 实验目标直接驱动构建、搜索和统计输出

## 当前实验环境

近期 100M 级实验使用的机器：

| 组件 | 参数 |
|------|------|
| CPU | 2 × Intel Xeon Gold 6133，40 物理核 / 80 线程 |
| NUMA | 2 个 NUMA 节点 |
| 内存 | 约 502 GiB |
| GPU | NVIDIA RTX A6000 48 GiB |
| 数据盘 | `/data` 约 3.7 TiB |

注意：GPU driver 报告的 CUDA capability 不等于项目构建 toolkit。项目固定使用 `/usr/local/cuda-12.6`。

## 性能指标

100M 端到端实验关注：

- `recall_at_10`：ann-benchmarks 风格 threshold recall
- `gpu_ms`：pipeline 内部平均 batch 延迟
- 阶段耗时：`query_preprocess_ms`、`coarse_search_ms`、`probe_metadata_ms`、`cpu_fine_ms`
- 吞吐：由 batch 延迟和 query 数计算

论文图表输出在 `bishe/01_experiments/figures/`，清洗后的 CSV 在 `bishe/01_experiments/processed/`。

## 适用场景

- 图像/视频检索
- 推荐系统
- 语义搜索
- RAG 向量数据库

## 系统要求

| 组件 | 最低要求 |
|------|----------|
| CUDA Toolkit | 固定 12.6.x，默认 `/usr/local/cuda-12.6` |
| Conda | `insituann` 环境，包含 RAPIDS/cuVS |
| GPU | 支持 CUDA 12.6；100M 实验建议 48 GiB 级别显存 |
| CPU | 支持 AVX2；AVX-512 preset 需要 AVX-512F |
| 内存 | 100M 级实验建议数百 GiB，避免 host 精筛与 cache 受限 |
