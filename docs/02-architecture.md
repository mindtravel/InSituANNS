# 架构设计

## 整体架构

```
┌─────────────────────────────────────────────────────────────┐
│                        用户层                                │
│  ┌──────────────┐  ┌──────────────┐                         │
│  │  E2E scripts │  │  C++ API     │                         │
│  └──────┬───────┘  └──────┬───────┘                         │
└─────────┼─────────────────┼──────────────────────────────────┘
          │                 │
          ▼                 ▼
┌─────────────────────────────────────────────────────────────┐
│                      核心模块层                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │   Dataset    │  │  Clustering  │  │  IVF Search      │  │
│  │   数据集管理  │  │  K-Means聚类  │  │  倒排搜索         │  │
│  └──────────────┘  └──────────────┘  └──────────────────┘  │
└─────────────────────────────────────────────────────────────┘
          │                 │                   │
          ▼                 ▼                   ▼
┌─────────────────────────────────────────────────────────────┐
│                      CUDA 实现层                             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │  GPU Kernels │  │  cuBLAS      │  │  Memory Pool     │  │
│  │  CUDA核函数  │  │  矩阵运算    │  │  内存管理         │  │
│  └──────────────┘  └──────────────┘  └──────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

当前论文实验主要通过 `bishe/01_experiments/scripts/` 下的 E2E 脚本进入 C++/CUDA 单测目标。Python binding 已移除；历史文档中出现的 ann-benchmarks 主要用于 recall 口径或早期 baseline 工作流，不代表当前运行入口。

## 核心模块

### 1. ClusterDataset (数据集)
```cpp
struct ClusterDataset {
    float* reordered_data;       // [n, dim] 重排后的向量
    int*   reordered_indices;    // [n] 原始索引映射
    float* centroids;            // [k, dim] 聚类中心
    ClusterInfo cluster_info;    // 聚类信息

    // 查询数据
    float* query_data;           // [n_query, dim]
    int*   ground_truth;         // [n_query, gt_k]
};
```

### 2. KMeansClustering (聚类)
```cpp
class KMeansClustering : public ClusteringInterface {
    void fit(float* data, int n, int dim, const ClusteringConfig& cfg);
    ClusteringResult get_result();
};
```

### 3. IVF Search (搜索)
```cpp
void ivfflat_search(
    const float* h_queries,      // 查询向量
    const int* h_cluster_sizes,  // 各聚类大小
    const float* h_cluster_vectors, // 聚类内向量
    const float* h_cluster_centers, // 聚类中心
    ...
);
```

## 数据流

```
1. 加载数据
   bvecs/fvecs → Pinned Memory → ClusterDataset

2. 构建索引
   Raw Data → K-Means → Cluster Assignment → Reorder

3. 搜索
   Query → GPU Coarse Search (找近邻聚类) →
   CPU Stage3 Fine Search (聚类内精确搜索) → Top-K
```

主路径 IVF 在 GPU 粗筛之后，由 **CPU Stage3** 执行 FP32/AoSoA/U8 精筛；布局、内核与调度三者通过 `cpu_fine_combo_name` preset 解析，详见 [08-CPU Fine 分层与 Combo](08-cpu-fine.md)。

## 内存布局

### Row-major 布局
```
数据存储: [vector_0, vector_1, ..., vector_n]
每个向量: [dim_0, dim_1, ..., dim_d]
```

### Interleaved 布局 (GPU 优化)
```
数据存储: [cluster_0_vectors, cluster_1_vectors, ...]
每个聚类内部: 32向量为一组交错存储
```

## 关键设计决策

| 设计 | 理由 |
|------|------|
| 原地重排 | 避免 2x 内存拷贝 |
| Pinned Memory | 零拷贝 GPU 传输 |
| 双缓冲流水线 | 隐藏 query 与中间结果传输延迟 |
| CPU fine combo | 将 layout/kernel/schedule 解耦，便于消融和按数据集选默认 |
| NUMA-aware 调度 | 当前 100M 主路径默认使用 NUMA preset，降低跨 NUMA 访问开销 |
