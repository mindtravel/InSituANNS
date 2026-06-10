# Flash KMeans 与流式 KMeans 接入计划

本文记录 Flash KMeans assignment 算子接入现有流式 KMeans 的接口边界和先行清理项。当前目标不是替换完整 KMeans 流程，而是先让 assignment 算子能无缝替换现有的 `GEMM + update_best` 路径。

## 当前约束

现有 Lloyd KMeans 的数据集可以大于显存。主机端数据按 batch 上传到两个 device buffer，聚类中心常驻显存，每轮流程为：

1. 清空 `d_accum` 和 `d_counts`。
2. 计算全量 centroid norm：`d_cnorm2[k]`。
3. 对每个数据 batch 计算 `d_xnorm2[B]`。
4. 对 centroid 按 `Ktile` 分块做 assignment。
5. 根据 assignment 做 sort-by-cluster 累加。
6. 更新 centroid。
7. 训练结束后对最终 centroid 再做一次 full assignment。

因此 Flash assignment 只应该替换第 4 步。第 2 步、第 3 步的 norm 计算应继续由 KMeans 调度层统一负责，不能在 Flash 算子内部隐式分配或重复计算。

## 目标接口

Flash assignment 的正式接口应只消费外部已准备好的 norm 和 workspace：

```cpp
flash_kmeans_assign_l2(
    const float* d_data,          // [batch_n, dim]
    const float* d_centroids,     // [k, dim]
    const float* d_xnorm2,        // [batch_n]
    const float* d_cnorm2,        // [k]
    int batch_n,
    int k,
    int dim,
    idx_t* d_best_idx,            // [batch_n]
    float* d_best_dist2,          // [batch_n]
    const FlashKMeansAssignConfig& config,
    FlashKMeansAssignWorkspace& workspace,
    cudaStream_t stream);
```

接口含义：

- `d_data`：当前上传到 GPU 的数据 batch，row-major。
- `d_centroids`：当前迭代的聚类中心，row-major，常驻 GPU。
- `d_xnorm2`：当前 batch 每个向量的平方范数，由 KMeans 调度层计算。
- `d_cnorm2`：全部聚类中心的平方范数，由 KMeans 调度层每轮计算一次。
- `d_best_idx`：输出 top1 聚类编号，后续 sort-by-cluster 累加继续复用。
- `d_best_dist2`：输出最近距离平方，objective 统计继续复用。
- `workspace`：Flash 算子私有 scratch，例如 partial packed buffer；不得在查询/训练循环内部 `cudaMalloc`。

## KMeans 侧清理项

已经适合直接保留的设计：

- Lloyd 主循环的大块显存、双缓冲、CUB 临时存储、cuBLAS handle 均由 `KMeansLloydWorkspace` 统一创建和销毁。
- 每个 stream 使用独立 `StreamEnv`，避免双缓冲竞态。
- `perform_assignment_only` 接收外部分配好的 `StreamEnv` 和 `d_data_buffer`，不会在 batch 循环中申请显存。

需要先修正的 KMeans-only 问题：

- Lloyd 每轮创建和销毁 `init_event`，应改为 workspace 成员并跨迭代复用。
- 原地聚类的 `assign_all_data` 外层再次按 batch 调 `perform_assignment_only`，而 `perform_assignment_only` 内部已经按 batch 流式处理，会导致 centroid norm 被重复计算；应改成一次调用。
- 注释中不能假设 `h_data` 必然是 pinned memory。当前接口允许 pageable memory，只是异步拷贝可能退化为同步。

## 分阶段接入

### 阶段 1：只修 KMeans 调度层

不改 Flash API。先确保 KMeans 当前流式路径没有循环内资源创建、没有重复 assignment 分块。

### 阶段 2：统一 norm 归属

移除 Flash assignment 内部的 norm 计算和 norm buffer 分配。所有 `xnorm2/cnorm2` 由 KMeans 或单测在调用前准备。

### 阶段 3：替换 assignment 内核

在 Lloyd 主循环中把 `cublasSgemm + kernel_update_best_from_dotT` 替换为 Flash assignment 调用，后续 `d_best_idx/d_best_dist2` 的消费者保持不变。

当前实现状态：

- `flash_kmeans_assign_l2_precomputed_norms(...)` 已提供外部 norm 入口。
- KMeans Lloyd workspace 已为每个 stream 预留 Flash scratch workspace。
- Lloyd 主循环已接入 Flash assignment v8，路径由 `KMeansCase.use_flash_assign` 显式控制，不再使用命令行环境变量控制。

推荐小规模验证命令：

```bash
./build/tests/unit/clustering/test_kmeans --compare-flash 1048576 4096 96 4
```

### 阶段 4：流式大数据验证

验证重点不是单算子峰值，而是：

- batch H2D 与计算是否仍可重叠；
- centroid norm 是否每轮只计算一次；
- `StreamEnv`、Flash workspace 是否均在循环外分配；
- final assignment 是否只做一次完整流式扫描。

## 后续优化路线：Coarse-to-Fine Center Pruning

当前 Flash KMeans 接入只替换“给定一批点，对全部中心做精确 top1 assignment”这一步，计算复杂度仍然是 `O(B * K * dim)`。当数据规模到 `1B`、中心数也较大时，哪怕单算子已经较优，整轮全量 assignment 仍然会非常慢。后续如果继续优化，优先级最高的方向不是再做更激进的 kernel 微调，而是做 coarse-to-fine center pruning。

核心思路：

1. 先为当前 `K` 个中心再构建一层更粗的小中心集。
2. 数据点先只和这层粗中心做一次 top1 或 topfew assignment。
3. 再只在对应粗分组内的候选中心子集里做精确 assignment。

这样每个点不再和全部 `K` 个中心比较，而是只和一个较小的 `K'` 子集比较，其中 `K' << K`。对于 `1B` 规模数据，这类结构性降复杂度通常比继续挖单个 fused kernel 更有收益。

为什么先不做：

- 这已经不是“替换现有 assignment 算子”的问题，而是改变 KMeans 训练流程。
- 需要重新定义中心层次、候选分组、以及每轮中心更新后 coarse 层是否同步更新。
- 需要评估精度回退，尤其是早期迭代中心变化较大时，pruning 是否会影响收敛。

后续落地时需要改动的层次：

- `KMeansCase / KMeansTrainStrategy`：
  新增 coarse-to-fine 训练策略，而不是继续塞进现有 Flash assignment 开关。
- KMeans workspace：
  需要常驻 coarse centers、center-to-group 映射、group offsets 等元数据。
- assignment 接口：
  Flash assignment 不再消费“全部中心”，而是消费每个 batch / 每个点对应的候选中心子集，或者消费按 group 划分后的中心块。

与当前 Flash KMeans 的关系：

- 当前 Flash assignment 仍然有价值，因为 coarse-to-fine 的 fine stage 依然需要一个高吞吐 top1 assignment kernel。
- 真正变化的是“候选中心集合的生成方式”，不是 top1 kernel 本身。

因此，后续优化顺序应是：

1. 先把当前全中心精确 assignment 路径跑稳、测清楚；
2. 再把 coarse-to-fine center pruning 作为新的训练策略单独实现；
3. fine stage 继续复用 Flash assignment，而不是重写一套全新 assignment kernel。
