# NUMA First-Touch Reorder Design

目标：让 `reordered_data` 的页归属和 NUMA CPU fine 调度一致。NUMA 不是单纯的搜索 kernel 选择，它首先是 KMeans 建索引阶段生成的数据布局策略。

## 核心结论

需要拆成两类 combo：

- `kmeans/layout combo`：建索引阶段配置，决定 KMeans 训练、最终 assign、reorder 和输出 layout。
- `search combo`：查询阶段配置，决定 coarse/fine 搜索 kernel、线程调度和 NUMA 读路径。

`*_numa` 不能只挂在 search combo 上。因为 reorder 发生在 KMeans 建索引阶段，搜索开始时 `reordered_data` 的物理页归属已经确定；如果构建时没有 NUMA first-touch，搜索阶段再选择 NUMA combo 只能绑核，不能改变数据页归属。

## 当前问题

错误边界：

```text
INSITUANN_CPU_FINE_COMBO -> ivf_kmeans() -> 选择 NUMA reorder
```

这个设计不对。`INSITUANN_CPU_FINE_COMBO` 是搜索阶段语义，却被 KMeans 构建阶段读取，导致两个问题：

- 同一个 dataset 构建一次后可能跑多个 search combo，此时 build-time layout 无法跟随每个 search combo 改变。
- search combo 看起来是查询参数，实际偷偷影响了聚类输出，实验可复现性差。

正确边界：

```text
KMeansSpec / ClusteringConfig -> KMeans build -> reorder layout
Search combo -> IVF search -> consume existing layout
```

## 配置模型

新增 KMeans layout 策略，而不是复用 search combo。

建议在 `cuda/clustering/kmeans/kmeans_policy.cuh` 中增加：

```cpp
enum class KMeansReorderPolicy {
    Standard,
    NumaFirstTouch
};

struct KMeansSpec {
    ...
    KMeansReorderPolicy reorder_policy = KMeansReorderPolicy::Standard;
};
```

并在 `ClusteringConfig` 中同步保存：

```cpp
struct ClusteringConfig {
    ...
    KMeansReorderPolicy reorder_policy = KMeansReorderPolicy::Standard;
};
```

命名规则：

- `make_kmeans_algo_tag()` 只描述聚类逻辑，不包含 NUMA layout。
- cache key 继续只由数据集、聚类数量和 KMeans 算法参数决定。
- CSV/日志单独记录 `reorder_policy=standard|numa`。

原因：NUMA first-touch 不改变 centroids、assign、cluster offsets/counts 或 permutation；它只改变 cache 命中后/聚类完成后 `reordered_data` 在内存中的页归属。磁盘 cache 本身也保存不了 NUMA 页归属。

## Cache 派生映射

不修改 cache 格式。现有 cache 已保存：

- `centroids`
- `reordered_indices`，语义为 `reordered_indices[dst] = src`
- `cluster_offsets`
- `cluster_counts`

streaming materialization 需要顺序读 raw vector 后找到写入位置，因此加载 cache 后临时反转：

```text
dst_pos[src] = dst
```

`dst_pos` 是通用派生结构，不是 NUMA 专用结构。standard streaming 和 NUMA streaming 都可以复用它；搜索阶段仍保留 `reordered_indices` 用于结果回原始 id。

成本：

- 时间：O(N) 一次反转。
- 内存：`N * sizeof(idx_t)`，1B 数据约 8GB。

这个成本比改 cache 格式更可控，先不额外保存 `dst_pos` 到磁盘。

## Materialization 路径

保留三条路径：

- `StandardInMemory`：raw 全量在内存，普通 permutation copy。
- `NumaOutOfPlace`：raw 全量在内存，按 cluster range 分 NUMA node first-touch 写出。
- `StreamingMaterialization`：命中 cache 后从磁盘顺序读 raw vectors，利用 `dst_pos` 写到最终 `reordered_data`；NUMA 版本按目标 cluster/node 分发写入。

1B 主线优先走 streaming materialization，避免同时持有 raw full base 和 reordered full base。

## 调用链

目标调用链：

```text
test / script
  -> KMeansSpec(reorder_policy)
  -> ClusteringConfig(reorder_policy)
  -> KMeansClustering::fit()
  -> ivf_kmeans(..., reorder_policy)
  -> standard reorder 或 NUMA first-touch reorder
```

搜索调用链保持：

```text
SearchBenchmark / ivfflat_search()
  -> search combo
  -> 选择 fine kernel 和线程调度
  -> 读取已经构建好的 reordered_data
```

注意：如果要公平比较 `u8_cluster_dynamic` 和 `u8_cluster_dynamic_numa`，两次可以复用同一份聚类 cache，但需要分别 materialize 内存布局：

- standard materialization + non-NUMA search combo
- NUMA first-touch materialization + NUMA search combo

不能把 standard materialization 直接拿去评价 NUMA search combo 的最终性能。

## 文件结构

`cuda/clustering/kmeans/`

- `kmeans_policy.cuh`
  - 定义 `KMeansReorderPolicy`
  - `KMeansSpec` 持有建索引布局策略
  - `make_kmeans_algo_tag()` 只输出聚类算法 tag，不包含 NUMA layout
- `kmeans.cuh`
  - `ivf_kmeans()` 参数增加 `KMeansReorderPolicy`
- `kmeans_clustering.cu`
  - 从 `ClusteringConfig` 传递 reorder policy
- `kmeans_reorder.cu`
  - 根据 `KMeansReorderPolicy` 选择普通 reorder 或 NUMA reorder
  - 不读取 search combo 环境变量

`cuda/clustering/`

- `clustering.cuh`
  - `ClusteringConfig` 持有 `KMeansReorderPolicy`

`cuda/dataset/`

- `dataset_impl_init.cuh`
  - 从 `KMeansSpec` 填充 `ClusteringConfig::reorder_policy`

`cuda/reorder/`

- `reorder.cuh`
  - 对外声明通用 reorder API 和 NUMA reorder API
- `standard_reorder.cu`
  - 通用 out-of-place permutation reorder
  - 不感知 cluster
  - 不感知 NUMA
- `numa_reorder.cu`
  - NUMA first-touch out-of-place reorder
  - 感知 cluster range
  - 感知 NUMA node 分工

## 重要方法职责

### `cpu_reorder_vectors_by_permutation(...)`

文件：`cuda/reorder/standard_reorder.cu`

职责：

- 通用 permutation copy。
- 不读取环境变量。
- 不感知 KMeans policy。
- 不感知 NUMA。

### `cpu_reorder_vectors_by_cluster_ranges_numa(...)`

文件：`cuda/reorder/numa_reorder.cu`

职责：

- 按 cluster 连续区间生成写出任务。
- 按输出字节量把 cluster range 分给 NUMA node。
- node 内 worker 绑到对应物理核。
- 由目标 node worker 首次写目标页，实现 first-touch。
- 只处理 `reordered_data`。

### `ivf_kmeans(...)`

文件：`cuda/clustering/kmeans/kmeans_reorder.cu`

职责：

- 完成 KMeans train 和 final assign。
- 构建 permutation 和 `ClusterInfo`。
- 根据 `KMeansReorderPolicy` 选择 reorder 实现。
- 不读取 `INSITUANN_CPU_FINE_COMBO`。

## 为什么 NUMA reorder 应单开路径

NUMA reorder 不是通用 permutation reorder 的一个小开关。

原因：

- 它依赖 cluster 连续区间。
- 它的目标是控制页归属，不只是提升 copy 吞吐。
- 它需要和 KMeans materialization policy 绑定，而不是和 cache key 绑定。
- 通用 reorder 应继续保持简单、确定、无 NUMA 语义。

## `reordered_indices`

`reordered_indices` 暂不做 NUMA first-touch。

原因：

- 体积远小于 `reordered_data`。
- 搜索主流量在向量数据。
- 继续走 `cpu_reorder_indices_by_permutation(...)` 即可。

## out-of-place 与 inplace

这里的 out-of-place 指：

- 输入 buffer 一份。
- 输出 buffer 一份。
- reorder 结果写到新 buffer。

这不是常数额外空间版本。常数额外空间通常对应 inplace。

优先做 out-of-place：

- 目标 buffer 独立。
- first-touch 语义明确。
- 可以让目标 node 线程首次写目标页。
- 验证内容一致性简单。

inplace 不适合作为主路：

- 原始数据加载时已经 first-touch。
- 原地 swap/cycle 不会重新决定页归属。
- 显式页迁移依赖 `move_pages`/`mbind`，系统依赖强，成本高。

## 验证

功能：

- standard layout 和 NUMA layout 的 `reordered_data` 内容一致。
- `reordered_indices`、`ClusterInfo`、recall 不变。
- 聚类 cache tag 在 standard/NUMA 下保持一致。
- CSV/日志中能看到 `reorder_policy=standard|numa`。

性能：

- 对比 standard layout + non-NUMA search combo。
- 对比 NUMA layout + NUMA search combo。
- 重点看 `cpu_fine_ms`、`qps`、`peak_rss_kb`。

日志：

- KMeans 构建时输出 reorder policy。
- NUMA reorder 真正执行时输出 `[numa_reorder] begin/done`。
- 搜索阶段日志只输出 search combo，不再暗示它改变 layout。
