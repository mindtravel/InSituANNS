# Update Overlay 复现计划

## 目标

目标是复现论文中 `Update Handling` 和 `Update Overhead` 描述的 update overlay 实验，并且和 IVFTensor 的实现语义保持一致。

这里复现的不是 query-copy smoke test，而是论文里的 snapshot-delta 设计：

- 主 IVF / IVFPQ 索引在查询期间保持 immutable snapshot；
- 插入向量进入 published delta segment；
- 删除用 tombstone bitmap / tombstone set 表示；
- 查询时读取一个一致状态：main snapshot + published delta + tombstones；
- 后台 compaction / rebuild 不计入 query-time overhead；
- Exact 和 PQ 是两条不同实验分支，不能混成一种实现。

论文表格同时报告了 Exact 和 PQ 的 update overhead，所以 benchmark 结构应该支持两种 backend，共用 workload、GT 和指标统计。

## 和论文一致的两条分支

### Exact 分支

对应论文中的 `\ourname{}-Exact`。

语义：

- main IVF snapshot 不更新；
- 插入向量按 coarse centroid 分配到 delta list；
- published delta 以 list-major / cluster-major 形式保存 full vectors、offsets、counts、ids；
- 查询每个 probed list 时同时扫描 main range 和 delta range；
- tombstoned static ids 不允许出现在最终结果中；
- 最终 top-k 由 main candidates 和 delta candidates merge 得到。

IVFTensor 参考文件：

```text
/workspace/IVFTensor/update_overlay_latest_20260601/_tmp_remote_update_runner/optimized_update_exact_runner.cu
```

对应实验脚本：

```text
run_sift_random_u8_exact_update_cells_ivfgpu_overfetch10_mutablepublish.sh
```

### PQ 分支

对应论文中的 `\ourname{}-PQ`。

语义：

- main IVFPQ snapshot 不更新；
- 插入向量用当前 residual-PQ codebook 编码；
- published delta 保存 full vectors 和 residual-PQ codes；
- 查询时 main PQ codes 和 delta PQ codes 走同一套 GPU-side PQ pruning / hierarchical merge；
- CPU exact rerank 只处理 bounded candidate set；
- tombstones 在候选输出和最终 rerank 前后都要保证过滤。

IVFTensor 参考文件：

```text
/workspace/IVFTensor/update_overlay_latest_20260601/_tmp_remote_update_runner/pqgpu_update_overlay_sift1b.cu
```

对应实验脚本：

```text
run_sift_pqgpu_mutable_delta_publish.sh
```

注意：PQ 的最终论文数字不能用“CPU exact scan 全部 active inserts”代替。这个可以作为 debug baseline，但不符合论文中“delta PQ codes 参与同一 GPU pruning path”的解释。

## Workload 构造

论文表格是 SIFT-1B update overhead，因此主实验使用 SIFT-1B。

Update cells：

```text
0M insert / 0M delete      baseline
10M insert / 10M delete
50M insert / 50M delete
100M insert / 100M delete
```

插入数据使用 IVFTensor update-overhead 脚本对应的 `random-u8` 模式：

- 固定 seed 生成 uint8 delta vectors；
- 插入 id 从 base 后连续编号：

```text
insert_id = base_n + delta_row
```

删除数据使用 tombstone：

- 不物理删除 main snapshot；
- 生成 deterministic static id set；
- 查询结果中如果 static id 命中 tombstone，则过滤；
- delete count 和 insert count 配对。

`query-copy` 只保留为 smoke/debug workload，不能用于论文复现结果。

## GT 构造

GT 必须是 update-aware，不能直接使用 stale static GT，也不能使用 query-copy 人工 GT。

每个 update cell 的动态 GT 构造方式：

1. 加载足够深的 static GT pool，优先 GT@1000；
2. 对 static GT pool 过滤 tombstoned ids；
3. 对 active insert delta 做 exact search，得到 delta candidates 和 exact distances；
4. 将 filtered static candidates 和 delta candidates 按 exact distance merge；
5. merge 后前 `K` 个 id 是该 update cell 的动态 GT。

公式：

```text
GT_t = topK( static_GT_pool - tombstones_t + exact_delta_candidates_t )
```

这部分应该做成通用模块，IVFFlat 和 IVFPQ 共用同一个 recall 逻辑，避免两个 backend 的 recall 口径不一致。

## Benchmark 抽象

我建议把 benchmark 分成三层。

### 1. Workload 层

负责读取 manifest、timepoints、insert vectors、delete ids，不关心 IVFFlat 或 IVFPQ。

核心结构：

```cpp
struct WorkloadManifest {
    std::string dataset;
    size_t base_n;
    int dim;
    int topk;
    std::string insert_vectors_path;
    std::string delete_events_csv;
    std::string timepoints_csv;
    std::string static_gt_path;
    int gt_pool_k;
};

struct TimepointSpec {
    int index;
    int timepoint;
    int active_insert_n;
    int active_delete_n;
};

struct InsertVectors {
    std::vector<float> fp32;
    std::vector<uint8_t> u8;
    int n;
    int dim;
};
```

建议文件：

```text
tests/benchmark/update_workload/update_workload_io.cuh
```

职责：

- `load_manifest()`；
- `load_timepoints()`；
- `load_insert_vectors()`；
- `load_delete_ids()`；
- `load_static_gt_pool()`；
- env list parser，例如 `INSITUANN_UPDATE_BATCHES`、`INSITUANN_UPDATE_NPROBES`。

### 2. Update State / GT 层

负责当前 update cell 的逻辑状态和动态 GT。

核心结构：

```cpp
struct UpdateCell {
    int active_insert_n;
    int active_delete_n;
};

struct TombstoneView {
    const idx_t* ids;
    int count;
    // 后续可换成 bitmap / sorted vector / hash set
};

struct DynamicGt {
    std::vector<idx_t> ids;
    std::vector<float> dists;
    int n_query;
    int topk;
};
```

建议文件：

```text
tests/benchmark/update_workload/update_workload_state.cuh
tests/benchmark/update_workload/update_workload_gt.cuh
```

职责：

- 根据 `active_delete_n` 构造 tombstone view；
- 对 active inserts 做 exact delta GT；
- 合并 filtered static GT 和 delta GT；
- 计算 Recall@1 / Recall@5 / Recall@10；
- 后续可以把 tombstone 从 `unordered_set` 换成 bitmap，不影响 backend 接口。

### 3. Backend Adapter 层

统一暴露查询接口，隐藏 IVFFlat / IVFPQ 差异。

接口建议：

```cpp
struct UpdateSearchResult {
    std::vector<idx_t> topk_ids;
    std::vector<float> topk_dists;
    double wall_ms;
    double main_ms;
    double delta_ms;
    double merge_ms;
};

class UpdateBackend {
public:
    void prepare(...);
    UpdateSearchResult search(const UpdateCell& cell,
                              const TombstoneView& tombstones);
    const char* name() const;
};
```

C++ 里不一定要真的做虚类；为了少引入复杂性，可以用两个 adapter header，各自实现同名函数，runner 用模板或普通函数调用。

建议文件：

```text
tests/benchmark/ivfflat_search/ivfflat_update_workload_benchmark.cuh
tests/benchmark/ivfpq_search/ivfpq_update_workload_benchmark.cuh
```

对应入口：

```text
tests/benchmark/ivfflat_search/test_ivfflat_update_workload.cu
tests/benchmark/ivfpq_search/test_ivfpq_update_workload.cu
```

## 文件结构建议

最终结构建议如下：

```text
tests/benchmark/update_workload/
  update_workload_io.cuh          # manifest / csv / insert vectors / delete ids
  update_workload_state.cuh       # UpdateCell / TombstoneView / timepoint state
  update_workload_gt.cuh          # dynamic GT and recall
  update_workload_metrics.cuh     # CSV columns, overhead calculation
  update_workload_runner.cuh      # backend-independent outer loop, optional

scripts/update_workload/
  build_update_overlay_workload.py # paper-consistent random-u8 workload builder

 tests/benchmark/ivfflat_search/
  test_ivfflat_update_workload.cu
  ivfflat_update_workload_benchmark.cuh

 tests/benchmark/ivfpq_search/
  test_ivfpq_update_workload.cu
  ivfpq_update_workload_benchmark.cuh
```

是否需要 `update_workload_runner.cuh`：

- 第一版可以不强抽 runner，只抽 IO/GT/metrics；
- 等 IVFFlat 和 IVFPQ 都跑通后，再把共同 outer loop 收敛进 runner；
- 这样可以避免一开始为了统一接口写太多模板/抽象。

我建议第一阶段先抽：

```text
io + state + gt + metrics
```

暂时不抽复杂 polymorphic runner。

## IVFFlat 接入计划

第一版目标：复现 Exact update overlay 的 benchmark 口径。

步骤：

1. 复用现有 IVFFlat benchmark 的 dataset prepare 和 `ivfflat_search`；
2. main search 使用 `static_overfetch_k`，例如 128；
3. active delta 先做 exact scan baseline；
4. tombstone 过滤 main candidates；
5. merge main candidates 和 delta candidates；
6. 用公共 dynamic GT 算 recall；
7. 输出统一 CSV。

后续再把 active delta 从“全量 exact scan”换成真正 list-local published delta scan：

- 插入向量按 nearest centroid 分配到 delta lists；
- 查询只扫描 probed lists 的 delta range；
- 这样才完全贴近论文 Exact 分支的 overhead。

## IVFPQ 接入计划

第一版目标：先保持现有 IVFPQ update benchmark 可跑，并复用公共 workload/GT/metrics。

步骤：

1. 迁移现有 `ivfpq_update_workload_io.cuh` 到公共 `update_workload_io.cuh`；
2. 保留当前 CPU exact delta scan 作为 correctness baseline；
3. 接入公共 dynamic GT；
4. 确认 baseline / update cell 的 recall 和时间列合理；
5. 再实现 paper-consistent PQ delta path：
   - 插入向量 residual-PQ encode；
   - delta PQ codes cluster-major publish；
   - main PQ + delta PQ 走同一 GPU pruning；
   - CPU exact rerank bounded candidates；
   - tombstone filter。

最终论文数字必须来自第 5 步，而不是 CPU exact delta scan baseline。

## CSV 指标

公共 CSV 至少包含：

```text
system,backend,dataset,workload_manifest,
batch_size,nprobe,topk,static_overfetch_k,
timepoint_index,timepoint,active_insert_n,active_delete_n,repeat,
wall_ms,main_ms,delta_ms,merge_ms,qps,
recall_at_1,recall_at_5,recall_at_10
```

处理脚本再根据 baseline 计算：

```text
qps_overhead = 1 - qps_update / qps_base
abs_delta_recall10 = abs(recall10_update - recall10_base)
```

Backend-specific 字段可以附加：

IVFFlat：

```text
coarse_search_ms,probe_metadata_ms,cpu_fine_ms,cpu_fine_scan_ms,cpu_fine_merge_ms
```

IVFPQ：

```text
coarse_search_ms,probe_metadata_ms,pq_fine_ms,
rpq_gpu_search_ms,rpq_adc_scan_ms,rpq_cpu_rerank_ms
```

## 实现顺序

1. 新增公共 `update_workload` 目录，先放 IO / state / GT / metrics；
2. 更新 workload builder，支持 paper-consistent `random-u8` update cells；
3. 让 IVFFlat 先接入公共 benchmark，得到 Exact baseline；
4. 让 IVFPQ 复用公共 IO/GT/metrics，保留现有 CPU exact delta baseline；
5. 实现 IVFFlat list-local delta scan，贴近论文 Exact；
6. 实现 IVFPQ published delta PQ codes，贴近论文 PQ；
7. 写 processed CSV / table 脚本，生成论文表格。

## 当前判断

合理的抽象边界是：

```text
workload / GT / metrics 通用
search backend 分开
runner 第一阶段不要过度抽象
```

这样做的好处是：

- IVFFlat 和 IVFPQ 的数据、GT、timepoint、CSV 口径一致；
- 后续替换 delta scan 实现不会影响 workload 和 recall；
- 可以先跑出 correctness baseline，再逐步逼近论文最终实现；
- 不会为了同时适配 Exact 和 PQ 提前写一套复杂虚类框架。
