# 单测与 Benchmark

本文记录当前 IVF-Flat 端到端单测的参数矩阵和指标口径。

## IVF-Flat 端到端单测

相关目标：

```bash
cmake --build build --target test_ivfflat_search_sift -j
cmake --build build --target test_ivfflat_search_deep -j
cmake --build build --target test_ivfflat_search_text -j
cmake --build build --target test_ivf_sift_ablation -j
```

CPU 精筛的 **layout / kernel / schedule preset** 与 Stage3 派发关系见 [08-CPU Fine 分层与 Combo](08-cpu-fine.md)。

运行入口：

```bash
./build/tests/benchmark/ivfflat_search/test_ivfflat_search_sift
./build/tests/benchmark/ivfflat_search/test_ivfflat_search_deep
./build/tests/benchmark/ivfflat_search/test_ivfflat_search_text
```

三个单测均在同一进程内加载数据、构建或恢复 KMeans 索引，然后扫描查询参数，避免每个参数点重复加载全量数据。

## 数据集命名协议

单测统一使用 `cuda/dataset/common/dataset_spec.h` 解析数据集族和规模，并生成不同用途的名称。

数据集规模写法：

```text
1M, 10M, 100M, 1B
```

公共 helper：

```cpp
auto spec = make_dataset_spec(DatasetFamily::TEXT, "100M", 200, L2_DISTANCE);
```

派生名称：

```text
display_dataset_name(spec)    -> TEXT100M
dataset_key_name(spec)        -> TEXT100M-200-euclidean
groundtruth_dataset_name(spec)-> text100M
benchmark_dataset_name(spec)  -> text100M
```

其中 dataset key 可用于实验输出和 PQ cache key，ground truth/benchmark 名称用于召回计算和实验输出命名。这样避免在不同单测中分别手写 `TEXT100M-200-euclidean`、`text100M` 等字符串。

## 参数矩阵

当前支持的 query batch size：

```text
batch_size = 8, 256, 1024
```

nprobe 扫描范围：

```text
SIFT100M: 16, 32, 64, 128, 256, 512
DEEP100M: 1, 2, 4, 8, 16, 32, 64, 128
TEXT100M: 16, 32, 64, 128, 256, 512
```

结果表会记录 `batch_size` 列。SIFT 单测还会记录 `cpu_impl_id`，用于区分 CPU fine-search 实现。

## Benchmark 口径

搜索计时不再使用单测外层 `MEASURE_MS_AND_SAVE` 包裹 `ivfflat_search(...)` 的墙钟时间。表格中的 `gpu_ms` 来自 `SearchBenchmark` 返回的 `avg_batch_time_ms`。

`SearchBenchmark` 在 pipeline 内部记录：

- `total_time_ms`
- `avg_batch_time_ms`
- 每个 batch 的 `batch_id/start_query/n_queries/time_ms`
- `recall_at_1`
- `recall_at_5`
- `recall_at_10`
- 搜索阶段耗时：`query_preprocess_ms`、`coarse_search_ms`、`probe_metadata_ms`、`cpu_fine_ms`
- CPU fine 诊断字段：候选向量总数、每 query 平均候选数、最大候选数和最大探测列表长度

`SearchBenchmark` 不再负责实验 schema。它只提供通用 CSV 写入能力：调用方传入列顺序和字段值，benchmark 按列写出。具体 E2E CSV 列由各数据集单测决定，例如 TEXT 单测在 `append_text_e2e_csv_row` 中维护自己的列顺序。这样避免公用 benchmark 层依赖 SIFT/DEEP/TEXT 的具体字段名。

## Recall 口径

单测统一使用 ann-benchmarks 风格的 threshold recall。对 `Recall@10`，以 ground truth 第 10 近邻距离为阈值，统计返回结果中距离不超过该阈值的比例。

因此单测中不再额外使用 ID-overlap recall，也不再重复加载 ground truth 只为计算 recall。`--io-only` 路径仍保留 ground truth 加载检查，用于验证数据完整性。

## 输出列

DEEP/TEXT：

```text
pass_rate,n_vectors,dim,n_clusters,n_query,batch_size,n_probes,topk,
load_data_ms,load_base_ms,kmeans_ms,cpu_ms,gpu_ms,
query_preprocess_ms,coarse_search_ms,probe_metadata_ms,cpu_fine_ms,
cpu_fine_candidate_vectors,cpu_fine_avg_candidates_per_query,
cpu_fine_max_candidates_per_query,cpu_fine_max_probe_list_size,
speedup,recall,cpu_gpu_match,duplicates
```

SIFT：

```text
pass_rate,n_vectors,dim,n_clusters,n_query,batch_size,n_probes,topk,cpu_impl_id,
load_data_ms,load_base_ms,kmeans_ms,cpu_ms,gpu_ms,
query_preprocess_ms,coarse_search_ms,probe_metadata_ms,cpu_fine_ms,
cpu_fine_candidate_vectors,cpu_fine_avg_candidates_per_query,
cpu_fine_max_candidates_per_query,cpu_fine_max_probe_list_size,
speedup,recall,cpu_gpu_match,duplicates
```
