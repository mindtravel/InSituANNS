# 性能优化指南

当前主路径是 GPU coarse search + CPU Stage3 fine search。性能分析应同时看 GPU 阶段、CPU fine 阶段、NUMA 和线程数；不要再按“GPU 精筛”思路调参。

## 关键指标

E2E CSV 中优先关注：

| 字段 | 含义 |
|------|------|
| `gpu_ms` | pipeline 内部平均 batch 延迟 |
| `recall` / `recall_at_10` | threshold Recall@10 |
| `query_preprocess_ms` | query 预处理耗时 |
| `coarse_search_ms` | GPU coarse search 耗时 |
| `probe_metadata_ms` | probe 元数据整理耗时 |
| `cpu_fine_ms` | CPU Stage3 精排耗时 |
| `cpu_fine_avg_candidates_per_query` | 每 query 平均候选量 |
| `cpu_fine_max_probe_list_size` | 最大 probe list 长度 |

论文图表使用 `bishe/01_experiments/processed/` 中清洗后的 CSV 生成，输出到 `bishe/01_experiments/figures/`。

## 搜索参数

### nprobe

`n_probes` 增大通常提高 recall，同时增加候选向量数量和 CPU fine 耗时。当前 100M E2E 扫描：

```text
SIFT100M: 16, 32, 64, 128, 256, 512
DEEP100M: 1, 2, 4, 8, 16, 32, 64, 128
TEXT100M: 16, 32, 64, 128, 256, 512
```

如果某个点吞吐异常高或低，优先检查：

- 是否与前后 nprobe 的 recall/候选数趋势一致
- 是否使用同一 CPU fine combo
- 是否使用同一线程数 resolver 结果
- 是否启用了 NUMA preset
- 是否存在单次运行抖动，需要复跑确认

### batch size

当前 E2E 使用：

```text
batch_size = 8, 256, 1024
```

小 batch 更接近低并发延迟场景，大 batch 更能摊薄 GPU coarse 和 pipeline 开销。论文图中不要只比较一个 batch 的结论。

## CPU Fine

默认 combo：

| 数据集 | 默认 combo | 说明 |
|--------|------------|------|
| SIFT | `u8_cluster_dynamic_numa` | 使用 U8 row-major 数据和 NUMA-aware cluster dynamic 调度 |
| DEEP | `fp32_avx_cluster_dynamic_numa` | 使用 FP32 row-major AVX 路径 |
| TEXT | `fp32_avx_cluster_dynamic_numa` | 使用 FP32 row-major AVX 路径 |

线程数由统一 resolver 控制：

```text
INSITUANN_CPU_FINE_THREADS > OMP_NUM_THREADS > physical core count
```

对比历史结果时，必须确认线程数和 NUMA 策略一致。当前实验机是 40 物理核 / 80 线程，默认会绑定到物理核数，除非环境变量覆盖。

## 内存与数据布局

- SIFT 默认 U8 fine path，避免不必要的 FP32 host 带宽开销。
- DEEP/TEXT 默认 FP32 row-major AVX fine path。
- AoSoA 主要用于布局消融，需要传入对应 AoSoA buffer 和 offsets。
- Pinned Memory 用于降低 host/device 传输开销，但主路径性能瓶颈经常在 CPU fine 候选扫描。

## 聚类

100M 级实验会直接按当前配置训练聚类。需要对比 KMeans 算法本身时，记录训练参数和随机种子，避免把数据加载或布局构建时间混入训练时间。

几十 GB 级 host 大数组优先使用普通内存，不建议整体 `cudaMallocHost`。可用 `cpu/utils/cpu_array_utils.h` 中的 helper：

```cpp
float* data = allocate_hugepage_aligned_array<float>(n * dim);
parallel_first_touch_pages(data, n * dim * sizeof(float));
init_array_multithreaded(data, n * dim, 1234, -1.0f, 1.0f);
```

如果马上要完整写入数组，可以省略单独 first-touch，直接用并行初始化完成 first-touch。需要确定性清零时使用 `parallel_fill_array(data, n * dim, 0.0f)`。

调 nlist / n_clusters 时同时观察：

- recall 曲线
- coarse search 耗时
- CPU fine 候选量
- setup/build 成本

nlist sensitivity 图由 `bishe/01_experiments/scripts/plot_insituann_sift_nlist_recall_cost.py` 生成。

## Profiling

Nsight 可用于 GPU 阶段定位，但 CPU fine 的热点还需要结合 Linux perf、阶段计时和 CSV 诊断字段分析。

```bash
nsys profile -o nsight_reports/insituann_e2e ./build/tests/benchmark/ivfflat_search/test_ivfflat_search_sift
```

`docs/Nsight使用说明.md` 是早期 ann-benchmarks 工作流笔记，属于历史/研究文档；当前 E2E 主入口以本仓库脚本为准。
