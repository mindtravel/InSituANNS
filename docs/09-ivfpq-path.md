# IVFPQ 路径说明

本文档记录当前 IVFPQ 的算法路径和实现边界。

## Storage 生命周期原则

- 离线索引构建和查询阶段 storage 构建必须分离。离线构建阶段可以为了 KMeans 训练、final assignment、Residual PQ 训练和 PQ code 生成而加载 fp32 base vectors。cluster metadata 和 PQ artifacts 生成或写入 cache 后，进入查询评测前必须释放 fp32 base vectors。
- 查询阶段只加载当前 prepare 后选定路径真正需要的 storage：cluster metadata、PQ codes/codebook、u8 row-major、fp32 row-major 或 AoSoA。不能因为某个 cache/helper API 需要 `ClusterDataset` 就默认 materialize fp32 base。
- 对 SIFT/SpaceV 这类 u8 大数据集，查询阶段的 u8 路径应直接从源文件/cache 读取并重排 u8 storage。全量 u8 转 fp32 base 只允许出现在离线构建阶段，cached query run 禁止这样做。
- cache hit 是纯查询准备路径；cache miss 可以触发离线构建，但日志必须明确，并且 KMeans/PQ artifacts 构建完成后立即释放临时 base vectors。

## 当前总体路径

当前 SIFT ablation 纳入的是 residual PQ GPU 路径：

```text
ivfpq_residual_pq_gpu_pq_aosoa16_cpu_exact_rerank
```

CPU/GPU 分工是：

```text
GPU:
  IVF coarse search
  residual PQ LUT build
  PQ code ADC scan
  每个 probe 产生 local_k 个候选
  每个 query 合并成 global_k 个候选

CPU:
  从 global_k 候选中做 exact rerank
  输出最终 topk
```

旧的 CPU LUT/ADC 路径和 GPU-LUT 后回 CPU ADC 路径只作为历史实现，不再作为 SIFT ablation 主路径。

## 抽象层级

Residual PQ GPU 查询分四层：

```text
实验入口:
  tests/benchmark/ivfpq_search/test_ivfpq_sift.cu
  bishe/01_experiments/scripts/run_insituann_sift_ablation.sh

IVFPQ pipeline:
  cuda/search/ivfpq_search.cu
  cuda/search/stage/ivfpq_search_prepare.cu
  cuda/search/stage/ivfpq_search_stage1.cu
  cuda/search/stage/ivfpq_search_stage2_cpu.cpp
  cuda/search/stage/ivfpq_search_stage3_cpu.cpp

Residual PQ GPU dispatch:
  cuda/search/fine_strategy/fine_search_strategy.h
  cuda/search/stage/residual_pq_gpu.cuh
  cuda/search/stage/residual_pq_gpu.cu

Kernel:
  residual_pq_m16_k256_probe_topk_kernel
  residual_pq_query_reduce_rerank512_kernel
```

当前核心配置集中在：

```cpp
insituann::search::ResidualPQGpuSearchSpec
```

字段含义：

```text
topk:
  最终返回的 exact top-k。

local_k:
  每个 (query, probe cluster) 在 GPU ADC scan 后保留的候选数。
  当前支持 10/16/32。

global_k:
  每个 query 在 GPU 上跨 nprobe 合并后保留的候选数。
  CPU exact rerank 只处理这 global_k 个候选。

pq_m, pq_k:
  PQ codebook 形状。当前 GPU kernel 固化支持 M=16,K=256,dim=128。
```

参数入口：

```text
INSITUANN_RPQ_LOCAL_K
INSITUANN_RPQ_GLOBAL_K
```

`INSITUANN_RPQ_RERANK_N` 仍作为历史兼容输入，内部会映射到 `global_k`。

语义边界：

```text
local_k:
  控制每个 probe 的候选覆盖率和 probe-local heap/register/shared 开销。

global_k:
  控制跨 probe 合并后的候选池大小，以及 D2H 和 CPU exact rerank 工作量。

topk:
  用户最终需要的返回数量，不应和 local_k/global_k 混用。
```

## 索引构建路径

入口：

```text
tests/benchmark/common/benchmark_kmeans_common.cuh
  build_cluster_dataset_for_benchmark(...)

cuda/dataset/dataset_pq.cuh
  build_pq_artifacts_for_cluster_dataset(...)
```

步骤：

1. 调用 `ClusterDataset::init_with_kmeans(...)` 构建或加载 IVF 聚类。
2. 训练 residual PQ codebook，并把重排后的 base vectors 编码成 PQ codes：

```text
cuda/quantization/pq/residual_pq_quantizer.cuh
  ResidualPQQuantizerCPU::train_encode(...)
```

Residual PQ 的训练数据是：

```text
residual = base_vector - owning_ivf_centroid
```

对每个 PQ 子空间 `m`，训练一个 codebook：

```text
codebook[m][k][d_sub]
```

随后每个重排后的 base vector 被编码为：

```text
pq_codes[vector][m] = 当前子空间最近的 codeword id
```

当前生成的 PQ artifacts 只保存在内存中：

```text
pq_codes    [n_total_vectors, pq_M] uint8
pq_codebook [pq_M, pq_K, d_sub] float32
```

PQ codebook 和 PQ codes 不写磁盘 cache。

## 构建阶段线程模型

Residual PQ quantizer 已拆成调度层和 kernel 层：

```text
train_codebook_scheduler(...)
  在 PQ subspaces 之间开 std::thread workers

fill_subspace_residuals_kernel(...)
  串行填充一个 subspace 的 residuals

ivf::pq_kmeans_subspace(...)
  串行训练一个 subspace 的 kmeans

encode_scheduler(...)
  在 IVF clusters 之间开 std::thread workers

encode_cluster_kernel(...)
  串行编码一个 cluster

encode_one_kernel(...)
  串行编码一个 vector
```

当前 SIFT100M 的主要风险在训练 codebook 时的临时 buffer：

```text
local_subspace_resid size = n_total_vectors * d_sub * sizeof(float)
```

SIFT100M、`d_sub=8` 时，一个 subspace residual buffer 约 3.2 GB。如果多个 subspace worker 同时运行，临时内存会成倍增长。这会导致 100M run 在聚类完成后看起来“卡住”，甚至被系统 OOM kill，且还没有进入查询 benchmark。

## 查询路径

入口：

```text
cuda/search/ivfpq_search.cu
  ivfpq_search(...)
```

Pipeline：

```text
ivfpq_prepare(...)
ivfpq_run_pipeline(...)
  ivfpq_stage1_coarse(...)
  ivfpq_stage2_pq_fine(...)
  ivfpq_stage3_map_ids(...)
```

Stage 1：coarse search

```text
cuda/search/stage/ivfpq_search_stage1.cu
```

该阶段复用 IVF coarse 逻辑，为每个 query 找到 top-nprobe clusters。

Stage 2：PQ fine search

```text
cuda/search/stage/ivfpq_search_stage2_cpu.cpp
  ivfpq_stage2_pq_fine(...)

cuda/search/cpu_fine/cpu_fine_kernels_pq_resid.cpp
  cpu_fine_kernel_pq_resid_cpu_lut(...)
```

CPU fine 内部路径：

```text
cpu_fine_kernel_pq_resid_cpu_lut(...)
  调度层：OpenMP over queries

pq_cpu_lut_query_kernel(...)
  单 query 串行 kernel

build_query_residual_kernel(...)
  q_resid = query - centroid[cid]

build_lut(...)
  LUT[m][k] = ||q_resid_m - codebook[m][k]||^2

scan_pq_cluster_kernel(...)
  ADC distance = sum_m LUT[m][pq_code[m]]

pq_rerank_query_kernel(...)
  对 stage-1 candidates 去重，并 exact-rerank top-k
```

只有调度层开启 OpenMP 线程。单 query、单 cluster 的 kernel 不开线程。

## 为什么 PQ 理论上应该提升

IVF-Flat fine scan 对 probed clusters 中的每个候选向量计算 exact distance：

```text
candidate_count * dim
```

SIFT 的 `dim=128`。

IVFPQ ADC scan 把它替换成：

```text
每个 query-cluster:
  构建 LUT: pq_M * pq_K * d_sub

每个 candidate:
  ADC lookup/add: pq_M
```

当前常用 SIFT 配置：

```text
pq_M = 16
pq_K = 256
d_sub = 8
dim = 128
```

也就是说，单个 candidate 的 fine distance 从 128 维 L2 计算变成 16 次 table lookup/add。base vector 的内存访问也从读取完整向量变成读取 `pq_M` 字节的 PQ code。这就是 PQ 应该带来加速的地方。

因此，如果 IVFPQ 比 IVF-Flat 慢，优先怀疑实现开销、调度方式、计时边界或参数选择，而不是 ADC 算法本身不成立。

## 当前计时字段

IVFPQ benchmark CSV 当前包含：

```text
gpu_ms
coarse_search_ms
probe_metadata_ms
cpu_fine_ms
pq_adc_lut_scan_ms
pq_rerank_ms
build_pq_ms
```

字段含义：

```text
build_pq_ms:
  索引构建阶段；不应该计入单次 query latency

coarse_search_ms:
  GPU coarse search over centroids

cpu_fine_ms:
  CPU PQ fine 总耗时

pq_adc_lut_scan_ms:
  residual + LUT build + ADC cluster scan

pq_rerank_ms:
  候选集 exact rerank
```

当前 1M 结果里，`pq_adc_lut_scan_ms` 占据 `cpu_fine_ms` 的主要部分，而 `pq_rerank_ms` 很小。因此当前首要瓶颈不是最终 rerank，而是 residual/LUT/ADC 这一段，或者它的调度和内存行为。

## PQ 可能丢失预期收益的位置

### 1. LUT 重建成本

当前 CPU 路径对每个 `(query, probed cluster)` 构建一个 LUT，因为这是 residual PQ：

```text
q_resid = query - centroid[cid]
LUT depends on q_resid and codebook
```

所以 LUT build 的规模是：

```text
n_query * nprobe * pq_M * pq_K * d_sub
```

当 cluster 较小或 `nprobe` 很大时，LUT 重建成本会变得明显。如果每个 probed cluster 贡献的向量数太少，LUT 成本就无法被 ADC scan 充分摊销。

### 2. Rerank candidate 数量

当前测试中：

```text
pq_rerank_n = max(200, topk * 4)
```

从当前结果看 rerank 很小，所以它不是第一优化目标。但如果后续实验把 `rerank_n` 设得很大，rerank 也可能吞掉 PQ 的收益。

### 3. CPU 调度粒度

当前 scheduler 是 query 级并行：

```text
#pragma omp for schedule(dynamic, 4)
```

高 `nprobe` 下，每个 query 包含很多 clusters，并且 cluster size 方差较大。只按 query 分发任务可能产生负载不均。cluster-task scheduler 可能改善 CPU 利用率，但需要处理 per-query heap 合并问题。

### 4. PQ codes 内存布局

当前 PQ codes 布局是：

```text
pq_codes[vector][M]
```

ADC 在 cluster 内顺序扫描 codes，这一点本身是连续访问。但热循环仍然需要对每个 vector 做 `M` 次 code byte 读取和 LUT 访问。后续可以考虑 layout 实验、unroll、software prefetch 或 code packing。

### 5. 和 IVF-Flat 的公平对比

PQ 应该和相同 coarse stage、相同 `nprobe` 的 IVF-Flat 比较。如果 IVF-Flat fine 使用了高度优化的 CPU scheduler，而 IVFPQ 使用较简单的 query scheduler，那么结果里混入了调度器差异。

更公平的算法对比应该隔离为：

```text
same coarse ids
same probed clusters
flat exact fine only vs PQ ADC fine only
```

### 6. 错把 build time 算进 query latency

`build_pq_ms` 在大数据集上会很大，尤其是 100M。它是索引构建时间，不是查询时间。如果端到端单次实验把它算进查询延迟，PQ 会显得非常差。

## 当前 100M 风险

SIFT100M 当前流程是：

```text
load or build IVF clusters
train residual PQ codebook
encode 100M vectors into PQ codes
run query benchmark
```

Cluster cache 只覆盖 IVF clustering，不覆盖 PQ codebook 和 PQ codes。

由于 PQ artifacts 按要求不写磁盘 cache，每次 100M 实验都会在进程内重新生成。最重的内存点是训练 residual subspaces：

```text
local_subspace_resid = n_total_vectors * d_sub floats
```

SIFT100M、`d_sub=8` 时，一个 buffer 约 3.2 GB。多个 subspace worker 并行会让这部分内存成倍增长。如果 100M run 在聚类完成后没有继续输出，优先怀疑这里 OOM 或长时间训练。

## 判断 PQ 是否真的慢之前的检查清单

1. 确认 `build_pq_ms` 没有计入单次 query latency。
2. 确认 SIFT ablation 当前查询路径是 `ivfpq_residual_pq_gpu`。
3. 确认 GPU residual 回传路径已不存在。
4. 用相同 `nprobe` 对比 `cpu_fine_ms` 和 IVF-Flat fine time。
5. 分别看 `pq_adc_lut_scan_ms` 和 `pq_rerank_ms`。
6. 估算每个 `(query, cluster)` 平均扫描向量数：

```text
avg_cluster_size ~= n_total_vectors / nlist
candidate_count_per_query ~= nprobe * avg_cluster_size
```

7. 判断 LUT build 是否能被 ADC scan 摊销：

```text
LUT work per query ~= nprobe * pq_M * pq_K * d_sub
ADC work per query ~= nprobe * avg_cluster_size * pq_M
```

8. SIFT100M 上，先避免并发分配多个 GB 级 residual training buffers，再评价查询速度。

## 近期优化方向

1. 大数据集上限制 PQ codebook training 的 subspace workers，避免 OOM。
2. 给构建阶段增加明确进度日志：

```text
PQ train begin/end per subspace
PQ encode begin/end per cluster range
memory estimate
```

3. 增加 fine-only microbenchmark，复用内存中的 PQ artifacts，单独报告：

```text
coarse ids already available
flat exact fine only
PQ ADC fine only
```

4. 优化 `scan_pq_cluster_kernel(...)`：

```text
specialized M=16,K=256 path
unroll and prefetch PQ codes
consider cluster-level task scheduling
```

5. 如有必要，把 LUT build 和 ADC scan 分开计时。当前 `pq_adc_lut_scan_ms` 同时包含 residual/LUT 构建和 ADC scan。
