# PQ Cache 与 Flash KMeans 接入规划

本文记录 SIFT100M ablation 之后，Residual PQ 训练路径的两个后续工程目标：

1. 整理 PQ codebook / codes cache 协议。
2. 评估并规划 Residual PQ codebook training 如何引入 Flash KMeans assignment。

## 当前 SIFT100M 结果摘要

本次全量运行：

```text
SIFT100M, dim=128, nlist=131072, topk=10, n_query=10000, batch_size=256
nprobe={16,32,64,128,256,512}
```

关键日志：

```text
[ResidualPQTrainerGPU] fit begin n=100000000 dim=128 nlist=131072 M=16 K=256 d_sub=8 iters=25 batch_size=32768 total_batches=3052
[ResidualPQCache] 已保存: /data/dataset/pq_cache/SIFT100M-128-euclidean__nl131072__kmeans-full-op-kmeans-prec-tf32-iters20__rpq-M16-K256-dsub8-iters25-full-gpu-ooc-v1
```

PQ training 用时约：

```text
build_pq_ms = 498261 ms ~= 498 s ~= 8.3 min
```

IVFPQ 查询结果：

| nprobe | Recall@1 | Recall@5 | Recall@10 | query gpu_ms | qps |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0.7995 | 0.7644 | 0.7417 | 878.061 | 11388.7 |
| 32 | 0.8858 | 0.8573 | 0.8383 | 805.965 | 12407.5 |
| 64 | 0.9403 | 0.9214 | 0.9070 | 1250.53 | 7996.59 |
| 128 | 0.9731 | 0.9612 | 0.9504 | 2253.06 | 4438.42 |
| 256 | 0.9891 | 0.9826 | 0.9741 | 3748.22 | 2667.94 |
| 512 | 0.9953 | 0.9914 | 0.9833 | 5752.89 | 1738.26 |

IVFFlat 的同一组 nprobe Recall@10 分别为：

```text
0.7433, 0.8410, 0.9115, 0.9572, 0.9833, 0.9944
```

因此当前 IVFPQ 的 recall 已接近 IVFFlat，但查询端 CPU LUT/ADC 路径仍明显慢于最佳 IVFFlat combo。后续 PQ 训练 cache 能减少重复实验成本，但查询加速仍需要单独优化。

## 目标一：PQ Cache 协议对齐 KMeans Cache

### 当前状态

代码中已经存在 `ResidualPQCache`：

```text
cuda/dataset/common/residual_pq_cache.h
cuda/dataset/common/residual_pq_cache.cpp
```

当前 cache entry 目录形态：

```text
/data/dataset/pq_cache/
  <dataset>__nl<nlist>__<kmeans_algo_tag>__<pq_algo_tag>/
    meta.json
    codebook.fbin
    codes.u8bin
```

当前 key 包含：

```text
dataset_name
n_vectors
dim
n_lists
kmeans_algo_tag
pq_m
pq_k
pq_d_sub
pq_iters
trainer_tag
train_tag
```

当前已经支持三种状态：

```text
Miss
CodebookHitOnly
FullHit
```

这说明“PQ 可以 cache codebook”这件事已经有基础实现，而且本次 SIFT100M 跑完已经保存了 full cache。后续主要工作不是从零实现，而是把协议整理成和 KMeans cache 同等清晰、可控、可迁移。

### 和 KMeans Cache 对齐的原则

KMeans cache 的核心语义是：

```text
dataset spec + nlist + algorithm spec -> centroids + reorder metadata
```

PQ cache 应保持相同风格：

```text
dataset spec + nlist + kmeans spec + pq train spec -> residual PQ codebook + optional PQ codes
```

这里 `kmeans spec` 必须进入 PQ key，因为 residual PQ 训练依赖 coarse centroids 和 cluster-reordered data。只要 KMeans centroid 或 reorder 变了，PQ codebook 和 codes 都必须失效。

### 建议的 cache 层级

建议把 PQ cache 明确拆成两个 artifact 层级：

```text
codebook artifact:
  codebook.fbin        [M*K, d_sub] float32
  meta.json

codes artifact:
  codes.u8bin          [N, M] uint8, cluster-reordered
  meta.json 或沿用同 entry meta
```

语义：

- `CodebookHitOnly`：跳过 codebook training，但仍基于当前 reordered data 重新 encode。
- `FullHit`：同时跳过 codebook training 和 encode。
- `Miss`：完整训练 codebook，再 encode，再保存。

这和当前 `ResidualPQCacheStatus` 已基本一致，需要补的是控制开关和 meta 规范。

### 必须补齐的协议字段

现有 meta 字段还应补充：

```text
dataset_family
dataset_size_label
distance_metric
kmeans_assign_operator     # kmeans / flash-kmeans
kmeans_precision           # tf32 / fp16
kmeans_train_strategy      # FullLloyd / MiniBatch / Subset / Hierarchical
pq_train_sample_ratio
pq_train_max_samples
pq_precision               # tf32 / fp16, 后续扩展
residual_source_layout     # cluster-reordered-rowmajor
codes_layout               # cluster-reordered-[N,M]
cache_format_version
```

原因：

- `trainer_tag=gpu-ooc-v1` 太粗，无法区分后续 flash assignment / fp16 / sample training。
- `train_tag=full` 应保留，但要和 `train_sample_ratio/train_max_samples` 对齐。
- PQ codes 是依赖 cluster reorder 的派生产物，必须明确 `cluster-reordered`，不能误用于原始 row-major base。

### 控制开关

建议补齐与 KMeans cache 对称的环境变量：

```text
INSITUANN_DISABLE_PQ_CACHE=1       # 完全禁用 PQ cache 读写
INSITUANN_REBUILD_PQ_CACHE=1       # 忽略已有命中，训练后覆盖保存
INSITUANN_PQ_CACHE_CODEBOOK_ONLY=1 # 只保存/读取 codebook，不保存 codes
IVF_PQ_CACHE_DIR=/path             # 已存在，继续保留
```

推荐默认策略：

- 普通 ablation：启用 `FullHit`，节省重复实验时间。
- 对比 PQ trainer 算法：设置 `INSITUANN_REBUILD_PQ_CACHE=1` 或改变 `trainer_tag`。
- 只想比较 encode / search：使用 `CodebookHitOnly`。

### 实施步骤

1. 把 `ResidualPQCacheKey` 改名或扩展为 `ResidualPQCacheSpec`，风格参考 `DatasetSpec` / `KMeansSpec`。
2. 增加 `make_residual_pq_cache_spec(...)` 和 `make_residual_pq_algo_tag(...)`，避免业务代码手拼 tag。
3. 增加 `INSITUANN_DISABLE_PQ_CACHE` / `INSITUANN_REBUILD_PQ_CACHE` 控制。
4. 让 `dataset_pq.cuh` 只通过 cache spec 与 cache 交互，不散落字段赋值。
5. 加 unit test：
   - meta mismatch 必须 miss；
   - codebook-only 命中后可重新 encode；
   - full hit 后 build_ms 为 0；
   - 改变 kmeans algo tag / pq iters / M / K 必须 miss。
6. 加迁移脚本或只保留 v1/v2 并存。当前实验已经有 v1 cache，不建议直接破坏已有结果。

## 目标二：PQ 引入 Flash KMeans 加速

### 当前 ResidualPQTrainerGPU 流程

当前训练流程在 `ResidualPQTrainerGPU::train_codebook_gpu(...)` 中：

1. 每轮清空 `d_accum[M,K,d_sub]` 和 `d_counts[M,K]`。
2. 每个 batch 上传 `d_data[B,dim]`。
3. 根据 `cluster_offsets` 生成每个样本的 coarse cluster id。
4. 计算完整 residual：

```text
d_residual[B, dim] = x - coarse_centroid[cluster_id]
```

5. 对每个 subspace `m`：

```text
residual_m: [B, d_sub]，但在 d_residual[B, dim] 中是 strided layout
codebook_m: [K, d_sub]
```

当前 assignment 是：

```text
compute_strided_l2_norm_kernel
compute_centroid_l2_norm_kernel
cublasSgemm(residual_m, codebook_m)
update_best_from_dot_kernel
accum_strided_subspace_kernel
```

即每个 subspace 都 materialize 一个 `d_dot[B,K]` 矩阵。当前参数 `B=32768, K=256`，单个 subspace 的 `d_dot` 约 32 MB，16 个 subspace 每轮反复写读该矩阵。

### Flash KMeans 能加速的部分

Flash KMeans 只替换 assignment：

```text
cublasSgemm + d_dot materialization + update_best_from_dot
```

目标变成：

```text
flash_assign(residual_m, codebook_m, xnorm2, cnorm2)
    -> d_assign[B], d_best_dist2[B]
```

后续 `accum_strided_subspace_kernel` 可以保持不变。

收益来源：

- 不写 `B*K` 的 dot/distance 中间矩阵。
- 减少 global memory traffic。
- assignment 输出只保留 top1 id 和 distance。

### 直接接入的阻力

当前正式 Flash KMeans 接口更适合：

```text
d_data:      [B, dim] contiguous row-major
d_centroid:  [K, dim] contiguous row-major
dim:         128
K:           large, e.g. 131072
```

Residual PQ 的 subspace assignment 是：

```text
d_data:      [B, d_sub] logical view, but physical stride = dim
d_centroid:  [K, d_sub] contiguous
d_sub:       8
K:           256
M:           16
```

所以不能无脑复用当前 v8 大 K/大 dim 配置。主要不匹配点：

- data 是 strided subspace view，不是 contiguous `[B,d_sub]`。
- `d_sub=8` 很小，`K=256` 也小，当前 flash v8 的大矩阵 tile 不一定高效。
- 训练循环是 `B x M` 的多次小 assignment，而不是一次大 `B x 131072 x 128` assignment。

### 三种接入方案

#### 方案 A：先做 strided FlashAssign 接口

新增接口：

```cpp
flash_kmeans_assign_l2_strided_precomputed_norms(
    const float* d_data,
    int data_stride,
    int data_offset,
    const float* d_centroids,
    const float* d_xnorm2,
    const float* d_cnorm2,
    int n,
    int k,
    int dim,
    idx_t* d_best_idx,
    float* d_best_dist,
    ...);
```

优点：

- 不额外 materialize `[B,d_sub]`。
- 最贴合当前 PQ trainer。
- 可以直接替换每个 subspace 的 GEMM assignment。

缺点：

- Flash kernel 内部 load 变成 strided，coalescing 可能变差。
- 当前 v8 kernel 要做较多模板/访存层改造。
- 小 `d_sub=8, K=256` 未必能跑赢 cuBLAS。

#### 方案 B：materialize subspace residual，再调用普通 FlashAssign

每个 subspace 先生成：

```text
d_residual_sub[B,d_sub]
```

然后调用普通 contiguous FlashAssign。

优点：

- 接口改动最少。
- 最容易验证正确性。

缺点：

- 多一次写读 `B*d_sub`，但这个量远小于 `B*K`。
- 仍要为小 K/小 D 做专门 tile，否则 flash 可能不快。

#### 方案 C：写 PQ 专用 fused assignment kernel

直接针对 `d_sub=8, K=256` 写一个 PQ KMeans assignment：

```text
one query residual subvector -> scan 256 codewords -> best code
```

可选进一步融合：

```text
assignment + accum
```

优点：

- 最符合 PQ codebook training 的真实形状。
- 不受当前 Flash KMeans 大 K kernel 的限制。
- 可以直接避免 `d_dot[B,K]`。

缺点：

- 这不是简单复用 Flash KMeans，而是写 PQ 专用算子。
- 如果融合 accum，需要处理 atomic / block reduce / codeword imbalance，复杂度会上升。

### 推荐路线

不建议第一步就把当前 v8 flash kernel 硬接进 PQ。原因是 PQ 的核心 shape 是小 `K=256`、小 `d_sub=8`，和 KMeans `K=131072, dim=128` 完全不同。

推荐路线：

1. **先做方案 B 的原型单测**：
   - 固定 `B=32768, K=256, d_sub=8`。
   - 比较三条路径：
     - 当前 `cuBLAS GEMM + update_best`
     - contiguous FlashAssign
     - PQ 专用 naive fused scan
   - 指标只看 assignment，不含 residual 构建和 accum。

2. **如果 FlashAssign 不快，转方案 C**：
   - 写 `pq_assign_top1_kernel`。
   - 输入 strided residual、contiguous codebook。
   - 输出 `d_assign[B]` 和 `d_best_dist2[B]`。
   - 先不融合 accum。

3. **如果方案 C assignment 快，再考虑融合 accum**：
   - 当前 accum 是每个 subspace 单独 kernel。
   - assignment + accum 融合可以减少一次 `d_assign` 写读。
   - 但 atomic 到 `[K,d_sub]` 的竞争需要评估，先不要一次做太大。

4. **cache key 必须区分 trainer**：
   - 当前 `trainer_tag=gpu-ooc-v1`。
   - 新路径建议：

```text
gpu-ooc-cublas-v1
gpu-ooc-flashassign-v1
gpu-ooc-pqfused-v1
```

这样可以并存比较，不污染已有 cache。

### 预期收益判断

PQ codebook training 当前约 8.3 分钟，单 iter 约 17.2 秒。当前每 iter 的主要计算是：

```text
3052 batches * 16 subspaces * GEMM(B=32768, K=256, d_sub=8)
```

因为 `K=256,d_sub=8` 很小，cuBLAS 单次 GEMM 本身可能不是瓶颈，瓶颈也可能来自：

- 3052 次 batch 循环的 kernel launch 数量；
- `d_dot[B,K]` 写读；
- `compute_strided_l2_norm` 和 `accum_strided_subspace`；
- H2D 上传和 residual 构建；
- 每个 subspace 单独调度导致 launch 密度高。

所以“引入 Flash KMeans”不一定等价于直接显著加速。更可靠的目标是：

- 先用单测确认 assignment-only 是否有收益；
- 再看完整 trainer 的 per-iter breakdown；
- 最后决定是复用 Flash KMeans，还是写 PQ 专用 fused kernel。

## 下一步建议

优先级如下：

1. 固化 PQ cache 协议和控制开关，因为它能立即减少重复实验成本。
2. 给 ResidualPQTrainerGPU 加分段计时：
   - H2D data
   - build cluster ids
   - build residual
   - assignment
   - accum
   - update centroids
3. 写 `test_residual_pq_assign` 单测，专门扫 `B,K,d_sub,M`。
4. 在单测中比较 `cuBLAS`、`FlashAssign`、`PQ fused scan`。
5. 根据单测结果决定是否正式接入 trainer。

