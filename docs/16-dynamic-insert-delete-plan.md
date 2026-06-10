# 插入删除与动态维护规划

本文记录 InSituANN 加入插入、删除和后台整理能力的设计分析。重点是把动态维护和查询期解耦：查询阶段保持简单，复杂搬动、合并、重编码尽量放到后台维护或批处理阶段。

## 基本语义

### 插入

插入向量时：

```text
new vector -> 找最近 coarse centroid -> 插入该 cluster
```

如果使用 Residual PQ：

```text
residual = vector - owning_centroid
residual -> PQ encode -> append code
```

短期不重新训练 coarse centroids，也不重新训练 PQ codebook。插入只使用已有索引结构。

### 删除

删除采用软删除：

```text
vector_id -> deleted bitset 标记为 true
```

查询时所有路径必须检查 deleted bit。后台再按需做 compaction。

### 更新

更新可以视为：

```text
delete old id + insert new vector
```

是否保留同一个 external id 由上层 id map 决定。

## 和纯 CPU 向量数据库的相似之处

动态 IVF 系统和纯 CPU 向量数据库非常相似，尤其在存储层。

纯 CPU 向量库通常不会每次插入删除都移动大数组，而是使用：

- segment
- page/block
- slot
- deleted bitset
- free list
- compaction
- background merge

InSituANN 也应采用类似思想：聚类不是一段必须连续、立即紧凑的大数组，而是由多个 block 组成。

```text
cluster_id
  -> block_id[]
       -> slots[]
```

查询调度看到的是：

```text
cluster -> blocks -> live slots
```

底层物理位置可以变化，但逻辑 `vector_id -> location` 通过类似页表的映射维护。

## 推荐存储模型

### VectorLocation

维护 external/global id 到物理位置的映射：

```cpp
struct VectorLocation {
    uint32_t cluster_id;
    uint32_t block_id;
    uint32_t slot_id;
    uint32_t generation;
};
```

`generation` 用于避免旧引用误命中新插入数据。

### ClusterBlock

每个聚类占据多个相同大小 block：

```cpp
struct ClusterBlock {
    uint32_t cluster_id;
    uint32_t live_count;
    uint32_t deleted_count;
    uint32_t capacity;
    // vector payload / pq codes / scalar metadata
};
```

block 大小需要固定，便于调度和 SIMD/GPU task 构建。

### Page Table

全局维护：

```text
vector_id -> VectorLocation
cluster_id -> block list
free block list
per-cluster free slot list
deleted bitset
```

这就是用户提到的“类似页表思想”：逻辑 id 不直接等于物理数组 offset，物理搬动只更新映射。

## 插入路径

### 1. 选择所属聚类

插入时先做一次 coarse assignment：

```text
nearest centroid = argmin ||x - c||
```

这可以走已有 GPU/CPU coarse kernel。单条插入用 CPU 更简单；批量插入可以走 GPU。

### 2. 分配 slot

按优先级：

1. cluster 内已有空 slot。
2. cluster 追加一个空 block。
3. 从全局 free block list 取 block。
4. 分配新 block。

### 3. 写 payload

Flat 路径写原始向量：

```text
block.vector_payload[slot] = x
```

Residual PQ 路径写：

```text
block.pq_code[slot] = encode(x - centroid)
optional raw vector for exact rerank
```

如果 exact rerank 仍需要原始向量，则 raw payload 仍要保存。

### 4. 更新 metadata

```text
location table
deleted bitset
cluster live_count
block live_count
scalar metadata
```

## 删除路径

删除只做：

```text
deleted[vector_id] = true
block.deleted_count += 1
block.live_count -= 1
cluster.live_count -= 1
```

不立即移动向量。

查询路径必须保证：

```text
if deleted[id] skip
```

对 GPU residual PQ，deleted 检查有两个选择：

1. GPU scan 前通过 CPU filtered task 避免扫描高删除率 block。
2. GPU 返回候选后 CPU rerank 检查 deleted，保证正确性。

短期以第二种保证正确，再用 block live_count 做粗粒度跳过。

## 后台整理

动态系统的性能核心不在单次删除，而在后台整理策略。

### Block compaction

当 block 删除比例超过阈值：

```text
deleted_count / capacity > threshold
```

后台把 live slots 搬到同 cluster 的其它 block，或重建一个紧凑 block。

搬动后只更新：

```text
VectorLocation
cluster block list
block metadata
```

查询层不需要感知物理搬动。

### Cluster merge / split

插入长期偏向某些 cluster 后，cluster 大小会失衡。

可选后台策略：

- 只做 block compaction，不改变 centroid。
- 周期性 rebuild 部分热点 cluster。
- 离线重跑 KMeans/PQ，生成新 index，然后原子切换。

当前建议先不做在线 split/merge。它会影响 recall 和 cache 协议，复杂度明显高于收益。

### Delta segment

为了避免频繁改主索引，可以采用 delta segment：

```text
main immutable index + mutable delta index
```

查询时：

```text
search main + search delta + merge topk
```

后台定期把 delta 合并进 main。

这和纯 CPU 向量数据库非常接近，也适合先落地：

- main 保持当前高性能布局。
- delta 使用简单 row-major 或小 IVF。
- 删除用全局 deleted bitset 屏蔽 main/delta。

## 对现有 InSituANN 的影响

### 当前静态路径

当前系统默认假设：

```text
cluster vectors are contiguous after reorder
cluster_offsets + cluster_counts describe physical layout
```

动态 block 化后，这个假设会变成：

```text
cluster_offsets 只适用于 compact main segment
dynamic segment 使用 cluster -> block list
```

因此不建议直接把主路径改成完全动态。更稳妥的是分层：

```text
MainSegment:
  静态、紧凑、现有路径高性能消费

DeltaSegment:
  动态、block/page 管理、查询结果与 main 合并
```

### Flat fine

Flat CPU fine 容易支持 block list：

```text
probe cluster -> block list -> scan live slots
```

调度器从 cluster-based 扩展到 block-based 即可。

### Residual PQ GPU

Residual PQ GPU 对 layout 更敏感。建议：

1. main segment 继续使用当前 row-major PQ codes。
2. delta segment 初期走 CPU exact 或 CPU/PQ 简单路径。
3. 当 delta 足够大，后台 encode 并 merge 到 main。

不要一开始让 GPU kernel 同时支持大量动态 block 和碎片化 slot。那会把查询 kernel 复杂化，违背当前设计原则。

## 插入删除与标量过滤的关系

动态维护和标量过滤应共享 metadata：

```text
deleted bitset
block live_count
block scalar min/max
cluster live_count
cluster scalar summary
```

删除会影响过滤：

```text
live_count == 0 -> block/cluster 可跳过
```

插入会影响过滤：

```text
更新 block scalar summary
更新 posting list / bitmap
```

因此建议把 deleted 和 scalar metadata 放在同一个 CPU metadata 层管理。

## 查询期应避免的复杂性

不要在查询期做：

- 在线重聚类。
- 在线 PQ codebook 更新。
- 复杂 predicate 执行计划优化。
- 大量小粒度 GPU/CPU 往返。
- GPU kernel 内处理复杂动态结构。

查询期只做：

```text
coarse -> filtered task -> scan -> topk/rerank
```

复杂维护放到：

```text
insert batch
delete batch
background compaction
background merge
offline rebuild
```

## 推荐落地顺序

### 阶段一：软删除

实现：

```text
deleted bitset
CPU rerank deleted check
Flat CPU fine deleted check
per-cluster live_count
```

目标是正确性。

### 阶段二：DeltaSegment

实现：

```text
append-only delta vectors
delta id map
delta search
main + delta topk merge
```

目标是支持插入，不破坏 main index 性能。

### 阶段三：block/page metadata

实现：

```text
cluster -> block list
block live_count
free slot list
background compaction
```

目标是减少删除后的扫描浪费。

### 阶段四：批量 merge

实现：

```text
delta -> assign cluster -> reorder/encode -> merge into main
```

目标是把动态写入重新转化为查询友好的静态布局。

### 阶段五：后台 rebuild

当插入分布明显偏移或 recall 下降时：

```text
重新训练 coarse/PQ -> 构建新 index -> 原子切换
```

## 结论

插入删除的核心不是让当前静态数组立即变成完全动态数组，而是引入 CPU 向量数据库常见的分层维护思想：

```text
高性能静态 main segment + 可写 delta segment + deleted bitset + block/page metadata + 后台 merge/compaction
```

这能最大限度保留当前 InSituANN 在静态大规模查询上的优化成果，同时逐步支持动态更新。
