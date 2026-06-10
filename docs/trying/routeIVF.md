下面我把这个 idea 整理成一版**算法方案草案**。我先尽量按论文/技术设计文档的形式写，便于你审核哪些地方合理、哪些地方要删。

---

# Segment-Routed IVF：基于最近跨簇近邻的轻量级 IVF 路由索引

## 1. 核心目标

传统 IVF-Flat 的查询流程是：

1. 找最近的若干 IVF 聚类中心；
2. 扫描这些聚类对应的倒排桶；
3. 通过增大 `nprobe` 提高召回。

问题是，在高维向量空间中，真实近邻所在桶不一定是 query 最近的几个中心桶之一。为了覆盖这些桶，普通 IVF 往往需要较大的 `nprobe`。

本方案希望在不引入点级图索引、不做量化压缩、不依赖磁盘卸载的情况下，为 IVF 增加一个轻量的跨桶路由机制：

> 对每个向量，找到它最近的跨 IVF cluster 近邻，并用该近邻所在 cluster 作为路由信号。
> 然后把每个 IVF bucket 内的向量按这个路由信号重排成 segment。
> 查询时从少量入口桶开始，根据当前候选向量所在 segment 的 next cluster 扩展到更多有价值的桶。

---

# 2. 关键定义

给定数据库向量集合：

[
X = {x_1, x_2, \ldots, x_N}
]

训练 IVF 聚类中心：

[
{\mu_1, \mu_2, \ldots, \mu_M}
]

每个向量 (x) 被分配到一个 IVF cluster：

[
c(x) = \arg\min_i d(x, \mu_i)
]

对应的倒排桶为：

[
C_i = {x \in X : c(x)=i}
]

---

## 2.1 最近跨簇近邻

对每个数据库向量 (x)，定义它的最近跨簇近邻：

[
NN^{ext}(x)
===========

\arg\min_{y \in X,\ c(y)\neq c(x)} d(x,y)
]

对应的 next cluster 为：

[
next(x)=c(NN^{ext}(x))
]

这个 `next(x)` 是本算法的核心路由信号。

注意，这里不是普通最近邻：

[
NN_1(x)
]

因为普通最近邻很可能仍然在同一个 IVF bucket 内，不能提供跨桶路由能力。

---

## 2.2 路由 segment

对于每个 IVF bucket (C_i)，按照 `next(x)` 对桶内向量排序。

于是 (C_i) 被划分为若干 segment：

[
Seg(i,j)={x\in C_i: next(x)=j}
]

其中 (j\neq i)。

每个 segment 存一个 header：

```text
next_cluster_id = j
offset
length
```

因此每个 bucket 的结构为：

```text
Bucket i:
    Segment 0: next_cluster = j0, offset = o0, length = l0
    Segment 1: next_cluster = j1, offset = o1, length = l1
    Segment 2: next_cluster = j2, offset = o2, length = l2
    ...

    Vectors:
        vectors with next_cluster = j0
        vectors with next_cluster = j1
        vectors with next_cluster = j2
        ...
```

这样，`next(x)` 不一定需要作为 per-vector 字段单独存储。
因为向量已经按 segment 排好，扫描时只要知道当前向量属于哪个 segment，就能得到它对应的 `next_cluster_id`。

---

# 3. 建索引流程

## 3.1 输入

```text
X: database vectors
M: IVF cluster 数
K_ext: 搜索最近跨簇近邻时的最大候选深度
L_max: 每个 bucket 最多保留多少 routing segments，可选
```

---

## 3.2 Build Step 1：训练 IVF

训练 (M) 个 IVF centers：

[
\mu_1,\ldots,\mu_M
]

并将每个向量分配到最近 center：

[
c(x)=\arg\min_i d(x,\mu_i)
]

得到普通 IVF posting lists：

```text
C_1, C_2, ..., C_M
```

---

## 3.3 Build Step 2：为每个向量寻找最近跨簇近邻

对每个数据库向量 (x)，使用 IVF-Flat 或其他高召回 ANN 方法，在数据库中搜索 top-(K_{ext}) 近邻。

从搜索结果中找到第一个不属于本 cluster 的向量：

```text
for y in NN_K_ext(x):
    if c(y) != c(x):
        next(x) = c(y)
        break
```

如果 top-(K_{ext}) 内没有找到跨簇近邻，可以选择：

```text
next(x) = NULL
```

或者把它放入特殊 segment：

```text
DEAD / SELF / OTHER
```

在你当前 SIFT10M 预实验里，`M=131072` 时，约 99.34% 的点在非常浅的近邻列表中找到了跨簇近邻；`external_rank` 的 p50 为 2，p90 为 3，p95 为 4，说明最近跨簇近邻通常非常靠前。

---

## 3.4 Build Step 3：按 next cluster 重排每个 bucket

对每个 bucket (C_i)，按照 `next(x)` 排序：

```text
sort C_i by next(x)
```

然后生成 segment header：

```text
SegmentHeader:
    next_cluster_id
    offset
    length
```

如果某个 bucket 内出现的不同 next cluster 数为：

[
s_i = |{next(x): x\in C_i}|
]

则该 bucket 需要 (s_i) 个 segment headers。

你当前预实验中，`M=131072` 时：

```text
next_cluster_count mean = 53.30
p50 = 54
p95 = 72
p99 = 79
max = 107
```

说明每个 bucket 的有效 next cluster 数量大多是几十量级，segment table 的空间是可控的。

---

## 3.5 Build Step 4：可选 Top-L 截断

如果希望限制索引空间，可以只保留每个 bucket 中出现频率最高的 Top-(L) 个 next clusters。

其余 segment 可以：

1. 合并为 `OTHER`；
2. 保留向量但不参与 routing；
3. 或者在高召回模式下使用。

当前 SIFT10M 结果显示：

```text
Top-32 next clusters 覆盖约 71%
Top-64 next clusters 覆盖约 98.6%
```

所以 Top-64 是一个接近完整覆盖的起点，Top-32 是更压缩的起点。

---

# 4. 查询流程

## 4.1 输入参数

```text
q: query vector
k: 返回 top-k 结果
p: 初始 IVF 入口桶数量
T: 每轮使用多少个当前候选产生 next clusters
R: routing 轮数
B: 可选扫描预算
```

---

## 4.2 查询 Step 1：找入口桶

先和普通 IVF 一样，找到 query 最近的 (p) 个聚类中心：

[
P_0(q)=TopP_i\ d(q,\mu_i)
]

这些桶作为初始访问桶：

```text
frontier = P0
visited_clusters = empty
candidate_heap = empty
```

---

## 4.3 查询 Step 2：扫描当前 frontier buckets

对于当前 frontier 中未访问过的 bucket，扫描整个 bucket。

每扫描一个向量 (x)，计算：

[
d(q,x)
]

并更新 top-(k) 或 top-(T) 候选堆。

因为 bucket 内是按 segment 排列的，所以每个候选向量不仅有距离，也能知道它所在 segment 的 `next_cluster_id`。

候选记录可以是：

```text
Candidate:
    vector_id
    distance
    source_cluster
    segment_id
    next_cluster_id
```

---

## 4.4 查询 Step 3：由当前 top-T 候选生成下一轮 buckets

从当前最优的 top-(T) 个候选中取出它们的 `next_cluster_id`：

[
Next(q)={next(x):x\in TopT(q)}
]

去重并过滤已经访问过的 bucket：

```text
frontier = unique(next_cluster_id from top-T candidates)
frontier -= visited_clusters
```

然后进入下一轮扫描。

---

## 4.5 查询 Step 4：重复 R 轮

完整查询伪代码：

```text
Search(q, k, p, T, R):

    frontier = top-p nearest IVF centroids
    visited = {}
    heap = empty top-k heap
    route_heap = empty top-T heap

    for round in 0..R:
        new_frontier = frontier - visited

        for cluster_id in new_frontier:
            visited.add(cluster_id)

            for segment in Bucket[cluster_id].segments:
                next_cluster = segment.next_cluster_id

                for x in segment.vectors:
                    dist = d(q, x)

                    update top-k heap with (x, dist)
                    update top-T route heap with:
                        (x, dist, next_cluster)

        frontier = unique next_cluster from top-T route heap
        frontier = frontier - visited

        if frontier is empty:
            break

    return top-k heap
```

---

# 5. Single-candidate 与 multi-candidate 的关系

这里要明确一点：

## Single-candidate routing

每轮只用当前最近候选：

[
x^* = \arg\min_x d(q,x)
]

然后跳到：

[
next(x^*)
]

这种方式索引最简单，但风险较高。因为当前 top-1 候选不一定稳定，而且你的预实验显示 bucket 内并不存在单一主路由方向。Top-1 next cluster 覆盖不到 8%。

---

## Multi-candidate routing

每轮用当前 top-(T) 候选：

[
{x_1,\ldots,x_T}
]

然后访问：

[
{next(x_1),\ldots,next(x_T)}
]

注意，**multi-candidate 不等于每个向量存多条 next 指针**。

每个向量仍然只需要一个：

[
next(x)
]

multi-candidate 只是查询时使用多个候选向量产生多个 next clusters。

因此，multi-candidate 主要增加查询访问桶数，而不是新增索引空间。

---

# 6. 空间复杂度

## 6.1 普通 IVF 空间

普通 IVF-Flat 需要存：

1. 数据向量；
2. cluster centers；
3. posting list offset / length；
4. 向量 ID，可选。

本算法新增的主要空间是 segment headers。

---

## 6.2 新增空间

对于第 (i) 个 bucket，设其 segment 数为：

[
s_i = |{next(x):x\in C_i}|
]

则新增空间为：

[
O\left(\sum_{i=1}^{M}s_i\right)
]

如果每个 segment header 包含：

```text
next_cluster_id: 4 bytes
offset: 4 bytes
length: 4 bytes
padding/alignment: optional
```

则每个 header 大约 12 到 16 bytes。

新增空间大约为：

[
\left(\sum_i s_i\right)\times header_bytes
]

---

## 6.3 SIFT1B + 1M clusters 估算

假设：

```text
N = 1,000,000,000
M = 1,000,000
avg bucket size = 1000
```

如果每个 bucket 保留 Top-(L) routing segments：

| Top-L | 16-byte header 空间 | 12-byte header 空间 |
| ----: | ----------------: | ----------------: |
|    64 |           1.02 GB |            768 MB |
|   128 |           2.05 GB |           1.54 GB |
|   256 |           4.10 GB |           3.07 GB |
|   512 |           8.19 GB |           6.14 GB |
|  1000 |           16.0 GB |           12.0 GB |

因此，SIFT1B + 1M clusters 下，如果选择 Top-128 segments，每个 bucket 的 routing table 大约是 **2 GB 级别**；Top-256 大约是 **4 GB 级别**。

这远低于点级图索引。作为对比，如果每个点存 32 条 int32 邻居边，仅边 ID 就需要：

[
10^9 \times 32 \times 4 = 128\text{ GB}
]

本算法的新增结构是 cluster-segment 级，而不是 point-edge 级。

---

# 7. 查询复杂度

设：

* (p)：初始入口桶数；
* (T)：每轮 routing 使用的候选数；
* (R)：routing 轮数；
* (\bar{B})：平均 bucket size。

最多访问 bucket 数近似为：

[
p + R\cdot T
]

去重后实际通常更少。

如果每个 bucket 扫完整桶，则距离计算数约为：

[
O((p+R\cdot T)\cdot \bar{B})
]

对于 SIFT1B + 1M clusters：

[
\bar{B}=1000
]

例如：

```text
p = 4
T = 8
R = 2
```

最多访问：

[
4 + 2\times 8 = 20
]

个 bucket，距离计算约：

[
20 \times 1000 = 20,000
]

这是和普通 IVF 的 `nprobe=20` 同量级的扫描量，但区别在于：

> 普通 IVF 的 20 个 bucket 是按 centroid 距离选的；
> Segment-Routed IVF 的后续 bucket 是由实际候选向量的跨簇近邻结构引导的。

如果 routed bucket 更容易覆盖真实近邻桶，就能在相同扫描量下获得更高召回。

---

# 8. 为什么这个方法可能有效

核心假设是：

> 如果 query 在某个 bucket 中已经找到了接近它的候选向量 (x)，那么 (x) 的最近跨簇近邻所在 bucket，很可能也包含 query 的其他近邻。

形式化地说：

若 (x) 是当前访问桶中靠近 (q) 的点，且：

[
next(x)=c(NN^{ext}(x))
]

则 bucket (next(x)) 可能比单纯按 centroid 距离排序更值得访问。

这个机制补充了 IVF 的不足：

* IVF centroid 距离反映的是 query 到 cluster center 的距离；
* routed signal 反映的是数据点之间的局部跨簇近邻关系。

当前预实验支持这个假设的前半部分：最近跨簇近邻非常靠前，且距离通常和最近邻非常接近。

---

# 9. 与 HNSW / 图索引的区别

HNSW 存的是点级邻接关系：

[
x \rightarrow y_1,y_2,\ldots,y_m
]

空间大约是：

[
O(Nm)
]

本算法存的是：

[
bucket \rightarrow routing\ segments
]

并且每个向量只隐式属于一个 segment，不保存点级邻居 ID。

它不是点到点图，而是：

> IVF posting list 内部的 segment-level routing layout。

因此新增空间主要依赖：

[
\sum_i s_i
]

而不是：

[
N \times m
]

---

# 10. 与普通 IVF 的区别

普通 IVF 查询只使用：

[
d(q,\mu_i)
]

来决定访问哪些 bucket。

Segment-Routed IVF 使用两类信息：

1. query 到 cluster center 的距离，用于初始入口；
2. 当前候选向量的最近跨簇近邻 bucket，用于后续扩展。

所以访问序列从：

```text
nearest centroids only
```

变成：

```text
nearest centroids -> candidate-induced next clusters
```

---

# 11. 当前方案不包含的内容

为保持第一版简单，当前方案暂不引入：

1. 权重；
2. per-vector 多条 next 指针；
3. reverse segment；
4. learned router；
5. PQ/OPQ 压缩；
6. HNSW 子图；
7. 磁盘卸载；
8. 复杂 pruning 规则。

第一版只验证：

> 单条最近跨簇 next 指针 + segment layout + top-T candidate routing 是否能超过普通 IVF 的 bucket selection。

---

# 12. 推荐实验计划

## 12.1 结构实验

继续统计不同 (M) 下的：

```text
external found rate
external rank p50/p90/p95/p99
rho p50/p90/p95/p99
next_cluster_count p50/p90/p95/p99
Top-L next cluster coverage
```

建议跑：

```text
M = 16384, 32768, 65536, 131072
```

对于 SIFT1B 目标，可以额外估：

```text
M = 1M
```

---

## 12.2 Query bucket coverage 实验

对真实 query set，记真实最近邻所在 bucket：

[
g(q)=c(NN(q))
]

比较：

### 普通 IVF

[
g(q)\in TopNprobeCentroids(q)
]

### Segment-Routed IVF

[
g(q)\in VisitedBuckets(q;p,T,R)
]

画：

```text
true NN bucket coverage vs visited buckets
```

这是判断 routed selection 是否有效的第一关键图。

---

## 12.3 Recall vs scanned vectors

比较：

```text
IVF-Flat
Segment-Routed IVF
Random-expanded IVF
Centroid-neighbor-expanded IVF
```

画：

```text
Recall@1 / Recall@10 vs scanned vectors
```

如果 Segment-Routed IVF 在相同 scanned vectors 下召回更高，说明该路由机制有效。

---

## 12.4 top-T 消融

测试：

```text
T = 1, 2, 4, 8, 16, 32
R = 1, 2, 3
p = 1, 2, 4, 8
```

目标是回答：

> top-1 跳转是否足够？
> 如果不够，T=4/8/16 是否能显著提升？

---

# 13. 推荐第一版参数

基于当前实验，我建议第一版使用：

```text
Build:
    next(x) = nearest external neighbor cluster
    store Top-64 segments per bucket, or all segments if segment count <= 128

Search:
    p = 4
    T = 8 or 16
    R = 1 or 2
    scan whole bucket
```

对比普通 IVF：

```text
nprobe = 8, 16, 32, 64, 128
```

---

# 14. 可能失败的场景

这个算法可能在以下情况下收益有限：

1. query 分布和 base 分布差异很大；
2. 初始入口桶中找不到足够接近 query 的候选；
3. 当前 top-T 候选的 next clusters 与真实近邻桶相关性弱；
4. bucket 太小，segment 很碎，routing 信号过于离散；
5. bucket 太大，扫完整桶成本过高；
6. next cluster 存在 hub，导致大量 query 被路由到少数大桶。

其中第 2 和第 3 点需要通过 query bucket coverage 实验验证。

---

# 15. 当前审核结论

基于已有 SIFT10M 预实验，我会把这个方案判断为：

> **值得继续推进的轻量 IVF 路由方案。**

理由是：

1. 最近跨簇近邻非常常见；
2. 最近跨簇近邻距离非常接近真实最近邻；
3. 每桶 next cluster 数量稳定在几十级别；
4. 新增索引空间可控；
5. 该结构明显轻于点级图索引。

但同时需要注意：

> 该方案不应依赖单一 next cluster。
> 第一版更合理的是 top-T candidate routing，而不是 top-1 routing。

最终推荐版本可以概括为：

```text
Segment-Routed IVF =
    IVF-Flat
  + nearest-external-neighbor next_cluster per vector
  + per-bucket segment layout by next_cluster
  + query-time top-T candidate induced cluster expansion
```

它的核心优势是：

> 用极低空间成本，把数据库内部的跨簇近邻结构注入 IVF 查询流程，从而减少为了高召回所需的盲目 nprobe。
