# IVFFlat 标量过滤实验规划

本文只服务一个近期目标：**给 IVFFlat 路径加上简单标量过滤，并完成一组对比实验。**

这里先不讨论 IVFPQ、Residual PQ GPU，也不做通用数据库抽象。

## 一、当前范围

只看当前最容易接入的一条主路径：

```text
GPU coarse -> CPU top_nprobe -> CPU fine
```

也就是 IVFFlat 现有主线。
标量过滤就插在 `CPU top_nprobe` 和 `CPU fine` 之间。

## 二、实验目标

只比较两种方案：

### 1. Baseline：双库独立的朴素方案

一个向量库，一个标量库，查询时这样做：

```text
向量检索 -> 标量过滤 -> 结果不够 -> 扩大检索范围 -> 再过滤 -> ...
```

也就是先拿候选，再去过滤，不够就继续扩大 `topk'` 或 `nprobe`。

### 2. Ours：InSituANN 方案

流程改成：

```text
GPU coarse -> CPU 根据 scalar metadata 过滤 probe / cluster -> CPU fine
```

也就是在 fine 之前先裁掉明显不可能命中的部分，减少后续扫描。

## 三、这次只做什么功能

只做最小可用版本：

1. 标量数据常驻 CPU
2. 先只支持一列标量
3. 先只支持简单过滤条件
   - 等值，或
   - 范围
4. 先只支持 IVFFlat
5. 先只做 cluster-level 过滤

这里故意不做 block-level，也不做 bitmap。
因为当前目标只是把实验做出来，先验证“coarse 后过滤”有没有明显收益。

## 四、最小实现方案

### 4.1 需要的数据

对每个 base vector，额外有一列标量值：

```text
scalar_value[base_id]
```

同时，为每个 cluster 预计算一个轻量摘要：

```text
cluster_min[cluster_id]
cluster_max[cluster_id]
```

如果做等值过滤，也可以补一个：

```text
cluster_may_contain_value[cluster_id]
```

但第一版甚至可以只用 `min/max`。

### 4.2 查询时怎么用

coarse 拿到 `top_nprobe` 后，CPU 逐个检查这些 cluster：

- 如果该 cluster 不可能命中过滤条件，就跳过
- 否则保留，交给原有 CPU fine

因此第一版不改 fine kernel，只改 fine 之前的 cluster 列表。

## 五、为什么先做 cluster-level

因为这版最简单，而且和当前 IVFFlat 路径最贴合：

1. 不用改 GPU kernel
2. 不用改数据布局
3. 不用引入复杂 metadata
4. 不用改 fine 核心实现
5. 能快速完成实验闭环

缺点也明确：

- cluster 内部仍然会扫到很多最终会被过滤掉的向量

但这不影响第一阶段实验。
如果 cluster-level 已经有收益，再决定要不要做 block-level。

## 六、实验设置

这次实验只需要回答一个问题：

> 和“先检索候选，再去外部标量库过滤，不够就继续扩范围”的朴素方案相比，IVFFlat 上的 coarse 后 cluster-level 过滤是否更快、更稳定。

### 6.1 对比对象

只保留两个：

1. `baseline_naive`
2. `ivfflat_scalar_filtered`

### 6.2 指标

只看下面几个：

1. end-to-end latency
2. CPU fine 扫描量
3. baseline 扩范围轮数
4. filtered topk 正确性

### 6.3 自变量

只扫必要维度：

1. 过滤选择性
   - 1%
   - 5%
   - 10%
   - 20%
   - 50%
2. `nprobe`
3. 一种数据集
   - 先用 SIFT

batch size、更多数据集、更多谓词类型都先不加。

## 七、实现顺序

按最小路径做：

1. 给 base vectors 生成一列 scalar 值
2. 离线生成每个 cluster 的 `min/max`
3. 在 IVFFlat 查询路径里，加一个 cluster 过滤步骤
4. 做朴素 baseline
5. 跑实验并画图

## 八、预期结果

预期这版实验能证明：

1. 朴素双库方案在低选择性过滤下会反复扩大范围，浪费很多候选生成和扫描
2. 即使只做 cluster-level 过滤，只要过滤有一定结构性，IVFFlat 也能减少一部分无效 fine 扫描
3. 这已经足够说明“过滤应该接入 coarse-to-fine 主链路”，而不是完全挂在系统外部

## 九、后续再说的事

这版先不做：

- IVFPQ 标量过滤
- Residual PQ GPU 标量过滤
- block-level 过滤
- bitmap / posting list
- 多列 AND
- 动态插入删除联动

如果这版实验结果成立，再继续往下做。
