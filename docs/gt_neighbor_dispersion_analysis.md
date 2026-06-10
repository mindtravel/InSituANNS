# GT Top-k 邻居集中程度分析方案

## 核心问题

分析 query 的 ground-truth top-k 近邻在向量空间中的"集中程度"，避免"排名相近但离得很远"的情况。

这直接影响 IVF 索引的效率——如果邻居分散在不同区域，就需要更大的 n_probes 才能找到所有近邻。

---

## 统计量设计

### 1. 邻居间两两距离矩阵 (Pairwise Distance)

计算 top-k 中每对邻居之间的 L2 距离。

| 指标 | 说明 |
|------|------|
| `max_pairwise_dist` | 邻居之间的最远距离，反映整体分散程度 |
| `mean_pairwise_dist` | 平均距离 |
| `median_pairwise_dist` | 中位数距离，更鲁棒 |

**计算方法**：
```
for i in 0..k-1:
    for j in i+1..k-1:
        dist = L2(neighbor[i], neighbor[j])
```

---

### 2. 邻居分布半径 (Neighbor Radius)

反映邻居距离 query 的远近差异。

| 指标 | 说明 |
|------|------|
| `furthest_neighbor_dist` | 最远离 query 的 top-k 邻居距离 |
| `radius_ratio` | `furthest_dist / closest_dist`，反映距离差异 |
| `radius_spread` | `furthest_dist - closest_dist`，绝对差异 |

---

### 3. 邻居间距离的离散程度 (Dispersion)

| 指标 | 说明 |
|------|------|
| `pairwise_dist_std` | 两两距离的标准差 |
| `pairwise_dist_cv` | 变异系数 `std / mean`，标准化后的离散程度 |

**解释**：
- CV < 0.3：邻居高度集中
- CV 0.3-0.6：中等分散
- CV > 0.6：高度分散

---

### 4. 邻居质心偏离度 (Centroid Deviation)

| 指标 | 说明 |
|------|------|
| `neighbor_centroid_dist` | query 到邻居质心的距离 |
| `centroid_furthest_ratio` | `centroid_dist / furthest_neighbor_dist` |

**计算方法**：
```
centroid = mean(neighbors[0..k-1])
query_to_centroid = L2(query, centroid)
```

**解释**：
- 如果 query 远离邻居质心，说明邻居分布在 query 周围不均匀

---

### 5. 排名相邻但距离远的异常对 (Anomaly Pairs)

直接反映"排名相近但离得远"的问题。

| 指标 | 说明 |
|------|------|
| `anomaly_pair_count` | 排名相邻但距离 > threshold 的对数 |
| `anomaly_pair_ratio` | 异常对占总对数的比例 |

**计算方法**：
```
threshold = alpha * mean_pairwise_dist  # alpha 可取 1.5 或 2.0
for i in 0..k-2:
    if L2(neighbor[i], neighbor[i+1]) > threshold:
        anomaly_count++
```

---

## 输出格式

### 单 Query 详细数据 (CSV)

```csv
query_id,max_pw_dist,mean_pw_dist,median_pw_dist,pw_dist_std,pw_dist_cv,furthest_dist,closest_dist,radius_ratio,radius_spread,centroid_dist,centroid_furthest_ratio,anomaly_count,anomaly_ratio
0,1.234,0.567,0.543,0.123,0.217,2.345,1.123,2.088,1.222,0.876,0.374,2,0.222
...
```

### 全局统计 (CSV)

```csv
metric,mean,p50,p90,p95,p99,max
max_pairwise_dist,...
mean_pairwise_dist,...
radius_ratio,...
pw_dist_cv,...
anomaly_ratio,...
```

---

## 可视化方案

### 1. 邻居距离热力图
- 对每个 query 的 top-k 邻居，画出 k×k 的两两距离热力图
- 颜色越红表示距离越远

### 2. 散点图：质心距离 vs 最大两两距离
- X轴: `neighbor_centroid_dist`
- Y轴: `max_pairwise_dist`
- 观察两者相关性

### 3. 直方图分布
- `radius_ratio` 的分布直方图
- `pw_dist_cv` 的分布直方图
- `anomaly_ratio` 的分布直方图

### 4. 按排名变化的距离曲线
- X轴: top-k 中的位置 (1..k)
- Y轴: 该邻居到 query 的距离
- 每条线代表一个 query

---

## 预期洞察

1. **高 anomaly_ratio 的 query**：需要更大 n_probes，因为近邻分散
2. **高 radius_ratio 的 query**：近邻距离 query 差异大，可能需要自适应 n_probes
3. **高 centroid_dist 的 query**：query 不在邻居中心，可能是异常点或边界情况

---

## 实现建议

1. **多线程并行**：每个 query 独立计算，适合并行
2. **增量计算**：支持 streaming 处理大量 queries
3. **内存优化**：对于 k=10，每个 query 只需存储 10 个向量

---

## 与 IVF 索引的关联

| 指标 | IVF 含义 |
|------|----------|
| `max_pairwise_dist` 大 | 邻居分散在不同聚类，需要大 n_probes |
| `radius_ratio` 大 | 近邻距离差异大，可能需要自适应搜索半径 |
| `anomaly_ratio` 高 | 存在"排名相近但离得远"的邻居对，粗筛可能漏掉 |
| `centroid_dist` 大 | query 远离近邻中心，可能需要扩展搜索区域 |
