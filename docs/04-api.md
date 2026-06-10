# API 参考

## C++ API

### ClusterDataset

数据集管理类，封装了 IVF 索引所需的所有数据。

```cpp
struct ClusterDataset {
    // 聚类后的数据
    float* reordered_data;          // [n, dim] 重排后的向量
    int*   reordered_indices;       // [n] 原始索引映射
    float* centroids;               // [k, dim] 聚类中心
    ClusterInfo cluster_info;       // 聚类信息

    // 查询数据
    float* query_data;              // [n_query, dim]
    int*   ground_truth;            // [n_query, gt_k]
    size_t n_query;
    int    gt_k;

    // 元信息
    int n_total_vectors;
    int vector_dim;
};
```

#### 方法

**load_sift_query_gt** - 加载 SIFT 查询和 ground truth
```cpp
bool load_sift_query_gt(
    const std::string& size,        // "1M", "10M", "100M", "1B"
    const std::string& data_root,   // 数据根目录
    size_t max_query = 0            // 最大查询数，0=全部
);
```

**load_sift_base** - 加载 SIFT base 数据
```cpp
float* load_sift_base(
    const std::string& size,
    const std::string& data_root,
    size_t max_base = 0             // 最大向量数
);
// 返回: pinned memory 指针，需手动释放
```

**init_with_kmeans** - K-Means 聚类
```cpp
void init_with_kmeans(
    int n_vectors,
    int dim,
    int n_clusters,
    float* h_objective,             // 输出: 目标函数值
    float* h_data,                  // 输入数据 [n, dim]
    int kmeans_iters = 20,
    bool use_minibatch = false,
    DistanceType distance_mode = COSINE_DISTANCE,
    unsigned int seed = 1234,
    int batch_size = (1 << 20),
    int device_id = 0,
    bool use_interleaved = false,
    bool fp16_fine = false,
    BufferOwner input_owner = BufferOwner::Borrowed,
    float train_sample_ratio = 1.0f,
    int train_max_samples = 0
);
```

**release** - 释放所有内存
```cpp
void release();
```

### ivf_search

核心搜索函数。

```cpp
void ivfflat_search(
    const float* h_queries,
    const int* h_cluster_sizes,
    const float* h_cluster_vectors,
    const float* h_cluster_centers,
    const idx_t* h_reordered_indices,
    int n_query,
    int n_dim,
    int n_total_cluster,
    int n_total_vectors,
    int n_probes,
    int k,
    int distance_mode,
    int query_batch_size,
    bool fp16_coarse,
    idx_t* h_topk_index_out,
    float* h_topk_dist_out,
    int* h_coarse_cluster_ids_out,
    const __half* h_cluster_vectors_fp16 = nullptr,
    const char* dataset_name = "DEFAULT",
    const float* h_cluster_norm_in = nullptr,
    const uint8_t* h_queries_u8 = nullptr,
    const uint8_t* h_cluster_vectors_u8 = nullptr,
    int benchmark_mode = IVF_SEARCH_BENCHMARK_FULL,
    IVFSearchBenchmarkResult* benchmark_result = nullptr,
    const char* cpu_fine_combo_name = nullptr,
    const float* h_cluster_vectors_aosoa = nullptr,
    const long long* h_cluster_offsets_aosoa = nullptr,
    int h_cluster_aosoa_tile = 16
);
```

`benchmark_result` 为可选输出。启用时，搜索 pipeline 会返回结构化 benchmark 结果，包括总耗时、平均 batch 延迟、每个 batch 的耗时、`Recall@1/5/10`、搜索阶段耗时和 CPU fine 诊断字段。

#### Benchmark 模式

```cpp
enum IVFSearchBenchmarkMode {
    IVF_SEARCH_BENCHMARK_FULL = 0,
    IVF_SEARCH_BENCHMARK_TIME_ONLY = 1,
    IVF_SEARCH_BENCHMARK_DISABLED = 2
};
```

`IVF_SEARCH_BENCHMARK_FULL` 会记录时间并计算 threshold recall；`IVF_SEARCH_BENCHMARK_TIME_ONLY` 只记录时间；`IVF_SEARCH_BENCHMARK_DISABLED` 禁用 benchmark。实验 CSV 由单测根据自己的 schema 写出，`SearchBenchmark` 只提供通用 CSV 写入工具，不维护具体实验列名。

#### 距离类型

```cpp
enum DistanceType {
    L2_DISTANCE = 0,
    COSINE_DISTANCE = 1
};
```

## 错误处理

### C++
```cpp
try {
    dataset.init_with_kmeans(...);
} catch (const std::runtime_error& e) {
    std::cerr << "Error: " << e.what() << std::endl;
}
```

