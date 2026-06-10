# 数据集格式

## 支持格式

当前主路径使用二进制向量文件和 ground truth 文件，不再维护 HDF5 数据格式。

### 1. bvecs (SIFT)

二进制向量格式，每个向量前有 4 字节维度前缀。

```
文件结构:
[dim: int32] [data: uint8 × dim]
[dim: int32] [data: uint8 × dim]
...
```

**加载:**
```cpp
float* data;
auto info = SIFTDataset::load_bvecs_pinned(
    "bigann_base.bvecs",
    &data,
    max_vectors  // 0 = 全部
);
// info.n = 向量数
// info.dim = 维度
```

### 2. fvecs

浮点向量格式，与 bvecs 类似但数据为 float32。

```
文件结构:
[dim: int32] [data: float32 × dim]
[dim: int32] [data: float32 × dim]
...
```

**加载:**
```cpp
float* data;
auto info = SIFTDataset::load_fvecs_pinned(
    "data.fvecs",
    &data,
    max_vectors
);
```

### 3. ivecs

整数向量格式，用于 ground truth。

```

### 4. fbin / ibin

DEEP/TEXT 等数据集常用 `fbin` 保存 float32 向量，`ibin` 保存整数 ground truth。文件头通常包含向量数和维度，随后是连续数据。具体读取逻辑以 `cuda/dataset/` 下对应 loader 为准。
文件结构:
[k: int32] [data: int32 × k]
[k: int32] [data: int32 × k]
...
```

**加载:**
```cpp
int* data;
auto info = SIFTDataset::load_ivecs_pinned(
    "ground_truth.ivecs",
    &data
);
// info.dim = k ( neighbors per query )
```

## 数据集

### SIFT

| 名称 | 向量数 | 维度 | 大小 | Query | GT |
|------|--------|------|------|-------|-----|
| SIFT1M | 1M | 128 | 512MB | 10K | 1M |
| SIFT10M | 10M | 128 | 5GB | 10K | 10M |
| SIFT100M | 100M | 128 | 51GB | 10K | 100M |
| SIFT1B | 1B | 128 | 512GB | 10K | 1B |

### 文件位置

```
/data/sift1b/
├── bigann_base.bvecs      # base 向量
├── bigann_query.bvecs     # query 向量
└── gnd/
    ├── idx_1M.ivecs       # 1M ground truth
    ├── idx_10M.ivecs      # 10M ground truth
    ├── idx_100M.ivecs     # 100M ground truth
    └── idx_1B.ivecs       # 1B ground truth
```

### 简化加载

```cpp
ClusterDataset dataset;

// 加载 query 和 ground truth
dataset.load_sift_query_gt("100M", "/data/sift1b");

// 加载 base 数据
float* base = dataset.load_sift_base("100M", "/data/sift1b");

// 使用...

// 释放
SIFTDataset::free_pinned(base);
dataset.release();
```

### DEEP / TEXT

DEEP100M 和 TEXT100M 当前用于 100M E2E 对比，默认走 FP32 row-major CPU fine preset：

```text
fp32_avx_cluster_dynamic_numa
```

路径和文件名由单测中的 dataset spec/helper 维护，避免在多个脚本里重复手写。

## 自定义数据集

### 自定义加载入口

Python binding 已移除。自定义数据集应在 C++ 侧加载为连续 host/pinned memory，再传入 `ClusterDataset::init_with_kmeans` 或对应实验目标。

### 从文件流加载
```cpp
// 自定义加载函数
float* load_custom_data(const std::string& path, int* n, int* dim) {
    FILE* f = fopen(path.c_str(), "rb");
    fread(dim, sizeof(int), 1, f);
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    *n = size / (4 + *dim * sizeof(float));

    float* data;
    cudaMallocHost(&data, (*n) * (*dim) * sizeof(float));

    fseek(f, 0, SEEK_SET);
    for (int i = 0; i < *n; i++) {
        int d; fread(&d, sizeof(int), 1, f);
        fread(data + i * (*dim), sizeof(float), *dim, f);
    }
    fclose(f);
    return data;
}
```

## 数据集工具

### 转换工具
```python
# bvecs 转 fvecs
import numpy as np
import struct

def bvecs_to_fvecs(input_path, output_path):
    with open(input_path, 'rb') as f_in, open(output_path, 'wb') as f_out:
        while True:
            dim_bytes = f_in.read(4)
            if not dim_bytes:
                break
            dim = struct.unpack('i', dim_bytes)[0]
            data = np.frombuffer(f_in.read(dim), dtype=np.uint8)
            # 转 float32
            f_out.write(struct.pack('i', dim))
            f_out.write(data.astype(np.float32).tobytes())
```

### 生成测试数据
```cpp
// 生成随机测试数据
float* generate_random_data(int n, int dim, unsigned seed) {
    float* data;
    cudaMallocHost(&data, n * dim * sizeof(float));
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int i = 0; i < n * dim; i++) {
        data[i] = dist(rng);
    }
    return data;
}
```
