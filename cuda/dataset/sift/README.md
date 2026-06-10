# SIFT Dataset Reader (CUDA Pinned Memory)

直接读取 SIFT bvecs/fvecs/ivecs 格式文件到 CUDA Pinned Memory，支持零拷贝数据传输。

## 特性

- **零拷贝**: 数据直接读取到 Pinned Memory，可直接用于 `cudaMemcpyAsync`
- **分块读取**: 大文件分块处理，避免内存压力
- **格式支持**: bvecs (uint8), fvecs (float32), ivecs (int32)
- **进度控制**: 支持限制读取向量数量

## API 使用示例

### 基本用法

```cpp
#include "sift_dataset.h"
using namespace insituann::dataset;

// 1. 加载 bvecs 文件到 pinned memory
float* h_data = nullptr;
auto info = SIFTDataset::load_bvecs_pinned(
    "/data/sift/bigann_base.bvecs",
    &h_data,
    1000000  // 最多读取 100 万向量，0 表示全部
);

printf("Loaded %zu vectors, dim=%d\n", info.n, info.dim);

// 2. 异步传输到 GPU
float* d_data;
cudaMalloc(&d_data, info.data_size);
cudaMemcpyAsync(d_data, h_data, info.data_size, cudaMemcpyHostToDevice, stream);

// 3. 使用完毕后释放
cudaFree(d_data);
SIFTDataset::free_pinned(h_data);
```

### 分块加载 (大文件)

```cpp
// 先获取文件信息
auto info = SIFTDataset::get_file_info("/data/sift/bigann_base.bvecs");

// 预分配 pinned memory
float* h_data;
cudaMallocHost(&h_data, info.data_size);

// 分多次读取
size_t offset = 0;
while (offset < info.n) {
    size_t n_read = SIFTDataset::load_bvecs_chunk(
        filepath,
        h_data + offset * info.dim,
        offset,
        100000  // 每次读 10 万
    );
    offset += n_read;
}
```

### 加载 ground truth (ivecs)

```cpp
int* h_gt = nullptr;
auto gt_info = SIFTDataset::load_ivecs_pinned(
    "/data/sift/gnd/idx_10M.ivecs",
    &h_gt
);
// h_gt 存储的是 query_id -> neighbor_ids
```

## 编译

### 独立编译

```bash
cd insituann/cuda/dataset/sift
mkdir build && cd build
cmake ..
make
./test_sift_dataset /data/sift/bigann_base.bvecs 100000
```

### 集成到主项目

在 `insituann/CMakeLists.txt` 中添加：

```cmake
add_subdirectory(cuda/dataset/sift)
target_link_libraries(your_target sift_dataset)
```

## 性能

- 读取速度: ~500-1000 MB/s (取决于磁盘)
- H2D 带宽: ~10-16 GB/s (PCIe 4.0 x16)
- CPU 占用: 低 (分块转换，避免大临时数组)

## 文件格式

- **bvecs**: 每个向量 = 4字节维度前缀 + dim字节 uint8 数据
- **fvecs**: 每个向量 = 4字节维度前缀 + dim*4字节 float32 数据
- **ivecs**: 每个向量 = 4字节维度前缀 + dim*4字节 int32 数据
