# generate_groundtruth

生成 SIFT/DEEP/TEXT 子集的精确 L2 ground truth。

## Build

该工具已经纳入主 CMake 工程，和单测使用同一套编译环境与依赖发现逻辑。

```bash
cmake --build build --target generate_groundtruth -j
```

## Usage

`k_gt` 固定为 10。用法：

```bash
./build/generate_groundtruth sift 100M 10000
./build/generate_groundtruth deep 100M 10000
./build/generate_groundtruth text 100M 10000
```

输出路径：

```text
SIFT: /data/raw_dataset/sift1b/gnd/idx_<size>.ivecs, dis_<size>.fvecs
DEEP: /data/raw_dataset/deep1b/gnd/idx_<size>.ibin, dis_<size>.fbin
TEXT: /data/raw_dataset/text1b/gnd/idx_<size>.ibin, dis_<size>.fbin
```

## Design

这个工具只负责 ground truth 生成的编排，不重新定义数据集协议。

- 数据集名称、大小、维度、默认路径和文件格式由 `cuda/dataset/common/dataset_spec.h` 与 `cuda/dataset/common/dataset_defaults.h` 统一提供。
- 纯 CPU 文件读写由 `cuda/dataset/common/vector_file_io.h` 提供，避免工具目录维护第二套 `fbin/bvecs/ibin/ivecs` 读写实现。
- `tools/generate_groundtruth/main.cpp` 只做 CLI 解析、加载数据、调用 exact L2 top-k、保存结果。
- `tools/generate_groundtruth/groundtruth.*` 只保存离线 exact L2 计算逻辑，不放进 `cuda/utils`，因为它不是 CUDA runtime 工具，也不是搜索路径的公共依赖。

IVF-Flat 单测没有继续强行合并到一个通用实现。SIFT 使用 `bvecs` 和 uint8 query，DEEP/TEXT 使用 `fbin`，各自加载行为不同；单测保留数据集专属入口，更利于实验日志、CSV 命名和问题排查。公共部分收敛到 dataset 协议和默认元数据，行为差异留在单测中显式表达。
