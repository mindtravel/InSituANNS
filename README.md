# InSituANN

InSituANN 是一个面向大规模向量检索的 IVF-Flat 近似最近邻系统。当前主路径是 **GPU coarse search + CPU fine search**：GPU 负责聚类中心搜索和 probe 选择，CPU Stage3 在 host 侧对候选向量做精排。项目代码、毕业设计实验和探索性实验目前放在同一个仓库中，但稳定性级别不同。

## 先读这里

- AI/协作者入口：[docs/00-ai-entry.md](docs/00-ai-entry.md)
- 文档索引：[docs/README.md](docs/README.md)
- 快速开始：[docs/03-quickstart.md](docs/03-quickstart.md)
- CPU fine 主路径：[docs/08-cpu-fine.md](docs/08-cpu-fine.md)
- 文档维护规则：[docs/09-maintenance.md](docs/09-maintenance.md)

## 仓库重要目录

```text
InSituANN/
  cuda/          # 核心 CUDA/C++ 实现：dataset、clustering、IVF search、CPU fine
  cpu/           # CPU 辅助实现
  cmake/         # 构建模块与 RAPIDS/cuVS 依赖接入
  tests/    # C++/CUDA 单测与端到端实验目标
  docs/          # 当前文档、历史设计笔记和维护规则
  scripts/       # 系统依赖和环境脚本
```

## 当前硬约束

- Conda 环境名：`insituann`。
- CUDA 固定使用 `/usr/local/cuda-12.6`，CMake 会拒绝非 12.6.x 的 nvcc/toolkit。
- RAPIDS/cuVS 依赖来自 conda 环境，系统 CUDA 只负责 12.6 toolkit。
- HDF5 已从当前主路径移除，不再维护 HDF5 包、加载方法或实验脚本。
- `ivftensor` 兼容已移除；文档和脚本中的当前名称应使用 `InSituANN` / `insituann`。
- CPU fine 线程数统一由 resolver 决定：`INSITUANN_CPU_FINE_THREADS` > `OMP_NUM_THREADS` > 物理核数。

当前实验机器：双路 Intel Xeon Gold 6133，40 物理核 / 80 线程，2 个 NUMA 节点，约 502 GiB 内存；GPU 为 NVIDIA RTX A6000 48 GiB。系统可用 CUDA Driver 支持不等于项目构建 toolkit，项目构建仍固定 CUDA 12.6。

## 快速构建

```bash
cd /workspace/lzx/InSituANN
source scripts/env/activate_insituann_conda.sh
source scripts/env/configure_insituann_build.sh
configure_insituann_build "$PWD" "$PWD/build"
cmake --build build --target test_ivfflat_search -j 4
```

首次没有 conda 环境时，先运行：

```bash
bash scripts/env/install_deps.sh
bash scripts/env/setup_conda_env.sh
```

## IVFFlat 入口

```bash
./build/tests/benchmark/ivfflat_search/test_ivfflat_search
```

100M compare 脚本：

```bash
./tests/results/run_100m_ivfflat_compare.sh sift
```
