# 快速开始

本页只记录当前可执行入口。旧 `ivftensor` 环境、HDF5 路径和 ann-benchmarks 运行入口不再作为当前主路径维护。

## 环境准备

```bash
cd /home/diy/lzx/InSituANN
bash scripts/env/install_deps.sh
bash scripts/env/setup_conda_env.sh
source scripts/env/activate_insituann_conda.sh
```

约束：

- Conda 环境名为 `insituann`。
- CUDA Toolkit 固定 `/usr/local/cuda-12.6`。
- `activate_insituann_conda.sh` 会设置 `INSITUANN_CUDA_ROOT`、`CUDACXX`、`PATH` 和 `LD_LIBRARY_PATH`。

## 配置和编译

推荐使用统一配置 helper，它会在 CMake cache 中 CUDA 编译器或 toolkit 不匹配时重建 build 目录。

```bash
source scripts/env/configure_insituann_build.sh
configure_insituann_build "$PWD" "$PWD/build"
cmake --build build --target test_ivfflat_search_sift test_ivfflat_search_deep test_ivfflat_search_text -j 4
```

等价的手动配置：

```bash
cmake -S . -B build \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-10 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-10 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-10 \
  -DINSITUANN_CUDA_ROOT=/usr/local/cuda-12.6 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc \
  -DCUDAToolkit_ROOT=/usr/local/cuda-12.6 \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build -j 4
```

## 运行 IVF-Flat E2E

```bash
./bishe/01_experiments/scripts/run_insituann_e2e.sh
```

只跑某个数据集：

```bash
./bishe/01_experiments/scripts/run_insituann_e2e.sh sift
./bishe/01_experiments/scripts/run_insituann_e2e.sh deep
./bishe/01_experiments/scripts/run_insituann_e2e.sh text
```

生成 100M E2E 论文图：

```bash
python bishe/01_experiments/scripts/plot_insituann_100m_e2e.py
```

结果约定：

- 原始 CSV 和日志：`bishe/01_experiments/raw_results/`，本地中间产物，默认忽略。
- 清洗 CSV：`bishe/01_experiments/processed/`。
- 论文图：`bishe/01_experiments/figures/`。

## 单测目标

```bash
cmake --build build --target test_ivfflat_search_sift -j 4
cmake --build build --target test_ivfflat_search_deep -j 4
cmake --build build --target test_ivfflat_search_text -j 4
cmake --build build --target test_ivf_sift_ablation -j 4
```

运行：

```bash
./build/tests/benchmark/ivfflat_search/test_ivfflat_search_sift
./build/tests/benchmark/ivfflat_search/test_ivfflat_search_deep
./build/tests/benchmark/ivfflat_search/test_ivfflat_search_text
```

当前 E2E 扫描 `batch_size = 8, 256, 1024` 和各数据集 nprobe 矩阵。`gpu_ms` 来自 pipeline 内部 `SearchBenchmark::avg_batch_time_ms`，`recall` 为 threshold `Recall@10`。更多说明见 [07-单测与 Benchmark](07-unit-tests.md)。

## CPU Fine 参数

默认 preset：

| 数据集 | 默认 combo |
|--------|------------|
| SIFT | `u8_cluster_dynamic_numa` |
| DEEP | `fp32_avx_cluster_dynamic_numa` |
| TEXT | `fp32_avx_cluster_dynamic_numa` |

线程数 resolver：

```text
INSITUANN_CPU_FINE_THREADS > OMP_NUM_THREADS > physical core count
```

例如强制 40 线程：

```bash
INSITUANN_CPU_FINE_THREADS=40 ./bishe/01_experiments/scripts/run_insituann_e2e.sh sift
```

## 常见问题

**CMake 找到 11.x CUDA**

删除旧 cache 或使用 `configure_insituann_build`。项目要求 nvcc 和 CUDAToolkit 都是 12.6.x。

**链接到错误 OpenSSL**

先激活 `insituann`，再重新配置 build。RAPIDS/cuVS、OpenSSL、libstdc++ 都应从同一个 conda prefix 进入 CMake。

**运行结果和历史 CSV 不一致**

先检查是否使用 NUMA preset，以及 `INSITUANN_CPU_FINE_THREADS` / `OMP_NUM_THREADS` 是否一致。2026-05-13 附近的部分结果使用 NUMA 默认路径，新实验如果改了线程数或绑核策略，需要在实验日志中注明。
