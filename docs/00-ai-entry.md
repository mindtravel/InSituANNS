# AI Entry

本文是给 AI/新协作者的最短可信上下文。开始修改代码或文档前，先读本页，再根据任务进入对应模块。

## 项目定位

InSituANN 是大规模 IVF-Flat ANN 检索系统。当前稳定主路径是 **GPU coarse search + CPU fine search**，不是纯 GPU 精筛系统。GPU 负责 query preprocessing、coarse search 和 probe metadata；CPU Stage3 根据 preset combo 对候选向量做 exact fine search 与 Top-K 维护。

旧名 `ivftensor` / `IVF-Tensor` 只允许出现在明确标注为历史笔记的材料中。当前代码、脚本、文档和实验产物都应使用 `InSituANN` / `insituann`。

## 目录地图

| 路径 | 当前含义 |
|------|----------|
| `cuda/` | 核心 CUDA/C++ 代码，包含 dataset、clustering、search、CPU fine |
| `cpu/` | CPU 辅助代码 |
| `cmake/` | 构建模块、RAPIDS/cuVS 依赖、CUDA 12.6 检查 |
| `tests/` | C++/CUDA 单测和 IVF-Flat E2E 目标 |
| `docs/` | 当前文档与历史设计笔记；先看 `docs/README.md` 判断可信级别 |
| `bishe/` | 毕业设计/论文实验、图表和论文材料 |
| `experiments/` | 探索性 idea 和原型验证，不默认代表稳定实现 |
| `scripts/` | 系统依赖和环境初始化 |

## 构建与依赖事实

- Conda 环境名固定为 `insituann`，旧环境 `ivftensor` 不再兼容。
- CUDA Toolkit 固定为 `/usr/local/cuda-12.6`；CMake 要求 nvcc/toolkit 都是 12.6.x。
- RAPIDS/cuVS 由 conda 环境提供，CMake 入口在 `cmake/modules/rapids_deps.cmake`。
- 当前不再涉及 HDF5 包、HDF5 数据格式或 HDF5 加载方法。
- 推荐构建入口：

```bash
source scripts/env/activate_insituann_conda.sh
source scripts/env/configure_insituann_build.sh
configure_insituann_build "$PWD" "$PWD/build"
cmake --build build --target test_ivfflat_search_sift test_ivfflat_search_deep test_ivfflat_search_text -j 4
```

## CPU Fine 约定

- 线程数由 `insituann::resolve_cpu_fine_thread_count()` 统一解析。
- 优先级：`INSITUANN_CPU_FINE_THREADS` > `OMP_NUM_THREADS` > 物理核数。
- 默认 combo：
  - SIFT：`u8_cluster_dynamic_numa`
  - DEEP/TEXT：`fp32_avx_cluster_dynamic_numa`
- 详细 combo 表和 Stage3 派发见 [08-cpu-fine.md](08-cpu-fine.md)。

## 实验产物规则

`bishe/01_experiments/` 中的结果分两类：

| 类型 | 路径 | Git 策略 |
|------|------|----------|
| 中间结果、原始日志、临时 CSV | `raw_results/`、`end_to_end/`、`*.log`、`*.npz` | 忽略，不作为论文稳定输入 |
| 清洗后的数据和论文图 | `processed/`、`figures/` | 可追踪，图表脚本应能复现 |

端到端图表当前由 `bishe/01_experiments/scripts/plot_insituann_100m_e2e.py` 生成；消融、nlist sensitivity、线程实验分别有独立 plot/run 脚本。

## 不要默认假设

- 不要把 `experiments/` 当作当前稳定接口。
- `experiments/` 中的 `bin/`、`outputs/`、`results/`、`plots/` 是本地生成物，默认不提交；探索结论进入论文前应迁移到 `bishe/` 的 processed/figures 或正式报告。
- 不要把历史文档中的 `IVF-Tensor`、`ann-benchmarks` 或多卡计划当作已完成事实。
- 不要恢复 HDF5 或旧 conda 环境兼容。
- 不要把 GPU driver 显示的最高 CUDA 版本当作项目 toolkit 版本；项目固定 CUDA 12.6。
- 不要移动目录结构；当前阶段只整理文档和入口，目录迁移留到下一步。
