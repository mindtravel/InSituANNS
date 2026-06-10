# 文档维护规则

本文用于减少 human-AI 协作中的文档漂移。原则是：文档不追求覆盖所有临时想法，但当前入口必须准确、可执行，并能指出哪些内容是历史笔记。

## 可信级别

| 级别 | 文档 | 维护要求 |
|------|------|----------|
| 当前入口 | `README.md`、`docs/00-ai-entry.md`、`docs/README.md` | 每次改依赖、目录、实验入口或主路径时同步更新 |
| 当前主题文档 | `docs/01-*` 到 `docs/08-*`、`bishe/README.md`、`tests/README.md` | 对应模块变化时更新 |
| 历史/研究笔记 | `docs/架构设计与目录结构方案.md`、`docs/Nsight使用说明.md`、`docs/trying/`、`bishe/03_assets/legacy_notes/` | 可保留旧名和旧方案，但必须在索引中标明不是当前事实 |

## 变化时更新哪里

| 变化类型 | 必须检查的文档 |
|----------|----------------|
| CUDA、RAPIDS/cuVS、conda、编译器变化 | `README.md`、`docs/00-ai-entry.md`、`docs/03-quickstart.md`、`scripts/env/*.sh`、`cmake/modules/rapids_deps.cmake` |
| 搜索流水线、CPU fine preset、线程数 resolver | `docs/02-architecture.md`、`docs/05-performance.md`、`docs/08-cpu-fine.md`、`docs/07-unit-tests.md` |
| 数据格式、ground truth、数据集路径 | `docs/06-datasets.md`、`docs/07-unit-tests.md`、相关实验 README/plan |
| 测试流程、测试用例、课程作业结果 | `tests/README.md`、`docs/07-unit-tests.md`、`software_testing/` |
| 毕设实验 CSV schema、图表、baseline | `bishe/README.md`、`bishe/01_experiments/plan.md`、对应 `plot_*.py` 和 `run_*.sh` |
| 探索实验入口、输出策略、新 idea 原型 | `experiments/README.md`、对应 `experiments/<NN_name>/README.md` |
| 结果保留策略、ignore 规则 | `.gitignore`、`README.md`、`docs/00-ai-entry.md`、`bishe/README.md` |
| 项目改名、目录迁移 | `README.md`、`docs/00-ai-entry.md`、`docs/README.md`，再全文搜索旧路径/旧名 |

## 当前固定约束

- Conda 环境：`insituann`。
- CUDA Toolkit：`/usr/local/cuda-12.6`，只接受 12.6.x。
- HDF5：当前主路径不使用、不记录为依赖。
- 线程数：`INSITUANN_CPU_FINE_THREADS` > `OMP_NUM_THREADS` > 物理核数。
- 实验结果：`raw_results/` 是本地中间产物，`processed/` 和 `figures/` 是论文面向产物。

## 检查清单

文档改动后至少运行：

```bash
rg -n "ivftensor|IVFTensor|ivf_tensor|HDF5|hdf5|CUDA 11|11\\.0\\+|GPU 精筛|GPU_FP32_FINE_SEARCH|PyInSituANN|pybind" README.md docs bishe tests
```

允许命中的情况：

- 文件明确被归类为历史/研究笔记。
- `ann-benchmarks 风格的 recall` 这类评价口径描述，不代表当前运行入口依赖 ann-benchmarks。

## 当前保留的旧材料

Python binding / PyInSituANN 支持已从当前代码中移除；历史/研究笔记中若仍出现 `python/` 或 `ivf_tensor_bindings.cpp`，只能作为旧方案背景，不代表当前能力。

- `docs/Nsight使用说明.md`：保留，后续仍可能参考 Nsight 工作流。
- `docs/todolist.md`：保留，多卡相关内容是待办，不是当前实现。
- `bishe/03_assets/legacy_notes/software_testing_project.md`：保留，后续可能继续做软件测试作业。
