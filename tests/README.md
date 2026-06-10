# InSituANN Tests

本目录承载 InSituANN 的实际测试实现。课程作业相关的测试设计、测试计划和结果记录放在 `software_testing/`；如果需要新增测试代码，应合并到本目录对应模块，而不是在课程目录另起测试框架。

## 测试分层

每个 CTest 至少要有一个层级标签，外加若干模块标签。

| 层级标签 | 目标 | 典型入口 |
|----------|------|----------|
| `smoke` | 快速验证环境、CMake、CUDA/RAPIDS 和关键轻量 target | `./tests/run_smoke.sh` |
| `unit` | 验证模块级逻辑和边界条件 | `tests/unit/` |
| `integration` | 验证 dataset、KMeans/cache、IVF pipeline、CPU fine 协作；IVF-Flat 使用可放大的合成数据链路测试 | `tests/integration/` |
| `benchmark` | 输出延迟、recall、阶段耗时、CSV | `./tests/run_benchmark.sh`、`tests/results/run_*_ivfflat_compare.sh`、`./tests/run_experiment.sh` |
| `experiment` | 明确不进入通过组的实验型 benchmark | ablation、nlist、thread、PQ sweep |

常用模块标签包括：`cuda`、`rapids`、`dataset`、`ivfflat`、`clustering`、`cpu_fine`、`quantization`、`topk`、`gemv`、`stats`、`math`、`100m`、`e2e`。

特殊 benchmark 标签：

| 标签 | 含义 |
|------|------|
| `benchmark_pass` | 当前论文/毕设主线中“跑通即通过”的 100M SIFT/DEEP/TEXT E2E 组 |
| `benchmark_experiment` | ablation、nlist sensitivity、thread/NUMA、PQ 等专项 benchmark；CTest 只负责索引，默认禁用 |
| `unit_perf` | 单元级性能负载，用于模块局部性能 sanity check，默认禁用 |

Regression 不单独作为 CTest 层级；固定参数复跑和历史结果比较记录在 `software_testing/results/`。

IVF-Flat 的职责边界：`tests/integration/ivfflat_search/test_ivfflat_synthetic_pipeline.cu` 只保留一个合成数据端到端链路测试，规模后续可在这个文件里参数化放大；`tests/benchmark/ivfflat_search/test_ivfflat_search.cu` 和 `tests/results/run_*_ivfflat_compare.sh` 负责真实数据集 benchmark、CSV 和图。

## 环境要求

- Conda 环境：`insituann`
- CUDA Toolkit：12.6.x，默认 `/usr/local/cuda-12.6`
- CMake：3.18+
- 编译器：GCC/G++ 10
- GPU：支持 CUDA 12.6

推荐先加载统一环境：

```bash
cd /home/diy/lzx/InSituANN
source scripts/env/activate_insituann_conda.sh
source scripts/env/configure_insituann_build.sh
configure_insituann_build "$PWD" "$PWD/build"
```

默认不向 build-tree 可执行文件写入 RPATH，运行库路径由上述环境脚本设置。确实需要嵌入 CUDA/Conda RPATH 时，可在配置阶段加 `-DINSITUANN_ENABLE_BUILD_RPATH=ON`。

## 推荐命令

### Smoke

```bash
./tests/run_smoke.sh
```

Smoke 只覆盖轻量目标，用于快速确认 CUDA、RAPIDS 头文件/stream 和关键配置解析没有被破坏。它不依赖 100M 数据，不跑大矩阵，也不输出性能结论。

当前 smoke 组：

| CTest | 覆盖点 |
|-------|--------|
| `print_cuda_test` | CUDA runtime、显存分配/拷贝 |
| `test_smoke_config` | thread resolver、CPU fine combo、dataset spec 命名 |
| `test_raft_include` | RAFT/cuVS 头文件和链接环境 |
| `test_raft_stream` | RAFT stream API 与 CUDA stream |

只查看当前 smoke 组：

```bash
./tests/run_smoke.sh --list
```

只构建不运行：

```bash
./tests/run_smoke.sh --build-only
```

底层等价运行：

```bash
ctest --test-dir build -L smoke --output-on-failure --timeout 120
```

### Unit

单元测试按模块放在 `tests/unit/`。量化模块的正确性测试默认只跑小样本：

```bash
cmake --build build --target test_linear_fp16 test_pq_quantizer -j 4
ctest --test-dir build -L unit --output-on-failure
```

`linear_fp16_perf_test` 和 `pq_quantizer_perf_test` 带有 `unit_perf` 标签并默认禁用，用于需要时给量化模块加局部性能负载：

```bash
./build/tests/unit/quantization/linear_fp16/test_linear_fp16 --perf
./build/tests/unit/quantization/pq_quantizer/test_pq_quantizer --perf
```

注意：`test_ivfflat_search` 是 IVF-Flat benchmark 的 CMake target 名和输出二进制名；运行时传入数据集参数，例如 `./build/tests/benchmark/ivfflat_search/test_ivfflat_search text 100M`。

`ctest -N` 在可执行文件尚未构建时可能打印 `Could not find executable`，并列出 `Release/`、`Debug/`、`RelWithDebInfo/` 等候选路径。这是 CTest 的通用查找逻辑，不是本项目的实验目录规范。

### IVF-Flat E2E

100M SIFT/DEEP/TEXT E2E 使用同一个 IVF-Flat benchmark 二进制。显式运行：

```bash
./tests/run_benchmark.sh
```

只跑单个数据集：

```bash
./tests/run_benchmark.sh sift
./tests/run_benchmark.sh deep
./tests/run_benchmark.sh text
```

逐个运行：

```bash
./build/tests/benchmark/ivfflat_search/test_ivfflat_search sift 100M
./build/tests/benchmark/ivfflat_search/test_ivfflat_search deep 100M
./build/tests/benchmark/ivfflat_search/test_ivfflat_search text 100M
```

### 消融和专项测试

这些 target 被标记为 `benchmark_experiment;experiment`，并在 CTest 中 `DISABLED`。它们保留在测试索引中，但不会进入“以通过为准”的 benchmark 组。需要时通过 `tests` 自己的入口运行，结果默认归档到 `tests/benchmark_results/`：

```bash
./tests/run_experiment.sh
./tests/run_experiment.sh list
./tests/run_experiment.sh ablation
./tests/run_experiment.sh nlist
./tests/run_experiment.sh thread
./tests/run_experiment.sh pq
```

直接运行 `./tests/run_experiment.sh` 会顺序跑当前全部实验型 benchmark。只想确认能否编译时使用：

```bash
./tests/run_experiment.sh --build-only
```

可以覆盖输出目录：

```bash
INSITUANN_BENCHMARK_OUT_DIR=/tmp/insituann_bench ./tests/run_experiment.sh ablation
```

底层 target：

```bash
cmake --build build --target test_ivf_sift_ablation -j 4
cmake --build build --target test_ivf_sift_nlist -j 4
cmake --build build --target test_ivf_sift_thread_ablation -j 4
```

查看实验型 benchmark：

```bash
ctest --test-dir build -N -L benchmark_experiment
```

运行实验型 benchmark 时优先使用 `./tests/run_experiment.sh`；CTest 这里主要用于索引和分组。

## 目录说明

| 路径 | 内容 |
|------|------|
| `smoke/` | 环境、配置和关键轻量 target |
| `unit/` | 模块级正确性测试 |
| `integration/` | dataset、pipeline 和跨模块协作测试 |
| `benchmark/` | 当前通过组和性能 benchmark |
| `experiment/` | ablation、nlist、thread、PQ 等实验型 benchmark |
| `common/` | 测试工具、参数扫描宏、输出宏、MetricsCollector |
| `cpu_utils/` | CPU reference 和 host-side 验证工具 |
| `csv_results/` | 轻量测试 CSV 输出；大型实验结果不放这里 |

## 新增测试规范

新增测试优先遵循：

1. 测试代码放在对应 `tests/{smoke,unit,integration,benchmark,experiment}` 子目录。
2. 可复用工具放入 `tests/common/` 或 `tests/cpu_utils/`。
3. 测试目标加入对应 `CMakeLists.txt` 和上层 CMake 模块。
4. 测试输出字段稳定，CSV schema 变化要同步更新 `docs/07-unit-tests.md`。
5. 性能测试必须记录 commit、机器、CUDA、线程环境、NUMA preset 和数据集。
6. 大型 raw log、临时 CSV 和 profile dump 不提交到 `tests/`。

### 通用测试上下文

新增或维护测试应优先使用 `tests/common/test_context.cuh` 中的 `insituann::test::TestContext` 统一收口。已存在测试可以在维护时直接改结构，不需要为旧写法保留额外兼容层：

```cpp
insituann::test::TestContext ctx("suite_name", insituann::test::TestKind::Smoke);
ctx.add_tag("cuda");
ctx.add_param("n", n);
ctx.run_case("case_name", [&] {
    ctx.check_eq(actual, expected, "stable behavior");
    ctx.add_metric("recall_at_10", recall);
    ctx.add_artifact("csv", csv_path);
});
return ctx.exit_code();
```

职责边界：

- `TestContext`：case/check/failure、summary、artifact、关键 metric 摘要、最终退出码。
- `MetricsCollector` / `SearchBenchmark`：计时、recall、参数扫描、CSV schema 和实验数据输出。

Benchmark/experiment 测试也应接入 `TestContext`，但不要把计时、recall 计算和 CSV schema 搬进 `TestContext`。推荐做法是保留 `MetricsCollector` 或 `SearchBenchmark` 的原职责，在 benchmark 结束后用 `ctx.add_metric()`、`ctx.add_artifact()`、`ctx.check()` 收口 pass/fail。

CUDA API 错误继续使用 `CHECK_CUDA_ERRORS` 作为 hard failure；这类错误应直接让测试进程失败，不需要被 `TestContext` 捕捉。

## 课程作业测试优先级

为了配合 `software_testing/`，近期优先补以下轻量测试：

- CPU fine thread resolver：`INSITUANN_CPU_FINE_THREADS` > `OMP_NUM_THREADS` > 物理核数。
- CPU fine combo 解析：SIFT/DEEP/TEXT 默认 preset 和非法 combo。
- E2E CSV schema：检查必需列完整且顺序稳定。
- 合成数据 IVF-Flat pipeline：验证不依赖 100M 数据的端到端路径，规模可按需要放大。

## 指标口径

IVF-Flat E2E 的参数矩阵、CSV 字段和 recall 定义见 `docs/07-unit-tests.md`。CPU fine combo 和线程 resolver 见 `docs/08-cpu-fine.md`。
