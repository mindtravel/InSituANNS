# CPU Fine（GPU 粗筛 + CPU 精筛）实现与分层

本文对应近期对 `cuda/search/cpu_fine/` 的重构：**布局（layout）、计算核（kernel）、调度策略（schedule）三者正交组合**，由 **preset 名称 `cpu_fine_combo_name`** 解析为具体 **Runner + 调度器**；热点距离核与本地 Top-K 小堆迁至头文件内联，便于编译器在同一编译单元内优化。

---

## 在整条搜索链路中的位置

- **GPU**：粗筛（GEMM / 融合距离与 top‑probe 等）产出每个 query 的 `n_probes` 个 cluster id。
- **CPU Stage3**（`ivfflat_fine_cpu.cpp`）：使用 `IVFFlatFineCtx::cached_combo` 指向的 preset 结果，**查表派发**到某一种「布局 × 核 × 调度」组合；在主机端对 probe 涉及的向量做点积/L2，维护 query 级 Top-K。
- **数据**：向量主体仍在 host（row-major FP32、`h_cluster_vectors`）；AoSoA 时需额外传入 `h_cluster_vectors_aosoa`、`h_cluster_offsets_aosoa` 与 `h_cluster_aosoa_tile`，见 `ivfflat_search.cuh` 末尾参数。

与历史「按 `CpuFineVariant`（V0..V7）选一个巨型 monolith」相比，主路径 IVF 检索现在以 **preset combo** 为配置源；`CpuFineVariant::V5/V6` 等旧独立源码已移除，需在 IVF 管线里选用 **AoSoA combo**（见下表）。

---

## 抽象分层（自顶向下）

| 层级 | 职责 | 主要符号 / 路径 |
|------|------|------------------|
| API / 上下文 | 透传数据集指针、benchmark、CPU 线程与 fine 配置 | `ivfflat_search(..., cpu_fine_combo_name, h_cluster_vectors_aosoa, ...)`；`IVFFlatFineCtx.cached_combo`（`layout/IVFSearchCtx.h`） |
| 构建有效配置 | 将 `cpu_fine_combo_name` 或 dataset 默认值解析成 combo 指针 | `resolve_cpu_fine_combo_ptr_or_throw`（`dispatch/cpu_ivf_kernel_combos.h`） |
| Stage3 派发 | 使用已缓存 combo 的 `(layout, kernel, schedule_policy)` 选择 runner | `run_cpu_fine_dispatch_combo` |
| Combo 注册表 | **合法三元组 → 函数指针包**（是否需要 AVX‑512、`nvtx_tag`） | `CpuFineKernelCombo`、`kCombos[]` |
| Runner | 连接 **存储视图 + 线程 scratch + probe 列表** 与实际距离计算循环 | `runners/fp32_rowmajor_runners.*`、`runners/fp32_aosoa_runners.*` |
| Scheduler | **谁在外层并行**：按 cluster 动态分块 | `schedulers/cluster_based_v1*` |
| Kernel（热点） | 单 base / 多块 query 的距离与局部聚合 | `kernels/kernel_avx.h`（热点内联）、`kernels/kernel_scalar.*`、`kernels/kernel_aosoa*.h` |
| 存储视图 | 统一描述「指针 + offset + counts + tile」，与具体布局解耦 | `types/cpu_ivf_storage.h`、`cpu_ivf_storage_aosoa.h` |
| 局部 Top‑K | Cluster 内或中间结果的小集合维护 | `topk_local.h` 中 `LocalTopK`（内联 heap） |

`ivfflat_prepare` 会在 scratch / full metadata / compact metadata 三类 runner 中选定一个，缓存到 `IVFFlatFineCtx::cached_cluster_runner`；Stage3 不再按 batch 选择分支。

---

## 当前已注册的 Combo（`lookup_cpu_fine_kernel_combo`）

| 预设名 `cpu_fine_combo_name` | layout | kernel | schedule |
|-----------------------------|--------|--------|----------|
| `fp32_avx_cluster_dynamic` | FP32_ROW_MAJOR | FP32_AVX | CLUSTER_DYNAMIC |
| `fp32_scalar_cluster_dynamic` | FP32_ROW_MAJOR | FP32_SCALAR | CLUSTER_DYNAMIC |
| （无单独 preset，三元组可查表） | FP32_ROW_MAJOR | FP32_NAIVE | CLUSTER_DYNAMIC |
| `fp32_aosoa_cluster_dynamic` | FP32_AOSOA | FP32_AOSOA_V5 | CLUSTER_DYNAMIC |
| `fp32_aosoa_v1_cluster_dynamic` | FP32_AOSOA | FP32_AOSOA_V6 | CLUSTER_DYNAMIC |
| `u8_cluster_dynamic` | U8_ROW_MAJOR | U8 | CLUSTER_DYNAMIC |
| `fp32_avx_cluster_dynamic_numa` | FP32_ROW_MAJOR | FP32_AVX | CLUSTER_DYNAMIC_NUMA |
| `u8_cluster_dynamic_numa` | U8_ROW_MAJOR | U8 | CLUSTER_DYNAMIC_NUMA |

AoSoA kernel 枚举名 **`FP32_AOSOA_V5` / `_V6`** 与历史上的 `CpuFineVariant::V5/V6` 不是同一概念：前者是当前 IVF combo 管线里的 AoSoA 实现代号，后者为已废弃的旧入口。

---

## 线程与环境

CPU fine 线程数由 `insituann::resolve_cpu_fine_thread_count()` 统一解析，规则为：`INSITUANN_CPU_FINE_THREADS` > `OMP_NUM_THREADS` > 物理核数。`ivfflat_prepare` 用同一 resolver 预分配线程 scratch，Stage3 也用同一 resolver 执行，避免 scratch 容量和实际线程数不一致。

---

## API 配置：`cpu_fine_combo_name`

`ivf_search`（`cuda/search/ivfflat_search.cu`）进入 pipeline 前会调用 `resolve_cpu_fine_combo_ptr_or_throw(cpu_fine_combo_name, dataset_name)`：

1. 若 `cpu_fine_combo_name` 为空或为 `"default"`，按 `dataset_name` 选择默认 preset：SIFT 使用 `u8_cluster_dynamic`，DEEP/TEXT 使用 `fp32_avx_cluster_dynamic`。NUMA 路径需要由实验入口显式传入。
2. 若传入具体 preset，则在 `lookup_cpu_fine_combo_preset` 中查找 layout / kernel / schedule。
3. 查到的 `CpuFineKernelCombo*` 缓存在 `IVFFlatFineCtx::cached_combo`；prepare 同时缓存最终 `cached_cluster_runner`，Stage3 直接调用。

如果 dataset 名无法匹配默认 preset，或传入 preset 不存在，入口会直接抛出参数错误。

**距离度量**：当前 combo 派发路径在 Stage3 cluster dispatch 内要求 `L2_DISTANCE`；余弦等需走其他实现或扩展 combo。

**ISA**：命名含 `avx` / AoSoA 的 combo 在运行期会检查 AVX‑512F（及调度器所需）支持；不匹配时 prepare 会直接抛出「selected CPU fine combo is not supported by this host」。

---

## 代码目录（`cuda/search/cpu_fine/`）

| 路径 | 作用 |
|------|------|
| `dispatch/cpu_ivf_kernel_combos.h` | preset 查表、dataset default → `CpuFineKernelCombo` |
| `registry/` | layout/kernel/schedule 的可读名称（调试与日志） |
| `runners/` | FP32 row-major / AoSoA 与 scheduler、kernel 的粘合 |
| `schedulers/` | `cluster_based_v1`（`.h` 内含 AoSoA 变体） |
| `kernels/` | AVX/scalar/naive 与 `kernel_aosoa*`；热点多在 `.h` 内联，`.cpp` 多为编译边界 |
| `types/cpu_ivf_storage*.h` | `CpuIvfStorageView` 及对 row-major / AoSoA 的构造 |
| `topk_local.h` | `LocalTopK` 内联堆，供热点路径更新局部 Top‑K |
| `cpu_fine_layout_aosoa.cpp` | 主机侧 AoSoA 缓冲构建（与 IVF host 上下文中的 AoSoA 指针配合） |

构建上，`cmake/modules/ivf_search.cmake` 将上述 `.cpp` 编入 `ivf_cpu_search_lib`，并对 AVX/AoSoA runner 等源文件单独施加 `-mavx512f`、`-mfma`、`--ffast-math` 等与标量 naive（关闭向量化）不同的编译选项。

---

## AoSoA 侧数据约定

选用 `CPU_FINE_LAYOUT_FP32_AOSOA` 的 preset 时，除 row-major `h_cluster_vectors` 与 `h_cluster_offsets_ll`（及 `h_cluster_sizes`）外，`IVFFlatFineCtx` / `ivf_search` 还需传入：

- `h_cluster_vectors_aosoa`、`h_cluster_offsets_aosoa`（可与 `ivfflat_search.cuh` 参数 `h_cluster_offsets_aosoa` 对应）、
- `h_cluster_aosoa_tile`（通常与编译期 `INSITUANN_CPU_FINE_TILE` / `cpu_fine.h` 中 `kTile` 语义一致）。

未提供或 `tile <= 0` 时 Stage3 会直接抛错。

---

## 端到端实验脚本

毕业论文/端到端消融相关脚本位于 `bishe/01_experiments/scripts/`（如 `run_insituann_sift_ablation.sh`、画图脚本）；与 preset 命名、CSV 口径一致，可与本文 combo 表对照。

---

## 与 `docs/02-architecture.md` 的关系

`02-architecture.md` 仍描述数据集、GPU 流水线与 IVF coarse/fine **概念数据流**。本文件补足 **主机侧 FP32/AoSoA fine 的模块化边界**：如何从 API 落到具体 runner，以及 layout/kernel/schedule 如何组合。索引构建侧已对数据集头文件拆分（如 `cuda/dataset/dataset_*`），检索约定由调用方提供与所选 layout 一致的 host 缓冲区。

更多单测命令与 IVF‑Flat benchmark 口径见 [07-单测与 Benchmark](07-unit-tests.md)；其中 `test_ivf_sift_ablation` 等会直接扫描 whitelist preset。
