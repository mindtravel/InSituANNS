# Kernel profiling loop

本文定义一套人和 AI 协作优化 CUDA kernel 的固定流程。目标是让 Flash KMeans、PQ、IVF search 等 kernel 都使用同一套采集、阅读、修改、复测协议，避免凭感觉改代码。

## 角色分工

用户负责：

- 在有 GPU 权限的服务器上运行 profiling 命令。
- 跑完后回复 `1`，表示命令原样完成。
- 必要时用 Nsight 图形界面打开 `.nsys-rep` 或 `.ncu-rep`，反馈截图或关键观察。

AI 负责：

- 给出可复现命令，包含固定参数、日志路径、报告路径。
- 根据最新日志、`nsys stats`、`ncu` 文本摘要判断瓶颈。
- 每轮只改一个明确假设相关的实现点。
- 给出下一轮验证命令，并记录性能变化。

## 总体循环

每轮优化按下面顺序走：

```text
1. 固定输入规模和 kernel 参数
2. 跑普通 benchmark，确认稳定基线
3. 跑 nsys，判断系统级瓶颈
4. 跑 ncu，判断单 kernel 瓶颈
5. AI 修改一个实现点
6. 重新 benchmark
7. 性能提升则保留，否则回看证据再决定是否调整
```

不要跳过普通 benchmark。Nsight 会改变运行时间，最终性能判断仍以非 profiler benchmark 为准。

## nsys 和 ncu 分工

`nsys` 看系统层问题：

- kernel 启动顺序
- kernel 之间是否有空洞
- CUDA API 是否占很多时间
- H2D/D2H 传输是否和计算重叠
- 多 stream 是否真的并发
- 哪些 kernel 是总耗时主导

`ncu` 看单 kernel 问题：

- SM 利用率
- Tensor Core 利用率
- 全局内存吞吐
- 共享内存吞吐
- 寄存器数量
- occupancy
- warp stall 原因
- 指令混合

简单判断：

```text
不知道瓶颈在哪：先 nsys
已经知道主 kernel：再 ncu
改完 kernel：先普通 benchmark，再 ncu 验证原因
怀疑传输/同步：回到 nsys
```

## 固定基线

Flash KMeans 当前固定基线命令：

```bash
cd /home/diy/lzx/InSituANN
source scripts/env/activate_insituann_conda.sh
mkdir -p tests/run_logs

log="tests/run_logs/test_flash_kmeans_assign_fixed_best_$(date +%Y%m%d_%H%M%S).log"
{
  echo "[insituann:flash_kmeans_assign:phase] fixed_best_start"
  ./build/tests/unit/clustering/test_flash_kmeans_assign \
    --bench-flash-only 32768 131072 128 6 20 256 32 2 32768 8
  echo "[insituann:flash_kmeans_assign:phase] fixed_best_end status=$?"
} 2>&1 | tee "$log"
```

AI 读取：

```bash
python /home/diy/.codex/skills/prefixed-log-reader/scripts/prefixed_log_read.py \
  --glob 'tests/run_logs/test_flash_kmeans_assign_fixed_best_*.log' \
  --prefix '[insituann:flash_kmeans_assign:phase]' \
  --prefix '[insituann:flash_kmeans_assign:summary]' \
  --regex '^\[InSituANN test\]' \
  --show-log \
  --limit 80
```

## nsys 采集

使用统一脚本：

```bash
cd /home/diy/lzx/InSituANN
source scripts/env/activate_insituann_conda.sh

./scripts/ai/profile-nsys.sh flash_kmeans_v6_fixed -- \
  ./build/tests/unit/clustering/test_flash_kmeans_assign \
    --bench-flash-only 32768 131072 128 6 5 256 32 2 32768 8
```

输出目录：

```text
bishe/01_experiments/profiling/artifacts/nsys/<case>_<timestamp>/
```

AI 默认读取：

```text
manifest.txt
stdout.log
nsys.cuda_gpu_kern_sum.txt
nsys.cuda_api_sum.txt
nsys.nvtx_sum.txt
```

判断标准：

- 如果主 kernel 占绝大多数 GPU 时间，进入 ncu。
- 如果 `cudaMalloc/cudaFree/cudaMemcpy/cudaDeviceSynchronize` 占比高，先改调度和 workspace。
- 如果 kernel 间有明显空洞，查 stream 依赖和 host 同步。
- 如果 H2D/D2H 与 kernel 不重叠，查 pinned memory、stream 和事件。

## ncu 采集

使用统一脚本：

```bash
cd /home/diy/lzx/InSituANN
source scripts/env/activate_insituann_conda.sh

./scripts/ai/profile-ncu.sh \
  --kernel-name 'Kernel' \
  --launch-skip 1 \
  --launch-count 1 \
  --section SpeedOfLight \
  flash_kmeans_v6_fixed -- \
  ./build/tests/unit/clustering/test_flash_kmeans_assign \
    --bench-flash-only 32768 131072 128 6 5 256 32 2 32768 8
```

输出目录：

```text
bishe/01_experiments/profiling/artifacts/ncu/<case>_<timestamp>/
```

AI 默认读取：

```text
manifest.txt
stdout.log
ncu.summary.txt
ncu.details.txt
```

第一轮只用 `speedOfLight`。定位到明确瓶颈后，再追加 section：

```bash
./scripts/ai/profile-ncu.sh \
  --kernel-name 'Kernel' \
  --launch-skip 1 \
  --launch-count 1 \
  --section SpeedOfLight \
  --section MemoryWorkloadAnalysis \
  --section SchedulerStats \
  --section WarpStateStats \
  flash_kmeans_v6_fixed -- \
  ./build/tests/unit/clustering/test_flash_kmeans_assign \
    --bench-flash-only 32768 131072 128 6 5 256 32 2 32768 8
```

## 每轮记录格式

每一轮在回复里记录：

```text
基线：flash_ms / assign_ms / gpair_per_s
nsys 结论：主耗时 kernel、API 开销、同步/传输情况
ncu 结论：SM、Tensor、memory、occupancy、stall 主因
改动假设：一句话
代码改动：文件和关键点
复测结果：新 flash_ms、相对提升
下一步：继续、回退、或换瓶颈
```

## 迭代规则

- 一次只改一个主要假设，除非是纯机械重命名或日志增强。
- benchmark 至少使用 10 轮均值；Nsight 采集可以减少 rounds。
- 同一组参数至少保留最近一次普通 benchmark、一次 nsys、一次 ncu。
- profiler 结果只解释原因，不直接作为最终性能成绩。
- 如果性能波动超过 5%，优先复测，不急着改代码。
- 如果 ncu 证明瓶颈不是当前 kernel，就回到 nsys 看系统路径。

## Flash KMeans 当前关注点

当前固定参数：

```text
n = 32768
k = 131072
dim = 128
variant = 6
centroid_tile = 256
cutlass_k_tile = 32
cutlass_stages = 2
shared_reduce_min_tiles = 32768
small_reduce_max_tiles = 8
```

当前应重点检查：

- `flash_assign_min_gemm_v6` 是否真正使用 Tensor Core。
- 寄存器数量是否压低 occupancy。
- 全局内存 load 是否 coalesced。
- partial write 是否成为瓶颈。
- final reduce 是否可忽略。
- 与 Triton 版本相比，是否差在 tile 形状、软件流水、还是编译器调度。

## 命名约定

case name 使用：

```text
<kernel>_<shape>_<purpose>
```

例子：

```text
flash_kmeans_v6_fixed
flash_kmeans_v6_tile256_k32
ivfpq_lut_gpu_1m
ivfflat_coarse_100m
```

所有脚本输出都放在：

```text
bishe/01_experiments/profiling/artifacts/
```

普通 benchmark 日志放在：

```text
tests/run_logs/
```
