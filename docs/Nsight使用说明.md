# 使用 Nsight Systems 查看流水线阶段与重叠

> 历史/研究笔记：本文主要记录早期 ann-benchmarks + `ivf_tensor` 的 Nsight 工作流。当前 InSituANN E2E 主入口以 `bishe/01_experiments/scripts/` 下脚本为准；旧命令仅作排查思路参考。

## 1. 代码中的 NVTX 标记

公共宏定义在 **`cuda/nsight_nvtx.h`**：`NVTX_PUSH` / `NVTX_POP`（区间）、`NVTX_MARK`（时间点）。IVF 各 Stage 通过 `ivfflat_stages_common.h` 间接包含；单测等可直接 `#include "nsight_nvtx.h"`（需 `USE_NVTX`）。

在 `cuda/search/ivf_search_stage*.cu` 中已加入 NVTX 区间（需在 CMake 中开启 `INSITUANN_USE_NVTX`，默认 ON）：

| 区间名 | 含义 |
|--------|------|
| Stage0_Prepare | 数据准备（前缀和、L2 norm 等） |
| IVFFlat_Coarse | 粗筛（GEMM + WarpSelect） |
| Stage2_Entry | 构建 entry 数据（cluster-query 映射） |
| Stage3_Fine | 精筛（indexed inner product + topk） |
| Stage4_Lookup | 回表（重排索引 → 原始索引） |

在 Nsight Systems 的时间线中会显示为带名称的色块，便于看各阶段用时和双流重叠。

关闭 NVTX（避免依赖 nvToolsExt）：
```bash
cd build
cmake .. -DINSITUANN_USE_NVTX=OFF
make -j
```

## 2. 用 Nsight 跑 ann-benchmarks 的 ivf_tensor 测试

### 2.1 使用脚本（推荐）

与不加 Nsight 的脚本 `ivf_tensor.sh` 对应，用下面脚本会先跑同样命令并生成 Nsight 报告：

```bash
cd /home/diy/lzx/ann-benchmarks
./scripts/tests/ivf_tensor_nsight.sh SIFT1M-128-euclidean
```

- 默认数据集为 `SIFT1M-128-euclidean`，也可传入其它数据集名。
- 报告文件：`report/nsys-report-ivf_tensor-<dataset>-<时间戳>.nsys-rep`。
- 脚本会设置 `NSYS_PROFILE=1`，使 benchmark 在**主进程**执行，这样 nsys 才能采到 CUDA/NVTX（ann-benchmarks 默认用子进程跑算法，nsys 不会 trace 子进程）。

### 2.2 手动命令

若希望自己写参数，可照此格式用 `nsys profile` 包住原来的 run 命令：

```bash
cd /home/diy/lzx/ann-benchmarks

# 与 ivf_tensor.sh 中相同的 run 命令，前面加上 nsys profile
nsys profile -o my_ivf_report --trace=cuda,nvtx --force-overwrite=true --stats=true \
  python run.py --local --algorithm ivf_tensor --dataset SIFT1M-128-euclidean --force --runs 1 --batch
```

- `-o my_ivf_report`：输出报告前缀（得到 `my_ivf_report.nsys-rep`）。
- `--trace=cuda,nvtx`：采集 CUDA API/kernel 和 NVTX 区间（Stage0~Stage4）。
- `--force-overwrite=true`：覆盖同名报告。
- `--stats=true`：生成统计摘要。

### 2.3 查看报告

- 图形界面（推荐）：
  ```bash
  nsys-ui nsys-report-ivf_tensor-SIFT1M-128-euclidean-<时间戳>.nsys-rep
  ```
  或在 Nsight Systems 里 **File → Open** 选择该 `.nsys-rep`。

- 在时间线中：
  - 看 **NVTX** 轨道中的 **Stage0_Prepare / IVFFlat_Coarse / Stage2_Entry / Stage3_Fine / Stage4_Lookup** 的起止和时长。
  - 看 **CUDA** 轨道中不同 stream 的 kernel/memcpy 是否在时间上重叠（双流流水线效果）。

## 3. 无显示器 / 服务器上如何查看（无 nsys-ui）

**VSCode**：目前**没有**官方的“用 VSCode 打开 .nsys-rep”的插件。Nsight VSCode Edition 是 CUDA 开发/调试用，不能打开 Nsight Systems 的 .nsys-rep 报告。

可用做法：

### 3.1 在服务器上看文本摘要

```bash
cd /home/diy/lzx/ann-benchmarks
nsys stats nsys-report-ivf_tensor-SIFT1M-128-euclidean-<时间戳>.nsys-rep
```

会输出各 GPU 活动、耗时等统计，没有时间轴图但能看大致占比。

### 3.2 导出 JSON/文本后拷到本机

```bash
./scripts/tests/nsys_export_report.sh nsys-report-ivf_tensor-SIFT1M-128-euclidean-<时间戳>.nsys-rep json
```

会生成同名的 `.json` 文件。把该 JSON（或 .nsys-rep）拷到**有显示器的本机**后：

- **本机安装 Nsight Systems**：用 `nsys-ui` 直接打开 `.nsys-rep`（时间线最完整）。
- 若本机没有 nsys-ui：可用脚本解析 JSON 里的 NVTX/CUDA 事件，或尝试导入支持该格式的可视化工具。

### 3.3 本机用 Nsight Systems 打开 .nsys-rep（推荐）

在服务器上采集得到 `.nsys-rep` 后，用 scp/rsync 拷到本机，在本机安装 Nsight Systems 后用 **nsys-ui** 打开，即可看完整时间线和 NVTX 阶段、重叠。

### 3.4 使用 Nsight Streamer（无显示器推荐）

NVIDIA 官方的 **Nsight Streamer** 在 Docker 里跑 Nsight Systems 的 Web 版 GUI，无显示器服务器上在浏览器里即可查看 .nsys-rep，体验与本地 nsys-ui 一致。

**前置条件**：服务器已安装 Docker 和 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)（`--gpus` 可用）。

**一键启动（报告目录默认为 ann-benchmarks 根目录）**：

```bash
cd /home/diy/lzx/ann-benchmarks
./scripts/tests/nsight_streamer_start.sh
```

或指定报告所在目录：

```bash
./scripts/tests/nsight_streamer_start.sh /path/to/dir/with-nsys-rep
```

**访问方式**：

- 在**本机**浏览器打开：`http://<服务器IP>:8080/`
- 若在服务器本机：`http://localhost:8080/`
- 默认登录：用户名 `nvidia`，密码 `nvidia`

**打开报告**：在网页中的 Nsight Systems GUI 里 **File → Open**，选择容器内的 `/reports` 目录（即你挂载的目录），再选要看的 `.nsys-rep` 文件。

**环境变量**（可选）：

- `NSIGHT_STREAMER_IMAGE`：覆盖镜像，默认 `nvcr.io/nvidia/devtools/nsight-streamer-nsys:2025.5.1`
- `NSIGHT_STREAMER_PORT`：主机端口，默认 `8080`

**手动 Docker 命令**（与脚本等价）：

```bash
docker run -it --rm -p 8080:8080 -p 3478:3478 --gpus all --runtime nvidia \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e MAX_RESOLUTION=3840x2560 \
  -v /home/diy/lzx/ann-benchmarks:/reports \
  nvcr.io/nvidia/devtools/nsight-streamer-nsys:2025.5.1
```

## 4. 与不加 Nsight 的脚本对比

| 项目 | 不加 Nsight | 加 Nsight |
|------|--------------|-----------|
| 脚本 | `./scripts/tests/ivf_tensor.sh <dataset>` | `./scripts/tests/ivf_tensor_nsight.sh [dataset]` |
| 命令 | `python run.py --local --algorithm ivf_tensor --dataset $1 --force --runs 1 --batch` | `nsys profile -o ... --trace=cuda,nvtx ... python run.py ...`（同上 run 参数） |
| 输出 | 仅 benchmark 结果 | benchmark 结果 + `.nsys-rep` 报告（用于 Nsight 查看阶段与重叠） |
