#!/usr/bin/env bash
# V3 路径 Nsight Systems 采集脚本（按 NVTX 阶段拆解）
#
# 默认执行:
#   - build target: test_ivfflat_search_sift
#   - run: SIFT10M / n_clusters=1024 / topk=10（n_probes 由测试内参数控制）
#   - trace: cuda,nvtx,osrt
#   - 输出:
#       1) .nsys-rep 主报告
#       2) nvtx_sum 文本统计（各 NVTX Tag 总时长）
#
# 可选环境变量:
#   BUILD_DIR            构建目录（默认: <repo>/build）
#   NSIGHT_OUT           报告前缀（默认: <repo>/nsight_reports/v3_stage_<timestamp>）
#   TEST_BIN             可执行文件路径（默认由 BUILD_DIR 推导）
#   EXTRA_NSYS_ARGS      额外 nsys 参数
#   EXTRA_EXE_ARGS       传给测试程序的额外参数
#   SKIP_BUILD=1         跳过构建
#
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build}"
TEST_BIN="${TEST_BIN:-${BUILD_DIR}/tests/benchmark/ivfflat_search/test_ivfflat_search_sift}"
OUT_PREFIX="${NSIGHT_OUT:-${ROOT_DIR}/nsight_reports/v3_stage_$(date +%Y%m%d_%H%M%S)}"
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-/home/diy/miniconda3/envs/insituann}"

if ! command -v nsys >/dev/null 2>&1; then
  echo "未找到 nsys，请先把 Nsight Systems 加入 PATH"
  exit 1
fi

if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
  cmake --build "${BUILD_DIR}" --target test_ivfflat_search_sift -j"$(nproc)"
fi

if [[ ! -x "${TEST_BIN}" ]]; then
  echo "未找到可执行文件: ${TEST_BIN}"
  exit 1
fi

# 关键：保证运行时优先使用 conda 的 libstdc++ / nccl / cublas，避免 CXXABI 冲突
if [[ -d "${CONDA_ENV_PREFIX}/lib" ]]; then
  export LD_LIBRARY_PATH="${CONDA_ENV_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi

mkdir -p "$(dirname "${OUT_PREFIX}")"

echo "ROOT_DIR=${ROOT_DIR}"
echo "BUILD_DIR=${BUILD_DIR}"
echo "TEST_BIN=${TEST_BIN}"
echo "OUT_PREFIX=${OUT_PREFIX}"
echo "EXTRA_NSYS_ARGS=${EXTRA_NSYS_ARGS:-}"
echo "EXTRA_EXE_ARGS=${EXTRA_EXE_ARGS:-}"
echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}"
echo

# 预检：先跑一个最小参数，能启动再进 nsys，避免生成空报告
if [[ "${SKIP_SMOKE:-0}" != "1" ]]; then
  echo "[SMOKE] checking runtime loader / ABI..."
  set +e
  timeout 8 "${TEST_BIN}" 1M 1024 10 >/tmp/insituann_nsys_smoke.log 2>&1
  smoke_rc=$?
  set -e
  # timeout(124) 也视为成功：说明已正常启动，至少通过了动态库加载阶段
  if [[ ${smoke_rc} -ne 0 && ${smoke_rc} -ne 124 ]]; then
    echo "[SMOKE] failed, first lines:"
    sed -n '1,80p' /tmp/insituann_nsys_smoke.log
    echo "[SMOKE] 运行失败，已中止 nsys 采集。先修复运行环境后再试。"
    exit ${smoke_rc}
  fi
  echo "[SMOKE] ok"
fi

# 注意:
# 当前测试内同时跑 main_v3 和 v3_u8；我们新增的 NVTX 名称里:
#   - V3 专属: V3_Fine_ThreadLaunch / Fine_Query_Compute / Fine_Reduction_MergeTopK
# 可据此在报告中筛选 V3。
nsys profile \
  -o "${OUT_PREFIX}" \
  --trace=cuda,nvtx,osrt \
  --force-overwrite true \
  ${EXTRA_NSYS_ARGS:-} \
  "${TEST_BIN}" \
  ${EXTRA_EXE_ARGS:-}

REP_PATH="${OUT_PREFIX}.nsys-rep"
NVTX_TXT="${OUT_PREFIX}.nvtx_sum.txt"
GPU_TXT="${OUT_PREFIX}.gpu_kern_sum.txt"

if [[ -f "${REP_PATH}" ]]; then
  nsys stats --report nvtx_sum "${REP_PATH}" > "${NVTX_TXT}" || true
  nsys stats --report cuda_gpu_kern_sum "${REP_PATH}" > "${GPU_TXT}" || true
fi

echo
echo "完成。"
echo "Nsight 报告: ${REP_PATH}"
echo "NVTX 汇总:  ${NVTX_TXT}"
echo "Kernel 汇总:${GPU_TXT}"
