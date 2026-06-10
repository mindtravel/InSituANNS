#!/usr/bin/env bash
# 层次聚类大规格基准 + NVIDIA Nsight Systems 采集
#
# 默认: n=10_000_000, dim=128, k=10_000（一级簇数），仅跑层次聚类（--hierarchical-only）
# 二级 K-means: 任务排序 + 复用 d_assign/d_centroids + 整段共用 KMeansLloydWorkspace
#   （gpu_kmeans_lloyd_with_workspace，避免每个二级任务重复 cublasCreate / 大块分配）
#
# 依赖:
#   cmake --build <build_dir> --target cluster_time_by_k
#   PATH 中有 nsys
#
# 用法:
#   ./scripts/nsight_hierarchical_benchmark.sh
#   ./scripts/nsight_hierarchical_benchmark.sh /path/to/InSituANN/build
#   NSIGHT_OUT=/tmp/my_hier ./scripts/nsight_hierarchical_benchmark.sh
#   EXTRA_NSYS_ARGS="--stats=true" ./scripts/nsight_hierarchical_benchmark.sh
#   EXTRA_EXE_ARGS="--kmeans-minibatch" ./scripts/nsight_hierarchical_benchmark.sh
#
set -euo pipefail

IVF_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="${1:-${IVF_ROOT}/build}"
EXE="${BUILD_DIR}/tests/unit/clustering/cluster_time_by_k"

if [[ ! -x "$EXE" ]]; then
  echo "未找到可执行文件: $EXE"
  echo "请先: cd $BUILD_DIR && cmake --build . --target cluster_time_by_k"
  exit 1
fi

if ! command -v nsys >/dev/null 2>&1; then
  echo "未找到 nsys，请将 Nsight Systems 的 bin 加入 PATH。"
  exit 1
fi

OUT="${NSIGHT_OUT:-${IVF_ROOT}/nsight_reports/hier_n10m_k10k_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$(dirname "$OUT")"

echo "IVF_ROOT=$IVF_ROOT"
echo "EXE=$EXE"
echo "NSight 报告前缀: $OUT"
echo "cluster_time_by_k: n=10M dim=128 k=10000 --hierarchical-only alpha=1.0 hier-iters=20"
echo "EXTRA_NSYS_ARGS=${EXTRA_NSYS_ARGS:-}"
echo "EXTRA_EXE_ARGS=${EXTRA_EXE_ARGS:-}"
echo ""

# trace: cuda=kernel/memcpy, nvtx=Hier:xx, osrt=CPU 线程
# shellcheck disable=SC2086
nsys profile \
  -o "$OUT" \
  --trace=cuda,nvtx,osrt \
  --force-overwrite true \
  ${EXTRA_NSYS_ARGS:-} \
  "$EXE" \
  --n 10000000 \
  --dim 128 \
  --k-only 10000 \
  --hierarchical-only \
  --alpha 1.0 \
  --hier-iters 20 \
  --dist 0 \
  --seed 1234 \
  ${EXTRA_EXE_ARGS:-}

echo ""
echo "完成。用 Nsight Systems 打开: ${OUT}.nsys-rep"
