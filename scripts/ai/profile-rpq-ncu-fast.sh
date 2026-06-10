#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null)"
if [[ -z "$REPO_ROOT" ]]; then
  echo "[profile-rpq-ncu-fast] not inside a git repository" >&2
  exit 2
fi

cd "$REPO_ROOT"

usage() {
  cat <<'USAGE'
Usage:
  ./scripts/ai/profile-rpq-ncu-fast.sh [case-name]

Runs a fast Nsight Compute pass for the Residual PQ GPU probe-topk path.
The script profiles one matching kernel launch by default and writes logs to:
  tests/run_logs/residual_pq_gpu/ncu/

Environment overrides:
  NCU_BIN                         ncu binary, default: ncu from PATH or /usr/local/cuda-12.6/bin/ncu
  RPQ_NCU_KERNEL_REGEX            kernel regex, default: .*residual_pq_v5_normal_topk_kernel.*
  RPQ_NCU_LAUNCH_SKIP             matching launches to skip, default: 0
  RPQ_NCU_LAUNCH_COUNT            matching launches to profile, default: 1
  RPQ_NCU_METRICS                 comma-separated ncu metrics, default: compact utilization set

  INSITUANN_RPQ_KERNEL_VERSION    default: 5
  INSITUANN_RPQ_WORKER_BLOCKS     default: 512
  INSITUANN_RPQ_LOCAL_K           default: 32
  INSITUANN_RPQ_GLOBAL_K          default: 128
  INSITUANN_RPQ_THREAD_K          default: 8
  INSITUANN_RPQ_SPLIT_THRESHOLD   default: 4096
  INSITUANN_RPQ_MAX_SPLITS_PER_PROBE default: 4
  INSITUANN_NPROBE_LIST           default: 256
  INSITUANN_BATCH_SIZE_LIST       default: 256

  RPQ_DATASET_SIZE                test_ivfpq_search size arg, default: 1M
  RPQ_NLIST                       default: 4096
  RPQ_TOPK                        default: 10
  RPQ_NQUERY                      default: 256
  RPQ_BATCH_SIZE                  default: 256

Examples:
  ./scripts/ai/profile-rpq-ncu-fast.sh

  INSITUANN_RPQ_KERNEL_VERSION=5 \
  RPQ_NCU_KERNEL_REGEX='.*residual_pq_v5_.*' \
  RPQ_NCU_LAUNCH_COUNT=5 \
    ./scripts/ai/profile-rpq-ncu-fast.sh v5_all_rpq
USAGE
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

case_name="${1:-rpq_v5_normal_topk_fast}"
safe_case="$(printf '%s' "$case_name" | tr -cs 'A-Za-z0-9_.-' '_')"
stamp="$(date +%Y%m%d_%H%M%S)"

out_dir="${REPO_ROOT}/tests/run_logs/residual_pq_gpu/ncu"
mkdir -p "$out_dir"

log="${out_dir}/${safe_case}_${stamp}.log"
report_prefix="${out_dir}/${safe_case}_${stamp}"

ncu_bin="${NCU_BIN:-}"
if [[ -z "$ncu_bin" ]]; then
  if command -v ncu >/dev/null 2>&1; then
    ncu_bin="$(command -v ncu)"
  elif [[ -x /usr/local/cuda-12.6/bin/ncu ]]; then
    ncu_bin="/usr/local/cuda-12.6/bin/ncu"
  else
    echo "[profile-rpq-ncu-fast:error] ncu not found" >&2
    exit 127
  fi
fi

kernel_regex="${RPQ_NCU_KERNEL_REGEX:-.*residual_pq_v5_normal_topk_kernel.*}"
launch_skip="${RPQ_NCU_LAUNCH_SKIP:-0}"
launch_count="${RPQ_NCU_LAUNCH_COUNT:-1}"

default_metrics="gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,smsp__warps_eligible.avg.per_cycle_active,smsp__warps_active.avg.per_cycle_active,smsp__issue_active.avg.pct_of_peak_sustained_active,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__throughput.avg.pct_of_peak_sustained_elapsed,l1tex__throughput.avg.pct_of_peak_sustained_elapsed,launch__registers_per_thread,launch__occupancy_limit_registers,sm__warps_active.avg.pct_of_peak_sustained_active"
metrics="${RPQ_NCU_METRICS:-$default_metrics}"

export INSITUANN_PQ_BREAKDOWN="${INSITUANN_PQ_BREAKDOWN:-1}"
export INSITUANN_RESIDUAL_PQ_GPU="${INSITUANN_RESIDUAL_PQ_GPU:-1}"
export INSITUANN_RPQ_CODE_LAYOUT="${INSITUANN_RPQ_CODE_LAYOUT:-rowmajor}"
export INSITUANN_RPQ_KERNEL_VERSION="${INSITUANN_RPQ_KERNEL_VERSION:-5}"
export INSITUANN_RPQ_WORKER_BLOCKS="${INSITUANN_RPQ_WORKER_BLOCKS:-512}"
export INSITUANN_RPQ_LOCAL_K="${INSITUANN_RPQ_LOCAL_K:-32}"
export INSITUANN_RPQ_GLOBAL_K="${INSITUANN_RPQ_GLOBAL_K:-128}"
export INSITUANN_RPQ_THREAD_K="${INSITUANN_RPQ_THREAD_K:-8}"
export INSITUANN_RPQ_SPLIT_THRESHOLD="${INSITUANN_RPQ_SPLIT_THRESHOLD:-4096}"
export INSITUANN_RPQ_MAX_SPLITS_PER_PROBE="${INSITUANN_RPQ_MAX_SPLITS_PER_PROBE:-4}"
export INSITUANN_NPROBE_LIST="${INSITUANN_NPROBE_LIST:-256}"
export INSITUANN_BATCH_SIZE_LIST="${INSITUANN_BATCH_SIZE_LIST:-256}"

dataset_size="${RPQ_DATASET_SIZE:-1M}"
nlist="${RPQ_NLIST:-4096}"
topk="${RPQ_TOPK:-10}"
nquery="${RPQ_NQUERY:-256}"
batch_size="${RPQ_BATCH_SIZE:-256}"

echo "[profile-rpq-ncu-fast:start] case=${case_name} report=${report_prefix}.ncu-rep log=${log}"
echo "[profile-rpq-ncu-fast:env] kernel_regex=${kernel_regex} launch_skip=${launch_skip} launch_count=${launch_count} kernel_version=${INSITUANN_RPQ_KERNEL_VERSION} nprobe=${INSITUANN_NPROBE_LIST} batch_size=${batch_size} nquery=${nquery}"

set +e
"$ncu_bin" \
  --target-processes all \
  --kernel-name "regex:${kernel_regex}" \
  --metrics "$metrics" \
  --launch-skip "$launch_skip" \
  --launch-count "$launch_count" \
  --import-source no \
  --export "$report_prefix" \
  --force-overwrite \
  ./build/tests/benchmark/ivfpq_search/test_ivfpq_search \
    sift "$dataset_size" "$nlist" "$topk" "$nquery" "$batch_size" \
  2>&1 | tee "$log"
status=${PIPESTATUS[0]}
set -e

if [[ "$status" -ne 0 ]]; then
  echo "[profile-rpq-ncu-fast:error] status=${status} log=${log}" >&2
  exit "$status"
fi

if [[ ! -f "${report_prefix}.ncu-rep" ]]; then
  echo "[profile-rpq-ncu-fast:error] missing_report=${report_prefix}.ncu-rep log=${log}" >&2
  exit 1
fi

echo "[profile-rpq-ncu-fast:summary] status=ok report=${report_prefix}.ncu-rep log=${log}"
