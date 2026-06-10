#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
source "$ROOT/scripts/env/activate_insituann_conda.sh"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

if [[ $# -gt 0 ]]; then
  echo "[WARN] dataset arguments are ignored; update workload script is fixed to sift" >&2
fi
DATASET="sift"

SIZE="${SIZE:-1B}"
TOPK="${TOPK:-10}"
TRAIN_STRATEGY="${TRAIN_STRATEGY:-full}"
FAST_IVF_TRAIN_N="${FAST_IVF_TRAIN_N:-100000000}"
FINAL_ASSIGN="${FINAL_ASSIGN:-exact}"
KMEANS_ITERS="${KMEANS_ITERS:-10}"
CLUSTER_MODE="${CLUSTER_MODE:-0}"
BATCHES="${BATCHES:-8,2048}"
NPROBES="${NPROBES:-128}"
METHODS="${METHODS:-numa_off}"
CPU_FINE_THREADS="${CPU_FINE_THREADS:-64}"
NLIST="${NLIST:-524288}"
REPEATS="${REPEATS:-3}"
MAIN_OVERFETCH="${MAIN_OVERFETCH:-32}"
SKIP_RUN="${SKIP_RUN:-0}"
STATIC_ONLY_BASELINE="${STATIC_ONLY_BASELINE:-1}"
BIN="${BIN:-./build/tests/benchmark/ivfflat_search/test_ivfflat_update_workload}"
MANIFEST="${MANIFEST:-${INSITUANN_UPDATE_WORKLOAD_MANIFEST:-tests/results/update_workload/sift1b_random_u8_paper/manifest.json}}"
OUT_ROOT="${OUT_ROOT:-tests/results/ivfflat_update_workload}"

export INSITUANN_CPU_FINE_THREADS="$CPU_FINE_THREADS"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$CPU_FINE_THREADS}"
export INSITUANN_BATCH_SIZE_LIST="$BATCHES"
export INSITUANN_NPROBE_LIST="$NPROBES"
export INSITUANN_REPEATS="$REPEATS"
if [[ -n "${UPDATE_TIMEPOINTS:-}" ]]; then
  export INSITUANN_UPDATE_TIMEPOINT_LIST="$UPDATE_TIMEPOINTS"
fi
export INSITUANN_UPDATE_MAIN_OVERFETCH="$MAIN_OVERFETCH"
export INSITUANN_UPDATE_STATIC_ONLY_BASELINE="$STATIC_ONLY_BASELINE"

if [[ -z "$MANIFEST" ]]; then
  echo "[ERROR] missing MANIFEST or INSITUANN_UPDATE_WORKLOAD_MANIFEST" >&2
  exit 1
fi

validate_method() {
  local method="$1"
  case "$method" in
    numa_off|numa_on|numa_off_overlap|numa_on_overlap) ;;
    *)
      echo "[ERROR] unknown method: $method" >&2
      echo "[HINT] valid methods: numa_off numa_on numa_off_overlap numa_on_overlap" >&2
      exit 1
      ;;
  esac
}

resolve_method() {
  local method="$1"
  NUMA_POLICY="$method"
  PIPELINE_MODE="serial"
  case "$method" in
    numa_off_overlap)
      NUMA_POLICY="numa_off"
      PIPELINE_MODE="overlap"
      ;;
    numa_on_overlap)
      NUMA_POLICY="numa_on"
      PIPELINE_MODE="overlap"
      ;;
  esac
}

resolve_dataset() {
  OUT_DIR="$OUT_ROOT/${SIZE,,}/sift"
  RAW_DIR="$OUT_DIR/raw_csv"
}

ensure_bin_is_fresh() {
  local bin="$1"
  if [[ ! -x "$bin" ]]; then
    echo "[ERROR] missing executable: $bin" >&2
    echo "[HINT] build it with: cmake --build build --target test_ivfflat_update_workload -j" >&2
    exit 1
  fi

  local latest_src
  latest_src="$(find cuda/search cuda/utils tests/benchmark/ivfflat_search tests/benchmark/update_workload -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.cpp' -o -name '*.h' \) \
    ! -path 'cuda/search/coarse/topk_reducer.cu' \
    ! -path 'cuda/search/coarse/topk_reducer.cuh' \
    -newer "$bin" -print -quit)"
  if [[ -n "$latest_src" ]]; then
    echo "[ERROR] $bin is older than source file: $latest_src" >&2
    echo "[HINT] rebuild with: cmake --build build --target test_ivfflat_update_workload -j" >&2
    exit 1
  fi
}

run_one() {
  local dataset="$1"
  local method="$2"
  resolve_method "$method"

  local ts raw_csv log
  ts="$(date +%Y%m%d_%H%M%S)"
  raw_csv="$RAW_DIR/ivfflat_update_nlist${NLIST}_${method}_${ts}.csv"
  log="$RAW_DIR/ivfflat_update_nlist${NLIST}_${method}_${ts}.log"

  echo "[RUN] dataset=${dataset} size=${SIZE} method=${method} numa=${NUMA_POLICY} pipeline=${PIPELINE_MODE}"
  echo "[PARAM] nlist=${NLIST} topk=${TOPK} batches=${BATCHES} nprobes=${NPROBES} repeats=${REPEATS} main_overfetch=${MAIN_OVERFETCH} threads=${INSITUANN_CPU_FINE_THREADS}"
  echo "[MANIFEST] ${MANIFEST}"
  echo "[RAW] ${raw_csv}"
  echo "[LOG] ${log}"

  local kmeans_arg1 kmeans_arg2
  if [[ "$TRAIN_STRATEGY" == "fast-ivf" || "$TRAIN_STRATEGY" == "fast_ivf" || "$TRAIN_STRATEGY" == "fastivf" ]]; then
    kmeans_arg1="$FAST_IVF_TRAIN_N"
    kmeans_arg2="$FINAL_ASSIGN"
  else
    kmeans_arg1="${KMEANS_STAGE1:-0}"
    kmeans_arg2="${KMEANS_STAGE2:-0}"
  fi

  rm -f "$raw_csv"
  env INSITUANN_UPDATE_WORKLOAD_MANIFEST="$MANIFEST" \
      INSITUANN_UPDATE_WORKLOAD_CSV="$raw_csv" \
      "$BIN" \
      "$dataset" \
      "$SIZE" \
      "$NLIST" \
      "$TOPK" \
      "$TRAIN_STRATEGY" \
      "$kmeans_arg1" \
      "$kmeans_arg2" \
      "$KMEANS_ITERS" \
      "$CLUSTER_MODE" \
      "$NUMA_POLICY" \
      "$BATCHES" \
      "$NPROBES" \
      "$PIPELINE_MODE" \
      2>&1 | tee "$log"

  if [[ ! -s "$raw_csv" ]]; then
    echo "[WARN] missing raw csv: $raw_csv" >&2
    return 0
  fi
  echo "[DONE] raw_csv=$raw_csv"
}

ensure_bin_is_fresh "$BIN"
resolve_dataset
mkdir -p "$RAW_DIR"

if [[ "$SKIP_RUN" != "1" ]]; then
  for method in $METHODS; do
    validate_method "$method"
    run_one "$DATASET" "$method"
  done
fi
