#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
# Load the full runtime environment so CUDA/conda shared libraries are visible
# when benchmark binaries are launched from scripts.
source "$ROOT/scripts/env/activate_insituann_conda.sh"

DATASETS=("$@")
if [[ ${#DATASETS[@]} -eq 0 ]]; then
  DATASETS=(sift deep spacev)
fi

SIZE="100M"
TOPK="${TOPK:-10}"
TRAIN_STRATEGY="${TRAIN_STRATEGY:-full}"
FAST_IVF_TRAIN_N="${FAST_IVF_TRAIN_N:-50000000}"
FINAL_ASSIGN="${FINAL_ASSIGN:-exact}"
KMEANS_ITERS="${KMEANS_ITERS:-10}"
CLUSTER_MODE="${CLUSTER_MODE:-0}"
BATCHES="${BATCHES:-8,32,256,2048}"
NPROBES="${NPROBES:-1,2,4,8,12,16,24,32,48,64,80,96,112,128,160,192,224,256,320,384,448,512}"
METHODS="${METHODS:-numa_off numa_on numa_off_overlap numa_on_overlap}"
CPU_FINE_THREADS="${CPU_FINE_THREADS:-64}"
NLIST="${NLIST:-131072}"
TARGET_CSV="${TARGET_CSV:-tests/results/target/fulltrain100m_latest_all_results.csv}"
TARGET_METHOD="${TARGET_METHOD:-Exact-CPU}"
TARGET_SYSTEM_OVERRIDE="${TARGET_SYSTEM:-}"
FIGURE_ROOT="${FIGURE_ROOT:-tests/results/figures/ivfflat_compare/100m}"
SKIP_RUN="${SKIP_RUN:-0}"
BIN="${BIN:-./build/tests/benchmark/ivfflat_search/test_ivfflat_search}"

export INSITUANN_CPU_FINE_THREADS="$CPU_FINE_THREADS"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$CPU_FINE_THREADS}"

validate_method() {
  local method="$1"
  case "$method" in
    numa_off|numa_on|numa_off_overlap|numa_on_overlap) ;;
    *)
      echo "[ERROR] unknown method: $method" >&2
      exit 1
      ;;
  esac
}

resolve_dataset() {
  local dataset="$1"
  case "$dataset" in
    sift)
      TARGET_DATASET="sift100m"
      TARGET_SYSTEM_DEFAULT="ivftensor-v3-u8-touched-pipeline"
      ;;
    deep)
      TARGET_DATASET="deep100m"
      TARGET_SYSTEM_DEFAULT="ivftensor-v3-touched-pipeline"
      ;;
    text)
      TARGET_DATASET="text100m"
      TARGET_SYSTEM_DEFAULT="ivftensor-v3-touched-pipeline"
      ;;
    spacev)
      TARGET_DATASET="spacev100m"
      TARGET_SYSTEM_DEFAULT="ivftensor-v3-u8-touched-pipeline"
      ;;
    *)
      echo "[ERROR] unsupported 100M dataset: $dataset" >&2
      echo "[HINT] valid datasets: sift deep text spacev" >&2
      exit 1
      ;;
  esac

  TARGET_SYSTEM="${TARGET_SYSTEM_OVERRIDE:-$TARGET_SYSTEM_DEFAULT}"

  OUT_DIR="tests/results/ivfflat_compare/100m/${dataset}"
  RAW_DIR="$OUT_DIR/raw_csv"
  PROCESSED_CSV="$OUT_DIR/processed_csv/ivfflat_methods_nlist${NLIST}.csv"
  FIGURE_DIR="$FIGURE_ROOT/${dataset}"
  PLOT_PREFIX="ivfflat_target_recall_throughput_nlist${NLIST}"
}

ensure_bin_is_fresh() {
  local bin="$1"
  if [[ ! -x "$bin" ]]; then
    echo "[ERROR] missing executable: $bin" >&2
    exit 1
  fi

  local latest_src
  latest_src="$(find cuda/search cuda/utils tests/benchmark/ivfflat_search -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.cpp' -o -name '*.h' \) \
    ! -path 'cuda/search/coarse/topk_reducer.cu' \
    ! -path 'cuda/search/coarse/topk_reducer.cuh' \
    -newer "$bin" -print -quit)"
  if [[ -n "$latest_src" ]]; then
    echo "[ERROR] $bin is older than source file: $latest_src" >&2
    exit 1
  fi
}

run_one() {
  local dataset="$1"
  local method="$2"
  local numa_policy="$method"
  local pipeline_mode="serial"

  case "$method" in
    numa_off_overlap)
      numa_policy="numa_off"
      pipeline_mode="overlap"
      ;;
    numa_on_overlap)
      numa_policy="numa_on"
      pipeline_mode="overlap"
      ;;
  esac

  local ts raw_csv log
  ts="$(date +%Y%m%d_%H%M%S)"
  raw_csv="$RAW_DIR/ivfflat_nlist${NLIST}_${method}_${ts}.csv"
  log="$RAW_DIR/ivfflat_nlist${NLIST}_${method}_${ts}.log"

  echo "[RUN] dataset=${dataset} size=${SIZE} method=${method} numa=${numa_policy} pipeline=${pipeline_mode}"
  echo "[PARAM] nlist=${NLIST} batches=${BATCHES} nprobes=${NPROBES} threads=${INSITUANN_CPU_FINE_THREADS}"
  echo "[RAW] ${raw_csv}"
  echo "[LOG] ${log}"

  local kmeans_arg1 kmeans_arg2
  if [[ "$TRAIN_STRATEGY" == "fast-ivf" || "$TRAIN_STRATEGY" == "fast_ivf" || "$TRAIN_STRATEGY" == "fastivf" ]]; then
    kmeans_arg1="$FAST_IVF_TRAIN_N"
    kmeans_arg2="$FINAL_ASSIGN"
  else
    # Non-fast strategies parse argv[6]/argv[7] as integer stage placeholders.
    # Full Lloyd ignores these values in the cache tag.
    kmeans_arg1="${KMEANS_STAGE1:-0}"
    kmeans_arg2="${KMEANS_STAGE2:-0}"
  fi

  env INSITUANN_IVFFLAT_METRICS_CSV="$raw_csv"     "$BIN"     "$dataset"     "$SIZE"     "$NLIST"     "$TOPK"     "$TRAIN_STRATEGY"     "$kmeans_arg1"     "$kmeans_arg2"     "$KMEANS_ITERS"     "$CLUSTER_MODE"     "$numa_policy"     "$BATCHES"     "$NPROBES"     "$pipeline_mode"     2>&1 | tee "$log"

  if [[ ! -s "$raw_csv" ]]; then
    echo "[WARN] missing raw csv: $raw_csv" >&2
    if rg -q "SIFTDataset|ClusterCache.*SIFT100M|ClusterCache.*SIFT1B" "$log" 2>/dev/null; then
      echo "[WARN] log suggests dataset mismatch while running dataset=${dataset}; inspect $log" >&2
    fi
    return 0
  fi
}

merge_and_plot_one() {
  local dataset="$1"

  rm -f "$PROCESSED_CSV"
  python3 tests/results/merge_ivfflat_100m_methods.py     --dataset "$dataset"     --raw-dir "$RAW_DIR"     --out "$PROCESSED_CSV"     --nlist "$NLIST"

  python3 tests/results/plot_ivfflat_100m_recall_throughput.py     --dataset "$TARGET_DATASET"     --processed "$PROCESSED_CSV"     --target "$TARGET_CSV"     --target-method "$TARGET_METHOD"     --target-system "$TARGET_SYSTEM"     --nlist "$NLIST"     --out-dir "$FIGURE_DIR"     --out-prefix "$PLOT_PREFIX"     --batches "$BATCHES"

  echo "[DONE] dataset=${dataset} out_dir=${OUT_DIR} figure_dir=${FIGURE_DIR}"
}

for dataset in "${DATASETS[@]}"; do
  resolve_dataset "$dataset"
  mkdir -p "$RAW_DIR" "$(dirname "$PROCESSED_CSV")" "$FIGURE_DIR"
  ensure_bin_is_fresh "$BIN"

  if [[ "$SKIP_RUN" != "1" ]]; then
    for method in $METHODS; do
      validate_method "$method"
      run_one "$dataset" "$method"
    done
  fi

  merge_and_plot_one "$dataset"
done
