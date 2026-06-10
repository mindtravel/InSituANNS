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
NQUERY="${NQUERY:-10000}"
TRAIN_STRATEGY="${TRAIN_STRATEGY:-full}"
FAST_IVF_TRAIN_N="${FAST_IVF_TRAIN_N:-50000000}"
FINAL_ASSIGN="${FINAL_ASSIGN:-exact}"
KMEANS_ITERS="${KMEANS_ITERS:-10}"
CLUSTER_MODE="${CLUSTER_MODE:-0}"
BATCHES="${BATCHES:-8,32,256,2048}"
NPROBES="${NPROBES:-1,2,4,8,12,16,24,32,48,64,80,96,112,128,160,192,224,256,320,384,448,512}"
METHODS="${METHODS:-auto overlap}"
NLIST_OVERRIDE="${NLIST:-}"
PQ_M_OVERRIDE="${PQ_M:-}"
TARGET_CSV="${TARGET_CSV:-tests/results/target/fulltrain100m_latest_all_results.csv}"
TARGET_METHOD="${TARGET_METHOD:-PQ-GPU}"
TARGET_SYSTEM="${TARGET_SYSTEM:-}"
FIGURE_ROOT="${FIGURE_ROOT:-tests/results/figures/ivfpq_compare/100m}"
SKIP_RUN="${SKIP_RUN:-0}"
SKIP_CPU_BASELINE="${SKIP_CPU_BASELINE:-1}"
BIN_ROOT="${BIN_ROOT:-./build/tests/benchmark/ivfpq_search}"

export INSITUANN_BATCH_SIZE_LIST="$BATCHES"
export INSITUANN_NPROBE_LIST="$NPROBES"
export INSITUANN_SKIP_CPU_BASELINE="$SKIP_CPU_BASELINE"

safe_method_name() {
  local method="$1"
  method="${method//[^A-Za-z0-9_.-]/_}"
  if [[ -z "$method" ]]; then
    method="default"
  fi
  printf "%s" "$method"
}

validate_method() {
  local method="$1"
  case "$method" in
    ""|*[!A-Za-z0-9_.-]*)
      echo "[ERROR] unsupported IVFPQ method name: $method" >&2
      echo "[HINT] use 'default' or an RPQ combo name with only letters, digits, underscore, dash, or dot" >&2
      exit 1
      ;;
  esac
}

resolve_dataset() {
  local dataset="$1"
  case "$dataset" in
    sift|deep|text|spacev)
      BIN="${BIN:-$BIN_ROOT/test_ivfpq_search}"
      TARGET_DATASET="${dataset}100m"
      ;;
    *)
      echo "[ERROR] unsupported 100M IVFPQ dataset: $dataset" >&2
      echo "[HINT] valid datasets: sift deep text spacev" >&2
      exit 1
      ;;
  esac

  case "$dataset" in
    sift)
      DATASET_DEFAULT_NLIST=131072
      DATASET_DEFAULT_PQ_M=32
      ;;
    deep)
      DATASET_DEFAULT_NLIST=131072
      DATASET_DEFAULT_PQ_M=32
      ;;
    text)
      DATASET_DEFAULT_NLIST=131072
      DATASET_DEFAULT_PQ_M=25
      ;;
    spacev)
      DATASET_DEFAULT_NLIST=131072
      DATASET_DEFAULT_PQ_M=50
      ;;
  esac
  NLIST="${NLIST_OVERRIDE:-$DATASET_DEFAULT_NLIST}"
  PQ_M="${PQ_M_OVERRIDE:-$DATASET_DEFAULT_PQ_M}"

  OUT_DIR="tests/results/ivfpq_compare/100m/${dataset}"
  RAW_DIR="$OUT_DIR/raw_csv"
  PROCESSED_CSV="$OUT_DIR/processed_csv/ivfpq_methods_nlist${NLIST}.csv"
  IVFFLAT_PROCESSED_PATH="${IVFFLAT_PROCESSED:-tests/results/ivfflat_compare/100m/${dataset}/processed_csv/ivfflat_methods_nlist${NLIST}.csv}"
  FIGURE_DIR="$FIGURE_ROOT/${dataset}"
  PLOT_PREFIX="ivfpq_target_ivfflat_recall_throughput_nlist${NLIST}"
}

ensure_bin_is_fresh() {
  local bin="$1"
  if [[ ! -x "$bin" ]]; then
    echo "[ERROR] missing executable: $bin" >&2
    exit 1
  fi

  local latest_src
  latest_src="$(find cuda/search cuda/utils tests/benchmark/ivfpq_search -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.cpp' -o -name '*.h' \) \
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
  local safe_method
  safe_method="$(safe_method_name "$method")"

  local ts raw_csv log
  ts="$(date +%Y%m%d_%H%M%S)"
  raw_csv="$RAW_DIR/ivfpq_nlist${NLIST}_${safe_method}_${ts}.csv"
  log="$RAW_DIR/ivfpq_nlist${NLIST}_${safe_method}_${ts}.log"

  echo "[RUN] dataset=${dataset} size=${SIZE} method=${method}"
  echo "[PARAM] nlist=${NLIST} pq_m=${PQ_M} topk=${TOPK} nq=${NQUERY} train=${TRAIN_STRATEGY}/${FAST_IVF_TRAIN_N}/${FINAL_ASSIGN} iters=${KMEANS_ITERS} cluster=${CLUSTER_MODE} batches=${BATCHES} nprobes=${NPROBES}"
  echo "[RAW] ${raw_csv}"
  echo "[LOG] ${log}"

  rm -f "$raw_csv"

  local kmeans_arg1 kmeans_arg2
  if [[ "$TRAIN_STRATEGY" == "fast-ivf" || "$TRAIN_STRATEGY" == "fast_ivf" || "$TRAIN_STRATEGY" == "fastivf" ]]; then
    kmeans_arg1="$FAST_IVF_TRAIN_N"
    kmeans_arg2="$FINAL_ASSIGN"
  else
    # Non-fast strategies parse the next two kmeans args as integer stage placeholders.
    # Full Lloyd ignores these values in the cache tag.
    kmeans_arg1="${KMEANS_STAGE1:-0}"
    kmeans_arg2="${KMEANS_STAGE2:-0}"
  fi

  if [[ "$method" == "default" ]]; then
    env -u INSITUANN_RPQ_SWEEP -u INSITUANN_RPQ_COMBO_LIST \
      INSITUANN_RESIDUAL_PQ_GPU=1 \
      INSITUANN_IVFPQ_PQ_M="$PQ_M" \
      INSITUANN_IVFPQ_METRICS_CSV="$raw_csv" \
      INSITUANN_SKIP_CPU_BASELINE="$SKIP_CPU_BASELINE" \
      "$BIN" "$dataset" "$SIZE" "$NLIST" "$TOPK" "$NQUERY" "$TRAIN_STRATEGY" "$kmeans_arg1" "$kmeans_arg2" "$KMEANS_ITERS" "$CLUSTER_MODE" 2>&1 | tee "$log"
  else
    env INSITUANN_IVFPQ_METRICS_CSV="$raw_csv" \
      INSITUANN_RESIDUAL_PQ_GPU=1 \
      INSITUANN_IVFPQ_PQ_M="$PQ_M" \
      INSITUANN_SKIP_CPU_BASELINE="$SKIP_CPU_BASELINE" \
      INSITUANN_RPQ_SWEEP=1 INSITUANN_RPQ_COMBO_LIST="$method" \
      "$BIN" "$dataset" "$SIZE" "$NLIST" "$TOPK" "$NQUERY" "$TRAIN_STRATEGY" "$kmeans_arg1" "$kmeans_arg2" "$KMEANS_ITERS" "$CLUSTER_MODE" 2>&1 | tee "$log"
  fi

  if [[ ! -s "$raw_csv" ]]; then
    echo "[WARN] missing IVFPQ raw csv: $raw_csv" >&2
    return 0
  fi
}

merge_and_plot_one() {
  local dataset="$1"

  rm -f "$PROCESSED_CSV"
  python3 tests/results/merge_ivfpq_100m_methods.py \
    --raw-dir "$RAW_DIR" \
    --out "$PROCESSED_CSV" \
    --nlist "$NLIST" \
    --methods "$(echo "$METHODS" | tr ' ' ',')"

  python3 tests/results/plot_ivfpq_100m_recall_throughput.py \
    --dataset "$TARGET_DATASET" \
    --processed "$PROCESSED_CSV" \
    --target "$TARGET_CSV" \
    --target-method "$TARGET_METHOD" \
    --target-system "$TARGET_SYSTEM" \
    --ivfflat-processed "$IVFFLAT_PROCESSED_PATH" \
    --nlist "$NLIST" \
    --out-dir "$FIGURE_DIR" \
    --out-prefix "$PLOT_PREFIX" \
    --batches "$BATCHES"

  echo "[DONE] dataset=${dataset} out_dir=${OUT_DIR} figure_dir=${FIGURE_DIR}"
}

for dataset in "${DATASETS[@]}"; do
  unset BIN
  resolve_dataset "$dataset"
  mkdir -p "$RAW_DIR" "$(dirname "$PROCESSED_CSV")" "$FIGURE_DIR"

  if [[ "$SKIP_RUN" != "1" ]]; then
    ensure_bin_is_fresh "$BIN"
    for method in $METHODS; do
      validate_method "$method"
      run_one "$dataset" "$method"
    done
  fi

  merge_and_plot_one "$dataset"
done
