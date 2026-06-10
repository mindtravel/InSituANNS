#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

SIFT_SIZE="${SIFT_SIZE:-100M}"
NLIST="${NLIST:-131072}"
TOPK="${TOPK:-10}"
TRAIN_STRATEGY="${TRAIN_STRATEGY:-fast-ivf}"
FAST_IVF_TRAIN_N="${FAST_IVF_TRAIN_N:-50000000}"
FINAL_ASSIGN="${FINAL_ASSIGN:-exact}"
KMEANS_ITERS="${KMEANS_ITERS:-10}"
CLUSTER_MODE="${CLUSTER_MODE:-0}"
NUMA_POLICY="${NUMA_POLICY:-numa_on}"
TILE_SIZES="${TILE_SIZES:-1024,2048,4096,8192}"
BATCHES="${BATCHES:-8,32}"
NPROBES="${NPROBES:-64,128,256}"
CPU_FINE_THREADS="${CPU_FINE_THREADS:-64}"
OUT_DIR="${OUT_DIR:-tests/results/coarse_tile_topk_sift100m}"
FIGURE_DIR="${FIGURE_DIR:-tests/results/figures}"
BIN="${BIN:-./build/tests/benchmark/ivfflat_search/test_ivfflat_search}"
METRICS_CSV="ivfflat_search_sift_${SIFT_SIZE}_metrics.csv"
SUMMARY_CSV="$OUT_DIR/coarse_tile_topk_sift100m_summary.csv"

export INSITUANN_CPU_FINE_THREADS="$CPU_FINE_THREADS"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$CPU_FINE_THREADS}"

mkdir -p "$OUT_DIR" "$FIGURE_DIR"
printf 'tile_size,batch_size,n_probes,recall,qps,gpu_ms,stage_total_ms,coarse_search_ms,coarse_gemm_ms,coarse_topk_ms,coarse_d2h_ms,cpu_fine_ms,probe_metadata_ms,csv\n' > "$SUMMARY_CSV"

IFS=',' read -r -a TILE_ARRAY <<< "$TILE_SIZES"
for tile in "${TILE_ARRAY[@]}"; do
  tile="${tile//[[:space:]]/}"
  [[ -n "$tile" ]] || continue
  echo "[CONFIGURE] tile_size=$tile"
  cmake -S . -B build -DINSITUANN_COARSE_L2_TILE_TOPK_TILE_SIZE="$tile"
  echo "[BUILD] test_ivfflat_search"
  cmake --build build --target test_ivfflat_search -- -j8

  rm -f "$METRICS_CSV"
  log="$OUT_DIR/tile${tile}.log"
  dst="$OUT_DIR/ivfflat_search_sift_${SIFT_SIZE}_${NUMA_POLICY}_tile${tile}.csv"
  echo "[RUN] tile_size=$tile batches=$BATCHES nprobes=$NPROBES"
  env INSITUANN_IVFFLAT_METRICS_CSV="$METRICS_CSV" \
    "$BIN" \
    sift \
    "$SIFT_SIZE" \
    "$NLIST" \
    "$TOPK" \
    "$TRAIN_STRATEGY" \
    "$FAST_IVF_TRAIN_N" \
    "$FINAL_ASSIGN" \
    "$KMEANS_ITERS" \
    "$CLUSTER_MODE" \
    "$NUMA_POLICY" \
    "$BATCHES" \
    "$NPROBES" \
    2>&1 | tee "$log"

  if [[ ! -s "$METRICS_CSV" ]]; then
    echo "[ERROR] missing metrics csv: $METRICS_CSV" >&2
    exit 1
  fi
  mv "$METRICS_CSV" "$dst"

  TILE_SIZE="$tile" SRC_CSV="$dst" SUMMARY_CSV="$SUMMARY_CSV" python3 tests/results/summarize_coarse_tile_topk_one.py
  echo "[CSV] $dst"
done

python3 tests/results/plot_coarse_tile_topk_sift100m.py \
  --input "$SUMMARY_CSV" \
  --out-dir "$FIGURE_DIR"

echo "[DONE] summary: $SUMMARY_CSV"
echo "[DONE] figures: $FIGURE_DIR"
