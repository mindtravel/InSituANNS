#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
source "$ROOT/scripts/env/activate_insituann_conda.sh"

OUT_DIR="${OUT_DIR:-tests/results/update_workload/sift1b_random_u8_paper}"
BASE_N="${BASE_N:-1000000000}"
TOPK="${TOPK:-10}"
GT_POOL_K="${GT_POOL_K:-1000}"
TIMEPOINTS="${TIMEPOINTS:-0,1,2,3}"
INSERT_COUNTS="${INSERT_COUNTS:-0,10000000,50000000,100000000}"
DELETE_COUNTS="${DELETE_COUNTS:-0,10000000,50000000,100000000}"
SEED="${SEED:-20260531}"
CHUNK="${CHUNK:-1000000}"

python scripts/update_workload/build_update_overlay_workload.py \
  --dataset sift1b \
  --base-n "$BASE_N" \
  --query "$INSITUANN_SIFT_QUERY" \
  --static-gt "$INSITUANN_SIFT_GT_1B" \
  --out-dir "$OUT_DIR" \
  --topk "$TOPK" \
  --gt-pool-k "$GT_POOL_K" \
  --timepoints "$TIMEPOINTS" \
  --insert-counts "$INSERT_COUNTS" \
  --delete-counts "$DELETE_COUNTS" \
  --seed "$SEED" \
  --chunk "$CHUNK"
