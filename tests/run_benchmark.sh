#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${REPO_ROOT}/build"
BIN="${BUILD_DIR}/tests/benchmark/ivfflat_search/test_ivfflat_search"

usage() {
  cat <<'USAGE'
Usage:
  ./tests/run_benchmark.sh [all|sift|deep|text] [--list] [--build-only]

Builds the unified IVF-Flat benchmark target and runs it with an explicit dataset arg.

Environment:
  JOBS=<n>  Override build parallelism. Default: nproc.
USAGE
}

dataset="all"
list_only=0
build_only=0

for arg in "$@"; do
  case "$arg" in
    all|sift|deep|text)
      dataset="$arg"
      ;;
    --list)
      list_only=1
      ;;
    --build-only)
      build_only=1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      usage >&2
      exit 2
      ;;
  esac
done

case "$dataset" in
  all) datasets=(sift deep text) ;;
  *) datasets=("$dataset") ;;
esac

source "${REPO_ROOT}/scripts/env/activate_insituann_conda.sh"
source "${REPO_ROOT}/scripts/env/configure_insituann_build.sh"

cd "$REPO_ROOT"
configure_insituann_build "$REPO_ROOT" "$BUILD_DIR"

echo "========================================"
echo "[InSituANN benchmark] build target: test_ivfflat_search"
echo "========================================"
cmake --build "$BUILD_DIR" --target test_ivfflat_search -j"${JOBS:-$(nproc)}"

echo "========================================"
echo "[InSituANN benchmark] selected commands"
echo "========================================"
for ds in "${datasets[@]}"; do
  echo "$BIN $ds 100M"
done

if [[ "$list_only" -eq 1 || "$build_only" -eq 1 ]]; then
  exit 0
fi

echo "========================================"
echo "[InSituANN benchmark] run"
echo "========================================"
for ds in "${datasets[@]}"; do
  "$BIN" "$ds" 100M
done
