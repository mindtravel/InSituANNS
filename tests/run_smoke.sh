#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${REPO_ROOT}/build"

usage() {
  cat <<'USAGE'
Usage:
  ./tests/run_smoke.sh [--list] [--build-only]

Builds and runs the lightweight smoke test group. Smoke tests should be fast,
avoid 100M datasets, and fail early when the CUDA/RAPIDS/test environment is
broken.

Environment:
  JOBS=<n>  Override build parallelism. Default: nproc.
USAGE
}

list_only=0
build_only=0

for arg in "$@"; do
  case "$arg" in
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

targets=(
  test_print_cuda
  test_smoke_config
  test_raft_include
  test_raft_stream
)

source "${REPO_ROOT}/scripts/env/activate_insituann_conda.sh"
source "${REPO_ROOT}/scripts/env/configure_insituann_build.sh"

cd "$REPO_ROOT"
configure_insituann_build "$REPO_ROOT" "$BUILD_DIR"

echo "========================================"
echo "[InSituANN smoke] build target(s): ${targets[*]}"
echo "========================================"
cmake --build "$BUILD_DIR" --target "${targets[@]}" -j"${JOBS:-$(nproc)}"

echo "========================================"
echo "[InSituANN smoke] selected CTest entries"
echo "========================================"
ctest --test-dir "$BUILD_DIR" -N -L smoke

if [[ "$list_only" -eq 1 || "$build_only" -eq 1 ]]; then
  exit 0
fi

echo "========================================"
echo "[InSituANN smoke] run"
echo "========================================"
ctest --test-dir "$BUILD_DIR" -L smoke --output-on-failure --timeout 120
