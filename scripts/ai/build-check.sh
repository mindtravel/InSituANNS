#!/usr/bin/env bash
set -u

REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null)"
if [[ -z "$REPO_ROOT" ]]; then
  echo "[build-check] not inside a git repository" >&2
  exit 2
fi
BUILD_DIR="${REPO_ROOT}/build"
LOG_DIR="${REPO_ROOT}/tests/build_logs"

usage() {
  cat <<'USAGE'
Usage:
  ./scripts/ai/build-check.sh [--configure] [--jobs N] <target> [target...]

Runs cmake build with full output captured to tests/build_logs/, then prints
only pass/fail and an error-focused summary.

Examples:
  ./scripts/ai/build-check.sh test_dataset_spec
  ./scripts/ai/build-check.sh --configure test_ivfflat_search_sift test_ivfflat_search_deep
USAGE
}

configure=0
jobs="${JOBS:-$(nproc)}"
targets=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --configure)
      configure=1
      shift
      ;;
    --jobs)
      if [[ $# -lt 2 ]]; then
        usage >&2
        exit 2
      fi
      jobs="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      while [[ $# -gt 0 ]]; do
        targets+=("$1")
        shift
      done
      ;;
    -*)
      usage >&2
      exit 2
      ;;
    *)
      targets+=("$1")
      shift
      ;;
  esac
done

if [[ "${#targets[@]}" -eq 0 ]]; then
  usage >&2
  exit 2
fi

mkdir -p "$LOG_DIR"
stamp="$(date +%Y%m%d_%H%M%S)"
safe_targets="$(printf '%s_' "${targets[@]}" | tr -cs 'A-Za-z0-9_.-' '_')"
log="${LOG_DIR}/build_${safe_targets}${stamp}.log"

{
  echo "[InSituANN build_check] repo=${REPO_ROOT}"
  echo "[InSituANN build_check] build=${BUILD_DIR}"
  echo "[InSituANN build_check] targets=${targets[*]}"
  echo "[InSituANN build_check] jobs=${jobs}"
  echo
  if [[ "$configure" -eq 1 ]]; then
    cmake -S "$REPO_ROOT" -B "$BUILD_DIR"
    echo
  fi
  cmake --build "$BUILD_DIR" --target "${targets[@]}" -j"$jobs"
} >"$log" 2>&1
status=$?

if [[ "$status" -eq 0 ]]; then
  echo "[InSituANN build_check] PASS targets=${targets[*]}"
  echo "[InSituANN build_check] log=${log}"
  exit 0
fi

echo "[InSituANN build_check] FAIL status=${status} targets=${targets[*]}" >&2
echo "[InSituANN build_check] log=${log}" >&2
echo "[InSituANN build_check] error summary:" >&2
grep -nEi "error:|fatal error|undefined reference|collect2: error|gmake\\[[0-9]+\\]: \\*\\*\\*|ninja: build stopped|CMake Error" "$log" | tail -n 80 >&2
exit "$status"
