#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${REPO_ROOT}/build"
OUT_ROOT="${INSITUANN_BENCHMARK_OUT_DIR:-${REPO_ROOT}/tests/benchmark_results}"

usage() {
  cat <<'USAGE'
Usage:
  ./tests/run_experiment.sh [all]
  ./tests/run_experiment.sh list
  ./tests/run_experiment.sh --build-only
  ./tests/run_experiment.sh ablation [combo]
  ./tests/run_experiment.sh nlist
  ./tests/run_experiment.sh thread [profile]
  ./tests/run_experiment.sh pq [dataset] [size] [n_clusters] [topk] [n_query] [batch_size]

Experiment benchmarks are registered in CTest as benchmark_experiment;experiment and
disabled by default. This script is the explicit tests entry point.

Environment:
  JOBS=<n>                         Override build parallelism. Default: nproc.
  INSITUANN_BENCHMARK_OUT_DIR=<p>  Override output root. Default: tests/benchmark_results.
USAGE
}

build_all_targets() {
  setup_build_env
  build_target test_ivf_sift_ablation
  build_target test_ivf_sift_nlist
  build_target test_ivf_sift_thread_ablation
  build_target test_ivfpq_search
}

run_all() {
  run_ablation all
  run_nlist
  run_thread all
  run_pq sift 100M 131072 10
}

list_experiments() {
  cat <<'LIST'
Available experiment benchmarks:
  ablation [combo]              SIFT100M CPU fine combo ablation
  nlist                         SIFT100M nlist sensitivity
  thread [profile]              SIFT100M thread/NUMA ablation
  pq [dataset] [size] [n_clusters] [topk] [n_query] [batch_size]
                                  PQ benchmark target for sift/deep/text/spacev

Inspect CTest index:
  ctest --test-dir build -N -L benchmark_experiment
LIST
}

setup_build_env() {
  source "${REPO_ROOT}/scripts/env/activate_insituann_conda.sh"
  source "${REPO_ROOT}/scripts/env/configure_insituann_build.sh"
  cd "$REPO_ROOT"
  configure_insituann_build "$REPO_ROOT" "$BUILD_DIR"
}

build_target() {
  local target="$1"
  echo "========================================"
  echo "[InSituANN experiment] build target: ${target}"
  echo "========================================"
  cmake --build "$BUILD_DIR" --target "$target" -j"${JOBS:-$(nproc)}"
}

archive_csv() {
  local csv_src="$1"
  local csv_dst="$2"
  local latest_dst="$3"
  if [[ -f "$csv_src" ]]; then
    cp "$csv_src" "$csv_dst"
    cp "$csv_src" "$latest_dst"
    echo "[InSituANN experiment] csv=${csv_dst}"
  else
    echo "[InSituANN experiment] csv not found: ${csv_src}" >&2
  fi
}

run_with_log() {
  local log="$1"
  shift
  echo "========================================" | tee "$log"
  echo "[InSituANN experiment] repo=${REPO_ROOT}" | tee -a "$log"
  echo "[InSituANN experiment] log=${log}" | tee -a "$log"
  echo "[InSituANN experiment] command=$*" | tee -a "$log"
  echo "========================================" | tee -a "$log"
  "$@" 2>&1 | tee -a "$log"
}

run_ablation() {
  local combo="${1:-all}"
  case "$combo" in
    all|fp32_avx_cluster_dynamic|fp32_avx_cluster_dynamic_numa|fp32_scalar_cluster_dynamic|fp32_aosoa_cluster_dynamic|fp32_aosoa_v1_cluster_dynamic|u8_cluster_dynamic|u8_cluster_dynamic_numa) ;;
    *)
      echo "invalid fine combo: ${combo}" >&2
      exit 2
      ;;
  esac

  local target="test_ivf_sift_ablation"
  local bin="${BUILD_DIR}/tests/experiment/ivf_search/${target}"
  local out_dir="${OUT_ROOT}/sift_ablation"
  local stamp
  stamp="$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$out_dir"

  setup_build_env
  build_target "$target"
  run_with_log "${out_dir}/SIFT_100M_ablation_${combo}_${stamp}.log" "$bin" "$combo"
  archive_csv "ivfflat_search_sift_ablation_100M_metrics.csv" \
    "${out_dir}/SIFT_100M_ablation_${combo}_${stamp}.csv" \
    "${out_dir}/SIFT_100M_ablation_${combo}_latest.csv"
}

run_nlist() {
  local target="test_ivf_sift_nlist"
  local bin="${BUILD_DIR}/tests/experiment/ivf_search/${target}"
  local out_dir="${OUT_ROOT}/sift_nlist"
  local stamp
  stamp="$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$out_dir"

  setup_build_env
  build_target "$target"
  run_with_log "${out_dir}/SIFT_100M_nlist_sweep_${stamp}.log" "$bin"
  archive_csv "ivfflat_search_sift_nlist_100M_metrics.csv" \
    "${out_dir}/SIFT_100M_nlist_sweep_${stamp}.csv" \
    "${out_dir}/SIFT_100M_nlist_sweep_latest.csv"
}

run_thread() {
  local profile="${1:-all}"
  local target="test_ivf_sift_thread_ablation"
  local bin="${BUILD_DIR}/tests/experiment/ivf_search/${target}"
  local out_dir="${OUT_ROOT}/sift_thread_ablation"
  local stamp
  stamp="$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$out_dir"

  setup_build_env
  build_target "$target"
  run_with_log "${out_dir}/SIFT_100M_thread_ablation_${profile}_${stamp}.log" "$bin" "$profile"
  archive_csv "ivfflat_search_sift_thread_ablation_100M_metrics.csv" \
    "${out_dir}/SIFT_100M_thread_ablation_${profile}_${stamp}.csv" \
    "${out_dir}/SIFT_100M_thread_ablation_${profile}_latest.csv"
}

run_pq() {
  local dataset="${1:-sift}"
  local size="${2:-100M}"
  local n_clusters="${3:-131072}"
  local topk="${4:-10}"
  local n_query="${5:-2000}"
  local batch_size="${6:-${n_query}}"
  case "$dataset" in
    sift|deep|text|spacev) ;;
    *)
      # Backward compatibility: pq 100M 131072 10 2000 2000 means sift 100M ...
      batch_size="${5:-${4:-2000}}"
      n_query="${4:-2000}"
      topk="${3:-10}"
      n_clusters="${2:-131072}"
      size="$dataset"
      dataset="sift"
      ;;
  esac
  local target="test_ivfpq_search"
  local bin="${BUILD_DIR}/tests/benchmark/ivfpq_search/${target}"
  local out_dir="${OUT_ROOT}/${dataset}_pq"
  local stamp csv
  stamp="$(date +%Y%m%d_%H%M%S)"
  csv="${out_dir}/${dataset}_${size}_pq_${stamp}.csv"
  mkdir -p "$out_dir"

  setup_build_env
  build_target "$target"
  run_with_log "${out_dir}/${dataset}_${size}_pq_${stamp}.log" \
    env INSITUANN_IVFPQ_METRICS_CSV="$csv" \
    "$bin" "$dataset" "$size" "$n_clusters" "$topk" "$n_query" "$batch_size"
  if [[ -f "$csv" ]]; then
    cp "$csv" "${out_dir}/${dataset}_${size}_pq_latest.csv"
    echo "[InSituANN experiment] csv=${csv}"
  else
    echo "[InSituANN experiment] csv not found: ${csv}" >&2
  fi
}

cmd="${1:-all}"
shift || true

case "$cmd" in
  all)
    run_all
    ;;
  --build-only|build-only)
    build_all_targets
    ;;
  list|-l|--list)
    list_experiments
    ;;
  ablation)
    run_ablation "$@"
    ;;
  nlist)
    run_nlist "$@"
    ;;
  thread)
    run_thread "$@"
    ;;
  pq)
    run_pq "$@"
    ;;
  -h|--help|help)
    usage
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
