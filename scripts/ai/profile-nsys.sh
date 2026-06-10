#!/usr/bin/env bash
set -u

REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null)"
if [[ -z "$REPO_ROOT" ]]; then
  echo "[profile-nsys] not inside a git repository" >&2
  exit 2
fi

usage() {
  cat <<'USAGE'
Usage:
  ./scripts/ai/profile-nsys.sh [options] <case-name> -- <command> [args...]

Runs Nsight Systems for an arbitrary command and writes a reproducible report
bundle under bishe/01_experiments/profiling/artifacts/nsys/.

Options:
  --out-root DIR       Output root directory
                       default: bishe/01_experiments/profiling/artifacts/nsys
  --trace LIST         nsys trace list, default: cuda,nvtx
  --capture-range ARG  nsys capture range, e.g. cudaProfilerApi or nvtx
  --extra "ARGS"       Extra raw arguments passed to nsys profile
  --sample ARG         nsys CPU sampling mode, default: none
  --no-sqlite          Skip nsys export --type sqlite
  --no-stats           Skip nsys stats text exports
  -h, --help           Show this help

Environment:
  NSYS_TRACE           Overrides --trace default
  NSYS_EXTRA_ARGS      Extra raw arguments passed to nsys profile
  NSYS_SAMPLE          Overrides --sample default
  NSYS_OUT_ROOT        Overrides output root

Examples:
  ./scripts/ai/profile-nsys.sh flash_kmeans -- \
    ./build/tests/unit/clustering/test_flash_kmeans_assign

  ./scripts/ai/profile-nsys.sh ivfpq_1m -- \
    ./build/tests/benchmark/ivfpq_search/test_ivfpq_search sift 1M 4096 10 100 100
USAGE
}

out_root="${NSYS_OUT_ROOT:-${REPO_ROOT}/bishe/01_experiments/profiling/artifacts/nsys}"
trace="${NSYS_TRACE:-cuda,nvtx}"
capture_range=""
sample="${NSYS_SAMPLE:-none}"
extra_args="${NSYS_EXTRA_ARGS:-}"
export_sqlite=1
export_stats=1
case_name=""
cmd=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-root)
      if [[ $# -lt 2 ]]; then usage >&2; exit 2; fi
      out_root="$2"
      shift 2
      ;;
    --trace)
      if [[ $# -lt 2 ]]; then usage >&2; exit 2; fi
      trace="$2"
      shift 2
      ;;
    --capture-range)
      if [[ $# -lt 2 ]]; then usage >&2; exit 2; fi
      capture_range="$2"
      shift 2
      ;;
    --sample)
      if [[ $# -lt 2 ]]; then usage >&2; exit 2; fi
      sample="$2"
      shift 2
      ;;
    --extra)
      if [[ $# -lt 2 ]]; then usage >&2; exit 2; fi
      extra_args="${extra_args} $2"
      shift 2
      ;;
    --no-sqlite)
      export_sqlite=0
      shift
      ;;
    --no-stats)
      export_stats=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      while [[ $# -gt 0 ]]; do
        cmd+=("$1")
        shift
      done
      ;;
    -*)
      usage >&2
      exit 2
      ;;
    *)
      if [[ -n "$case_name" ]]; then
        usage >&2
        exit 2
      fi
      case_name="$1"
      shift
      ;;
  esac
done

if [[ -z "$case_name" || "${#cmd[@]}" -eq 0 ]]; then
  usage >&2
  exit 2
fi

if ! command -v nsys >/dev/null 2>&1; then
  echo "[profile-nsys] nsys not found in PATH" >&2
  exit 127
fi

safe_case="$(printf '%s' "$case_name" | tr -cs 'A-Za-z0-9_.-' '_')"
stamp="$(date +%Y%m%d_%H%M%S)"
out_dir="${out_root}/${safe_case}_${stamp}"
report_prefix="${out_dir}/report"
stdout_log="${out_dir}/stdout.log"
manifest="${out_dir}/manifest.txt"

mkdir -p "$out_dir"

{
  echo "case=${case_name}"
  echo "repo=${REPO_ROOT}"
  echo "branch=$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || true)"
  echo "commit=$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || true)"
  echo "date=$(date -Is)"
  echo "cwd=$(pwd)"
  echo "nsys=$(command -v nsys)"
  nsys --version 2>&1 | sed 's/^/nsys_version=/'
  echo "trace=${trace}"
  echo "capture_range=${capture_range}"
  echo "sample=${sample}"
  echo "extra_args=${extra_args}"
  printf 'command='
  printf '%q ' "${cmd[@]}"
  echo
  echo
  echo "[git status --short]"
  git -C "$REPO_ROOT" status --short
} >"$manifest" 2>&1

echo "[profile-nsys] out_dir=${out_dir}"
echo "[profile-nsys] report=${report_prefix}.nsys-rep"
echo "[profile-nsys] command=${cmd[*]}"

profile_cmd=(
  nsys profile
  -o "$report_prefix"
  --trace "$trace"
  --sample "$sample"
  --force-overwrite true
)

if [[ -n "$capture_range" ]]; then
  profile_cmd+=(--capture-range "$capture_range")
fi

# shellcheck disable=SC2206
extra_array=($extra_args)
if [[ "${#extra_array[@]}" -gt 0 ]]; then
  profile_cmd+=("${extra_array[@]}")
fi

set +e
"${profile_cmd[@]}" "${cmd[@]}" >"$stdout_log" 2>&1
status=$?
set -e

if [[ "$status" -ne 0 ]]; then
  echo "[profile-nsys] FAIL status=${status}" >&2
  echo "[profile-nsys] stdout=${stdout_log}" >&2
  tail -n 80 "$stdout_log" >&2
  exit "$status"
fi

rep="${report_prefix}.nsys-rep"
if [[ ! -f "$rep" ]]; then
  echo "[profile-nsys] FAIL missing report: ${rep}" >&2
  echo "[profile-nsys] stdout=${stdout_log}" >&2
  tail -n 80 "$stdout_log" >&2
  exit 1
fi

if [[ "$export_stats" -eq 1 ]]; then
  nsys stats --force-export true --report nvtx_sum "$rep" >"${out_dir}/nsys.nvtx_sum.txt" 2>&1 || true
  nsys stats --force-export true --report cuda_gpu_kern_sum "$rep" >"${out_dir}/nsys.cuda_gpu_kern_sum.txt" 2>&1 || true
  nsys stats --force-export true --report cuda_api_sum "$rep" >"${out_dir}/nsys.cuda_api_sum.txt" 2>&1 || true
  nsys stats --force-export true --report osrt_sum "$rep" >"${out_dir}/nsys.osrt_sum.txt" 2>&1 || true
fi

if [[ "$export_sqlite" -eq 1 ]]; then
  nsys export --type sqlite --output "${out_dir}/report.sqlite" "$rep" \
    >"${out_dir}/nsys.export_sqlite.log" 2>&1 || true
fi

echo "[profile-nsys] PASS"
echo "[profile-nsys] out_dir=${out_dir}"
echo "[profile-nsys] report=${rep}"
echo "[profile-nsys] stdout=${stdout_log}"
echo "[profile-nsys] manifest=${manifest}"
