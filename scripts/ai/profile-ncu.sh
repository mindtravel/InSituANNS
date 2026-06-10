#!/usr/bin/env bash
set -u

REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null)"
if [[ -z "$REPO_ROOT" ]]; then
  echo "[profile-ncu] not inside a git repository" >&2
  exit 2
fi

usage() {
  cat <<'USAGE'
Usage:
  ./scripts/ai/profile-ncu.sh [options] <case-name> -- <command> [args...]

Runs Nsight Compute for a focused kernel benchmark and writes a reproducible
report bundle under bishe/01_experiments/profiling/artifacts/ncu/.

Options:
  --out-root DIR          Output root directory
                          default: bishe/01_experiments/profiling/artifacts/ncu
  --kernel-name REGEX     Kernel name regex passed to --kernel-name
  --launch-skip N         Skip first N matching kernel launches, default: 0
  --launch-count N        Profile N matching kernel launches, default: 1
  --set NAME              NCU section set, default: unset
  --section NAME          Add explicit NCU section; may be repeated
  --extra "ARGS"          Extra raw arguments passed to ncu
  --target-processes ARG  NCU target processes, default: application-only
  --no-replay             Use --replay-mode disabled
  -h, --help              Show this help

Environment:
  NCU_OUT_ROOT            Overrides --out-root default
  NCU_KERNEL_NAME         Overrides --kernel-name
  NCU_LAUNCH_SKIP         Overrides --launch-skip
  NCU_LAUNCH_COUNT        Overrides --launch-count
  NCU_SET                 Default NCU section set when --section is not used
  NCU_EXTRA_ARGS          Extra raw arguments passed to ncu

Examples:
  ./scripts/ai/profile-ncu.sh --kernel-name 'Kernel' \
    flash_kmeans_v6 -- \
    ./build/tests/unit/clustering/test_flash_kmeans_assign \
      --bench-flash-only 32768 131072 128 6 5 256 32 2 32768 8

  ./scripts/ai/profile-ncu.sh --section SpeedOfLight --section MemoryWorkloadAnalysis \
    --kernel-name 'Kernel' flash_kmeans_v6 -- <command>
USAGE
}

out_root="${NCU_OUT_ROOT:-${REPO_ROOT}/bishe/01_experiments/profiling/artifacts/ncu}"
kernel_name="${NCU_KERNEL_NAME:-}"
launch_skip="${NCU_LAUNCH_SKIP:-0}"
launch_count="${NCU_LAUNCH_COUNT:-1}"
section_set="${NCU_SET:-}"
extra_args="${NCU_EXTRA_ARGS:-}"
target_processes="${NCU_TARGET_PROCESSES:-application-only}"
replay_disabled=0
sections=()
case_name=""
cmd=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-root)
      if [[ $# -lt 2 ]]; then usage >&2; exit 2; fi
      out_root="$2"
      shift 2
      ;;
    --kernel-name)
      if [[ $# -lt 2 ]]; then usage >&2; exit 2; fi
      kernel_name="$2"
      shift 2
      ;;
    --launch-skip)
      if [[ $# -lt 2 ]]; then usage >&2; exit 2; fi
      launch_skip="$2"
      shift 2
      ;;
    --launch-count)
      if [[ $# -lt 2 ]]; then usage >&2; exit 2; fi
      launch_count="$2"
      shift 2
      ;;
    --set)
      if [[ $# -lt 2 ]]; then usage >&2; exit 2; fi
      section_set="$2"
      shift 2
      ;;
    --section)
      if [[ $# -lt 2 ]]; then usage >&2; exit 2; fi
      sections+=("$2")
      shift 2
      ;;
    --extra)
      if [[ $# -lt 2 ]]; then usage >&2; exit 2; fi
      extra_args="${extra_args} $2"
      shift 2
      ;;
    --target-processes)
      if [[ $# -lt 2 ]]; then usage >&2; exit 2; fi
      target_processes="$2"
      shift 2
      ;;
    --no-replay)
      replay_disabled=1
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

if ! command -v ncu >/dev/null 2>&1; then
  echo "[profile-ncu] ncu not found in PATH" >&2
  exit 127
fi

safe_case="$(printf '%s' "$case_name" | tr -cs 'A-Za-z0-9_.-' '_')"
stamp="$(date +%Y%m%d_%H%M%S)"
out_dir="${out_root}/${safe_case}_${stamp}"
report_prefix="${out_dir}/report"
stdout_log="${out_dir}/stdout.log"
manifest="${out_dir}/manifest.txt"
summary_txt="${out_dir}/ncu.details.txt"
details_txt="${out_dir}/ncu.details.txt"
raw_txt="${out_dir}/ncu.raw.txt"

mkdir -p "$out_dir"

{
  echo "case=${case_name}"
  echo "repo=${REPO_ROOT}"
  echo "branch=$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || true)"
  echo "commit=$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || true)"
  echo "date=$(date -Is)"
  echo "cwd=$(pwd)"
  echo "ncu=$(command -v ncu)"
  ncu --version 2>&1 | sed 's/^/ncu_version=/'
  echo "kernel_name=${kernel_name}"
  echo "launch_skip=${launch_skip}"
  echo "launch_count=${launch_count}"
  echo "set=${section_set}"
  echo "sections=${sections[*]}"
  echo "target_processes=${target_processes}"
  echo "extra_args=${extra_args}"
  printf 'command='
  printf '%q ' "${cmd[@]}"
  echo
  echo
  echo "[git status --short]"
  git -C "$REPO_ROOT" status --short
} >"$manifest" 2>&1

echo "[profile-ncu] out_dir=${out_dir}"
echo "[profile-ncu] report=${report_prefix}.ncu-rep"
echo "[profile-ncu] command=${cmd[*]}"

profile_cmd=(
  ncu
  --target-processes "$target_processes"
  --launch-skip "$launch_skip"
  --launch-count "$launch_count"
  --import-source no
  --force-overwrite
  --export "$report_prefix"
)

if [[ -n "$kernel_name" ]]; then
  profile_cmd+=(--kernel-name "$kernel_name")
fi

if [[ "${#sections[@]}" -gt 0 ]]; then
  for section in "${sections[@]}"; do
    profile_cmd+=(--section "$section")
  done
elif [[ -n "$section_set" ]]; then
  profile_cmd+=(--set "$section_set")
else
  profile_cmd+=(--section SpeedOfLight)
fi

if [[ "$replay_disabled" -eq 1 ]]; then
  profile_cmd+=(--replay-mode disabled)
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
  echo "[profile-ncu] FAIL status=${status}" >&2
  echo "[profile-ncu] stdout=${stdout_log}" >&2
  tail -n 120 "$stdout_log" >&2
  exit "$status"
fi

rep="${report_prefix}.ncu-rep"
if [[ ! -f "$rep" ]]; then
  echo "[profile-ncu] FAIL missing report: ${rep}" >&2
  echo "[profile-ncu] stdout=${stdout_log}" >&2
  tail -n 120 "$stdout_log" >&2
  exit 1
fi

ncu --import "$rep" --page details >"$details_txt" 2>&1 || true
ncu --import "$rep" --page raw >"$raw_txt" 2>&1 || true

echo "[profile-ncu] PASS"
echo "[profile-ncu] out_dir=${out_dir}"
echo "[profile-ncu] report=${rep}"
echo "[profile-ncu] stdout=${stdout_log}"
echo "[profile-ncu] details=${details_txt}"
echo "[profile-ncu] raw=${raw_txt}"
echo "[profile-ncu] manifest=${manifest}"
