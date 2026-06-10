#!/usr/bin/env bash
set -u

REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null)"
if [[ -z "$REPO_ROOT" ]]; then
  echo "[diff-summary] not inside a git repository" >&2
  exit 2
fi

cd "$REPO_ROOT"

usage() {
  cat <<'USAGE'
Usage:
  ./scripts/ai/diff-summary.sh [--cached] [--base REF]

Summarizes local changes without printing full diffs.

Options:
  --cached    Summarize staged changes only.
  --base REF  Compare working tree against REF instead of the index.

Output:
  - git status summary
  - diff stat
  - changed files grouped by top-level area
  - whitespace check result
  - recent build-check log hint
USAGE
}

cached=0
base_ref=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cached)
      cached=1
      shift
      ;;
    --base)
      if [[ $# -lt 2 ]]; then
        usage >&2
        exit 2
      fi
      base_ref="$2"
      shift 2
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

diff_args=()
name_args=()
check_args=()
if [[ -n "$base_ref" ]]; then
  diff_args=("$base_ref")
  name_args=("$base_ref")
  check_args=("$base_ref")
elif [[ "$cached" -eq 1 ]]; then
  diff_args=("--cached")
  name_args=("--cached")
  check_args=("--cached")
fi

echo "========================================"
echo "[diff-summary] status"
echo "========================================"
git status --short

echo
echo "========================================"
echo "[diff-summary] stat"
echo "========================================"
git diff --stat "${diff_args[@]}"

mapfile -t files < <(git diff --name-only "${name_args[@]}")
if [[ "$cached" -eq 0 && -z "$base_ref" ]]; then
  while IFS= read -r file; do
    files+=("$file")
  done < <(git ls-files --others --exclude-standard)
fi

echo
echo "========================================"
echo "[diff-summary] files by area"
echo "========================================"
if [[ "${#files[@]}" -eq 0 ]]; then
  echo "No changed files."
else
  printf '%s\n' "${files[@]}" | awk '
    function area(path) {
      split(path, parts, "/")
      if (parts[1] == "tests") return "tests"
      if (parts[1] == "software_testing") return "software_testing"
      if (parts[1] == "bishe") return "bishe"
      if (parts[1] == "docs") return "docs"
      if (parts[1] == "cmake") return "cmake"
      if (parts[1] == "cuda") return "cuda"
      if (parts[1] == "cpu") return "cpu"
      if (parts[1] == "scripts") return "scripts"
      if (parts[1] == "experiments") return "experiments"
      return "root/other"
    }
    { buckets[area($0)] = buckets[area($0)] "\n  " $0; counts[area($0)]++ }
    END {
      order[1]="root/other"; order[2]="cuda"; order[3]="cpu"; order[4]="cmake";
      order[5]="tests"; order[6]="software_testing"; order[7]="bishe";
      order[8]="docs"; order[9]="scripts"; order[10]="experiments";
      for (i = 1; i <= 10; i++) {
        key = order[i]
        if (counts[key] > 0) {
          print key " (" counts[key] "):" buckets[key]
        }
      }
    }'
fi

echo
echo "========================================"
echo "[diff-summary] whitespace check"
echo "========================================"
if git diff --check "${check_args[@]}"; then
  echo "PASS: git diff --check"
else
  echo "FAIL: git diff --check" >&2
fi

echo
echo "========================================"
echo "[diff-summary] verification hints"
echo "========================================"
latest_log="$(find tests/build_logs -maxdepth 1 -type f -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2-)"
if [[ -n "$latest_log" ]]; then
  echo "Latest build-check log: $latest_log"
else
  echo "No build-check logs found."
fi
echo "Review TODO/TBD markers in changed files manually if relevant."
