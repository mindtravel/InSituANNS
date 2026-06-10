#!/usr/bin/env bash
# Source this file before invoking InSituANN Python/CUDA tools.

__insituann_local_paths="${BASH_SOURCE[0]%/*}/local_paths.sh"
if [[ -f "${__insituann_local_paths}" ]]; then
  source "${__insituann_local_paths}"
fi

if [[ -n "${INSITUANN_CONDA_ROOT:-}" && -x "${INSITUANN_CONDA_ROOT}/bin/conda" ]]; then
  __insituann_conda_base="${INSITUANN_CONDA_ROOT}"
elif command -v conda >/dev/null 2>&1; then
  __insituann_conda_base="$(conda info --base)"
else
  echo "Conda executable not found." >&2
  echo "Set INSITUANN_CONDA_ROOT or ensure 'conda' is on PATH." >&2
  return 1
fi

source "${__insituann_conda_base}/etc/profile.d/conda.sh"

__insituann_env_exists() {
  local env_name="$1"
  conda env list | awk '{print $1}' | grep -Fxq "${env_name}"
}

if [[ -n "${INSITUANN_CONDA_ENV:-}" ]]; then
  conda activate "${INSITUANN_CONDA_ENV}"
elif __insituann_env_exists insituann; then
  conda activate insituann
else
  echo "Conda env 'insituann' not found." >&2
  echo "  bash scripts/env/setup_conda_env.sh" >&2
  echo "Or set INSITUANN_CONDA_ENV=<env-name>." >&2
  return 1
fi

export INSITUANN_CUDA_ROOT="${INSITUANN_CUDA_ROOT:-/usr/local/cuda}"
export CUDACXX="${CUDACXX:-${INSITUANN_CUDA_ROOT}/bin/nvcc}"
export PATH="${INSITUANN_CUDA_ROOT}/bin:${PATH}"
export LD_LIBRARY_PATH="${INSITUANN_CUDA_ROOT}/lib64:${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
if [[ -z "${TMPDIR:-}" || ! -d "${TMPDIR}" || ! -w "${TMPDIR}" ]]; then
  export TMPDIR="${INSITUANN_TMPDIR:-/workspace/lzx/InSituANN/.tmp}"
fi
export TMP="${TMPDIR}"
export TEMP="${TMPDIR}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-/workspace/lzx/InSituANN/.nv/ComputeCache}"
mkdir -p "${TMPDIR}" "${CUDA_CACHE_PATH}"
