#!/usr/bin/env bash
set -euo pipefail

if [[ -f "/opt/conda/etc/profile.d/conda.sh" ]]; then
  source /opt/conda/etc/profile.d/conda.sh
  conda activate insituann
fi

export INSITUANN_CUDA_ROOT="${INSITUANN_CUDA_ROOT:-/usr/local/cuda-12.6}"
export CUDACXX="${CUDACXX:-${INSITUANN_CUDA_ROOT}/bin/nvcc}"
export PATH="${INSITUANN_CUDA_ROOT}/bin:${PATH}"
export LD_LIBRARY_PATH="${INSITUANN_CUDA_ROOT}/lib64:${CONDA_PREFIX:-/opt/conda/envs/insituann}/lib:${LD_LIBRARY_PATH:-}"

exec "$@"

