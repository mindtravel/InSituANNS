#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
IMAGE_NAME="${INSITUANN_DOCKER_IMAGE:-insituann:dev}"
DATA_ROOT="${INSITUANN_DOCKER_DATA_ROOT:-/data}"
BUILD_ROOT="${INSITUANN_DOCKER_BUILD_ROOT:-${REPO_ROOT}/build-docker}"

mkdir -p "${BUILD_ROOT}"

docker run --gpus all --rm -it \
  --user "$(id -u):$(id -g)" \
  -e INSITUANN_CUDA_ROOT=/usr/local/cuda-12.6 \
  -e HOME=/tmp/insituann-home \
  -v /etc/passwd:/etc/passwd:ro \
  -v /etc/group:/etc/group:ro \
  -v "${REPO_ROOT}:/workspace/InSituANN" \
  -v "${BUILD_ROOT}:/workspace/InSituANN/build" \
  -v "${DATA_ROOT}:/data" \
  -w /workspace/InSituANN \
  "${IMAGE_NAME}" \
  bash
