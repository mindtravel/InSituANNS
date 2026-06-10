#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
IMAGE_NAME="${INSITUANN_DOCKER_IMAGE:-insituann:dev}"

docker build -f "${REPO_ROOT}/docker/Dockerfile" -t "${IMAGE_NAME}" "${REPO_ROOT}"

echo "[insituann:docker:summary] image=${IMAGE_NAME} repo=${REPO_ROOT}"
