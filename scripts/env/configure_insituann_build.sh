#!/usr/bin/env bash

configure_insituann_build() {
  local repo_root="$1"
  local build_dir="$2"

  local cuda_root="${INSITUANN_CUDA_ROOT:-/usr/local/cuda}"
  local cuda_compiler="${CMAKE_CUDA_COMPILER:-${cuda_root}/bin/nvcc}"
  local cache="${build_dir}/CMakeCache.txt"

  if [[ ! -x "${cuda_compiler}" ]]; then
    echo "CUDA nvcc not found: ${cuda_compiler}" >&2
    echo "Set INSITUANN_CUDA_ROOT=/usr/local/cuda or CMAKE_CUDA_COMPILER=<cuda-12.6>/bin/nvcc." >&2
    return 1
  fi

  if [[ -f "${cache}" ]]; then
    local cached_compiler
    cached_compiler="$(awk -F= '/^CMAKE_CUDA_COMPILER:[^=]+=/ {print $2}' "${cache}")"
    local cached_toolkit
    cached_toolkit="$(awk -F= '/^CUDAToolkit_ROOT:[^=]+=/ {print $2}' "${cache}")"
    if [[ "${cached_compiler}" != "${cuda_compiler}" || "${cached_toolkit}" != "${cuda_root}" ]]; then
      echo "[InSituANN build] stale CMake CUDA cache detected; recreating ${build_dir}" >&2
      echo "  cached compiler: ${cached_compiler:-<none>}" >&2
      echo "  required compiler: ${cuda_compiler}" >&2
      echo "  cached toolkit: ${cached_toolkit:-<none>}" >&2
      echo "  required toolkit: ${cuda_root}" >&2
      rm -rf "${build_dir}"
    fi
  fi

  local enable_build_rpath="${INSITUANN_ENABLE_BUILD_RPATH:-ON}"

  cmake -S "${repo_root}" -B "${build_dir}" \
    -DCMAKE_C_COMPILER="${CMAKE_C_COMPILER:-/usr/bin/gcc-10}" \
    -DCMAKE_CXX_COMPILER="${CMAKE_CXX_COMPILER:-/usr/bin/g++-10}" \
    -DCMAKE_CUDA_HOST_COMPILER="${CMAKE_CUDA_HOST_COMPILER:-/usr/bin/g++-10}" \
    -DINSITUANN_CUDA_ROOT="${cuda_root}" \
    -DCMAKE_CUDA_COMPILER="${cuda_compiler}" \
    -DCUDAToolkit_ROOT="${cuda_root}" \
    -DINSITUANN_ENABLE_BUILD_RPATH="${enable_build_rpath}" \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
}
