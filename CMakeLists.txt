cmake_minimum_required(VERSION 3.26)

set(INSITUANN_CUDA_ROOT "/usr/local/cuda" CACHE PATH "Preferred CUDA toolkit root")
set(CUDAToolkit_ROOT "${INSITUANN_CUDA_ROOT}" CACHE PATH "CUDA Toolkit root" FORCE)

if(NOT CMAKE_CUDA_COMPILER)
    if(DEFINED ENV{CUDACXX})
        set(CMAKE_CUDA_COMPILER "$ENV{CUDACXX}" CACHE FILEPATH "CUDA compiler" FORCE)
    elseif(EXISTS "${INSITUANN_CUDA_ROOT}/bin/nvcc")
        set(CMAKE_CUDA_COMPILER "${INSITUANN_CUDA_ROOT}/bin/nvcc" CACHE FILEPATH "CUDA compiler" FORCE)
    else()
        message(FATAL_ERROR "CUDA nvcc not found at ${INSITUANN_CUDA_ROOT}/bin/nvcc. Set INSITUANN_CUDA_ROOT or CUDACXX to a valid CUDA toolkit.")
    endif()
endif()

project(insituann_tests LANGUAGES CXX CUDA)
enable_testing()

# 默认使用 Release 模式
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(cmake/detect_system_deps.cmake)
include(cmake/modules/rapids_deps.cmake)
include_directories(BEFORE ${INSITUANN_RAPIDS_INCLUDE_DIR})
include_directories(${CUDA_INCLUDE_DIRS})

# 包含所有模块
include(cmake/modules/base.cmake)
include(cmake/modules/l2norm.cmake)
include(cmake/modules/utils.cmake)
include(cmake/modules/select_k.cmake)
include(cmake/modules/interleaved_layout.cmake)
include(cmake/modules/reorder.cmake)
include(cmake/modules/kmeans.cmake)
include(cmake/modules/dataset.cmake)
include(cmake/modules/gemv.cmake)
include(cmake/modules/fusion_dist_topk.cmake)
include(cmake/modules/quantization.cmake)
include(cmake/modules/ivf_search.cmake)
include(cmake/modules/ivf_stats.cmake)
include(cmake/modules/exact_recall_helper.cmake)
include(cmake/modules/tests.cmake)
include(cmake/modules/tools.cmake)

# 实验代码
add_subdirectory(experiments)
