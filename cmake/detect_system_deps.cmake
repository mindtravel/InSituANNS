# =============================================================================
# 系统依赖自动检测模块
# =============================================================================

# Guard: 确保只执行一次
if(DEFINED _IVF_SYSTEM_DEPS_DETECTED)
    return()
endif()
set(_IVF_SYSTEM_DEPS_DETECTED TRUE)

# -----------------------------------------------------------------------------
# 1. CUDA compiler
# -----------------------------------------------------------------------------
if(NOT INSITUANN_CUDA_ROOT)
    set(INSITUANN_CUDA_ROOT "/usr/local/cuda" CACHE PATH "Required CUDA 12.6 toolkit root")
endif()
set(CUDAToolkit_ROOT "${INSITUANN_CUDA_ROOT}" CACHE PATH "CUDA Toolkit root" FORCE)

if(NOT CMAKE_CUDA_COMPILER AND EXISTS "${INSITUANN_CUDA_ROOT}/bin/nvcc")
    set(CMAKE_CUDA_COMPILER "${INSITUANN_CUDA_ROOT}/bin/nvcc" CACHE FILEPATH "CUDA compiler" FORCE)
endif()

# -----------------------------------------------------------------------------
# 2. GCC/G++ 10
# -----------------------------------------------------------------------------
find_program(SYSTEM_GCC gcc-10)
find_program(SYSTEM_GXX g++-10)

# -----------------------------------------------------------------------------
# 3. 其他库
# -----------------------------------------------------------------------------
find_package(OpenMP QUIET)
find_package(Threads QUIET)

# -----------------------------------------------------------------------------
# 输出信息
# -----------------------------------------------------------------------------
message(STATUS "========================================")
message(STATUS "System dependencies configured")
message(STATUS "========================================")
message(STATUS "CUDA compiler: ${CMAKE_CUDA_COMPILER}")
message(STATUS "GCC 10: ${SYSTEM_GCC}")
message(STATUS "G++ 10: ${SYSTEM_GXX}")
message(STATUS "========================================")
