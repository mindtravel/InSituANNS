# cuda/search/kernels/fine/cpu_fine：CPU Fine Search 库
#
# 注意：本库只在 x86_64 Linux（gcc/clang）下有完整优化差异；
# 在 Windows/ARM 上会退化到编译器默认，AVX-512 相关路径会 #ifdef 掉并 fallback 到标量。

cmake_minimum_required(VERSION 3.18)

set(CPU_FINE_SOURCES
    kernels/kernel_avx.cpp
    kernels/kernel_naive.cpp
    runners/fp32_aosoa_runners.cpp
    runners/fp32_rowmajor_runners.cpp
    runners/fp32_rowmajor_numa_runners.cpp
    runners/u8_rowmajor_runners.cpp
    runners/u8_rowmajor_numa_runners.cpp
    kernels/kernel_scalar.cpp
    cpu_fine_dispatch.cpp
    cpu_fine_layout.cpp
    cpu_fine_layout_aosoa.cpp
    ivf_search_cpu_fine.cu
)

add_library(cpu_fine_lib STATIC ${CPU_FINE_SOURCES})

target_include_directories(cpu_fine_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/../..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../unit_tests/common
)

set_target_properties(cpu_fine_lib PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CUDA_ARCHITECTURES ${CMAKE_CUDA_ARCHITECTURES}
    POSITION_INDEPENDENT_CODE ON
)

target_link_libraries(cpu_fine_lib PUBLIC
    l2norm_lib
    utils_lib
    fusion_dist_topk_warpsort_lib
    cublas
)

# OpenMP：CPU fine 多线程依赖
find_package(OpenMP REQUIRED)
if(OpenMP_CXX_FOUND)
    target_link_libraries(cpu_fine_lib PUBLIC OpenMP::OpenMP_CXX)
endif()

# -------------------------------------------------------------------
# Per-file compile options：关键，用来做消融实验的"公平比较"基线
# -------------------------------------------------------------------
# 只对 Linux/GCC/Clang 生效（Windows MSVC 没有 -march=native 等选项）。
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    # Common optimized flags
    set(_COMMON_OPTS "-O3;-march=native;-ffast-math;-funroll-loops;-fopenmp")
    set_source_files_properties(kernels/kernel_avx.cpp PROPERTIES
        COMPILE_OPTIONS "${_COMMON_OPTS};-mavx512f;-mfma"
    )
    set_source_files_properties(kernels/kernel_naive.cpp PROPERTIES
        COMPILE_OPTIONS "-O3;-fno-tree-vectorize;-fno-tree-slp-vectorize;-fopenmp"
    )
    set_source_files_properties(runners/fp32_rowmajor_runners.cpp PROPERTIES
        COMPILE_OPTIONS "${_COMMON_OPTS};-mavx512f;-mfma"
    )
    set_source_files_properties(runners/fp32_rowmajor_numa_runners.cpp PROPERTIES
        COMPILE_OPTIONS "${_COMMON_OPTS};-mavx512f;-mfma"
    )
    set_source_files_properties(runners/u8_rowmajor_runners.cpp PROPERTIES
        COMPILE_OPTIONS "${_COMMON_OPTS};-mavx512f;-mavx512bw;-mfma"
    )
    set_source_files_properties(runners/u8_rowmajor_numa_runners.cpp PROPERTIES
        COMPILE_OPTIONS "${_COMMON_OPTS};-mavx512f;-mavx512bw;-mfma"
    )
    set_source_files_properties(runners/fp32_aosoa_runners.cpp PROPERTIES
        COMPILE_OPTIONS "${_COMMON_OPTS};-mavx512f;-mfma"
    )
    set_source_files_properties(kernels/kernel_scalar.cpp PROPERTIES
        COMPILE_OPTIONS "${_COMMON_OPTS}"
    )
    # dispatch / layout：常规优化即可
    set_source_files_properties(cpu_fine_dispatch.cpp PROPERTIES
        COMPILE_OPTIONS "${_COMMON_OPTS}"
    )
    set_source_files_properties(cpu_fine_layout.cpp PROPERTIES
        COMPILE_OPTIONS "${_COMMON_OPTS}"
    )
    set_source_files_properties(cpu_fine_layout_aosoa.cpp PROPERTIES
        COMPILE_OPTIONS "${_COMMON_OPTS}"
    )
endif()
