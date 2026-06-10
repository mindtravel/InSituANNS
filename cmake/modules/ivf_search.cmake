# =============================================================================
# IVF Search 库
# =============================================================================

# NVTX 用于 Nsight Systems 时间线（Stage0~Stage4）
option(INSITUANN_USE_NVTX "Enable NVTX ranges for Nsight Systems" ON)

# 共享的CPU库
add_library(ivf_cpu_search_lib STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfflat/stage/ivfflat_fine_cpu.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfflat/stage/ivfflat_fine_cpu_l2.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfflat/stage/ivfflat_fine_cpu_cosine.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/fine/cpu_fine/executor/cpu_fine_executor.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/fine/cpu_fine/kernels/kernel_avx.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/fine/cpu_fine/kernels/kernel_naive.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/fine/cpu_fine/runners/fp32_aosoa_runners.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/fine/cpu_fine/runners/fp32_rowmajor_runners.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/fine/cpu_fine/runners/fp32_rowmajor_numa_runners.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/fine/cpu_fine/runners/u8_rowmajor_runners.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/fine/cpu_fine/runners/u8_rowmajor_numa_runners.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/fine/cpu_fine/kernels/kernel_scalar.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/fine/cpu_fine/cpu_fine_layout.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/fine/cpu_fine/cpu_fine_layout_aosoa.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfpq/stage/ivfpq_cpu_rerank.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cpu/utils/bandwidth_profiler.cpp
)
target_include_directories(ivf_cpu_search_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/common
)
set_target_properties(ivf_cpu_search_lib PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

# 查找OpenMP（用于带宽分析器）
find_package(OpenMP)
target_link_libraries(ivf_cpu_search_lib PUBLIC Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(ivf_cpu_search_lib PUBLIC OpenMP::OpenMP_CXX)
    target_compile_options(ivf_cpu_search_lib PRIVATE -fopenmp)
endif()

# main 分支 CPU fine V3（AVX-512）算子编译参数
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/fine/cpu_fine/kernels/kernel_avx.cpp
        PROPERTIES COMPILE_OPTIONS "-O3;-march=native;-ffast-math;-funroll-loops;-fopenmp;-mavx512f;-mfma"
    )
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/fine/cpu_fine/kernels/kernel_naive.cpp
        PROPERTIES COMPILE_OPTIONS "-O3;-fno-tree-vectorize;-fno-tree-slp-vectorize;-fopenmp"
    )
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/fine/cpu_fine/runners/fp32_aosoa_runners.cpp
        PROPERTIES COMPILE_OPTIONS "-O3;-march=native;-ffast-math;-funroll-loops;-fopenmp;-mavx512f;-mfma"
    )
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/fine/cpu_fine/runners/fp32_rowmajor_runners.cpp
        PROPERTIES COMPILE_OPTIONS "-O3;-march=native;-ffast-math;-funroll-loops;-fopenmp;-mavx512f;-mfma"
    )
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/fine/cpu_fine/runners/fp32_rowmajor_numa_runners.cpp
        PROPERTIES COMPILE_OPTIONS "-O3;-march=native;-ffast-math;-funroll-loops;-fopenmp;-mavx512f;-mfma"
    )
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/fine/cpu_fine/runners/u8_rowmajor_runners.cpp
        PROPERTIES COMPILE_OPTIONS "-O3;-march=native;-ffast-math;-funroll-loops;-fopenmp;-mavx512f;-mavx512bw;-mfma"
    )
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/fine/cpu_fine/runners/u8_rowmajor_numa_runners.cpp
        PROPERTIES COMPILE_OPTIONS "-O3;-march=native;-ffast-math;-funroll-loops;-fopenmp;-mavx512f;-mavx512bw;-mfma"
    )
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/fine/cpu_fine/kernels/kernel_scalar.cpp
        PROPERTIES COMPILE_OPTIONS "-O3;-march=native;-ffast-math;-funroll-loops;-fopenmp"
    )
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/fine/cpu_fine/cpu_fine_layout.cpp
        PROPERTIES COMPILE_OPTIONS "-O3;-march=native;-ffast-math;-funroll-loops;-fopenmp"
    )
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/fine/cpu_fine/cpu_fine_layout_aosoa.cpp
        PROPERTIES COMPILE_OPTIONS "-O3;-march=native;-ffast-math;-funroll-loops;-fopenmp"
    )
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfpq/stage/ivfpq_cpu_rerank.cpp
        PROPERTIES COMPILE_OPTIONS "-O3;-march=native;-ffast-math;-funroll-loops;-fopenmp;-mavx512f;-mavx512bw;-mfma"
    )
endif()

# NVTX 支持
if(INSITUANN_USE_NVTX)
    target_compile_definitions(ivf_cpu_search_lib PUBLIC USE_NVTX=1)
    target_link_libraries(ivf_cpu_search_lib PUBLIC nvToolsExt)
else()
    target_compile_definitions(ivf_cpu_search_lib PUBLIC USE_NVTX=0)
endif()

# NUMA 支持（用于双路服务器内存带宽优化）
find_library(NUMA_LIBRARY numa)
if(NUMA_LIBRARY)
    target_link_libraries(ivf_cpu_search_lib PUBLIC ${NUMA_LIBRARY})
    target_compile_definitions(ivf_cpu_search_lib PUBLIC USE_NUMA=1)
else()
    message(WARNING "NUMA library not found. NUMA-aware optimization disabled.")
    target_compile_definitions(ivf_cpu_search_lib PUBLIC USE_NUMA=0)
endif()

# IVF Search 主库（只保留 CPU 精筛路径）
add_library(ivf_search_lib STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfflat/ivfflat_search.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfpq/ivfpq_search.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfpq/scheduler/ivfpq_scheduler.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfflat/scheduler/ivfflat_select_pipeline.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfflat/pipeline/ivfflat_pipeline_cpu.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfflat/pipeline/ivfflat_pipeline_cpu_overlap.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfflat/pipeline/ivfflat_probe_metadata.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfpq/pipeline/ivfpq_pipeline_cpu.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfflat/stage/ivfflat_prepare.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfflat/stage/ivfflat_coarse.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfflat/stage/ivfflat_metadata.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfpq/stage/ivfpq_prepare.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfpq/stage/ivfpq_coarse.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfpq/stage/ivfpq_gpu_lut.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfpq/stage/ivfpq_candidate_order.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfpq/stage/residual_pq_gpu.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfpq/stage/residual_pq_gpu_grouped.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfpq/stage/residual_pq_gpu_reduce.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfpq/stage/ivfpq_fine.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfpq/stage/ivfpq_fine_cpu_lut.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfpq/stage/ivfpq_fine_gpu_pqscan.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/ivfpq/stage/ivfpq_map_ids.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/coarse/stage/coarse_fp16.cu
)
target_include_directories(ivf_search_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/common
)

if(INSITUANN_USE_NVTX)
    target_compile_definitions(ivf_search_lib PUBLIC USE_NVTX=1)
else()
    target_compile_definitions(ivf_search_lib PUBLIC USE_NVTX=0)
endif()

set_target_properties(ivf_search_lib PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES 86
    POSITION_INDEPENDENT_CODE ON
)

target_link_libraries(ivf_search_lib
    PUBLIC
    insituann_rapids
    l2norm_lib
    utils_lib
    gemv_lib
    fusion_dist_topk_lib
    quantization_lib
    ivf_cpu_search_lib
    kmeans_lib
    binary_format
)

if(INSITUANN_USE_NVTX)
    target_link_libraries(ivf_search_lib PUBLIC nvToolsExt)
endif()

# Brute Force Search 库
add_library(brute_force_search_lib STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/brute_force/brute_force_scan.cu
)
target_include_directories(brute_force_search_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/common
)
set_target_properties(brute_force_search_lib PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CUDA_ARCHITECTURES 86
    POSITION_INDEPENDENT_CODE ON
)
target_link_libraries(brute_force_search_lib
    PUBLIC
    insituann_rapids
    utils_lib
    l2norm_lib
)
