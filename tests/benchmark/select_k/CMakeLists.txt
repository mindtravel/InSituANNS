cmake_minimum_required(VERSION 3.18)
project(test_select_k LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 86)

find_package(OpenMP)

include_directories(${CMAKE_SOURCE_DIR}/cuda)
include_directories(${CMAKE_SOURCE_DIR}/tests/common)
include_directories(${CMAKE_SOURCE_DIR}/tests/cpu_utils)

# 源文件
set(SOURCES
    test_select_k.cu
    ${CMAKE_SOURCE_DIR}/tests/common/test_utils.cu
)

# 创建可执行文件
add_executable(test_select_k ${SOURCES})

# 确保依赖项先构建
add_dependencies(test_select_k utils_lib fusion_dist_topk_lib)

# 链接库
target_link_libraries(test_select_k
    utils_lib
    fusion_dist_topk_lib
    ${CUDA_LIBRARIES}
    ${CUDA_CUDART_LIBRARY}
)

# CUDA 编译选项
set_target_properties(test_select_k PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

add_test(NAME test_select_k COMMAND test_select_k)
set_tests_properties(test_select_k PROPERTIES
    LABELS "benchmark;cuda;topk"
)

# Tiered / tiered_fusion recall correctness test used by software_testing.
add_executable(test_tiered_recall
    test_tiered_recall.cu
    ${CMAKE_SOURCE_DIR}/cuda/search/coarse/topk_reducer.cu
)

add_dependencies(test_tiered_recall fusion_dist_topk_lib ivf_search_lib)

target_link_libraries(test_tiered_recall
    fusion_dist_topk_lib
    ivf_search_lib
    ${CUDA_LIBRARIES}
    ${CUDA_CUDART_LIBRARY}
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(test_tiered_recall OpenMP::OpenMP_CXX)
    if(OpenMP_CXX_FLAGS)
        target_compile_options(test_tiered_recall PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${OpenMP_CXX_FLAGS}>
        )
    endif()
endif()

set_target_properties(test_tiered_recall PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

add_test(NAME test_tiered_recall COMMAND test_tiered_recall)
set_tests_properties(test_tiered_recall PROPERTIES
    LABELS "benchmark;cuda;topk;tiered;recall"
)
