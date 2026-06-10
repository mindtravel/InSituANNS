cmake_minimum_required(VERSION 3.18)
project(test_coarse_topk_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 86)

include_directories(${CMAKE_SOURCE_DIR}/cuda)
include_directories(${CMAKE_SOURCE_DIR}/tests/common)

add_executable(test_coarse_topk_benchmark
    test_coarse_topk_benchmark.cu
)

target_link_libraries(test_coarse_topk_benchmark
    PRIVATE
    utils_lib
    fusion_dist_topk_lib
    ${CUDA_LIBRARIES}
    ${CUDA_CUDART_LIBRARY}
)
add_dependencies(test_coarse_topk_benchmark utils_lib fusion_dist_topk_lib)

set_target_properties(test_coarse_topk_benchmark PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

add_test(NAME test_coarse_topk_benchmark COMMAND test_coarse_topk_benchmark 131072 8,32 32,64 3)
set_tests_properties(test_coarse_topk_benchmark PROPERTIES
    LABELS "benchmark;cuda;coarse;topk"
)
