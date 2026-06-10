cmake_minimum_required(VERSION 3.18)
project(test_ivfflat_search LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 86)

include_directories(${CMAKE_SOURCE_DIR}/cuda)
include_directories(${CMAKE_SOURCE_DIR}/tests/common)

add_executable(test_ivfflat_search
    test_ivfflat_search.cu
    ${CMAKE_SOURCE_DIR}/tests/common/test_utils.cu
)
add_executable(test_ivfflat_update_workload
    test_ivfflat_update_workload.cu
    ${CMAKE_SOURCE_DIR}/tests/common/test_utils.cu
)
target_link_libraries(test_ivfflat_search
    PRIVATE
    utils_lib
    l2norm_lib
    ${CUDA_LIBRARIES}
    cublas
    curand
    gemv_lib
    ivf_search_lib
    fusion_dist_topk_lib
    kmeans_lib
    sift_dataset
    deep_dataset
    text_dataset
    binary_format
)
target_link_libraries(test_ivfflat_update_workload
    PRIVATE
    utils_lib
    l2norm_lib
    ${CUDA_LIBRARIES}
    cublas
    curand
    gemv_lib
    ivf_search_lib
    fusion_dist_topk_lib
    kmeans_lib
    sift_dataset
    deep_dataset
    text_dataset
    binary_format
)
add_dependencies(test_ivfflat_search
    utils_lib
    l2norm_lib
    gemv_lib
    fusion_dist_topk_lib
    ivf_search_lib
    kmeans_lib
    sift_dataset
    deep_dataset
    text_dataset
    binary_format
)
add_dependencies(test_ivfflat_update_workload
    utils_lib
    l2norm_lib
    gemv_lib
    fusion_dist_topk_lib
    ivf_search_lib
    kmeans_lib
    sift_dataset
    deep_dataset
    text_dataset
    binary_format
)
set_target_properties(test_ivfflat_search PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
set_target_properties(test_ivfflat_update_workload PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
add_test(NAME test_ivfflat_search COMMAND test_ivfflat_search sift 100M)
set_tests_properties(test_ivfflat_search PROPERTIES
    LABELS "benchmark_pass;benchmark;100m;e2e;ivfflat"
    RUN_SERIAL TRUE
)
add_test(NAME test_ivfflat_update_workload COMMAND test_ivfflat_update_workload sift 100M)
set_tests_properties(test_ivfflat_update_workload PROPERTIES
    LABELS "benchmark;100m;e2e;ivfflat;update_workload"
    RUN_SERIAL TRUE
)
