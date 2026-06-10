cmake_minimum_required(VERSION 3.18)
project(test_ivf_search_experiment LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 86)

include_directories(${CMAKE_SOURCE_DIR}/cuda)
include_directories(${CMAKE_SOURCE_DIR}/tests/common)

add_executable(test_ivf_sift_nlist
    test_ivf_sift_nlist.cu
    ${CMAKE_SOURCE_DIR}/tests/common/test_utils.cu
)
target_link_libraries(test_ivf_sift_nlist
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
    binary_format
)
add_dependencies(test_ivf_sift_nlist utils_lib l2norm_lib gemv_lib fusion_dist_topk_lib ivf_search_lib kmeans_lib sift_dataset binary_format)
set_target_properties(test_ivf_sift_nlist PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
add_test(NAME test_ivf_sift_nlist COMMAND test_ivf_sift_nlist)
set_tests_properties(test_ivf_sift_nlist PROPERTIES
    LABELS "benchmark_experiment;experiment;benchmark;100m;nlist;sift;ivfflat"
    RUN_SERIAL TRUE
    DISABLED TRUE
)

add_executable(test_ivf_sift_ablation
    test_ivf_sift_ablation.cu
    ${CMAKE_SOURCE_DIR}/tests/common/test_utils.cu
)
target_link_libraries(test_ivf_sift_ablation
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
    binary_format
)
add_dependencies(test_ivf_sift_ablation utils_lib l2norm_lib gemv_lib fusion_dist_topk_lib ivf_search_lib kmeans_lib sift_dataset binary_format)
set_target_properties(test_ivf_sift_ablation PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
add_test(NAME test_ivf_sift_ablation COMMAND test_ivf_sift_ablation)
set_tests_properties(test_ivf_sift_ablation PROPERTIES
    LABELS "benchmark_experiment;experiment;benchmark;100m;ablation;sift;ivfflat"
    RUN_SERIAL TRUE
    DISABLED TRUE
)

add_executable(test_ivf_sift_thread_ablation
    test_ivf_sift_thread_ablation.cu
    ${CMAKE_SOURCE_DIR}/tests/common/test_utils.cu
)
target_link_libraries(test_ivf_sift_thread_ablation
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
    binary_format
)
add_dependencies(test_ivf_sift_thread_ablation utils_lib l2norm_lib gemv_lib fusion_dist_topk_lib ivf_search_lib kmeans_lib sift_dataset binary_format)
set_target_properties(test_ivf_sift_thread_ablation PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
add_test(NAME test_ivf_sift_thread_ablation COMMAND test_ivf_sift_thread_ablation)
set_tests_properties(test_ivf_sift_thread_ablation PROPERTIES
    LABELS "benchmark_experiment;experiment;benchmark;100m;thread;sift;ivfflat"
    RUN_SERIAL TRUE
    DISABLED TRUE
)
