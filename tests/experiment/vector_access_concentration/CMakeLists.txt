cmake_minimum_required(VERSION 3.18)
project(test_vector_access_concentration LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 86)

include_directories(${CMAKE_SOURCE_DIR}/cuda)
include_directories(${CMAKE_SOURCE_DIR}/tests/common)

add_executable(test_vector_access_concentration_sift
    test_vector_access_concentration_sift.cu
    ${CMAKE_SOURCE_DIR}/tests/common/test_utils.cu
)

target_link_libraries(test_vector_access_concentration_sift
    PRIVATE
    utils_lib
    l2norm_lib
    fusion_dist_topk_lib
    kmeans_lib
    sift_dataset
    binary_format
    ${CUDA_LIBRARIES}
    cublas
)

add_dependencies(test_vector_access_concentration_sift
    utils_lib
    l2norm_lib
    fusion_dist_topk_lib
    kmeans_lib
    sift_dataset
    binary_format
)

set_target_properties(test_vector_access_concentration_sift PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

add_test(
    NAME test_vector_access_concentration_sift
    COMMAND test_vector_access_concentration_sift
)
set_tests_properties(test_vector_access_concentration_sift PROPERTIES
    LABELS "experiment;vector-access;sift;coarse"
    RUN_SERIAL TRUE
    DISABLED TRUE
)
