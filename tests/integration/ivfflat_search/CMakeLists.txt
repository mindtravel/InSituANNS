cmake_minimum_required(VERSION 3.18)
project(test_ivfflat_synthetic_pipeline LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 86)

include_directories(${CMAKE_SOURCE_DIR}/cuda)
include_directories(${CMAKE_SOURCE_DIR}/tests/common)

add_executable(test_ivfflat_synthetic_pipeline
    test_ivfflat_synthetic_pipeline.cu
    ${CMAKE_SOURCE_DIR}/tests/common/test_utils.cu
)
target_link_libraries(test_ivfflat_synthetic_pipeline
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
)
add_dependencies(test_ivfflat_synthetic_pipeline
    utils_lib
    l2norm_lib
    gemv_lib
    fusion_dist_topk_lib
    ivf_search_lib
    kmeans_lib
)
set_target_properties(test_ivfflat_synthetic_pipeline PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
add_test(NAME test_ivfflat_synthetic_pipeline COMMAND test_ivfflat_synthetic_pipeline)
set_tests_properties(test_ivfflat_synthetic_pipeline PROPERTIES
    LABELS "integration;cuda;ivfflat;synthetic"
    ENVIRONMENT "LD_LIBRARY_PATH=${INSITUANN_CONDA_PREFIX}/lib:${CUDAToolkit_LIBRARY_DIR}:$ENV{LD_LIBRARY_PATH}"
)
