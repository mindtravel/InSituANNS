# =============================================================================
# 工具库
# =============================================================================

add_library(utils_lib STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/utils/utils.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/utils/cuda_fill.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/utils/cuda_scan.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/utils/check_cuda_error.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/benchmark/search_benchmark.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/benchmark/recall_evaluator.cpp
    # OBJECT 库需要直接包含对象文件
    $<TARGET_OBJECTS:binary_format>
    $<TARGET_OBJECTS:sift_dataset>
    $<TARGET_OBJECTS:deep_dataset>
    $<TARGET_OBJECTS:text_dataset>
)
target_include_directories(utils_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/common
)

target_link_libraries(utils_lib PUBLIC
    Threads::Threads
    cluster_cache
)
set_target_properties(utils_lib PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CUDA_ARCHITECTURES 86
    POSITION_INDEPENDENT_CODE ON
)
