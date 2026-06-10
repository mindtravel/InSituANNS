# =============================================================================
# Reorder 重排库
# =============================================================================

add_library(reorder_lib STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/reorder/standard_reorder.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/reorder/numa_reorder.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/reorder/inplace_reorder.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/reorder/cluster_reorder.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/reorder/external_reorder.cu
)
target_include_directories(reorder_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/common
)
set_target_properties(reorder_lib PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CUDA_ARCHITECTURES 86
    POSITION_INDEPENDENT_CODE ON
)
target_link_libraries(reorder_lib PUBLIC
    insituann_rapids
    utils_lib
    l2norm_lib
    Threads::Threads
)
