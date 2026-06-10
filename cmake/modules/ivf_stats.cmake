# =============================================================================
# ivf_stats 工具
# =============================================================================

add_executable(ivf_stats
    ${CMAKE_CURRENT_SOURCE_DIR}/tools/ivf_stats/main.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/tools/ivf_stats/args.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/tools/ivf_stats/io.cpp
)

target_link_libraries(ivf_stats
    PRIVATE
    insituann_rapids
    utils_lib
    gemv_lib
    ivf_search_lib
    fusion_dist_topk_lib
    kmeans_lib
    sift_dataset
    deep_dataset
    text_dataset
    binary_format
    interleaved_layout_lib
    quantization_lib
    l2norm_lib
)

add_dependencies(ivf_stats
    utils_lib l2norm_lib gemv_lib ivf_search_lib
    fusion_dist_topk_lib kmeans_lib sift_dataset
    deep_dataset text_dataset
    binary_format interleaved_layout_lib quantization_lib
)

set_target_properties(ivf_stats PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/build/tools/ivf_stats
)
