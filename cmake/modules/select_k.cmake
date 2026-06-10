
# =============================================================================
# Select K 库（Top-K 选择核心库）
# 支持 warpsort、heap_sort、cuVS 三种策略
# =============================================================================

add_library(select_k_lib STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/topk/select_k.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/topk/warpsort/warpsort_topk_64.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/topk/warpsort/warpsort_topk_128.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/topk/warpsort/warpsort_topk_256.cu
    # ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/topk/warpsort/warpsort_topk_512.cu
    # ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/topk/warpsort/warpsort_topk_1024.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/topk/heap_sort_select_k.cu
)

target_include_directories(select_k_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/common
    ${INSITUANN_RAPIDS_INCLUDE_DIR}
)

set_target_properties(select_k_lib PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CUDA_ARCHITECTURES 86
    POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
)

target_compile_features(select_k_lib PUBLIC cxx_std_17)

target_compile_options(select_k_lib PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--std=c++17>
)

target_link_libraries(select_k_lib
    PUBLIC
    insituann_rapids
    l2norm_lib
    utils_lib
    fusion_dist_topk_lib
)
