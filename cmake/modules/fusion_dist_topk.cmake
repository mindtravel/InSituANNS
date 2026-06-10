# =============================================================================
# Fusion Distance Top-K 库
# 包含 cosine 和 L2 距离的 warpsort 实现
# 已拆分为多个文件以支持并行编译和大 k 值
# =============================================================================

set(INSITUANN_COARSE_L2_TILE_TOPK_TILE_SIZE "4096" CACHE STRING "Coarse L2 tile topK tile size")

add_library(fusion_dist_topk_lib STATIC
    # 新的拆分文件 - 核心实现
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/coarse/fusion/fusion_dist_topk_launcher.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/coarse/fusion/fusion_dist_topk_launcher_64_128_256.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/coarse/fusion/fusion_dist_topk_launcher_512_1024.cu
    # FP16 版本
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/coarse/fusion/fusion_cos_topk_warpsort_fp16.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/coarse/fusion/fusion_l2_topk_warpsort_fp16.cu
    # cuVS 版本
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/coarse/fusion/fusion_dist_topk_cuvs.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/coarse/topk/coarse_tiling_topk.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/coarse/topk/coarse_l2_tile_topk.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/coarse/topk/coarse_l2_tile_topk_heap.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/coarse/topk/coarse_l2_tile_topk_cub.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/search/kernels/coarse/topk/coarse_probe_counts.cu
)

target_compile_definitions(fusion_dist_topk_lib PUBLIC
    INSITUANN_COARSE_L2_TILE_TOPK_TILE_SIZE=${INSITUANN_COARSE_L2_TILE_TOPK_TILE_SIZE}
)

target_include_directories(fusion_dist_topk_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/common
    ${INSITUANN_RAPIDS_INCLUDE_DIR}
)

set_target_properties(fusion_dist_topk_lib PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CUDA_ARCHITECTURES 86
    POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
)

target_link_libraries(fusion_dist_topk_lib
    PUBLIC
    insituann_rapids
    l2norm_lib
    utils_lib
    select_k_lib
)
