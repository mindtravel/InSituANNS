# =============================================================================
# KMeans 聚类库
# =============================================================================

add_library(kmeans_lib STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/clustering/utils.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/clustering/flash_kmeans/flash_kmeans_assign.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/clustering/flash_kmeans/flash_kmeans_assign_v6.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/clustering/flash_kmeans/flash_kmeans_assign_v7.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/clustering/flash_kmeans/flash_kmeans_assign_v8.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/clustering/flash_kmeans/flash_kmeans_assign_v9.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/clustering/kmeans/kmeans.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/clustering/kmeans/kmeans_minibatch.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/clustering/kmeans/kmeans_progressive_prefix.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/clustering/kmeans/kmeans_fast_ivf.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/clustering/kmeans/kmeans_cluster_only.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/clustering/kmeans/kmeans_final_assign.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/clustering/kmeans/kmeans_multigpu_assign.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/clustering/kmeans/kmeans_multigpu_train.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/clustering/kmeans/kmeans_utils.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/clustering/kmeans/kmeans_reorder.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/clustering/kmeans/kmeans_reorder_inplace.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/clustering/kmeans/kmeans_clustering.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/clustering/kmeans/kmeans_clustering_inplace.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/clustering/kmeans/kmeans_stats.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/clustering/hierarchical/hierarchical.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/clustering/hierarchical/basic_hierarchical.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/clustering/hierarchical/naive_hierarchical.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/clustering/hierarchical/hierarchical_parallel_l2_kernels.cu
)

target_include_directories(kmeans_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/common
    /home/diy/lzx/cutlass/include
    /home/diy/lzx/cutlass/tools/util/include
)
set_target_properties(kmeans_lib PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CUDA_ARCHITECTURES 86
    POSITION_INDEPENDENT_CODE ON
)
target_link_libraries(kmeans_lib PUBLIC
    insituann_rapids
    utils_lib
    l2norm_lib
    reorder_lib
    Threads::Threads
    cublas
)
