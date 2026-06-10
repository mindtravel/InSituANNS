# =============================================================================
# Stats 测试模块
# =============================================================================

# 核心统计接口测试（小数据量，快速验证接口正确性）
add_executable(test_kmeans_stats_core
    test_kmeans_stats_core.cu
)
target_link_libraries(test_kmeans_stats_core
    PRIVATE
    kmeans_lib
)
set_target_properties(test_kmeans_stats_core PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
add_dependencies(test_kmeans_stats_core kmeans_lib)

# 完整统计测试（支持 SIFT/DEEP/TEXT 多数据集）
add_executable(test_kmeans_stats
    test_kmeans_stats.cu
)
target_link_libraries(test_kmeans_stats
    PRIVATE
    ivf_core
)
set_target_properties(test_kmeans_stats PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
add_dependencies(test_kmeans_stats ivf_core)

add_test(NAME test_kmeans_stats_core COMMAND test_kmeans_stats_core)
set_tests_properties(test_kmeans_stats_core PROPERTIES
    LABELS "unit;stats;clustering"
)
