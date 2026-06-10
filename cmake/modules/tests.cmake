# =============================================================================
# 测试模块
# =============================================================================

# 添加测试子目录
add_subdirectory(tests/smoke/print_cuda)
add_subdirectory(tests/smoke/config)
add_subdirectory(tests/smoke/numa)
add_subdirectory(tests/smoke/raft)

add_subdirectory(tests/unit/bitonic)
add_subdirectory(tests/unit/clustering)
add_subdirectory(tests/unit/dataset)
add_subdirectory(tests/unit/fusion_dist_topk)
add_subdirectory(tests/unit/gemv_interleaved)
add_subdirectory(tests/unit/matrix_multiply)
add_subdirectory(tests/unit/quantization)
add_subdirectory(tests/unit/stats)
add_subdirectory(tests/unit/warpsort)

add_subdirectory(tests/integration/dataset)
add_subdirectory(tests/integration/benchmark_trend)
add_subdirectory(tests/integration/csv_schema)
add_subdirectory(tests/integration/ivfflat_search)

add_subdirectory(tests/benchmark/brute_force_scan)
add_subdirectory(tests/benchmark/cpu_bandwidth)
add_subdirectory(tests/benchmark/coarse_topk)
add_subdirectory(tests/benchmark/cagra_sift)
add_subdirectory(tests/benchmark/faiss_cpu)
add_subdirectory(tests/benchmark/faiss_hnsw_sift)
add_subdirectory(tests/benchmark/ivfflat_search)
add_subdirectory(tests/benchmark/ivfpq_search)
add_subdirectory(tests/benchmark/ivfpq_rerank_cpu)
add_subdirectory(tests/benchmark/l2norm)
add_subdirectory(tests/benchmark/pcie)
add_subdirectory(tests/benchmark/rpq_balance_crossover)
add_subdirectory(tests/benchmark/rpq_kernel_breakdown)
add_subdirectory(tests/benchmark/select_k)

add_subdirectory(tests/experiment/ivf_search)
add_subdirectory(tests/experiment/vector_access_concentration)
# add_subdirectory(tools/ivf_stats)  # 已移至 cmake/modules/ivf_stats.cmake
# add_subdirectory(tests/unit/stage3_lazy)
# 暂时不编译以下测试
# add_subdirectory(tests/integration/ivfflat_search_pipeline)
# add_subdirectory(tests/integration/ivfflat_search_balance)

# 核心库聚合：单元测试共享链接入口
add_library(ivf_core INTERFACE)
target_link_libraries(ivf_core INTERFACE
    insituann_rapids
    ivf_search_lib
    kmeans_lib
    # sift_dataset 已通过 $<TARGET_OBJECTS:sift_dataset> 嵌入 utils_lib
)

# 统一测试目标
add_custom_target(run_all_tests
    COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure
    DEPENDS
        test_vector_normalizer
        test_matrix_multiply
        test_gemv_interleaved
        test_gemv_interleaved_fp16
        test_gemv_interleaved_pipeline
        test_gemv_interleaved_pipeline_chunk
        test_cos_distance
        test_fusion_dist_topk_interleaved
        test_warpsort
        test_bitonic
        test_select_k
        test_kmeans
        test_ivfflat_synthetic_pipeline
    COMMENT "运行所有单元测试"
)
