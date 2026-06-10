# test_warp_sort的CMake配置

# 源文件列表
set(SOURCES
    test_warpsort.cu
    ${CMAKE_SOURCE_DIR}/cuda/search/kernels/topk/select_k.cu
    ${CMAKE_SOURCE_DIR}/cuda/search/kernels/topk/heap_sort_select_k.cu
    ${CMAKE_SOURCE_DIR}/cuda/search/kernels/topk/warpsort/warpsort_topk_64.cu
    ${CMAKE_SOURCE_DIR}/cuda/search/kernels/topk/warpsort/warpsort_topk_128.cu
    ${CMAKE_SOURCE_DIR}/cuda/search/kernels/topk/warpsort/warpsort_topk_256.cu
    ${CMAKE_SOURCE_DIR}/cuda/search/kernels/topk/warpsort/warpsort_topk_512.cu
    ${CMAKE_SOURCE_DIR}/cuda/search/kernels/topk/warpsort/warpsort_topk_1024.cu
    ${CMAKE_SOURCE_DIR}/tests/common/test_utils.cu
)

# 创建可执行文件
add_executable(test_warpsort ${SOURCES})

# 确保依赖项先构建
add_dependencies(test_warpsort utils_lib)

# 设置包含目录
target_include_directories(test_warpsort PRIVATE
    ${CMAKE_SOURCE_DIR}/cuda
    ${CMAKE_SOURCE_DIR}/tests/common
)

# 设置CUDA编译选项
set_target_properties(test_warpsort PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# 链接CUDA库和utils库
target_link_libraries(test_warpsort
    utils_lib
    fusion_dist_topk_lib
    ${CUDA_LIBRARIES}
)

# 添加测试
enable_testing()
add_test(NAME warpsort_test COMMAND test_warpsort)
set_tests_properties(warpsort_test PROPERTIES
    LABELS "unit;cuda;topk;sort"
)

