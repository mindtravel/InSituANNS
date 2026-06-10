# test_brute_force_scan CMakeLists.txt

# 添加可执行文件
add_executable(test_brute_force_scan
    ${CMAKE_CURRENT_SOURCE_DIR}/test_brute_force_scan.cu
)

target_include_directories(test_brute_force_scan PRIVATE
    ${CMAKE_SOURCE_DIR}/cuda
    ${CMAKE_SOURCE_DIR}/tests/common
)

target_link_libraries(test_brute_force_scan
    brute_force_search_lib
    l2norm_lib
    utils_lib
    fusion_dist_topk_lib
    cublas
)

set_target_properties(test_brute_force_scan PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CUDA_ARCHITECTURES 86
)

# 添加测试
add_test(NAME test_brute_force_scan
    COMMAND test_brute_force_scan
)
set_tests_properties(test_brute_force_scan PROPERTIES
    LABELS "benchmark;cuda;bruteforce"
)
