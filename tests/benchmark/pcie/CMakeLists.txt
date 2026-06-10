# test_pcie的CMake配置

# 源文件列表
set(SOURCES
    test_pcie.cu
    ${CMAKE_SOURCE_DIR}/tests/common/test_utils.cu
)

# 创建可执行文件
add_executable(test_pcie ${SOURCES})

# 设置包含目录
target_include_directories(test_pcie PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/common
    ${CMAKE_SOURCE_DIR}/cuda/dataset
)

# 设置CUDA编译选项
set_target_properties(test_pcie PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

# 添加测试
enable_testing()
add_test(NAME pcie_bandwidth_test COMMAND test_pcie)
set_tests_properties(pcie_bandwidth_test PROPERTIES
    LABELS "benchmark;cuda;pcie;bandwidth"
)
