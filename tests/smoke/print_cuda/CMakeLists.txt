# test_print_cuda的CMake配置

# 源文件列表
set(SOURCES
    test_print_cuda.cu
    ${CMAKE_SOURCE_DIR}/tests/common/test_utils.cu
)

# 创建可执行文件
add_executable(test_print_cuda ${SOURCES})
add_dependencies(test_print_cuda utils_lib)

# 设置包含目录
target_include_directories(test_print_cuda PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_SOURCE_DIR}/tests/common
)

# 设置CUDA编译选项
set_target_properties(test_print_cuda PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)
target_link_libraries(test_print_cuda PRIVATE
    utils_lib
    ${CUDA_LIBRARIES}
)

# 添加测试
enable_testing()
add_test(NAME print_cuda_test COMMAND test_print_cuda)
set_tests_properties(print_cuda_test PROPERTIES
    LABELS "smoke;unit;cuda"
)
