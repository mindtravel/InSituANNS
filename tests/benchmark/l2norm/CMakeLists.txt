# test_l2norm 单元测试

set(SOURCES
    test_l2norm.cu
    ${CMAKE_SOURCE_DIR}/tests/common/test_utils.cu
)

add_executable(test_l2norm ${SOURCES})

target_include_directories(test_l2norm PRIVATE
    ${CMAKE_SOURCE_DIR}/cuda
    ${CMAKE_SOURCE_DIR}/tests/common
)

target_link_libraries(test_l2norm
    PRIVATE
    l2norm_lib
    utils_lib
    ${CUDA_LIBRARIES}
)

set_target_properties(test_l2norm PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

enable_testing()
add_test(NAME test_l2norm COMMAND test_l2norm)
set_tests_properties(test_l2norm PROPERTIES
    LABELS "benchmark;cuda;l2norm"
)
