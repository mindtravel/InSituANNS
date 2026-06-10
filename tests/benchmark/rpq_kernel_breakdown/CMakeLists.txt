cmake_minimum_required(VERSION 3.18)
project(test_rpq_kernel_breakdown LANGUAGES CXX CUDA)

add_executable(test_rpq_kernel_breakdown
    test_rpq_kernel_breakdown.cu
)

target_include_directories(test_rpq_kernel_breakdown PRIVATE
    ${CMAKE_SOURCE_DIR}/cuda
    ${CMAKE_SOURCE_DIR}/tests/common
)

target_link_libraries(test_rpq_kernel_breakdown PRIVATE
    utils_lib
    ${CUDA_LIBRARIES}
)

set_target_properties(test_rpq_kernel_breakdown PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CUDA_ARCHITECTURES 86
)

add_test(NAME test_rpq_kernel_breakdown COMMAND test_rpq_kernel_breakdown)
set_tests_properties(test_rpq_kernel_breakdown PROPERTIES
    LABELS "benchmark;cuda;ivfpq;rpq"
)
