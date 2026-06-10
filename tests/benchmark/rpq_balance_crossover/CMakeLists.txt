cmake_minimum_required(VERSION 3.18)
project(test_rpq_balance_crossover LANGUAGES CXX CUDA)

add_executable(test_rpq_balance_crossover
    test_rpq_balance_crossover.cu
)

target_include_directories(test_rpq_balance_crossover PRIVATE
    ${CMAKE_SOURCE_DIR}/cuda
    ${CMAKE_SOURCE_DIR}/tests/common
)

target_link_libraries(test_rpq_balance_crossover PRIVATE
    ivf_search_lib
    utils_lib
    ${CUDA_LIBRARIES}
)

set_target_properties(test_rpq_balance_crossover PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CUDA_ARCHITECTURES 86
)

add_test(NAME test_rpq_balance_crossover COMMAND test_rpq_balance_crossover)
set_tests_properties(test_rpq_balance_crossover PROPERTIES
    LABELS "benchmark;cuda;ivfpq;rpq"
)
