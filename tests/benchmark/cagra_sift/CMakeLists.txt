find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)

add_test(
    NAME benchmark_cagra_sift_runner_help
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/run_cagra_sift.py --help
)
set_tests_properties(benchmark_cagra_sift_runner_help PROPERTIES
    LABELS "benchmark;python;cagra;sift"
)
