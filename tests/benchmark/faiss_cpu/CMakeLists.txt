find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)

add_test(
    NAME benchmark_faiss_cpu_runner_help
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/run_faiss_cpu_e2e.py --help
)
set_tests_properties(benchmark_faiss_cpu_runner_help PROPERTIES
    LABELS "benchmark;python;faiss_cpu"
)
