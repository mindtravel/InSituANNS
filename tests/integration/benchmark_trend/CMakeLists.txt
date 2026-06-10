find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)

add_test(
    NAME test_e2e_benchmark_trend
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_e2e_benchmark_trend.py
        --csv ${CMAKE_SOURCE_DIR}/bishe/01_experiments/processed/insituann_100m_metrics.csv
)
set_tests_properties(test_e2e_benchmark_trend PROPERTIES
    LABELS "integration;benchmark;trend;regression"
)
