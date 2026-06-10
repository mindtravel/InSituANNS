cmake_minimum_required(VERSION 3.18)

find_package(OpenMP REQUIRED)

add_executable(test_ivfpq_rerank_cpu
    test_ivfpq_rerank_cpu.cpp
)

target_compile_features(test_ivfpq_rerank_cpu PRIVATE cxx_std_17)
target_include_directories(test_ivfpq_rerank_cpu PRIVATE ${CMAKE_SOURCE_DIR}/cuda)
target_compile_options(test_ivfpq_rerank_cpu PRIVATE
    -O3
    -march=native
    -fopenmp
)
target_link_libraries(test_ivfpq_rerank_cpu PRIVATE OpenMP::OpenMP_CXX)

add_test(NAME test_ivfpq_rerank_cpu COMMAND test_ivfpq_rerank_cpu 256 128 128 10 10000000 32 10)
set_tests_properties(test_ivfpq_rerank_cpu PROPERTIES
    LABELS "benchmark;cpu;ivfpq;rerank"
)
