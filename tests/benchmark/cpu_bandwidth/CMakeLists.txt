# CPU精筛内存带宽测试
cmake_minimum_required(VERSION 3.18)

# 查找OpenMP
find_package(OpenMP REQUIRED)

# 带宽测试可执行文件
add_executable(test_cpu_fine_search_bandwidth
    test_cpu_fine_search_bandwidth.cpp
)

target_compile_features(test_cpu_fine_search_bandwidth PRIVATE cxx_std_17)

target_compile_options(test_cpu_fine_search_bandwidth PRIVATE
    -O3
    -march=native
    -fopenmp
)

target_link_libraries(test_cpu_fine_search_bandwidth PRIVATE
    OpenMP::OpenMP_CXX
)

# 添加到测试
add_test(NAME cpu_fine_search_bandwidth
    COMMAND test_cpu_fine_search_bandwidth 100 128 10 1000 10)
set_tests_properties(cpu_fine_search_bandwidth PROPERTIES
    LABELS "benchmark;cpu;cpu_fine;bandwidth"
)


add_executable(test_numa_sequential_bandwidth
    test_numa_sequential_bandwidth.cpp
)

target_compile_features(test_numa_sequential_bandwidth PRIVATE cxx_std_17)
target_include_directories(test_numa_sequential_bandwidth PRIVATE
    ${CMAKE_SOURCE_DIR}
)
target_compile_options(test_numa_sequential_bandwidth PRIVATE
    -O3
    -march=native
)

add_test(NAME numa_sequential_bandwidth
    COMMAND test_numa_sequential_bandwidth 128 8 2)
set_tests_properties(numa_sequential_bandwidth PROPERTIES
    LABELS "benchmark;cpu;numa;bandwidth"
)


add_executable(test_numa_fine_search_bandwidth
    test_numa_fine_search_bandwidth.cpp
)

target_compile_features(test_numa_fine_search_bandwidth PRIVATE cxx_std_17)
target_include_directories(test_numa_fine_search_bandwidth PRIVATE
    ${CMAKE_SOURCE_DIR}
)
target_compile_options(test_numa_fine_search_bandwidth PRIVATE
    -O3
    -march=native
)

add_test(NAME numa_fine_search_bandwidth
    COMMAND test_numa_fine_search_bandwidth 128 8192 128 8)
set_tests_properties(numa_fine_search_bandwidth PROPERTIES
    LABELS "benchmark;cpu;numa;cpu_fine;bandwidth"
)


add_executable(test_numa_u8_kernel_breakdown
    test_numa_u8_kernel_breakdown.cpp
)

target_compile_features(test_numa_u8_kernel_breakdown PRIVATE cxx_std_17)
target_include_directories(test_numa_u8_kernel_breakdown PRIVATE
    ${CMAKE_SOURCE_DIR}
)
target_compile_options(test_numa_u8_kernel_breakdown PRIVATE
    -O3
    -march=native
)

add_test(NAME numa_u8_kernel_breakdown
    COMMAND test_numa_u8_kernel_breakdown 128 8192 128 8)
set_tests_properties(numa_u8_kernel_breakdown PROPERTIES
    LABELS "benchmark;cpu;numa;cpu_fine;breakdown"
)


add_executable(test_topk_k10_benchmark
    test_topk_k10_benchmark.cpp
)

target_compile_features(test_topk_k10_benchmark PRIVATE cxx_std_17)
target_include_directories(test_topk_k10_benchmark PRIVATE
    ${CMAKE_SOURCE_DIR}
)
target_compile_options(test_topk_k10_benchmark PRIVATE
    -O3
    -march=native
)

add_test(NAME topk_k10_benchmark
    COMMAND test_topk_k10_benchmark 1024 8192 1234)
set_tests_properties(topk_k10_benchmark PROPERTIES
    LABELS "benchmark;cpu;topk"
)
