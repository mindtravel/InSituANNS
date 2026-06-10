# =============================================================================
# L2 Norm 库
# =============================================================================

add_library(l2norm_lib STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/l2norm/l2norm.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/l2norm/l2norm_squared.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/l2norm/l2norm_fp16.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/l2norm/l2norm_interleaved.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/l2norm/l2norm_interleaved_fp16.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cpu/utils/l2norm_cpu.cpp
)
target_include_directories(l2norm_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/common
)
set_target_properties(l2norm_lib PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CUDA_ARCHITECTURES 86
    POSITION_INDEPENDENT_CODE ON
)
