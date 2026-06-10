# =============================================================================
# Quantization 量化库
# FP16 线性量化 + PQ 量化（GPU + CPU）
# =============================================================================

add_library(quantization_lib STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/quantization/linear/linear_fp16.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/quantization/linear/linear_fp16_cpu.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/quantization/linear/prepare_fp16_host.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/quantization/pq/pq_kmeans.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/quantization/pq/pq_quantizer_cpu.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/quantization/pq/pq_quantizer_gpu.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/quantization/pq/residual_pq_multigpu_trainer.cu
)
target_include_directories(quantization_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/common
)
set_target_properties(quantization_lib PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CUDA_ARCHITECTURES 86
    POSITION_INDEPENDENT_CODE ON
)
