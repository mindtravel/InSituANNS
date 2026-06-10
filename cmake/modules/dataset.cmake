# Dataset Reader Modules

message(STATUS "Configuring Dataset Reader modules")

# ============================================================================
# Common Vector File IO / Binary Format Reader (基础库)
# ============================================================================
message(STATUS "  - Vector File IO")

add_library(vector_file_io OBJECT
    ${CMAKE_SOURCE_DIR}/cuda/dataset/common/vector_file_io.cpp
)

set_target_properties(vector_file_io PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(vector_file_io PUBLIC
    ${CMAKE_SOURCE_DIR}/cuda/dataset/common
    ${CMAKE_SOURCE_DIR}/cuda
)

message(STATUS "  - Binary Format Reader")

add_library(binary_format OBJECT
    ${CMAKE_SOURCE_DIR}/cuda/dataset/common/vector_file_io.cpp
    ${CMAKE_SOURCE_DIR}/cuda/dataset/common/binary_format.cpp
)

set_target_properties(binary_format PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(binary_format PUBLIC
    ${CMAKE_SOURCE_DIR}/cuda/dataset/common
    ${CMAKE_SOURCE_DIR}/cuda
)

add_dependencies(binary_format vector_file_io)

# ============================================================================
# Cluster Cache Module
# ============================================================================
message(STATUS "  - Cluster Cache")

add_library(cluster_cache STATIC
    ${CMAKE_SOURCE_DIR}/cuda/dataset/common/cluster_cache.cpp
    ${CMAKE_SOURCE_DIR}/cuda/dataset/common/npy_file.cpp
)

set_target_properties(cluster_cache PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(cluster_cache PUBLIC
    ${CMAKE_SOURCE_DIR}/cuda/dataset/common
    ${CMAKE_SOURCE_DIR}/cuda
)

target_link_libraries(cluster_cache PUBLIC
    binary_format
)


# ============================================================================
# SIFT Dataset Reader Module
# ============================================================================
message(STATUS "  - SIFT Dataset Reader")

add_library(sift_dataset OBJECT
    ${CMAKE_SOURCE_DIR}/cuda/dataset/sift/sift_dataset.cu
)

set_target_properties(sift_dataset PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(sift_dataset PUBLIC
    ${CMAKE_SOURCE_DIR}/cuda/dataset/sift
    ${CMAKE_SOURCE_DIR}/cuda/dataset/common
    ${CMAKE_SOURCE_DIR}/cuda
)

add_dependencies(sift_dataset binary_format)

# ============================================================================
# DEEP Dataset Reader Module
# ============================================================================
message(STATUS "  - DEEP Dataset Reader")

add_library(deep_dataset OBJECT
    ${CMAKE_SOURCE_DIR}/cuda/dataset/deep/deep_dataset.cpp
)

set_target_properties(deep_dataset PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(deep_dataset PUBLIC
    ${CMAKE_SOURCE_DIR}/cuda/dataset/deep
    ${CMAKE_SOURCE_DIR}/cuda/dataset/common
    ${CMAKE_SOURCE_DIR}/cuda
)

add_dependencies(deep_dataset binary_format)

# ============================================================================
# TEXT Dataset Reader Module
# ============================================================================
message(STATUS "  - TEXT Dataset Reader")

add_library(text_dataset OBJECT
    ${CMAKE_SOURCE_DIR}/cuda/dataset/text/text_dataset.cpp
)

set_target_properties(text_dataset PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(text_dataset PUBLIC
    ${CMAKE_SOURCE_DIR}/cuda/dataset/text
    ${CMAKE_SOURCE_DIR}/cuda/dataset/common
    ${CMAKE_SOURCE_DIR}/cuda
)

add_dependencies(text_dataset binary_format)

# ============================================================================
# Residual PQ Cache Module
# ============================================================================
message(STATUS "  - Residual PQ Cache")

add_library(residual_pq_cache STATIC
    ${CMAKE_SOURCE_DIR}/cuda/dataset/common/residual_pq_cache.cpp
)

set_target_properties(residual_pq_cache PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(residual_pq_cache PUBLIC
    ${CMAKE_SOURCE_DIR}/cuda/dataset/common
    ${CMAKE_SOURCE_DIR}/cuda
)

message(STATUS "Dataset Reader modules configured")
