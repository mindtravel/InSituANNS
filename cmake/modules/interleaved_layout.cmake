# =============================================================================
# Interleaved Layout 库
# row-major <-> interleaved 布局转换（CPU）
# =============================================================================

add_library(interleaved_layout_lib STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/layout/ivf_interleaved_layout.cpp
)
target_include_directories(interleaved_layout_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda
)
target_link_libraries(interleaved_layout_lib PUBLIC Threads::Threads)
