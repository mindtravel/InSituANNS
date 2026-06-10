add_library(insituann_exact_recall_helper SHARED
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda/benchmark/exact_recall_c_api.cpp
)

target_include_directories(insituann_exact_recall_helper PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda
)

target_link_libraries(insituann_exact_recall_helper PUBLIC
    Threads::Threads
)

set_target_properties(insituann_exact_recall_helper PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    OUTPUT_NAME "insituann_exact_recall_helper"
)
