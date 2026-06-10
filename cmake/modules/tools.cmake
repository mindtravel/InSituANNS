message(STATUS "Configuring Tool targets")

find_package(OpenMP REQUIRED)

add_executable(generate_groundtruth
    ${CMAKE_SOURCE_DIR}/tools/generate_groundtruth/main.cpp
    ${CMAKE_SOURCE_DIR}/tools/generate_groundtruth/groundtruth.cpp
    $<TARGET_OBJECTS:binary_format>
    $<TARGET_OBJECTS:sift_dataset>
)

target_include_directories(generate_groundtruth PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/tools/generate_groundtruth
    ${CMAKE_SOURCE_DIR}/cuda
    ${CMAKE_SOURCE_DIR}/cuda/dataset/common
)

target_link_libraries(generate_groundtruth PRIVATE
    OpenMP::OpenMP_CXX
)

target_compile_features(generate_groundtruth PRIVATE cxx_std_17)

add_dependencies(generate_groundtruth binary_format sift_dataset)

message(STATUS "Tool targets configured")
