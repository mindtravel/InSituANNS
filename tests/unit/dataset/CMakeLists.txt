add_executable(test_dataset_spec test_dataset_spec.cpp)

target_include_directories(test_dataset_spec PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/cuda
    ${CMAKE_SOURCE_DIR}/tests
)

add_test(NAME test_dataset_spec COMMAND test_dataset_spec)
set_tests_properties(test_dataset_spec PROPERTIES
    LABELS "unit;dataset;kmeans;cache"
)
