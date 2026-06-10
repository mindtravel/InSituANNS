find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)

add_test(
    NAME test_e2e_csv_schema
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_e2e_csv_schema.py
        --repo-root ${CMAKE_SOURCE_DIR}
)
set_tests_properties(test_e2e_csv_schema PROPERTIES
    LABELS "integration;csv;schema;benchmark"
)
