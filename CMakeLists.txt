cmake_minimum_required(VERSION 3.16)
project(FeatherOCR VERSION 0.1.0 LANGUAGES CXX)

add_executable(featherocr src/main.cpp)
target_compile_features(featherocr PRIVATE cxx_std_17)
set_target_properties(featherocr PROPERTIES CXX_EXTENSIONS OFF)
target_compile_definitions(featherocr PRIVATE FEATHER_VERSION="${PROJECT_VERSION}")
install(TARGETS featherocr RUNTIME DESTINATION bin)

include(CTest)
if(BUILD_TESTING AND NOT CMAKE_CROSSCOMPILING)
  add_test(NAME version COMMAND featherocr --version)
  set_tests_properties(version PROPERTIES PASS_REGULAR_EXPRESSION "FeatherOCR ${PROJECT_VERSION}")
  add_test(NAME help COMMAND featherocr --help)
  set_tests_properties(help PROPERTIES PASS_REGULAR_EXPRESSION "Usage: featherocr")

  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    add_test(NAME metrics COMMAND ${Python3_EXECUTABLE} -B -m unittest discover -s tests
             WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  endif()
endif()
