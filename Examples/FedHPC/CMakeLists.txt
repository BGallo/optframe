cmake_minimum_required(VERSION 3.16)
project(FedHPCOptFrame LANGUAGES CXX)

add_executable(fedhpc-optframe main.cpp)
target_compile_features(fedhpc-optframe PRIVATE cxx_std_20)
target_include_directories(fedhpc-optframe PRIVATE ../../include)

include(CTest)
if(BUILD_TESTING)
  find_package(Python3 QUIET COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    add_test(NAME fedhpc_schedule
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_schedule.py
              $<TARGET_FILE:fedhpc-optframe>)
  endif()
endif()
