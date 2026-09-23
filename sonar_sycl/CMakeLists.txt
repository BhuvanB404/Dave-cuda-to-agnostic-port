cmake_minimum_required(VERSION 3.20)
project(sonar_sycl LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(CheckCXXCompilerFlag)

find_package(SYCL QUIET)

if(SYCL_FOUND AND TARGET SYCL::SYCL)
  set(SONAR_SYCL_TARGET SYCL::SYCL)
else()
  if(CMAKE_CXX_COMPILER MATCHES "icpx|dpcpp")
    add_compile_options(-fsycl)
    add_link_options(-fsycl)
  elseif(CMAKE_CXX_COMPILER MATCHES "acpp|syclcc")
    message(STATUS "Using AdaptiveCpp/hipSYCL compiler: ${CMAKE_CXX_COMPILER}")
  else()
    check_cxx_compiler_flag("-fsycl" COMPILER_SUPPORTS_FSYCL)
    if(COMPILER_SUPPORTS_FSYCL)
      add_compile_options(-fsycl)
      add_link_options(-fsycl)
    else()
      message(FATAL_ERROR
        "No SYCL compiler detected (CMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}). "
        "Configure with -DCMAKE_CXX_COMPILER=icpx or -DCMAKE_CXX_COMPILER=acpp.")
    endif()
  endif()
endif()

add_library(sonar_sycl SHARED
  src/sonar_sycl.cc
)

target_include_directories(sonar_sycl
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

if(DEFINED SONAR_SYCL_TARGET)
  target_link_libraries(sonar_sycl PRIVATE ${SONAR_SYCL_TARGET})
endif()

set_target_properties(sonar_sycl PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  VERSION 0.1.0
  SOVERSION 1
)

add_executable(sonar_sycl_bench bench/bench_sycl.cpp)
target_include_directories(sonar_sycl_bench PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(sonar_sycl_bench PRIVATE sonar_sycl)
set_target_properties(sonar_sycl_bench PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)

enable_testing()
add_executable(sonar_sycl_test tests/test_sycl.cpp)
target_include_directories(sonar_sycl_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(sonar_sycl_test PRIVATE sonar_sycl)
set_target_properties(sonar_sycl_test PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)
add_test(NAME sonar_sycl_test COMMAND sonar_sycl_test)

install(TARGETS sonar_sycl
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
)
install(DIRECTORY include/ DESTINATION include)
