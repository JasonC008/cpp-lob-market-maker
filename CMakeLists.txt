cmake_minimum_required(VERSION 3.20)
project(cpp_lob_market_maker LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-O3 -Wall -Wextra -Wpedantic)
endif()

# Shared library exposing C ABI for zero-copy Python/NumPy integration
add_library(mm_engine SHARED
    cpp/src/mm_engine.cpp
)
target_include_directories(mm_engine PUBLIC cpp/include)
set_target_properties(mm_engine PROPERTIES
    WINDOWS_EXPORT_ALL_SYMBOLS ON
    PREFIX ""
)

# Native C++20 unit test & throughput benchmark executable
add_executable(test_cpp_engine
    cpp/src/test_cpp_engine.cpp
    cpp/src/mm_engine.cpp
)
target_include_directories(test_cpp_engine PRIVATE cpp/include)
