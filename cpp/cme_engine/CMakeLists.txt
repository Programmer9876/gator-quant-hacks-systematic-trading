# Builds build/cme_engine (the program) and build/cme_tests (its own checks).
#   cmake -S . -B build && cmake --build build -j
cmake_minimum_required(VERSION 3.16)
project(cme_engine CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
option(CME_SANITIZE "Build with address and undefined-behaviour checks (slow, for tests)" OFF)

file(GLOB CME_SOURCES CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/*.cpp")
list(FILTER CME_SOURCES EXCLUDE REGEX "/main\\.cpp$")
add_library(cme STATIC ${CME_SOURCES})
target_include_directories(cme PUBLIC "${CMAKE_SOURCE_DIR}/src")
# -ffp-contract=off: never merge a multiply and an add into one rounding, so every compiler gives the same digits.
# Never add -ffast-math: it breaks the NaN checks.
target_compile_options(cme PUBLIC -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion -ffp-contract=off)
if(CME_SANITIZE)
    target_compile_options(cme PUBLIC -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -D_GLIBCXX_ASSERTIONS)
    target_link_options(cme PUBLIC -fsanitize=address,undefined)
endif()
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(cme PUBLIC OpenMP::OpenMP_CXX)
else()
    message(WARNING "OpenMP not found: the engine will run on one thread (same results, slower).")
endif()

add_executable(cme_engine src/main.cpp)
target_link_libraries(cme_engine PRIVATE cme)
add_executable(cme_tests tests/test_engine.cpp tests/test_ai.cpp tests/test_options.cpp tests/test_opt_league.cpp tests/test_cross.cpp tests/test_genes.cpp)
target_link_libraries(cme_tests PRIVATE cme)
