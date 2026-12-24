# CMakeLists.txt -- lets CLion (or a plain `cmake` + `cmake --build`) build
# ml_trainer.exe, as an alternative to running build.sh by hand.
#
# Plain words: this file tells CMake "compile every .cpp file in src/ into
# one program called ml_trainer, using C++17, with every compiler warning
# turned on, and with OpenMP (the library that makes our parallel-for loops
# work) linked in if it's available."
cmake_minimum_required(VERSION 3.15)
project(ml_trainer CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

file(GLOB ML_TRAINER_SOURCES CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/*.cpp")
add_executable(ml_trainer ${ML_TRAINER_SOURCES})
# The Python side looks for build/ml_trainer.exe on EVERY system, and build.sh writes that name too. Without this line a
# CMake build on Linux or macOS is called "ml_trainer": Python does not find it, silently uses the slow Python trainer
# and skips about a thousand tests.
set_target_properties(ml_trainer PROPERTIES SUFFIX ".exe")

# -Wall -Wextra -Wpedantic are GCC/Clang flags (our usual MinGW toolchain);
# skip them under MSVC, which spells "all warnings" differently.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")  # Apple's compiler calls itself "AppleClang"
    target_compile_options(ml_trainer PRIVATE -Wall -Wextra -Wpedantic)
    # Never fuse a multiply and an add into one rounding (a "fused multiply-add"): the C++ and
    # Python trainers must round every + and * separately to agree bit for bit
    # (notes/ML_SPEC.md section 0). Same flag as build.sh.
    target_compile_options(ml_trainer PRIVATE -ffp-contract=off)
endif()

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    # On some MinGW + CMake combinations the OpenMP::OpenMP_CXX imported
    # target does not pass -fopenmp to the LINKER (only to the compiler),
    # which leaves the OpenMP runtime (GOMP_*) functions undefined at link
    # time. Adding the flag directly, on both the compile and link steps,
    # is the robust fix and works everywhere.
    target_compile_options(ml_trainer PRIVATE ${OpenMP_CXX_FLAGS})
    target_link_options(ml_trainer PRIVATE ${OpenMP_CXX_FLAGS})
    target_link_libraries(ml_trainer PRIVATE OpenMP::OpenMP_CXX)
else()
    message(WARNING "OpenMP not found -- ml_trainer will still build, but walkforward/pbo will run on a single thread.")
endif()

set_target_properties(ml_trainer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/build"
)
