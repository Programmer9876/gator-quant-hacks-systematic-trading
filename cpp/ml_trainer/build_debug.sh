#!/usr/bin/env bash
# build_debug.sh -- compiles a SLOW but heavily-checked version, for finding bugs.
#
# Plain words: same program as build.sh, but:
#   -O0 -g               keep the code unoptimized and keep debug symbols,
#                         so a debugger (or a crash) shows real line numbers
#                         and real variable values instead of optimized-away
#                         nonsense.
#   -D_GLIBCXX_ASSERTIONS turns on extra safety checks inside GCC's own
#   -D_GLIBCXX_DEBUG      standard library (e.g. an out-of-range std::vector
#                         access throws immediately instead of silently
#                         corrupting memory).
#   -DDEBUG_BOUNDS_CHECK  switches this project's own VEC_AT() helper (see
#                         src/debug_access.hpp) from the fast, unchecked
#                         operator[] to the bounds-checked .at().
#   -ffp-contract=off     never fuse a multiply and an add into one rounding
#                         (same as build.sh: results must match Python's bit for bit).
#
# MinGW g++ on this machine does NOT support AddressSanitizer/UBSan (that is
# what build_msvc_asan.bat is for instead), so this debug build relies on
# the standard-library and bounds checks above to catch mistakes.
#
# Use this build while developing / debugging; use build.sh for real runs
# (it is much faster).
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p build
g++ -O0 -g -std=c++17 -ffp-contract=off -fopenmp -Wall -Wextra -Wpedantic \
    -D_GLIBCXX_ASSERTIONS -D_GLIBCXX_DEBUG -DDEBUG_BOUNDS_CHECK \
    -o build/ml_trainer_debug.exe \
    src/*.cpp
echo "Built build/ml_trainer_debug.exe"
