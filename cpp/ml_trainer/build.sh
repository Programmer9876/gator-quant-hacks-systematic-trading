#!/usr/bin/env bash
# build.sh -- compiles the fast "release" version of ml_trainer.exe.
#
# Plain words: turns every .cpp file in src/ into one optimized program,
# cpp/ml_trainer/build/ml_trainer.exe. Run this after changing any source
# file. -O2 = optimize for speed. -fopenmp = turn on the parallel-for loops
# (walkforward and pbo use them). -Wall -Wextra -Wpedantic = show every
# warning the compiler can find; this project is meant to build completely
# warning-free. -ffp-contract=off = never fuse a multiply and an add into one
# instruction (a "fused multiply-add" rounds once instead of twice, which would
# change the last bit of a result): the C++ and Python trainers must round every
# single + and * separately to agree bit for bit (notes/ML_SPEC.md section 0).
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p build
g++ -O2 -std=c++17 -ffp-contract=off -fopenmp -Wall -Wextra -Wpedantic \
    -o build/ml_trainer.exe \
    src/*.cpp
echo "Built build/ml_trainer.exe"
