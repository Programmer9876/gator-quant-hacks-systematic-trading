#!/usr/bin/env bash
# Builds build/cme_engine and build/cme_tests with one compiler call each (no CMake needed).
#   bash build.sh          fast version
#   bash build.sh debug    build/debug/...: slow, stops at the first memory or arithmetic mistake
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"
out=build; opt="-O2"
if [ "$1" = debug ]; then out=build/debug; opt="-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -D_GLIBCXX_ASSERTIONS"; fi
mkdir -p "$out/obj"
flags="-std=c++20 $opt -ffp-contract=off -fopenmp -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion -Isrc"
pids=()
for f in src/*.cpp; do g++ $flags -c "$f" -o "$out/obj/$(basename "$f" .cpp).o" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
lib=$(ls "$out"/obj/*.o | grep -v '/main\.o$')
g++ $flags "$out/obj/main.o" $lib -o "$out/cme_engine"
if [ -f tests/test_engine.cpp ]; then g++ $flags tests/test_engine.cpp $lib -o "$out/cme_tests"; fi
echo "built $out/cme_engine"
