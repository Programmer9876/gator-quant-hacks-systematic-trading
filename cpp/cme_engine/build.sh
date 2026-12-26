#!/usr/bin/env bash
# Builds build/cme_engine and build/cme_tests with one compiler call each (no CMake needed).
#   bash build.sh          fast version
#   bash build.sh debug    build/debug/...: slow, stops at the first memory or arithmetic mistake
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"
out=build; opt="-O2"
if [ "$1" = debug ]; then out=build/debug; opt="-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -D_GLIBCXX_ASSERTIONS"; fi
mkdir -p "$out/obj"
exec 9>"$out/lock"; if command -v flock >/dev/null; then flock 9; fi       # a second build waits for the first one
rm -f "$out"/obj/*.o            # what is left of a deleted or renamed source must not be linked
flags="-std=c++20 $opt -ffp-contract=off -fopenmp -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion -Isrc"
ls src/*.cpp tests/*.cpp | xargs -P "$(nproc 2>/dev/null || echo 4)" -I{} sh -c "g++ $flags -c {} -o $out/obj/\$(basename {} .cpp).o"
lib=$(ls "$out"/obj/*.o | grep -v '/main\.o$' | grep -v '/test_')
g++ $flags "$out/obj/main.o" $lib -o "$out/cme_engine"
g++ $flags "$out"/obj/test_*.o $lib -o "$out/cme_tests"
echo "built $out/cme_engine and $out/cme_tests"
