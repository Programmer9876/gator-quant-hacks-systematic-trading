// detmath_probe.cpp -- a TEST HELPER, not part of ml_trainer.exe (build.sh only compiles src/*.cpp).
//
// Plain words: tests/test_ml_detmath.py needs to ask the C++ half of the trainers' own exp() and
// log1p() (src/detmath.cpp) "what do you return for these numbers?" and compare the answer, bit for
// bit, with the Python half in src/ml/trainer_py.py. This little program does the asking:
//
//   detmath_probe IN OUT
//     IN : one line per number, written as the 16 hexadecimal digits of its IEEE-754 double bit
//          pattern (so no text-to-number conversion can ever change a bit)
//     OUT: one line per input, "<det_exp bits> <det_log1p bits>", in the same 16-digit format
//
// Build (the test does this itself):
//   g++ -O2 -std=c++17 -ffp-contract=off -I src tests/detmath_probe.cpp src/detmath.cpp -o <exe>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

#include "detmath.hpp"

namespace {
double from_bits(uint64_t bits) {
    double d;
    std::memcpy(&d, &bits, sizeof d);
    return d;
}

uint64_t to_bits(double d) {
    uint64_t bits;
    std::memcpy(&bits, &d, sizeof bits);
    return bits;
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: detmath_probe IN OUT\n");
        return 2;
    }
    std::ifstream in(argv[1]);
    std::ofstream out(argv[2]);
    if (!in || !out) {
        std::fprintf(stderr, "cannot open the input or output file\n");
        return 2;
    }
    std::string line;
    char buf[64];
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        double x = from_bits(std::strtoull(line.c_str(), nullptr, 16));
        std::snprintf(buf, sizeof buf, "%016llx %016llx\n", static_cast<unsigned long long>(to_bits(det_exp(x))),
                      static_cast<unsigned long long>(to_bits(det_log1p(x))));
        out << buf;
    }
    return out ? 0 : 1;
}
