// rng.hpp -- random numbers that are the same on every computer.
//
// The C++ standard fixes the raw generators but not std::normal_distribution, so two compilers can give two different
// "random" results from one seed. Every random number in this program comes from here instead. Independent streams are
// made by hashing (seed, stream), so a parallel loop gives the same answer with any number of threads.
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

namespace cme {

inline std::uint64_t splitmix64(std::uint64_t& s) {
    std::uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

class Rng {  // xoshiro256**
public:
    explicit Rng(std::uint64_t seed, std::uint64_t stream = 0) {
        std::uint64_t s = seed;
        const std::uint64_t k = splitmix64(s) ^ (stream * 0xD1342543DE82EF95ULL + 0x2545F4914F6CDD1DULL);
        std::uint64_t q = k;
        for (auto& x : s_) x = splitmix64(q);
    }
    std::uint64_t next() {
        const std::uint64_t r = rotl(s_[1] * 5, 7) * 9, t = s_[1] << 17;
        s_[2] ^= s_[0]; s_[3] ^= s_[1]; s_[1] ^= s_[2]; s_[0] ^= s_[3];
        s_[2] ^= t; s_[3] = rotl(s_[3], 45);
        return r;
    }
    double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }                 // [0, 1)
    int below(int n) { return static_cast<int>(((next() >> 32) * static_cast<std::uint64_t>(n)) >> 32); }   // 0 .. n-1
    double normal() {  // Box-Muller, both values used
        if (spare_) { spare_ = false; return keep_; }
        double u = 0.0;
        while (u <= 0x1.0p-60) u = uniform();
        const double r = std::sqrt(-2.0 * std::log(u)), a = 6.283185307179586476925 * uniform();
        keep_ = r * std::sin(a); spare_ = true;
        return r * std::cos(a);
    }
    template <class V> void shuffle(V& v) {
        for (int i = static_cast<int>(v.size()) - 1; i > 0; --i) std::swap(v[static_cast<std::size_t>(i)], v[static_cast<std::size_t>(below(i + 1))]);
    }

private:
    static std::uint64_t rotl(std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    std::uint64_t s_[4]{};
    double keep_ = 0.0;
    bool spare_ = false;
};

}  // namespace cme
