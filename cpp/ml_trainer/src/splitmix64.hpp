// splitmix64.hpp
//
// Plain-words explanation: this is our ONE random number generator. The spec
// (notes/ML_SPEC.md section 0) requires every random draw in this whole
// project -- in C++ AND in the Python reference -- to come from the exact
// same tiny algorithm called "splitmix64", so that if both languages are
// given the same seed they produce the exact same sequence of numbers.
// That is what lets us compare the two implementations and expect identical
// output instead of "close enough".
//
// How it works: we keep one 64-bit integer called `state`. Every time we
// want a new random number we (1) add a fixed constant to `state`, then
// (2) scramble a copy of `state` with a few shift/multiply steps. The
// scrambling steps are specified exactly (same constants, same order) --
// we must not "simplify" or reorder them, or the numbers will no longer
// match Python's.
#pragma once

#include <cstdint>

class SplitMix64 {
public:
    // Construct with a starting seed. Two generators built with the same
    // seed will always produce the same sequence of next() values.
    explicit SplitMix64(uint64_t seed) : state_(seed) {}

    // Returns the next pseudo-random 64-bit value. uint64_t arithmetic in
    // C++ wraps around on overflow automatically (that is just how the
    // unsigned type behaves), which is exactly the "wraparound" behaviour
    // the spec asks for.
    uint64_t next() {
        state_ += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state_;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    // Returns a uniform random integer in [0, m), i.e. 0,1,...,m-1.
    // Spec says: "next() % m" -- the simplest possible mapping, used
    // everywhere a random index/position is needed.
    uint64_t next_below(uint64_t m) {
        return next() % m;
    }

private:
    uint64_t state_;
};
