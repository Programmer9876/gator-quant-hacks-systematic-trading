// detmath.cpp -- see detmath.hpp for the plain-words explanation, and notes/ML_SPEC.md section 12
// for the exact recipe. src/ml/trainer_py.py (det_exp / det_log1p) performs the SAME steps in
// the SAME order; change one and you must change the other (tests/test_ml_detmath.py checks that
// the two return identical bits for over a million inputs).
//
// Rules that keep the result identical everywhere: only + - * / and exact scalings by a power
// of two are used (each is correctly rounded by IEEE-754 hardware); no fused multiply-add
// (the build passes -ffp-contract=off); no library function except floor().
#include "detmath.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {

// ---- constants for exp (the classic fdlibm split of ln 2; LN2_HI has 21 trailing zero bits,
// ---- so k * LN2_HI is exact for every |k| < 2^21) -----------------------------------------
const double INV_LN2 = 1.44269504088896338700e+00;     // 1 / ln 2
const double LN2_HI = 6.93147180369123816490e-01;      // ln 2, high part
const double LN2_LO = 1.90821492927058770002e-10;      // ln 2 - LN2_HI
const double EXP_OVERFLOW = 7.09782712893383973096e+02;    // above this exp(x) is +infinity
const double EXP_UNDERFLOW = -7.45133219101941108420e+02;  // below this exp(x) rounds to 0

// n! for n = 0..14 -- every one is an exact double, so 1.0 / FACTORIAL[n] is correctly rounded.
const double FACTORIAL[15] = {1.0,        1.0,         2.0,          6.0,          24.0,
                              120.0,      720.0,       5040.0,       40320.0,      362880.0,
                              3628800.0,  39916800.0,  479001600.0,  6227020800.0, 87178291200.0};

// 2^e exactly, for -1022 <= e <= 1023, built from its bit pattern (no library call).
double power_of_two(int e) {
    uint64_t bits = static_cast<uint64_t>(e + 1023) << 52;
    double d;
    std::memcpy(&d, &bits, sizeof d);
    return d;
}

// Number of terms of the log1p series (1/3, 1/5, ..., 1/41).
const int LOG1P_TERMS = 20;

} // namespace

double det_exp(double x) {
    if (x != x) return x; // NaN in, NaN out
    if (x > EXP_OVERFLOW) return std::numeric_limits<double>::infinity();
    if (x < EXP_UNDERFLOW) return 0.0;

    // 1. Write x = k*ln2 + r with k a whole number and |r| <= ln2/2 (about 0.35).
    double kd = std::floor(x * INV_LN2 + 0.5);
    int k = static_cast<int>(kd);
    double r = (x - kd * LN2_HI) - kd * LN2_LO;

    // 2. exp(r) = 1 + r + r*r*Q(r), where Q(r) = 1/2! + r/3! + r*r/4! + ... + r^12/14! is
    //    evaluated by Horner's rule (innermost term first).
    double q = 1.0 / FACTORIAL[14];
    for (int n = 13; n >= 2; --n) q = q * r + 1.0 / FACTORIAL[n];
    double p = 1.0 + (r + (r * r) * q);

    // 3. exp(x) = exp(r) * 2^k. The scaling is exact, except when the answer is a subnormal
    //    number (k < -1000): then it is done in two steps so that the only rounding is the last
    //    multiplication, which every IEEE machine performs identically.
    if (k > 1000) return (p * power_of_two(k - 1000)) * power_of_two(1000);
    if (k < -1000) return (p * power_of_two(k + 1000)) * power_of_two(-1000);
    return p * power_of_two(k);
}

double det_log1p(double z) {
    if (z != z) return z; // NaN in, NaN out
    if (z == 0.0) return z;

    // log(1+z) = 2*atanh(s) with s = z/(2+z), and atanh(s) = s + s^3/3 + s^5/5 + ...
    // For z in (0, 1] we have s in (0, 1/3], so the series converges fast (w = s*s <= 1/9).
    double s = z / (2.0 + z);
    double w = s * s;
    double r = 1.0 / static_cast<double>(2 * (LOG1P_TERMS - 1) + 3);
    for (int m = LOG1P_TERMS - 2; m >= 0; --m) r = r * w + 1.0 / static_cast<double>(2 * m + 3);
    double two_s = 2.0 * s;
    return two_s + two_s * (w * r);
}
