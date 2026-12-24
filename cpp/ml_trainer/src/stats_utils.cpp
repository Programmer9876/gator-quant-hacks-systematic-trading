// stats_utils.cpp -- see stats_utils.hpp for the plain-words explanation.
#include "stats_utils.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

double seq_mean(const std::vector<double>& v) {
    double sum = 0.0;
    for (size_t i = 0; i < v.size(); ++i) sum += v[i];
    return sum / static_cast<double>(v.size());
}

double seq_sd_population(const std::vector<double>& v, double mean) {
    double sumsq = 0.0;
    for (size_t i = 0; i < v.size(); ++i) {
        double d = v[i] - mean;
        sumsq += d * d;
    }
    return std::sqrt(sumsq / static_cast<double>(v.size()));
}

double seq_sd_sample(const std::vector<double>& v, double mean) {
    double sumsq = 0.0;
    for (size_t i = 0; i < v.size(); ++i) {
        double d = v[i] - mean;
        sumsq += d * d;
    }
    size_t n = v.size();
    if (n < 2) return std::numeric_limits<double>::quiet_NaN();
    return std::sqrt(sumsq / static_cast<double>(n - 1));
}

bool is_constant(const std::vector<double>& v) {
    const auto [lo, hi] = std::minmax_element(v.begin(), v.end());
    return *hi - *lo <= 1e-12 * std::max(std::fabs(*lo), std::fabs(*hi));
}

double quantile_linear(std::vector<double> data, double q) {
    std::sort(data.begin(), data.end());
    size_t n = data.size();
    if (n == 0) return std::numeric_limits<double>::quiet_NaN();
    if (n == 1) return data[0];
    // numpy 'linear' (type 7): position h in [0, n-1], linearly
    // interpolate between the two neighbouring sorted values.
    double h = (static_cast<double>(n) - 1.0) * q;
    double lo_d = std::floor(h);
    size_t lo = static_cast<size_t>(lo_d);
    if (lo >= n - 1) return data[n - 1];
    double frac = h - lo_d;
    // BUG FIX (notes/ML_SPEC.md "Integration notes"): numpy's 'linear' / type-7
    // interpolation (the spec's reference for this exact-equality statistic) does
    // NOT always compute `lo + frac*(hi-lo)`. Internally (numpy's `_lerp` helper) it
    // computes that way only when frac < 0.5; when frac >= 0.5 it computes
    // `hi - (hi-lo)*(1-frac)` instead. Both formulas are the same REAL number, but
    // floating-point rounding can land on a different last bit, so always using the
    // first formula disagreed with numpy (and so with trainer_py.py, which calls
    // numpy directly) in about 1 case in 300.
    double a = data[lo];
    double b = data[lo + 1];
    if (frac >= 0.5) return b - (b - a) * (1.0 - frac);
    return a + frac * (b - a);
}

double pearson_correlation(const std::vector<double>& x, const std::vector<double>& y) {
    size_t n = x.size();
    double mx = seq_mean(x);
    double my = seq_mean(y);
    double cov = 0.0, vx = 0.0, vy = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double dx = x[i] - mx;
        double dy = y[i] - my;
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    double denom = std::sqrt(vx * vy);
    if (denom <= 0.0 || is_constant(x) || is_constant(y)) return std::numeric_limits<double>::quiet_NaN();
    return cov / denom;
}
