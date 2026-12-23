// mat.hpp -- a table of numbers with one row per day and one column per market.
//
// Plain words: almost everything in this program is such a table (prices, forecasts, positions). An empty cell is NaN
// ("not a number"), which means "no value / no opinion". Never compile this project with -ffast-math: that option
// makes NaN checks unreliable.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace cme {

inline constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
inline constexpr double kDaysPerYear = 252.0;

inline bool has(double x) { return std::isfinite(x); }
inline double clip(double x, double lo, double hi) { return std::min(hi, std::max(lo, x)); }

struct Mat {
    int T = 0, N = 0;
    std::vector<double> a;

    Mat() = default;
    Mat(int rows, int cols, double fill = kNaN)
        : T(rows), N(cols), a(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols), fill) {}

    double& operator()(int t, int j) { return a[static_cast<std::size_t>(t) * static_cast<std::size_t>(N) + static_cast<std::size_t>(j)]; }
    double operator()(int t, int j) const { return a[static_cast<std::size_t>(t) * static_cast<std::size_t>(N) + static_cast<std::size_t>(j)]; }
    double* row(int t) { return a.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(N); }
    const double* row(int t) const { return a.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(N); }
    bool same_shape(const Mat& o) const { return T == o.T && N == o.N; }
};

using Vec = std::vector<double>;

}  // namespace cme
