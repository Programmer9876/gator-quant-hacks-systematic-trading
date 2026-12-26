#include "opt_math.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

#include "mat.hpp"
#include "stats.hpp"

namespace cme::opt {

namespace ch = std::chrono;

int serial(int d) {
    const ch::year_month_day x{ch::year(d / 10000), ch::month(static_cast<unsigned>(d / 100 % 100)), ch::day(static_cast<unsigned>(d % 100))};
    return static_cast<int>(ch::sys_days(x).time_since_epoch().count());
}

int yyyymmdd(int s) {
    const ch::year_month_day x{ch::sys_days(ch::days(s))};
    return static_cast<int>(x.year()) * 10000 + static_cast<int>(static_cast<unsigned>(x.month())) * 100 + static_cast<int>(static_cast<unsigned>(x.day()));
}

int weekday(int s) { return ((s + 3) % 7 + 7) % 7; }            // 1970-01-01 was a Thursday

bool monthly_expiry(int d) {
    const int first = serial(d / 100 * 100 + 1), third_friday = first + (4 - weekday(first) + 7) % 7 + 14;
    return std::abs(serial(d) - third_friday) <= 1;
}

// Good Friday, the only holiday that can fall on the third Friday of a month: two days before Easter (Gregorian rule of Meeus, Jones and Butcher).
static int good_friday(int y) {
    const int a = y % 19, b = y / 100, c = y % 100, h = (19 * a + b - b / 4 - (b - (b + 8) / 25 + 1) / 3 + 15) % 30;
    const int l = (32 + 2 * (b % 4) + 2 * (c / 4) - h - c % 4) % 7, k = h + l - 7 * ((a + 11 * h + 22 * l) / 451) + 114;
    return serial(y * 10000 + k / 31 * 100 + k % 31 + 1) - 2;
}

int last_trading_day(int d) {
    const int s = serial(d), friday = s - (weekday(s) == 5 ? 1 : 0);
    return friday - (friday == good_friday(d / 10000) ? 1 : 0);
}

double norm_pdf(double x) { return 0.3989422804014326779 * std::exp(-0.5 * x * x); }

double black(double F, double K, double sd, double D, bool put) {
    if (!(sd > 0)) return D * std::max(put ? K - F : F - K, 0.0);
    const double d1 = std::log(F / K) / sd + 0.5 * sd, d2 = d1 - sd;
    return put ? D * (K * norm_cdf(-d2) - F * norm_cdf(-d1)) : D * (F * norm_cdf(d1) - K * norm_cdf(d2));
}

double black_delta(double F, double K, double sd, bool put) {
    const double d1 = sd > 0 ? std::log(F / K) / sd + 0.5 * sd : (F > K ? 40.0 : F < K ? -40.0 : 0.0);
    return put ? -norm_cdf(-d1) : norm_cdf(d1);
}

double black_vega(double F, double K, double sd, double D) {
    return sd > 0 ? D * F * norm_pdf(std::log(F / K) / sd + 0.5 * sd) : 0.0;
}

double implied_sd(double price, double F, double K, double D, bool put) {
    if (!(F > 0) || !(K > 0) || !(D > 0) || !(price > 0)) return kNaN;
    // Work with the out-of-the-money side: the other one is the same number plus a large known part, which costs digits.
    const bool itm = put ? K > F : F > K, side = itm ? !put : put;
    const double p = itm ? price - D * std::fabs(F - K) : price;
    if (!(p > (itm ? 1e-9 * F : 0.0)) || p >= D * std::min(F, K)) return kNaN;                    // a rest that is only rounding is no time value
    double lo = 0.0, hi = 0.5;
    while (black(F, K, hi, D, side) < p) { lo = hi; hi *= 2; if (hi > 100) return kNaN; }
    // Newton steps, kept inside a shrinking bracket. The starting point is the inflection point, from where Newton cannot overshoot
    // twice (Manaster & Koehler 1982).
    double x = std::clamp(std::sqrt(2.0 * std::fabs(std::log(F / K))), lo + 1e-9, hi);
    for (int i = 0; i < 200; ++i) {
        const double f = black(F, K, x, D, side) - p;
        (f > 0 ? hi : lo) = x;
        const double v = black_vega(F, K, x, D), step = v > 0 ? f / v : 0.0;
        double y = x - step;
        if (!(v > 0) || !(y > lo && y < hi)) y = 0.5 * (lo + hi);
        if (std::fabs(y - x) <= 1e-13 * (1.0 + x) || hi - lo <= 1e-15 * hi) return y;
        x = y;
    }
    return x;
}

}  // namespace cme::opt
