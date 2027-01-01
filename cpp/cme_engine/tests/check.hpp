// check.hpp -- the small test framework of cme_tests and the made-up markets the tests share.
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <set>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "commands.hpp"
#include "rng.hpp"
#include "rules.hpp"
#include "stats.hpp"

namespace cme::opt { class Chain; }

namespace cme::test {

using std::size_t;
using List = std::initializer_list<double>;

// ---------------------------------------------------------------------------------------------------- small tools
inline int checks = 0, failed = 0;
inline std::string at;                                  // the case at work (a rule, a seed), printed with every failure

inline bool check(bool ok, int line, const std::string& what) {
    ++checks;
    if (!ok && ++failed <= 50)
        std::printf("  FAILED line %d: %s%s%s\n", line, what.c_str(), at.empty() ? "" : "  <- ", at.c_str());
    return ok;
}

inline void near(double got, double want, double tol, int line, const std::string& what) {
    const bool ok = (std::isnan(got) && std::isnan(want)) || std::fabs(got - want) <= tol;
    char b[120] = "";
    if (!ok) std::snprintf(b, sizeof b, " = %.12g, should be %.12g", got, want);
    check(ok, line, what + b);
}

inline void near_all(const double* got, List want, double tol, int line, const std::string& what) {
    int i = 0;
    for (double w : want) { near(got[i], w, tol, line, what + "[" + std::to_string(i) + "]"); ++i; }
}

template <class F> bool throws(F f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

#define CHECK(x) check((x), __LINE__, #x)
#define NEAR(got, want, tol) near((got), (want), (tol), __LINE__, #got)
#define NEAR_ALL(got, want, tol) near_all((got), want, (tol), __LINE__, #got)
#define THROWS(x) check(throws([&] { (void)(x); }), __LINE__, "no error raised: " #x)

inline void use_threads([[maybe_unused]] int n) {
#ifdef _OPENMP
    omp_set_num_threads(n);
#endif
}

inline bool same_bits(const double* a, const double* b, size_t n) { return std::memcmp(a, b, n * sizeof(double)) == 0; }
inline bool same_bits(const Vec& a, const Vec& b, int n) { return same_bits(a.data(), b.data(), static_cast<size_t>(n)); }
inline bool same_bits(const Mat& a, const Mat& b, int rows) {
    return a.N == b.N && same_bits(a.a.data(), b.a.data(), static_cast<size_t>(rows) * static_cast<size_t>(a.N));
}
inline std::array<const Mat*, 5> tables(const Panel& p) { return {&p.price, &p.chg, &p.carry, &p.ok, &p.roll}; }
inline std::array<const Mat*, 5> tables(const Derived& d) { return {&d.sig, &d.z, &d.cumz, &d.adj, &d.live}; }
template <class X> bool same_tables(const X& a, const X& b, int rows) {
    for (size_t k = 0; k < 5; ++k) if (!same_bits(*tables(a)[k], *tables(b)[k], rows)) return false;
    return true;
}

// Largest difference between two tables, relative to the size of the numbers; infinite if one has a value the other lacks.
inline double gap(const Mat& a, const Mat& b) {
    double g = 0.0;
    for (size_t i = 0; i < a.a.size(); ++i) {
        const double x = a.a[i], y = b.a[i];
        if (has(x) != has(y)) return INFINITY;
        if (has(x)) g = std::max(g, std::fabs(x - y) / (1.0 + std::max(std::fabs(x), std::fabs(y))));
    }
    return g;
}

// ---------------------------------------------------------------------------------------------------- made-up data
// A calendar that counts day by day, to check the engine's formula against.
struct Day {
    int y = 1970, m = 1, d = 1, w = 3;           // a Thursday; w = 0 is Monday
    int length() const {
        if (m == 2) return 28 + ((y % 4 == 0 && y % 100 != 0) || y % 400 == 0);
        return m == 4 || m == 6 || m == 9 || m == 11 ? 30 : 31;
    }
    int ymd() const { return y * 10000 + m * 100 + d; }
    void next() { w = (w + 1) % 7; if (++d > length()) { d = 1; if (++m > 12) { m = 1; ++y; } } }
};

// All weekdays; with `holidays`, the last and the third last one of every third month are missing.
inline std::vector<int> weekdays(int from, int n, bool holidays = false) {
    std::vector<int> v;
    for (Day q; static_cast<int>(v.size()) < n; q.next()) {
        if (q.ymd() < from || q.w >= 5) continue;
        int left = 0;
        for (Day r = q; r.m == q.m; r.next()) left += r.w < 5;
        if (!holidays || q.m % 3 || (left != 1 && left != 3)) v.push_back(q.ymd());
    }
    return v;
}

// Every market quoted at 100 on every weekday, nothing ever moves, one risk group.
inline Panel blank(int T, int N, int from) {
    Panel p;
    p.T = T; p.N = N; p.date = weekdays(from, T);
    for (int j = 0; j < N; ++j) { p.sym.push_back("M" + std::to_string(j)); p.cls.push_back("A"); }
    const auto n = static_cast<size_t>(N);
    p.mult = Vec(n, 10.0); p.tick = Vec(n, 0.01); p.fee = Vec(n, 1.0); p.half_spread = Vec(n, 0.05);
    p.price = Mat(T, N, 100.0); p.chg = p.carry = p.roll = Mat(T, N, 0.0); p.ok = Mat(T, N, 1.0);
    p.index_groups();
    return p;
}

// Derived numbers by hand: every market live, the same volatility everywhere. (derive() first, so nothing is left empty.)
inline Derived flat(const Panel& p, double sig) {
    Derived d = derive(p);
    d.live = Mat(p.T, p.N, 1.0); d.sig = d.z = d.cumz = d.adj = Mat(p.T, p.N, sig);
    return d;
}

// Nine markets that look like the real ones: groups that move together, slow trends, changing volatility, jumps, missing
// quotes, rolls, a late starter (ZN), one that falls silent for a while (SI) or at the end (NQ), one that is at times too
// expensive (PL) and one whose roll yield is unknown for some months (ZF).
// All moves are whole 64ths of a point, so their sums are exact; the mirror test needs that.
inline Panel market(int T, int from, std::uint64_t seed) {
    constexpr int N = 9;
    Panel p = blank(T, N, from);
    p.sym = {"ES", "NQ", "YM", "ZF", "ZB", "ZN", "GC", "SI", "PL"};
    p.cls = {"EQUITY", "EQUITY", "EQUITY", "RATES", "RATES", "RATES", "METALS", "METALS", "METALS"};
    p.index_groups();
    Rng r(seed);
    Vec size(N), level(N), logv(N, 0.0), drift(N, 0.0), wait(N, 0.0), rolled(N, 0.0);
    for (int j = 0; j < N; ++j) {
        size[j] = std::ldexp(1.0, j % 5);        // a typical day: 1, 2, 4, 8 or 16 points
        level[j] = 300.0 * size[j];
        p.mult[j] = std::pow(10.0, j % 4);
        p.tick[j] = p.half_spread[j] = size[j] / 64.0;
        p.fee[j] = (j == 8 ? 0.14 : 0.01) * size[j] * p.mult[j];
    }
    for (int t = 0; t < T; ++t) {
        const double common[] = {r.normal(), r.normal(), r.normal()};
        for (int j = 0; j < N; ++j) {
            logv[j] = 0.97 * logv[j] + 0.08 * r.normal();
            drift[j] = 0.99 * drift[j] + 0.014 * r.normal();
            const double jump = r.uniform() < 0.01 ? 4.0 : 1.0, shock = 0.6 * common[j / 3] + 0.8 * r.normal() + drift[j];
            wait[j] += std::round(64.0 * size[j] * std::exp(logv[j]) * jump * shock) / 64.0;
            const bool began = j != 5 || t >= 400, ended = j == 1 && T > 30 && t >= T - 2;
            const bool silent = ended || (j == 7 && t >= 1000 && t < 1012);
            const bool quoted = began && !silent && (r.uniform() >= 0.03 || t == 0);
            const bool first = t == 0 || std::isnan(p.price(t - 1, j));
            p.ok(t, j) = quoted;
            if (quoted) {                        // moves on days without a quote are booked on the next quote
                if (!first) { p.chg(t, j) = wait[j]; level[j] += wait[j] + rolled[j]; }
                wait[j] = rolled[j] = 0.0;
                if ((t + 5 * j) % 63 == 0) { p.roll(t, j) = 1.0; rolled[j] = 0.5 * size[j]; }
            }
            p.price(t, j) = quoted || !first ? level[j] : kNaN;
            const bool known = r.uniform() >= 0.04 && !(j == 3 && t >= 450 && t < 630);
            p.carry(t, j) = known ? size[j] * 16.0 * (0.4 * std::sin(j + t / 40.0) + 0.1 * r.normal()) : kNaN;
        }
    }
    return p;
}

// Daily returns that Python can copy digit for digit: sums of four numbers of a tiny generator, some memory, crash days.
inline Vec returns(int n, std::uint64_t seed, double mean) {
    Vec x;
    double prev = 0.0;
    for (int i = 0; i < n; ++i) {
        double q = 0.0;
        for (int k = 0; k < 4; ++k) {
            seed = (seed * 1103515245 + 12345) % 2147483648;
            q += static_cast<double>(seed) / 2147483648.0;
        }
        double v = mean + 0.01 * (q - 2.0) + 0.2 * prev;
        if (seed % 97 == 0) v -= 0.03;
        x.push_back(v); prev = v;
    }
    return x;
}

// ---------------------------------------------------------------------------------------------------- groups in test_options.cpp
void option_math();
void option_margin();
void option_language();
void option_accounts();
void option_laws();
void option_signals();                // test_option_signals.cpp
void small_gaps();                    // test_gaps.cpp
struct World {                    // a made-up fund and its options
    double rate = 0.02;
    int from = 20120103;
    double dear = 1.0;            // 1.2: options cost 20% more volatility than the fund has
    double swing = 0;             // the price of options goes up and down by this share around `dear`, once a year
    double leap = 1.0;            // the price is multiplied by this on day 100
    bool fair = false;            // one volatility for ever and for every strike: apart from `dear` and the bid-ask gap nobody can win with options
};
opt::Chain made_up(int T, std::uint64_t seed, const World& w = {});

// ---------------------------------------------------------------------------------------------------- groups in test_opt_league.cpp
void league_deals();
void league_timing();
void league_sizes();
void league_account();
void league_learners();
void league_council();
void league_contest();

// ---------------------------------------------------------------------------------------------------- groups in test_cross.cpp
void cross_calendar();
void cross_baskets();
void cross_planted_peeks();
void cross_same_market_twice();
void cross_every_rule();
void cross_timing();
void cross_equal_prices();

// ---------------------------------------------------------------------------------------------------- groups in test_ai.cpp
void neural_kit();
void learning_inputs();
void arena_math();
void every_trader(); void nothing_to_learn_from(); void every_first_session();
void linear_traders_twice();          // test_ai_twice.cpp

// ---------------------------------------------------------------------------------------------------- group in test_genes.cpp
void formula_writer();

}  // namespace cme::test
