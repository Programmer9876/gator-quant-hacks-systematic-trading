// opt_ai_price.cpp -- "pricer": works out by itself what every structure on the menu is worth and compares it with today's quotes.
//
// 1  How much will the fund move until the deal is over? The variance of the next 5, 21 and 42 days from that of the last 5, 21 and 63 days
//    and from the option market's own number, in logarithms (Corsi's HAR model with implied volatility); refitted every quarter.
// 2  How do such moves look? The shape (fat tails, a long left side) is that of all finished windows of the past, each divided by the
//    forecast of its first day, mixed with the bell curve while there are few of them. It replaces the bell curve in the price.
// 3  Edge = average value of the structure at its end over all those moves - what we pay for it at today's bid and ask, after fees. A
//    structure that ends before its options keeps the volatility it was quoted with. With a hedge the direction does not count; without,
//    the fund earns kPremium a year above bills: an assumption, not something learnt from 2009 to 2014.
// 4  How much of such an edge came true so far? One share for all structures together (we start at one half and learn), and what a
//    structure missed on average, pulled towards zero. Every edge of the past counts as it was seen on its day, never worked out again.
#include <algorithm>
#include <array>
#include <cmath>

#include "opt_league.hpp"
#include "opt_math.hpp"

namespace cme::opt {
namespace {

constexpr int kStart = 315, kTerms = 3, kIn = 5, kShapes = 101;
constexpr std::array<int, kTerms> kTerm = {5, 21, 42};                // trading days
constexpr double kPremium = 0.04, kFee = 0.0065;
constexpr std::array<double, kIn> kFirst = {0.0, 0.1, 0.2, 0.2, 0.5};     // what we believe before the first window: mostly the options, a bit of each past

std::size_t u(int t) { return static_cast<std::size_t>(t); }

double bell(double part) {                                            // the value below which a share `part` of the bell curve lies
    double lo = -10, hi = 10;
    for (int i = 0; i < 60; ++i) { const double x = 0.5 * (lo + hi); (0.5 * std::erfc(-x / std::sqrt(2.0)) < part ? lo : hi) = x; }
    return 0.5 * (lo + hi);
}

struct Past { Vec sum, path; Mat in; };                               // running sum of squared returns, log of the total return, inputs of step 1

Past past(const OptGame& g, const OptFund& f) {
    const Vec &close = f.chain->col("close"), &gift = f.chain->col("dividend"), iv = signal(*f.smile, "iv");
    Past p{Vec(u(g.T), 0.0), Vec(u(g.T), 0.0), Mat(g.T, kIn)};
    for (int t = f.first + 1; t < g.T; ++t) {
        const std::size_t i = u(t - f.first);
        const double r = std::log((close[i] + gift[i]) / close[i - 1]);
        p.path[u(t)] = p.path[u(t) - 1] + r;
        p.sum[u(t)] = p.sum[u(t) - 1] + r * r;
    }
    const auto level = [](double daily) { return std::log(std::max(daily, 0.03 * 0.03 / kDaysPerYear)); };      // nothing is calmer than 3% a year
    for (int t = f.first + 63; t < g.T; ++t) {
        const double v = iv[u(t - f.first)] / 100.0;
        if (!has(v)) continue;
        p.in(t, 0) = 1.0;
        int k = 1;
        for (int n : {5, 21, 63}) p.in(t, k++) = level((p.sum[u(t)] - p.sum[u(t - n)]) / n);
        p.in(t, k) = level(v * v / kDaysPerYear);
    }
    return p;
}

using Weights = std::array<double, kIn>;

// Least squares, pulled towards kFirst as if 40 windows had shown exactly that.
Weights fit_variance(const OptGame& g, const std::vector<Past>& p, int term, int fit) {
    std::array<std::array<double, kIn + 1>, kIn> a{};
    double n = 0;
    std::array<double, kIn> size{};
    for (std::size_t f = 0; f < p.size(); ++f) for (int t = g.fund[f].first; t + term <= fit; ++t) {
        const double* x = p[f].in.row(t);
        if (!has(x[0])) continue;
        double y = std::log(std::max((p[f].sum[u(t + term)] - p[f].sum[u(t)]) / term, 0.03 * 0.03 / kDaysPerYear));
        for (int i = 0; i < kIn; ++i) y -= kFirst[u(i)] * x[i];
        for (int i = 0; i < kIn; ++i) { for (int j = 0; j < kIn; ++j) a[u(i)][u(j)] += x[i] * x[j]; a[u(i)][kIn] += x[i] * y; size[u(i)] += x[i] * x[i]; }
        ++n;
    }
    Weights w = kFirst;
    if (n < 100) return w;
    const double windows = n / term / (static_cast<double>(p.size()) / 1.4);                 // overlapping days and funds that move together count once
    for (int i = 0; i < kIn; ++i) a[u(i)][u(i)] += 40.0 / windows * size[u(i)] / kIn;
    for (int c = 0; c < kIn; ++c) {                                                           // Gauss, with the largest number of the column on top
        int top = c;
        for (int r = c + 1; r < kIn; ++r) if (std::fabs(a[u(r)][u(c)]) > std::fabs(a[u(top)][u(c)])) top = r;
        std::swap(a[u(c)], a[u(top)]);
        if (std::fabs(a[u(c)][u(c)]) < 1e-12) return w;
        for (int r = 0; r < kIn; ++r) if (r != c) {
            const double by = a[u(r)][u(c)] / a[u(c)][u(c)];
            for (int k = c; k <= kIn; ++k) a[u(r)][u(k)] -= by * a[u(c)][u(k)];
        }
    }
    for (int i = 0; i < kIn; ++i) w[u(i)] += a[u(i)][kIn] / a[u(i)][u(i)];
    return w;
}

double variance(const Weights& w, const double* x) {
    double y = 0;
    for (int i = 0; i < kIn; ++i) y += w[u(i)] * x[i];
    return std::exp(y);
}

// Moves of all finished windows in units of their forecast, as kShapes equally likely values with mean 0.
Vec shapes(const OptGame& g, const std::vector<Past>& p, const Weights& w, int term, int fit) {
    Vec z;
    for (std::size_t f = 0; f < p.size(); ++f) for (int t = g.fund[f].first; t + term <= fit; ++t) if (const double* x = p[f].in.row(t); has(x[0]))
        z.push_back((p[f].path[u(t + term)] - p[f].path[u(t)]) / std::sqrt(term * variance(w, x)));
    Vec out(kShapes);
    double m = 0, q = 0;
    for (double x : z) m += x / static_cast<double>(z.size());
    for (double x : z) q += (x - m) * (x - m) / static_cast<double>(z.size());
    const double windows = static_cast<double>(z.size()) / term / (static_cast<double>(p.size()) / 1.4), trust = windows / (windows + 40.0);
    const double width = std::sqrt(clip(trust * q + (1 - trust), 0.5, 2.0));
    std::sort(z.begin(), z.end());
    for (int i = 0; i < kShapes; ++i) {
        const double part = (i + 0.5) / kShapes, normal = bell(part) * width;
        double seen = normal;
        if (z.size() > 1) { const double at = part * static_cast<double>(z.size() - 1); const auto k = static_cast<std::size_t>(at); seen = z[k] + (at - static_cast<double>(k)) * (z[std::min(k + 1, z.size() - 1)] - z[k]) - m; }
        out[u(i)] = trust * seen + (1 - trust) * normal;
    }
    return out;
}

struct Views { std::array<Weights, kTerms> w; std::array<Vec, kTerms> z; };

// What we expect a structure bought at today's quotes to earn, as a share of the fund's price.
double edge(const OptFund& f, const Spec& k, int row, const double* in, const Views& v) {
    const std::vector<Picked> legs = pick_legs(*f.smile, k, row);
    if (legs.empty()) return kNaN;
    const int today = f.chain->day[u(row)];
    int near = 1 << 30;
    for (const Picked& l : legs) near = std::min(near, l.last - today);
    const int hold = std::max(near - k.exit, 1);                                             // calendar days until the deal is over
    const double n = std::max(1.0, hold * kDaysPerYear / 365.0);
    double daily[kTerms];
    for (int i = 0; i < kTerms; ++i) daily[i] = variance(v.w[u(i)], in);
    int i = 0;
    while (i + 2 < kTerms && n > kTerm[u(i + 1)]) ++i;
    const double part = clip((n - kTerm[u(i)]) / (kTerm[u(i + 1)] - kTerm[u(i)]), 0.0, 1.0), sd = std::sqrt(n * (daily[i] + part * (daily[i + 1] - daily[i])));
    const Vec& z = v.z[u(part < 0.5 ? i : i + 1)];
    double grow[kShapes], mean = 0;
    for (int j = 0; j < kShapes; ++j) mean += (grow[j] = std::exp(sd * z[u(j)])) / kShapes;
    const double drift = k.hedge < 0 ? std::exp(kPremium * hold / 365.0) : 1.0;
    double sum = 0;
    for (const Picked& l : legs) {
        const double half = 0.5 * (l.ask - l.bid), rest = l.sd * std::sqrt(static_cast<double>(l.last - today - hold) / std::max(l.last - today, 1));
        const bool over = l.last - today <= hold;
        double worth = 0;
        for (double x : grow) worth += black(l.F * x / mean * drift, l.K, over ? 0.0 : rest, l.D, l.put) / kShapes;
        sum += l.ratio * (worth - 0.5 * (l.ask + l.bid)) - std::fabs(l.ratio) * (half + kFee) * (over ? 1.0 : 2.0);
    }
    return sum / f.chain->col("close")[u(row)];
}

std::vector<Mat> pricer(const OptGame& g, const OptTraderCfg& cfg) {
    std::vector<Past> p;
    for (const OptFund& f : g.fund) p.push_back(past(g, f));
    std::vector<Mat> raw(g.fund.size(), Mat(g.T, g.M)), out = raw;
    const double funds = static_cast<double>(g.fund.size()), alike = 1.0 / (1.0 + 0.6 * (funds - 1.0));    // the funds move together: each deal counts for less
    for (const Quarter& q : quarters(g, kStart)) {
        Views v;
        for (int i = 0; i < kTerms; ++i) { v.w[u(i)] = fit_variance(g, p, kTerm[u(i)], q.fit); v.z[u(i)] = shapes(g, p, v.w[u(i)], kTerm[u(i)], q.fit); }
#pragma omp parallel for collapse(2) schedule(dynamic, 4)
        for (std::size_t f = 0; f < g.fund.size(); ++f) for (int t = q.from; t < q.to; ++t) {
            const double* x = p[f].in.row(t);
            if (!has(x[0])) continue;
            for (int k = 0; k < g.M; ++k) if (const double unit = g.fund[f].unit(t, k); has(unit))
                if (const double y = edge(g.fund[f], g.menu[u(k)], t - g.fund[f].first, x, v) * unit / 0.10 / std::sqrt(g.life[u(k)]); has(y)) raw[f](t, k) = clip(y, -1.5, 1.5);
        }
        if (q.to <= cfg.first) continue;
        Vec miss(u(g.M), 0.0);
        double share = 0.5;
        struct Sum { double n = 0, x = 0, y = 0, xx = 0, xy = 0; };
        std::vector<Sum> s(u(g.M));
        for (int k = 0; k < g.M; ++k) {
            const double each = alike / std::max(1.0, g.life[u(k)] * kDaysPerYear);
            for (std::size_t f = 0; f < g.fund.size(); ++f) for (int t = kStart; t < q.fit; ++t) if (g.known(g.fund[f], t, k, q.fit) && has(raw[f](t, k))) {
                const double x = raw[f](t, k), y = g.fund[f].reward(t, k);
                Sum& a = s[u(k)];
                a.n += each; a.x += each * x; a.y += each * y; a.xx += each * x * x; a.xy += each * x * y;
            }
        }
        for (int round = 0; round < 50; ++round) {
            double top = 16.0 * 0.5, bottom = 16.0;                                           // the share before any deal: 0.5 +- 0.25
            for (int k = 0; k < g.M; ++k) {
                const Sum& a = s[u(k)];
                miss[u(k)] = (a.y - share * a.x) / (a.n + 1.0 / (0.25 * g.life[u(k)]));       // a yearly Sharpe ratio of 0.5 is what can be missing
                top += (a.xy - miss[u(k)] * a.x) / 3.0; bottom += a.xx / 3.0;                 // the structures are alike: a third of them are independent
            }
            share = clip(top / bottom, 0.0, 1.0);
        }
        for (std::size_t f = 0; f < g.fund.size(); ++f) for (int t = std::max(q.from, cfg.first); t < q.to; ++t) for (int k = 0; k < g.M; ++k)
            if (has(raw[f](t, k))) out[f](t, k) = miss[u(k)] + share * raw[f](t, k);
    }
    return out;
}

}  // namespace

void add_opt_price(std::vector<OptTrader>& a) {
    a.push_back({"pricer", "model", "prices the menu with its own forecast of volatility and tails and rates what the quotes leave on the table", pricer});
}

}  // namespace cme::opt
