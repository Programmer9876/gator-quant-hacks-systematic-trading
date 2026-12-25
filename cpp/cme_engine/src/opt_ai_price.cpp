// opt_ai_price.cpp -- "pricer": works out by itself what every structure on the menu is worth and compares it with today's quotes.
//
// 1  How much will the fund move until the deal is over? The average variance of the next 5, 21 and 42 days from that of the last 5, 21 and
//    63 days and from the option market's own number, in logarithms (Corsi's HAR model with implied volatility); refitted every quarter.
// 2  How do such moves look? The shape (fat tails, a long left side) is that of all finished windows of the past, each divided by what
//    today's fit says about it, mixed with the bell curve while there are few of them. It replaces the bell curve in the price.
// 3  Edge = average value of the structure at its end over all those moves - what we pay for it at today's bid and ask, after fees and the
//    trades of the hedge. A structure that ends before its options keeps the volatility it was quoted with, and closing it costs as much as
//    today. With a hedge the direction does not count, only the squares of the single days. Without one the whole move counts, and the fund
//    earns kPremium a year above bills: an assumption, not something learnt from 2009 to 2014.
// 4  How much of such an edge came true so far? One share for all structures together (we start at one half and learn), and what a
//    structure missed on average, pulled towards zero. Every edge of the past counts as it was seen on its day, never worked out again.
//
// Time is counted in trading days: from Monday to Friday a fund moves on four days, from Friday to Monday on one. A deal starts the day after
// the decision, but its edge is that of the options we would have picked today.
//
// Seen in made-up worlds whose truth is known: the average edge misses the average result of the deals by 0.01 of a usual one, by 0.06 at most
// for a single structure. When falls are often followed by rises, sellers without a hedge earn up to 0.13 more than their edge says. Timing helps
// when the price of options swings. When they are always too dear by about the same amount, plain memory does about as well, and better in the
// most lifelike of these worlds. A crash is not seen coming: options that look dear are sold at full size until the day of the fall.
#include <algorithm>
#include <array>
#include <cmath>

#include "opt_league.hpp"
#include "opt_math.hpp"

namespace cme::opt {
namespace {

constexpr int kStart = 315, kTerms = 3, kIn = 5, kShapes = 101;       // kStart: first row with an edge, after a year and a quarter
constexpr std::array<int, kTerms> kTerm = {5, 21, 42};                // trading days
constexpr double kPremium = 0.04, kFee = 0.0065, kShare = 0.005;      // yearly; dollars per share on an option; dollars per share of the fund
constexpr std::array<double, kIn> kFirst = {0.0, 0.1, 0.2, 0.2, 0.5};     // what we believe before the first window: mostly the options, a bit of each past

std::size_t u(int t) { return static_cast<std::size_t>(t); }

double bell(double part) {                                            // the value below which a share `part` of the bell curve lies
    double lo = -10, hi = 10;
    for (int i = 0; i < 60; ++i) { const double x = 0.5 * (lo + hi); (0.5 * std::erfc(-x / std::sqrt(2.0)) < part ? lo : hi) = x; }
    return 0.5 * (lo + hi);
}

double trading_days(int from, int to) {                               // after day `from`, up to and with day `to`, at least 1
    int n = 0;
    for (int d = from + 1; d <= to; ++d) n += weekday(d) < 5;
    return std::max(1.0, n * kDaysPerYear / 261.0);                   // 9 of the 261 weekdays of a year are holidays
}

// The funds move together: of n cases, `most` of them from one fund, each counts for so much.
double alike(double n, double most) { return n > 0 ? 1.0 / (1.0 + 0.6 * (n / most - 1.0)) : 0.0; }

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

// All windows of `term` days that are over at the close of row `fit`: the inputs of the evening before, variance per day and total return.
struct Window { const double* x; double variance, move; };
struct Windows { std::vector<Window> all; double trust = 0; };        // trust: 0 without any, 1/2 with 40 that have nothing in common, then towards 1

Windows finished(const OptGame& g, const std::vector<Past>& p, int term, int fit) {
    Windows w;
    double most = 0;
    for (std::size_t f = 0; f < p.size(); ++f) {
        const std::size_t before = w.all.size();
        for (int t = g.fund[f].first; t + term <= fit; ++t) if (const double* x = p[f].in.row(t); has(x[0]))
            w.all.push_back({x, (p[f].sum[u(t + term)] - p[f].sum[u(t)]) / term, p[f].path[u(t + term)] - p[f].path[u(t)]});
        most = std::max(most, static_cast<double>(w.all.size() - before));
    }
    const double n = static_cast<double>(w.all.size()), windows = n / term * alike(n, most);      // days that overlap count once
    w.trust = windows / (windows + 40.0);
    return w;
}

using Weights = std::array<double, kIn>;

double variance(const Weights& w, const double* x) {
    double y = 0;
    for (int i = 0; i < kIn; ++i) y += w[u(i)] * x[i];
    return std::exp(y);
}

// Least squares, pulled towards kFirst as if 40 more windows had shown exactly that. In those 40 every input also moves by 0.5 on its own:
// one that has stood still so far gets no wild weight.
Weights fit_variance(const Windows& seen) {
    std::array<std::array<double, kIn + 1>, kIn> a{};
    const double n = static_cast<double>(seen.all.size());
    Weights w = kFirst;
    if (n < 100) return w;
    for (const Window& q : seen.all) {
        const double y = std::log(std::max(q.variance, 0.03 * 0.03 / kDaysPerYear) / variance(kFirst, q.x));
        for (int i = 0; i < kIn; ++i) { for (int j = 0; j < kIn; ++j) a[u(i)][u(j)] += q.x[i] * q.x[j]; a[u(i)][kIn] += q.x[i] * y; }
    }
    const double pull = (1.0 - seen.trust) / seen.trust;                                      // 40 / number of windows
    for (int i = 0; i < kIn; ++i) { for (int j = 0; j < kIn; ++j) a[u(i)][u(j)] *= 1.0 + pull; if (i) a[u(i)][u(i)] += pull * n * 0.5 * 0.5; }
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
    double came = 0, said = 0;                                                                // logarithms give the typical variance, an option costs the average one:
    for (const Window& q : seen.all) {                                                        // so the level is set by all windows together, in units of what the options
        const double by = std::exp(-q.x[kIn - 1]);                                            // said that evening, as every edge is
        came += q.variance * by;
        said += variance(w, q.x) * by;
    }
    w[0] += std::log(clip(came / said, 0.5, 2.0));
    return w;
}

// Moves of all finished windows in units of their forecast, as kShapes equally likely values with mean 0 and mean square 1. Each is the average
// of its share of the windows, not the one in the middle: the worst month must not get lost. width: how wide whole moves are against the
// squares of their single days (below 1 when a fall is often followed by a rise).
struct Shape { Vec z; double width = 1; };

Shape shapes(const Windows& seen, const Weights& w, int term) {
    Vec z, sum(1, 0.0);
    for (const Window& q : seen.all) z.push_back(q.move / std::sqrt(term * variance(w, q.x)));
    const double n = static_cast<double>(z.size());
    double m = 0, q = 0;
    for (double x : z) m += x / n;
    for (double x : z) q += (x - m) * (x - m) / n;
    const double trust = q > 0 ? seen.trust : 0.0;
    std::sort(z.begin(), z.end());
    if (trust > 0) for (double x : z) sum.push_back(sum.back() + (x - m) / std::sqrt(q));
    const auto lowest = [&](double part) {                                                    // sum of the lowest `part` of all windows
        const auto k = std::min(static_cast<std::size_t>(part * n), z.size() - 1);
        return sum[k] + (part * n - static_cast<double>(k)) * (sum[k + 1] - sum[k]);
    };
    Shape s{Vec(kShapes), std::sqrt(clip(trust * q + (1 - trust), 0.5, 2.0))};
    for (int i = 0; i < kShapes; ++i) {
        const double from = static_cast<double>(i) / kShapes, to = static_cast<double>(i + 1) / kShapes;
        s.z[u(i)] = (1 - trust) * kShapes * (norm_pdf(bell(from)) - norm_pdf(bell(to)));
        if (trust > 0) s.z[u(i)] += trust * kShapes * (lowest(to) - lowest(from)) / n;
    }
    return s;
}

struct Views { std::array<Weights, kTerms> w; std::array<Shape, kTerms> z; };

// What we expect a structure bought at today's quotes to earn, as a share of the fund's price.
double edge(const OptFund& f, const Spec& k, int row, const double* in, const Views& v) {
    const std::vector<Picked> legs = pick_legs(*f.smile, k, row);
    if (legs.empty()) return kNaN;
    const int today = f.chain->day[u(row)];
    int near = 1 << 30;
    for (const Picked& l : legs) near = std::min(near, l.last - today);
    const int hold = std::max(near - k.exit, 1);                                             // calendar days until the deal is over
    const double n = trading_days(today, today + hold);
    const bool hedged = k.hedge >= 0;
    double daily[kTerms];
    for (int i = 0; i < kTerms; ++i) daily[i] = variance(v.w[u(i)], in);
    int i = 0;
    while (i + 2 < kTerms && n > kTerm[u(i + 1)]) ++i;
    const double part = clip((n - kTerm[u(i)]) / (kTerm[u(i + 1)] - kTerm[u(i)]), 0.0, 1.0);
    const Shape& s = v.z[u(part < 0.5 ? i : i + 1)];
    const double sd = std::sqrt(n * (daily[i] + part * (daily[i + 1] - daily[i]))) * (hedged ? 1.0 : s.width);
    double grow[kShapes], mean = 0;
    for (int j = 0; j < kShapes; ++j) mean += (grow[j] = std::exp(sd * s.z[u(j)])) / kShapes;
    const double drift = hedged ? 1.0 : std::exp(kPremium * hold / 365.0);
    double sum = 0;
    for (const Picked& l : legs) {
        const double half = 0.5 * (l.ask - l.bid), life = trading_days(today, l.last), rest = l.sd * std::sqrt(trading_days(today + hold, l.last) / life);
        const bool over = l.last - today <= hold;
        double worth = 0;
        for (double x : grow) worth += black(l.F * x / mean * drift, l.K, over ? 0.0 : rest, l.D, l.put) / kShapes;
        sum += l.ratio * (worth - 0.5 * (l.ask + l.bid)) - std::fabs(l.ratio) * (half + kFee) * (over ? 1.0 : 2.0);
        if (hedged) sum -= std::fabs(l.ratio) * kShare * (0.5 + 0.32 * n / std::sqrt(life));      // shares the hedge trades: start and end, and 0.4 x 0.8 / sqrt(life) a day
    }
    return sum / f.chain->col("close")[u(row)];
}

std::vector<Mat> pricer(const OptGame& g, const OptTraderCfg& cfg) {
    std::vector<Past> p;
    for (const OptFund& f : g.fund) p.push_back(past(g, f));
    std::vector<Mat> raw(g.fund.size(), Mat(g.T, g.M)), out = raw;
    for (const Quarter& q : quarters(g, kStart)) {
        Views v;
        for (int i = 0; i < kTerms; ++i) { const Windows seen = finished(g, p, kTerm[u(i)], q.fit); v.w[u(i)] = fit_variance(seen); v.z[u(i)] = shapes(seen, v.w[u(i)], kTerm[u(i)]); }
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
            Sum& a = s[u(k)];
            double most = 0;
            for (std::size_t f = 0; f < g.fund.size(); ++f) {
                const double before = a.n;
                for (int t = kStart; t < q.fit; ++t) if (g.known(g.fund[f], t, k, q.fit) && has(raw[f](t, k))) {
                    const double x = raw[f](t, k), y = g.fund[f].reward(t, k);
                    ++a.n; a.x += x; a.y += y; a.xx += x * x; a.xy += x * y;
                }
                most = std::max(most, a.n - before);
            }
            const double each = alike(a.n, most) / std::max(1.0, g.life[u(k)] * kDaysPerYear);
            for (double* z : {&a.n, &a.x, &a.y, &a.xx, &a.xy}) *z *= each;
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
