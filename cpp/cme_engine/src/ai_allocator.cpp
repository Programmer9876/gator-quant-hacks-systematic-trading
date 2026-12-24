// ai_allocator.cpp -- a portfolio of strategies: how much of every classic rule is worth its trading costs?
//
// Every classic rule in every risk group is treated like a small fund (a "sleeve"). Once a year the trader looks back,
// measures how the profits of all sleeves move together and how their trades add up or cancel, and sets the next mix:
//
//   1. START with the equal mix: 11 textbook families get the same share, the rules of a family split it equally. Assume that
//      nothing would beat it if trading were free. Average profits are too hard to measure to claim anything better.
//   2. PAY for the trades. Profits are guesses, costs are known, so costs are the only reason to leave the equal mix: a sleeve
//      loses weight if it adds expensive trades, and keeps or gains weight if its trades cancel those of the others.
//
// LEFT OUT ON PURPOSE: the full method also read the track records (hierarchical Bayes, rule -> family -> all). On 1990-2012
// this moved the net Sharpe ratio from 1.30 to 1.33 with a standard error of 0.03. By the rule written down before the first
// run that is a draw, and a draw goes to the simpler version: this file. It learns risks and costs, not who made money.
//
// The forecast of a market is the weighted sum of its rules' forecasts. No random numbers are used: the seed changes nothing.
#include <algorithm>
#include <map>

#include "ai.hpp"

namespace cme {
namespace {

using std::size_t;

constexpr double kStartSharpe = 1.0;  // assumed Sharpe ratio of the equal mix before costs, a cautious reading of the literature.
                                      // It decides how hard costs bite. Not tuned: with 0.7 or 1.5 the net result is 1.31 or 1.30
constexpr double kMistrust = 0.10;    // part of every correlation that is not believed (correlations change over the years)
constexpr int    kTradeDays = 10;     // trades are compared over two weeks, because smaller wiggles stay inside the no-trade zone
                                      // (from a study of costs only; 5 to 21 days predict the real bills almost equally well)
constexpr int    kMinDays = 252;      // a sleeve with less than a year of history keeps its equal share

// The standard inputs of this contest except rev_1, rev_5 and zscore_60: these bet against the trend rules, and a mix without
// negative weights should not hold a rule and its opposite (the one-day rule alone costs 2.6 Sharpe points at today's prices).
const std::vector<std::string> kRules = {
    "ewmac_4", "ewmac_8", "ewmac_16", "ewmac_32", "ewmac_64", "breakout_20", "breakout_80", "breakout_320", "zmom_21", "zmom_252",
    "trend_t_252", "accel_32", "carry_5", "carry_60", "carry_250", "carry_rel_60", "carry_change_60", "carry_change_250", "xsmom_21",
    "xsmom_126", "xsmom_12_1", "group_trend_16", "group_trend_64", "own_trend_16", "own_trend_64", "value_5y", "value_rel_5y",
    "skew_60", "skew_250", "same_month", "cross_asset"};

struct Sleeves {
    std::vector<Mat> f;                // every rule's part of the equal mix, day x market; 0 = no opinion
    std::vector<Mat> wish;             // the position it would hold without a no-trade zone, in units of trading cost
    Mat gain;                          // daily profit before costs, day x sleeve; sleeve number = rule * groups + group
    Vec bill;                          // what trading the equal mix really cost that day, at today's price level
};

Sleeves make_sleeves(const Ctx& c, bool quick) {
    const int T = c.p.T, N = c.p.N, G = c.p.groups;
    std::vector<std::string> names;
    std::map<std::string, std::vector<size_t>> members;        // family -> its rules
    for (const auto& n : kRules) {
        auto& m = members[rule(n).family];
        if (quick && !m.empty()) continue;                     // tests: one rule per family is enough
        m.push_back(names.size());
        names.push_back(n);
    }
    const size_t R = names.size();
    Sleeves s;
    s.f.resize(R); s.wish.resize(R);
    #pragma omp parallel for schedule(dynamic)
    for (size_t r = 0; r < R; ++r) s.f[r] = forecast(rule(names[r]), c);

    // Equal family mix: average the rules of a family that have an opinion, then bring the family to the usual average size of
    // 10 (as measured up to that day). Afterwards "every multiplier = 1" is the equal mix.
    for (const auto& [family, who] : members) {
        double sum = 0.0, n = 0.0;
        for (int t = 0; t < T; ++t) {
            Vec speak(static_cast<size_t>(N), 0.0);            // how many rules have an opinion on this market
            for (int j = 0; j < N; ++j) {
                double v = 0.0, &k = speak[static_cast<size_t>(j)];
                for (size_t r : who) if (has(s.f[r](t, j))) { v += s.f[r](t, j); k += 1.0; }
                if (k > 0.0) { sum += std::fabs(v / k); n += 1.0; }
            }
            const double size = n >= 500.0 && sum > 0.0 ? kForecastAvg * n / sum : 0.0;
            for (size_t r : who)
                for (int j = 0; j < N; ++j) s.f[r](t, j) = has(s.f[r](t, j)) ? size * s.f[r](t, j) / speak[static_cast<size_t>(j)] : 0.0;
        }
    }

    // The official simulator trades everything. `max_scale` this small switches off its volatility targeting, so the profits
    // of the sleeves add up to the profit of the mix. The mix is shrunk to 1% first, or its forecasts would hit the cap of 20.
    SimCfg cfg = league_rules();
    cfg.max_scale = 0.01;
    Mat mix(T, N, 0.0);
    for (const Mat& f : s.f) for (size_t i = 0; i < mix.a.size(); ++i) mix.a[i] += 0.01 * f.a[i];
    s.bill = simulate(c.p, c.d, mix, cfg, 0, T).cost;
    for (int t = 0; t < T; ++t) s.bill[static_cast<size_t>(t)] *= 100.0 / era_cost(c.p.date[static_cast<size_t>(t)]);
    cfg.buffer = 0.0;
    s.gain = Mat(T, static_cast<int>(R) * G, 0.0);
    #pragma omp parallel for schedule(dynamic)
    for (size_t r = 0; r < R; ++r) {
        s.wish[r] = simulate(c.p, c.d, s.f[r], cfg, 0, T).held;
        for (int j = 0; j < N; ++j) {
            const auto u = static_cast<size_t>(j);
            const int k = static_cast<int>(r) * G + c.p.group[u];
            for (int t = 1; t < T; ++t) s.gain(t, k) += s.wish[r](t - 1, j) * c.p.mult[u] * c.p.chg(t, j) / cfg.capital;
            const double side = trade_cost(c.p, j, c.p.date[0]) / era_cost(c.p.date[0]) / cfg.capital;      // one contract, today's price level
            for (int t = 0; t < T; ++t) s.wish[r](t, j) *= side;
        }
    }
    return s;
}

double form(const Vec& M, const Vec& u) {                       // u' M u
    double s = 0.0;
    for (size_t i = 0; i < u.size(); ++i) for (size_t j = 0; j < u.size(); ++j) s += u[i] * M[i * u.size() + j] * u[j];
    return s;
}

// The best mix u >= 0 after costs. If the equal mix (all ones) is the best one as long as trading is free, the expected profit
// of every sleeve follows from how it moves with that mix, and the best mix after costs solves
//     minimise  1/2 (u - 1)' S (u - 1) + price * sqrt(u' C u)        S = covariance of the profits, C = covariance of the trades
// Why a square root: trades add up like risks, opposite ones cancel. Compared with the simulator on 62 other mixes (each with the
// same weights in all risk groups), this law is off by 1 to 5 percent. Sharing the bill in proportion to the single bills is off
// by 4 to 15 percent and cuts the wrong sleeves: value and skew trade against trend, so the mix hardly saves anything without them.
// Known weakness: trades in two different markets cannot cancel, their bills simply add up, but the law treats them like risks,
// too. It is off by about 28 percent when whole risk groups get more or less weight, and the mixes chosen here really cost 9 to
// 22 percent more than predicted. One square root per market halves that gap, but gives nearly the same forecasts (correlation
// 0.99) and no better net result (1.26 against 1.30), so the short form stays. Charging 43 percent more (the same as
// kStartSharpe = 0.7) gives the same net result, too.
Vec best_mix(const Vec& S, const Vec& C, const std::vector<int>& days, double price) {
    const size_t K = days.size();
    Vec u(K, 1.0), pull(K, 0.0), trade(K, 0.0);                 // pull = S (u - 1), trade = C u
    for (size_t k = 0; k < K; ++k) for (size_t i = 0; i < K; ++i) trade[i] += C[k * K + i];
    double q = form(C, u), moved = 1.0;
    for (int round = 0; round < 1000 && moved > 1e-7; ++round) {      // improve one sleeve after the other until nothing moves
        moved = 0.0;
        for (size_t k = 0; k < K; ++k) {
            if (days[k] < kMinDays) continue;
            const double each = price / std::sqrt(std::max(q, 1e-300));
            const double best = u[k] - (pull[k] + each * trade[k]) / (S[k * K + k] + each * C[k * K + k]);
            const double v = std::max(0.0, best), d = v - u[k];       // a classic rule keeps its textbook sign or stays out
            if (d == 0.0) continue;
            q = std::max(0.0, q + 2.0 * d * trade[k] + d * d * C[k * K + k]);
            u[k] = v; moved = std::max(moved, std::fabs(d));
            for (size_t i = 0; i < K; ++i) { pull[i] += d * S[k * K + i]; trade[i] += d * C[k * K + i]; }
        }
    }
    return u;
}

Mat allocate(const Ctx& c, const AgentCfg& cfg) {
    const Sleeves s = make_sleeves(c, cfg.quick);
    const int T = c.p.T, N = c.p.N;
    const size_t R = s.f.size(), G = static_cast<size_t>(c.p.groups), K = R * G;
    const Vec equal(K, 1.0);
    Mat out(T, N);
    Vec S(K * K, 0.0), C(K * K, 0.0);                           // sums over all finished days: products of profits, of trades
    std::vector<int> days(K, 0);                                // days with a profit or loss, per sleeve
    double all_days = 0.0, bill = 0.0;
    int next = 0;                                               // first row that is not in the sums yet
    for (const Fold& fold : yearly_folds(c, cfg.first_year, cfg.every)) {
        const int from = next, to = fold.fit + 1;               // the profit of row `fit` is known at its close
        next = to;
        #pragma omp parallel for schedule(dynamic)
        for (size_t i = 0; i < K; ++i) {                        // every sleeve writes its own rows of S and C
            const size_t r = i / G, g = i % G;
            for (int t = from; t < to; ++t) {
                const double v = s.gain(t, static_cast<int>(i));
                if (v == 0.0) continue;
                ++days[i];
                for (size_t k = 0; k < K; ++k) S[i * K + k] += v * s.gain(t, static_cast<int>(k));
            }
            for (int j = 0; j < N; ++j) {
                if (static_cast<size_t>(c.p.group[static_cast<size_t>(j)]) != g) continue;      // sleeves of two groups share no market
                for (int t = std::max(from, kTradeDays); t < to; ++t) {
                    const double v = s.wish[r](t, j) - s.wish[r](t - kTradeDays, j);
                    if (v != 0.0) for (size_t k = 0; k < R; ++k) C[i * K + k * G + g] += v * (s.wish[k](t, j) - s.wish[k](t - kTradeDays, j));
                }
            }
        }
        for (int t = from; t < to; ++t) {
            const double* v = s.gain.row(t);
            all_days += std::any_of(v, v + K, [](double x) { return x != 0.0; });
            bill += s.bill[static_cast<size_t>(t)];
        }
        // Unit of money in which the equal mix has a yearly volatility equal to its assumed Sharpe ratio: then "all ones" is
        // exactly the best mix of risk and expected profit before costs.
        const double risk1 = form(S, equal), trade1 = form(C, equal);
        if (!(risk1 > 0.0 && trade1 > 0.0)) continue;           // no history yet: no opinion
        const double unit = kStartSharpe / std::sqrt(risk1 / all_days * kDaysPerYear);
        Vec risk(K * K);
        for (size_t i = 0; i < K; ++i) for (size_t k = 0; k < K; ++k) risk[i * K + k] = unit * unit * S[i * K + k] * (i == k ? 1.0 : 1.0 - kMistrust);
        // Costs count at the price level of the fit date, scaled so that the equal mix pays exactly what the simulator charged.
        const double price = unit * bill * era_cost(c.p.date[static_cast<size_t>(fold.fit)]) / std::sqrt(trade1);
        const Vec u = best_mix(risk, C, days, price);
        const double vol = std::sqrt(form(risk, u) / all_days);
        const double size = vol > 0.0 ? 1.0 / vol : 0.0;        // same expected risk every year, or a new mix would look like a bigger forecast
        #pragma omp parallel for schedule(static)
        for (int t = fold.from; t < fold.to; ++t)
            for (int j = 0; j < N; ++j) {
                if (c.d.live(t, j) != 1.0) continue;
                double v = 0.0;
                for (size_t r = 0; r < R; ++r) v += u[r * G + static_cast<size_t>(c.p.group[static_cast<size_t>(j)])] * s.f[r](t, j);
                out(t, j) = size * v;
            }
    }
    return out;
}

}  // namespace

void add_allocator_agents(std::vector<Agent>& a) {
    a.push_back({"allocator", "portfolio", "31 classic rules as a portfolio: equal family shares, corrected for risk and real trading costs",
                 [](const Ctx& c, const AgentCfg& g) { return allocate(c, g); }});
}

}  // namespace cme
