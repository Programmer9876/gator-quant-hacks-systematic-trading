// opt_ai_ridge.cpp -- "ridge": the rating of a structure = its own average + a weighted sum of today's inputs.
//
// 1  Two big bets explain most of the menu: holding the fund, and selling volatility (the sold, hedged straddle). Each learns the weights
//    of the inputs from its own finished deals and starts from the signs in kSigns.
// 2  Every structure is a mix of the two (a sold put: about 0.9 held fund, 0.2 sold volatility; a bought put: the opposite), measured on
//    past results. Its weights are the same mix of the bets' weights, plus own ones learned from what the mix leaves open.
// 3  Its average is that of the results in full, less what the weights explain, pulled towards the little we grant the two bets.
// HOW MUCH THE PAST COUNTS. All deals of one day together are 1/252 of a year of evidence, whatever the life: deals that overlap and funds
//    that move together count once. A pull of 44 = as if 44 years had shown what we believed before: a weight then strays from it by about
//    1 / sqrt(44) = 0.15 yearly Sharpe ratio per unit of input. Twelve pairs (pull, size of the signs) count by how likely they make the past.
// RARE, LARGE LOSSES. The weights learn from results cut at twice the usual one: a crash is ONE event and must not decide which inputs look
//    safe. The average counts every loss in full; cut there too, sellers looked too good and got more size for a worse Sharpe ratio.
//    It does not see a crash coming. In a made-up one (options 20% too dear for four years, then the fund falls 30% in ten days, volatility
//    triples) it goes on selling and loses about as much as "memory", a third of the account on average: the inputs of the first bad days
//    speak for buying what fell as much as against it.
// THE NUMBERS. Signs: published work, see kSigns. kOwn: as in "memory" (a Sharpe ratio of 0.5 is what can be expected). kKnown: a fund earns
//    about 4% a year at 20% volatility; sold volatility is granted no more. kPull: spreads of 0.6, 0.3, 0.15 and 0.075. Others: round numbers.
//    A game of 17 years takes about a tenth of a second, so `quick` changes nothing.
// TRIED in made-up histories of 17 years and dropped: families by name instead of a measured mix, every structure alone, one fixed pull, no
//    signs, results never cut or cut in the average, losses counted twice (all worse or no better); cuts at 1.5 or 3, other pulls (no matter);
//    a limit for every rating by itself instead of one for the whole day (a little worse there, and a third more lost in the made-up crash).
//    Those histories follow the same papers as the signs, so they show what the signs cost when wrong (little), not that they are right.
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "opt_league.hpp"

namespace cme::opt {
namespace {

// What we believe before the first deal, with the reason. `who`: one of the two bets, or a structure (then: beyond its mix of the bets).
struct Sign { const char* who; const char* input; double sign; };
constexpr Sign kSigns[] = {
    {"long_fund", "trend", 1},          // what stands above its long average goes on rising (Faber 2007; Moskowitz, Ooi, Pedersen 2012)
    {"long_fund", "premium", 1},        // dear options = fear that is paid well, also to holders of the fund (Bollerslev, Tauchen, Zhou 2009)
    {"long_fund", "week", -1},          // part of a sudden fall comes back (known from single shares: Nagel 2012)
    {"long_fund", "iv_level", -1},      // the reward does not grow with the volatility (Moreira, Muir 2017)
    {"straddle_h", "premium", 1},       // options cost more than the fund moved in the last month and quarter (Goyal, Saretto 2009, for single
    {"straddle_h", "premium_q", 1},     //   shares)
    {"straddle_h", "wilder", -1},       // option prices follow a fresh rise of volatility too slowly (Cheng 2019) ...
    {"straddle_h", "iv_rank", 1},       //   ... and stay high too long afterwards (Lochstoer, Muir 2022)
    {"straddle_h", "term", 1},          // near term dearer than the later one = stress: the seller is paid too little (Simon, Campasano 2014)
    {"straddle_h", "vix_term", 1},
    {"straddle_h", "vvix", 1},          // fear of volatility itself makes insurance dear (Park 2015)
    {"risk_reversal", "skew", 1},       // puts dear against calls: good for those who sell puts, bad for those who sell calls
    {"sell_put_h", "skew", 1},
    {"sell_call_h", "skew", -1},
    {"calendar", "term", -1},           // sells the near term and buys the later one: good when the near one is the dearer
    {"calendar", "vix_term", -1},
};
constexpr double kSize = 0.1;                                      // one sign = that much yearly Sharpe ratio per unit of the input ...
constexpr std::array<double, 3> kTrust = {0, 1, 2};                // ... times one of these
constexpr std::array<double, 4> kPull = {3, 11, 44, 176};          // years
constexpr double kOwn = 4, kKnown = 0.2;                           // years behind the average; what we grant each bet a year
constexpr double kCut = 2, kMost = 1;                              // limit of results and inputs; no rating above a yearly Sharpe ratio of 1

std::size_t u(int t) { return static_cast<std::size_t>(t); }

// All that the finished deals of a structure say. Results are yearly Sharpe ratios (result / square root of the life), weights are years.
struct Evidence {
    double years = 0, sum = 0, cut = 0;                            // the results: in full, and cut
    Vec x, xx, xy;                                                 // inputs, inputs x inputs (lower half), inputs x cut results
    double ff = 0, fv = 0, vv = 0, fy = 0, vy = 0;                 // f, v: results of the two bets started on the same day; y: its own
};

// Adds the deals of structure k that ended after row `before` and not after row `fit`.
void learn(const OptGame& g, const std::vector<Mat>& x, const Vec& day, int k, int fund, int sold, int before, int fit, Evidence& a) {
    const std::size_t K = a.x.size();
    const double unit = std::sqrt(g.life[u(k)]);
    for (std::size_t i = 0; i < g.fund.size(); ++i) for (int t = g.fund[i].first; t < fit; ++t) {
        const OptFund& f = g.fund[i];
        if (!g.known(f, t, k, fit)) continue;
        const bool old = g.known(f, t, k, before);
        const double w = day[u(t)], r = f.reward(t, k);
        if (!old) {
            const double y = r / unit, c = clip(r, -kCut, kCut) / unit;
            const double* in = x[i].row(t);
            a.years += w; a.sum += w * y; a.cut += w * c;
            for (std::size_t p = 0; p < K; ++p) {
                a.x[p] += w * in[p]; a.xy[p] += w * in[p] * c;
                for (std::size_t q = 0; q <= p; ++q) a.xx[p * K + q] += w * in[p] * in[q];
            }
        }
        if (!g.known(f, t, fund, fit) || !g.known(f, t, sold, fit) || (old && g.known(f, t, fund, before) && g.known(f, t, sold, before))) continue;
        const double F = f.reward(t, fund), V = f.reward(t, sold);
        a.ff += w * F * F; a.fv += w * F * V; a.vv += w * V * V; a.fy += w * F * r; a.vy += w * V * r;
    }
}

// Solves a x = b for a symmetric positive matrix (Cholesky); x replaces b. Returns half the logarithm of the determinant.
double solve(Vec a, Vec& b) {
    const std::size_t n = b.size();
    double half = 0;
    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t i = j; i < n; ++i) {
            for (std::size_t k = 0; k < j; ++k) a[i * n + j] -= a[i * n + k] * a[j * n + k];
            a[i * n + j] = i == j ? std::sqrt(a[j * n + j]) : a[i * n + j] / a[j * n + j];
        }
        half += std::log(a[j * n + j]);
    }
    for (std::size_t i = 0; i < n; ++i) { for (std::size_t k = 0; k < i; ++k) b[i] -= a[i * n + k] * b[k]; b[i] /= a[i * n + i]; }
    for (std::size_t i = n; i-- > 0;) { for (std::size_t k = i + 1; k < n; ++k) b[i] -= a[k * n + i] * b[k]; b[i] /= a[i * n + i]; }
    return half;
}

// The weights of the inputs. a: inputs x inputs, b: inputs x results, both around their averages and in years; start: what we believed.
Vec weigh(const Vec& a, const Vec& b, const Vec& start) {
    const std::size_t n = b.size();
    std::vector<Vec> fits;
    Vec score;                                                     // log of how probable the past is under each pair, apart from a constant
    for (double trust : kTrust) for (double pull : kPull) {
        Vec now = a, left = b;
        double chance = 0.5 * static_cast<double>(n) * std::log(pull);
        for (std::size_t i = 0; i < n; ++i) {
            double seen = 0;
            for (std::size_t j = 0; j < n; ++j) seen += a[i * n + j] * trust * start[j];
            chance += trust * start[i] * (b[i] - 0.5 * seen);
            left[i] -= seen;
            now[i * n + i] += pull;
        }
        Vec w = left;
        chance -= solve(now, w);
        for (std::size_t i = 0; i < n; ++i) { chance += 0.5 * left[i] * w[i]; w[i] += trust * start[i]; }
        fits.push_back(std::move(w));
        score.push_back(chance);
    }
    const double best = *std::max_element(score.begin(), score.end());
    Vec w(n, 0.0);
    double sum = 0;
    for (std::size_t m = 0; m < fits.size(); ++m) {
        const double by = std::exp(score[m] - best);
        sum += by;
        for (std::size_t i = 0; i < n; ++i) w[i] += by * fits[m][i];
    }
    for (double& v : w) v /= sum;
    return w;
}

std::vector<Mat> ridge(const OptGame& g, const OptTraderCfg& cfg) {
    const std::size_t K = u(g.K), M = u(g.M);
    const auto place = [&](const std::string& name) {
        for (std::size_t k = 0; k < M; ++k) if (g.menu[k].name == name) return k;
        throw std::runtime_error("not on the menu: " + name);
    };
    const std::size_t fund = place("long_fund"), sold = place("straddle_h");
    std::vector<Vec> start(M, Vec(K, 0.0));
    for (const Sign& s : kSigns) {
        const auto it = std::find(g.inputs.begin(), g.inputs.end(), s.input);
        if (it == g.inputs.end()) throw std::runtime_error(std::string("no input named ") + s.input);
        start[place(s.who)][static_cast<std::size_t>(it - g.inputs.begin())] = kSize * s.sign;
    }
    std::vector<Mat> out(g.fund.size(), Mat(g.T, g.M)), x;
    for (const OptFund& f : g.fund) { x.push_back(f.x); for (double& v : x.back().a) v = has(v) ? clip(v, -kCut, kCut) : 0.0; }
    Vec day(u(g.T), 0.0);                                          // weight of one deal: the funds of a day share 1/252 of a year
    for (int t = 0; t < g.T; ++t) { int n = 0; for (const OptFund& f : g.fund) n += f.first <= t; day[u(t)] = 1.0 / (kDaysPerYear * std::max(n, 1)); }
    std::vector<Evidence> e(M);
    for (Evidence& a : e) { a.x.assign(K, 0.0); a.xx.assign(K * K, 0.0); a.xy.assign(K, 0.0); }

    int before = -1;
    for (const Quarter& q : quarters(g, cfg.first)) {
        for (std::size_t k = 0; k < M; ++k) learn(g, x, day, static_cast<int>(k), static_cast<int>(fund), static_cast<int>(sold), before, q.fit, e[k]);
        before = q.fit;
        std::vector<Vec> A(M, Vec(K * K, 0.0)), b(M, Vec(K, 0.0));                    // around the averages: the level of the results has no say
        for (std::size_t k = 0; k < M; ++k) if (const Evidence& a = e[k]; a.years > 0) for (std::size_t i = 0; i < K; ++i) {
            b[k][i] = a.xy[i] - a.x[i] * a.cut / a.years;
            for (std::size_t j = 0; j <= i; ++j) A[k][i * K + j] = A[k][j * K + i] = a.xx[i * K + j] - a.x[i] * a.x[j] / a.years;
        }
        const Vec hold = weigh(A[fund], b[fund], start[fund]), sell = weigh(A[sold], b[sold], start[sold]);
        for (std::size_t k = 0; k < M; ++k) {
            // The mix: both bets last a month; a deal of a week shares only a week with them, which hides part of the likeness. `few`: as if
            // four deals had shown no likeness at all.
            const Evidence& a = e[k];
            const double few = 4 * g.life[k], ff = a.ff + few, vv = a.vv + few, d = ff * vv - a.fv * a.fv;
            const double shared = std::sqrt(std::min(g.life[k], g.life[fund]) / std::max(g.life[k], g.life[fund]));
            const double p = clip((a.fy * vv - a.vy * a.fv) / d / shared, -1.0, 1.0), s = clip((a.vy * ff - a.fy * a.fv) / d / shared, -1.0, 1.0);
            Vec rest = b[k];
            for (std::size_t i = 0; i < K; ++i) rest[i] -= p * b[fund][i] + s * b[sold][i];
            Vec w = weigh(A[k], rest, k == fund || k == sold ? Vec(K, 0.0) : start[k]);
            double open = a.sum, usual = 0;                                           // results the weights leave open; what its own weights say on a usual day
            for (std::size_t i = 0; i < K; ++i) {
                if (a.years > 0) usual += w[i] * a.x[i] / a.years;
                w[i] += p * hold[i] + s * sell[i];
                open -= w[i] * a.x[i];
            }
            const double average = (open + kOwn * (kKnown * (p + s) - usual)) / (a.years + kOwn);
            for (std::size_t f = 0; f < out.size(); ++f) for (int t = std::max(q.from, g.fund[f].first); t < q.to; ++t) {
                double y = average;
                for (std::size_t i = 0; i < K; ++i) y += w[i] * x[f].row(t)[i];
                out[f](t, static_cast<int>(k)) = y;
            }
        }
        // The limit: where the best rating of a day is above it, all of that day shrink by the same share. Cut one by one, the good would look
        // like the best, and money would move from the hedged sellers to those that also lose with the fund.
        for (std::size_t f = 0; f < out.size(); ++f) for (int t = std::max(q.from, g.fund[f].first); t < q.to; ++t) {
            double* y = out[f].row(t);
            const double by = kMost / std::max(kMost, *std::max_element(y, y + M));
            for (std::size_t k = 0; k < M; ++k) y[k] *= by * std::sqrt(g.life[k]);
        }
    }
    return out;
}

}  // namespace

void add_opt_ridge(std::vector<OptTrader>& a) {
    a.push_back({"ridge", "learner", "its own average plus a weighted sum of today's inputs, with weights pulled towards what is known about the two big bets", ridge});
}

}  // namespace cme::opt
