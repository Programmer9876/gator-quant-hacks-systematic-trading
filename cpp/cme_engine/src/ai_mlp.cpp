// ai_mlp.cpp -- a small neural network that learns a correction to the classic mix by replaying the league itself.
//
// Forecast = classic mix + network. The network sees 15 textbook ideas (trend, carry, value ...) for one market and says how
// much more of which idea it wants. It is not trained to predict prices: it replays random half-years of the past with the
// league's own position sizes, no-trade zones and costs, and all weights move a little in the direction that raises the Sharpe
// ratio after costs of the whole portfolio. So it learns what a forecast for a single market cannot show: which ideas earn
// money at other times than the mix, and which are too dear to trade.
//
// The untrained network adds nothing: the trader starts as the classic mix. What keeps it from learning noise:
//   * Textbook signs. The weights of the ideas may not be negative: the network decides how much of an idea, up to which
//     strength and in which kind of market, but it can never bet against the textbook. By far the most important brake.
//   * No input says "this is a bond" and nothing is added without a signal: when all ideas are zero the correction is zero.
//     So one long bull market cannot directly teach it "bonds always go up"; it can still make it trust signals that happened
//     to be long bonds.
//   * Little learning. Small steps, and their number grows with the years of data. This does not keep the learned part small: on
//     average it is 1.4 times (1990) to 3 times (2006) as large as the mix. But both mostly want the same: from year to year
//     their sum is correlated 0.74 to 0.94 with the mix alone.
//   * An average of eight networks with other random starts and other random half-years.
//
// Where the settings come from: simulated worlds with the real inputs, the direction of every day decided by a coin, and a known
// edge planted into the moves. There, learning rates from 0.002 to 0.004 and 4 to 16 hidden units did equally well, and dropout,
// weight decay, forgetting old years and going on from last year's weights changed nothing: all left out. Real data up to 2012
// was then used for ten test runs (trials.csv). They confirmed the learning rate and the signs, and they decided two things: the
// hidden layer with its gates stays (slightly better than a straight line), a mix whose parts can shrink was not worth the code.
#include <algorithm>
#include <stdexcept>

#include "ai.hpp"
#include "nn.hpp"

namespace cme {
namespace {

using nn::FVec;
using std::size_t;

// The 34 classic signals of make_features as 15 ideas. Variants of one idea are averaged: which of eleven trend speeds was the
// best is mostly luck, and eleven inputs would make the network learn trend eleven times faster than skew.
constexpr int kSignals = 34, kIdeas = 15;
const std::vector<std::string> kIdea[kIdeas] = {
    {"ewmac_4", "ewmac_8", "breakout_20", "zmom_21"}, {"ewmac_16", "ewmac_32", "breakout_80"},        // fast and middle trend
    {"ewmac_64", "breakout_320", "zmom_252", "trend_t_252"}, {"accel_32"},                            // slow trend; acceleration
    {"carry_5", "carry_60", "carry_250"}, {"carry_change_60", "carry_change_250"}, {"carry_rel_60"},  // carry, its change, against the group
    {"xsmom_21", "xsmom_126", "xsmom_12_1"}, {"own_trend_16", "own_trend_64"}, {"group_trend_16", "group_trend_64"},
    {"value_5y", "value_rel_5y"}, {"skew_60", "skew_250"}, {"rev_1", "rev_5", "zscore_60"}, {"same_month"}, {"cross_asset"}};
constexpr int kState = 5;                                                 // four numbers about volatility and correlation, and a constant
constexpr int kHidden = 8;
// The weights lie in one list: ideas x hidden, state x hidden (the gates), hidden (the output).
constexpr int kGate = kIdeas * kHidden, kOut = kGate + kState * kHidden, kWeights = kOut + kHidden;

struct NetCfg {
    int    seeds = 8;                 // networks in the average
    int    step = 5;                  // the replay decides once a week: the ideas are slow, and it is five times cheaper than every day
    int    block = 125, blocks = 4;   // one training step replays four random half-years: long enough for a trade to pay its costs
    double steps_per_year = 20;       // training steps per year of data
    double rate = 0.003;              // largest change of a weight per step
};

struct Day { int at = 0, n = 0; size_t m = 0; };     // its first example, number of markets, start of its table of sizes

// All that is needed to replay the league quickly. An example is one live market on one day. Positions are counted in units:
// position x change of the price = profit, measured in daily risk targets.
struct Game {
    int first = 0;                    // first day on which the risk scale is known
    std::vector<Day> day;
    std::vector<int> who;             // market of every example
    FVec idea, state, mix, size;      // the two kinds of inputs; the classic mix; positions of a day = its table of sizes x its forecasts
    Mat sum, roll, fee, slack;        // running sums of price changes and of roll costs; cost of trading one unit; half the no-trade zone
    const float* ideas(int e) const { return idea.data() + static_cast<size_t>(e) * kIdeas; }
    const float* states(int e) const { return state.data() + static_cast<size_t>(e) * kState; }
};

// The idea of every signal, found by its name: a new order of the inputs must not mix up the ideas.
std::vector<int> idea_of(const std::vector<std::string>& names) {
    std::vector<int> k;
    for (int i = 0; i < kSignals; ++i) {
        const auto it = std::find_if(std::begin(kIdea), std::end(kIdea), [&](const auto& l) { return std::find(l.begin(), l.end(), names[i]) != l.end(); });
        if (it == std::end(kIdea)) throw std::runtime_error("mlp: no idea for the input " + names[i]);
        k.push_back(static_cast<int>(it - std::begin(kIdea)));
    }
    return k;
}

// In-place inverse of a symmetric positive definite n x n table (Gauss-Jordan).
void invert(Vec& A, int n) {
    for (int k = 0; k < n; ++k) {
        double* p = A.data() + k * n;
        const double d = 1.0 / p[k];
        p[k] = 1.0;
        for (int j = 0; j < n; ++j) p[j] *= d;
        for (int i = 0; i < n; ++i) {
            if (i == k) continue;
            double* q = A.data() + i * n;
            const double e = q[k];
            q[k] = 0.0;
            for (int j = 0; j < n; ++j) q[j] -= e * p[j];
        }
    }
}

// The same arithmetic as simulate() in sim.cpp, with three shortcuts: the risk scale and the width of the no-trade zone are those
// of the classic mix (the trader's own depend on its own past), and forecasts are not capped at twice their usual size. A trained
// trader is two to four times as large as the mix, so its no-trade zone is too narrow here; but it also decides only once a week.
// The two errors cancel: costs per unit of risk come out within 3% of simulate().
Game make_game(const Ctx& c) {
    const int T = c.p.T, N = c.p.N;
    const SimCfg rules = league_rules();
    const Features f = make_features(c);
    const std::vector<int> idea = idea_of(f.names);
    const Mat mix = forecast(rule("combo_all"), c);
    Game g;
    g.day.resize(T);
    g.sum = Mat(T + 1, N, 0.0); g.roll = g.sum; g.fee = Mat(T, N, 0.0); g.slack = g.fee;
    Mat unit(T, N, 0.0);              // position of the mix before the risk scale
    Correlation corr(c.d, rules.corr_halflife);
    const double keep = std::pow(0.5, 1.0 / 126.0), fade = std::pow(0.5, 1.0 / rules.scale_halflife);
    Vec usual(N, 0.0), weight = usual, A;
    double num = 0.0, den = 0.0;
    int obs = 0;
    for (int t = 0; t < T; ++t) {
        double u = 0.0;
        bool any = false;
        for (int j = 0; j < N; ++j) {
            const double chg = c.p.chg(t, j), teaches = c.d.teaches(j) ? 1.0 : 0.0;      // no profit and no cost: no lesson
            g.sum(t + 1, j) = g.sum(t, j) + teaches * chg;
            g.fee(t, j) = teaches * (trade_cost(c.p, j, c.p.date[t]) / c.p.mult[j]);
            g.roll(t + 1, j) = g.roll(t, j) + (c.p.roll(t, j) == 1.0 ? g.fee(t, j) + teaches * (c.p.fee[j] * era_cost(c.p.date[t]) / c.p.mult[j]) : 0.0);
            if (t >= 2 && unit(t - 2, j) != 0.0) { u += unit(t - 2, j) * chg; any = true; }
        }
        if (any) { num = fade * num + u * u; den = fade * den + 1.0; ++obs; }
        const double scale = obs >= rules.scale_min_obs && num > 0.0 ? std::min(rules.max_scale, 1.0 / std::sqrt(num / den)) : 0.0;
        if (!g.first && scale > 0.0) g.first = t;
        corr.step(t);
        Day& d = g.day[t];
        d.at = static_cast<int>(g.who.size()); d.m = g.size.size();
        for (int j = 0; j < N; ++j) {
            if (c.d.live(t, j) != 1.0) continue;
            const float* x = f.at(t, j);
            float s[kIdeas] = {}, k[kIdeas] = {};
            for (int i = 0; i < kSignals; ++i) if (has(x[i])) { s[idea[i]] += x[i]; k[idea[i]] += 1.0f; }
            for (int i = 0; i < kIdeas; ++i) g.idea.push_back(k[i] > 0.0f ? s[i] / k[i] : 0.0f);
            g.who.push_back(j);
            g.mix.push_back(has(mix(t, j)) ? static_cast<float>(mix(t, j) / kForecastAvg) : 0.0f);
            for (int i = 0; i < kState - 1; ++i) g.state.push_back(has(x[kSignals + i]) ? x[kSignals + i] : 0.0f);
            g.state.push_back(1.0f);
        }
        const int n = d.n = static_cast<int>(g.who.size()) - d.at;
        const int* who = g.who.data() + d.at;
        A.assign(static_cast<size_t>(n * n), 1.0);
        for (int a = 0; a < n; ++a) for (int b = 0; b < a; ++b) A[a * n + b] = A[b * n + a] = (1.0 - rules.own) * corr.at(who[a], who[b]);
        invert(A, n);
        for (int a = 0; a < n; ++a) {
            const int j = who[a];
            const double one = 1.0 / (std::sqrt(static_cast<double>(n)) * c.d.sig(t, j));
            double v = 0.0;
            for (int b = 0; b < n; ++b) { v += A[a * n + b] * g.mix[d.at + b]; g.size.push_back(static_cast<float>(A[a * n + b] * one * scale)); }
            unit(t, j) = v * one;
            usual[j] = keep * usual[j] + std::fabs(v); weight[j] = keep * weight[j] + 1.0;
            const double zone = rules.buffer * clip(std::cbrt(trade_cost(c.p, j, c.p.date[t]) / c.p.mult[j] * rules.cost_mult / (0.0015 * c.d.sig(t, j) * std::sqrt(kDaysPerYear))), 0.5, 5.0);
            g.slack(t, j) = zone * usual[j] / weight[j] * one * scale;
        }
    }
    return g;
}

// ---------------------------------------------------------------- the network
// y (n x hidden) = x (n x K) times w (K x hidden). Four rows of w at a time: three times faster than one by one.
void times(const float* x, int n, int K, const float* w, float* y) {
    for (int e = 0; e < n; ++e, x += K, y += kHidden) {
        float a[kHidden] = {};
        int k = 0;
        for (; k + 4 <= K; k += 4) {
            const float *p = w + k * kHidden, *q = p + kHidden, *r = q + kHidden, *s = r + kHidden;
            #pragma omp simd
            for (int i = 0; i < kHidden; ++i) a[i] += (x[k] * p[i] + x[k + 1] * q[i]) + (x[k + 2] * r[i] + x[k + 3] * s[i]);
        }
        for (; k < K; ++k) nn::axpy(x[k], w + k * kHidden, a, kHidden);
        std::copy(a, a + kHidden, y);
    }
}
// The slope of the weights: g (K x hidden) += transposed x (n x K) times d (n x hidden).
void times_back(const float* x, int n, int K, const float* d, float* g) {
    int e = 0;
    for (; e + 4 <= n; e += 4) {
        const float *x0 = x + e * K, *x1 = x0 + K, *x2 = x1 + K, *x3 = x2 + K, *p = d + e * kHidden, *q = p + kHidden, *r = q + kHidden, *s = r + kHidden;
        for (int k = 0; k < K; ++k) {
            float* to = g + k * kHidden;
            #pragma omp simd
            for (int i = 0; i < kHidden; ++i) to[i] += (x0[k] * p[i] + x1[k] * q[i]) + (x2[k] * r[i] + x3[k] * s[i]);
        }
    }
    for (; e < n; ++e) for (int k = 0; k < K; ++k) nn::axpy(x[e * K + k], d + e * kHidden, g + k * kHidden, kHidden);
}

// y = sum over hidden units of  out x bend(ideas) x (1 + bend(state)).  bend(a) = a / sqrt(1 + a^2) looks like tanh and gives the
// same digits on every computer. A hidden unit is a mixture of ideas that stops growing when it is strong; its gate (0 .. 2)
// turns it up or down with the state of the market. h and q (n x hidden) keep both for backward().
void forward(const float* w, const float* idea, const float* state, int n, float* h, float* q, float* y) {
    times(idea, n, kIdeas, w, h);
    times(state, n, kState, w + kGate, q);
    #pragma omp simd
    for (int i = 0; i < n * kHidden; ++i) h[i] /= std::sqrt(1.0f + h[i] * h[i]);
    #pragma omp simd
    for (int i = 0; i < n * kHidden; ++i) q[i] /= std::sqrt(1.0f + q[i] * q[i]);
    for (int e = 0; e < n; ++e, h += kHidden, q += kHidden) {
        y[e] = 0.0f;
        for (int i = 0; i < kHidden; ++i) y[e] += w[kOut + i] * h[i] * (1.0f + q[i]);
    }
}
// dy = slope of the loss by every y; adds to the slopes g of the weights.
void backward(const float* w, float* g, const float* idea, const float* state, int n, const float* h, const float* q, const float* dy) {
    FVec dh(static_cast<size_t>(n * kHidden)), dq(dh.size());
    for (int e = 0; e < n; ++e)
        for (int i = 0; i < kHidden; ++i) {
            const int k = e * kHidden + i;
            const float a = 1.0f - h[k] * h[k], b = 1.0f - q[k] * q[k], d = dy[e] * w[kOut + i];
            dh[k] = d * (1.0f + q[k]) * a * std::sqrt(a);          // slope of bend(a) = (1 - bend(a)^2)^1.5
            dq[k] = d * h[k] * b * std::sqrt(b);
            g[kOut + i] += dy[e] * h[k] * (1.0f + q[k]);
        }
    times_back(idea, n, kIdeas, dh.data(), g);
    times_back(state, n, kState, dq.data(), g + kGate);
}

double sign(double x) { return x > 0.0 ? 1.0 : x < 0.0 ? -1.0 : 0.0; }

// ---------------------------------------------------------------- replaying the league
// Plays the listed decision days (-1 = a new half-year starts) and returns the Sharpe ratio of the weekly profits after costs.
// Decision of day t: trade at the close of t + 1, earn from t + 2 to t + 1 + step. Adds the slope of minus Sharpe to g.
double replay(const Ctx& c, const Game& g, int step, const std::vector<int>& days, const float* w, float* grad) {
    const int N = c.p.N, D = static_cast<int>(days.size());
    size_t examples = 0;
    for (int t : days) if (t >= 0) examples += g.day[t].n;
    FVec h(examples * kHidden), q(examples * kHidden), y(N), dy(N);
    Mat held(D + 1, N, 0.0);                                       // row i + 1 = positions after the trades of decision i
    std::vector<char> traded(static_cast<size_t>(D) * N, 0);
    std::vector<double> profit, slope;
    Vec want(N), slack(N), later(N, 0.0);
    size_t e = 0;
    for (int i = 0; i < D; ++i) {
        const int t = days[i];
        if (t < 0) continue;
        const bool start = i == 0 || days[i - 1] < 0;              // the first positions of a half-year are free
        const Day& d = g.day[t];
        forward(w, g.ideas(d.at), g.states(d.at), d.n, h.data() + e * kHidden, q.data() + e * kHidden, y.data());
        e += d.n;
        for (int a = 0; a < d.n; ++a) y[a] += g.mix[d.at + a];
        std::fill(want.begin(), want.end(), 0.0); std::fill(slack.begin(), slack.end(), 0.0);      // a market that is not live is sold
        for (int a = 0; a < d.n; ++a) { const int j = g.who[d.at + a]; want[j] = nn::dot(g.size.data() + d.m + a * d.n, y.data(), d.n); slack[j] = g.slack(t, j); }
        double r = 0.0;
        for (int j = 0; j < N; ++j) {
            const double old = start ? 0.0 : held(i, j);
            double x = old;
            if (c.p.ok(t + 1, j) == 1.0) {
                x = start ? want[j] : clip(old, want[j] - slack[j], want[j] + slack[j]);
                traded[i * N + j] = start || x != old;
                if (!start) r -= std::fabs(x - old) * g.fee(t + 1, j);
            }
            held(i + 1, j) = x;
            r += x * (g.sum(t + 2 + step, j) - g.sum(t + 2, j)) - std::fabs(x) * (g.roll(t + 1 + step, j) - g.roll(t + 1, j));
        }
        profit.push_back(r);
    }
    const double sharpe = nn::sharpe_loss(profit, slope);
    // Backwards through time. The slope by a position belongs to the forecast that caused the trade or, when nothing was
    // traded, to the position of the week before.
    size_t week = profit.size();
    for (int i = D - 1; i >= 0; --i) {
        const int t = days[i];
        if (t < 0) { std::fill(later.begin(), later.end(), 0.0); continue; }
        const bool start = i == 0 || days[i - 1] < 0;
        const double k = slope[--week];
        for (int j = 0; j < N; ++j) {
            const double x = held(i + 1, j), fee = start ? 0.0 : k * sign(x - held(i, j)) * g.fee(t + 1, j);
            const double s = later[j] + k * (g.sum(t + 2 + step, j) - g.sum(t + 2, j) - sign(x) * (g.roll(t + 1 + step, j) - g.roll(t + 1, j)));
            const bool now = traded[i * N + j];
            want[j] = now ? s - fee : 0.0;
            later[j] = now ? fee : s;
        }
        const Day& d = g.day[t];
        std::fill(dy.begin(), dy.end(), 0.0f);
        for (int a = 0; a < d.n; ++a) nn::axpy(static_cast<float>(want[g.who[d.at + a]]), g.size.data() + d.m + a * d.n, dy.data(), d.n);
        e -= d.n;
        backward(w, grad, g.ideas(d.at), g.states(d.at), d.n, h.data() + e * kHidden, q.data() + e * kHidden, dy.data());
    }
    return sharpe;
}

// One network, trained from its random start on all decisions whose week is over at the close of row `fit`.
FVec train(const Ctx& c, const Game& g, const NetCfg& k, int fit, Rng rng) {
    const int last = fit - 1 - k.step;
    nn::Weights p;
    p.add(kWeights);
    // Every hidden unit starts as a random mixture of about a quarter of the ideas; gates are open, the output is zero.
    for (int i = 0; i < kGate; ++i) { const double z = rng.normal(); if (rng.uniform() < 0.25) p.w[i] = static_cast<float>(0.2 * std::fabs(z)); }
    if (last - g.first < 2 * k.block) return p.w;     // less than a year to learn from: stay with the classic mix
    nn::Adam adam(k.rate);
    std::vector<int> todo, days;
    const long steps = std::lround(k.steps_per_year * (last - g.first) / kDaysPerYear);
    for (long s = 0; s < steps; ++s) {
        days.clear();
        for (int b = 0; b < k.blocks; ++b) {
            if (todo.empty()) {       // cut the past into half-years at a new random place, then draw each of them once
                for (int t = g.first - rng.below(k.block); t < last; t += k.block) todo.push_back(t);
                rng.shuffle(todo);
            }
            if (!days.empty()) days.push_back(-1);
            for (int t = todo.back(); t < todo.back() + k.block; t += k.step) if (t >= g.first && t <= last) days.push_back(t);
            todo.pop_back();
        }
        p.clear();
        replay(c, g, k.step, days, p.w.data(), p.g.data());
        adam.step(p, 1e9);            // no limit on the slope: Adam already divides by its usual size
        for (int i = 0; i < kWeights; ++i) if (i < kGate || i >= kOut) p.w[i] = std::max(p.w[i], 0.0f);      // textbook signs
    }
    return p.w;
}

Mat mlp(const Ctx& c, const AgentCfg& cfg) {
    NetCfg k;
    if (cfg.quick) { k.seeds = 2; k.steps_per_year = 5; }
    const Game g = make_game(c);
    const std::vector<Fold> folds = yearly_folds(c, cfg.first_year, cfg.every);
    const int F = static_cast<int>(folds.size());
    std::vector<FVec> part(static_cast<size_t>(F) * k.seeds);
    #pragma omp parallel for schedule(dynamic)
    for (int job = 0; job < F * k.seeds; ++job) {
        const int at = F * k.seeds - 1 - job, seed = at % k.seeds;                       // longest first: better use of the cores
        const Fold& s = folds[at / k.seeds];
        // The same random numbers every year, so that a new year changes the network because of new data and not by luck.
        const FVec w = train(c, g, k, s.fit, Rng(cfg.seed, static_cast<std::uint64_t>(seed)));
        const int from = g.day[s.from].at, n = (s.to < c.p.T ? g.day[s.to].at : static_cast<int>(g.who.size())) - from;
        FVec h(static_cast<size_t>(n) * kHidden), q(h.size());
        part[at].resize(n);
        forward(w.data(), g.ideas(from), g.states(from), n, h.data(), q.data(), part[at].data());
    }
    Mat out(c.p.T, c.p.N);
    for (int z = 0; z < F; ++z)
        for (int t = folds[z].from; t < folds[z].to; ++t)
            for (int e = g.day[t].at; e < g.day[t].at + g.day[t].n; ++e) {
                double v = 0.0;
                for (int i = 0; i < k.seeds; ++i) v += part[z * k.seeds + i][e - g.day[folds[z].from].at];
                if (g.mix[e] == 0.0f && v == 0.0) continue;      // neither the mix nor a network has an opinion: zero would count in the usual size
                out(t, g.who[e]) = g.mix[e] + v / k.seeds;
            }
    return out;
}

}  // namespace

void add_mlp_agents(std::vector<Agent>& a) {
    a.push_back({"mlp", "neural net", "small network added to the classic mix, trained on the Sharpe ratio after costs, textbook signs", mlp});
}

}  // namespace cme
