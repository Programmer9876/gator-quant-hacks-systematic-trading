// opt_ai_network.cpp -- "network": small neural networks that learn on which days a structure is worth more, or less, than its average.
//
// WHAT IT DOES. Rating = that of "memory" (the average of all past deals, pulled towards zero) + what the networks add today. A network turns
// the inputs into 12 tanh units and these into one wish per structure: how much more of it than usual it would like to hold. A wish moves the
// ratings of all structures that win and lose together, so four bets do not become 17 opinions (Kozak, Nagel, Santosh 2020). The wishes start
// at zero and are zero on average: an untrained network is "memory" to the last bit.
// WHAT IT LEARNS FROM. Not from forecast errors: ratings -> sizes by the rule of the league -> what these sizes would have brought, w'R - w'Cw / 2.
// The slope goes back through all of it (Donti, Amos, Kolter 2017), by hand; the ratings are shaken a little, so that structures that
// are not held are heard too (Berthet and others 2020). Eight networks with other random starts, each pulled back to its start, are averaged.
// WHEN IT STOPS. Training time is belief: the longer, the further from the averages (Ali, Kolter, Tibshirani 2019). It stops four times, and
// "memory" and the four stops are mixed by what each would have earned in the quarters AFTER each past fit; never by the days it learned from.
// WHAT IT KNOWS BEFORE. The textbook, as three years of made-up days: selling volatility pays more when options are dear against the
// fund's own moves and against their last year, and less when the near term is dearer than the later one (Johnson 2017). Data can turn this round.
// THE NUMBERS. Units, networks: the usual small sizes; 3 instead of 8 networks lose 0.002 with a weak link and 0.05 with a strong one.
// kPull: the 0.5 of "memory". kAlike: as in "pricer".
// Stops, odds, lessons: from 12 made-up life-like worlds of 18 years with a truth put in by hand. There this trader has, against "memory", a Sharpe
// ratio of -0.004 when the day tells nothing, +0.02 with a weak textbook link (0.4 a year for a usual change of the inputs), +0.03 with a weak link
// to two other inputs, +0.57 with a textbook link four times as strong. The settings were chosen in the same worlds: these are friendly numbers.
// Four new worlds, looked at once after all choices: -0.006 (nothing), +0.015 (weak textbook link; +0.016 with the wrong sign), +0.53 (strong).
// The steps have momentum and start slowly: against training in 25 times as many small steps (two of these worlds, nothing and strong link)
// the four stops add 0.6 to 0.7, 0.8 to 0.9, 1.0 to 1.2 and 1.1 times as much.
// TRIED AND DROPPED. One late stop: -0.04 (0.5) to -0.2 (1.0) when the day tells nothing. Wishes for 2 or 4 pure bets only; more units that start
// with the textbook; weights for the inputs; other speeds of the first layer; more or less trust in the record; averages pulled towards each
// other: no gain. Results cut at 2 to 5 times the usual: +0.004, but there the rare losses say nothing by construction; in life they may.
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "nn.hpp"
#include "opt_league.hpp"

namespace cme::opt {
namespace {

using nn::FVec;

constexpr int kStart = 315, kNets = 8, kUnits = 12, kBatch = 64, kSteps = 16, kMost = 32;      // kMost: structures at most
constexpr std::array<double, 4> kStop = {0.15, 0.3, 0.6, 1.2};         // how much a network may have added at its four stops (yearly Sharpe ratio), roughly: see the head
constexpr std::array<double, 5> kOdds = {1, 1, 1, 0.5, 0.25};          // of "memory" and the four stops before any record
constexpr double kPull = 4, kKeep = 0.9, kAlike = 0.6;                 // years that count for zero; momentum; funds that move together
constexpr double kBookShare = 0.5, kBookSize = 0.4, kBookYears = 3;    // the textbook: half of what may be added; Sharpe ratio per usual change; years
constexpr std::array<const char*, 3> kBook = {"premium", "iv_rank", "vix_term"};
constexpr float kNever = -1e6f;                                        // the rating of a structure that is not to be had

std::size_t u(int t) { return static_cast<std::size_t>(t); }

// What is known at the close of row `fit`.
struct Past {
    int K = 0, M = 0, seller = 0;
    std::array<int, kBook.size()> book{};
    std::vector<std::pair<int, int>> day;      // fund and row of every day with a deal that is over
    FVec x, R;                                 // its inputs, and what its deals brought: a year, for one unit of risk; missing = not over
    FVec C, mean;                              // how alike the structures are (the table of opt_sizes) and what "memory" says, a year
    Vec middle, spread;                        // of every input
    double each = 0, years = 0;                // what one day of one fund counts; independent years in all

    void inputs(const Mat& from, int t, float* to) const {             // in steps of the usual spread, missing = an ordinary day
        for (int i = 0; i < K; ++i) { const double v = from(t, i); to[i] = has(v) ? static_cast<float>((v - middle[u(i)]) / spread[u(i)]) : 0.0f; }
    }
    double dear(const float* in) const { double s = 0; for (int i : book) s += in[i]; return s / std::sqrt(static_cast<double>(book.size())); }
};

Past look_back(const OptGame& g, const std::vector<Mat>& memory, const Quarter& q) {
    Past p;
    p.K = g.K; p.M = g.M;
    for (std::size_t i = 0; i < kBook.size(); ++i) p.book[i] = static_cast<int>(std::find(g.inputs.begin(), g.inputs.end(), kBook[i]) - g.inputs.begin());
    p.seller = static_cast<int>(std::find_if(g.menu.begin(), g.menu.end(), [](const Spec& k) { return k.name == "straddle_h"; }) - g.menu.begin());
    if (p.seller == g.M || *std::max_element(p.book.begin(), p.book.end()) == g.K) throw std::runtime_error("network: an input or a structure is missing");
    int days = 0;
    for (int t = 0; t < q.fit; ++t) {
        const std::size_t before = p.day.size();
        for (std::size_t f = 0; f < g.fund.size(); ++f) {
            float y[kMost];
            bool any = false;
            for (int k = 0; k < g.M; ++k) {
                const bool over = g.known(g.fund[f], t, k, q.fit);
                y[k] = over ? static_cast<float>(g.fund[f].reward(t, k) / std::sqrt(g.life[u(k)])) : static_cast<float>(kNaN);
                any |= over;
            }
            if (any) { p.day.push_back({static_cast<int>(f), t}); p.R.insert(p.R.end(), y, y + g.M); }
        }
        days += p.day.size() > before;
    }
    if (!days) return p;
    const auto n = static_cast<double>(p.day.size());
    p.each = 1.0 / (1.0 + kAlike * (n / days - 1.0)) / kDaysPerYear;    // the funds move together
    p.years = n * p.each;
    for (int i = 0; i < g.K; ++i) {                                    // as if 60 ordinary days (0 +- 1) had been seen before
        double m = 60, s = 0, z = 60;
        for (const auto& [f, t] : p.day) if (const double v = g.fund[u(f)].x(t, i); has(v)) { ++m; s += v; z += v * v; }
        p.middle.push_back(s / m);
        p.spread.push_back(std::max(0.3, std::sqrt(z / m - s / m * s / m)));
    }
    p.x.resize(p.day.size() * u(g.K));
    for (std::size_t i = 0; i < p.day.size(); ++i) p.inputs(g.fund[u(p.day[i].first)].x, p.day[i].second, p.x.data() + i * u(g.K));
    const std::size_t M = u(g.M);
    p.C.assign(M * M, 1.0f);
    for (std::size_t a = 0; a < M; ++a) {
        p.mean.push_back(static_cast<float>(memory[0](q.from, static_cast<int>(a)) / std::sqrt(g.life[a])));
        for (std::size_t b = 0; b < a; ++b) {
            double ab = 0, aa = 0, bb = 0;
            for (std::size_t i = 0; i < p.R.size(); i += M) if (const double y = p.R[i + a], z = p.R[i + b]; has(y) && has(z)) { ab += y * z; aa += y * y; bb += z * z; }
            p.C[a * M + b] = p.C[b * M + a] = static_cast<float>(aa > 0 && bb > 0 ? 0.8 * ab / std::sqrt(aa * bb) : 0.8);
        }
    }
    return p;
}

// The league's rule (opt_sizes) for one day: the best sizes v, 0 .. 2, for ratings r, one structure after the other until nothing moves.
// left = r - C v: what a bit more of each structure would still gain. Returns the factor that keeps the whole at 1.5 units of risk.
float sizes(const Past& p, const float* r, float* v, float* left) {
    std::fill(v, v + p.M, 0.0f);
    std::copy(r, r + p.M, left);
    for (int round = 0; round < 200; ++round) {
        float moved = 0;
        for (int k = 0; k < p.M; ++k) {
            const float by = std::min(2.0f, std::max(0.0f, v[k] + left[k])) - v[k];
            if (by == 0) continue;
            v[k] += by;
            nn::axpy(-by, p.C.data() + k * p.M, left, p.M);
            moved = std::max(moved, std::fabs(by));
        }
        if (moved < 1e-3f) break;
    }
    float risk = 0;
    for (int k = 0; k < p.M; ++k) if (v[k] > 0) risk += v[k] * (r[k] - left[k]);
    return risk > 2.25f ? 1.5f / std::sqrt(risk) : 1.0f;
}

// Utility w'R - w'Cw / 2 of the sizes w that ratings r lead to when the deals bring R, and its slope by r. A structure that is not held, or
// held to the limit, has no slope; the sizes of the others follow their ratings by dv = C^-1 dr (C: their part of the table).
double utility(const Past& p, const float* r, const float* R, float* slope) {
    float v[kMost], left[kMost], a[kMost][kMost + 1], gain = 0, risk = 0;
    const float by = sizes(p, r, v, left);
    int who[kMost], n = 0;
    for (int k = 0; k < p.M; ++k) {
        slope[k] = 0;
        if (v[k] <= 0) continue;
        gain += v[k] * R[k]; risk += v[k] * (r[k] - left[k]);
        if (v[k] < 2) who[n++] = k;
    }
    for (int i = 0; i < n; ++i) {
        const int k = who[i];
        for (int j = 0; j < n; ++j) a[i][j] = p.C[u(k * p.M + who[j])];
        a[i][n] = by < 1 ? by * (R[k] - gain / risk * (r[k] - left[k])) : R[k] - (r[k] - left[k]);
    }
    for (int i = 0; i < n; ++i) for (int j = i + 1; j < n; ++j) { const float m = a[j][i] / a[i][i]; for (int c = i; c <= n; ++c) a[j][c] -= m * a[i][c]; }
    for (int i = n - 1; i >= 0; --i) { float s = a[i][n]; for (int j = i + 1; j < n; ++j) s -= a[i][j] * slope[who[j]]; slope[who[i]] = s / a[i][i]; }
    return static_cast<double>(by * gain - 0.5f * by * by * risk);
}

// One network: inputs -> tanh units -> wishes: how much more of every structure than usual it would like to hold. It adds C x wishes to the ratings.
class Net {
public:
    Net(const Past& p, std::uint64_t seed, int number) : p_(p), luck_(seed, 1000 + static_cast<std::uint64_t>(number)), h_(kUnits), middle_(kUnits, 0.0f), wish_(u(p.M)), back_(kUnits) {
        Rng r(seed, 100 + static_cast<std::uint64_t>(number));
        trunk_ = nn::Dense(w_, p.K, kUnits, r);
        head_ = nn::Dense(w_, kUnits, p.M, r, 0.0);                     // zeros: an untrained network adds nothing
        for (int j = 0; j < kUnits; ++j) w_.w[trunk_.at + u(p.K * kUnits + j)] = static_cast<float>(0.5 * r.normal());
        for (int i = 0; i < p.K; ++i) w_.w[trunk_.at + u(i)] *= 0.3f;   // unit 0 looks at what the book looks at
        for (int i : p.book) w_.w[trunk_.at + u(i)] += 0.5f;
        start_ = w_.w; move_.assign(start_.size(), 0.0f); speed_ = FVec(start_.size(), 1.0f);
        const double wide = centre();
        double all = 0, book = 0;                                       // what a wish of 1 for everything, for the seller alone, does to a rating (squared)
        for (int a = 0; a < p.M; ++a) for (int b = 0; b < p.M; ++b) { const double c = p.C[u(a * p.M + b)]; all += c * c / p.M; if (b == p.seller) book += c * c / p.M; }
        time_ = (1 - kBookShare) / (kUnits * wide * all);
        speed_[head_.at + u(p.seller * kUnits)] = static_cast<float>(kBookShare / (wide * book) / time_);
    }
    // What it adds to the ratings (a year) on a day with these inputs.
    void add(const float* x, float* to) {
        trunk_.run(w_, x, h_.data());
        for (std::size_t j = 0; j < kUnits; ++j) h_[j] = std::tanh(h_[j]) - middle_[j];
        head_.run(w_, h_.data(), wish_.data());
        for (int k = 0; k < p_.M; ++k) to[k] = nn::dot(p_.C.data() + k * p_.M, wish_.data(), p_.M);
    }
    // One day: the utility when the deals bring R (missing = not to be had) and the ratings are pushed; weight x its slope is added to the gradient.
    double climb(const float* x, const float* R, const float* push, float weight) {
        float r[kMost], slope[kMost];
        add(x, r);
        for (int k = 0; k < p_.M; ++k) r[k] = has(R[k]) ? r[k] + p_.mean[u(k)] + push[k] : kNever;
        const double value = utility(p_, r, R, slope);
        std::fill(wish_.begin(), wish_.end(), 0.0f); std::fill(back_.begin(), back_.end(), 0.0f);
        for (int k = 0; k < p_.M; ++k) if (slope[k] != 0) nn::axpy(weight * slope[k], p_.C.data() + k * p_.M, wish_.data(), p_.M);
        head_.back(w_, h_.data(), wish_.data(), back_.data());
        for (std::size_t j = 0; j < kUnits; ++j) { const float y = h_[j] + middle_[j]; back_[j] *= 1 - y * y; }
        trunk_.back(w_, x, back_.data(), nullptr);
        return value;
    }
    // Goes on climbing until its weights could have added `most` to a rating.
    void learn(double most, int steps) {
        const double until = most * most * time_, step = (until - done_) / steps, last = kStop.back() * kStop.back() * time_;
        const double years = p_.years + kBookYears, push = 1.0 / std::sqrt(p_.years + kPull);
        done_ = until;
        float R[kMost], shake[kMost];
        for (int s = 0; s < steps; ++s) {
            w_.clear();
            for (int e = 0; e < kBatch; ++e) {
                const std::size_t i = u(luck_.below(static_cast<int>(p_.day.size())));
                const float* x = p_.x.data() + i * u(p_.K);
                std::copy_n(p_.R.data() + i * u(p_.M), p_.M, R);
                if (luck_.uniform() < kBookYears / years) for (int k = 0; k < p_.M; ++k) R[k] = p_.mean[u(k)] + static_cast<float>(kBookSize * p_.dear(x)) * p_.C[u(k * p_.M + p_.seller)];
                for (int k = 0; k < p_.M; ++k) shake[k] = static_cast<float>(push * std::sqrt(12.0) * (luck_.uniform() - 0.5));
                climb(x, R, shake, static_cast<float>(years / kBatch));
            }
            std::fill_n(w_.g.begin() + static_cast<std::ptrdiff_t>(head_.at + u(kUnits * p_.M)), p_.M, 0.0f);      // no constants: the averages are the business of "memory"
            for (std::size_t i = 0; i < move_.size(); ++i) {
                move_[i] = static_cast<float>(kKeep) * move_[i] + static_cast<float>((1 - kKeep) * step) * (speed_[i] * w_.g[i] - (w_.w[i] - start_[i]) / static_cast<float>(last));
                w_.w[i] += move_[i];
            }
        }
        centre();
    }

private:
    // The average of every unit over the past is taken off, so that the network adds nothing on average. Returns the mean variance of a unit.
    double centre() {
        Vec s(kUnits, 0.0), q(kUnits, 0.0);
        double n = 0, wide = 0;
        for (std::size_t i = 0; i < p_.day.size(); i += 5, ++n) {
            trunk_.run(w_, p_.x.data() + i * u(p_.K), h_.data());
            for (std::size_t j = 0; j < kUnits; ++j) { const double y = std::tanh(h_[j]); s[j] += y; q[j] += y * y; }
        }
        for (std::size_t j = 0; j < kUnits; ++j) { middle_[j] = static_cast<float>(s[j] / n); wide += (q[j] / n - s[j] / n * s[j] / n) / kUnits; }
        return wide;
    }
    const Past& p_;
    Rng luck_;
    nn::Weights w_;
    nn::Dense trunk_, head_;
    FVec h_, middle_, wish_, back_, start_, move_, speed_;
    double time_ = 0, done_ = 0;
};

std::vector<Mat> network(const OptGame& g, const OptTraderCfg& cfg) {
    if (g.M > kMost) throw std::runtime_error("network: the menu is too long");
    const std::size_t F = g.fund.size(), M = u(g.M), S = kOdds.size();
    const int nets = cfg.quick ? 2 : kNets, steps = cfg.quick ? kSteps / 2 : kSteps;
    OptTraderCfg early = cfg;
    early.first = std::min(kStart, cfg.first);
    const std::vector<Mat> memory = opt_trader("memory").trade(g, early);
    std::vector<Mat> out = memory;
    std::vector<std::vector<Mat>> held(S, std::vector<Mat>(F, Mat(g.T, g.M + 1)));      // the sizes every stop chose on the day, last column: their risk w'Cw
    for (const Quarter& q : quarters(g, kStart)) {
        const Past p = look_back(g, memory, q);
        if (p.day.size() < 60) continue;
        // The odds of the stops by their record: what the sizes they chose at the time have brought since, as far as these deals are over.
        std::array<double, kOdds.size()> odds{};
        for (std::size_t i = 0; i < p.day.size(); ++i) {
            const auto& [f, t] = p.day[i];
            const float* R = p.R.data() + i * M;
            bool over = has(held[0][u(f)](t, g.M));
            for (std::size_t s = 0; s < S && over; ++s) for (int k = 0; k < g.M; ++k) over &= !(held[s][u(f)](t, k) > 0) || has(R[k]);
            for (std::size_t s = 0; s < S && over; ++s) {
                const double* w = held[s][u(f)].row(t);
                odds[s] -= 0.5 * w[M] * p.each;
                for (std::size_t k = 0; k < M; ++k) if (w[k] > 0) odds[s] += w[k] * R[k] * p.each;
            }
        }
        const double top = *std::max_element(odds.begin(), odds.end());
        double all = 0;
        for (std::size_t s = 0; s < S; ++s) all += odds[s] = kOdds[s] * std::exp(odds[s] - top);
        // Train, and look at every day of the quarter at each stop.
        const std::size_t days = u(q.to - q.from);
        std::vector<FVec> say(u(nets), FVec((S - 1) * F * days * M));
#pragma omp parallel for schedule(dynamic, 1)
        for (int n = 0; n < nets; ++n) {
            Net net(p, cfg.seed, n);
            FVec x(u(g.K));
            float* to = say[u(n)].data();
            for (double most : kStop) {
                net.learn(most, steps);
                for (std::size_t f = 0; f < F; ++f) for (int t = q.from; t < q.to; ++t, to += M) { p.inputs(g.fund[f].x, t, x.data()); net.add(x.data(), to); }
            }
        }
        for (std::size_t f = 0; f < F; ++f) for (int t = q.from; t < q.to; ++t) {
            Vec sum(M, 0.0);
            for (std::size_t s = 0; s < S; ++s) {
                float r[kMost], v[kMost], left[kMost];
                for (std::size_t k = 0; k < M; ++k) {
                    double y = 0;
                    if (s) for (const FVec& a : say) y += a[(((s - 1) * F + f) * days + u(t - q.from)) * M + k] / static_cast<double>(nets);
                    sum[k] += odds[s] / all * y;
                    r[k] = has(g.fund[f].unit(t, static_cast<int>(k))) ? p.mean[k] + static_cast<float>(y) : kNever;
                }
                const double by = sizes(p, r, v, left);
                double* w = held[s][f].row(t);
                w[M] = 0;
                for (std::size_t k = 0; k < M; ++k) { w[k] = by * v[k]; if (v[k] > 0) w[M] += by * w[k] * (r[k] - left[k]); }
            }
            for (std::size_t k = 0; k < M; ++k) out[f](t, static_cast<int>(k)) += sum[k] * std::sqrt(g.life[k]);
        }
    }
    return out;
}

}  // namespace

void add_opt_network(std::vector<OptTrader>& a) {
    a.push_back({"network", "learner", "small neural networks add to the averages what the day looks like is worth; trained on the utility of the sizes they lead to", network});
}

}  // namespace cme::opt
