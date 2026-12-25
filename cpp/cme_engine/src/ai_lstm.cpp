// ai_lstm.cpp -- "lstm", a deep momentum network: a small recurrent network that learns a correction to the classic mix.
//
// Most models forecast prices and turn the forecast into positions afterwards. This one picks the position itself and is
// trained on what counts in the end: the Sharpe ratio of the whole portfolio after costs (Lim, Zohren, Roberts 2019).
//
//     position = classic mix + correction          correction = squash(v . h),  h = output of 16 recurrent units
//
// A unit keeps a moving average of a weighted sum of the signals. Its two gates decide every day how fast this average
// forgets and how much of it is shown. They look at volatility, the size of recent moves and how much markets move together.
//
// The edge is tiny and thirty years are few examples, so most choices here keep the network from learning accidents:
//   * Training starts exactly at the classic mix (v = 0) and is short: what the data do not clearly ask for stays as it is.
//   * Mirror symmetry. Signals with a direction only enter the averages, and without a constant; the gates see only numbers
//     without a direction. Turn every chart upside down and all positions flip. So the network cannot learn "always buy
//     bonds", the most tempting lesson of 1981-2012 and one that cannot repeat.
//   * It is not told which market or group it looks at: later years bring markets it has never seen.
//   * Signals and units are switched off at random while it learns, its weights are averaged over the second half of the
//     training, and positions over four networks with different random starts.
//   * Settings were chosen in made-up worlds, not by the design result: real signals, real days with a coin-flip direction,
//     plus an assumed edge, so the right answer is known. There half or double of any setting below changes the Sharpe
//     ratio by 0.04 or less, and four networks beat one by about 0.02. Bolder training only loses more when the mix is right.
//
// Honest result on 1990-2012: a net Sharpe ratio of 1.41 (seeds 1.39 to 1.41) against 1.36 for the mix and 1.39 for a version
// with one plain weight per signal. Both gains are about one standard error (0.04 and 0.03) or less, so neither is proven, and
// the daily profits are 98% correlated with those of the mix.
#include <algorithm>
#include <array>

#include "ai.hpp"
#include "nn.hpp"

namespace cme {
namespace {

using std::size_t;

// ---------------------------------------------------------------- settings
constexpr int H = 16;                  // recurrent units: enough for a few ideas, few enough for 500 weights in total
constexpr int kDays = 63;              // counted days of a training window: a quarter, longer than most trades
constexpr int kWarm = 21;              // days before them that only fill the memory of the units
constexpr int kBatch = 12;             // windows per step: three years, because the Sharpe ratio of less is mostly noise
constexpr int kSteps = 150;            // training steps: n years of history get the share n / (n + 10) of them (see train)
constexpr double kRate = 0.006;        // size of a step (Adam): no weight can move by more than about 0.6 in a training
constexpr double kDrop = 0.2;          // share of the signals and of the units that is switched off in a step
constexpr double kMemory = 21.0;       // longest memory at the start, in days: slower memory is already in the signals
constexpr int kSeeds = 4;              // networks to average; eight are not better
constexpr int kRefit = 2;              // years between two trainings: one more year on top of ten or more changes little

// Inputs with a direction: the classic mix, its seven ideas, and the plain moves over 1, 5, 21, 63, 126 and 252 days.
constexpr std::array kSigned = {
    "combo_all", "combo_trend", "combo_carry", "combo_relative", "group_trend_32", "skew_250", "value_rel_5y", "same_month",
    "rev_1", "rev_5", "zmom_21", "zmom_63", "zmom_126", "zmom_252"};
constexpr int S = static_cast<int>(kSigned.size()), E = 8;     // inputs with a direction, and without one (the first is the constant 1)

// ---------------------------------------------------------------- the data as the networks see them
// Market by market in time order: a window is one block of memory.
struct Table {
    int T = 0, N = 0;
    std::vector<float> s, e;           // the inputs, S and E numbers per day; 1 = average size, 0 = unknown
    std::vector<float> mix;            // the classic mix, 1 = an average position
    std::vector<float> gain, fee, zone;// of one average position: profit, cost of one trade, half-width of the no-trade zone
    std::vector<char> live;
    size_t at(int t, int j) const { return static_cast<size_t>(j) * static_cast<size_t>(T) + static_cast<size_t>(t); }
};

// Solves A x = b (Cholesky) for a symmetric positive definite A; both are overwritten.
void solve(Vec& A, Vec& b, size_t n) {
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j <= i; ++j) {
            double s = A[i * n + j];
            for (size_t k = 0; k < j; ++k) s -= A[i * n + k] * A[j * n + k];
            A[i * n + j] = i == j ? std::sqrt(std::max(s, 1e-9)) : s / A[j * n + j];
        }
    for (size_t i = 0; i < n; ++i) { for (size_t k = 0; k < i; ++k) b[i] -= A[i * n + k] * b[k]; b[i] /= A[i * n + i]; }
    for (size_t i = n; i-- > 0;) { for (size_t k = i + 1; k < n; ++k) b[i] -= A[k * n + i] * b[k]; b[i] /= A[i * n + i]; }
}

void read_inputs(const Ctx& c, Table& d) {
    std::vector<Mat> in(kSigned.size());
    #pragma omp parallel for schedule(dynamic)
    for (size_t k = 0; k < kSigned.size(); ++k) in[k] = forecast(rule(kSigned[k]), c);
    const Features f = make_features(c);
    const int rank = f.column("vol_rank"), now = f.column("vol_now"), together = f.column("togetherness");
    const auto num = [](double x) { return has(x) ? static_cast<float>(x) : 0.0f; };
    for (int j = 0; j < d.N; ++j)
        for (int t = 0; t < d.T; ++t) {
            const size_t i = d.at(t, j);
            d.live[i] = c.d.live(t, j) == 1.0 && has(in[0](t, j));
            if (!d.live[i]) continue;
            float *s = d.s.data() + i * S, *e = d.e.data() + i * E;
            const float* x = f.at(t, j);
            for (size_t k = 0; k < kSigned.size(); ++k) s[k] = num(in[k](t, j) / kForecastAvg);
            d.mix[i] = s[0];
            // For the gates: the constant, today's volatility among all earlier days and against the last year, how much markets
            // move together, and the size of the last day, week and month and of the mix, whatever their direction.
            e[0] = 1.0f; e[1] = num(x[rank]); e[2] = num(x[now]); e[3] = 0.5f * num(x[together]);
            e[4] = std::fabs(s[8]) - 1.0f; e[5] = std::fabs(s[9]) - 1.0f; e[6] = std::fabs(s[10]) - 1.0f; e[7] = std::fabs(s[0]) - 1.0f;
        }
}

// What a position earns and costs, sized as the simulator does it: markets that move together share one bet, and the
// portfolio is scaled by the past risk of the classic mix, so wild years do not count more than calm ones. Row t holds the
// profit of day t + 2 (a forecast of day t is traded at the close of t + 1): only the training may look at it, see train.
// Not charged here: the rolls from one contract to the next, over 40% of the simulator's costs. Training underrates the costs.
void read_outcomes(const Ctx& c, Table& d) {
    const SimCfg rules = league_rules();
    Correlation corr(c.d, rules.corr_halflife);
    const double keep = std::pow(0.5, 1.0 / rules.scale_halflife);
    double num = 0.0, den = 0.0;       // past average of the squared daily profit of the classic mix
    Vec A, B, x, lesson, mine(static_cast<size_t>(d.T), 0.0), sum(static_cast<size_t>(d.N), 0.0), days = sum;
    std::vector<int> who;
    for (int t = 0; t + 2 < d.T; ++t) {
        corr.step(t);
        if (t >= 2 && mine[static_cast<size_t>(t - 2)] != 0.0) { const double u = mine[static_cast<size_t>(t - 2)]; num = keep * num + u * u; den = keep * den + 1.0; }
        who.clear();
        for (int j = 0; j < d.N; ++j) if (d.live[d.at(t, j)]) who.push_back(j);
        const size_t n = who.size();
        if (n < 5) continue;
        A.assign(n * n, 0.0); x.assign(n, 0.0);
        for (size_t a = 0; a < n; ++a) {
            x[a] = clip(c.p.chg(t + 2, who[a]) / c.d.sig(t, who[a]), -5.0, 5.0);
            for (size_t b = 0; b <= a; ++b) A[a * n + b] = a == b ? 1.0 : (1.0 - rules.own) * corr.at(who[a], who[b]);
        }
        lesson = x;                    // the same without the profits of markets that teach nothing: they must not come in through a hedge
        const bool some = !c.d.learn.empty();
        if (some) { for (size_t a = 0; a < n; ++a) if (!c.d.teaches(who[a])) lesson[a] = 0.0; B = A; solve(B, lesson, n); }
        solve(A, x, n);
        if (!some) lesson = x;
        const double root = std::sqrt(static_cast<double>(n)), risk = den > 40.0 ? std::sqrt(num / den) : 1.0;
        for (size_t a = 0; a < n; ++a) {
            const auto j = static_cast<size_t>(who[a]);
            const size_t i = d.at(t, who[a]);
            mine[static_cast<size_t>(t)] += static_cast<double>(d.mix[i]) * x[a] / root;
            const double k = trade_cost(c.p, who[a], 20250101) / (c.p.mult[j] * c.d.sig(t, who[a]));     // today's costs; train() raises them for the past
            sum[j] = keep * sum[j] + std::fabs(static_cast<double>(d.mix[i])); days[j] = keep * days[j] + 1.0;
            d.gain[i] = static_cast<float>(lesson[a] / (root * risk));
            d.fee[i] = c.d.teaches(who[a]) ? static_cast<float>(k / (root * risk)) : 0.0f;
            d.zone[i] = static_cast<float>(rules.buffer * clip(std::cbrt(k / (0.0015 * std::sqrt(kDaysPerYear))), 0.5, 5.0) * sum[j] / days[j]);
        }
    }
}

Table prepare(const Ctx& c) {
    Table d;
    d.T = c.p.T; d.N = c.p.N;
    const size_t cells = static_cast<size_t>(d.T) * static_cast<size_t>(d.N);
    d.s.assign(cells * S, 0.0f); d.e.assign(cells * E, 0.0f); d.live.assign(cells, 0);
    d.mix.assign(cells, 0.0f); d.gain = d.fee = d.zone = d.mix;
    read_inputs(c, d);
    read_outcomes(c, d);
    return d;
}

// ---------------------------------------------------------------- the recurrent units
// Places in the weight list: forget gate and output gate (E x H each), weighted sum of the signals (S x H), output (H).
constexpr int kF = 0, kO = kF + E * H, kS = kO + E * H, kV = kS + S * H, kAll = kV + H;

// Looks like tanh but needs only a square root: fast, and the same digits on every computer.
inline float squash(float x) { return x / std::sqrt(1.0f + x * x); }

struct Step { float f[H], o[H], q[H], c[H], sf[H], so[H], sq[H]; };    // one day: gates, weighted sum, memory, three slopes

// Reads L days of one market and writes v . h for every day. A textbook LSTM also feeds h back into the gates and has a
// third gate for what comes in. The feedback did not help in the made-up worlds, and with "in = 1 - forget" the memory stays an
// average of the signals. That leaves a fifth of the weights and an eighth of the running time.
void run(const float* w, const float* s, const float* e, int L, Step* m, float* y) {
    float c[H] = {}, h[H] = {};
    for (int t = 0; t < L; ++t, s += S, e += E) {
        float af[H] = {}, ao[H] = {}, aq[H] = {};
        for (int k = 0; k < E; ++k) { nn::axpy(e[k], w + kF + k * H, af, H); nn::axpy(e[k], w + kO + k * H, ao, H); }
        for (int k = 0; k < S; ++k) nn::axpy(s[k], w + kS + k * H, aq, H);
        Step& r = m[t];
        #pragma omp simd
        for (int i = 0; i < H; ++i) {
            const float gf = 1.0f / std::sqrt(1.0f + af[i] * af[i]), go = 1.0f / std::sqrt(1.0f + ao[i] * ao[i]), gq = 1.0f / std::sqrt(1.0f + aq[i] * aq[i]);
            r.f[i] = 0.5f + 0.5f * af[i] * gf; r.o[i] = 0.5f + 0.5f * ao[i] * go; r.q[i] = aq[i] * gq;
            r.sf[i] = 0.5f * gf * gf * gf; r.so[i] = 0.5f * go * go * go; r.sq[i] = gq * gq * gq;
            c[i] = r.f[i] * c[i] + (1.0f - r.f[i]) * r.q[i];
            r.c[i] = c[i];
            h[i] = r.o[i] * c[i];
        }
        y[t] = nn::dot(w + kV, h, H);
    }
}

// Adds up x[k] (one input) times d (slopes of all units) over the days, for every input k.
template <int K> void outer(const float* x, const float* d, int L, float* g) {
    for (int k = 0; k < K; ++k) {
        float a[H] = {};
        for (int t = 0; t < L; ++t) nn::axpy(x[t * K + k], d + t * H, a, H);
        nn::axpy(1.0f, a, g + k * H, H);
    }
}

// The way back through time: from dy, the slope of the loss by every y, to the slope by every weight (added to g).
void back(const float* w, const float* s, const float* e, int L, const Step* m, const float* dy, float* g, nn::FVec& tmp) {
    const auto n = static_cast<std::ptrdiff_t>(L) * H;
    tmp.resize(static_cast<size_t>(3 * n));
    float *df = tmp.data(), *dO = df + n, *dq = dO + n, later[H] = {}, gv[H] = {};
    const float zero[H] = {};
    for (int t = L; t-- > 0;) {
        const Step& r = m[t];
        const float* c0 = t ? m[t - 1].c : zero;
        float *pf = df + t * H, *po = dO + t * H, *pq = dq + t * H;
        #pragma omp simd
        for (int i = 0; i < H; ++i) {
            const float u = dy[t] * w[kV + i], dc = later[i] + u * r.o[i];
            gv[i] += dy[t] * r.o[i] * r.c[i];
            po[i] = u * r.c[i] * r.so[i];
            pf[i] = dc * (c0[i] - r.q[i]) * r.sf[i];
            pq[i] = dc * (1.0f - r.f[i]) * r.sq[i];
            later[i] = dc * r.f[i];
        }
    }
    outer<E>(e, df, L, g + kF); outer<E>(e, dO, L, g + kO); outer<S>(s, dq, L, g + kS);
    nn::axpy(1.0f, gv, g + kV, H);
}

// ---------------------------------------------------------------- one training step
struct Batch {
    std::vector<Step> mem;
    nn::FVec y, dy, tmp;
    std::vector<signed char> side;                             // +1 bought, -1 sold, 0 nothing done
    std::vector<double> profit, slope;

    // Trades some windows (first rows in `start`) and adds the slope of minus the Sharpe ratio by every weight to `grad`.
    // Positions are held behind the simulator's no-trade zone: only a change that leaves the zone is traded, paid for and
    // learned from. Without it the network pays for small changes that nobody trades, and learns to do nothing.
    void run_all(const Table& d, const float* w, const std::vector<int>& start, double era, float* grad) {
        constexpr int L = kWarm + kDays;
        struct Seq { size_t day, i; };                         // first counted day in `profit`, first cell of the table
        std::vector<Seq> seq;
        for (size_t b = 0; b < start.size(); ++b)
            for (int j = 0; j < d.N; ++j) {
                const size_t i = d.at(start[b], j);
                bool any = false;
                for (size_t t = kWarm; t < L && !any; ++t) any = d.live[i + t];
                if (any) seq.push_back({b * kDays, i});
            }
        mem.resize(seq.size() * L); y.resize(seq.size() * L); dy.resize(y.size()); side.resize(y.size());
        profit.assign(start.size() * kDays, 0.0);
        const auto level = static_cast<float>(era), wide = static_cast<float>(std::cbrt(era));
        for (size_t q = 0; q < seq.size(); ++q) {
            const auto [day, i] = seq[q];
            const size_t at = q * L;
            run(w, d.s.data() + i * S, d.e.data() + i * E, L, mem.data() + at, y.data() + at);
            float held = 0.0f;
            for (size_t t = 0; t < L; ++t) {
                side[at + t] = 0;
                if (!d.live[i + t]) { held = 0.0f; continue; }
                const float want = d.mix[i + t] + squash(y[at + t]), z = d.zone[i + t] * wide;
                const float now = held < want - z ? want - z : held > want + z ? want + z : held;
                side[at + t] = now > held ? 1 : now < held ? -1 : 0;
                if (t >= kWarm) profit[day + t - kWarm] += static_cast<double>(now * d.gain[i + t] - level * d.fee[i + t] * std::fabs(now - held));
                held = now;
            }
        }
        nn::sharpe_loss(profit, slope);
        for (size_t q = 0; q < seq.size(); ++q) {
            const auto [day, i] = seq[q];
            const size_t at = q * L;
            float later = 0.0f;                                // slope of the loss by the position held after today's trade
            for (size_t t = L; t-- > 0;) {
                dy[at + t] = 0.0f;
                if (!d.live[i + t]) { later = 0.0f; continue; }
                const float by_profit = t >= kWarm ? static_cast<float>(slope[day + t - kWarm]) : 0.0f;
                later += by_profit * d.gain[i + t];
                if (side[at + t] == 0) continue;               // nothing traded: yesterday's position goes on
                const float paid = by_profit * level * d.fee[i + t] * static_cast<float>(side[at + t]), p = squash(y[at + t]), flat = 1.0f - p * p;
                dy[at + t] = (later - paid) * flat * std::sqrt(std::max(flat, 0.0f));
                later = paid;
            }
            back(w, d.s.data() + i * S, d.e.data() + i * E, L, mem.data() + at, dy.data() + at, grad, tmp);
        }
    }
};

// ---------------------------------------------------------------- training
// One network from the days first .. fit. The last window ends on day fit - 2, whose profit is known at the close of `fit`.
nn::FVec train(const Table& d, int first, int fit, double era, int most, Rng r) {
    constexpr int L = kWarm + kDays;
    nn::Weights p;
    p.add(kAll);                                               // the output weights stay 0: at first the correction is nothing
    for (int i = 0; i < 2 * E * H; ++i) p.w[static_cast<size_t>(kF + i)] = static_cast<float>(0.5 * r.normal());
    for (int i = 0; i < S * H; ++i) p.w[static_cast<size_t>(kS + i)] = static_cast<float>(1.4 / std::sqrt(S) * r.normal());
    for (int i = 0; i < H; ++i) {                              // units start with memories spread from one day to a month
        const double days = 1.25 * std::pow(kMemory / 1.25, (i + 0.5) / H), y = 1.0 - 2.0 / days;
        p.w[static_cast<size_t>(kF + i)] = static_cast<float>(y / std::sqrt(1.0 - y * y));
        p.w[static_cast<size_t>(kO + i)] = 0.0f;
    }
    if (fit - 1 - L - kDays < first) return p.w;               // hardly any history: stay with the classic mix
    // Short training = strong pull towards the mix. It may grow with the evidence, but levels off: about ten years are
    // needed before an extra Sharpe ratio of 0.3 stands out from the noise.
    const double years = (fit - 1 - first) / kDaysPerYear;
    const int steps = std::max(1, static_cast<int>(most * years / (years + 10.0)));
    nn::Adam adam(kRate);
    Batch batch;
    nn::FVec w(p.w.size()), mask(p.w.size()), sum(p.w.size(), 0.0f);
    std::vector<int> pool, start;                              // windows that wait for their turn; windows of this step
    for (int step = 0; step < steps; ++step) {
        start.clear();
        while (start.size() < kBatch) {
            if (pool.empty()) {                                // a new pass: cut the history into quarters that do not overlap
                for (int a = fit - 1 - L - r.below(kDays); a >= first; a -= kDays) pool.push_back(a);
                r.shuffle(pool);
            }
            start.push_back(pool.back());
            pool.pop_back();
        }
        std::fill(mask.begin(), mask.end(), 1.0f);
        const auto drop = [&](int at, int n) { const float m = r.uniform() < kDrop ? 0.0f : static_cast<float>(1.0 / (1.0 - kDrop)); std::fill_n(mask.begin() + at, n, m); };
        for (int k = 0; k < S; ++k) drop(kS + k * H, H);
        for (int i = 0; i < H; ++i) drop(kV + i, 1);
        for (size_t i = 0; i < w.size(); ++i) w[i] = p.w[i] * mask[i];
        p.clear();
        batch.run_all(d, w.data(), start, era, p.g.data());
        for (size_t i = 0; i < w.size(); ++i) p.g[i] *= mask[i];
        adam.step(p);                                          // also limits the length of the slope to 1
        if (step >= steps / 2) for (size_t i = 0; i < w.size(); ++i) sum[i] += p.w[i] / static_cast<float>(steps - steps / 2);
    }
    return sum;
}

// ---------------------------------------------------------------- walk-forward
// Every network starts from scratch, not from the last one: then all trainings can run at the same time, and a lesson from
// years ago does not linger. Its random start depends only on the seed, so two trainings in a row give similar networks.
Mat trade(const Ctx& c, const AgentCfg& cfg) {
    const Table d = prepare(c);
    const auto seeds = static_cast<size_t>(cfg.quick ? 1 : kSeeds), skip = static_cast<size_t>(cfg.every >= kRefit ? 1 : kRefit);
    const std::vector<Fold> year = yearly_folds(c, cfg.first_year, cfg.every);
    std::vector<Fold> fold;
    for (size_t k = 0; k < year.size(); ++k) { if (k % skip == 0) fold.push_back(year[k]); else fold.back().to = year[k].to; }
    int first = 0;                                             // first day with at least five markets
    for (; first < d.T; ++first) { int n = 0; for (int j = 0; j < d.N; ++j) n += d.live[d.at(first, j)]; if (n >= 5) break; }

    std::vector<nn::FVec> part(fold.size() * seeds);           // the corrections of every network for its own years
    #pragma omp parallel for schedule(dynamic)
    for (size_t b = 0; b < part.size(); ++b) {
        const size_t k = part.size() - 1 - b;                  // longest history first: better use of the cores
        const Fold& f = fold[k / seeds];
        const nn::FVec w = train(d, first, f.fit, era_cost(c.p.date[static_cast<size_t>(f.fit)]), cfg.quick ? kSteps / 5 : kSteps, Rng(cfg.seed, k % seeds));
        const int a = std::max(0, f.from - kDays), L = f.to - a;                           // a quarter fills the memory
        std::vector<Step> mem(static_cast<size_t>(L));
        nn::FVec y(static_cast<size_t>(L));
        for (int j = 0; j < d.N; ++j) {
            run(w.data(), d.s.data() + d.at(a, j) * S, d.e.data() + d.at(a, j) * E, L, mem.data(), y.data());
            for (int t = f.from; t < f.to; ++t) part[k].push_back(squash(y[static_cast<size_t>(t - a)]));
        }
    }
    // The years before the first training get the classic mix itself; they only warm up the simulator.
    Mat out(d.T, d.N);
    for (int t = 0; t < d.T; ++t) for (int j = 0; j < d.N; ++j) if (d.live[d.at(t, j)]) out(t, j) = static_cast<double>(d.mix[d.at(t, j)]);
    for (size_t k = 0; k < part.size(); ++k) {
        const float* x = part[k].data();
        for (int j = 0; j < d.N; ++j) for (int t = fold[k / seeds].from; t < fold[k / seeds].to; ++t, ++x) if (has(out(t, j))) out(t, j) += static_cast<double>(*x) / static_cast<double>(seeds);
    }
    return out;
}

}  // namespace

void add_lstm_agents(std::vector<Agent>& a) {
    a.push_back({"lstm", "recurrent", "deep momentum network: a small recurrent network corrects the classic mix", trade});
}

}  // namespace cme
