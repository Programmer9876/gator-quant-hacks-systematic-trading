// ai_rl.cpp -- a trading policy that knows its costs and its own position, and a learner that improves it by playing the
// past again and again (direct policy search, the simplest kind of reinforcement learning).
//
// THE POLICY ("rl"). Every day every live market gets a wish = weighted sum of 13 textbook ideas x brakes. The brakes are
// high volatility, markets that all move together, and the yearly cost of trading this market. The policy remembers its
// last wish and keeps it until the new one is clearly different, because every change of mind costs money.
//
// THE LEARNER ("rl_learned"). At the end of every year the policy plays its whole past under the rules and costs of the
// league: once as it is, and twice for each of its 17 parameters (a little more, a little less). The daily rewards after
// costs show what every parameter does to profit and risk. The learner moves to the best Sharpe ratio, held back by a
// prior around the policy above.
//
// WHAT CAME OUT (walk-forward, 1990-2012). Started without brakes, the learner moved towards the two volatility brakes and
// ended 0.05 Sharpe above its start (standard error 0.05). They are also what theory says, so they are built in now. A
// direct test does not confirm them: without them and the brake for togetherness the policy scores the same (difference
// 0.00, standard error 0.03). From there the learner ended between 0.02 below and 0.01 above its own starting point, in
// five comparisons with three lists of ideas (standard error 0.02). Which idea pays best cannot be learned: those that had
// helped most up to 1994 or 2004 helped less than the others afterwards. So "rl" is the simple policy with nothing learned,
// and "rl_learned" stays here for everybody to check.
#include <algorithm>
#include <array>
#include <cmath>

#include "ai.hpp"
#include "nn.hpp"
#include "rng.hpp"

namespace cme {
namespace {

using std::size_t;

// The seven classic ideas count 1 each, as in the classic mix (trend is split into fast and slow, relative strength into
// momentum and carry, by their number of rules; the parts are not rescaled, so relative strength really counts about 0.7
// and trend about 0.9). Four more ideas with a shorter record count half, so that no single one matters much; two of them
// mostly lean on a classic one (accel on trend, carry_250 on carry). This list was written down before the first run and
// never changed by results. Signals keep their textbook sign.
struct Idea { double weight; std::vector<std::string> rules; };
const std::vector<Idea>& ideas() {
    static const std::vector<Idea> list = {
        {3.0 / 7, {"ewmac_8", "ewmac_16", "breakout_40"}},                      // trend, faster half
        {4.0 / 7, {"ewmac_32", "ewmac_64", "breakout_80", "breakout_160"}},     // trend, slower half
        {1.0, {"carry_5", "carry_20", "carry_60", "carry_120"}},                // carry
        {2.0 / 3, {"xsmom_126", "xsmom_12_1"}},                                 // strength against the group: momentum
        {1.0 / 3, {"carry_rel_60"}},                                            // strength against the group: carry
        {1.0, {"group_trend_32"}},                                              // trend of the whole group
        {1.0, {"skew_250"}},                                                    // sell lottery tickets
        {1.0, {"value_rel_5y"}},                                                // five-year losers of the group
        {1.0, {"same_month"}},                                                  // season
        {0.5, {"accel_32", "accel_64"}},                                        // trend that gets stronger
        {0.5, {"carry_change_60", "carry_change_250"}},                         // carry that gets better
        {0.5, {"carry_250"}},                                                   // carry without the harvest cycle
        {0.5, {"cross_asset"}}};                                                // stocks and bonds look at each other
    return list;
}

// Brakes: wish x exp(-sum of brake x state). Risk per position is already constant (the simulator divides by volatility),
// so the only question is whether a unit of risk earns less in such times. `sd` is the prior of the learner.
enum State { kWild, kRank, kTogether, kDrag, kStates };
constexpr std::array<double, kStates> kBrake = {
    0.2,        // log variance of the last month against the last year, both in units of the volatility known the day before,
                // so it sees jumps and not long wild times. Premia do not grow with volatility (Moreira, Muir 2017); the
                // full correction would be 0.5, this is a careful part of it
    0.2,        // rank of today's volatility among all earlier days, -1 .. 1: a third of Carver's published rule
    0.1,        // share of the common factor: 40 markets that move together are one bet
    2.5};       // yearly cost of trading and rolling this market in units of its risk. A market earns about 0.4 risks a year
                // before costs, so a cost of x eats x / 0.4 of it
constexpr std::array<double, kStates> kBrakeSd = {0.15, 0.15, 0.1, 1.0};
constexpr double kLogWeightSd = 0.35;    // prior of the learner: an idea may be 1.4 times better or worse than believed

// Half-width of the band in which the policy keeps its last wish, in average wishes (wider where trading is dear). On
// coin-flip data 0.1 saves about a sixth of the trading costs and hardly changes the daily gross profit (correlation 0.995).
constexpr double kPatience = 0.1;

// Solves A X = B (A symmetric positive definite n x n, B n x m, row by row) by Cholesky.
Vec solve(Vec A, Vec B, size_t n, size_t m) {
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j <= i; ++j) {
            double s = A[i * n + j];
            for (size_t k = 0; k < j; ++k) s -= A[i * n + k] * A[j * n + k];
            A[i * n + j] = i == j ? std::sqrt(std::max(s, 1e-12)) : s / A[j * n + j];
        }
    for (size_t c = 0; c < m; ++c) {
        for (size_t i = 0; i < n; ++i) { for (size_t k = 0; k < i; ++k) B[i * m + c] -= A[i * n + k] * B[k * m + c]; B[i * m + c] /= A[i * n + i]; }
        for (size_t i = n; i-- > 0;) { for (size_t k = i + 1; k < n; ++k) B[i * m + c] -= A[k * n + i] * B[k * m + c]; B[i * m + c] /= A[i * n + i]; }
    }
    return B;
}

// Everything the policy sees and pays, worked out once. A cell = one live market on one day; row t knows rows <= t only.
struct Past {
    const Panel& p;
    const Derived& d;
    SimCfg rules = league_rules();
    int T;
    size_t N, K = ideas().size();
    std::vector<size_t> at, market;         // cells of day t: at[t] .. at[t + 1] - 1; market of a cell
    std::vector<float> x, z;                // K signals (missing = 0 = no opinion) and kStates states per cell
    std::vector<float> one, zone;           // position of an average wish; relative width of the no-trade zone
    std::vector<size_t> inv_at;             // where the inverse correlation matrix of day t starts in `inv`
    std::vector<float> inv;
    Vec trade, roll, era;                   // cost of trading and of rolling one unit; era: the past was more expensive

    explicit Past(const Ctx& c) : p(c.p), d(c.d), T(c.p.T), N(static_cast<size_t>(c.p.N)) {
        std::vector<Mat> signal(K);
        #pragma omp parallel for schedule(dynamic)
        for (size_t k = 0; k < K; ++k) {
            std::vector<Mat> f;
            std::vector<const Mat*> all;
            for (const std::string& r : ideas()[k].rules) f.push_back(forecast(rule(r), c));
            for (const Mat& m : f) all.push_back(&m);
            signal[k] = blend(all, c);
        }
        const Features f = make_features(c);
        const int wild = f.column("vol_now"), rank = f.column("vol_rank"), together = f.column("togetherness");
        for (size_t j = 0; j < N; ++j) {
            trade.push_back(p.fee[j] / p.mult[j] + p.half_spread[j]);
            roll.push_back(2.0 * p.fee[j] / p.mult[j] + p.half_spread[j]);
        }
        Correlation corr(c.d, rules.corr_halflife);
        std::vector<int> live, before, rolls(N, 0);
        int made = 0;                                                 // day of the present inverse matrix
        for (int t = 0; t < T; ++t) {
            corr.step(t);
            era.push_back(era_cost(p.date[static_cast<size_t>(t)]));
            at.push_back(market.size());
            live.clear();
            for (int j = 0; j < p.N; ++j) {
                rolls[static_cast<size_t>(j)] += (t >= 1 && p.roll(t - 1, j) == 1.0) - (t >= 253 && p.roll(t - 253, j) == 1.0);   // a roll at today's close shows only tomorrow
                if (c.d.live(t, j) == 1.0) live.push_back(j);
            }
            const size_t n = live.size();
            if (t == 0 || live != before || t - made >= 5) {          // correlations hardly change within a week
                Vec A(n * n), I(n * n, 0.0);
                for (size_t a = 0; a < n; ++a) { I[a * n + a] = 1.0; for (size_t b = 0; b < n; ++b) A[a * n + b] = a == b ? 1.0 : (1.0 - rules.own) * corr.at(live[a], live[b]); }
                inv_at.push_back(inv.size());
                for (double v : solve(std::move(A), std::move(I), n, n)) inv.push_back(static_cast<float>(v));
                made = t; before = live;
            } else inv_at.push_back(inv_at.back());
            for (int j : live) {
                const size_t u = static_cast<size_t>(j);
                const double risk = c.d.sig(t, j) * std::sqrt(kDaysPerYear);                       // of a year, in points
                market.push_back(u);
                for (const Mat& m : signal) x.push_back(static_cast<float>(has(m(t, j)) ? m(t, j) / kForecastAvg : 0.0));
                // Drag: ten average positions traded a year (what a mix like this does) plus the rolls of the last year.
                const double drag = era.back() * (10.0 * trade[u] + rolls[u] * roll[u]) / risk;
                const float* s = f.at(t, j);
                for (const float v : {s[wild], s[rank], s[together], static_cast<float>(drag)}) z.push_back(std::isfinite(v) ? v : 0.0f);
                one.push_back(static_cast<float>(rules.vol_target / (std::sqrt(static_cast<double>(n)) * risk)));
                zone.push_back(static_cast<float>(clip(std::cbrt(trade[u] * era.back() / (0.0015 * risk)), 0.5, 5.0)));
            }
        }
        at.push_back(market.size());
    }
};

struct Policy { std::vector<float> weight; std::array<float, kStates> brake; };

// phi = distance from the starting policy in standard deviations of the prior: first the log weights, then the brakes.
Policy decode(const Vec& phi) {
    Policy q;
    const size_t K = ideas().size();
    for (size_t k = 0; k < K; ++k) q.weight.push_back(static_cast<float>(ideas()[k].weight * std::exp(kLogWeightSd * phi[k])));
    for (size_t i = 0; i < kStates; ++i) q.brake[i] = static_cast<float>(kBrake[i] + kBrakeSd[i] * phi[K + i]);
    return q;
}

// The policy plays the first `rows` days. Returns the reward of every day: profit after costs, share of capital. The rules
// are those of sim.cpp; this copy is about ten times faster because signals and matrices are ready. `wish` receives the
// forecasts (their average size so far is 1, so that policies of different years can be joined).
Vec play(const Past& w, const Policy& q, int rows, Mat* wish = nullptr) {
    const size_t N = w.N, K = w.K;
    const double target = w.rules.vol_target / std::sqrt(kDaysPerYear), decay = std::pow(0.5, 1.0 / w.rules.scale_halflife), mem = std::pow(0.5, 1.0 / 126.0);
    Vec reward(static_cast<size_t>(rows), 0.0), held(N, 0.0), usual(N, 0.0), seen(N, 0.0), mine(N, kNaN), next(N, kNaN);
    std::array<Vec, 3> unit = {held, held, held}, slack = unit;                        // positions and zones of the last three days
    std::vector<float> b(N);
    double num = 0.0, den = 0.0, scale = 0.0, sum = 0.0, count = 0.0;
    int obs = 0;
    for (int t = 0; t < rows; ++t) {
        const size_t ut = static_cast<size_t>(t), a = w.at[ut], n = w.at[ut + 1] - a;
        Vec &u0 = unit[ut % 3], &s0 = slack[ut % 3];
        const Vec &u1 = unit[(ut + 2) % 3], &s1 = slack[(ut + 2) % 3], &u2 = unit[(ut + 1) % 3];      // yesterday, the day before
        const double *chg = w.p.chg.row(t), *ok = w.p.ok.row(t), *rolls = w.p.roll.row(std::max(t - 1, 0));
        // The reward of today; then yesterday's decision is traded, up to the edge of the no-trade zone.
        double gain = 0.0, raw = 0.0, cost = 0.0;
        bool any = false;
        for (size_t j = 0; j < N; ++j) {
            const bool teaches = w.d.teaches(static_cast<int>(j));                    // the reward counts these markets only
            if (teaches) gain += held[j] * chg[j];
            raw += u2[j] * chg[j];
            any = any || u2[j] != 0.0;
            if (teaches && rolls[j] == 1.0) cost += std::fabs(held[j]) * w.roll[j];               // rolled last night: only now we know
            if (ok[j] == 1.0) {
                const double want = u1[j] * scale, room = s1[j] * scale, to = clip(held[j], want - room, want + room);
                if (teaches) cost += std::fabs(to - held[j]) * w.trade[j];
                held[j] = to;
            }
        }
        reward[ut] = gain - cost * w.era[ut];
        if (any) { num = decay * num + raw * raw; den = decay * den + 1.0; ++obs; }     // own volatility -> size of the book
        scale = obs >= w.rules.scale_min_obs && num > 0.0 ? std::min(w.rules.max_scale, target / std::sqrt(num / den)) : 0.0;

        // The new wish. The policy stays with its last one while that is inside the band; a market that was gone is new.
        const double size = count > 0.0 ? sum / count : 0.0;                            // average size of a wish so far
        std::fill(next.begin(), next.end(), kNaN);
        for (size_t c = a; c < a + n; ++c) {
            const size_t j = w.market[c];
            const float v = nn::dot(q.weight.data(), w.x.data() + c * K, static_cast<int>(K)) * std::exp(-nn::dot(q.brake.data(), w.z.data() + c * kStates, kStates));
            const double f = static_cast<double>(v), band = kPatience * static_cast<double>(w.zone[c]) * size;
            next[j] = has(mine[j]) ? clip(mine[j], f - band, f + band) : f;
            sum += std::fabs(next[j]); count += 1.0;
        }
        mine.swap(next);
        std::fill(u0.begin(), u0.end(), 0.0); std::fill(s0.begin(), s0.end(), 0.0);
        if (!(sum > 0.0)) { count = 0.0; continue; }        // no signal yet: such days must not count as wishes of size zero
        for (size_t c = a; c < a + n; ++c) {
            const double f = mine[w.market[c]] * count / sum;
            if (wish) (*wish)(t, static_cast<int>(w.market[c])) = f;
            b[c - a] = static_cast<float>(clip(f, -kForecastCap / kForecastAvg, kForecastCap / kForecastAvg));
        }
        // Markets that move together share one bet. Position and no-trade zone for tomorrow (after 500 wishes, as the league).
        for (size_t i = 0; i < n && count >= 500.0; ++i) {
            const size_t j = w.market[a + i];
            const double v = static_cast<double>(nn::dot(w.inv.data() + w.inv_at[ut] + i * n, b.data(), static_cast<int>(n))), one = static_cast<double>(w.one[a + i]);
            usual[j] = mem * usual[j] + std::fabs(v); seen[j] = mem * seen[j] + 1.0;
            u0[j] = one * v;
            s0[j] = one * w.rules.buffer * static_cast<double>(w.zone[a + i]) * std::max(usual[j] / seen[j], 1e-9);
        }
    }
    return reward;
}

// The best step for one opinion about the past. s and S are sums over days of y and y y', y = (reward of the present
// policy, slope of the reward for every parameter). Maximises days x Sharpe^2 / 2 - distance^2 / 2: the first part is the
// evidence that a policy is better, the second the prior. k = profit / variance; if the policy loses money k is 0: no
// evidence, so back to the start.
Vec best_step(const Vec& s, const Vec& S, const Vec& phi) {
    const size_t P = phi.size(), Q = P + 1;
    Vec d(P, 0.0);
    for (int round = 0; round < 10; ++round) {
        double m = s[0], v = S[0];
        for (size_t i = 0; i < P; ++i) { m += s[i + 1] * d[i]; v += 2.0 * S[i + 1] * d[i]; for (size_t j = 0; j < P; ++j) v += d[i] * d[j] * S[(i + 1) * Q + j + 1]; }
        const double k = v > 0.0 ? std::max(m / v, 0.0) : 0.0;
        Vec A(P * P), b(P);
        for (size_t i = 0; i < P; ++i) {
            b[i] = k * s[i + 1] - k * k * S[i + 1] - phi[i];
            for (size_t j = 0; j < P; ++j) A[i * P + j] = k * k * S[(i + 1) * Q + j + 1] + (i == j);
        }
        d = solve(std::move(A), std::move(b), P, 1);
        for (double& e : d) e = clip(e, -1.0, 1.0);                   // the slopes are only valid nearby
    }
    return d;
}

// Learning at the close of row `fit`: rewards up to that day only. Every bag weighs the years of the past differently
// (Bayesian bootstrap); the average step does not hang on a single lucky year.
Vec learn(const Past& w, Vec phi, const std::vector<int>& year, int fit, const std::vector<Vec>& bags, int rounds) {
    const size_t P = phi.size(), Q = P + 1, years = static_cast<size_t>(year[static_cast<size_t>(fit)]) + 1;
    constexpr double kNudge = 0.5;                                    // standard deviations up and down
    for (int round = 0; round < rounds; ++round) {
        std::vector<Vec> r(2 * P + 1);
        #pragma omp parallel for schedule(dynamic)
        for (size_t m = 0; m < r.size(); ++m) {
            Vec q = phi;
            if (m) q[(m - 1) / 2] += m % 2 ? kNudge : -kNudge;
            r[m] = play(w, decode(q), fit + 1);
        }
        std::vector<Vec> s(years, Vec(Q, 0.0)), S(years, Vec(Q * Q, 0.0));
        Vec y(Q), step(P, 0.0);
        for (size_t t = 0; t < r[0].size(); ++t) {
            const size_t u = static_cast<size_t>(year[t]);
            y[0] = r[0][t];
            for (size_t i = 0; i < P; ++i) y[i + 1] = (r[2 * i + 1][t] - r[2 * i + 2][t]) / (2.0 * kNudge);
            for (size_t i = 0; i < Q; ++i) { s[u][i] += y[i]; for (size_t j = 0; j < Q; ++j) S[u][i * Q + j] += y[i] * y[j]; }
        }
        for (const Vec& weight : bags) {
            Vec a(Q, 0.0), A(Q * Q, 0.0);
            double total = 0.0;
            for (size_t u = 0; u < years; ++u) total += weight[u];
            for (size_t u = 0; u < years; ++u) {
                const double k = weight[u] * static_cast<double>(years) / total;
                for (size_t i = 0; i < Q; ++i) a[i] += k * s[u][i];
                for (size_t i = 0; i < Q * Q; ++i) A[i] += k * S[u][i];
            }
            const Vec d = best_step(a, A, phi);
            for (size_t i = 0; i < P; ++i) step[i] += d[i] / static_cast<double>(bags.size());
        }
        for (size_t i = 0; i < P; ++i) phi[i] += 0.5 * step[i];       // half steps: full ones jump to and fro
    }
    return phi;
}

Mat trader(const Ctx& c, const AgentCfg& cfg, bool learned) {
    const Past w(c);
    Vec phi(w.K + kStates, 0.0);                                      // 0 = the starting policy
    Mat out(c.p.T, c.p.N);
    play(w, decode(phi), c.p.T, &out);
    if (!learned) return out;
    std::vector<int> year;
    for (int y : c.d.year) year.push_back(y - c.d.year.front());
    std::vector<Vec> bags;
    for (std::uint64_t b = 0; b < (cfg.quick ? 8u : 32u); ++b) {
        Rng rng(cfg.seed, b);
        bags.emplace_back();
        for (int y = 0; y <= year.back(); ++y) bags.back().push_back(-std::log(1.0 - rng.uniform()));
    }
    for (const Fold& s : yearly_folds(c, cfg.first_year, cfg.every)) {
        phi = learn(w, phi, year, s.fit, bags, cfg.quick ? 1 : 3);    // continues where last year stopped
        Mat wish(c.p.T, c.p.N);
        play(w, decode(phi), s.to, &wish);
        std::copy(wish.row(s.from), wish.row(s.from) + static_cast<std::ptrdiff_t>(s.to - s.from) * c.p.N, out.row(s.from));
    }
    return out;
}

}  // namespace

void add_rl_agents(std::vector<Agent>& a) {
    a.push_back({"rl", "policy", "13 textbook ideas with brakes, cost sense and patience; nothing learned", [](const Ctx& c, const AgentCfg& g) { return trader(c, g, false); }});
    a.push_back({"rl_learned", "policy", "the same policy after playing its own past every year (direct policy search)", [](const Ctx& c, const AgentCfg& g) { return trader(c, g, true); }});
}

}  // namespace cme
