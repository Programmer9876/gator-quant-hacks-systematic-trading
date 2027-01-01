// ai_linear.cpp -- two traders whose forecast is a weighted sum of signals. They differ in where the weights come from.
//
// "ridge"   The simplest learner, one weight per input, the same for all markets. The weights are learned from past returns
//           (ridge regression). The penalty is not tuned: it follows from how much a weight can plausibly matter. If a
//           classic signal is worth a yearly Sharpe of about 0.3 on one market, its weight on a 21-day move is about 0.03
//           standard deviations.
// "linear"  The weights are the textbook ones and never change. That was not the plan. Many ways of learning from returns
//           which idea pays were tried on 1990-2012 (weights pulled towards the textbook ones, never negative, per group,
//           slow forgetting, trust set by the evidence) and none beat the fixed weights it started from. Twenty years tell
//           an idea's yearly Sharpe ratio only to about +-0.2, which is too little to set twelve weights. A regression
//           that foresees what the mix itself will say in the coming weeks, to trade ahead of its own changes of mind, was
//           dropped too: no measurable gain once the season below had stopped jumping at every month end. What did help was
//           that smooth season. The five ideas that the classic mix does not have add almost nothing next to it (+0.02 in
//           the yearly Sharpe ratio, standard error 0.04); they stay because their weight was fixed before the first test.
//           The only things learned from data are every market's own seasonal pattern and the usual size of every signal.
//           There are no random numbers, so the seed changes nothing.
#include <string>

#include "ai.hpp"

namespace cme {
namespace {

using std::size_t;

// ---------------------------------------------------------------- ridge: weights learned from returns

// Solves (A + diag) w = b by Cholesky; A is K x K.
Vec solve(Vec A, Vec b, const Vec& diag) {
    const size_t K = b.size();
    for (size_t i = 0; i < K; ++i) A[i * K + i] += diag[i];
    for (size_t i = 0; i < K; ++i)
        for (size_t j = 0; j <= i; ++j) {
            double s = A[i * K + j];
            for (size_t k = 0; k < j; ++k) s -= A[i * K + k] * A[j * K + k];
            A[i * K + j] = i == j ? std::sqrt(std::max(s, 1e-12)) : s / A[j * K + j];
        }
    for (size_t i = 0; i < K; ++i) { for (size_t k = 0; k < i; ++k) b[i] -= A[i * K + k] * b[k]; b[i] /= A[i * K + i]; }
    for (size_t i = K; i-- > 0;) { for (size_t k = i + 1; k < K; ++k) b[i] -= A[k * K + i] * b[k]; b[i] /= A[i * K + i]; }
    return b;
}

Mat ridge(const Ctx& c, const AgentCfg& cfg, int h, double sd_weight) {
    const Features f = make_features(c);
    const Mat y = target(c, h), w = day_weights(c);
    const size_t K = static_cast<size_t>(f.K);
    Mat out(c.p.T, c.p.N);
    Vec A(K * K, 0.0), b(K, 0.0);
    int next = 0;                                                  // first row that is not in A and b yet
    bool taught = false;
    for (const Fold& s : yearly_folds(c, cfg.first_year, cfg.every)) {
        for (; next + 1 + h <= s.fit; ++next)
            for (int j = 0; j < c.p.N; ++j) {
                if (!has(y(next, j)) || w(next, j) <= 0.0) continue;
                const float* x = f.at(next, j);
                taught = true;
                for (size_t k = 0; k < K; ++k) {
                    const double v = has(x[k]) ? w(next, j) * static_cast<double>(x[k]) : 0.0;
                    if (v == 0.0) continue;
                    b[k] += v * y(next, j);
                    for (size_t q = 0; q <= k; ++q) if (has(x[q])) A[k * K + q] += v * static_cast<double>(x[q]);
                }
            }
        if (!taught) continue;                                     // no opinion; a forecast of zero would count in the usual size
        // Each day has total weight 1 and holds about ten independent bets; days overlap h-fold.
        const Vec beta = solve(A, b, Vec(K, h / 10.0 / (sd_weight * sd_weight)));
        for (int t = s.from; t < s.to; ++t)
            for (int j = 0; j < c.p.N; ++j) {
                if (c.d.live(t, j) != 1.0) continue;
                const float* x = f.at(t, j);
                double v = 0.0;
                for (size_t k = 0; k < K; ++k) if (has(x[k])) v += beta[k] * static_cast<double>(x[k]);
                out(t, j) = v;
            }
    }
    return out;
}

// ---------------------------------------------------------------- linear: textbook weights, better signals
// Three signals of its own, written like the rules of the engine: they fill a table, forecast() does the rest.

// season: what did this market do at this time of the year before? The classic rule (same_month) looks up one calendar month.
// It changes its mind completely at every month end and is silent about the weeks after that. Weather and harvests do not
// care about the first of the month, so this one averages all two-month moves that began within a month of today's date in
// earlier years. Two months because positions are held about that long (20 or 64 days instead of 42 change nothing). Like in
// the classic rule, the long-run drift of the market stays in: bonds were a buy on 82% of the days from 1990 to 2012.
void season(const Ctx& c, Mat& o) {
    constexpr size_t kMove = 42, kSide = 21;                       // days with a quote
    // A good season is worth a yearly Sharpe ratio of about 0.3. Then the average of 252 / 0.3^2 = 2800 days is half truth,
    // half luck, so a market with few years behind it gets a small forecast (1000 days instead of 2800 changes nothing).
    constexpr double kDoubt = 2800.0;
    per_market(c, o, [&](const Line& s, Vec& y) {
        std::vector<int> date;
        for (const int t : s.t) date.push_back(c.p.date[static_cast<size_t>(t)]);
        Vec sum(y.size() + 1, 0.0);                                // running sum of cumz, the price in standard deviations
        for (size_t k = 0; k < y.size(); ++k) sum[k + 1] = sum[k] + (has(s.cumz[k]) ? s.cumz[k] : 0.0);
        for (size_t k = 0; k < y.size(); ++k) {
            double moves = 0.0, days = 0.0;
            for (int then = date[k] - 10000;; then -= 10000) {     // yyyymmdd: the same date one year earlier, two years ...
                const auto i = static_cast<size_t>(std::upper_bound(date.begin(), date.end(), then) - date.begin());
                if (i < kSide || !has(s.cumz[i - kSide])) break;   // before the market's first year
                const size_t a = i - kSide, b = a + kMove, e = b + kMove;
                if (e > k) continue;                               // the last of these moves is not over yet
                // Average price of the days b .. e-1 minus that of the days a .. b-1 = the average of 42 moves over 42 days.
                moves += (sum[e] - sum[b] - (sum[b] - sum[a])) / kMove;
                days += 1.5 * kMove;                               // they overlap: together worth 63 separate days
            }
            if (days > 0.0) y[k] = moves / (days + kDoubt);
        }
    });
}

// group_carry: is the whole group paid for being held? Average 60-day roll yield of its markets. For currencies this is the
// interest advantage over the dollar, for bonds the slope of the yield curve. (The classic mix only has every market's own
// carry and its carry against the group.)
void group_carry(const Ctx& c, Mat& o) {
    Mat own(c.p.T, c.p.N);
    per_market(c, own, [](const Line& s, Vec& y) { y = ema(s.carry, 60); });
    for (int t = 0; t < c.p.T; ++t) {
        Vec sum(static_cast<size_t>(c.p.groups), 0.0), n = sum;
        auto g = [&](int j) { return static_cast<size_t>(c.p.group[static_cast<size_t>(j)]); };
        for (int j = 0; j < c.p.N; ++j) if (c.d.live(t, j) == 1.0 && has(own(t, j))) { sum[g(j)] += own(t, j); n[g(j)] += 1.0; }
        for (int j = 0; j < c.p.N; ++j) if (n[g(j)] > 0.0) o(t, j) = sum[g(j)] / n[g(j)];
    }
}

// premium: always long what is risky to own. Stocks and commodities pay for that on average. Currencies do not, and what bonds
// pay is already measured by their carry; the great fall in yields since 1981 is not a premium and cannot happen twice.
// Crypto is left out: no futures on it existed before 2013, so to be always long there would be hindsight, not a premium.
void premium(const Ctx& c, Mat& o) {
    for (int j = 0; j < c.p.N; ++j) {
        const std::string& k = c.p.cls[static_cast<size_t>(j)];
        if (k != "RATES" && k != "FX" && k != "CRYPTO") for (int t = 0; t < c.p.T; ++t) o(t, j) = 1.0;
    }
}

// An idea is one reason to hold a market. Its signals are different speeds of the same thing and are averaged first, so that
// an idea does not count more because it comes in more speeds.
struct Idea { double weight; std::vector<std::string> signals; };

// Weight 1: the seven ideas of the classic mix (human_mix), with the better season. Weight 1/2: ideas from newer papers. They
// are partly the old ideas again, and their papers were written with hindsight, so they are believed half as much. Full weight
// or none gives the same result (net Sharpe ratio 1.53 and 1.52 instead of 1.54).
const std::vector<Idea> kIdeas = {
    {1.0, {"ewmac_8", "ewmac_16", "ewmac_32", "ewmac_64", "breakout_40", "breakout_80", "breakout_160"}},    // trend
    {1.0, {"carry_5", "carry_20", "carry_60", "carry_120"}},                                                 // roll yield
    {1.0, {"xsmom_126", "xsmom_12_1", "carry_rel_60"}},      // stronger and better paid than the rest of its group
    {1.0, {"group_trend_32"}},                               // trend of the whole group
    {1.0, {"skew_250"}},                                     // markets with rare big losses pay more
    {1.0, {"value_rel_5y"}},                                 // cheap against five years ago, compared with the group
    {1.0, {"season"}},
    {0.5, {"carry_change_60", "carry_change_250"}},          // is the roll yield improving? (Boons, Prado 2019)
    {0.5, {"accel_16", "accel_32", "accel_64"}},             // is the trend getting stronger? (Carver)
    {0.5, {"cross_asset"}},                                  // rising bonds are good for stocks (Pitkajarvi et al. 2020)
    {0.5, {"group_carry"}},                                  // (for currencies: Lustig et al. 2014)
    {0.5, {"premium"}}};

Mat signal(const std::string& name, const Ctx& c) {
    static const std::vector<Rule> own = {{"season", "seasonal", "the same weeks of earlier years", season},
                                          {"group_carry", "carry", "average roll yield of the group", group_carry},
                                          {"premium", "benchmark", "always long stocks and commodities", premium}};
    for (const Rule& r : own) if (r.name == name) return forecast(r, c);
    return forecast(rule(name), c);
}

Mat linear(const Ctx& c, const AgentCfg& cfg) {
    Mat mix(c.p.T, c.p.N), out(c.p.T, c.p.N);
    for (const Idea& idea : kIdeas) {
        std::vector<Mat> f;
        for (const auto& name : idea.signals) if (f.empty() || !cfg.quick) f.push_back(signal(name, c));     // tests: one per idea
        std::vector<const Mat*> q;
        for (const Mat& m : f) q.push_back(&m);
        const Mat view = blend(q, c);                              // average, brought to the same usual size as every other idea
        // An idea without an opinion counts as zero (the classic mix leaves it out): fewer reasons, smaller position. Where no idea has one
        // the cell stays empty; a forecast of zero would count in the usual size.
        for (size_t k = 0; k < mix.a.size(); ++k) if (has(view.a[k])) mix.a[k] = (has(mix.a[k]) ? mix.a[k] : 0.0) + idea.weight * view.a[k];
    }
    // Nothing is fitted here, so the folds only say from which day on a forecast is wanted.
    for (const Fold& s : yearly_folds(c, cfg.first_year, cfg.every))
        for (int t = s.from; t < s.to; ++t) for (int j = 0; j < c.p.N; ++j) if (c.d.live(t, j) == 1.0) out(t, j) = mix(t, j);
    return out;
}

}  // namespace

void add_linear_agents(std::vector<Agent>& a) {
    a.push_back({"ridge", "linear", "ridge regression on all inputs, 21-day target, refitted every year", [](const Ctx& c, const AgentCfg& g) { return ridge(c, g, 21, 0.03); }});
    a.push_back({"linear", "linear", "twelve textbook ideas with fixed weights; learns only every market's own season", linear});
}

}  // namespace cme
