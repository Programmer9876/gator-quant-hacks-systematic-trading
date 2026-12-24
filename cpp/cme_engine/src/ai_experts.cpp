// ai_experts.cpp -- learning from experts: the 86 classic rules compete for votes, separately in every risk group.
//
// 1. Books. Every rule trades alone under the league's rules and costs. Its daily profit is written down per risk group, so
//    "rule 17 in metals" is one expert: 86 rules x 7 groups = 602 experts (688 once crypto futures exist), good ones and bad
//    ones, nobody is left out.
// 2. Learners (follow the regularised leader). On the first session of a month a learner looks back at all finished days and
//    picks the votes w that would have made its wealth grow fastest, minus a penalty for leaving the classic mix:
//        sum over days of [ w.r - (w.r)^2 / 2 ]  -  (w - classic)' P (w - classic) / 2 ,   w >= 0
//    r = the experts' profits of the day. w.r - (w.r)^2/2 is the growth of wealth (Kelly): an expert is paid for its profit and
//    charged for moving together with the rest of the team, so ten copies of one trend rule do not get ten votes.
//    No vote can be negative: a classic rule may only be used in its textbook direction.
// 3. Purses (exponential weights over learners). How far to trust the past is not one tuned number: seven learners with different
//    answers bet their own purses at the same risk, and the final votes are the average of their votes, weighted by purse.
//
// What is proven for any sequence of markets, for the textbook form of these steps (new votes every day, nothing rescaled): over
// the days it remembers, (2) loses to the best fixed mix in hindsight at most the penalty of that mix plus a term that grows
// with log(days) (Vovk 2001; Hazan, Agarwal, Kale 2007). (3) loses to its best learner at most log(7) of log-wealth (Cover 1991)
// plus 0.1 a year for being able to change its mind (fixed share: Herbster, Warmuth 1998). That is a promise about regret, not
// about profit, and with monthly votes and the league's own risk target it is a guide, not a guarantee.
#include <algorithm>
#include <map>

#include "ai.hpp"

namespace cme {
namespace {

using std::size_t;

// The starting point of every learner: the seven classic ideas with equal weights (the parts of the rule combo_all).
const std::vector<std::string> kClassic = {"combo_trend", "combo_carry", "combo_relative", "group_trend_32", "skew_250", "value_rel_5y", "same_month"};

// Expected yearly Sharpe ratio of the classic mix: how large the classic votes are next to the steps that `reach` allows. 1 is a
// round and sober number, lower than what the mix earned in the past.
constexpr double kClassicSharpe = 1.0;
// Half of what we do not know about a rule is the same in all risk groups (it works or it does not), half is special to a group.
// Nothing hangs on it: with 0.1 or 0.9 instead of 0.5 the cross-validated result on the design data stays the same.
constexpr double kShared = 0.5;
// Half of the freedom to move is for re-weighting the seven classic parts, because they have the best credentials. The other half is
// open to all 86 rules, because a good rule outside the mix must be able to rise.
constexpr double kClassicFreedom = 0.5;
// A team saves costs because the orders of its members cancel out: the seven classic parts together pay 46-52% of what they would
// pay alone, in every decade of the design data. So a rule is charged half of what it would pay alone.
constexpr double kCostShare = 0.5;
// Every month 1/120 of each purse is shared out equally: a learner that was wrong for long can come back (one change in ten years).
constexpr double kSwitch = 1.0 / 120.0;
constexpr int kFirstDays = 500;                  // two years of results before the first vote; until then there is nothing to learn from

// One learner = one belief about the past.
// `reach`: yearly Sharpe ratio that a better mix may add to the classic one. It is shared by 16 families of rules, so 2 means that a
//          whole family may be worth about 0.35 more or less than expected, which is realistic. 4 and 8 are two and four times as
//          open-minded, which is right once there are many years of evidence. 0 never leaves the classic mix.
//          (Chosen after a look at the design data: 0.5 and 1 left much of the evidence unused. Between 2 and 8 the result is flat.)
// `years`: half-life of the evidence. Strategies fade over a decade, not over months: if the true Sharpe ratio of a rule drifts by
//          0.15 to 0.3 per decade, the best half-life is about 7 to 15 years. 8 and 32 stand on both sides of the middle of that.
//          (A learner with 2 years was dropped after a look at the design data: it did no better than not learning at all.)
struct Learner { double years, reach; };
const std::vector<Learner> kLearners = {{8, 2}, {8, 4}, {8, 8}, {32, 2}, {32, 4}, {32, 8}, {8, 0}};

struct Books {
    size_t T = 0, N = 0, R = 0, G = 0, K = 0;    // days, markets, rules, risk groups, experts (number = rule x G + group)
    std::vector<std::vector<float>> f;           // forecast / 10 of every rule, T x N, NaN = no opinion
    std::vector<float> gross, cost;              // T x K: profit before costs; the bill for yesterday's trades, without the "trading used to be dearer" factor
    Vec classic, freedom;                        // per rule: weight in the classic mix; share of the freedom to move
};

Books keep_books(const Ctx& c, bool quick) {
    std::vector<const Rule*> rules;
    std::vector<bool> part;                      // is it one of the seven classic parts?
    std::map<std::string, int> family;
    int others = 0;
    for (const Rule& r : all_rules()) {
        const bool yes = std::find(kClassic.begin(), kClassic.end(), r.name) != kClassic.end();
        if (quick && !yes && others++ % 5) continue;                                        // tests: the classic parts and a fifth of the rest
        rules.push_back(&r); part.push_back(yes);
        ++family[r.family];
    }
    Books b;
    b.T = static_cast<size_t>(c.p.T); b.N = static_cast<size_t>(c.p.N); b.R = rules.size(); b.G = static_cast<size_t>(c.p.groups); b.K = b.R * b.G;
    for (size_t i = 0; i < b.R; ++i) {           // every family gets the same freedom, however many variants of its idea exist
        b.classic.push_back(part[i] ? 1.0 / static_cast<double>(kClassic.size()) : 0.0);
        b.freedom.push_back(kClassicFreedom * b.classic[i] + (1.0 - kClassicFreedom) / static_cast<double>(family.size()) / family[rules[i]->family]);
    }
    b.f.resize(b.R);
    b.gross.assign(b.T * b.K, 0.0f); b.cost = b.gross;
    // The league's own simulator, but with a constant scale (this limit always binds) instead of a volatility target for every
    // single rule: only then is the profit of a team the sum of the profits of its members.
    SimCfg s = league_rules();
    s.max_scale = 0.01;
    const double unit = s.capital * s.max_scale * s.vol_target / std::sqrt(kDaysPerYear);
    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < b.R; ++i) {
        const Mat f = forecast(*rules[i], c);
        const SimResult r = simulate(c.p, c.d, f, s, 0, c.p.T);
        for (double v : f.a) b.f[i].push_back(static_cast<float>(v / kForecastAvg));
        for (int t = 1; t < c.p.T; ++t) {
            Vec won(b.G, 0.0), paid(b.G, 0.0);
            for (int j = 0; j < c.p.N; ++j) {
                const auto u = static_cast<size_t>(j), g = static_cast<size_t>(c.p.group[u]);
                const double x = r.held(t - 1, j) * c.p.mult[u] * c.p.chg(t, j);
                won[g] += x / unit;
                paid[g] += (x - r.pnl(t, j) * s.capital) / unit / era_cost(c.p.date[static_cast<size_t>(t)]);
            }
            for (size_t g = 0; g < b.G; ++g) {
                const size_t at = static_cast<size_t>(t) * b.K + i * b.G + g;
                b.gross[at] = static_cast<float>(won[g]);
                // The bill comes one session later, because only then it is known whether a contract was rolled at the close of day t.
                if (t + 1 < c.p.T && paid[g] > 1e-12) b.cost[at + b.K] = static_cast<float>(paid[g]);    // less is rounding dust, not a trade
            }
        }
    }
    return b;
}

// Finds the w >= 0 that minimises w'Aw/2 - w'r, one vote at a time until nothing moves. `w` holds the start and the result.
void solve(const Vec& A, const Vec& r, Vec& w) {
    const size_t K = r.size();
    Vec slope(K);
    for (size_t i = 0; i < K; ++i) slope[i] = -r[i];
    for (size_t i = 0; i < K; ++i) if (w[i] > 0.0) for (size_t j = 0; j < K; ++j) slope[j] += w[i] * A[i * K + j];
    for (int round = 0; round < 1000; ++round) {
        double moved = 0.0;
        for (size_t i = 0; i < K; ++i) {
            const double a = A[i * K + i];
            if (!(a > 0.0)) continue;                                                       // an expert that has never traded
            const double to = std::max(0.0, w[i] - slope[i] / a), d = to - w[i];
            if (d == 0.0) continue;
            for (size_t j = 0; j < K; ++j) slope[j] += d * A[i * K + j];
            w[i] = to;
            moved += d * d * a;
        }
        if (moved < 1e-8) break;
    }
}

// The votes of one learner, set at the close of each of the given rows and scaled to a yearly risk of 1 (empty = too early).
std::vector<Vec> learn(const Books& b, const Ctx& c, const std::vector<int>& months, const Learner& who) {
    const size_t K = b.K, G = b.G;
    Vec won(K, 0.0), paid(K, 0.0), days(K, 0.0), S(K * K, 0.0), w(K, 0.0);                  // S: sums of products of daily profits
    double all = 0.0, mix2 = 0.0;
    int seen = 0, t = 0;
    std::vector<Vec> out(months.size());
    for (size_t m = 0; m < months.size(); ++m) {
        for (; t <= months[m]; ++t) {            // old days fade: the same as giving later days a larger and larger weight z
            const double z = std::exp2(t / (kDaysPerYear * who.years));
            const float *g = b.gross.data() + static_cast<size_t>(t) * K, *k = b.cost.data() + static_cast<size_t>(t) * K;
            double mix = 0.0;
            bool any = false;
            for (size_t i = 0; i < K; ++i) {
                if (g[i] == 0.0f && k[i] == 0.0f) continue;                                 // neither a position nor a bill
                const double x = static_cast<double>(g[i]), zx = z * x;
                any = true;
                days[i] += z; won[i] += zx; paid[i] += z * static_cast<double>(k[i]);
                mix += b.classic[i / G] * x;
                for (size_t j = 0; j <= i; ++j) S[i * K + j] += zx * static_cast<double>(g[j]);
            }
            if (any) { all += z; mix2 += z * mix * mix; ++seen; }
        }
        if (seen < kFirstDays || !(mix2 > 0.0)) continue;
        const double now = std::exp2(-months[m] / (kDaysPerYear * who.years));
        // Old trades are charged at today's cost level: the question is what a rule would earn from now on.
        const double level = kCostShare * era_cost(c.p.date[static_cast<size_t>(months[m])]);
        const double size = kClassicSharpe / std::sqrt(kDaysPerYear * mix2 / all);          // Kelly: yearly risk of a bet = its Sharpe ratio
        Vec start(K, 0.0);
        for (size_t i = 0; i < K; ++i) if (days[i] > 0.0) start[i] = size * b.classic[i / G];
        if (who.reach > 0.0) {
            Vec A(K * K, 0.0), r(K, 0.0);
            for (size_t i = 0; i < K; ++i) for (size_t j = 0; j <= i; ++j) A[i * K + j] = A[j * K + i] = now * S[i * K + j];
            for (size_t i = 0; i < K; ++i) r[i] = now * (won[i] - level * paid[i]);
            for (size_t i = 0; i < b.R; ++i) {                                              // the penalty P, one block per rule
                double var = 0.0, sum = 0.0;
                int n = 0;
                for (size_t e = i * G; e < (i + 1) * G; ++e) if (days[e] > 0.0) { var += S[e * K + e] / days[e]; sum += start[e]; ++n; }
                if (!(var > 0.0)) continue;
                // Belief: votes in the n groups = classic votes + one common step + one step per group. P is the inverse covariance.
                const double v = who.reach * who.reach / kDaysPerYear * b.freedom[i] / var;
                const double own = 1.0 / (v * (1.0 - kShared)), common = own * kShared / (1.0 - kShared + n * kShared);
                for (size_t e = i * G; e < (i + 1) * G; ++e) {
                    if (!(days[e] > 0.0)) continue;
                    r[e] += own * start[e] - common * sum;
                    for (size_t q = i * G; q < (i + 1) * G; ++q) if (days[q] > 0.0) A[e * K + q] += (e == q ? own : 0.0) - common;
                }
            }
            if (std::all_of(w.begin(), w.end(), [](double x) { return x == 0.0; })) w = start;
            solve(A, r, w);                                                                 // starts from last month's votes, so it is quick
        } else {
            w = start;
        }
        double risk = 0.0;
        for (size_t i = 0; i < K; ++i) {
            if (w[i] == 0.0) continue;
            double x = 0.5 * S[i * K + i] * w[i];
            for (size_t j = 0; j < i; ++j) x += S[i * K + j] * w[j];
            risk += 2.0 * w[i] * x;
        }
        risk = std::sqrt(risk / all * kDaysPerYear);
        out[m] = w;
        if (risk > 0.0) for (double& x : out[m]) x /= risk;
    }
    return out;
}

Mat experts(const Ctx& c, const AgentCfg& cfg) {
    const Books b = keep_books(c, cfg.quick);
    const std::vector<Learner> who = cfg.quick ? std::vector<Learner>{{32, 4}, {8, 0}} : kLearners;
    const size_t L = who.size();
    // New votes at the close of the first session of a month. Learning is cheap here, so cfg.every counts months, not years.
    std::vector<int> months;
    const int step = cfg.every * (cfg.quick ? 6 : 1);
    for (int t = 1, n = 0; t < c.p.T; ++t)
        if (c.d.month[static_cast<size_t>(t)] != c.d.month[static_cast<size_t>(t - 1)] && ++n % step == 0) months.push_back(t);
    std::vector<std::vector<Vec>> votes(L);
    #pragma omp parallel for schedule(dynamic)
    for (size_t l = 0; l < L; ++l) votes[l] = learn(b, c, months, who[l]);

    Mat out(c.p.T, c.p.N);
    const std::vector<Fold> folds = yearly_folds(c, cfg.first_year, cfg.every);
    const int from = folds.empty() ? c.p.T : folds.front().from;                            // no forecasts before cfg.first_year
    Vec purse(L, 1.0 / static_cast<double>(L));
    for (size_t m = 0; m < months.size(); ++m) {
        if (votes[0][m].empty()) continue;
        const int next = m + 1 < months.size() ? months[m + 1] : c.p.T;                     // row of the next vote
        Vec w(b.K, 0.0);
        for (size_t l = 0; l < L; ++l) for (size_t i = 0; i < b.K; ++i) w[i] += purse[l] * votes[l][m][i];
        for (int t = std::max(from, months[m]); t < next; ++t)
            for (size_t j = 0; j < b.N; ++j) {
                if (c.d.live(t, static_cast<int>(j)) != 1.0) continue;
                double sum = 0.0, awake = 0.0, total = 0.0;
                for (size_t i = 0; i < b.R; ++i) {
                    const double v = w[i * b.G + static_cast<size_t>(c.p.group[j])];
                    const float f = b.f[i][static_cast<size_t>(t) * b.N + j];
                    total += v;
                    if (std::isfinite(f)) { sum += v * static_cast<double>(f); awake += v; }
                }
                // Sleeping experts (Freund et al. 1997): a rule without an opinion hands its votes to the others. If nobody with a
                // vote has an opinion (first weeks of a new risk group) the cell stays empty: 0 would let the league hold a hedge.
                if (awake > 0.0) out(t, static_cast<int>(j)) = sum * total / awake;
            }
        for (int t = months[m] + 1; t <= std::min(next, c.p.T - 1); ++t) {                  // the learners bet until the next vote
            const float *g = b.gross.data() + static_cast<size_t>(t) * b.K, *k = b.cost.data() + static_cast<size_t>(t) * b.K;
            const double level = kCostShare * era_cost(c.p.date[static_cast<size_t>(t)]);
            double sum = 0.0;
            for (size_t l = 0; l < L; ++l) {
                double r = 0.0;                                                             // yearly risk 1 = Kelly bet on a Sharpe ratio of 1
                for (size_t i = 0; i < b.K; ++i) r += votes[l][m][i] * (static_cast<double>(g[i]) - level * static_cast<double>(k[i]));
                purse[l] *= std::max(0.05, 1.0 + r);                                        // nobody goes broke in one day
                sum += purse[l];
            }
            for (double& x : purse) x /= sum;
        }
        for (double& x : purse) x = (1.0 - kSwitch) * x + kSwitch / static_cast<double>(L);
    }
    return out;
}

}  // namespace

void add_experts_agents(std::vector<Agent>& a) {
    a.push_back({"experts", "online", "86 classic rules x risk groups as experts: follow the regularised leader, purses over seven learners, monthly", experts});
}

}  // namespace cme
