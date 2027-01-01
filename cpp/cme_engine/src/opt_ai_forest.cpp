// opt_ai_forest.cpp -- "forest": small decision trees, one after the other, that correct what theory says about every structure on the menu.
//
// 1  THEORY FIRST. The bell curve takes every structure apart (make_of): how much of its risk is the direction of the fund, how much it gains
//    when options cost more than the fund moves, whose far moves it insures. Each part gets a yearly Sharpe ratio; that of selling volatility
//    changes with the day (kInput). What today's bid and ask take away is known (costs()): it is subtracted, not learnt.
// 2  THEN THE TREES. A finished deal teaches what it earned per year beyond theory. Three sorts of trees share the lessons of all structures
//    and funds: what selling volatility is worth on such a day, what the direction is worth, which kinds of structures do better than their
//    parts. A buyer learns the same as a seller with the opposite sign: "sell when it is dear" is learnt once and not 17 times.
// 3  LITTLE BELIEF IN LITTLE DATA. Deals that overlap and funds that move together count once: the weights add up to independent years. The
//    level of a tree is pulled towards zero, a branch towards the one above it, and no branch may contradict a sign that theory knows.
// 4  HOW MANY TREES? Five sets are grown, each without a fifth of the past: whole half-years, and the deals next to them. How well the trees
//    foretell the half-years they never saw decides how much each round counts: with next to no evidence half of them do, with a clear picture
//    all. The forecast is the average of the five sets. No random numbers are needed.
// NUMBERS  Shares earned a Sharpe ratio of about 0.4 over the last century. Sellers of index volatility earned nearly 1 before costs (Israelov and
//    Nielsen 2015); we believe about half: 0.3 and what a usual premium adds. Slopes of kInput: inputs and signs are theory, the
//    variance of next month being a mix of the last week, month, quarter and the long run (Corsi 2009) with a wandering premium on top. How steep is
//    not derived: about three quarters of what least squares find in a dozen made-up worlds with two speeds of volatility and such a premium. Puts
//    are dearer than calls (Israelov and Tummala 2017). The pulls say how far off theory may be, see forest().
// DROPPED  30 made-up worlds of 18 years, with crises and a premium as in the textbook, steady, missing, or highest when the near term is dear.
//    Nothing gained: deeper trees, twice as many smaller steps, ten sets, longer or shorter blocks, pulls half or three times as hard, a learnt
//    share of theory's timing, cutting off the largest results. Worse: a fixed number of rounds; no trees for the kinds of structures (0.1 of a
//    Sharpe ratio); the same without the opposite sign for buyers, which bought and sold the same thing on the same day.
// WORTH    In 35 other worlds that no choice was made on, the trees led theory without trees by 0.06 of a Sharpe ratio, +- 0.05 (deals added up, no
//    account). With the finished engine and real accounts in 15 more: 1.07, theory alone 1.04 (the lead: 0.03 +- 0.09), "memory" 0.99, "pricer" 1.11.
//    So theory does most of the work, and what the trees add is not proven. In most of these worlds the premium looks as theory
//    expects; in some there is none, or it falls and rises the other way.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "opt_league.hpp"
#include "opt_math.hpp"
#include "stats.hpp"

namespace cme::opt {
namespace {

using Row = std::vector<float>;
std::size_t u(int t) { return static_cast<std::size_t>(t); }

constexpr double kFund = 0.4, kSell = 0.3, kPuts = 0.3;                // Sharpe ratios of theory, a year, before costs: the fund; a hedged seller on an ordinary day; one unit of `tail`
constexpr double kNoise = 0.35, kFee = 0.0065, kAlike = 0.85;          // the volatility of a month misses its forecast by about a third; fee per share; likeness of the funds
constexpr int kFolds = 5, kBlock = 126, kGap = 21, kBins = 16;

// What a structure is made of. The fund moves like a bell curve with a volatility of 18% a year; z = its move until the deal is over, in standard deviations.
struct Make {
    double dir = 0;                // the part of its risk that is the direction of the fund: how alike its result and z are; 0 with a hedge
    double vol = 0;                // gain when options cost more than the fund moves, against its own risk: +1 for a hedged seller, less without a hedge, where the end point makes far more noise
    double tail = 0;               // whose far moves it insures: + the falls, - the rises
    double days = 0, far = 0;      // how long it is held; distance of the strikes in standard deviations
    double side = 1;               // +1 sells options or holds the fund, -1 the opposite
    bool hedged = false;
};
Make make_of(const Spec& s) {
    const double v = 0.18, hold = (s.dte - s.exit) / 365.0, sd = v * std::sqrt(hold);
    Vec K, rest;
    double paid = 0, gain = 0;
    Make m;
    m.hedged = s.hedge >= 0;
    for (const Leg& l : s.legs) {
        const double years = (l.dte ? l.dte : s.dte) / 365.0, w = v * std::sqrt(years), last = K.empty() ? 1.0 : K.back();
        const double x = l.by == Leg::By::Delta ? std::exp(norm_inv(l.put ? l.x : 1 - l.x) * w) : l.by == Leg::By::Money ? l.x : l.by == Leg::By::Shift ? last + l.x : last;
        K.push_back(x);
        rest.push_back(v * std::sqrt(std::max(years - hold, 0.0)));
        paid += l.ratio * black(1, x, w, 1, l.put);
        gain -= l.ratio * black_vega(1, x, w, 1) * w * hold / years;
        m.far += std::fabs(std::log(x)) / w / static_cast<double>(s.legs.size());
    }
    double n = 0, square = 0, line = 0, bend = 0;
    for (double z = -5; z < 5.01; z += 0.1) {
        const double w = std::exp(-0.5 * z * z), S = std::exp(sd * z - 0.5 * sd * sd);
        double p = -paid;
        for (std::size_t i = 0; i < K.size(); ++i) p += s.legs[i].ratio * black(S, K[i], rest[i], 1, s.legs[i].put);
        n += w; square += w * p * p; line += w * p * z; bend += w * p * (z * z * z - 3 * z) / std::sqrt(6.0);
    }
    const double risk = std::sqrt(square / n), d = line / n / risk;
    m.dir = m.hedged ? 0.0 : d;
    m.vol = m.hedged ? (gain > 0 ? 1.0 : -1.0) : kNoise * gain / risk;
    m.tail = bend / n / risk / (m.hedged ? std::sqrt(1 - d * d) : 1.0);
    m.days = std::log(hold * 365 / 30.0);
    m.side = (std::fabs(m.vol) > 0.05 ? m.vol : m.dir) > 0 ? 1.0 : -1.0;
    return m;
}

// What today's bid and ask take away, as a part of the yearly Sharpe ratio: half the gap between them and the fee for every option, twice where it has to be closed
// again. A day without fitting options keeps the number of the day before.
Mat costs(const OptGame& g, const OptFund& f) {
    const Vec& close = f.chain->col("close");
    Mat c(g.T, g.M);
#pragma omp parallel for schedule(dynamic, 32)
    for (int t = f.first; t < g.T; ++t) for (int k = 0; k < g.M; ++k) if (has(f.unit(t, k))) {
        const Spec& s = g.menu[u(k)];
        const std::vector<Picked> legs = pick_legs(*f.smile, s, t - f.first);
        if (legs.empty()) continue;
        double sum = 0;
        int near = legs[0].last;
        for (const Picked& l : legs) near = std::min(near, l.last);
        for (const Picked& l : legs) sum += std::fabs(l.ratio) * (0.5 * (l.ask - l.bid) + kFee) * (l.last > near || s.exit > 0 ? 2.0 : 1.0);
        c(t, k) = sum / close[u(t - f.first)] * f.unit(t, k) / 0.10 / g.life[u(k)];
    }
    for (int k = 0; k < g.M; ++k) { double last = 0; for (int t = 0; t < g.T; ++t) { if (has(c(t, k))) last = c(t, k); else c(t, k) = last; } }
    return c;
}

// What a tree may ask about a day, with the sign that theory demands (+1 the more the better, 0 the data decide, kNo not for this sort of tree) and by how much
// theory moves the worth of selling volatility for one unit.
constexpr int kNo = 9, kInputs = 14, kTraits = 6, kAsks = kInputs + kTraits;
struct Input { const char* name; int vol, dir; double slope; };
constexpr std::array<Input, kInputs> kInput = {{{"premium", 1, 1, 0.2}, {"premium_q", 1, kNo, 0.2}, {"term", 1, kNo, 0}, {"vix_term", 1, 0, 0.15}, {"against_vix", 1, kNo, 0}, {"iv_level", 0, 0, 0.2},
    {"iv_rank", 0, 0, 0}, {"wilder", 0, kNo, -0.2}, {"skew", 0, kNo, 0}, {"month", 0, kNo, 0}, {"quarter", 0, 0, 0}, {"trend", 0, 0, 0}, {"fall", 0, 0, 0}, {"vvix", 0, kNo, 0}}};

unsigned char bin(double x) { return static_cast<unsigned char>(clip(std::floor((has(x) ? x : 0.0) * 3.0 + 8.0), 0, kBins - 1)); }      // steps of a third; 0 and "missing" are bin 8

using Asked = std::array<unsigned char, kInputs>;
using Traits = std::array<unsigned char, kTraits>;                     // of a structure, always as seen by the seller

// One line for each fund and every few days: what the deals started then teach, once they are over.
struct Lessons {
    std::vector<int> row, end;                                         // the day; lines x M: the day at whose close the deal was over
    std::vector<Asked> day;
    Row gap, weight;                                                   // lines x M: result beyond theory, a year; of a line: independent years
};

struct Twig { int ask = -1, cut = 0, left = 0, right = 0; double value = 0; };      // ask -1: a leaf
using Tree = std::vector<Twig>;

// The three sorts of trees: the parts of every structure they put a value on, how deep they are, and how hard they are pulled (independent years).
struct Sort { Row part; std::array<int, kAsks> sign{}; int depth = 0; double level = 0, branch = 0; };

struct Grower {
    const Lessons& all;
    const std::vector<Traits>& trait;
    std::size_t M;
    double rate;
    Row r, ok;                                                         // lines x M: what is still unexplained; 1 = this deal is over
    Tree tree = {};

    // The best b in "unexplained = b x part", pulled towards zero by `pull` independent years. The first `in` lines teach.
    double solve(const std::vector<int>& lines, std::size_t in, const Row& part, double pull) const {
        double G = 0, H = 0;
        for (std::size_t c = 0; c < in; ++c) {
            const std::size_t i = u(lines[c]);
            const float *x = &r[i * M], *o = &ok[i * M], *p = part.data();
            float a = 0, b = 0;
#pragma omp simd reduction(+ : a, b)
            for (std::size_t k = 0; k < M; ++k) { a += p[k] * x[k]; b += p[k] * p[k] * o[k]; }
            G += static_cast<double>(all.weight[i]) * a; H += static_cast<double>(all.weight[i]) * b;
        }
        return G / (H + pull);
    }
    void take(const std::vector<int>& lines, const Row& part, double b) {
        for (int i : lines) {
            float* x = &r[u(i) * M];
            const float *o = &ok[u(i) * M], *p = part.data(), z = static_cast<float>(b);
#pragma omp simd
            for (std::size_t k = 0; k < M; ++k) x[k] -= z * p[k] * o[k];
        }
    }

    // Splits these lines and structures (part 0 = not here) where it explains most, and so on. value: what the branch above says; lo, hi: what the signs still allow.
    int grow(const Sort& s, const std::vector<int>& lines, std::size_t in, const Row& part, int depth, double value, double lo, double hi) {
        const std::size_t me = tree.size();
        tree.push_back({});
        struct { double gain = 1e-9, left = 0, right = 0; int ask = -1, cut = 0; } best;
        if (depth > 0) {
            double hist[kAsks][kBins][2] = {}, G = 0, H = 0;
            Row g(M, 0.0f), h(M, 0.0f);
            for (std::size_t c = 0; c < in; ++c) {
                const std::size_t i = u(lines[c]);
                const float *x = &r[i * M], *o = &ok[i * M], *p = part.data(), w = all.weight[i];
                float *pg = g.data(), *ph = h.data(), a = 0, b = 0;
#pragma omp simd reduction(+ : a, b)
                for (std::size_t k = 0; k < M; ++k) { const float y = w * p[k] * x[k], z = w * p[k] * p[k] * o[k]; a += y; b += z; pg[k] += y; ph[k] += z; }
                G += a; H += b;
                for (int v = 0; v < kInputs; ++v) { double* z = hist[v][all.day[i][u(v)]]; z[0] += a; z[1] += b; }
            }
            for (std::size_t k = 0; k < M; ++k) for (int v = 0; v < kTraits; ++v) { double* z = hist[kInputs + v][trait[k][u(v)]]; z[0] += g[k]; z[1] += h[k]; }
            for (int v = 0; v < kAsks; ++v) if (s.sign[u(v)] != kNo) {
                double a = 0, b = 0;
                int last = kBins - 1;                                                       // no cut behind the last bin with a deal: it would divide all from nothing
                while (last > 0 && hist[v][last][1] == 0) --last;
                for (int cut = 0; cut < last; ++cut) {
                    if (hist[v][cut][1] == 0) continue;
                    a += hist[v][cut][0]; b += hist[v][cut][1];
                    const auto pulled = [&](double y, double z) { return clip(value + (y - z * value) / (z + s.branch), lo, hi); };
                    const auto gain = [&](double to, double y, double z) { const double d = to - value; return 2 * d * (y - z * value) - (z + s.branch) * d * d; };
                    const double left = pulled(a, b), right = pulled(G - a, H - b), sum = gain(left, a, b) + gain(right, G - a, H - b);
                    if (sum > best.gain && s.sign[u(v)] * (right - left) >= 0) { best.gain = sum; best.ask = v; best.cut = cut; best.left = left; best.right = right; }
                }
            }
        }
        if (best.ask < 0) { tree[me].value = rate * value; take(lines, part, rate * value); return static_cast<int>(me); }
        const int sign = s.sign[u(best.ask)];
        const double mid = 0.5 * (best.left + best.right), lh = sign > 0 ? mid : hi, ll = sign < 0 ? mid : lo, rh = sign < 0 ? mid : hi, rl = sign > 0 ? mid : lo;
        int a = 0, b = 0;
        if (best.ask < kInputs) {
            std::vector<int> left, right;
            std::size_t il = 0, ir = 0;
            for (std::size_t c = 0; c < lines.size(); ++c) { const bool l = all.day[u(lines[c])][u(best.ask)] <= best.cut; (l ? left : right).push_back(lines[c]); (l ? il : ir) += c < in; }
            a = grow(s, left, il, part, depth - 1, best.left, ll, lh); b = grow(s, right, ir, part, depth - 1, best.right, rl, rh);
        } else {
            Row left = part, right = part;
            for (std::size_t k = 0; k < M; ++k) (trait[k][u(best.ask - kInputs)] <= best.cut ? right : left)[k] = 0;
            a = grow(s, lines, in, left, depth - 1, best.left, ll, lh); b = grow(s, lines, in, right, depth - 1, best.right, rl, rh);
        }
        tree[me] = {best.ask, best.cut, a, b, 0};
        return static_cast<int>(me);
    }
};

double leaf(const Tree& t, const Asked& day, const Traits& kind) {
    int i = 0;
    while (t[u(i)].ask >= 0) { const Twig& w = t[u(i)]; i = (w.ask < kInputs ? day[u(w.ask)] : kind[u(w.ask - kInputs)]) <= w.cut ? w.left : w.right; }
    return t[u(i)].value;
}

using Forest = std::array<std::vector<Tree>, 3>;                       // of every sort: kFolds runs of `rounds` trees

// The fit at the close of row `fit`.
Forest learn(const Lessons& all, const std::array<Sort, 3>& sorts, const std::vector<Traits>& trait, int fit, int rounds) {
    const std::size_t M = trait.size(), n = static_cast<std::size_t>(std::lower_bound(all.row.begin(), all.row.end(), fit) - all.row.begin());
    const double rate = 6.0 / rounds;
    Row start(n * M, 0.0f), ok = start;
    std::vector<int> known;
    for (std::size_t i = 0; i < n; ++i) {
        bool any = false;
        for (std::size_t k = i * M; k < (i + 1) * M; ++k) if (all.end[k] <= fit) { start[k] = all.gap[k]; ok[k] = 1; any = true; }
        if (any) known.push_back(static_cast<int>(i));
    }
    Forest f;
    Vec miss(u(rounds) + 1, 0.0), chance;
    for (int run = 0; run < kFolds; ++run) {
        const auto out = [&](int t) { return std::max(t, 0) / kBlock % kFolds == run; };
        std::vector<int> lines, test;
        for (int i : known) { const int t = all.row[u(i)]; if (out(t)) test.push_back(i); else if (!out(t - kGap) && !out(t + kGap)) lines.push_back(i); }
        const std::size_t in = lines.size();
        lines.insert(lines.end(), test.begin(), test.end());                                // the half-years left out come behind: they teach nothing, but are foretold
        Grower g{all, trait, M, rate, start, ok};
        const auto judge = [&](int m) {
            for (int i : test) {
                const float* x = &g.r[u(i) * M];
                float z = 0;
#pragma omp simd reduction(+ : z)
                for (std::size_t k = 0; k < M; ++k) z += x[k] * x[k];
                miss[u(m)] += static_cast<double>(z) * all.weight[u(i)];
            }
        };
        judge(0);
        for (int m = 1; m <= rounds; ++m) {
            for (std::size_t j = 0; j < sorts.size(); ++j) {
                const Sort& s = sorts[j];
                g.tree.clear();
                g.grow(s, lines, in, s.part, s.depth, g.solve(lines, in, s.part, s.level), -1e9, 1e9);
                f[j].push_back(g.tree);
            }
            judge(m);
        }
    }
    // `miss` is -2 x the logarithm of the likelihood of the half-years left out, for every number of rounds. A round counts as much as it is likely that at least so many are right.
    const double least = *std::min_element(miss.begin(), miss.end());
    double sum = 0, count = 0;
    for (double x : miss) sum += chance.emplace_back(std::exp(-0.5 * (x - least)));
    for (int m = rounds; m >= 1; --m) {
        count += chance[u(m)] / sum;
        for (std::vector<Tree>& s : f) for (int run = 0; run < kFolds; ++run) for (Twig& w : s[u(run * rounds + m - 1)]) w.value *= count / kFolds;
    }
    return f;
}

std::vector<Mat> forest(const OptGame& g, const OptTraderCfg& cfg) {
    const std::size_t M = u(g.M);
    const int stride = cfg.quick ? 8 : 4, rounds = cfg.quick ? 15 : 30;
    // Volatility, direction, kind of structure. When half of the rounds count, a pull of 18 says: theory may well be off by 0.4 a year; 48: by 0.25; 150: by 0.15.
    // The third sort has no level, the other two hold it; its 10 says: one structure may differ from its parts by 0.2, six alike ones by 0.5.
    // That holds for all structures that gain with the fund, too: together they can learn a direction faster than the second sort alone.
    std::array<Sort, 3> sorts;
    sorts[0].depth = 2; sorts[0].level = 18; sorts[0].branch = 48;
    sorts[1].depth = 1; sorts[1].level = 48; sorts[1].branch = 150;
    sorts[2].depth = 2; sorts[2].level = std::numeric_limits<double>::infinity(); sorts[2].branch = 10;
    std::vector<Make> make;
    std::vector<Traits> trait;
    double parts = 0;
    for (const Spec& s : g.menu) {
        const Make& m = make.emplace_back(make_of(s));
        const double part[3] = {m.vol, m.dir, m.side};
        for (std::size_t j = 0; j < 3; ++j) sorts[j].part.push_back(static_cast<float>(part[j]));
        trait.push_back({bin(m.days), bin(m.hedged), bin(5 * m.tail * m.side), bin(m.far), bin(2 * m.dir * m.side), bin(2 * m.vol * m.side)});
        parts += (m.vol * m.vol + m.dir * m.dir) / 2;
    }
    std::array<int, kInputs> col{};
    for (std::size_t v = 0; v < kInput.size(); ++v) {
        const auto it = std::find(g.inputs.begin(), g.inputs.end(), kInput[v].name);
        if (it == g.inputs.end()) throw std::runtime_error(std::string("no input named ") + kInput[v].name);
        col[v] = static_cast<int>(it - g.inputs.begin());
        sorts[0].sign[v] = kInput[v].vol; sorts[1].sign[v] = kInput[v].dir; sorts[2].sign[v] = kNo;
    }
    const int kind[3][kTraits] = {{0, 0, 1, 0, kNo, kNo}, {kNo, kNo, kNo, kNo, kNo, kNo}, {0, 0, 0, 0, 0, 0}};      // days, hedge, falls (dearer than rises, by theory), distance, direction, volatility
    for (std::size_t j = 0; j < 3; ++j) std::copy(kind[j], kind[j] + kTraits, sorts[j].sign.begin() + kInputs);

    std::vector<Mat> out(g.fund.size(), Mat(g.T, g.M)), theory;
    std::vector<std::vector<Asked>> day(g.fund.size(), std::vector<Asked>(u(g.T)));
    for (std::size_t f = 0; f < g.fund.size(); ++f) {
        const OptFund& x = g.fund[f];
        Mat s = costs(g, x);
        for (int t = x.first; t < g.T; ++t) {
            double z = 0;
            for (std::size_t v = 0; v < kInput.size(); ++v) { const double y = x.x(t, col[v]); day[f][u(t)][v] = bin(y); if (has(y)) z += kInput[v].slope * y; }
            for (int k = 0; k < g.M; ++k) { const Make& m = make[u(k)]; s(t, k) = m.vol * (kSell + clip(z, -1.0, 1.0)) + m.dir * kFund + m.tail * kPuts - s(t, k); }
        }
        theory.push_back(std::move(s));
    }

    Lessons all;
    for (int t = 0; t < g.T; t += stride) {
        double alive = 0;
        for (const OptFund& f : g.fund) alive += t >= f.first;
        for (std::size_t f = 0; f < g.fund.size(); ++f) if (t >= g.fund[f].first) {
            all.row.push_back(t);
            all.day.push_back(day[f][u(t)]);
            all.weight.push_back(static_cast<float>(stride / kDaysPerYear / (1 + kAlike * (alive - 1)) / parts));
            for (int k = 0; k < g.M; ++k) {
                const double y = g.fund[f].reward(t, k);
                all.end.push_back(has(y) ? g.end_row(g.fund[f], t, k) : g.T);
                all.gap.push_back(has(y) ? static_cast<float>(y / std::sqrt(g.life[u(k)]) - theory[f](t, k)) : 0.0f);
            }
        }
    }
    const std::vector<Quarter> list = quarters(g, cfg.first);
#pragma omp parallel for schedule(dynamic, 1)
    for (std::size_t i = 0; i < list.size(); ++i) {
        const Forest w = learn(all, sorts, trait, list[i].fit, rounds);
        for (std::size_t f = 0; f < g.fund.size(); ++f) for (int t = std::max(list[i].from, g.fund[f].first); t < list[i].to; ++t) for (std::size_t k = 0; k < M; ++k) {
            double s = theory[f](t, static_cast<int>(k));
            for (std::size_t j = 0; j < 3; ++j) { double z = 0; for (const Tree& b : w[j]) z += leaf(b, day[f][u(t)], trait[k]); s += sorts[j].part[k] * z; }
            out[f](t, static_cast<int>(k)) = s * std::sqrt(g.life[k]);                         // a deal is a part of a year
        }
    }
    return out;
}

}  // namespace

void add_opt_forest(std::vector<OptTrader>& a) {
    a.push_back({"forest", "learner", "small trees correct what theory says about the parts of every structure", forest});
}

}  // namespace cme::opt
