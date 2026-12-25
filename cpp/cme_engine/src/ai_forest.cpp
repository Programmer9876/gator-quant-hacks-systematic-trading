// ai_forest.cpp -- boosted trees that start from the classic mix and learn only the correction.
//
// Plain words: the classic mix gives seven textbook ideas the same weight, always. This trader starts from it and asks the
// past one question: when should we be bolder than the mix? The answer is a sum of many tiny rules such as "the one-year
// trend is up and the market is calm: buy a little more". The edge is tiny and the noise is huge, so most of this file is
// brakes:
//   start    the sum starts at the classic mix, not at zero: without evidence this trader IS the classic mix.
//   mirror   every example is also shown in the mirror (all signals and the outcome change sign). So the trees cannot learn
//            "bonds always rise", which was true for thirty years and cannot go on for ever; buying and selling are equal.
//   signs    a stronger classic signal may only raise the forecast. The data decide how much, never which way.
//   pairs    trees have two levels, so at most two inputs work together, and the first one is always a signal. One level
//            is not enough: it cannot say "trust a signal more when the market is calm", the most stable rule that is found.
//   shrink   a leaf is believed only as far as its number of independent examples allows.
//   average  many forests, each with other days, other half-years and other inputs, and three horizons at once.
#include <algorithm>
#include <array>

#include "ai.hpp"
#include "rng.hpp"

namespace cme {
namespace {

using std::size_t;

// Settings follow from the reasons given here. On design data they sit on a plateau: half or twice the trees, or horizons
// half or nearly twice as long, change the yearly Sharpe by 0.01 at most.
struct ForestCfg {
    // Outcome: average daily move over the next 10, 21 and 42 days. Classic signals pay over weeks to months; a shorter
    // horizon would teach the trees fast trading, which mostly feeds the broker.
    std::array<int, 3> horizons = {10, 21, 42};
    int step = 5;            // a forest looks at every 5th day (neighbouring days say the same); each seed takes other days
    double bets = 10.0;      // the 20 to 40 markets of one day are worth about ten independent examples, so days count equally
    double overlap = 21.0;   // and only days a month apart are independent of each other
    // Expected outcome per unit of the classic mix. A mix with a yearly Sharpe of 1.2 made of about 12 x 12 independent bets
    // has a correlation of 1.2 / sqrt(144) = 0.10 with the outcome; divided by its spread of 1.2 that is 0.08.
    // (It was 0.045 at first and was raised after a test run had shown a slope of 0.09: this number has seen the design data.
    // 0.04 to 0.16 give a yearly Sharpe of 1.34 to 1.39. Learning it from the past as well made no difference.)
    double start = 0.08;
    double shrink = 1500.0;  // a leaf with this many independent examples is believed by half (all of 1980-2012 is worth 4000)
    double min_leaf = 0.03;  // smallest leaf, share of all examples
    int trees = 150;         // 150 steps of size 0.05: enough to learn a correction, too few to memorise the past
    double rate = 0.05;
    double inputs = 0.4;     // share of the inputs offered to one tree, so that the strongest signal is not used every time
    double blocks = 0.5;     // share of the half-years shown to one tree
    int seeds = 10;          // number of forests that are averaged: other random numbers then change the Sharpe by 0.01 at most
};

// Every input is sorted into 17 steps from "very negative" to "very positive"; the middle step holds zero and missing values.
// The edges are fixed (signals have average size 1 by construction), so nothing is learned from the data here, and step b
// seen in the mirror is simply step 16 - b.
constexpr int kSteps = 17;
std::uint8_t step_of(double x) {
    static constexpr std::array<double, kSteps - 1> edge = {-1.9, -1.6, -1.3, -1.0, -0.75, -0.5, -0.3, -0.1, 0.1, 0.3, 0.5, 0.75, 1.0, 1.3, 1.6, 1.9};
    if (!has(x)) return kSteps / 2;
    return static_cast<std::uint8_t>(std::lower_bound(edge.begin(), edge.end(), x) - edge.begin());
}
std::uint8_t mirrored(std::uint8_t b) { return static_cast<std::uint8_t>(kSteps - 1 - b); }

struct Table {                                      // one row per market and day on which it may be held, in order of time
    std::vector<int> first, market;                 // the rows of day t are first[t] .. first[t+1]-1
    std::vector<std::vector<std::uint8_t>> x;       // x[input][row]
    size_t signals = 0;                             // the first inputs are signals; the others describe the state of the market
    Vec start, y;                                   // the classic mix, where the boosting starts; the outcome (NaN = not over yet)
};

Table make_table(const Ctx& c, const ForestCfg& g) {
    const Features f = make_features(c);
    const Mat mix = forecast(rule("combo_all"), c);
    Mat y(c.p.T, c.p.N, 0.0);
    for (int h : g.horizons) {                      // sqrt(21 / h) puts all horizons in the units of a 21-day move
        const Mat m = target(c, h);
        for (size_t i = 0; i < y.a.size(); ++i) y.a[i] += m.a[i] * std::sqrt(21.0 / h) / static_cast<double>(g.horizons.size());
    }
    // States: volatility now against last year, volatility against the market's own history, and volatility of the group.
    // Centre and width spread them over the same 17 steps: their average and spread in 1980-1989, known before the first
    // forecast (later years would be a small look into the future). Then one flag per risk group.
    const auto column = [&](const char* n) { return static_cast<size_t>(f.column(n)); };
    const std::array<size_t, 3> state = {column("vol_now"), column("vol_rank"), column("group_vol")};
    static constexpr std::array<double, 3> centre = {-0.11, -0.16, -0.11}, width = {0.40, 0.61, 0.33};
    Table d;
    d.signals = state[0];                           // the classic signals are the columns before the first state
    d.x.resize(d.signals + state.size() + static_cast<size_t>(c.p.groups));
    for (int t = 0; t < c.p.T; ++t) {
        d.first.push_back(static_cast<int>(d.market.size()));
        for (int j = 0; j < c.p.N; ++j) {
            if (c.d.live(t, j) != 1.0) continue;
            const float* v = f.at(t, j);
            size_t k = 0;
            for (; k < d.signals; ++k) d.x[k].push_back(step_of(static_cast<double>(v[k])));
            for (size_t s = 0; s < state.size(); ++s) d.x[k++].push_back(step_of((static_cast<double>(v[state[s]]) - centre[s]) / width[s]));
            for (int group = 0; group < c.p.groups; ++group) d.x[k++].push_back(step_of(c.p.group[static_cast<size_t>(j)] == group ? 1.0 : 0.0));
            d.market.push_back(j);
            d.start.push_back(has(mix(t, j)) ? g.start * mix(t, j) / kForecastAvg : 0.0);
            d.y.push_back(y(t, j));
        }
    }
    d.first.push_back(static_cast<int>(d.market.size()));
    return d;
}

struct Split { size_t k = 0; int cut = kSteps; };                            // step <= cut goes left; the default sends all left
struct Tree { std::array<Split, 3> split; std::array<double, 4> value{}; };  // the root and its two children; four leaves

double run(const Tree& t, const Table& d, size_t row, bool mirror) {
    const auto right = [&](const Split& s) {
        const std::uint8_t b = d.x[s.k][row];
        return static_cast<size_t>((mirror && s.k < d.signals ? mirrored(b) : b) > s.cut);
    };
    const size_t a = right(t.split[0]);
    return t.value[2 * a + right(t.split[1 + a])];
}
// What one tree adds to the forecast: half the difference between the row and its mirror image, so f(-x) = -f(x) exactly.
double vote(const Tree& t, const Table& d, size_t row) { return 0.5 * (run(t, d, row, false) - run(t, d, row, true)); }

// One forest: learns from the days offset, offset + step, ... whose longest outcome is over at the close of row `fit`.
std::vector<Tree> learn(const Table& d, int offset, int fit, const ForestCfg& g, Rng& rng) {
    std::vector<Tree> forest;
    std::vector<size_t> src, begin;                 // src: rows of the table; begin[b]: first example of half-year b
    Vec weight;                                     // in independent examples
    const int longest = *std::max_element(g.horizons.begin(), g.horizons.end());
    for (int t = offset; t + 1 + longest <= fit; t += g.step) {
        while (begin.size() <= static_cast<size_t>(t / 126)) begin.push_back(src.size());
        const int a = d.first[static_cast<size_t>(t)], b = d.first[static_cast<size_t>(t) + 1];
        const double w = g.step / g.overlap * g.bets / std::max(g.bets, static_cast<double>(b - a));
        for (int q = a; q < b; ++q) if (has(d.y[static_cast<size_t>(q)])) { src.push_back(static_cast<size_t>(q)); weight.push_back(w); }
    }
    begin.push_back(src.size());
    const size_t n = src.size(), K = d.x.size();
    if (n == 0) return forest;
    // Examples n .. 2n-1 are the examples 0 .. n-1 seen in the mirror. States have no direction and stay as they are.
    std::vector<std::vector<std::uint8_t>> x(K, std::vector<std::uint8_t>(2 * n));
    for (size_t k = 0; k < K; ++k)
        for (size_t i = 0; i < n; ++i) {
            const std::uint8_t b = d.x[k][src[i]];
            x[k][i] = b;
            x[k][n + i] = k < d.signals ? mirrored(b) : b;
        }
    Vec now(n), rest(2 * n);                        // forecast so far; weight x (outcome - forecast so far)
    double total = 0.0;
    for (size_t i = 0; i < n; ++i) { now[i] = d.start[src[i]]; total += 2.0 * weight[i]; }    // 2 = the mirror counts everything twice
    for (size_t i = 0; i < n; ++i) weight.push_back(weight[i]);
    const double lam = 2.0 * g.blocks * g.shrink, least = g.blocks * g.min_leaf * total;
    std::vector<size_t> cols(K), half(begin.size() - 1);
    const auto share = [](double s, size_t of) { return std::max<size_t>(1, static_cast<size_t>(s * static_cast<double>(of) + 0.5)); };
    const size_t offered = share(g.inputs, K), shown = share(g.blocks, half.size());
    std::vector<std::uint8_t> node(2 * n);
    struct Sum { double r = 0.0, w = 0.0; };
    struct Best { double gain = 1e-12, left = 0.0, right = 0.0; Split s; };
    for (int m = 0; m < g.trees; ++m) {
        for (size_t k = 0; k < K; ++k) cols[k] = k;
        for (size_t b = 0; b < half.size(); ++b) half[b] = b;
        rng.shuffle(cols); rng.shuffle(half);
        for (size_t i = 0; i < n; ++i) { rest[i] = weight[i] * (d.y[src[i]] - now[i]); rest[n + i] = -rest[i]; }
        std::fill(node.begin(), node.end(), std::uint8_t{0});
        Tree tree;
        std::array<double, 2> lo = {-1e9, -1e9}, hi = {1e9, 1e9};            // the sign rule limits the leaves below a node
        for (size_t level = 0; level < 2; ++level) {
            std::array<Best, 2> best;
            for (size_t c = 0; c < offered; ++c) {
                const bool signal = cols[c] < d.signals;
                if (level == 0 && !signal) continue;                          // a state alone says nothing about up or down
                std::array<std::array<Sum, kSteps>, 2> sum{};
                const std::uint8_t* v = x[cols[c]].data();
                for (size_t b = 0; b < shown; ++b)
                    for (const size_t side : {size_t{0}, n})
                        for (size_t i = side + begin[half[b]]; i < side + begin[half[b] + 1]; ++i) {
                            Sum& s = sum[node[i]][v[i]];
                            s.r += rest[i]; s.w += weight[i];
                        }
                for (size_t q = 0; q <= level; ++q) {
                    Sum all, l;
                    for (const Sum& s : sum[q]) { all.r += s.r; all.w += s.w; }
                    const auto value = [&](double r, double w) { return clip(r / (w + lam), lo[q], hi[q]); };        // shrunk to zero
                    const auto score = [&](double r, double w, double u) { return 2.0 * r * u - (w + lam) * u * u; };  // fall of the squared error
                    const double before = score(all.r, all.w, value(all.r, all.w));
                    for (int cut = 0; cut + 1 < kSteps; ++cut) {
                        l.r += sum[q][static_cast<size_t>(cut)].r; l.w += sum[q][static_cast<size_t>(cut)].w;
                        if (l.w < least || all.w - l.w < least) continue;
                        const double a = value(l.r, l.w), b = value(all.r - l.r, all.w - l.w);
                        if (signal && a > b) continue;                        // sign rule: more signal, never less forecast
                        const double gain = score(l.r, l.w, a) + score(all.r - l.r, all.w - l.w, b) - before;
                        if (gain > best[q].gain) best[q] = {gain, a, b, {cols[c], cut}};
                    }
                }
            }
            if (level == 0) {
                if (best[0].s.cut == kSteps) break;                           // nothing to learn from these inputs
                tree.split[0] = best[0].s;
                tree.value = {best[0].left, best[0].left, best[0].right, best[0].right};
                hi[0] = lo[1] = 0.5 * (best[0].left + best[0].right);         // keeps the sign rule true after the second split
            } else {
                for (size_t q = 0; q < 2; ++q) {
                    if (best[q].s.cut == kSteps) continue;                    // this half stays one leaf
                    tree.split[1 + q] = best[q].s;
                    tree.value[2 * q] = best[q].left; tree.value[2 * q + 1] = best[q].right;
                }
            }
            for (size_t i = 0; i < 2 * n; ++i) {
                const Split& s = tree.split[level + node[i]];
                node[i] = static_cast<std::uint8_t>(2 * node[i] + (x[s.k][i] > s.cut));
            }
        }
        if (tree.split[0].cut == kSteps) continue;
        for (size_t i = 0; i < n; ++i) now[i] += g.rate * 0.5 * (tree.value[node[i]] - tree.value[node[n + i]]);
        forest.push_back(tree);
    }
    return forest;
}

Mat trade(const Ctx& c, const AgentCfg& cfg, ForestCfg g) {
    if (cfg.quick) { g.seeds = 2; g.trees = 40; }
    const Table d = make_table(c, g);
    const std::vector<Fold> folds = yearly_folds(c, cfg.first_year, cfg.every);
    const auto row = [&](int t) { return static_cast<size_t>(d.first[static_cast<size_t>(t)]); };
    const int F = static_cast<int>(folds.size()), jobs = F * g.seeds;
    std::vector<Vec> part(static_cast<size_t>(jobs));                         // one slot per job, added up in a fixed order below
    #pragma omp parallel for schedule(dynamic)
    for (int job = 0; job < jobs; ++job) {
        const Fold& s = folds[static_cast<size_t>(F - 1 - job / g.seeds)];    // longest first: better use of the cores
        const int seed = job % g.seeds;
        Rng rng(cfg.seed, static_cast<std::uint64_t>(s.fit) * 100 + static_cast<std::uint64_t>(seed));
        Vec& o = part[static_cast<size_t>(job)];
        o.assign(row(s.to) - row(s.from), 0.0);
        for (const Tree& t : learn(d, seed % g.step, s.fit, g, rng))
            for (size_t i = 0; i < o.size(); ++i) o[i] += g.rate * vote(t, d, row(s.from) + i);
    }
    Mat out(c.p.T, c.p.N);
    for (int f = 0; f < F; ++f) {
        const Fold& s = folds[static_cast<size_t>(f)];
        for (int t = s.from; t < s.to; ++t)
            for (size_t q = row(t); q < row(t + 1); ++q) {
                double v = 0.0;
                for (int seed = 0; seed < g.seeds; ++seed) v += part[static_cast<size_t>((F - 1 - f) * g.seeds + seed)][q - row(s.from)];
                if (d.start[q] == 0.0f && v == 0.0) continue;        // neither the mix nor a tree has an opinion: zero would count in the usual size
                out(t, d.market[q]) = d.start[q] + v / g.seeds;
            }
    }
    return out;
}

}  // namespace

void add_forest_agents(std::vector<Agent>& a) {
    a.push_back({"forest", "boosting", "classic mix plus boosted pairs of signals: mirrored examples, sign rule, strong shrinkage (150 trees, ten seeds)",
                 [](const Ctx& c, const AgentCfg& g) { return trade(c, g, ForestCfg{}); }});
}

}  // namespace cme
