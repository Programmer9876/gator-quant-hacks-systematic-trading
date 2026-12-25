// ai_trees.cpp -- gradient-boosted decision trees, written from scratch.
//
// Many small "if trend is strong and volatility is low then ..." trees, each correcting the ones before it. Trees can use
// combinations of inputs that a straight line cannot, and they fit noise just as gladly, so everything here is a brake:
// shallow trees, big leaves, a small step, half of the years and a third of the inputs left out of every tree.
#include <algorithm>

#include "ai.hpp"
#include "rng.hpp"

namespace cme {
namespace {

using std::size_t;

struct TreeCfg {
    int    h = 21, step = 5;         // horizon of the target; use every 5th day (neighbouring days say the same thing)
    int    trees = 120, depth = 3, bins = 32;
    double rate = 0.05;              // how much of each tree is added
    double min_leaf = 0.03;          // smallest leaf, share of all training weight
    double ridge = 0.05;             // pulls leaf values to zero, share of all training weight
    double inputs = 0.33, blocks = 0.5;
    int    seeds = 4;
};

struct Node { int k = -1, bin = 0, left = -1, right = -1; bool missing_left = true; double value = 0.0; };
using Tree = std::vector<Node>;

struct Data {                        // training examples of one fold, inputs already sorted into bins
    int n = 0, K = 0;
    std::vector<std::uint8_t> b;     // n x K, 0 = missing, 1 .. bins
    std::vector<float> y, w;
    std::vector<int> block;          // half-year number, the unit that is left out
};

Tree grow(const Data& d, const Vec& r, const std::vector<int>& rows0, const std::vector<int>& cols, const TreeCfg& g) {
    Tree tree(1);
    double all = 0.0;
    for (int i : rows0) all += d.w[static_cast<size_t>(i)];
    const double lam = g.ridge * all, leaf = g.min_leaf * all;
    struct Job { int node, depth; std::vector<int> rows; };
    std::vector<Job> todo;
    todo.push_back({0, 0, rows0});
    const size_t B = static_cast<size_t>(g.bins) + 1;
    Vec hw(B), hr(B);
    while (!todo.empty()) {
        Job q = std::move(todo.back());
        todo.pop_back();
        double sw = 0.0, sr = 0.0;
        for (int i : q.rows) { sw += d.w[static_cast<size_t>(i)]; sr += static_cast<double>(d.w[static_cast<size_t>(i)]) * r[static_cast<size_t>(i)]; }
        tree[static_cast<size_t>(q.node)].value = sr / (sw + lam);
        if (q.depth >= g.depth || sw < 2.0 * leaf) continue;
        const double base = sr * sr / (sw + lam);
        double best = 1e-9;
        Node pick;
        for (int k : cols) {
            std::fill(hw.begin(), hw.end(), 0.0); std::fill(hr.begin(), hr.end(), 0.0);
            for (int i : q.rows) {
                const auto u = static_cast<size_t>(i);
                const size_t v = d.b[u * static_cast<size_t>(d.K) + static_cast<size_t>(k)];
                hw[v] += d.w[u]; hr[v] += static_cast<double>(d.w[u]) * r[u];
            }
            for (const bool miss_left : {true, false}) {
                double lw = miss_left ? hw[0] : 0.0, lr = miss_left ? hr[0] : 0.0;
                for (size_t v = 1; v + 1 < B; ++v) {
                    lw += hw[v]; lr += hr[v];
                    const double rw = sw - lw, rr = sr - lr;
                    if (lw < leaf || rw < leaf) continue;
                    const double gain = lr * lr / (lw + lam) + rr * rr / (rw + lam) - base;
                    if (gain > best) { best = gain; pick.k = k; pick.bin = static_cast<int>(v); pick.missing_left = miss_left; }
                }
                if (hw[0] == 0.0) break;            // nothing is missing: the second pass would be the same
            }
        }
        if (pick.k < 0) continue;
        Job a{static_cast<int>(tree.size()), q.depth + 1, {}}, b{static_cast<int>(tree.size()) + 1, q.depth + 1, {}};
        for (int i : q.rows) {
            const int v = d.b[static_cast<size_t>(i) * static_cast<size_t>(d.K) + static_cast<size_t>(pick.k)];
            ((v == 0 ? pick.missing_left : v <= pick.bin) ? a.rows : b.rows).push_back(i);
        }
        pick.left = a.node; pick.right = b.node; pick.value = tree[static_cast<size_t>(q.node)].value;
        tree[static_cast<size_t>(q.node)] = pick;
        tree.emplace_back(); tree.emplace_back();
        todo.push_back(std::move(a)); todo.push_back(std::move(b));
    }
    return tree;
}

double run(const Tree& t, const std::uint8_t* b) {
    int i = 0;
    while (t[static_cast<size_t>(i)].k >= 0) {
        const Node& q = t[static_cast<size_t>(i)];
        const int v = b[q.k];
        i = (v == 0 ? q.missing_left : v <= q.bin) ? q.left : q.right;
    }
    return t[static_cast<size_t>(i)].value;
}

Mat boosted_trees(const Ctx& c, const AgentCfg& cfg, const TreeCfg& g) {
    const Features f = make_features(c);
    const Mat y = target(c, g.h), w = day_weights(c);
    const std::vector<Fold> folds = yearly_folds(c, cfg.first_year, cfg.every);
    const int seeds = cfg.quick ? 1 : g.seeds, F = static_cast<int>(folds.size());
    std::vector<Mat> part(static_cast<size_t>(F * seeds));
    #pragma omp parallel for schedule(dynamic)
    for (int job = 0; job < F * seeds; ++job) {
        const Fold& s = folds[static_cast<size_t>(F - 1 - job / seeds)];              // longest first: better use of the cores
        Rng rng(cfg.seed, static_cast<std::uint64_t>(s.fit) * 100 + static_cast<std::uint64_t>(job % seeds));
        Data d;
        d.K = f.K;
        std::vector<std::pair<int, int>> who;
        for (int t = 0; t + 1 + g.h <= s.fit; t += g.step)
            for (int j = 0; j < c.p.N; ++j) if (has(y(t, j)) && w(t, j) > 0.0) who.push_back({t, j});
        Mat& o = part[static_cast<size_t>(job)];
        o = Mat(s.to - s.from, c.p.N);
        if (who.empty()) continue;                               // no opinion; a forecast of zero would count in the usual size
        d.n = static_cast<int>(who.size());
        const size_t K = static_cast<size_t>(f.K);
        // Bin edges: equal counts, from this fold's training days only.
        std::vector<std::vector<float>> edge(K);
        for (size_t k = 0; k < K; ++k) {
            std::vector<float> v;
            for (const auto& [t, j] : who) { const float x = f.at(t, j)[k]; if (std::isfinite(x)) v.push_back(x); }
            std::sort(v.begin(), v.end());
            for (int q = 1; q < g.bins && !v.empty(); ++q) {
                const float e = v[v.size() * static_cast<size_t>(q) / static_cast<size_t>(g.bins)];
                if (edge[k].empty() || e > edge[k].back()) edge[k].push_back(e);
            }
        }
        auto bin = [&](const float* x, std::uint8_t* b) {
            for (size_t k = 0; k < K; ++k)
                b[k] = std::isfinite(x[k]) ? static_cast<std::uint8_t>(1 + (std::upper_bound(edge[k].begin(), edge[k].end(), x[k]) - edge[k].begin())) : 0;
        };
        d.b.resize(who.size() * K); d.y.resize(who.size()); d.w.resize(who.size()); d.block.resize(who.size());
        int blocks = 0;
        for (size_t i = 0; i < who.size(); ++i) {
            const auto [t, j] = who[i];
            bin(f.at(t, j), d.b.data() + i * K);
            d.y[i] = static_cast<float>(y(t, j)); d.w[i] = static_cast<float>(w(t, j)); d.block[i] = t / 126;
            blocks = std::max(blocks, d.block[i] + 1);
        }
        Vec fit(who.size(), 0.0), res(who.size());
        std::vector<Tree> model;
        std::vector<int> cols(K), order(static_cast<size_t>(blocks));
        for (size_t k = 0; k < K; ++k) cols[k] = static_cast<int>(k);
        for (int m = 0; m < g.trees; ++m) {
            for (size_t b = 0; b < order.size(); ++b) order[b] = static_cast<int>(b);
            rng.shuffle(order); rng.shuffle(cols);
            std::vector<char> in(order.size(), 0);
            for (size_t b = 0; b < order.size(); ++b) in[static_cast<size_t>(order[b])] = static_cast<double>(b) < g.blocks * static_cast<double>(order.size());
            std::vector<int> rows;
            for (size_t i = 0; i < who.size(); ++i) { res[i] = d.y[i] - fit[i]; if (in[static_cast<size_t>(d.block[i])]) rows.push_back(static_cast<int>(i)); }
            if (rows.empty()) continue;
            const std::vector<int> use(cols.begin(), cols.begin() + std::max<long>(1, static_cast<long>(g.inputs * f.K)));
            model.push_back(grow(d, res, rows, use, g));
            for (size_t i = 0; i < who.size(); ++i) fit[i] += g.rate * run(model.back(), d.b.data() + i * K);
        }
        std::vector<std::uint8_t> b(K);
        for (int t = s.from; t < s.to; ++t)
            for (int j = 0; j < c.p.N; ++j) {
                if (c.d.live(t, j) != 1.0) continue;
                bin(f.at(t, j), b.data());
                double v = 0.0;
                for (const Tree& q : model) v += run(q, b.data());
                o(t - s.from, j) = v;
            }
    }
    Mat out(c.p.T, c.p.N);
    for (int job = 0; job < F * seeds; ++job) {
        const Fold& s = folds[static_cast<size_t>(F - 1 - job / seeds)];
        for (int t = s.from; t < s.to; ++t) for (int j = 0; j < c.p.N; ++j) {
            const double v = part[static_cast<size_t>(job)](t - s.from, j);
            if (has(v)) out(t, j) = (has(out(t, j)) ? out(t, j) : 0.0) + v;
        }
    }
    return out;
}

}  // namespace

void add_tree_agents(std::vector<Agent>& a) {
    a.push_back({"trees", "boosting", "gradient-boosted trees (120 x depth 3, four seeds), 21-day target", [](const Ctx& c, const AgentCfg& g) { return boosted_trees(c, g, TreeCfg{}); }});
}

}  // namespace cme
