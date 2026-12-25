#include "ai.hpp"

#include <algorithm>
#include <stdexcept>

namespace cme {
namespace {

const std::vector<std::string> kInputs = {
    "ewmac_4", "ewmac_8", "ewmac_16", "ewmac_32", "ewmac_64", "breakout_20", "breakout_80", "breakout_320", "zmom_21", "zmom_252", "trend_t_252", "accel_32",
    "carry_5", "carry_60", "carry_250", "carry_change_60", "carry_change_250", "carry_rel_60",
    "xsmom_21", "xsmom_126", "xsmom_12_1", "own_trend_16", "own_trend_64", "group_trend_16", "group_trend_64", "value_5y", "value_rel_5y",
    "skew_60", "skew_250", "rev_1", "rev_5", "zscore_60", "same_month", "cross_asset"};

}  // namespace

Features make_features(const Ctx& c) {
    const int T = c.p.T, N = c.p.N, R = static_cast<int>(kInputs.size());
    Features f;
    f.T = T; f.N = N; f.names = kInputs;
    for (const char* n : {"vol_now", "vol_rank", "togetherness", "group_vol"}) f.names.push_back(n);
    std::vector<std::string> groups;
    for (int j = 0; j < N; ++j) if (std::find(groups.begin(), groups.end(), c.p.cls[static_cast<std::size_t>(j)]) == groups.end()) groups.push_back(c.p.cls[static_cast<std::size_t>(j)]);
    for (const auto& g : groups) f.names.push_back("is_" + g);
    f.K = static_cast<int>(f.names.size());
    f.x.assign(static_cast<std::size_t>(T) * static_cast<std::size_t>(N) * static_cast<std::size_t>(f.K), std::numeric_limits<float>::quiet_NaN());

    #pragma omp parallel for schedule(dynamic)
    for (int k = 0; k < R; ++k) {
        const Mat& m = shared_forecast(kInputs[static_cast<std::size_t>(k)], c);
        for (int t = 0; t < T; ++t) for (int j = 0; j < N; ++j) f.at(t, j)[k] = static_cast<float>(m(t, j) / kForecastAvg);
    }
    // vol_now: is the last month wilder than the last year? vol_rank: today's volatility among all earlier days (-1 .. 1).
    Mat now(T, N), rank(T, N);
    per_market(c, now, [](const Line& s, Vec& y) {
        Vec q(s.z.size());
        for (std::size_t k = 0; k < q.size(); ++k) q[k] = s.z[k] * s.z[k];
        const Vec a = ema(q, 20), b = ema(q, 250);
        for (std::size_t k = 0; k < q.size(); ++k) if (has(b[k]) && b[k] > 0.0 && a[k] > 0.0) y[k] = clip(std::log(a[k] / b[k]), -2.0, 2.0);
    });
    per_market(c, rank, [](const Line& s, Vec& y) {
        Vec seen;
        for (std::size_t k = 0; k < y.size(); ++k) {
            if (!has(s.sig[k]) || !(std::fabs(s.price[k]) > 0.0)) continue;
            const double v = s.sig[k] / std::fabs(s.price[k]);
            const auto it = std::lower_bound(seen.begin(), seen.end(), v);
            if (seen.size() >= 250) y[k] = 2.0 * static_cast<double>(it - seen.begin()) / static_cast<double>(seen.size()) - 1.0;
            seen.insert(it, v);
        }
    });
    // togetherness: share of the common factor, from the variance of the average move against the average variance.
    double num = 0.0, den = 0.0;
    std::vector<double> gsum(groups.size()), gn(groups.size());
    for (int t = 0; t < T; ++t) {
        double s = 0.0, q = 0.0;
        int n = 0;
        for (int j = 0; j < N; ++j) if (c.d.live(t, j) == 1.0 && has(c.d.z(t, j))) { s += std::fabs(c.d.z(t, j)); q += c.d.z(t, j); ++n; }
        if (n >= 5) { const double m = q / n, a = s / n; num = 0.98 * num + m * m * n; den = 0.98 * den + a * a; }
        std::fill(gsum.begin(), gsum.end(), 0.0); std::fill(gn.begin(), gn.end(), 0.0);
        for (int j = 0; j < N; ++j) if (c.d.live(t, j) == 1.0 && has(now(t, j))) { gsum[static_cast<std::size_t>(c.p.group[static_cast<std::size_t>(j)])] += now(t, j); gn[static_cast<std::size_t>(c.p.group[static_cast<std::size_t>(j)])] += 1.0; }
        for (int j = 0; j < N; ++j) {
            if (c.d.live(t, j) != 1.0) continue;
            const auto g = static_cast<std::size_t>(c.p.group[static_cast<std::size_t>(j)]);
            float* x = f.at(t, j) + R;
            x[0] = static_cast<float>(now(t, j)); x[1] = static_cast<float>(rank(t, j));
            x[2] = den > 0.0 ? static_cast<float>(clip(num / den - 1.5, -2.0, 4.0)) : 0.0f;
            x[3] = gn[g] > 0.0 ? static_cast<float>(gsum[g] / gn[g]) : 0.0f;
            for (std::size_t k = 0; k < groups.size(); ++k) x[4 + k] = c.p.cls[static_cast<std::size_t>(j)] == groups[k] ? 1.0f : 0.0f;
        }
    }
    return f;
}

int Features::column(const std::string& name) const {
    const auto it = std::find(names.begin(), names.end(), name);
    if (it == names.end()) throw std::runtime_error("no such input: " + name);
    return static_cast<int>(it - names.begin());
}

Mat target(const Ctx& c, int h) {
    Mat y(c.p.T, c.p.N);
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < c.p.N; ++j) {
        Vec s(static_cast<std::size_t>(c.p.T) + 1, 0.0);
        for (int t = 0; t < c.p.T; ++t) s[static_cast<std::size_t>(t) + 1] = s[static_cast<std::size_t>(t)] + c.p.chg(t, j);
        for (int t = 0; t + 1 + h < c.p.T; ++t)
            if (c.d.live(t, j) == 1.0 && c.d.teaches(j))       // sum of chg over t+2 .. t+1+h
                y(t, j) = clip((s[static_cast<std::size_t>(t + 2 + h)] - s[static_cast<std::size_t>(t + 2)]) / (c.d.sig(t, j) * std::sqrt(static_cast<double>(h))), -4.0, 4.0);
    }
    return y;
}

std::vector<Fold> yearly_folds(const Ctx& c, int first_year, int every) {
    std::vector<Fold> f;
    for (int t = 1; t < c.p.T; ++t) {
        const int y = c.d.year[static_cast<std::size_t>(t)];
        if (y == c.d.year[static_cast<std::size_t>(t - 1)] || y < first_year || (y - first_year) % every) continue;
        if (!f.empty()) f.back().to = t;
        f.push_back({t - 1, t, c.p.T});
    }
    return f;
}

Mat day_weights(const Ctx& c) {
    Mat w(c.p.T, c.p.N, 0.0), any(c.p.T, c.p.N, 1.0);
    for (int t = 0; t < c.p.T; ++t) risk_shares(c.p, c.d, any, t, w.row(t));
    return w;
}

SimCfg league_rules() {
    SimCfg s;
    s.own = 0.5; s.cost_buffer = true; s.buffer = 0.20;
    return s;
}

const std::vector<Agent>& all_agents() {
    static const std::vector<Agent> list = [] {
        std::vector<Agent> a;
        a.push_back({"human_long", "benchmark", "buy and hold everything at equal risk", [](const Ctx& c, const AgentCfg&) { return shared_forecast("long_only", c); }});
        a.push_back({"human_trend", "benchmark", "plain trend following (combo_trend)", [](const Ctx& c, const AgentCfg&) { return shared_forecast("combo_trend", c); }});
        a.push_back({"human_mix", "benchmark", "equal parts of the seven classic ideas (combo_all)", [](const Ctx& c, const AgentCfg&) { return shared_forecast("combo_all", c); }});
        add_linear_agents(a);
        add_tree_agents(a);
        add_forest_agents(a);
        add_mlp_agents(a);
        add_lstm_agents(a);
        add_rl_agents(a);
        add_network_agents(a);
        add_experts_agents(a);
        add_allocator_agents(a);
        add_genes_agents(a);
        return a;
    }();
    return list;
}

const Agent& agent(const std::string& name) {
    for (const auto& a : all_agents()) if (a.name == name) return a;
    throw std::runtime_error("unknown AI trader: " + name);
}

Mat finished(const Agent& a, const Ctx& c, const AgentCfg& g) {
    Mat f = a.trade(c, g);
    for (std::size_t i = 0; i < f.a.size(); ++i) if (c.d.live.a[i] != 1.0) f.a[i] = kNaN;
    scale_forecast(f, c.d);
    return f;
}

}  // namespace cme
