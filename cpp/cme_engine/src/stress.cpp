// stress.cpp -- tries to break finished traders: higher costs, later trades, small accounts, missing markets, other years,
// and the question that matters most: could the best of so many attempts look this good by luck?
#include <algorithm>
#include <functional>

#include "ai.hpp"
#include "commands.hpp"

namespace cme {
namespace {

struct Case { std::string name; std::function<void(SimCfg&)> change; };

const std::vector<Case>& cases() {
    static const std::vector<Case> c = {
        {"normal", [](SimCfg&) {}},
        {"no cost", [](SimCfg& s) { s.cost_mult = 0.0; }},
        {"cost x2", [](SimCfg& s) { s.cost_mult = 2.0; }},
        {"cost x3", [](SimCfg& s) { s.cost_mult = 3.0; }},
        {"2 rolls", [](SimCfg& s) { s.roll_spreads = 2.0; }},
        {"lag 2", [](SimCfg& s) { s.lag = 2; }},
        {"lag 3", [](SimCfg& s) { s.lag = 3; }},
        {"lag 5", [](SimCfg& s) { s.lag = 5; }},
        {"lag 10", [](SimCfg& s) { s.lag = 10; }},
        {"10M", [](SimCfg& s) { s.whole_contracts = true; }},
        {"2M", [](SimCfg& s) { s.whole_contracts = true; s.capital = 2e6; }},
        {"1M", [](SimCfg& s) { s.whole_contracts = true; s.capital = 1e6; }},
        {"0.5M", [](SimCfg& s) { s.whole_contracts = true; s.capital = 5e5; }},
    };
    return c;
}

}  // namespace

int cmd_stress(Args& a) {
    const Panel p = Panel::load(a.str("panel", "data/cme/panel_dev"));
    const std::string in = a.str("forecasts", ""), out = a.str("out", "");
    const auto who = split(a.str("agents", ""));
    // Trading starts at --from, results are counted from --eval on (default: the same day).
    const int from = a.integer("from", 19900101), eval = a.integer("eval", from), reps = a.integer("reps", 5000), step = a.integer("years", 4);
    const double trials = a.num("trials", 1.0), sd = a.num("trial-sd", 0.3);
    a.done();
    if (who.empty()) throw std::runtime_error("stress needs --agents and --forecasts");
    const Derived d = derive(p);
    const int start = p.row_from(from), f0 = p.row_from(eval), n = p.T - f0;
    if (f0 < start || n < 2) throw std::runtime_error("--eval must lie between --from and the end of the data");
    std::vector<Mat> f;
    for (const auto& w : who) {
        f.push_back(read_mat(in + "_" + w + ".forecast"));
        if (f.back().T < p.T || f.back().N != p.N) throw std::runtime_error("forecast file of " + w + " has the wrong shape");
        f.back().a.resize(static_cast<std::size_t>(p.T) * static_cast<std::size_t>(p.N)); f.back().T = p.T;
    }
    std::vector<std::string> groups;
    for (const auto& g : p.cls) if (std::find(groups.begin(), groups.end(), g) == groups.end()) groups.push_back(g);

    // Every trader x every case, then every trader without one of the groups.
    const std::size_t C = cases().size(), G = groups.size(), K = f.size();
    std::vector<Vec> net(K * (C + G));
    Mat share(static_cast<int>(K), static_cast<int>(G), 0.0);             // profit by group, share of capital per year
    #pragma omp parallel for schedule(dynamic)
    for (std::size_t i = 0; i < net.size(); ++i) {
        const std::size_t k = i / (C + G), q = i % (C + G);
        SimCfg s = league_rules();
        if (q < C) {
            cases()[q].change(s);
            const SimResult r = simulate(p, d, f[k], s, start, p.T);
            net[i] = r.net;
            if (q == 0)
                for (int t = f0; t < p.T; ++t) for (int j = 0; j < p.N; ++j)
                    share(static_cast<int>(k), p.group[static_cast<std::size_t>(j)]) += r.pnl(t, j) * kDaysPerYear / n;
        } else {
            Mat g = f[k];
            for (int t = 0; t < p.T; ++t) for (int j = 0; j < p.N; ++j) if (p.cls[static_cast<std::size_t>(j)] == groups[q - C]) g(t, j) = kNaN;
            net[i] = simulate(p, d, g, s, start, p.T).net;
        }
    }
    auto sr = [&](std::size_t k, std::size_t q) { return sharpe(net[k * (C + G) + q].data() + f0, n); };
    std::ofstream csv;
    if (!out.empty()) { csv = open_out(out + "_stress.csv"); csv << "trader,test,value\n"; }
    auto put = [&](std::size_t k, const std::string& test, double v) { if (csv.is_open()) csv << who[k] << ',' << test << ',' << v << '\n'; };

    std::printf("net Sharpe under stress (2 rolls = a roll pays two half-spreads; lag = days between signal and trade; 10M .. 0.5M = whole contracts)\n%-15s", "trader");
    for (const auto& c : cases()) std::printf(" %7s", c.name.c_str());
    std::printf("\n");
    for (std::size_t k = 0; k < K; ++k) {
        std::printf("%-15s", who[k].c_str());
        for (std::size_t q = 0; q < C; ++q) { std::printf(" %7.2f", sr(k, q)); put(k, cases()[q].name, sr(k, q)); }
        std::printf("\n");
    }
    std::printf("\nnet Sharpe without one group, and (in brackets) what that group earns in %% of capital per year\n%-15s", "trader");
    for (const auto& g : groups) std::printf(" %14s", g.c_str());
    std::printf("\n");
    for (std::size_t k = 0; k < K; ++k) {
        std::printf("%-15s", who[k].c_str());
        for (std::size_t q = 0; q < G; ++q) {
            std::printf("   %5.2f (%4.1f)", sr(k, C + q), 100 * share(static_cast<int>(k), static_cast<int>(q)));
            put(k, "without " + groups[q], sr(k, C + q)); put(k, "profit " + groups[q], share(static_cast<int>(k), static_cast<int>(q)));
        }
        std::printf("\n");
    }
    std::vector<int> edge{f0};
    for (int t = f0 + 1; t < p.T; ++t) {
        const int y = d.year[static_cast<std::size_t>(t)];
        if (y != d.year[static_cast<std::size_t>(t - 1)] && (y - d.year[static_cast<std::size_t>(f0)]) % step == 0) edge.push_back(t);
    }
    edge.push_back(p.T);
    std::printf("\nnet Sharpe by period\n%-15s", "trader");
    for (std::size_t e = 0; e + 1 < edge.size(); ++e) std::printf("   from %d", d.year[static_cast<std::size_t>(edge[e])]);
    std::printf("\n");
    for (std::size_t k = 0; k < K; ++k) {
        std::printf("%-15s", who[k].c_str());
        for (std::size_t e = 0; e + 1 < edge.size(); ++e) {
            const double v = sharpe(net[k * (C + G)].data() + edge[e], edge[e + 1] - edge[e]);
            std::printf(" %11.2f", v); put(k, "from " + std::to_string(d.year[static_cast<std::size_t>(edge[e])]), v);
        }
        std::printf("\n");
    }
    const double luck = trials > 1.0 ? lucky_sharpe(sd, trials) : 0.0;
    std::printf("\nluck: %.0f attempts whose Sharpes spread by %.2f would show a best Sharpe of %.2f without any edge\n", trials, sd, luck);
    std::printf("%-15s %6s %6s %16s %9s %22s %7s %6s %6s %8s\n", "trader", "Sharpe", "t", "95% range", "p(zero)", "p(better than luck)", "maxDD", "skew", "kurt", "months+");
    Mat x(n, static_cast<int>(K));
    for (std::size_t k = 0; k < K; ++k) {
        const double* r = net[k * (C + G)].data() + f0;
        for (int t = 0; t < n; ++t) x(t, static_cast<int>(k)) = r[t];
        const Perf q = perf(r, n);
        const Boot b = boot_sharpe(r, n, reps, 20.0, 5);
        const double better = prob_sharpe(q, luck);
        std::printf("%-15s %6.2f %6.1f   %5.2f .. %5.2f %9.4f %22.4f %6.0f%% %6.2f %6.1f %7.0f%%\n", who[k].c_str(), q.sharpe, q.t_stat, b.lo, b.hi, b.p_zero, better, 100 * q.max_dd, q.skew, q.kurt, 100 * q.good_months);
        put(k, "sharpe", q.sharpe); put(k, "t", q.t_stat); put(k, "lo", b.lo); put(k, "hi", b.hi); put(k, "p_zero", b.p_zero); put(k, "p_better_than_luck", better); put(k, "max_dd", q.max_dd); put(k, "skew", q.skew);
    }
    if (K >= 2) {
        const Pbo b = pbo_cscv(x, 16);
        std::printf("best of these %zu: SPA p = %.4f; chance that the pick is overfitted (PBO) = %.2f over %d splits\n", K, spa_pvalue(x, reps, 20.0, 6), b.pbo, b.splits);
    }
    if (csv.is_open()) finish(csv, out + "_stress.csv");
    return 0;
}

}  // namespace cme
