// league.cpp -- all AI traders trade the same markets with the same rules and costs; who is best?
#include <chrono>
#include <cstring>

#include "ai.hpp"
#include "commands.hpp"
#include "nn.hpp"

namespace cme {
namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Sharpe of the average information in the signal itself: mean over days of the correlation between forecast and target.
double hit_strength(const Ctx& c, const Mat& f, const Mat& y, int from, int to) {
    double s = 0.0;
    int n = 0;
    for (int t = from; t < to; ++t) {
        double fy = 0.0, ff = 0.0, yy = 0.0;
        for (int j = 0; j < c.p.N; ++j) if (has(f(t, j)) && has(y(t, j))) { fy += f(t, j) * y(t, j); ff += f(t, j) * f(t, j); yy += y(t, j) * y(t, j); }
        if (ff > 0.0 && yy > 0.0) { s += fy / std::sqrt(ff * yy); ++n; }
    }
    return n ? s / n : kNaN;
}

}  // namespace

int cmd_league(Args& a) {
    const Panel p = Panel::load(a.str("panel", "data/cme/panel_dev"));
    const std::string which = a.str("agents", "all"), out = a.str("out", "");
    const int from = a.day("from", 19900101), split_at = a.day("split", 20130101), cut = a.day("canary", 0);
    AgentCfg g;
    g.seed = static_cast<std::uint64_t>(a.integer("seed", 1));
    g.first_year = a.year("first-year", from / 10000);
    g.every = a.integer("every", 1);
    g.quick = a.flag("quick");
    SimCfg s = league_rules();
    s.cost_mult = a.num("cost", s.cost_mult);
    s.lag = a.integer("lag", s.lag);
    const std::string teach = a.str("teach", "");       // learn from these markets only, trade all
    a.done();
    check_settings(s);
    if (g.every < 1) throw std::runtime_error("--every must be at least 1");
    std::vector<const Agent*> list;
    if (which == "all") for (const auto& x : all_agents()) list.push_back(&x);
    else for (const auto& n : some_names("--agents", which)) list.push_back(&agent(n));

    Derived d = derive(p);
    if (!teach.empty()) {
        d.learn.assign(static_cast<std::size_t>(p.N), 0);
        for (const auto& m : split(teach)) {
            if (p.find(m) < 0) throw std::runtime_error("--teach: no such market: " + m);
            d.learn[static_cast<std::size_t>(p.find(m))] = 1;
        }
    }
    const Ctx c{p, d};
    const Mat y = target(c, 21);
    const int f0 = p.row_from(from), f1 = std::max(f0, std::min(p.row_from(split_at), p.T));
    const std::string training = "seed " + std::to_string(g.seed) + ", every " + std::to_string(g.every) + ", from " + std::to_string(g.first_year) + (g.quick ? ", quick" : "") + (teach.empty() ? "" : ", taught by " + teach);
    // The forecasts up to that day are compared, and the days after it must differ: both need days with a forecast.
    if (cut && (p.row_from(cut) < f0 || p.row_from(cut) > p.T - 2)) throw std::runtime_error("--canary must be a day after --from and before the last day of the panel");
    int bad = 0;
    Panel p2;
    Derived d2;
    if (cut) { p2 = p.scrambled_after(p.row_from(cut), 7); d2 = derive(p2); d2.learn = d.learn; }
    std::vector<SimResult> res;
    std::vector<std::string> names;
    const Mat human = finished(agent("human_mix"), c, g);
    std::printf("%-16s %-10s | %6s %6s %5s | %6s %6s %5s | %6s %5s %6s %6s %6s %6s %6s | %s\n", "trader", "kind", "gross", "net", "t", "gross", "net", "t", "all", "t", "maxDD", "trades", "cost%", "signal", "sec", "with human_mix: 1 / 2 / all, correlation");
    std::printf("%-27s | %-19s | %-19s |\n", "", ("to " + std::to_string(split_at)).c_str(), "after");
    for (const Agent* x : list) {
        const double t0 = now();
        nn::skipped_steps = 0;
        const Mat f = finished(*x, c, g);
        if (const long n = nn::skipped_steps) std::fprintf(stderr, "warning: %s: %ld training steps had no finite slope and were left out, its networks may have learned little\n", x->name.c_str(), n);
        const double sec = now() - t0;
        if (cut) {
            const Mat q = finished(*x, Ctx{p2, d2}, g);
            const std::size_t rows = static_cast<std::size_t>(p.row_from(cut)) + 1;
            const bool same = std::memcmp(f.a.data(), q.a.data(), rows * static_cast<std::size_t>(p.N) * sizeof(double)) == 0;
            const bool reacts = std::memcmp(f.a.data(), q.a.data(), f.a.size() * sizeof(double)) != 0;
            bad += !same || !reacts;
            std::printf("canary %-16s %s%s\n", x->name.c_str(), same ? "ok" : "LOOK-AHEAD", reacts ? "" : " (does not react to the junk at all)");
        }
        SimResult r = simulate(p, d, f, s, f0, p.T);
        if (r.trades == 0.0) std::fprintf(stderr, "warning: %s never traded (no opinion, or no market it may hold)\n", x->name.c_str());
        r.held = Mat(); r.pnl = Mat();
        const Perf g1 = perf(r.gross.data() + f0, f1 - f0), n1 = perf(r.net.data() + f0, f1 - f0), g2 = perf(r.gross.data() + f1, p.T - f1), n2 = perf(r.net.data() + f1, p.T - f1),
                   n = perf(r.net.data() + f0, p.T - f0);
        double cost = 0.0;
        for (int t = f0; t < p.T; ++t) cost += r.cost[static_cast<std::size_t>(t)];
        const SimResult both = simulate(p, d, blend({&human, &f}, c), s, f0, p.T), alone = simulate(p, d, human, s, f0, p.T);
        std::printf("%-16s %-10s | %6.2f %6.2f %5.1f | %6.2f %6.2f %5.1f | %6.2f %5.1f %5.0f%% %6.1f %5.2f%% %6.3f %6.1f | %.2f / %.2f / %.2f, %.2f\n", x->name.c_str(), x->kind.c_str(), g1.sharpe, n1.sharpe, n1.t_stat, g2.sharpe, n2.sharpe, n2.t_stat, n.sharpe,
                    n.t_stat, 100 * n.max_dd, r.turnover, 100 * cost * kDaysPerYear / (p.T - f0), hit_strength(c, f, y, f0, p.T), sec,
                    sharpe(both.net.data() + f0, f1 - f0), sharpe(both.net.data() + f1, p.T - f1), sharpe(both.net.data() + f0, p.T - f0), correlation(r.net.data() + f0, alone.net.data() + f0, p.T - f0));
        std::fflush(stdout);
        if (!out.empty()) write_forecast(out + "_" + x->name + ".forecast", f, p, training);
        names.push_back(x->name);
        res.push_back(std::move(r));
    }
    if (!out.empty()) {
        std::vector<const Vec*> net, gross;
        for (const auto& r : res) { net.push_back(&r.net); gross.push_back(&r.gross); }
        write_series(out + "_net.csv", p.date, f0, p.T, names, net);
        write_series(out + "_gross.csv", p.date, f0, p.T, names, gross);
    }
    return bad ? 1 : 0;
}

}  // namespace cme
