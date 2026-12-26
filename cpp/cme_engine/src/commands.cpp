#include "commands.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <exception>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace cme {
namespace {

double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::vector<const Rule*> chosen(const std::string& list) {
    std::vector<const Rule*> r;
    if (list == "all" || list == "cross") { for (const auto& x : list == "all" ? all_rules() : cross_rules()) r.push_back(&x); return r; }
    for (const auto& n : split(list)) r.push_back(&rule(n));
    return r;
}

// With a small --own the sizing trusts the estimated correlations almost fully. They are estimated pair by pair and need not fit together:
// then tiny differences between near twins become enormous opposite positions, just before the equations have no solution at all.
// (Real panels, all rules together: at most 14 times the capital with the league's 0.5, 48 times with 0.10, 228 times with 0.085.)
constexpr double kOwnTrusted = 0.5, kLeverageLimit = 25.0;

void warn_of_leverage(const SimCfg& cfg, const Panel& p, const std::vector<std::string>& names, const std::vector<const SimResult*>& r) {
    if (cfg.own <= 0.0 || cfg.own >= kOwnTrusted) return;
    double top = 0.0;
    std::size_t who = 0, day = 0, many = 0;
    for (std::size_t i = 0; i < r.size(); ++i) {
        const auto most = std::max_element(r[i]->leverage.begin(), r[i]->leverage.end());
        many += *most > kLeverageLimit;
        if (*most > top) { top = *most; who = i; day = static_cast<std::size_t>(most - r[i]->leverage.begin()); }
    }
    if (many) std::fprintf(stderr, "warning: --own %g is too small for these markets: %s holds %.0f times the capital on %d (%zu of %zu strategies go above %.0f times). Correlations that do not fit together do that; the league uses 0.5\n",
                           cfg.own, names[who].c_str(), top, p.date[day], many, r.size(), kLeverageLimit);
}

}  // namespace

SimCfg sim_options(Args& a) {
    SimCfg c;
    c.capital = a.num("capital", c.capital);
    c.vol_target = a.num("vol", c.vol_target);
    c.lag = a.integer("lag", c.lag);
    c.buffer = a.num("buffer", c.buffer);
    c.cost_mult = a.num("cost", c.cost_mult);
    c.whole_contracts = a.flag("whole");
    c.own = a.num("own", c.own);
    c.corr_halflife = a.num("corr-halflife", c.corr_halflife);
    c.cost_buffer = a.flag("cost-buffer");
    check_settings(c);
    return c;
}

void write_forecast(const std::string& path, const Mat& f, const Panel& p, const std::string& training) {
    const std::uint64_t id = p.id();
    write_mat(path, f, &id, training);
}

Mat read_forecast(const std::string& path, const Panel& p, bool made_elsewhere, std::string* training) {
    std::uint64_t id = 0;
    std::string words;
    Mat f = read_mat(path, &id, &words);
    if (training) *training = words;
    if (f.T != p.T || f.N != p.N) throw std::runtime_error(path + " has the wrong shape for this panel");
    if (id != p.id() && !(made_elsewhere && id == 0)) throw std::runtime_error(path + " was not made from this panel");
    return f;
}

std::vector<Mat> read_forecasts(const std::string& stem, const std::vector<std::string>& who, const Panel& p, std::string* training) {
    std::vector<Mat> f;
    std::string first, here;
    for (const auto& n : who) {
        f.push_back(read_forecast(stem + "_" + n + ".forecast", p, false, &here));
        for (double x : f.back().a) if (std::fabs(x) > kForecastCap + 1e-9) throw std::runtime_error(stem + "_" + n + ".forecast holds numbers beyond -20 .. +20: in a council it would decide alone");
        if (f.size() == 1) first = here;
        if (here != first) throw std::runtime_error("not trained alike: " + who[0] + " (" + first + "), " + n + " (" + here + "). Run league again for all of them with the same options");
    }
    if (first.find("quick") != std::string::npos) std::printf("NOTE: these are quick training runs, for tests only\n");
    if (training) *training = first;
    return f;
}

int cmd_info(Args& a) {
    const Panel p = Panel::load(a.str("panel", "data/cme/panel_dev"));
    a.done();
    const Derived d = derive(p);
    std::printf("%d days x %d markets, %d .. %d, %d risk groups\n", p.T, p.N, p.date.front(), p.date.back(), p.groups);
    std::printf("%-5s %-7s %10s %10s %8s %9s %12s %9s\n", "sym", "group", "first", "live from", "live %", "vol %/yr", "$ risk/day", "cost/risk");
    for (int j = 0; j < p.N; ++j) {
        const auto u = static_cast<std::size_t>(j);
        int first = -1, live0 = -1, live = 0, after = 0, last = -1;
        for (int t = 0; t < p.T; ++t) {
            if (p.ok(t, j) == 1.0) { if (first < 0) first = t; last = t; }
            if (d.live(t, j) == 1.0) { if (live0 < 0) live0 = t; ++live; }
            after += live0 >= 0;
        }
        const double s = last >= 0 ? d.sig(last, j) : kNaN;
        std::printf("%-5s %-7s %10d %10d %7.1f%% %9.1f %12.0f %9.4f\n", p.sym[u].c_str(), p.cls[u].c_str(), first < 0 ? 0 : p.date[static_cast<std::size_t>(first)],
                    live0 < 0 ? 0 : p.date[static_cast<std::size_t>(live0)], after ? 100.0 * live / after : 0.0, last < 0 ? kNaN : 100 * s * std::sqrt(kDaysPerYear) / std::fabs(p.price(last, j)),
                    s * p.mult[u], last < 0 ? kNaN : trade_cost(p, j, p.date.back()) / (s * p.mult[u] * std::sqrt(kDaysPerYear)));
    }
    std::printf("live markets at the end of each year, and how many of them have a carry number:");
    for (int t = 0; t < p.T; ++t)
        if (t + 1 == p.T || d.year[static_cast<std::size_t>(t)] != d.year[static_cast<std::size_t>(t + 1)]) {
            int n = 0, with = 0;
            for (int j = 0; j < p.N; ++j) if (d.live(t, j) == 1.0) { ++n; with += std::isfinite(p.carry(t, j)); }
            std::printf(" %d:%d/%d", d.year[static_cast<std::size_t>(t)], n, with);
        }
    std::printf("\n");
    return 0;
}

int cmd_rules(Args& a) {
    const Panel p = Panel::load(a.str("panel", "data/cme/panel_dev"));
    const std::string which = a.str("rules", "all"), out = a.str("out", "");
    const int from = a.day("from", 19850101), split_at = a.day("split", 20130101);
    const SimCfg cfg = sim_options(a);
    a.done();
    const Derived d = derive(p);
    const Ctx c{p, d};
    const auto list = chosen(which);
    const int f0 = p.row_from(from), f1 = p.row_from(split_at);
    std::vector<SimResult> res(list.size());
    std::vector<std::string> names;
    std::printf("%-18s %-18s | %6s %6s %6s | %6s %6s %6s | %6s %5s %6s %7s %7s %6s %7s\n", "rule", "family", "gross", "net", "t", "gross", "net", "t", "all", "vol", "maxDD", "trades", "cost%", "skew", "p(all)");
    std::printf("%-18s %-18s | %-20s | %-20s |\n", "", "", ("to " + std::to_string(split_at)).c_str(), "after");
    OutFile csv;
    if (!out.empty()) {
        csv = open_out(out + "_rules.csv");
        csv << "rule,family,gross_1,net_1,t_1,gross_2,net_2,t_2,net_all,t_all,vol,max_dd,skew,kurt,turnover,cost_per_year,leverage,p_all,text\n";
    }
    std::exception_ptr wrong;                             // an error must not leave a parallel loop: that ends the program without a message
    #pragma omp parallel for schedule(dynamic)
    for (std::size_t i = 0; i < list.size(); ++i) try {
        res[i] = simulate(p, d, forecast(*list[i], c), settings_for(*list[i], cfg), f0, p.T);
        res[i].held = Mat(); res[i].pnl = Mat();          // not needed here: keep memory small
    } catch (...) {
        #pragma omp critical(rules_error)
        wrong = std::current_exception();
    }
    if (wrong) std::rethrow_exception(wrong);
    Mat x(p.T - f0, static_cast<int>(list.size()));
    for (int t = f0; t < p.T; ++t) for (std::size_t i = 0; i < list.size(); ++i) x(t - f0, static_cast<int>(i)) = res[i].net[static_cast<std::size_t>(t)];
    const Vec luck = stepdown_pvalues(x, 5000, 20.0, 7);
    for (std::size_t i = 0; i < list.size(); ++i) {
        const SimResult& r = res[i];
        const Perf g1 = perf(r.gross.data() + f0, f1 - f0), n1 = perf(r.net.data() + f0, f1 - f0), g2 = perf(r.gross.data() + f1, p.T - f1), n2 = perf(r.net.data() + f1, p.T - f1),
                   n = perf(r.net.data() + f0, p.T - f0);
        double cost = 0.0, lev = 0.0;
        for (int t = f0; t < p.T; ++t) { cost += r.cost[static_cast<std::size_t>(t)]; lev += r.leverage[static_cast<std::size_t>(t)]; }
        cost *= kDaysPerYear / (p.T - f0); lev /= p.T - f0;
        std::printf("%-18s %-18s | %6.2f %6.2f %6.1f | %6.2f %6.2f %6.1f | %6.2f %4.1f%% %5.0f%% %7.1f %6.2f%% %6.2f %7.4f\n", list[i]->name.c_str(), list[i]->family.c_str(), g1.sharpe, n1.sharpe, n1.t_stat, g2.sharpe, n2.sharpe, n2.t_stat,
                    n.sharpe, 100 * n.vol, 100 * n.max_dd, r.turnover, 100 * cost, n.skew, luck[i]);
        if (csv.is_open())
            csv << list[i]->name << ',' << list[i]->family << ',' << g1.sharpe << ',' << n1.sharpe << ',' << n1.t_stat << ',' << g2.sharpe << ',' << n2.sharpe << ',' << n2.t_stat << ',' << n.sharpe << ',' << n.t_stat << ',' << n.vol
                << ',' << n.max_dd << ',' << n.skew << ',' << n.kurt << ',' << r.turnover << ',' << cost << ',' << lev << ',' << luck[i] << ",\"" << list[i]->text << "\"\n";
        names.push_back(list[i]->name);
    }
    std::vector<std::string> sized;                       // those that --own is for
    std::vector<const SimResult*> of;
    for (std::size_t i = 0; i < list.size(); ++i) if (!list[i]->direct) { sized.push_back(names[i]); of.push_back(&res[i]); }
    warn_of_leverage(cfg, p, sized, of);
    std::printf("p(all): chance that luck alone makes any of these %zu rules look this good; %td of them are below 0.05\n", list.size(), std::count_if(luck.begin(), luck.end(), [](double v) { return v < 0.05; }));
    if (!out.empty()) {
        finish(csv, out + "_rules.csv");
        std::vector<const Vec*> net, gross;
        for (const auto& r : res) { net.push_back(&r.net); gross.push_back(&r.gross); }
        write_series(out + "_net.csv", p.date, f0, p.T, names, net);
        write_series(out + "_gross.csv", p.date, f0, p.T, names, gross);
    }
    return 0;
}

// Look-ahead test. The future after row t0 is replaced by junk, and once more cut off (a rule must not know the coming sessions or the
// end of the data either): not a single bit of any forecast or simulated profit up to t0 may change. (Costs up to the day before:
// whether a contract is rolled at the close of t0 belongs to the junk.) A peek of one day shows only if the rule acts on row t0, so every
// rule is also cut at `own` days on which its table changes. Every cut has junk of its own.
int look_ahead(const Panel& p, const std::vector<const Rule*>& list, int cuts, int own, std::uint64_t seed, const SimCfg& cfg) {
    if (cuts < 0 || own < 0 || cuts + own == 0) throw std::runtime_error("a look-ahead test without a cut compares nothing: --cuts or --own-cuts must be above 0");
    const Derived d = derive(p);
    const Ctx c{p, d};
    int bad = 0;
    std::vector<int> at;
    for (int k = 1; k <= cuts; ++k) at.push_back(static_cast<int>(static_cast<long long>(p.T) * (2 * k + 1) / (2 * cuts + 2)));
    std::vector<Panel> ps;
    std::vector<Derived> ds;
    auto junk = [&](int t0) { return p.scrambled_after(t0, seed * 1000003 + static_cast<std::uint64_t>(t0)); };
    for (int t0 : at) { ps.push_back(junk(t0)); ds.push_back(derive(ps.back())); }
    for (int t0 : at) { ps.push_back(p.head(t0 + 1)); ds.push_back(derive(ps.back())); }
    std::exception_ptr wrong;
    #pragma omp parallel for schedule(dynamic) reduction(+ : bad)
    for (std::size_t i = 0; i < list.size(); ++i) try {
        const Rule* r = list[i];
        const Mat f = forecast(*r, c);
        const SimCfg use = settings_for(*r, cfg);
        const SimResult s = simulate(p, d, f, use, 0, p.T);
        auto check = [&](const Panel& q, const Derived& e, int t0, bool note) {
            const Mat g = forecast(*r, Ctx{q, e});
            const SimResult z = simulate(q, e, g, use, 0, q.T);
            const std::size_t rows = static_cast<std::size_t>(t0) + 1;
            const bool same = std::memcmp(f.a.data(), g.a.data(), rows * static_cast<std::size_t>(p.N) * sizeof(double)) == 0;
            const bool pnl = std::memcmp(s.gross.data(), z.gross.data(), rows * sizeof(double)) == 0 && std::memcmp(s.cost.data(), z.cost.data(), (rows - 1) * sizeof(double)) == 0;
            bool differs = q.T < p.T;                // the junk must reach the strategy, or the test proves nothing
            for (std::size_t q0 = rows * static_cast<std::size_t>(p.N); q0 < g.a.size() && !differs; ++q0) differs = std::memcmp(&f.a[q0], &g.a[q0], sizeof(double)) != 0;
            const int day = p.date[static_cast<std::size_t>(t0)];
            if (!same || !pnl) { ++bad; std::printf("LOOK-AHEAD  %s (%s %d): forecast %s, profit %s\n", r->name.c_str(), q.T < p.T ? "data end" : "cut at", day, same ? "same" : "CHANGED", pnl ? "same" : "CHANGED"); }
            if (note && !differs && r->name != "long_only" && r->family != "seasonal") std::printf("note: %s does not react to the junk after %d\n", r->name.c_str(), day);
        };
        for (std::size_t k = 0; k < ps.size(); ++k) check(ps[k], ds[k], at[k % at.size()], true);
        std::vector<int> acts;                       // days on which the rule wants something new
        for (int t = 1; t + 1 < p.T; ++t) if (std::memcmp(f.row(t), f.row(t - 1), static_cast<std::size_t>(p.N) * sizeof(double)) != 0) acts.push_back(t);
        if (at.empty() && acts.empty()) throw std::runtime_error("the table of " + r->name + " never changes, so --own-cuts compares nothing: give --cuts as well");
        for (int k = 0; k < own && !acts.empty(); ++k) {
            const int t0 = acts[acts.size() * static_cast<std::size_t>(2 * k + 1) / static_cast<std::size_t>(2 * own)];
            for (const Panel& q : {junk(t0), p.head(t0 + 1)}) check(q, derive(q), t0, false);
        }
    } catch (...) {
        #pragma omp critical(canary_error)
        wrong = std::current_exception();
    }
    if (wrong) std::rethrow_exception(wrong);
    std::printf("canary: %zu rules x %zu cut dates and %d of their own, %d failures\n", list.size(), at.size(), own, bad);
    return bad;
}

int cmd_canary(Args& a) {
    const Panel p = Panel::load(a.str("panel", "data/cme/panel_dev"));
    const auto list = chosen(a.str("rules", "all"));
    const int cuts = a.integer("cuts", 3), own = a.integer("own-cuts", 6), seed = a.integer("seed", 1);
    const SimCfg cfg = sim_options(a);
    a.done();
    return look_ahead(p, list, cuts, own, static_cast<std::uint64_t>(seed), cfg) ? 1 : 0;
}

int cmd_dump(Args& a) {      // tables for the Python cross-check
    const Panel p = Panel::load(a.str("panel", "data/cme/panel_dev"));
    const std::string which = a.str("what", "sig"), out = a.str("out", "");
    const SimCfg cfg = sim_options(a);
    const int from = a.day("from", 19850101);
    a.done();
    if (out.empty()) throw std::runtime_error("dump needs --out FILE");
    const Derived d = derive(p);
    if (which == "sig") write_mat(out, d.sig);
    else if (which == "live") write_mat(out, d.live);
    else if (which == "cumz") write_mat(out, d.cumz);
    else {
        const Mat f = forecast(rule(which), Ctx{p, d});
        write_mat(out, f);
        const int f0 = p.row_from(from);
        const SimResult r = simulate(p, d, f, settings_for(rule(which), cfg), f0, p.T);
        if (!rule(which).direct) warn_of_leverage(cfg, p, {which}, {&r});
        write_mat(out + ".held", r.held);
        write_mat(out + ".pnl", r.pnl);
        write_series(out + ".csv", p.date, f0, p.T, {"net", "gross", "cost"}, {&r.net, &r.gross, &r.cost});
    }
    return 0;
}

int cmd_sim(Args& a) {       // backtest a forecast table made elsewhere
    const Panel p = Panel::load(a.str("panel", "data/cme/panel_dev"));
    Mat f = read_forecast(a.str("forecast", ""), p, true);
    const std::string out = a.str("out", "");
    const int from = a.day("from", 19850101);
    const bool rescale = a.flag("rescale");
    SimCfg cfg = sim_options(a);
    cfg.direct = a.flag("direct");             // the table holds positions: 10 = one unit of risk (sim.hpp)
    a.done();
    if (rescale && cfg.direct) throw std::runtime_error("--rescale is for forecasts, not for positions (--direct)");
    if (cfg.direct && (cfg.own > 0.0 || cfg.cost_buffer)) throw std::runtime_error("--own and --cost-buffer size forecasts and do nothing for positions (--direct)");
    const Derived d = derive(p);
    if (rescale) scale_forecast(f, d);
    const int f0 = p.row_from(from);
    const SimResult r = simulate(p, d, f, cfg, f0, p.T);
    warn_of_leverage(cfg, p, {"the table"}, {&r});
    const Perf n = perf(r.net.data() + f0, p.T - f0), g = perf(r.gross.data() + f0, p.T - f0);
    std::printf("net Sharpe %.3f (t %.2f), gross %.3f, vol %.1f%%, max drawdown %.1f%%, turnover %.1f, %d days\n", n.sharpe, n.t_stat, g.sharpe, 100 * n.vol, 100 * n.max_dd, r.turnover, n.days);
    if (!out.empty()) { write_series(out + ".csv", p.date, f0, p.T, {"net", "gross", "cost"}, {&r.net, &r.gross, &r.cost}); write_mat(out + ".held", r.held); }
    return 0;
}

int cmd_bench(Args& a) {
    const Panel p = Panel::load(a.str("panel", "data/cme/panel_dev"));
    const int reps = a.integer("reps", 20);
    a.done();
    double t0 = seconds();
    const Derived d = derive(p);
    const double derived_ms = 1000 * (seconds() - t0);
    const Mat f = forecast(rule("ewmac_16"), Ctx{p, d});
    t0 = seconds();
    double sink = 0.0;
    #pragma omp parallel for schedule(dynamic) reduction(+ : sink)
    for (int k = 0; k < reps; ++k) { SimCfg c; c.cost_mult = 1.0 + k * 1e-9; sink += simulate(p, d, f, c, 0, p.T).net.back(); }
    const double s = seconds() - t0;
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    std::printf("derived series: %.1f ms; one full backtest (%d days x %d markets): %.2f ms; %.0f backtests per second on %d threads (%g)\n", derived_ms, p.T, p.N, 1000 * s / reps * threads, reps / s, threads, sink * 0.0);
    return 0;
}

}  // namespace cme
