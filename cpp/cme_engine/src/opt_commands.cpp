// opt_commands.cpp -- the command `options`: back-tests strategies written in the language of opt_spec.hpp.
#include <cstring>
#include <exception>
#include <memory>

#include "commands.hpp"
#include "opt_sim.hpp"

namespace cme {
namespace {

using namespace opt;

OptCfg options_cfg(Args& a) {
    OptCfg c;
    c.capital = a.num("capital", c.capital);
    c.cost = a.num("cost", c.cost);
    c.fee = a.num("fee", c.fee);
    c.stock_half = a.num("stock-half", c.stock_half);
    c.loan = a.num("loan", c.loan);
    c.borrow = a.num("borrow", c.borrow);
    c.lag = a.integer("lag", c.lag);
    c.whole = a.flag("whole");
    const std::string m = a.str("margin", "none");
    if (m != "none" && m != "broker" && m != "scan") throw std::runtime_error("--margin none, broker or scan");
    c.margin = m == "none" ? OptCfg::Margin::None : m == "broker" ? OptCfg::Margin::Broker : OptCfg::Margin::Scan;
    c.scan.down = a.num("scan-down", c.scan.down);
    c.scan.up = a.num("scan-up", c.scan.up);
    c.scan.vol = a.num("scan-vol", c.scan.vol);
    return c;
}

// The fund's own daily return with dividends, less the bill rate.
Vec fund_excess(const Chain& c) {
    Vec m(static_cast<std::size_t>(c.T), kNaN);
    const Vec &s = c.col("close"), &d = c.col("dividend"), &r = c.col("rate");
    for (std::size_t t = 1; t < m.size(); ++t) m[t] = (s[t] + d[t]) / s[t - 1] - 1.0 - r[t - 1] * (c.day[t] - c.day[t - 1]) / 360.0;
    return m;
}

// The average of the days that have a value: after ruin there is no margin any more.
double mean(const Vec& x, int from, int to) { double s = 0; int n = 0; for (int t = from; t < to; ++t) if (const double v = x[static_cast<std::size_t>(t)]; has(v)) { s += v; ++n; } return n ? s / n : kNaN; }

// One line of the table: the days from .. to - 1 of a run that began on row `start`. Deals and calls are those of these days: begun, ended and forced in them.
void row(const std::string& name, const OptResult& r, const Vec& fund, const OptCfg& cfg, int start, int from, int to) {
    const int first = std::max(from, start + 1), n = to - first;       // the first day of a run has no return, only the costs of the start
    const double *x = r.excess.data() + first, *m = fund.data() + first;
    const Perf p = perf(x, n);
    const double beta = correlation(x, m, n) * p.vol / perf(m, n).vol;
    Vec rest(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) rest[static_cast<std::size_t>(i)] = x[i] - beta * m[i];
    const Perf q = perf(rest.data(), n);
    const auto in = [&](int t) { return t >= from && t < to; };
    int begun = 0, done = 0, won = 0;
    double premium = 0;
    for (const Trade& t : r.trades) { if (in(t.to)) { ++done; won += t.pnl > 0; } if (in(t.from)) { ++begun; premium += t.premium * t.shares / t.equity; } }
    const auto sum = [&](const Vec& v) { double s = 0; for (int t = from; t < to; ++t) s += v[static_cast<std::size_t>(t)]; return s; };
    double top = 0;
    for (int t = from; t < to; ++t) if (const double b = (cfg.margin == OptCfg::Margin::Scan ? r.scan : r.broker)[static_cast<std::size_t>(t)]; has(b)) top = std::max(top, b);
    const double years = n / kDaysPerYear;
    std::printf("%-22s %5d %7.2f %7.1f %6.1f %6.1f %7.1f %6.1f %6.2f %7.1f %6.2f %5.0f %7.1f %6.2f %6.0f %6.0f %5.0f %5.2f%s\n", name.c_str(), begun, p.sharpe, 100 * p.mean, 100 * p.vol,
                100 * p.max_dd, 100 * p.worst_day, p.skew, beta, 100 * q.mean, q.t_stat, done ? 100.0 * won / done : kNaN, 100 * premium / years, 100 * mean(r.cost, from, to) * kDaysPerYear,
                cfg.report ? 100 * mean(cfg.margin == OptCfg::Margin::Scan ? r.scan : r.broker, from, to) : kNaN, cfg.report ? 100 * top : kNaN, sum(r.forced_on),
                100.0 * sum(r.modelled_on) / std::max(sum(r.marks_on), 1.0), r.equity[static_cast<std::size_t>(to) - 1] <= 0 ? "  RUINED" : "");
}

void header() {
    std::printf("%-22s %5s %7s %7s %6s %6s %7s %6s %6s %7s %6s %5s %7s %6s %6s %6s %5s %5s\n", "strategy", "deals", "Sharpe", "year%", "vol%", "fall%", "worst%", "skew", "beta", "alpha%", "t(alp)", "won%",
                "prem%/y", "cost%", "margin", "most%", "calls", "mod%");
}

// Signals made elsewhere: a table with one row per day of the chain and one column per name (cli.hpp: write_mat).
std::map<std::string, Vec> extra_signals(Args& a, const Chain& c) {
    std::map<std::string, Vec> r;
    const std::string file = a.str("extra", "");
    const std::vector<std::string> names = split(a.str("extra-names", ""));
    if (file.empty()) { if (!names.empty()) throw std::runtime_error("--extra-names without --extra"); return r; }
    const Mat m = read_mat(file);
    if (m.T != c.T || m.N != static_cast<int>(names.size())) throw std::runtime_error(file + " needs one row per day of the chain and one column per name in --extra-names");
    for (int j = 0; j < m.N; ++j) {
        Vec v(static_cast<std::size_t>(c.T));
        for (int t = 0; t < c.T; ++t) v[static_cast<std::size_t>(t)] = m(t, j);
        r[names[static_cast<std::size_t>(j)]] = std::move(v);
    }
    return r;
}

// The past must not notice when everything after row t0 is replaced by junk. (Signals made elsewhere are taken as they are.)
int canary(const Chain& c, const std::vector<Spec>& specs, OptCfg cfg, int from, int to, int cuts, const std::map<std::string, Vec>& extra) {
    if (cuts < 1) throw std::runtime_error("a look-ahead test without a cut compares nothing: --cuts must be at least 1");
    cfg.report = false;
    Smile s(c);
    s.extra = extra;
    int bad = 0;
    std::vector<OptResult> full(specs.size());
    for (std::size_t k = 0; k < specs.size(); ++k) full[k] = run_options(s, {specs[k]}, cfg, from, to);
    for (int i = 1; i <= cuts; ++i) {
        const int t0 = from + static_cast<int>(static_cast<std::int64_t>(to - from) * i / (cuts + 1));
        const Chain junk = c.scrambled_after(t0, static_cast<std::uint64_t>(i));
        Smile z(junk);
        z.extra = extra;
        for (std::size_t k = 0; k < specs.size(); ++k) {
            const OptResult r = run_options(z, {specs[k]}, cfg, from, t0 + 1);
            const auto same = [&](const Vec& a, const Vec& b) { return std::memcmp(a.data() + from, b.data() + from, static_cast<std::size_t>(t0 + 1 - from) * sizeof(double)) == 0; };
            if (!same(r.excess, full[k].excess) || !same(r.equity, full[k].equity)) { ++bad; std::printf("LOOK-AHEAD in %s before %d\n", specs[k].name.c_str(), c.date[static_cast<std::size_t>(t0)]); }
        }
    }
    std::printf("%zu strategies, %d cuts: %s\n", specs.size(), cuts, bad ? "the future leaks into the past" : "no past number depends on later data");
    return bad ? 1 : 0;
}

}  // namespace

int cmd_options(Args& a) {
    const Chain c = Chain::load(a.str("chain", "data/cme/options/SPY_dev"));
    const std::string what = a.str("what", "sim"), out = a.str("out", "");
    const int from = c.row_from(a.day("from", 0)), to = a.day("to", 0) ? c.row_from(a.day("to", 0)) : c.T;
    if (what == "signals") {
        const std::vector<std::string> names = split(a.str("names", "vix,ts,rv,rv5,iv,iv90,term,vrp,ivrank,put25,ret5,ret21,mom,trend,trend50,dd,wd,left"));
        a.done();
        if (out.empty()) throw std::runtime_error("signals: --out file is missing");
        const Smile s(c);
        std::vector<Vec> v;
        std::vector<const Vec*> p;
        for (const auto& n : names) v.push_back(signal(s, n));
        for (const auto& x : v) p.push_back(&x);
        write_series(out, c.date, from, to, names, p);
        return 0;
    }
    std::vector<Spec> specs = read_specs(a.str("specs", "hold: stock=1"));
    const OptCfg cfg = options_cfg(a);
    const std::map<std::string, Vec> extra = extra_signals(a, c);
    if (what == "canary") { const int cuts = a.integer("cuts", 5); a.done(); return canary(c, specs, cfg, from, to, cuts, extra); }
    if (what != "sim") throw std::runtime_error("--what sim, signals or canary");
    const bool book = a.flag("book");
    const int splitday = a.day("split", 0);
    a.done();
    Smile s(c);
    s.extra = extra;
    const Vec fund = fund_excess(c);
    std::vector<OptResult> r(book ? 1 : specs.size());
    std::exception_ptr wrong;                             // an error must not leave a parallel loop: that ends the program without a message
#pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < static_cast<int>(r.size()); ++k) try {
        r[static_cast<std::size_t>(k)] = run_options(s, book ? specs : std::vector<Spec>{specs[static_cast<std::size_t>(k)]}, cfg, from, to);
    } catch (...) {
        #pragma omp critical(options_error)
        wrong = std::current_exception();
    }
    if (wrong) std::rethrow_exception(wrong);
    std::printf("%s, %d days %d .. %d. Everything is after costs, per year, and above the bill rate.\n", c.sym.c_str(), to - from, c.date[static_cast<std::size_t>(from)], c.date[static_cast<std::size_t>(to) - 1]);
    std::vector<std::string> names;
    std::vector<const Vec*> cols;
    for (std::size_t k = 0; k < r.size(); ++k) { names.push_back(book ? "book" : specs[k].name); cols.push_back(&r[k].excess); }
    const auto table = [&](int x, int y) { header(); for (std::size_t k = 0; k < r.size(); ++k) row(names[k], r[k], fund, cfg, from, x, y); };
    if (splitday) {
        const int m = c.row_from(splitday);
        if (m <= from + 2 || m + 2 > to) throw std::runtime_error("--split: a day with some days of the run before and after it");
        std::printf("before %d\n", splitday); table(from, m);
        std::printf("from %d on\n", splitday); table(m, to);
    } else table(from, to);
    if (!out.empty()) {
        names.push_back("fund"); cols.push_back(&fund);
        write_series(out + ".csv", c.date, from, to, names, cols);
        OutFile f = open_out(out + "_trades.csv");
        f << "strategy,from,to,why,shares,premium,pnl,equity\n";
        for (std::size_t k = 0; k < r.size(); ++k)
            for (const Trade& t : r[k].trades) {
                char b[160];
                std::snprintf(b, sizeof b, ",%d,%d,%c,%.10g,%.10g,%.10g,%.10g\n", c.date[static_cast<std::size_t>(t.from)], t.to < 0 ? 0 : c.date[static_cast<std::size_t>(t.to)], t.why, t.shares, t.premium, t.pnl, t.equity);
                f << specs[book ? static_cast<std::size_t>(t.spec) : k].name << b;
            }
        finish(f, out + "_trades.csv");
        if (cfg.report) {
            std::vector<std::string> n2;
            std::vector<const Vec*> c2;
            for (std::size_t k = 0; k < r.size(); ++k)
                for (const auto& [w, v] : {std::pair<const char*, const Vec*>{"equity", &r[k].equity}, {"cost", &r[k].cost}, {"delta", &r[k].delta}, {"vega", &r[k].vega}, {"theta", &r[k].theta}, {"broker", &r[k].broker}, {"scan", &r[k].scan}}) {
                    n2.push_back(names[k] + "." + w); c2.push_back(v);
                }
            write_series(out + "_days.csv", c.date, from, to, n2, c2);
        }
    }
    return 0;
}

}  // namespace cme
