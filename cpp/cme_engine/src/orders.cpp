// orders.cpp -- "what should be traded in the next session?" for paper trading. It only prints a table; nothing in this
// project can send an order to an exchange.
#include <map>
#include <sstream>

#include "arena.hpp"
#include "commands.hpp"

namespace cme {
namespace {

// File with lines "SYM,contracts"; the first line may be a header: words without a digit that do not begin with a market. Any other
// line that cannot be read stops the program: a position that is taken for zero would be bought a second time.
std::map<std::string, double> read_positions(const std::string& file, const Panel& p) {
    std::ifstream in(file);
    if (!in) throw std::runtime_error("cannot read " + file);
    std::map<std::string, double> m;
    std::string line;
    for (int n = 1; std::getline(in, line); ++n) {
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        const auto k = line.find(',');
        std::istringstream v(k == std::string::npos ? "" : line.substr(k + 1));
        double x = 0.0;
        if (!(v >> x) || !(v >> std::ws).eof()) {
            if (n == 1 && line.find_first_of("0123456789") == std::string::npos && p.find(line.substr(0, line.find_first_of(",; \t\r"))) < 0) continue;
            throw std::runtime_error(file + ", line " + std::to_string(n) + " is not SYM,contracts: " + line);
        }
        if (!m.emplace(line.substr(0, k), x).second) throw std::runtime_error(file + " has two lines for " + line.substr(0, k));
    }
    return m;
}

// One name = an AI trader or a classic rule; several names with commas = the equal-weight council of these AI traders.
Mat opinion(const std::string& who, const Ctx& c, const AgentCfg& g) {
    const auto names = some_names("--trader", who);
    if (names.size() == 1) {
        for (const auto& a : all_agents()) if (a.name == who) return finished(a, c, g);
        return forecast(rule(who), c);
    }
    std::vector<Mat> f;
    for (const auto& n : names) f.push_back(finished(agent(n), c, g));
    std::vector<const Mat*> p;
    for (const auto& m : f) p.push_back(&m);
    return council_equal(c, p);
}

}  // namespace

int cmd_orders(Args& a) {
    const Panel p = Panel::load(a.str("panel", "data/cme/panel_dev"));
    const std::string who = a.str("trader", "human_mix"), forecasts = a.str("forecast", ""), positions = a.str("positions", ""), out = a.str("out", "");
    SimCfg s = league_rules();
    s.capital = a.num("capital", 1e6);
    s.vol_target = a.num("vol", s.vol_target);
    s.whole_contracts = !a.flag("fractions");
    AgentCfg g;
    g.quick = a.flag("quick");
    const int from = a.day("from", 19900101);
    g.first_year = a.year("first-year", from / 10000);      // as in `league`: the same first lesson, or the orders differ
    a.done();
    check_settings(s);
    const Derived d = derive(p);
    const Ctx c{p, d};
    if (forecasts.empty()) for (const Rule& x : cross_rules()) if (x.name == who) s = settings_for(x, s);
    const Mat f = forecasts.empty() ? opinion(who, c, g) : read_forecast(forecasts, p, true);
    const SimResult r = simulate(p, d, f, s, p.row_from(from), p.T);
    const std::map<std::string, double> have = positions.empty() ? std::map<std::string, double>{} : read_positions(positions, p);
    for (const auto& [sym, x] : have) if (p.find(sym) < 0 && x != 0.0) throw std::runtime_error("unknown market in the positions file: " + sym);

    OutFile csv;
    if (!out.empty()) { csv = open_out(out); csv << "sym,group,last_quote,price,day_move,dollars_per_point,forecast,have,low,want,high,order\n"; }
    std::printf("%s, data up to %d, capital %.0f, yearly risk target %.0f%%. Orders for the NEXT session, to be filled at its close:\n", who.c_str(), p.date.back(), s.capital, 100 * s.vol_target);
    std::printf("%-5s %-7s %12s %10s %8s %8s %8s %8s %8s\n", "sym", "group", "price", "day move", "forecast", "have", "low", "high", "order");
    double risk = 0.0, notional = 0.0;
    int n = 0;
    const int t = p.T - 1;
    for (int j = 0; j < p.N; ++j) {
        const auto u = static_cast<std::size_t>(j);
        const auto it = have.find(p.sym[u]);
        const double now = positions.empty() ? r.held(t, j) : it == have.end() ? 0.0 : it->second;
        const double next = now < r.next_lo[u] ? r.next_lo[u] : now > r.next_hi[u] ? r.next_hi[u] : now;
        const double order = next - now;
        int last = t;
        while (last > 0 && p.ok(last, j) != 1.0) --last;
        if (csv.is_open())
            csv << p.sym[u] << ',' << p.cls[u] << ',' << p.date[static_cast<std::size_t>(last)] << ',' << p.price(last, j) << ',' << d.sig(t, j) << ',' << p.mult[u] << ',' << f(t, j) << ',' << now << ',' << r.next_lo[u] << ','
                << r.next_want[u] << ',' << r.next_hi[u] << ',' << order << '\n';
        if (next != 0.0) { risk += std::fabs(next * d.sig(t, j) * p.mult[u]); notional += std::fabs(next * p.price(last, j) * p.mult[u]); }
        if (now == 0.0 && next == 0.0) continue;
        ++n;
        std::printf("%-5s %-7s %12.6g %10.4g %8.1f %8.6g %8.6g %8.6g %+8.6g\n", p.sym[u].c_str(), p.cls[u].c_str(), p.price(last, j), d.sig(t, j), f(t, j), now + 0.0, r.next_lo[u] + 0.0, r.next_hi[u] + 0.0, order + 0.0);      // + 0.0 turns -0 into 0
    }
    if (csv.is_open()) finish(csv, out);
    std::printf("%d markets, notional %.1f times the capital, sum of single risks %.0f dollars a day\n", n, notional / s.capital, risk);
    return 0;
}

}  // namespace cme
