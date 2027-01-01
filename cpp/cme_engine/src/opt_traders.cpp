// opt_traders.cpp -- the list of option traders, and the simple ones among them: human rules and a memory without any insight.
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "opt_league.hpp"

namespace cme::opt {

const std::vector<OptTrader>& opt_traders() {
    static const std::vector<OptTrader> list = [] { std::vector<OptTrader> a; add_opt_plain(a); add_opt_price(a); add_opt_ridge(a); add_opt_experts(a); add_opt_analog(a); add_opt_regimes(a); add_opt_network(a); add_opt_forest(a); add_opt_policy(a); return a; }();
    return list;
}
const OptTrader& opt_trader(const std::string& name) {
    for (const OptTrader& a : opt_traders()) if (a.name == name) return a;
    throw std::runtime_error("no option trader named " + name);
}

namespace {

std::size_t u(int t) { return static_cast<std::size_t>(t); }
std::vector<Mat> tables(const OptGame& g) { return std::vector<Mat>(g.fund.size(), Mat(g.T, g.M, 0.0)); }
int place(const OptGame& g, const std::string& name) {
    for (int k = 0; k < g.M; ++k) if (g.menu[u(k)].name == name) return k;
    throw std::runtime_error("not on the menu: " + name);
}
int input(const OptGame& g, const std::string& name) {
    const auto it = std::find(g.inputs.begin(), g.inputs.end(), name);
    if (it == g.inputs.end()) throw std::runtime_error("no input named " + name);
    return static_cast<int>(it - g.inputs.begin());
}

const std::vector<const char*> kSellers = {"sell_put", "sell_put_week", "sell_call_h", "straddle_h"};

std::vector<Mat> always(const OptGame& g, const std::vector<const char*>& what, const std::function<bool(const OptFund&, int)>& when) {
    std::vector<Mat> w = tables(g);
    for (std::size_t f = 0; f < w.size(); ++f) for (int t = g.fund[f].first; t < g.T; ++t) if (when(g.fund[f], t)) for (const char* n : what) w[f](t, place(g, n)) = 1.0 / static_cast<double>(what.size());
    return w;
}

// Every structure gets the average of its own finished deals, pulled towards zero: a yearly Sharpe ratio of 0.5 is what one can expect
// to exist, and n deals that overlap are worth only years / life of them.
std::vector<Mat> memory(const OptGame& g, const OptTraderCfg& cfg) {
    std::vector<Mat> r = tables(g);
    for (const Quarter& q : quarters(g, cfg.first))
        for (int k = 0; k < g.M; ++k) {
            double sum = 0; int n = 0;
            for (const OptFund& f : g.fund) for (int t = f.first; t < q.fit; ++t) if (g.known(f, t, k, q.fit)) { sum += f.reward(t, k); ++n; }
            if (!n) continue;
            const double years = (g.day[u(q.fit)] - g.day[0]) / 365.0, independent = years / g.life[u(k)], prior = 1.0 / (0.25 * g.life[u(k)]);
            for (Mat& m : r) for (int t = q.from; t < q.to; ++t) m(t, k) = sum / n * independent / (independent + prior);
        }
    return r;
}

}  // namespace

void add_opt_plain(std::vector<OptTrader>& a) {
    const auto every = [](const OptFund&, int) { return true; };
    a.push_back({"hold", "human", "holds the funds", [=](const OptGame& g, const OptTraderCfg&) { return always(g, {"long_fund"}, every); }, true});
    a.push_back({"sell_puts", "human", "sells at-the-money puts every week for a month", [=](const OptGame& g, const OptTraderCfg&) { return always(g, {"sell_put"}, every); }, true});
    a.push_back({"only_sell_put_far", "human", "sells this one structure, all the time", [=](const OptGame& g, const OptTraderCfg&) { return always(g, {"sell_put_far"}, every); }, true});
    a.push_back({"only_sell_put_week", "human", "sells this one structure, all the time", [=](const OptGame& g, const OptTraderCfg&) { return always(g, {"sell_put_week"}, every); }, true});
    a.push_back({"only_sell_call", "human", "sells this one structure, all the time", [=](const OptGame& g, const OptTraderCfg&) { return always(g, {"sell_call"}, every); }, true});
    a.push_back({"only_sell_spread", "human", "sells this one structure, all the time", [=](const OptGame& g, const OptTraderCfg&) { return always(g, {"sell_spread"}, every); }, true});
    a.push_back({"only_strangle", "human", "sells this one structure, all the time", [=](const OptGame& g, const OptTraderCfg&) { return always(g, {"strangle"}, every); }, true});
    a.push_back({"only_sell_put_h", "human", "sells this one structure, all the time", [=](const OptGame& g, const OptTraderCfg&) { return always(g, {"sell_put_h"}, every); }, true});
    a.push_back({"only_sell_call_h", "human", "sells this one structure, all the time", [=](const OptGame& g, const OptTraderCfg&) { return always(g, {"sell_call_h"}, every); }, true});
    a.push_back({"only_straddle_h", "human", "sells this one structure, all the time", [=](const OptGame& g, const OptTraderCfg&) { return always(g, {"straddle_h"}, every); }, true});
    a.push_back({"only_straddle_week_h", "human", "sells this one structure, all the time", [=](const OptGame& g, const OptTraderCfg&) { return always(g, {"straddle_week_h"}, every); }, true});
    a.push_back({"sell_all", "human", "four ways of selling options, all the time", [=](const OptGame& g, const OptTraderCfg&) { return always(g, kSellers, every); }, true});
    a.push_back({"sell_calm", "human", "the same, only when options cost more than the fund moved and the near term is not the dearest", [](const OptGame& g, const OptTraderCfg&) {
        const int p = input(g, "premium"), v = input(g, "vix_term");
        return always(g, kSellers, [=](const OptFund& f, int t) { return f.x(t, p) > 0 && f.x(t, v) > (90.0 - 100.0) / 8.0; });
    }, true});
    a.push_back({"memory", "learner", "rates every structure by the average of its past deals, whatever the day looks like", memory});
}

}  // namespace cme::opt
