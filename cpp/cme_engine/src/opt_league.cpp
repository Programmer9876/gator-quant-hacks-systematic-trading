#include "opt_league.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <stdexcept>

#include "arena.hpp"
#include "commands.hpp"

namespace cme::opt {
namespace {

std::size_t u(int t) { return static_cast<std::size_t>(t); }
constexpr double kUnit = 0.10;            // one unit of risk = 10% of the account a year
constexpr int kEnough = 250;              // deals that must be over before we speak of a usual result

struct Raw { Mat profit; std::vector<int> end; };

// One deal: the structure alone in an account, on 100% of the money, started at the close of row s of the chain.
void one_deal(const OptFund& f, const Spec& alone, const OptCfg& cfg, int s, int T, double& profit, int& end) {
    thread_local Mat gear;
    if (gear.T != f.chain->T) gear = Mat(f.chain->T, 1, 0.0);
    gear(s, 0) = 1.0;
    int to = s + 1;                                                                 // a week more than the longest leg lives
    int longest = alone.dte;
    for (const Leg& l : alone.legs) longest = std::max(longest, l.dte);
    while (to < f.chain->T && f.chain->day[u(to)] - f.chain->day[u(s)] < longest + longest / 2 + 10) ++to;
    const OptResult r = run_options(*f.smile, {alone}, cfg, s, to, &gear);
    gear(s, 0) = 0.0;
    profit = kNaN; end = T;
    if (r.trades.empty() || r.trades[0].to < 0) return;
    profit = 0;
    for (int t = s; t <= r.trades[0].to; ++t) profit += r.excess[u(t)];
    end = r.trades[0].to + f.first;
}

std::vector<Raw> all_deals(const OptGame& g, OptCfg cfg, const std::string& cache) {
    cfg.report = false;
    cfg.margin = OptCfg::Margin::None;
    std::vector<Spec> alone = g.menu;
    for (Spec& k : alone) k.ladder = 1;
    std::vector<Raw> d(g.fund.size());
    struct Job { int f, t, k; };
    std::vector<Job> jobs;
    for (std::size_t f = 0; f < d.size(); ++f) {
        d[f] = {Mat(g.T, g.M), std::vector<int>(u(g.T) * u(g.M), g.T)};
        for (int t = g.fund[f].first; t + 1 < g.T; ++t) for (int k = 0; k < g.M; ++k) jobs.push_back({static_cast<int>(f), t, k});
    }
    const auto work = [&](const Job& j, double& p, int& e) { const OptFund& f = g.fund[u(j.f)]; one_deal(f, alone[u(j.k)], cfg, j.t + 1 - f.first, g.T, p, e); };
    const auto cell = [&](const Job& j) { return u(j.t) * u(g.M) + u(j.k); };
    if (std::ifstream in(cache, std::ios::binary); !cache.empty() && in) {
        std::vector<Raw> old = d;
        for (Raw& r : old) {
            in.read(reinterpret_cast<char*>(r.profit.a.data()), static_cast<std::streamsize>(r.profit.a.size() * sizeof(double)));
            in.read(reinterpret_cast<char*>(r.end.data()), static_cast<std::streamsize>(r.end.size() * sizeof(int)));
        }
        int wrong = !in || in.peek() != std::ifstream::traits_type::eof();
#pragma omp parallel for schedule(dynamic, 8) reduction(+ : wrong)
        for (std::size_t i = 0; i < jobs.size(); i += 97) {
            double p; int e;
            work(jobs[i], p, e);
            const Raw& r = old[u(jobs[i].f)];
            wrong += std::memcmp(&p, &r.profit.a[cell(jobs[i])], sizeof p) != 0 || e != r.end[cell(jobs[i])];
        }
        if (!wrong) return old;
    }
#pragma omp parallel for schedule(dynamic, 32)
    for (std::size_t i = 0; i < jobs.size(); ++i) { Raw& r = d[u(jobs[i].f)]; work(jobs[i], r.profit.a[cell(jobs[i])], r.end[cell(jobs[i])]); }
    if (!cache.empty()) {
        std::ofstream out = open_out(cache, std::ios::binary);
        for (const Raw& r : d) {
            out.write(reinterpret_cast<const char*>(r.profit.a.data()), static_cast<std::streamsize>(r.profit.a.size() * sizeof(double)));
            out.write(reinterpret_cast<const char*>(r.end.data()), static_cast<std::streamsize>(r.end.size() * sizeof(int)));
        }
        finish(out, cache);
    }
    return d;
}

// The inputs: what a trader on the floor would look at, in numbers of about the same size.
struct Input { const char* name; std::vector<const char*> from; double (*f)(const double*); };
const std::vector<Input>& input_list() {
    static const std::vector<Input> list = {
        {"iv_level", {"iv"}, [](const double* v) { return std::log(v[0] / 18.0) / 0.35; }},
        {"iv_rank", {"ivrank"}, [](const double* v) { return v[0] / 50.0 - 1.0; }},
        {"premium", {"iv", "rv"}, [](const double* v) { return std::log(v[0] / v[1]) / 0.3; }},
        {"premium_q", {"iv", "rv63"}, [](const double* v) { return std::log(v[0] / v[1]) / 0.3; }},
        {"wilder", {"rv5", "rv63"}, [](const double* v) { return std::log(v[0] / v[1]) / 0.5; }},
        {"term", {"iv90", "iv"}, [](const double* v) { return std::log(v[0] / v[1]) / 0.08; }},
        {"skew", {"put25", "iv"}, [](const double* v) { return (v[0] / v[1] - 0.25) / 0.1; }},
        {"week", {"ret5", "iv"}, [](const double* v) { return v[0] / (v[1] * std::sqrt(5 / 252.0)); }},
        {"month", {"ret21", "iv"}, [](const double* v) { return v[0] / (v[1] * std::sqrt(21 / 252.0)); }},
        {"quarter", {"ret63", "iv"}, [](const double* v) { return v[0] / (v[1] * std::sqrt(63 / 252.0)); }},
        {"trend", {"trend", "iv"}, [](const double* v) { return v[0] / (v[1] * 0.4); }},
        {"fall", {"dd"}, [](const double* v) { return v[0] / 10.0 - 0.5; }},
        {"vix_term", {"ts"}, [](const double* v) { return (90.0 - v[0]) / 8.0; }},
        {"vvix", {"vvix"}, [](const double* v) { return std::log(v[0] / 90.0) / 0.2; }},
        {"skew_index", {"skew"}, [](const double* v) { return (v[0] - 122.0) / 7.0; }},
        {"month_left", {"left"}, [](const double* v) { return v[0] / 10.0 - 1.0; }},
        {"against_vix", {"iv", "vix"}, [](const double* v) { return std::log(v[0] / v[1]) / 0.15; }},
        {"rate", {"rate"}, [](const double* v) { return v[0] / 2.0 - 0.5; }},
    };
    return list;
}

}  // namespace

const char* opt_menu() {
    return "long_fund:       legs=-1P:atm,+1C:= dte=30 ladder=4;"              // a bought call and a sold put are the fund itself
           "short_fund:      legs=+1P:atm,-1C:= dte=30 ladder=4;"
           "sell_put:        legs=-1P:atm dte=30 ladder=4;"                    // the same as a covered call at this strike
           "sell_put_far:    legs=-1P:d25 dte=45 exit=21 ladder=4;"
           "sell_put_week:   legs=-1P:atm dte=7;"
           "sell_call:       legs=-1C:d30 dte=30 ladder=4;"                    // with long_fund: a covered call with some upside
           "sell_spread:     legs=-1P:d30,+1P:-5 dte=45 exit=21 ladder=4;"
           "strangle:        legs=-1P:d20,-1C:d20 dte=45 exit=21 ladder=4;"
           "buy_put:         legs=+1P:d25 dte=60 exit=30 ladder=4;"            // insurance
           "buy_call:        legs=+1C:d40 dte=45 exit=21 ladder=4;"
           "risk_reversal:   legs=-1P:d25,+1C:d25 dte=45 exit=21 ladder=4;"
           "sell_put_h:      legs=-1P:d25 dte=30 ladder=4 hedge=daily;"        // _h: the direction is hedged away at every close
           "sell_call_h:     legs=-1C:d30 dte=30 ladder=4 hedge=daily;"
           "straddle_h:      legs=-1P:atm,-1C:= dte=30 ladder=4 hedge=daily;"
           "straddle_week_h: legs=-1P:atm,-1C:= dte=7 hedge=daily;"
           "buy_straddle_h:  legs=+1P:atm,+1C:= dte=45 exit=21 ladder=4 hedge=daily;"
           "calendar:        legs=-1C:atm@30,+1C:=@60 dte=30 ladder=4";
}

int OptGame::row_from(int ymd) const { return static_cast<int>(std::lower_bound(date.begin(), date.end(), ymd) - date.begin()); }

OptGame make_game(std::vector<Chain> chains, const OptCfg& cfg, const std::string& cache) {
    if (chains.empty()) throw std::runtime_error("no option chains");
    OptGame g;
    std::size_t longest = 0;
    for (std::size_t i = 0; i < chains.size(); ++i) if (chains[i].T > chains[longest].T) longest = i;
    g.date = chains[longest].date; g.day = chains[longest].day; g.T = chains[longest].T;
    g.menu = read_specs(opt_menu());
    g.M = static_cast<int>(g.menu.size());
    for (const Spec& k : g.menu) g.life.push_back((k.dte - k.exit) / 365.0);
    for (const Input& i : input_list()) g.inputs.push_back(i.name);
    g.K = static_cast<int>(g.inputs.size());
    for (Chain& c : chains) {
        OptFund f;
        f.name = c.sym;
        f.first = g.row_from(c.date.at(0));
        if (f.first + c.T != g.T || !std::equal(c.date.begin(), c.date.end(), g.date.begin() + f.first)) throw std::runtime_error(c.sym + ": its days are not those of the other funds");
        f.chain = std::make_shared<const Chain>(std::move(c));
        f.smile = std::make_shared<const Smile>(*f.chain);
        g.fund.push_back(std::move(f));
    }
    for (OptFund& f : g.fund) {
        std::map<std::string, Vec> s;
        f.x = Mat(g.T, g.K);
        for (int k = 0; k < g.K; ++k) {
            const Input& in = input_list()[u(k)];
            for (const char* n : in.from) if (!s.count(n)) s[n] = signal(*f.smile, n);
            for (int t = 0; t < f.chain->T; ++t) {
                double v[2] = {0, 0};
                for (std::size_t i = 0; i < in.from.size(); ++i) v[i] = s.at(in.from[i])[u(t)];
                if (const double y = in.f(v); has(y)) f.x(t + f.first, k) = clip(y, -3.0, 3.0);
            }
        }
    }
    const std::vector<Raw> raw = all_deals(g, cfg, cache);
    // The usual result of a structure, in units of the option market's own forecast (volatility x square root of its life): the root mean
    // square of all deals that are over, all funds together.
    std::vector<Vec> iv;
    for (OptFund& f : g.fund) { Vec v(u(g.T), kNaN); const Vec q = signal(*f.smile, "iv"); std::copy(q.begin(), q.end(), v.begin() + f.first); iv.push_back(v); f.reward = Mat(g.T, g.M); f.unit = Mat(g.T, g.M); }
    for (int k = 0; k < g.M; ++k) {
        std::vector<std::vector<std::pair<int, int>>> over(u(g.T));                 // deals by the row in which they ended
        for (std::size_t f = 0; f < raw.size(); ++f) for (int t = 0; t < g.T; ++t) if (const int e = raw[f].end[u(t) * u(g.M) + u(k)]; e < g.T) over[u(e)].push_back({static_cast<int>(f), t});
        double sum = 0; int n = 0;
        for (int t = 0; t < g.T; ++t) {
            for (const auto& [f, s] : over[u(t)]) if (const double z = raw[u(f)].profit(s, k) / (iv[u(f)][u(s)] / 100.0 * std::sqrt(g.life[u(k)])); has(z)) { sum += z * z; ++n; }
            if (n < kEnough) continue;
            const double usual = std::sqrt(sum / n);
            for (std::size_t f = 0; f < raw.size(); ++f) {
                const double v = iv[f][u(t)] / 100.0;
                if (!(v > 0)) continue;
                g.fund[f].unit(t, k) = kUnit / (usual * v);
                g.fund[f].reward(t, k) = raw[f].profit(t, k) / (usual * v * std::sqrt(g.life[u(k)]));
            }
        }
    }
    for (std::size_t f = 0; f < raw.size(); ++f) g.fund[f].end = raw[f].end;
    return g;
}

std::vector<Quarter> quarters(const OptGame& g, int first) {
    std::vector<Quarter> q;
    const auto number = [&](int t) { return g.date[u(t)] / 10000 * 4 + (g.date[u(t)] / 100 % 100 - 1) / 3; };
    for (int t = std::max(first, 1); t < g.T;) {
        int to = t + 1;
        while (to < g.T && number(to) == number(t)) ++to;
        q.push_back({t - 1, t, to});
        t = to;
    }
    return q;
}

std::vector<Mat> opt_sizes(const OptGame& g, const std::vector<Mat>& rating, int first) {
    std::vector<Mat> w(g.fund.size(), Mat(g.T, g.M, 0.0));
    const std::size_t M = u(g.M);
    for (const Quarter& q : quarters(g, first)) {
        std::vector<double> C(M * M, 0.0);
        for (std::size_t a = 0; a < M; ++a)
            for (std::size_t b = 0; b <= a; ++b) {
                const int i = static_cast<int>(a), j = static_cast<int>(b);
                double ab = 0, aa = 0, bb = 0;
                for (const OptFund& f : g.fund) for (int t = f.first; t < q.fit; ++t) if (g.known(f, t, i, q.fit) && g.known(f, t, j, q.fit)) {
                    const double x = f.reward(t, i), y = f.reward(t, j);
                    ab += x * y; aa += x * x; bb += y * y;
                }
                C[a * M + b] = C[b * M + a] = a == b ? 1.0 : aa > 0 && bb > 0 ? 0.8 * ab / std::sqrt(aa * bb) : 0.8;      // 0.8: likeness is never known well
            }
        for (std::size_t f = 0; f < w.size(); ++f)
            for (int t = q.from; t < q.to; ++t) {
                Vec r(M, 0.0), v(M, 0.0);
                bool any = false;
                for (std::size_t k = 0; k < M; ++k) if (const double y = rating[f](t, static_cast<int>(k)); has(y) && has(g.fund[f].unit(t, static_cast<int>(k)))) { r[k] = y / std::sqrt(g.life[k]); any |= y > 0; }
                if (!any) continue;
                for (int round = 0; round < 200; ++round) {                          // one structure after the other, until nothing moves
                    double moved = 0;
                    for (std::size_t k = 0; k < M; ++k) {
                        double other = 0;
                        for (std::size_t j = 0; j < M; ++j) if (j != k) other += C[k * M + j] * v[j];
                        const double best = clip(r[k] - other, 0.0, 2.0);
                        moved = std::max(moved, std::fabs(best - v[k]));
                        v[k] = best;
                    }
                    if (moved < 1e-9) break;
                }
                double risk = 0;
                for (std::size_t a = 0; a < M; ++a) for (std::size_t b = 0; b < M; ++b) risk += v[a] * v[b] * C[a * M + b];
                const double by = risk > 1.5 * 1.5 ? 1.5 / std::sqrt(risk) : 1.0;
                for (std::size_t k = 0; k < M; ++k) w[f](t, static_cast<int>(k)) = by * v[k];
            }
    }
    return w;
}

OptBook opt_book(const OptGame& g, const std::vector<Mat>& sizes, const OptCfg& cfg, int first) {
    OptBook b;
    b.net.assign(u(g.T), kNaN); b.cost = b.size = b.net;
    std::vector<OptResult> r(g.fund.size());
    std::vector<int> from(g.fund.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (std::size_t i = 0; i < r.size(); ++i) {
        const OptFund& f = g.fund[i];
        from[i] = std::max(first, f.first + 252);
        if (from[i] >= g.T) continue;
        Mat gear(f.chain->T, g.M, 0.0);
        for (int t = from[i]; t + cfg.lag < g.T; ++t) for (int k = 0; k < g.M; ++k) if (const double w = sizes[i](t, k); w > 0 && has(f.unit(t, k))) gear(t + cfg.lag - f.first, k) = std::min(w, 2.0) * f.unit(t, k);
        OptCfg c = cfg;
        c.report = false;
        r[i] = run_options(*f.smile, g.menu, c, from[i] - f.first, f.chain->T, &gear);
    }
    for (int t = first; t < g.T; ++t) {
        double x = 0, c = 0, s = 0; int n = 0;
        for (std::size_t i = 0; i < r.size(); ++i) if (t >= from[i]) {
            ++n; x += r[i].excess[u(t - g.fund[i].first)]; c += r[i].cost[u(t - g.fund[i].first)];
            for (int k = 0; k < g.M; ++k) s += has(sizes[i](t, k)) ? sizes[i](t, k) : 0.0;
        }
        if (n) { b.net[u(t)] = x / n; b.cost[u(t)] = c / n; b.size[u(t)] = s / n; }
    }
    for (const OptResult& x : r) b.deals += static_cast<int>(x.trades.size());
    return b;
}

const std::vector<OptTrader>& opt_traders() {
    static const std::vector<OptTrader> list = [] { std::vector<OptTrader> a; add_opt_plain(a); add_opt_price(a); return a; }();
    return list;
}
const OptTrader& opt_trader(const std::string& name) {
    for (const OptTrader& a : opt_traders()) if (a.name == name) return a;
    throw std::runtime_error("no option trader named " + name);
}

namespace {

// ---------------------------------------------------------------- the yardsticks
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
    a.push_back({"sell_all", "human", "four ways of selling options, all the time", [=](const OptGame& g, const OptTraderCfg&) { return always(g, kSellers, every); }, true});
    a.push_back({"sell_calm", "human", "the same, only when options cost more than the fund moved and the near term is not the dearest", [](const OptGame& g, const OptTraderCfg&) {
        const int p = input(g, "premium"), v = input(g, "vix_term");
        return always(g, kSellers, [=](const OptFund& f, int t) { return f.x(t, p) > 0 && f.x(t, v) > (90.0 - 100.0) / 8.0; });
    }, true});
    a.push_back({"memory", "learner", "rates every structure by the average of its past deals, whatever the day looks like", memory});
}

}  // namespace cme::opt

namespace cme {
namespace {

using namespace opt;

Mat monthly(const std::vector<int>& date, const std::vector<Vec>& x, int from, int to) {
    std::vector<Vec> rows;
    for (int t = from; t < to; ++t) {
        if (t == from || date[static_cast<std::size_t>(t)] / 100 != date[static_cast<std::size_t>(t) - 1] / 100) rows.push_back(Vec(x.size(), 0.0));
        for (std::size_t k = 0; k < x.size(); ++k) rows.back()[k] += x[k][static_cast<std::size_t>(t)];
    }
    Mat m(static_cast<int>(rows.size()), static_cast<int>(x.size()));
    for (int i = 0; i < m.T; ++i) for (int k = 0; k < m.N; ++k) m(i, k) = rows[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)];
    return m;
}

// Equal risk for the matches: every day divided by the volatility of the trader's own life so far (at least a quarter, known the day before).
Vec even(const Vec& x, int from, int to) {
    Vec y(x.size(), 0.0);
    double q = 0; int n = 0;
    for (int t = from; t < to; ++t) {
        const double r = x[static_cast<std::size_t>(t)];
        if (n >= 63 && q > 0) y[static_cast<std::size_t>(t)] = r / std::sqrt(q / n) * 0.10 / std::sqrt(kDaysPerYear);
        q += r * r; ++n;
    }
    return y;
}

}  // namespace

int cmd_optleague(Args& a) {
    const std::vector<std::string> stems = split(a.str("chains", "data/cme/options/SPY_dev,data/cme/options/QQQ_dev,data/cme/options/IWM_dev"));
    const std::string which = a.str("traders", "all"), out = a.str("out", ""), cache = a.str("deals", "");
    const int from = a.integer("from", 20110101), splitday = a.integer("split", 20150101), cut = a.integer("canary", 0);
    OptTraderCfg tc;
    tc.seed = static_cast<std::uint64_t>(a.integer("seed", 1));
    tc.quick = a.flag("quick");
    OptCfg cfg;
    cfg.cost = a.num("cost", cfg.cost);
    cfg.lag = a.integer("lag", cfg.lag);
    if (cfg.lag < 1) throw std::runtime_error("--lag must be at least 1");
    a.done();
    std::vector<const OptTrader*> list;
    if (which == "all") for (const auto& x : opt_traders()) list.push_back(&x);
    else for (const auto& n : split(which)) list.push_back(&opt_trader(n));

    const auto clock = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const double t0 = clock();
    std::vector<Chain> chains;
    for (const auto& s : stems) chains.push_back(Chain::load(s));
    std::vector<Chain> junk;
    if (cut) for (const Chain& c : chains) { const int r = c.row_from(cut); junk.push_back(c.scrambled_after(std::min(r, c.T - 1), 7)); }
    OptCfg deal = cfg;                                                               // learning always sees the normal costs
    deal.cost = OptCfg().cost;
    const OptGame g = make_game(std::move(chains), deal, cache);
    std::printf("%zu funds, %d days %d .. %d, %d structures, %d inputs (%.0f s)\n", g.fund.size(), g.T, g.date.front(), g.date.back(), g.M, g.K, clock() - t0);
    tc.first = g.row_from(from);
    const int m = std::clamp(g.row_from(splitday), tc.first, g.T);
    if (g.T - tc.first < 252) throw std::runtime_error("too few days to trade");
    OptGame z;
    if (cut) z = make_game(std::move(junk), deal);

    int bad = 0;
    std::vector<std::string> names;
    std::vector<Vec> net, level;
    std::printf("%-14s %-8s | %6s %6s | %6s %5s %6s %6s %7s %6s | %6s %6s %6s %6s %5s\n", "trader", "kind", "to", "after", "all", "t", "year%", "vol%", "worst%", "fall%", "size", "cost%", "deals", "sec", "");
    for (const OptTrader* x : list) {
        const double t1 = clock();
        const std::vector<Mat> say = x->trade(g, tc);
        const std::vector<Mat> w = x->sizes ? say : opt_sizes(g, say, tc.first);
        const double sec = clock() - t1;
        if (cut) {
            const std::vector<Mat> say2 = x->trade(z, tc), w2 = x->sizes ? say2 : opt_sizes(z, say2, tc.first);
            const std::size_t rows = static_cast<std::size_t>(g.row_from(cut)) + 1;
            bool same = true, reacts = false;
            for (std::size_t f = 0; f < w.size(); ++f) for (const auto* p : {&say, &w}) {
                const Mat &u1 = (*p)[f], &u2 = (p == &say ? say2 : w2)[f];
                same &= std::memcmp(u1.a.data(), u2.a.data(), rows * static_cast<std::size_t>(g.M) * sizeof(double)) == 0;
                reacts |= std::memcmp(u1.a.data(), u2.a.data(), u1.a.size() * sizeof(double)) != 0;
            }
            bad += !same;
            std::printf("canary %-14s %s%s\n", x->name.c_str(), same ? "ok" : "LOOK-AHEAD", reacts ? "" : " (does not react to the junk at all)");
        }
        OptBook b = opt_book(g, w, cfg, tc.first);
        const auto part = [&](int p, int q) { return perf(b.net.data() + p, q - p); };
        const Perf p1 = part(tc.first, m), p2 = part(m, g.T), p = part(tc.first, g.T);
        double cost = 0, size = 0;
        for (int t = tc.first; t < g.T; ++t) { cost += b.cost[static_cast<std::size_t>(t)]; size += b.size[static_cast<std::size_t>(t)]; }
        std::printf("%-14s %-8s | %6.2f %6.2f | %6.2f %5.1f %6.1f %6.1f %7.1f %6.1f | %6.2f %6.2f %6d %6.1f\n", x->name.c_str(), x->kind.c_str(), p1.sharpe, p2.sharpe, p.sharpe, p.t_stat, 100 * p.mean, 100 * p.vol,
                    100 * p.worst_day, 100 * p.max_dd, size / (g.T - tc.first), 100 * cost * kDaysPerYear / (g.T - tc.first), b.deals, sec);
        std::fflush(stdout);
        names.push_back(x->name);
        level.push_back(even(b.net, tc.first, g.T));
        net.push_back(std::move(b.net));
    }
    if (list.size() > 1) {
        const Mat months = monthly(g.date, level, tc.first, g.T), elo = elo_path(months);
        Mat days(g.T - tc.first, static_cast<int>(net.size()));
        for (int t = 0; t < days.T; ++t) for (int k = 0; k < days.N; ++k) days(t, k) = net[static_cast<std::size_t>(k)][static_cast<std::size_t>(t + tc.first)];
        const Vec luck = stepdown_pvalues(days, 2000, 20.0, 5);
        std::vector<std::size_t> order(names.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::stable_sort(order.begin(), order.end(), [&](std::size_t p, std::size_t q) { return elo(elo.T - 1, static_cast<int>(p)) > elo(elo.T - 1, static_cast<int>(q)); });
        std::printf("\nMonthly matches at equal risk: Elo, months won, chance that the profit is luck (all traders together), Sharpe ratio against the first in the list\n");
        for (std::size_t i : order) {
            double won = 0;
            const int k = static_cast<int>(i);
            for (int r = 0; r < months.T; ++r) for (int j = 0; j < months.N; ++j) if (j != k) won += months(r, k) > months(r, j) ? 1.0 : months(r, k) == months(r, j) ? 0.5 : 0.0;
            const BootDiff d = boot_sharpe_diff(net[i].data() + tc.first, net[order[0]].data() + tc.first, g.T - tc.first, 2000, 20.0, 12);
            std::printf("%-14s %5.0f %5.0f%% %7.3f %7.2f (%.2f .. %.2f)\n", names[i].c_str(), elo(elo.T - 1, k), 100 * won / (months.T * (months.N - 1)), luck[i], d.diff, d.lo, d.hi);
        }
    }
    if (!out.empty()) {
        std::vector<const Vec*> cols;
        for (const Vec& v : net) cols.push_back(&v);
        write_series(out + ".csv", g.date, tc.first, g.T, names, cols);
    }
    return bad ? 1 : 0;
}

}  // namespace cme
