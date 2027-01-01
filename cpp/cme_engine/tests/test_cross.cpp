// test_cross.cpp -- checks of the strategies across markets: baskets, books of positions, calendar, and every rule against look-ahead.
#include "check.hpp"
#include "commands.hpp"
#include "cross.hpp"

namespace cme::test {
namespace {

// All symbols the cross-market rules ask for, with moves that hang together, missing quotes and rolls; gauges cannot be traded.
Panel world(int T, int from, std::uint64_t seed, bool holidays = true) {
    const std::vector<std::pair<std::string, std::vector<std::string>>> groups = {
        {"EQUITY", {"ES", "NQ", "YM", "RTY", "EMD"}}, {"RATES", {"ZT", "ZF", "ZN", "ZB", "SR3"}}, {"FX", {"6A", "6B", "6C", "6E", "6J", "6S", "6N", "6M", "6L"}},
        {"METALS", {"GC", "SI", "HG", "PL", "PA"}}, {"ENERGY", {"CL", "NG", "RB", "HO"}}, {"GRAINS", {"ZC", "ZW", "KE", "ZS", "ZM", "ZL", "ZO"}},
        {"MEATS", {"HE", "LE", "GF", "DC"}}, {"VOL", {"VX"}}, {"GAUGE", {"_VIX", "_VIX3M", "_IRX", "_FVX", "_TNX", "_DX", "_SPX", "_HYG", "_LQD", "_IEF"}}};
    int N = 0;
    for (const auto& g : groups) N += static_cast<int>(g.second.size());
    Panel p = blank(T, N, from);
    p.date = weekdays(from, T, holidays);
    size_t u = 0;
    for (const auto& [g, list] : groups) for (const auto& s : list) { p.sym[u] = s; p.cls[u] = g; if (g == "GAUGE") p.half_spread[u] = 1e12; ++u; }
    p.index_groups();
    for (size_t k = 0; k < u; ++k) { p.fee[k] = 0.05; if (p.cls[k] != "GAUGE") p.half_spread[k] = 0.002; }       // cheap enough to be held
    Rng r(seed);
    double fear = 0.0;                                     // the VIX and its three-month brother: calm most of the time, a panic now and then
    Vec level(static_cast<size_t>(N), 100.0), wait(static_cast<size_t>(N), 0.0), slow = wait;
    for (int t = 0; t < T; ++t) {
        Vec common;
        for (int g = 0; g < p.groups; ++g) common.push_back(r.normal());
        const double world_move = r.normal();
        fear = 0.97 * fear + 0.05 * r.normal() + (t % 250 == 200 ? 1.0 : 0.0);
        for (int j = 0; j < N; ++j) {
            const auto k = static_cast<size_t>(j);
            slow[k] = 0.99 * slow[k] + 0.02 * r.normal();
            // Pulled back to 100, so that prices, yields and funds stay positive for ever.
            const double pull = 0.002 * (100.0 - level[k]), vol = t % 700 < 60 ? 2.0 : 0.8;
            wait[k] += vol * (0.4 * world_move + 0.6 * common[static_cast<size_t>(p.group[k])] + 0.6 * r.normal() + slow[k]) + pull;
            const bool quoted = t == 0 || r.uniform() >= 0.02;
            p.ok(t, j) = quoted;
            if (quoted && t) { p.chg(t, j) = wait[k]; level[k] = std::max(5.0, level[k] + wait[k]); }
            if (quoted) wait[k] = 0.0;
            if (quoted && (t + 5 * j) % 63 == 0) p.roll(t, j) = 1.0;
            if (quoted && p.sym[k].starts_with("_VIX")) level[k] = p.sym[k] == "_VIX" ? 18.0 * std::exp(fear) : 19.0 * std::exp(0.6 * fear);
            p.price(t, j) = level[k];
            p.carry(t, j) = r.uniform() < 0.3 ? kNaN : (p.sym[k] == "VX" ? 60.0 : 12.0) * (std::sin(j + t / 60.0) + 0.2 * r.normal());
        }
    }
    return p;
}

}  // namespace

void cross_calendar() {
    const std::vector<int> all = weekdays(19991227, 800);
    for (size_t i = 0; i < all.size(); ++i) {
        for (int n : {1, 2, 5}) if (i + static_cast<size_t>(n) < all.size()) {
            CHECK(weekdays_after(all[i], n) == all[i + static_cast<size_t>(n)]);
            CHECK(weekdays_between(all[i], all[i + static_cast<size_t>(n)]) == n && weekdays_between(all[i + static_cast<size_t>(n)], all[i]) == -n);
        }
        int no = 0;
        for (int q : all) no += q / 100 == all[i] / 100 && q <= all[i];
        if (all[i] >= 20000101) CHECK(weekday_number(all[i]) == no);
    }
    CHECK(weekdays_after(20180317, 1) == 20180319 && weekdays_after(20180316, 1) == 20180319);          // from a Saturday, from a Friday
    CHECK(nth_weekday(2018, 3, 4, 3) == 20180316 && nth_weekday(2018, 6, 4, 3) == 20180615 && nth_weekday(2018, 8, 2, 2) == 20180808 && nth_weekday(2017, 9, 4, 1) == 20170901);
    CHECK(weekdays_between(20180316, 20180316) == 0);
}

void cross_baskets() {
    const Panel p = world(900, 19990104, 3);
    const Derived d = derive(p);
    const Ctx c{p, d};
    const int cl = p.find("CL"), rb = p.find("RB"), ho = p.find("HO");
    for (const Ratio how : {Ratio::Contracts, Ratio::Value, Ratio::Risk}) {
        at = "ratio " + std::to_string(static_cast<int>(how));
        const Basket b = make_basket(c, {"crack", "ENERGY", {"CL", "RB", "HO"}, {-3, 2, 1}, how});
        CHECK(b.leg.size() == 3 && b.s.n > 700);
        // The same numbers the slow way: walk the calendar, value yesterday's basket at today's moves.
        std::vector<int> rows;
        for (int t = 0; t < p.T; ++t) if (p.ok(t, cl) == 1.0 && p.ok(t, rb) == 1.0 && p.ok(t, ho) == 1.0 && has(d.sig(t, cl)) && has(d.sig(t, rb)) && has(d.sig(t, ho))) rows.push_back(t);
        CHECK(rows == b.s.t);
        auto count = [&](int t, int j, double w) { return how == Ratio::Contracts ? w : w / (p.mult[static_cast<size_t>(j)] * (how == Ratio::Value ? p.price(t, j) : d.sig(t, j))); };
        double total = 0.0;
        for (size_t k = 1; k < rows.size(); ++k) {
            double gain = 0.0;
            for (const auto& [j, w] : {std::pair{cl, -3.0}, std::pair{rb, 2.0}, std::pair{ho, 1.0}}) {
                double moved = 0.0;
                for (int t = rows[k - 1] + 1; t <= rows[k]; ++t) moved += p.chg(t, j);
                gain += count(rows[k - 1], j, w) * p.mult[static_cast<size_t>(j)] * moved;
            }
            total += gain;
            NEAR(b.s.chg[k], gain, 1e-9 * (1.0 + std::fabs(gain)));
            if (k == rows.size() - 1) NEAR(b.s.adj[k], total, 1e-6 * (1.0 + std::fabs(total)));
            if (k > 60) NEAR(b.s.cumz[k] - b.s.cumz[k - 1], clip(gain / b.s.sig[k - 1], -8.0, 8.0), 1e-9);
        }
    }
    at = "";
    CHECK(make_basket(c, {"none", "X", {"CL", "NOTHING"}, {1, -1}, Ratio::Risk}).leg.empty());

    // The book: contracts of the legs keep their proportion and are left alone while the wanted size drifts by less than the slack.
    const Basket b = make_basket(c, {"crack", "ENERGY", {"CL", "RB", "HO"}, {-3, 2, 1}, Ratio::Contracts});
    Vec want(b.s.z.size(), 1.0);
    for (size_t k = 0; k < want.size(); ++k) want[k] = k % 100 < 80 ? (k / 100 % 2 ? -1.0 : 1.0) : 0.0;
    Mat o(p.T, p.N);
    Book(c, o).basket(b, want);
    int changes = 0, held = 0;
    double before = 0.0;
    for (int t = 300; t < p.T; ++t) {
        auto contracts = [&](int j) { return has(o(t, j)) ? o(t, j) / (p.mult[static_cast<size_t>(j)] * d.sig(t, j)) : 0.0; };
        const double x = contracts(cl);
        NEAR(contracts(rb), -2.0 / 3.0 * x, 1e-9 * (1e-9 + std::fabs(x))); NEAR(contracts(ho), -1.0 / 3.0 * x, 1e-9 * (1e-9 + std::fabs(x)));
        changes += std::fabs(x - before) > 1e-12; held += x != 0.0;
        before = x;
    }
    CHECK(held > 300 && changes < held / 8);

    // Simulated as positions: 3 : 2 : 1 up to the no-trade zone, and the risk that was asked for.
    SimCfg s;
    s.direct = true; s.cost_mult = 0.0;
    for (double& x : o.a) x *= kForecastAvg;
    for (size_t i = 0; i < o.a.size(); ++i) if (d.live.a[i] != 1.0) o.a[i] = kNaN;
    const SimResult r = simulate(p, d, o, s, 300, p.T);
    int seen = 0;
    for (int t = 500; t < p.T; ++t) {
        const double x = r.held(t, cl), y = r.held(t, rb), z = r.held(t, ho);
        if (x == 0.0 || y == 0.0 || z == 0.0 || p.ok(t, cl) + p.ok(t, rb) + p.ok(t, ho) < 3.0) continue;
        const double unit = s.capital * s.vol_target / std::sqrt(252.0) / (p.mult[static_cast<size_t>(cl)] * d.sig(t, cl));
        ++seen;
        if (std::fabs(y + 2.0 / 3.0 * x) > 0.5 * unit || std::fabs(z + 1.0 / 3.0 * x) > 0.5 * unit) CHECK(false);
    }
    CHECK(seen > 150);
    // One market held as one unit: the position is capital x daily risk / dollar risk of a contract from the first live day on.
    Mat one(p.T, p.N);
    int first = -1;
    for (int t = 0; t < p.T; ++t) if (d.live(t, cl) == 1.0) { one(t, cl) = 10.0; if (first < 0) first = t; }
    s.buffer = 0.0;
    const SimResult q = simulate(p, d, one, s, 0, p.T);
    int t1 = first + 1;
    while (p.ok(t1, cl) != 1.0) ++t1;
    NEAR(q.held(t1, cl) * p.mult[static_cast<size_t>(cl)] * d.sig(t1 - 1, cl) / (s.capital * s.vol_target / std::sqrt(252.0)), 1.0, 1e-9);
    const Perf f = perf(q.gross.data() + t1, p.T - t1);
    CHECK(f.vol > 0.07 && f.vol < 0.14);
}

void cross_every_rule() {
    const auto& list = cross_rules();
    std::set<std::string> names;
    for (const Rule& r : all_rules()) names.insert(r.name);
    const size_t old = names.size();
    for (const Rule& r : list) names.insert(r.name);
    CHECK(names.size() == old + list.size() && list.size() >= 60);
    CHECK(rule("vx_carry").direct && !rule("ewmac_16").direct && settings_for(rule("vx_carry"), SimCfg()).direct && !settings_for(rule("ewmac_16"), SimCfg()).direct);

    const int T = 1850;
    const Panel p = world(T, 19980101, 1);
    const Derived d = derive(p);
    std::vector<Mat> f;
    for (const Rule& r : list) f.push_back(forecast(r, Ctx{p, d}));
    for (size_t i = 0; i < list.size(); ++i) {
        at = list[i].name;
        bool fine = true;
        int spoken = 0;
        for (size_t k = 0; k < f[i].a.size(); ++k) {
            const double x = f[i].a[k];
            fine = fine && (std::isnan(x) || (std::fabs(x) <= (list[i].direct ? kDirectCap : kForecastCap) && d.live.a[k] == 1.0));
            spoken += has(x) && x != 0.0;
        }
        CHECK(fine);
        CHECK(spoken > 20);
    }
    // The future replaced by junk, and the future cut off.
    for (const int day : {1810, 1700, 1401}) {
        for (const bool junk : {true, false}) {
            const Panel q = junk ? p.scrambled_after(day, 7) : p.head(day + 1);
            const Derived dq = derive(q);
            for (size_t i = 0; i < list.size(); ++i) {
                at = list[i].name + (junk ? ", junk after row " : ", no rows after ") + std::to_string(day);
                CHECK(same_bits(f[i], forecast(list[i], Ctx{q, dq}), day + 1));
            }
        }
    }
    use_threads(4);
    const Derived d4 = derive(p);
    for (size_t i = 0; i < list.size(); ++i) { at = list[i].name + " on 4 threads"; CHECK(same_bits(f[i], forecast(list[i], Ctx{p, d4}), T)); }
    use_threads(1);
    at = "";
    // Without the gauges and the VIX future the other rules still work, and those that need them stay silent.
    const Panel nine = market(1200, 19980101, 1);
    const Derived dn = derive(nine);
    for (const Rule& r : list) { at = r.name + ", nine markets"; CHECK(!throws([&] { (void)forecast(r, Ctx{nine, dn}); })); }
}

// A market quoted in tenths and the same market quoted in whole numbers: tenths do not add up exactly in the computer, whole numbers
// do. Equal prices are common here, and no rule may trade on the last digit of a sum.
void cross_equal_prices() {
    Panel tenth = world(1400, 19980101, 11), whole = tenth;
    for (int j = 0; j < tenth.N; ++j) {
        if (tenth.cls[static_cast<size_t>(j)] == "GAUGE" || tenth.sym[static_cast<size_t>(j)] == "VX") continue;      // the VX rules know points
        double level = 1000.0;
        for (int t = 0; t < tenth.T; ++t) {
            const double step = std::round(tenth.chg(t, j));
            level = std::max(10.0, level + step);
            whole.chg(t, j) = step; whole.price(t, j) = level; whole.carry(t, j) = 10.0 * std::round(tenth.carry(t, j));
            tenth.chg(t, j) = step / 10.0; tenth.price(t, j) = level / 10.0; tenth.carry(t, j) = whole.carry(t, j) / 10.0;
        }
        whole.mult[static_cast<size_t>(j)] /= 10.0; whole.half_spread[static_cast<size_t>(j)] *= 10.0; whole.tick[static_cast<size_t>(j)] *= 10.0;
    }
    const Derived d = derive(tenth), e = derive(whole);
    CHECK(d.live.a == e.live.a);
    for (const Rule& r : cross_rules()) {
        at = r.name;
        const Mat x = forecast(r, Ctx{tenth, d}), y = forecast(r, Ctx{whole, e});
        int other = 0;
        for (size_t i = 0; i < x.a.size(); ++i) other += has(x.a[i]) != has(y.a[i]) || (has(x.a[i]) && std::fabs(x.a[i] - y.a[i]) > 1e-6);
        CHECK(other == 0);
    }
    at = "";
}

// Calendar trades are open on exactly the days they are about. No holidays here: the rules count weekdays.
void cross_timing() {
    const int T = 1500;
    const Panel p = world(T, 19980101, 5, false);
    Panel q = p;
    for (double& x : q.ok.a) x = 1.0;                      // a quote on every day, or a trade would wait for one
    const Derived d = derive(q);
    auto open = [&](const std::string& name, const std::string& sym) {
        SimCfg s = settings_for(rule(name), SimCfg());
        const SimResult r = simulate(q, d, forecast(rule(name), Ctx{q, d}), s, 0, T);
        Vec side;
        for (int t = 0; t < T; ++t) { const double x = t ? r.held(t - 1, q.find(sym)) : 0.0; side.push_back(x > 0.0 ? 1.0 : x < 0.0 ? -1.0 : 0.0); }       // what earned on day t
        return side;
    };
    const Vec expiry = open("expiry_week", "ES"), fed = open("fed_day", "ES"), month = open("bond_month_end", "ZN"), auction = open("treasury_auction", "ZN"), balance = open("rebalance_month", "ES");
    int seen[5] = {};
    for (int t = 500; t < T - 1; ++t) {
        const auto u = static_cast<size_t>(t);
        const int date = q.date[u], y = date / 10000, m = date / 100 % 100;
        const int third = nth_weekday(y, m, 4, 3);
        at = std::to_string(date);
        const bool week = date <= third && weekdays_between(date, third) <= 4;
        if (week != (expiry[u] == 1.0)) CHECK(false);
        seen[0] += week;
        int left = 0;
        for (size_t k = u + 1; k < q.date.size() && q.date[k] / 100 == date / 100; ++k) ++left;
        if (t < T - 25) { if ((left <= 4) != (month[u] == 1.0)) CHECK(false); seen[1] += left <= 4; }
        if (fed[u] == 1.0) ++seen[2];
        if (auction[u] != 0.0) { ++seen[3]; const int w = nth_weekday(y, m, 2, 2); if (m % 3 != 2 || (date <= w) != (auction[u] < 0.0)) CHECK(false); }
        const int number = weekday_number(date);
        if (balance[u] != 0.0) { ++seen[4]; if (t < T - 25 && left > 4 && number > 5) CHECK(false); }
    }
    at = "";
    CHECK(seen[0] > 200 && seen[1] > 200 && seen[2] >= 28 && seen[2] <= 40 && seen[3] > 100 && seen[4] > 200);
    // The insurance has the size that the text of the rule names.
    for (const auto& [name, word, size] : {std::tuple{"stocks_vix_hedge", "quarter", 0.25}, std::tuple{"stocks_vix_hedge_cheap", "half", 0.5}}) {
        at = name;
        const Mat f = forecast(rule(name), Ctx{q, d});
        int held = 0;
        for (int t = 0; t < T; ++t) if (has(f(t, q.find("VX"))) && has(f(t, q.find("ES")))) { ++held; NEAR(f(t, q.find("VX")) / f(t, q.find("ES")), size, 1e-12); }
        CHECK(held > 100 && rule(name).text.find(word) != std::string::npos);
    }
    at = "";
    CHECK(fed[static_cast<size_t>(q.row_from(20020319))] == 1.0 && fed[static_cast<size_t>(q.row_from(20020318))] == 0.0 && fed[static_cast<size_t>(q.row_from(20020320))] == 0.0);
}

// The same market twice, once quoted in other units: what lies between the two is rounding, no spread that could come back.
void cross_same_market_twice() {
    for (const auto& [seed, f] : {std::pair{5, 0.1}, {5, 0.01}, {6, 10.0}}) {
        at = "seed " + std::to_string(seed) + ", prices x " + std::to_string(f);
        Panel p = world(1500, 19980101, static_cast<std::uint64_t>(seed));
        const int es = p.find("ES"), nq = p.find("NQ");
        for (int t = 0; t < p.T; ++t) {
            p.price(t, nq) = f * p.price(t, es); p.chg(t, nq) = f * p.chg(t, es); p.carry(t, nq) = f * p.carry(t, es);
            p.ok(t, nq) = p.ok(t, es); p.roll(t, nq) = p.roll(t, es);
        }
        const auto a = static_cast<size_t>(es), b = static_cast<size_t>(nq);
        p.mult[b] = p.mult[a] / f; p.half_spread[b] = f * p.half_spread[a]; p.fee[b] = p.fee[a];
        const Derived d = derive(p);
        const Mat x = forecast(rule("computer_pairs"), Ctx{p, d});
        int against = 0;
        for (int t = 0; t < p.T; ++t) against += x(t, es) * x(t, nq) < 0.0;
        CHECK(against == 0);
    }
    at.clear();
}

// The look-ahead test itself: rules with a small look into the future must be caught, honest ones must pass.
void cross_planted_peeks() {
    const Panel p = world(1850, 19980101, 1);
    const int es = p.find("ES");
    using One = std::function<double(const Ctx&, int)>;
    auto planted = [&](const std::string& name, const One& f) {
        return Rule{name, "planted", "", [f, es](const Ctx& c, Mat& o) { for (int t = 0; t < c.p.T; ++t) o(t, es) = f(c, t); }, true};
    };
    auto day = [](const Ctx& c, int t) { return c.p.date[static_cast<size_t>(std::min(t, c.p.T - 1))]; };
    auto up = [es](const Ctx& c, int t) { return t < c.p.T && c.p.chg(t, es) > 0.0 ? 1.0 : -1.0; };
    const std::vector<Rule> peeks = {
        planted("the day after tomorrow", [=](const Ctx& c, int t) { return up(c, t + 2); }),
        planted("a millionth of tomorrow", [=](const Ctx& c, int t) { return 1.0 + 1e-6 * up(c, t + 1); }),
        planted("only on one day a month", [=](const Ctx& c, int t) { return weekday_number(day(c, t)) == 10 ? up(c, t + 2) : kNaN; }),
        planted("no quote tomorrow", [=](const Ctx& c, int t) { return t + 1 < c.p.T && c.p.ok(t + 1, es) == 0.0 ? kNaN : 1.0; }),
        planted("last session of the month", [=](const Ctx& c, int t) { return day(c, t + 1) / 100 != day(c, t) / 100 ? 1.0 : kNaN; }),
        planted("end of the data", [=](const Ctx& c, int t) { return t < c.p.T - 100 ? 1.0 : kNaN; }),
        planted("roll of tonight", [=](const Ctx& c, int t) { return c.p.roll(t, es) == 1.0 ? kNaN : 1.0; })};
    for (const Rule& r : peeks) { at = r.name; CHECK(look_ahead(p, {&r}, 3, 12, 1, SimCfg()) > 0); }
    const Rule honest = planted("yesterday", [=](const Ctx& c, int t) { return up(c, t) + (weekday_number(day(c, t)) == 10 ? 1.0 : 0.0); });
    at = "honest rules";
    CHECK(look_ahead(p, {&honest, &rule("fed_day"), &rule("spread_carry"), &rule("ewmac_16")}, 3, 12, 1, SimCfg()) == 0);
    at = "";
}

}  // namespace cme::test
