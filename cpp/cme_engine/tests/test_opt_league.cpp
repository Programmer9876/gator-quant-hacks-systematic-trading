// test_opt_league.cpp -- checks of the contest between the option traders: deals by hand, who may know what and when, sizes, the account.
#include "check.hpp"
#include "opt_league.hpp"

namespace cme::test {

using namespace cme::opt;

namespace {

constexpr int kDays = 420, kLate = 40;                 // the second fund starts 40 days after the first

size_t z(int i) { return static_cast<size_t>(i); }
std::vector<Chain> two(std::uint64_t seed) {
    std::vector<Chain> c;
    c.push_back(made_up(kDays, seed));
    c.push_back(made_up(kDays - kLate, seed + 1, {.from = c[0].date[z(kLate)]}));
    return c;
}
int which(const OptGame& g, const std::string& name) {
    for (int k = 0; k < g.M; ++k) if (g.menu[z(k)].name == name) return k;
    throw std::runtime_error(name);
}

// One deal the long way round: the structure in an account of its own, opened on row s and never again.
struct Deal { double profit = kNaN; int end = -1; Trade trade; };
Deal deal(const Smile& s, Spec k, const OptCfg& cfg, int row) {
    k.ladder = 1;
    Mat gear(s.chain.T, 1, 0.0);
    gear(row, 0) = 1.0;
    const OptResult r = run_options(s, {k}, cfg, row, s.chain.T, &gear);
    Deal d;
    if (r.trades.empty() || r.trades[0].to < 0) return d;
    d.trade = r.trades[0]; d.end = d.trade.to; d.profit = 0;
    for (int t = row; t <= d.end; ++t) d.profit += r.excess[z(t)];
    return d;
}

bool same_game(const OptGame& a, const OptGame& b) {
    for (size_t f = 0; f < a.fund.size(); ++f)
        if (!same_bits(a.fund[f].x, b.fund[f].x, a.T) || !same_bits(a.fund[f].reward, b.fund[f].reward, a.T) || !same_bits(a.fund[f].unit, b.fund[f].unit, a.T) || a.fund[f].end != b.fund[f].end) return false;
    return true;
}

}  // namespace

void league_deals() {
    // One fund without interest: what a sold put earns can be read off the quotes.
    const Chain c = made_up(kDays, 21, {.rate = 0.0});
    std::vector<Chain> one;
    one.push_back(c);
    const OptCfg cfg;
    const OptGame g = make_game(one, cfg);
    CHECK(g.T == kDays && g.fund.size() == 1 && g.M == 17 && g.K == static_cast<int>(g.inputs.size()) && g.fund[0].first == 0);
    const OptFund& f = g.fund[0];
    const Smile s(c);
    const Vec& close = c.col("close");
    const int put = which(g, "sell_put");
    int seen = 0;
    for (int t = 5; t < kDays - 60; t += 9) {
        const int row = t + 1;                                                       // decided at the close of t, sold at the close of t + 1
        const double S = close[z(row)];
        if (std::fabs(S - std::floor(S) - 0.5) < 0.006) continue;                    // two strikes equally near
        const Expiry* e = nullptr;
        for (const Expiry& x : c.expiries(row)) if (!e || std::abs(x.last - c.day[z(row)] - 30) < std::abs(e->last - c.day[z(row)] - 30)) e = &x;
        const int K = static_cast<int>(std::lround(S));
        int over = row;
        while (!c.last_day(over, e->last)) ++over;
        const Deal d = deal(s, g.menu[z(put)], cfg, row);
        at = "day " + std::to_string(t);
        CHECK(d.end == over && g.end_row(f, t, put) == over && d.trade.why == 'e');
        const double owed = std::max(K - close[z(over)], 0.0);                       // whoever has to take the shares sells them again: 0.005 each
        const double want = (c.bid(c.find(row, e->ymd, true, K * 1000)) - 0.0065 - owed - (owed > 0 ? 0.005 : 0.0)) / S;
        NEAR(d.trade.pnl / d.trade.equity, want, 1e-12);
        NEAR(d.profit, want, 0.02 * std::fabs(want) + 0.004);                        // daily returns added up are not quite the whole
        ++seen;
    }
    CHECK(seen > 30);
    // The unit and the reward by their definition, for a structure without and one with a hedge.
    const Vec iv = signal(s, "iv");
    for (const char* name : {"sell_put_week", "straddle_h"}) {
        const int k = which(g, name);
        std::vector<Deal> all(z(kDays));
        for (int t = 0; t + 1 < kDays; ++t) all[z(t)] = deal(s, g.menu[z(k)], cfg, t + 1);
        const double life = (g.menu[z(k)].dte - g.menu[z(k)].exit) / 365.0;
        for (int t : {120, 300, 340, 380, 419}) {
            at = std::string(name) + " day " + std::to_string(t);
            double sum = 0;
            int n = 0;
            for (int d = 0; d < kDays; ++d) if (all[z(d)].end >= 0 && all[z(d)].end <= t && has(iv[z(d)])) { sum += std::pow(all[z(d)].profit / (iv[z(d)] / 100 * std::sqrt(life)), 2); ++n; }
            if (n < 250) { CHECK(!has(f.unit(t, k)) && !has(f.reward(t, k))); continue; }
            const double usual = std::sqrt(sum / n);
            NEAR(f.unit(t, k), 0.10 / (usual * iv[z(t)] / 100), 1e-9);
            NEAR(f.reward(t, k), all[z(t)].profit / (usual * iv[z(t)] / 100 * std::sqrt(life)), 1e-9);
        }
        for (int t = 0; t < kDays; ++t) if (g.end_row(f, t, k) != (all[z(t)].end >= 0 ? all[z(t)].end : kDays)) { at = std::string(name) + " end " + std::to_string(t); CHECK(false); }
    }
    at = "";
    {   // The price more than doubles in a day: a call sold on all the money loses it all. That deal is over, and it is the one to learn from.
        std::vector<Chain> wild;
        wild.push_back(made_up(500, 23, {.leap = 2.5}));
        const OptGame w = make_game(wild, cfg);
        const int call = which(w, "sell_call");
        int lost = 0;
        for (int t = 80; t < 99; ++t) { at = std::to_string(t); if (const int e = w.end_row(w.fund[0], t, call); e >= 100) { ++lost; CHECK(e == 100); } }
        CHECK(lost > 10);
        at = "";
    }
}

void league_timing() {
    const int cut = 330;
    const std::vector<Chain> real = two(31);
    std::vector<Chain> junk;
    junk.push_back(real[0].scrambled_after(cut, 5));
    junk.push_back(real[1].scrambled_after(cut - kLate, 6));
    const OptCfg cfg;
    const OptGame g = make_game(real, cfg), q = make_game(junk, cfg);
    CHECK(g.fund[1].first == kLate && !has(g.fund[1].x(kLate - 1, 0)) && !has(g.fund[1].reward(kLate - 1, 0)));
    size_t over = 0, after = 0;
    for (size_t f = 0; f < 2; ++f) {
        const OptFund &a = g.fund[f], &b = q.fund[f];
        at = a.name + " " + std::to_string(f);
        CHECK(same_bits(a.x, b.x, cut + 1)); CHECK(same_bits(a.unit, b.unit, cut + 1));
        CHECK(!same_bits(a.x, b.x, g.T) && !same_bits(a.unit, b.unit, g.T));         // the junk is really there
        for (int t = 0; t < g.T; ++t) for (int k = 0; k < g.M; ++k) {
            const int e = g.end_row(a, t, k), o = q.end_row(b, t, k);
            if ((e <= cut) != (o <= cut) || (e < g.T ? e <= t + 1 : has(a.reward(t, k)))) CHECK(false);
            if (e <= cut) { ++over; const double u = a.reward(t, k), v = b.reward(t, k); if (e != o || !same_bits(&u, &v, 1)) CHECK(false); }
            else if (e < g.T) { ++after; if (g.known(a, t, k, cut)) CHECK(false); }
        }
    }
    CHECK(over > 5000 && after > 1000);
    // Every trader: no row up to the cut may move when the future is replaced. One that reads its results before the deals are over is caught.
    OptTraderCfg tc;
    tc.first = 280; tc.quick = true;
    const auto honest = [&](const OptTrader& x) {
        const std::vector<Mat> a = x.trade(g, tc), b = x.trade(q, tc);
        if (a.size() != 2 || b.size() != 2) return false;
        for (size_t f = 0; f < 2; ++f) if (a[f].T != g.T || a[f].N != g.M || !same_bits(a[f], b[f], cut + 1)) return false;
        const std::vector<Mat> v = x.sizes ? a : opt_sizes(g, a, tc.first), w = x.sizes ? b : opt_sizes(q, b, tc.first);
        for (size_t f = 0; f < 2; ++f) {
            if (!same_bits(v[f], w[f], cut + 1)) return false;
            for (double y : v[f].a) if (!(y >= 0 && y <= 2)) return false;
        }
        return true;
    };
    for (const OptTrader& x : opt_traders()) {
        at = x.name;
        CHECK(honest(x));
        const std::vector<Mat> a = x.trade(g, tc), b = x.trade(g, tc);
        for (size_t f = 0; f < 2; ++f) CHECK(same_bits(a[f], b[f], g.T));
    }
    at = "cheat";
    CHECK(!honest({"cheat", "", "", [](const OptGame& h, const OptTraderCfg&) { return std::vector<Mat>{h.fund[0].reward, h.fund[1].reward}; }}));
    CHECK(!honest({"early", "", "", [&](const OptGame& h, const OptTraderCfg&) {     // learns from deals that end after the day it forecasts
        std::vector<Mat> m(2, Mat(h.T, h.M, 0.0));
        double sum = 0;
        for (int t = 0; t < cut; ++t) if (h.end_row(h.fund[0], t, 1) <= 400 && has(h.fund[0].reward(t, 1))) sum += h.fund[0].reward(t, 1);
        for (int t = 280; t < h.T; ++t) m[0](t, 1) = sum;
        return m;
    }}));
    at = "";
    // A third fund that starts later: nobody may notice it before its first day, not even by counting the funds.
    const int late = 345;
    std::vector<Chain> more = real;
    more.push_back(made_up(kDays - late, 33, {.from = real[0].date[z(late)]}));
    const OptGame h = make_game(more, cfg);
    CHECK(h.fund[2].first == late);
    const auto blind = [&](const OptTrader& x) {
        const std::vector<Mat> a = x.trade(g, tc), b = x.trade(h, tc);
        return b.size() == 3 && same_bits(a[0], b[0], late) && same_bits(a[1], b[1], late);
    };
    for (const OptTrader& x : opt_traders()) { at = x.name + " and the third fund"; CHECK(blind(x)); }
    CHECK(!blind({"counts", "", "", [](const OptGame& y, const OptTraderCfg&) { return std::vector<Mat>(y.fund.size(), Mat(y.T, y.M, 1.0 / static_cast<double>(y.fund.size()))); }}));
    // A fund whose near term is always dearer or cheaper than elsewhere is not always under stress: "policy" looks at the change, not at the level.
    at = "policy and another usual term structure";
    OptGame moved = g;
    const int term = static_cast<int>(std::find(g.inputs.begin(), g.inputs.end(), "vix_term") - g.inputs.begin());
    for (OptFund& f : moved.fund) for (int t = 0; t < g.T; ++t) f.x(t, term) -= 1.5;
    const std::vector<Mat> usual = opt_trader("policy").trade(g, tc), other = opt_trader("policy").trade(moved, tc);
    double held = 0, far = 0;
    for (size_t f = 0; f < 2; ++f) for (size_t i = 0; i < usual[f].a.size(); ++i) { held += usual[f].a[i]; far = std::max(far, std::fabs(other[f].a[i] - usual[f].a[i])); }
    CHECK(held > 10 && far < 1e-9);
    at = "";
    // The quarters cover every day once, and a fit never sees the day it forecasts.
    const std::vector<Quarter> all = quarters(g, 100);
    CHECK(all.front().from == 100 && all.back().to == g.T);
    for (size_t i = 0; i < all.size(); ++i) {
        CHECK(all[i].fit == all[i].from - 1 && all[i].to > all[i].from && (i == 0 || all[i].from == all[i - 1].to));
        if (i) CHECK(g.date[z(all[i].from)] / 100 % 100 % 3 == 1 && g.date[z(all[i].fit)] / 100 % 100 % 3 == 0);      // January, April, ...: a new quarter
    }
    // Funds whose days differ must not be mixed.
    std::vector<Chain> off = real;
    off[1] = made_up(kDays - kLate, 32, {.from = real[0].date[z(kLate + 1)]});
    THROWS(make_game(off, cfg));
}

void league_sizes() {
    const OptGame g = make_game(two(41), OptCfg());
    const int first = 260;
    Rng r(3);
    std::vector<Mat> say(2, Mat(g.T, g.M));
    for (Mat& m : say) for (int t = first; t < g.T; ++t) for (int k = 0; k < g.M; ++k) if (r.uniform() < 0.8) m(t, k) = 0.12 * r.normal() + 0.05;
    const std::vector<Mat> w = opt_sizes(g, say, first);
    int inner = 0, full = 0, none = 0, unrated = 0;
    for (const Quarter& q : quarters(g, first)) {
        // How alike the structures are, by the definition.
        Mat C(g.M, g.M, 1.0);
        for (int a = 0; a < g.M; ++a) for (int b = 0; b < g.M; ++b) if (a != b) {
            double ab = 0, aa = 0, bb = 0;
            for (const OptFund& f : g.fund) for (int t = 0; t < g.T; ++t) if (g.end_row(f, t, a) <= q.fit && g.end_row(f, t, b) <= q.fit && has(f.reward(t, a)) && has(f.reward(t, b))) { ab += f.reward(t, a) * f.reward(t, b); aa += f.reward(t, a) * f.reward(t, a); bb += f.reward(t, b) * f.reward(t, b); }
            C(a, b) = aa > 0 && bb > 0 ? 0.8 * ab / std::sqrt(aa * bb) : 0.8;
        }
        for (size_t f = 0; f < 2; ++f) for (int t = q.from; t < q.to; t += 3) {
            at = "fund " + std::to_string(f) + " day " + std::to_string(t);
            double risk = 0;
            for (int a = 0; a < g.M; ++a) for (int b = 0; b < g.M; ++b) risk += w[f](t, a) * w[f](t, b) * C(a, b);
            CHECK(risk <= 1.5 * 1.5 + 1e-9);
            if (risk > 1.5 * 1.5 - 1e-6) { ++full; continue; }                       // cut to the most that is allowed: no longer the best point
            for (int k = 0; k < g.M; ++k) {                                          // the best sizes: no change of any of them would gain
                const double y = say[f](t, k), size = w[f](t, k);
                if (!has(y) || !has(g.fund[f].unit(t, k))) { ++unrated; CHECK(size == 0.0); continue; }                 // no opinion: not even as a hedge
                double slope = y / std::sqrt(g.life[z(k)]);
                for (int j = 0; j < g.M; ++j) slope -= C(k, j) * w[f](t, j);
                if (size == 0) { ++none; CHECK(slope < 1e-7); }
                else if (size < 2) { ++inner; NEAR(slope, 0.0, 1e-6); }
                else CHECK(slope > -1e-7);
            }
        }
    }
    CHECK(inner > 50 && none > 50 && full > 50 && unrated > 50);
    at = "no good rating";
    for (Mat& m : say) for (double& y : m.a) y = has(y) ? -std::fabs(y) : y;
    for (const Mat& m : opt_sizes(g, say, first)) CHECK(std::all_of(m.a.begin(), m.a.end(), [](double y) { return y == 0.0; }));
    at = "";
}

void league_account() {
    const std::vector<Chain> real = two(51);
    const OptCfg cfg;
    const std::string dir = std::filesystem::temp_directory_path().string() + "/opt_league_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()), file = dir + "/deals.bin";
    std::filesystem::create_directories(dir);
    const OptGame g = make_game(real, cfg, file);
    // The file with the finished deals: the same game again; with other quotes or other costs it is not believed.
    CHECK(same_game(g, make_game(real, cfg, file)));
    OptCfg dear = cfg;
    dear.cost = 2;
    CHECK(same_game(make_game(real, dear), make_game(real, dear, file)) && !same_game(g, make_game(real, dear)));
    { std::ofstream(file, std::ios::binary | std::ios::trunc) << "not a table"; }
    CHECK(same_game(g, make_game(real, cfg, file)));
    for (int day : {100, 200, 300}) {                                               // one expiry of one day quoted differently: too few deals for a sample to notice
        const Chain& a = real[0];
        std::vector<Chain::Row> rows;
        std::vector<Vec> cols;
        const std::vector<std::string> names = {"close", "dividend", "rate", "vix", "vix3m", "vvix", "skew"};
        for (const std::string& n : names) cols.push_back(a.col(n));
        for (int t = 0; t < a.T; ++t) for (const Expiry& e : a.expiries(t)) for (std::int64_t i = e.call; i < e.end; ++i)
            rows.push_back({t, e.ymd, a.strike(i), i >= e.put, a.bid(i) * (t == day && &e == &a.expiries(t)[1] ? 0.5 : 1.0), a.ask(i), 5, 5});
        const std::vector<Chain> other = {Chain::make(a.sym, a.date, names, cols, rows), real[1]};
        CHECK(same_game(make_game(other, cfg), make_game(other, cfg, file)));
        CHECK(same_game(g, make_game(real, cfg, file)));                             // puts the right file back
    }
    std::filesystem::remove_all(dir);
    use_threads(3);
    CHECK(same_game(g, make_game(real, cfg)));
    use_threads(1);

    // The account is the average of the funds; every size of day t is on from the close of day t + 1.
    const int first = 200, k = which(g, "sell_put"), j = which(g, "straddle_h");
    std::vector<Mat> size(2, Mat(g.T, g.M, 0.0));
    for (size_t f = 0; f < 2; ++f) for (int t = 0; t < g.T; ++t) { size[f](t, k) = 0.5 + 0.1 * static_cast<double>(t % 7); size[f](t, j) = t % 2 ? 3.0 : kNaN; }      // 3 counts as 2
    const OptBook b = opt_book(g, size, cfg, first);
    std::vector<Vec> net(2);
    std::vector<int> from;
    int deals = 0, limited = 0;
    for (size_t f = 0; f < 2; ++f) {
        const OptFund& x = g.fund[f];
        from.push_back(std::max(first, x.first + 252));
        Mat gear(x.chain->T, g.M, 0.0);
        for (int t = from.back(); t + 1 < g.T; ++t) {
            double all = 0;
            for (int q : {k, j}) if (const double w = size[f](t, q); has(w) && has(x.unit(t, q))) all += gear(t + 1 - x.first, q) = std::min(w, 2.0) * x.unit(t, q);
            if (all > 3) { ++limited; for (int q : {k, j}) gear(t + 1 - x.first, q) *= 3 / all; }            // at most three times the money
        }
        OptCfg most = cfg;
        most.most = kMostHeld;
        const OptResult r = run_options(*x.smile, g.menu, most, from.back() - x.first, x.chain->T, &gear);
        net[f] = r.excess; deals += static_cast<int>(r.trades.size());
        for (const Trade& t : r.trades) CHECK(t.spec == k || t.spec == j);
    }
    CHECK(b.deals == deals && deals > 40 && limited > 50);
    for (int t = 0; t < g.T; ++t) {
        double sum = 0;
        int n = 0;
        for (size_t f = 0; f < 2; ++f) if (t >= from[f]) { sum += net[f][z(t - g.fund[f].first)]; ++n; }
        if (t < first) CHECK(!has(b.net[z(t)]));
        else if (n) NEAR(b.net[z(t)], sum / n, 1e-13);
    }
    for (Mat& m : size) m = Mat(g.T, g.M, 0.0);
    const OptBook nothing = opt_book(g, size, cfg, first);
    CHECK(nothing.deals == 0);
    for (int t = 292; t < g.T; ++t) CHECK(nothing.net[z(t)] == 0.0);               // not 1e-16: from such rests came Sharpe ratios of -3.5
    CHECK(perf(nothing.net.data() + 292, g.T - 292).sharpe == 0.0);
    Vec sleeper(2000, 0.0), awake(2000, 0.0);
    Rng dice(9);
    for (int t = 0; t < 2000; ++t) { const double x = 0.01 * dice.normal(); awake[z(t)] = x; if (t >= 1500) sleeper[z(t)] = x; }
    const Vec es = opt_even(sleeper, 0, 2000), ea = opt_even(awake, 0, 2000);
    double most = 0;
    for (int t = 0; t < 2000; ++t) most = std::max(most, std::fabs(es[z(t)]));
    CHECK(most < 5 * 0.10 / std::sqrt(252.0) && es[1562] == 0 && es[1563] != 0);    // no day of more than five usual ones after the long sleep
    for (int t = 1800; t < 2000; ++t) NEAR(es[z(t)] / ea[z(t)], 1.0, 0.15);
    // One size on one day = one deal, opened the day after.
    size[0](300, k) = 1.0;
    const OptBook single = opt_book(g, size, cfg, first);
    CHECK(single.deals == 1 && std::fabs(single.net[300]) < 1e-12 && single.cost[301] > 0);
    // Without costs the same positions earn more, and a longer way from the decision to the trade changes the result.
    OptCfg free = cfg, late = cfg;
    free.cost = 0; free.fee = 0; free.stock_half = 0; late.lag = 2;
    for (size_t f = 0; f < 2; ++f) for (int t = 0; t < g.T; ++t) size[f](t, k) = 1.0 + 0.5 * (t % 3);
    const auto sum = [&](const OptCfg& c) { const OptBook x = opt_book(g, size, c, first); double y = 0; for (int t = 292; t < g.T; ++t) y += x.net[z(t)]; return y; };
    CHECK(sum(free) > sum(cfg) && sum(late) != sum(cfg));
    CHECK(opt_trader("hold").sizes); THROWS(opt_trader("nobody"));
    // No wish may be worth more than kMostHeld times the money; it is cut in proportion, and a smaller one stays as it is.
    for (Mat& m : size) std::fill(m.a.begin(), m.a.end(), 2.0);
    const OptBook full = opt_book(g, size, cfg, first);
    int cut = 0;
    for (int t = std::max(first, g.fund[0].first + 252); t < g.T; ++t) {
        double wish = 0, n = 0;
        for (size_t f = 0; f < 2; ++f) {
            double all = 0, w = 0;
            for (int i = 0; i < g.M; ++i) if (const double one = g.fund[f].unit(t, i); has(one)) { all += 2 * one; w += 2; }
            cut += all > kMostHeld;
            wish += all > kMostHeld ? w * kMostHeld / all : w; ++n;
        }
        if (t >= g.fund[1].first + 252) NEAR(full.size[z(t)], wish / n, 1e-9);
    }
    CHECK(cut > 100);
    // Wishes that change every day: each is small enough, but the old structures are still there. A straddle sold on 3 times the money loses about 3 x 30% in a jump
    // of 30%; without a limit on what is open together this account had up to 20 times its money at stake.
    for (Mat& m : size) std::fill(m.a.begin(), m.a.end(), 0.0);
    const std::vector<const char*> turn = {"sell_put_week", "straddle_week_h", "sell_put_h", "sell_put_far", "strangle", "sell_call", "sell_call_h", "straddle_h", "sell_put"};
    for (int t = 0; t < g.T; ++t) for (size_t f = 0; f < 2; ++f) size[f](t, which(g, turn[z(t) % turn.size()])) = 2.0;
    OptCfg hard = cfg;
    hard.most = kMostHeld;
    Mat gear(g.T, g.M, 0.0);
    for (int t = 292; t + 1 < g.T; ++t) for (int i = 0; i < g.M; ++i) if (has(g.fund[0].unit(t, i))) gear(t + 1, i) = std::min(size[0](t, i) * g.fund[0].unit(t, i), kMostHeld);
    const auto open = [&](const OptCfg& c) {
        const OptResult r = run_options(*g.fund[0].smile, g.menu, c, 292, g.T, &gear);
        double top = 0;
        for (int t = 292; t < g.T; ++t) {
            double n = 0;
            for (const Trade& q : r.trades) if (q.from <= t && (q.to < 0 || q.to > t)) n += q.shares;
            top = std::max(top, n * g.fund[0].chain->col("close")[z(t)] / r.equity[z(t)]);
        }
        return top;
    };
    CHECK(open(cfg) > 10 && open(hard) < 1.2 * kMostHeld);                          // a bit more only because prices move after the start
    const OptBook wild = opt_book(g, size, cfg, 292);
    const Vec one = run_options(*g.fund[0].smile, g.menu, hard, 292, g.T, &gear).excess, two_ = [&] {
        Mat second(g.fund[1].chain->T, g.M, 0.0);
        const int d = g.fund[1].first;
        for (int t = 292; t + 1 < g.T; ++t) for (int i = 0; i < g.M; ++i) if (has(g.fund[1].unit(t, i))) second(t + 1 - d, i) = std::min(size[1](t, i) * g.fund[1].unit(t, i), kMostHeld);
        return run_options(*g.fund[1].smile, g.menu, hard, 292 - d, g.T - d, &second).excess;
    }();
    for (int t = 292; t < g.T; ++t) NEAR(wild.net[z(t)], 0.5 * (one[z(t)] + two_[z(t - g.fund[1].first)]), 1e-12);
    // The weekdays left in the month do not depend on where the file ends.
    const Chain longer = real[0], shorter = made_up(300, 51);
    const Vec wl = signal(Smile(longer), "wleft"), ws = signal(Smile(shorter), "wleft");
    for (int t = 0; t < shorter.T; ++t) if (longer.date[z(t)] == shorter.date[z(t)]) CHECK(wl[z(t)] == ws[z(t)]);
    for (int t = 1; t < shorter.T; ++t) if (shorter.date[z(t)] / 100 == shorter.date[z(t) - 1] / 100) CHECK(ws[z(t)] < ws[z(t) - 1]);
}

// Funds whose options are too dear, too cheap or fair by construction: every trader that learns must find out which.
void league_learners() {
    const auto world = [](const World& w) {
        std::vector<Chain> c;
        for (std::uint64_t seed : {61, 62}) c.push_back(made_up(850, seed, w));
        return make_game(c, OptCfg());
    };
    OptTraderCfg tc;
    tc.first = 550; tc.quick = true;
    struct Score { double sharpe, sold, bought; };                                  // units of risk on average, all structures that sell or buy options
    const auto score = [&](const OptGame& g, const OptTrader& x) {
        const std::vector<Mat> say = x.trade(g, tc), w = x.sizes ? say : opt_sizes(g, say, tc.first);
        const OptBook b = opt_book(g, w, OptCfg(), tc.first);
        Score s{perf(b.net.data() + tc.first, g.T - tc.first).sharpe, 0, 0};
        for (const Mat& m : w) for (int t = tc.first; t < g.T; ++t) for (int k = 0; k < g.M; ++k) {
            const std::string& n = g.menu[z(k)].name;
            const double each = m(t, k) / (2.0 * (g.T - tc.first));
            if (n.starts_with("buy")) s.bought += each;
            else if (n.starts_with("sell") || n.starts_with("straddle") || n == "strangle") s.sold += each;
        }
        return s;
    };
    const OptGame high = world({.dear = 1.3}), low = world({.dear = 0.7}), fair = world({.fair = true}), swing = world({.swing = 0.3, .fair = true});
    for (const OptTrader& x : opt_traders()) if (x.kind != "human") {
        const Score a = score(high, x), b = score(low, x), c = score(fair, x);
        at = x.name;
        CHECK(a.sharpe > 2 && a.sold > 0.5 && a.bought < 0.1 * a.sold);
        CHECK(b.sharpe > 2 && b.bought > 0.5 && b.sold < 0.1 * b.bought);
        CHECK(c.sold + c.bought < 0.35 * std::min(a.sold, b.bought) && c.sharpe > -1);
        if (x.name != "memory") CHECK(score(swing, x).sharpe > 1);                   // dear for half a year, then cheap: today's inputs tell which
    }
    at = "";
}

// Two traders on one fund: the first one's account earns a bit every day, the other's loses the same.
void league_council() {
    const OptGame g = make_game([] { std::vector<Chain> c; c.push_back(made_up(700, 71)); return c; }(), OptCfg());
    const int first = 300;
    std::vector<Mat> a(1, Mat(g.T, g.M, 0.0)), b = a;
    const int p = which(g, "sell_put"), q = which(g, "buy_put");
    for (int t = 0; t < g.T; ++t) { a[0](t, p) = 1.0; b[0](t, q) = 0.6; b[0](t, p) = t % 2 ? 0.4 : kNaN; }              // no opinion counts as nothing held
    const std::vector<Mat> equal = opt_council(g, {&a, &b}, {}, first);
    Vec win(z(g.T), kNaN), lose = win;
    Rng r(72);
    for (int t = first; t < g.T; ++t) { const double x = 0.005 * r.normal(); win[z(t)] = 0.0005 + x; lose[z(t)] = -0.0005 + x; }
    const std::vector<Mat> merit = opt_council(g, {&a, &b}, {&win, &lose}, first);
    double most = 0, before = 0.5;
    for (int t = 0; t < g.T; ++t) {
        NEAR(equal[0](t, p), t < first ? 0.0 : t % 2 ? 0.7 : 0.5, 1e-15);
        NEAR(equal[0](t, q), t < first ? 0.0 : 0.3, 1e-15);
        const double w = 1.0 - merit[0](t, q) / 0.6;                                                                      // the first trader's voice
        if (t < first) { CHECK(merit[0](t, p) == 0.0 && merit[0](t, q) == 0.0); continue; }
        NEAR(merit[0](t, p), w + (t % 2 ? 0.4 * (1 - w) : 0.0), 1e-12);
        const bool new_month = t > first && g.date[z(t)] / 100 != g.date[z(t) - 1] / 100;
        if (!new_month || t - first <= 100) NEAR(w, before, 1e-12);                                                 // nothing moves within a month or before 100 days are over
        else {
            double s[2];
            const double keep = std::pow(0.5, 1.0 / 756.0);
            for (int i = 0; i < 2; ++i) {                                                                                 // the rule by hand, results until yesterday
                double sum = 0, sq = 0, n = 0;
                for (int j = first; j < t; ++j) { const double x = (i ? lose : win)[z(j)], c = std::pow(keep, t - 1 - j); sum += c * x; sq += c * x * x; n += c; }
                s[i] = sum / std::sqrt(sq / n) / std::sqrt(252.0);
            }
            NEAR(w, 0.1 + 0.8 / (1.0 + std::exp(2.0 * (s[1] - s[0]))), 1e-9);
        }
        before = w;
        most = std::max(most, w);
    }
    CHECK(most > 0.8 && most <= 0.9);
    for (int t = 600; t < g.T; ++t) win[z(t)] = -1.0;                                                                     // a changed future changes nothing before it
    const std::vector<Mat> other = opt_council(g, {&a, &b}, {&win, &lose}, first);
    CHECK(same_bits(other[0], merit[0], 601) && !same_bits(other[0], merit[0], g.T));
}

// The whole contest on two made-up funds: its files, its councils, and its alarm for traders that see the future.
void league_contest() {
    const auto funds = [] { std::vector<Chain> c; for (std::uint64_t seed : {81, 82}) c.push_back(made_up(760, seed, {.dear = 1.2})); return c; };
    const std::vector<Chain> c = funds();
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / ("opt_contest_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(dir);
    std::FILE* quiet = std::fopen("/dev/null", "w");
    LeagueCfg cfg;
    cfg.out = (dir / "days").string(); cfg.from = c[0].date[420]; cfg.split = c[0].date[600]; cfg.canary = c[0].date[640]; cfg.trader.quick = true;
    const std::vector<const OptTrader*> honest = {&opt_trader("hold"), &opt_trader("memory"), &opt_trader("pricer")};
    CHECK(run_league(funds(), honest, cfg, quiet) == 0);
    std::ifstream in(cfg.out + ".csv");
    std::string head, line;
    std::getline(in, head);
    CHECK(head == "date,hold,memory,pricer,council_equal,council_merit");
    int rows = 0;
    while (std::getline(in, line)) ++rows;
    CHECK(rows == 760 - 420);
    // This one rates by results that are not known yet. It is found out, and so is every council that listens to it.
    const OptTrader cheat{"cheat", "learner", "", [](const OptGame& g, const OptTraderCfg&) {
        std::vector<Mat> r;
        for (const OptFund& f : g.fund) r.push_back(f.reward);
        return r;
    }};
    cfg.out = "";
    CHECK(run_league(funds(), {&opt_trader("memory"), &cheat}, cfg, quiet) == 3);
    // A contest that is to begin before any fund has a year of days begins when the first one has: no trader is judged on missing days.
    cfg.from = 20000101; cfg.out = (dir / "early").string();
    CHECK(run_league(funds(), {&opt_trader("hold"), &opt_trader("sell_puts")}, cfg, quiet) == 0);
    std::ifstream early(cfg.out + ".csv");
    std::getline(early, head); std::getline(early, line);
    CHECK(line.starts_with(std::to_string(c[0].date[252])));
    do CHECK(line.find("nan") == std::string::npos); while (std::getline(early, line));
    cfg.out = "";
    for (int day : {20991231, c[0].date.back(), 20000101}) { cfg.canary = day; THROWS(run_league(funds(), {&opt_trader("memory")}, cfg, quiet)); }      // no junk, or none that a trader could see
    cfg.canary = 0;
    cfg.from = c[0].date[600];
    THROWS(run_league(funds(), honest, cfg, quiet));                                 // less than a year is left
    std::fclose(quiet);
    std::filesystem::remove_all(dir);
}

}  // namespace cme::test
