// test_gaps.cpp -- small places that a planted fault passed unnoticed.
#include "arena.hpp"
#include "check.hpp"
#include "opt_math.hpp"
#include "opt_sim.hpp"

namespace cme::test {

using namespace cme::opt;

void small_gaps() {
    {   // A panel that ends on the day of a roll cannot know of it: the flag shows only in the next session.
        const Panel p = market(200, 20040105, 3);
        int rolls = 0;
        for (int t = 1; t < p.T; ++t) for (int j = 0; j < p.N; ++j) if (p.roll(t, j) == 1.0) { ++rolls; at = std::to_string(t); CHECK(p.head(t + 1).roll(t, j) == 0.0 && (t + 1 == p.T || p.head(t + 2).roll(t, j) == 1.0)); }
        CHECK(rolls > 10);
        at = "";
    }
    {   // What the report says about the risk of a sold put and its shares: by changing price, volatility and time by hand.
        const Chain c = made_up(40, 12);
        const Smile s(c);
        const std::vector<Spec> k = read_specs("a: stock=0.5 legs=-1P:d30 dte=30");
        const OptResult r = run_options(s, k, OptCfg{}, 0, c.T);
        const auto leg = pick_legs(s, k[0], 0);
        CHECK(leg.size() == 1 && r.trades[0].from == 0);
        const Picked& o = leg[0];
        const double close = c.col("close")[0], e = r.equity[0], shares = r.trades[0].shares, years = (o.last - c.day[0]) / 365.0, vol = o.sd / std::sqrt(years);
        const auto value = [&](double up, double more, double days) { const double y = years - days / 365.0; return -shares * black(o.F * (1.0 + up), o.K, (vol + more) * std::sqrt(y), o.D, true); };
        NEAR(r.delta[0], 0.5 + (value(1e-5, 0, 0) - value(-1e-5, 0, 0)) / 2e-5 / e * (close / (o.F * o.D)), 5e-4);      // half of the money less today's costs is in shares
        NEAR(r.vega[0], (value(0, 1e-5, 0) - value(0, -1e-5, 0)) / 2e-5 * 0.01 / e, 1e-8);
        NEAR(r.theta[0], (value(0, 0, 1) - value(0, 0, 0)) / e, 1e-10);
        CHECK(r.vega[0] < -1e-4 && r.theta[0] > 1e-5);
    }
    {   // The council by merit: the average of its members by the weights it names, and the error of a difference of two Sharpe ratios.
        const Panel p = market(1200, 20040105, 5);
        const Derived d = derive(p);
        const Ctx c{p, d};
        const Mat a = forecast(rule("ewmac_16"), c), b = forecast(rule("carry_60"), c);
        const Vec x = returns(p.T, 3, 0.0006), y = returns(p.T, 4, -0.0002);
        Mat w, want(p.T, p.N);
        const Mat got = council_merit(c, {&a, &b}, {&x, &y}, 2.0, &w);
        for (int t = 0; t < p.T; ++t) for (int j = 0; j < p.N; ++j) {
            const double u = has(a(t, j)) ? w(t, 0) : 0.0, v = has(b(t, j)) ? w(t, 1) : 0.0;
            if (u + v > 0.0) want(t, j) = ((u > 0.0 ? u * a(t, j) : 0.0) + (v > 0.0 ? v * b(t, j) : 0.0)) / (u + v);
        }
        scale_forecast(want, d);
        CHECK(gap(got, want) < 1e-9 && w(p.T - 1, 0) > 0.55 && has(got(p.T - 1, 0)));
        const BootDiff q = boot_sharpe_diff(x.data(), y.data(), p.T, 2000, 10.0, 1);
        NEAR(q.se / ((q.hi - q.lo) / 3.92), 1.0, 0.08);
    }
    {   // Options dated on a holiday other than Good Friday (4 July 2014, a Friday): on the third they trade for the last time, nobody opens them any more.
        std::vector<Chain::Row> q;
        for (int t : {0, 1}) q.push_back({t, 20140704, 100000, true, 2.0, 2.0, 10, 10});
        const Chain c = Chain::make("MADE", {20140702, 20140703, 20140707, 20140708}, {"close", "dividend", "rate"}, {{100, 100, 90, 90}, Vec(4, 0.0), Vec(4, 0.0)}, q);
        const Smile s(c);
        const OptResult r = run_options(s, read_specs("p: legs=-1P:atm dte=1"), OptCfg{}, 0, c.T);
        CHECK(r.trades.size() == 1 && r.trades[0].from == 0 && r.trades[0].to == 1);
    }
}

}  // namespace cme::test
