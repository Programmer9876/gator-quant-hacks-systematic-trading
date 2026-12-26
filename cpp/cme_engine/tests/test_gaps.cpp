// test_gaps.cpp -- small places that a planted fault passed unnoticed.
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
}

}  // namespace cme::test
