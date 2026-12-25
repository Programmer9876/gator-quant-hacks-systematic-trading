// test_genes.cpp -- the formula writer: it finds a planted formula, and little in noise. (The look-ahead checks are in every_trader.)
#include "check.hpp"
#include "genes.hpp"

namespace cme::test {
namespace {

// Twelve markets without costs. With `edge`, a market goes up for weeks after the average of its group has fallen for a month, and the
// other way round; no classic rule trades that.
Panel planted(double edge, std::uint64_t seed) {
    Panel p = blank(3000, 12, 19990104);
    for (int j = 0; j < 12; ++j) p.cls[static_cast<size_t>(j)] = j < 4 ? "EQUITY" : j < 8 ? "RATES" : "METALS";
    p.index_groups();
    p.fee = Vec(12, 1e-6); p.half_spread = Vec(12, 1e-6);
    Rng r(seed);
    for (int t = 1; t < p.T; ++t) for (int j = 0; j < 12; ++j) {
        double past = 0.0;
        for (int i = std::max(1, t - 22); i <= t - 2; ++i) for (int q = j / 4 * 4; q < j / 4 * 4 + 4; ++q) past += p.chg(i, q) / 4.0;
        p.chg(t, j) = r.normal() - edge * clip(past / std::sqrt(21.0 / 4.0), -2.0, 2.0);
        p.price(t, j) = p.price(t - 1, j) + p.chg(t, j);
    }
    for (double& x : p.price.a) x += 1000.0;
    return p;
}

double earned(const Panel& p, Vote v, std::vector<Voter>* log) {
    const Derived d = derive(p);
    const Ctx c{p, d};
    AgentCfg g;
    g.first_year = 2003;
    GenesCfg k;
    k.pool = 1500; k.people = 100; k.rounds = 2; k.keep = 20;
    const Mat f = finished({"x", "", "", [&](const Ctx& x, const AgentCfg& q) { return genes(x, q, k, v, log); }}, c, g);
    const int f0 = p.row_from(20030101);
    return sharpe(simulate(p, d, f, league_rules(), f0, p.T).net.data() + f0, p.T - f0);
}

}  // namespace

void formula_writer() {
    THROWS(vote_named("nobody"));
    const Panel good = planted(0.08, 5), noise = planted(0.0, 6);
    for (const char* n : {"random", "evolved", "fresh", "strict", "crowd", "rest", "broad"}) {
        at = n;
        std::vector<Voter> log;
        CHECK(earned(good, vote_named(n), &log) > 0.8);
        CHECK(log.empty() == (at == "crowd" || at == "rest"));
        const double s = earned(noise, vote_named(n), nullptr);
        CHECK(std::isnan(s) || std::fabs(s) < 1.0);          // eight years of luck: standard error 0.35
    }
    at = "";
    // Years without enough weeks to judge anything change nothing: the first year with voters breeds twice as long, whenever the calendar begins.
    {
        const Panel p = planted(0.08, 5);
        const Derived d = derive(p);
        GenesCfg k;
        k.pool = 300; k.people = 40; k.rounds = 1; k.keep = 10;
        std::vector<Voter> log;
        AgentCfg early, late;
        early.first_year = 1990;
        const Mat f = genes(Ctx{p, d}, early, k, Vote::Evolved, &log);
        CHECK(!log.empty() && log.front().year > d.year.front() + 1);
        late.first_year = log.front().year;
        CHECK(same_bits(f, genes(Ctx{p, d}, late, k, Vote::Evolved), p.T));
    }
}

}  // namespace cme::test
