// genes_command.cpp -- the formula writer with all its settings, and the whole procedure traded under the league's rules.
#include "commands.hpp"
#include "genes.hpp"

namespace cme {

int cmd_genes(Args& a) {
    const Panel p = Panel::load(a.str("panel", "data/cme/cross_dev"));
    const auto votes = split(a.str("votes", "random,evolved,fresh,strict,crowd,rest,broad"));
    const std::string out = a.str("out", "");
    const int from = a.integer("from", 19900101);
    AgentCfg g;
    g.seed = static_cast<std::uint64_t>(a.integer("seed", 1));
    g.first_year = from / 10000;
    GenesCfg k;
    k.pool = a.integer("pool", k.pool); k.people = a.integer("people", k.people); k.rounds = a.integer("rounds", k.rounds); k.keep = a.integer("keep", k.keep);
    k.node_price = a.num("node-price", k.node_price); k.alike = a.num("alike", k.alike);
    SimCfg s = league_rules();
    s.cost_mult = a.num("cost", 1.0); s.lag = a.integer("lag", 1);
    const std::string more = a.str("also", "human_mix,human_trend");     // traders without training, for comparison
    a.done();
    check_settings(s);
    if (k.pool < 1 || k.people < 2 || k.rounds < 0 || k.keep < 1) throw std::runtime_error("genes: --pool, --people, --rounds or --keep makes no sense");
    const Derived d = derive(p);
    const Ctx c{p, d};
    const int f0 = p.row_from(from);
    const Mat mix = finished(agent("human_mix"), c, g);
    std::vector<std::string> names;
    std::vector<Vec> nets;
    auto trade = [&](const std::string& name, const Mat& f) {
        const SimResult r = simulate(p, d, f, s, f0, p.T);
        const Perf q = perf(r.net.data() + f0, p.T - f0);
        std::printf("%-26s net Sharpe %5.2f (t %5.2f)  gross %5.2f  vol %4.1f%%  drawdown %4.1f%%  trades %5.1f\n", name.c_str(), q.sharpe, q.t_stat, sharpe(r.gross.data() + f0, p.T - f0), 100 * q.vol, 100 * q.max_dd, r.turnover);
        std::fflush(stdout);
        names.push_back(name); nets.push_back(r.net);
    };
    for (const auto& n : split(more)) trade(n, finished(agent(n), c, g));
    for (const auto& n : votes) {
        std::vector<Voter> log;
        const Vote v = vote_named(n);
        const Mat f = finished({n, "", "", [&](const Ctx& x, const AgentCfg& q) { return genes(x, q, k, v, &log); }}, c, g);
        trade("formulas_" + n, f);
        trade("mix_and_" + n, blend({&mix, &f}, c));
        if (!out.empty()) {
            write_forecast(out + "_formulas_" + n + ".forecast", f, p, "seed " + std::to_string(g.seed) + ", every 1, from " + std::to_string(g.first_year));
            std::ofstream o = open_out(out + "_" + n + "_voters.txt");
            for (const Voter& q : log) { char w[64]; std::snprintf(w, sizeof w, "%d %6.3f %+.0f  ", q.year, q.score, q.sign); o << w << q.text << '\n'; }
            finish(o, out + "_" + n + "_voters.txt");
        }
    }
    if (!out.empty()) {
        std::vector<const Vec*> q;
        for (const Vec& x : nets) q.push_back(&x);
        write_series(out + "_net.csv", p.date, f0, p.T, names, q);
    }
    return 0;
}

}  // namespace cme
