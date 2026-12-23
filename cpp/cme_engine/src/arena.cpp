#include "arena.hpp"

#include <algorithm>
#include <numeric>

#include "commands.hpp"

namespace cme {

Mat elo_path(const Mat& r, double k) {
    Mat e(r.T, r.N, 1500.0);
    Vec now(static_cast<std::size_t>(r.N), 1500.0);
    for (int m = 0; m < r.T; ++m) {
        const Vec old = now;
        for (int a = 0; a < r.N; ++a)
            for (int b = a + 1; b < r.N; ++b) {
                if (!has(r(m, a)) || !has(r(m, b))) continue;
                const double want = 1.0 / (1.0 + std::pow(10.0, (old[static_cast<std::size_t>(b)] - old[static_cast<std::size_t>(a)]) / 400.0));
                const double got = r(m, a) > r(m, b) ? 1.0 : r(m, a) < r(m, b) ? 0.0 : 0.5;
                now[static_cast<std::size_t>(a)] += k * (got - want);
                now[static_cast<std::size_t>(b)] -= k * (got - want);
            }
        for (int a = 0; a < r.N; ++a) e(m, a) = now[static_cast<std::size_t>(a)];
    }
    return e;
}

Mat council_equal(const Ctx& c, const std::vector<const Mat*>& f) { return blend(f, c); }

Mat council_merit(const Ctx& c, const std::vector<const Mat*>& f, const std::vector<const Vec*>& net, double eta, Mat* weights) {
    const int T = c.p.T, K = static_cast<int>(f.size());
    Mat out(T, c.p.N);
    Vec w(static_cast<std::size_t>(K), 1.0 / K), num(static_cast<std::size_t>(K), 0.0), sq = num;
    double den = 0.0;
    const double q = std::pow(0.5, 1.0 / (3.0 * kDaysPerYear));            // results count half after three years
    if (weights) *weights = Mat(T, K);
    for (int t = 0; t < T; ++t) {
        bool any = false;
        for (int k = 0; k < K; ++k) any = any || (*net[static_cast<std::size_t>(k)])[static_cast<std::size_t>(t)] != 0.0;
        if (any) {
            den = q * den + 1.0;
            for (int k = 0; k < K; ++k) {
                const auto u = static_cast<std::size_t>(k);
                const double r = (*net[u])[static_cast<std::size_t>(t)];
                num[u] = q * num[u] + r; sq[u] = q * sq[u] + r * r;
            }
        }
        if (t > 0 && c.d.month[static_cast<std::size_t>(t)] != c.d.month[static_cast<std::size_t>(t - 1)] && den > 100.0) {
            double top = -1e300, sum = 0.0;
            Vec s(static_cast<std::size_t>(K));
            for (std::size_t k = 0; k < s.size(); ++k) { s[k] = sq[k] > 0.0 ? num[k] / std::sqrt(sq[k] / den) / std::sqrt(kDaysPerYear) : 0.0; top = std::max(top, s[k]); }
            for (std::size_t k = 0; k < s.size(); ++k) { w[k] = std::exp(eta * (s[k] - top)); sum += w[k]; }
            for (double& x : w) x = 0.8 * x / sum + 0.2 / K;
        }
        if (weights) for (int k = 0; k < K; ++k) (*weights)(t, k) = w[static_cast<std::size_t>(k)];
        for (int j = 0; j < c.p.N; ++j) {
            double s = 0.0, v = 0.0;
            for (std::size_t k = 0; k < f.size(); ++k) if (has((*f[k])(t, j))) { s += w[k] * (*f[k])(t, j); v += w[k]; }
            if (v > 0.0) out(t, j) = s / v;
        }
    }
    scale_forecast(out, c.d);
    return out;
}

std::vector<int> title_holders(const Derived& d, const std::vector<const Vec*>& net, int start, int reps, std::vector<Fight>* log) {
    const int T = d.z.T, K = static_cast<int>(net.size());
    std::vector<int> who(static_cast<std::size_t>(T), 0);
    int holder = 0, years = 0;
    for (int t = start; t < T; ++t) {
        if (t + 1 < T && d.year[static_cast<std::size_t>(t + 1)] != d.year[static_cast<std::size_t>(t)] && ++years >= 5) {
            Fight f;
            f.day = t; f.holder = holder; f.attacker = holder;
            for (int k = 0; k < K; ++k) {
                if (k == holder) continue;
                const BootDiff b = boot_sharpe_diff(net[static_cast<std::size_t>(k)]->data() + start, net[static_cast<std::size_t>(holder)]->data() + start, t + 1 - start, reps, 20.0, 13);
                if (f.attacker == holder || b.p < f.p) { f.attacker = k; f.diff = b.diff; f.p = b.p; }
            }
            f.won = f.attacker != holder && f.diff > 0.0 && f.p < 0.05 / (K - 1);
            if (f.won) holder = f.attacker;
            if (log) log->push_back(f);
        }
        who[static_cast<std::size_t>(t)] = holder;
    }
    return who;
}

int cmd_arena(Args& a) {
    const Panel p = Panel::load(a.str("panel", "data/cme/panel_dev"));
    const std::string in = a.str("forecasts", ""), out = a.str("out", "");
    const auto who = split(a.str("agents", "")), council = split(a.str("council", a.str("agents", "")));    // the councils: default everybody
    // Trading starts at --from, results are counted from --eval on (default: the same day).
    const int from = a.integer("from", 19900101), eval = a.integer("eval", from), split_at = a.integer("split", 20130101), reps = a.integer("reps", 2000);
    SimCfg s = league_rules();
    s.cost_mult = a.num("cost", s.cost_mult);
    s.lag = a.integer("lag", s.lag);
    s.whole_contracts = a.flag("whole");
    s.capital = a.num("capital", s.capital);
    a.done();
    check_settings(s);
    if (who.size() < 2) throw std::runtime_error("arena needs --agents with at least two names");
    for (const auto& n : council) if (std::count(who.begin(), who.end(), n) != 1) throw std::runtime_error("--council: " + n + " is not one of the --agents");
    const Derived d = derive(p);
    const Ctx c{p, d};
    const int start = p.row_from(from), f0 = p.row_from(eval), f1 = std::max(f0, std::min(p.row_from(split_at), p.T));
    if (f0 < start || f0 >= p.T) throw std::runtime_error("--eval must lie between --from and the end of the data");

    std::vector<std::string> names = who;
    std::vector<Mat> f;
    for (const auto& n : who) {
        f.push_back(read_mat(in + "_" + n + ".forecast"));
        if (f.back().T < p.T || f.back().N != p.N) throw std::runtime_error("forecast file of " + n + " has the wrong shape");
        f.back().a.resize(static_cast<std::size_t>(p.T) * static_cast<std::size_t>(p.N)); f.back().T = p.T;
    }
    std::vector<SimResult> r(f.size());
    #pragma omp parallel for schedule(dynamic)
    for (std::size_t k = 0; k < f.size(); ++k) { r[k] = simulate(p, d, f[k], s, start, p.T); r[k].pnl = Mat(); r[k].held = Mat(); }
    const std::size_t K = f.size();
    std::vector<Fight> fights;
    {
        std::vector<const Mat*> fp;
        std::vector<const Vec*> np, all;
        for (std::size_t k = 0; k < K; ++k) {
            all.push_back(&r[k].net);
            if (std::count(council.begin(), council.end(), who[k])) { fp.push_back(&f[k]); np.push_back(&r[k].net); }
        }
        Mat w;
        Mat eq = council_equal(c, fp), me = council_merit(c, fp, np, 2.0, &w);
        const std::vector<int> holder = title_holders(d, all, start, reps, &fights);
        Mat title(p.T, p.N);
        for (int t = 0; t < p.T; ++t) std::copy_n(f[static_cast<std::size_t>(holder[static_cast<std::size_t>(t)])].row(t), p.N, title.row(t));
        if (!out.empty()) { write_mat(out + "_council_equal.forecast", eq); write_mat(out + "_council_merit.forecast", me); write_mat(out + "_merit.weights", w); }
        for (Mat* m : {&eq, &me, &title}) { r.push_back(simulate(p, d, *m, s, start, p.T)); r.back().pnl = Mat(); r.back().held = Mat(); }
        for (const char* n : {"council_equal", "council_merit", "title_holder"}) names.push_back(n);
    }
    const int M = static_cast<int>(r.size());

    std::printf("%-15s | %6s %5s | %6s %5s | %6s %5s %6s %6s %6s %6s | %s\n", "trader", "net", "t", "net", "t", "all", "t", "maxDD", "trades", "p(luck)", "skew", "gross 1 / 2");
    std::printf("%-15s | %-12s | %-12s |\n", "", ("to " + std::to_string(split_at)).c_str(), "after");
    for (int k = 0; k < M; ++k) {
        const auto& q = r[static_cast<std::size_t>(k)];
        const Perf n1 = perf(q.net.data() + f0, f1 - f0), n2 = perf(q.net.data() + f1, p.T - f1), n = perf(q.net.data() + f0, p.T - f0);
        const Boot b = boot_sharpe(q.net.data() + f0, p.T - f0, reps, 20.0, 11);
        std::printf("%-15s | %6.2f %5.1f | %6.2f %5.1f | %6.2f %5.1f %5.0f%% %6.1f %7.4f %6.2f | %.2f / %.2f\n", names[static_cast<std::size_t>(k)].c_str(), n1.sharpe, n1.t_stat, n2.sharpe, n2.t_stat, n.sharpe, n.t_stat, 100 * n.max_dd,
                    q.turnover, b.p_zero, n.skew, sharpe(q.gross.data() + f0, f1 - f0), sharpe(q.gross.data() + f1, p.T - f1));
    }

    // Monthly table -> Elo and wins; yearly table for the reader.
    std::vector<int> month_end;
    for (int t = f0; t < p.T; ++t) if (t + 1 == p.T || d.month[static_cast<std::size_t>(t)] != d.month[static_cast<std::size_t>(t + 1)]) month_end.push_back(t);
    Mat monthly(static_cast<int>(month_end.size()), M, 0.0);
    for (int k = 0; k < M; ++k) {
        int t = f0;
        for (std::size_t m = 0; m < month_end.size(); ++m) for (; t <= month_end[m]; ++t) monthly(static_cast<int>(m), k) += r[static_cast<std::size_t>(k)].net[static_cast<std::size_t>(t)];
    }
    const Mat elo = elo_path(monthly);
    std::vector<int> order(static_cast<std::size_t>(M));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return elo(elo.T - 1, x) > elo(elo.T - 1, y); });
    std::printf("\nElo after %d monthly rounds, share of duels won, and head-to-head (row beats column in %% of months; * = Sharpe difference significant at 5%%)\n", monthly.T);
    std::printf("%-15s %5s %6s |", "", "Elo", "won");
    for (int k : order) std::printf(" %7.7s", names[static_cast<std::size_t>(k)].c_str());
    std::printf("\n");
    std::ofstream duel;
    if (!out.empty()) { duel = open_out(out + "_duels.csv"); duel << "a,b,months_won,sharpe_diff,lo,hi,p\n"; }
    for (int x : order) {
        double won = 0.0, games = 0.0;
        std::string line;
        for (int y : order) {
            if (x == y) { line += "       -"; continue; }
            double w = 0.0;
            for (int m = 0; m < monthly.T; ++m) w += monthly(m, x) > monthly(m, y) ? 1.0 : monthly(m, x) == monthly(m, y) ? 0.5 : 0.0;
            won += w; games += monthly.T;
            const BootDiff b = boot_sharpe_diff(r[static_cast<std::size_t>(x)].net.data() + f0, r[static_cast<std::size_t>(y)].net.data() + f0, p.T - f0, reps, 20.0, 12);
            char s2[32];
            std::snprintf(s2, sizeof s2, " %5.0f%%%c", 100.0 * w / monthly.T, b.p < 0.025 ? '*' : ' ');
            line += s2;
            if (duel.is_open()) duel << names[static_cast<std::size_t>(x)] << ',' << names[static_cast<std::size_t>(y)] << ',' << w / monthly.T << ',' << b.diff << ',' << b.lo << ',' << b.hi << ',' << b.p << '\n';
        }
        std::printf("%-15s %5.0f %5.1f%% |%s\n", names[static_cast<std::size_t>(x)].c_str(), elo(elo.T - 1, x), 100.0 * won / games, line.c_str());
    }
    std::printf("\nTitle fights at the end of each year. Holder at the start: %s. A lead counts when p < %.4f (5%% shared by %d attackers)\n", names[0].c_str(), 0.05 / static_cast<double>(K - 1), static_cast<int>(K) - 1);
    for (const auto& x : fights)
        std::printf("%d  %-15s %s %-15s  Sharpe difference %+.2f, p %.4f\n", p.date[static_cast<std::size_t>(x.day)], names[static_cast<std::size_t>(x.attacker)].c_str(), x.won ? "TAKES THE TITLE FROM" : "fails against", names[static_cast<std::size_t>(x.holder)].c_str(), x.diff, x.p);
    if (!out.empty()) {
        finish(duel, out + "_duels.csv");
        std::ofstream v = open_out(out + "_title.csv");
        v << "date,holder,attacker,sharpe_diff,p,won\n";
        for (const auto& x : fights) v << p.date[static_cast<std::size_t>(x.day)] << ',' << names[static_cast<std::size_t>(x.holder)] << ',' << names[static_cast<std::size_t>(x.attacker)] << ',' << x.diff << ',' << x.p << ',' << x.won << '\n';
        finish(v, out + "_title.csv");
        std::vector<const Vec*> net;
        for (const auto& q : r) net.push_back(&q.net);
        write_series(out + "_arena_net.csv", p.date, start, p.T, names, net);
        std::ofstream e = open_out(out + "_elo.csv");
        e << "date";
        for (const auto& n : names) e << ',' << n;
        e << '\n';
        for (int m = 0; m < elo.T; ++m) { e << p.date[static_cast<std::size_t>(month_end[static_cast<std::size_t>(m)])]; for (int k = 0; k < M; ++k) e << ',' << elo(m, k); e << '\n'; }
        finish(e, out + "_elo.csv");
    }
    return 0;
}

}  // namespace cme
