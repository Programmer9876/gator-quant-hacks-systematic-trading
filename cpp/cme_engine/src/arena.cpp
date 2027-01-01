#include "arena.hpp"

#include <algorithm>
#include <numeric>

#include "commands.hpp"
#include "rng.hpp"

namespace cme {

Mat elo_path(const Mat& r, double k) {
    Mat e(r.T, r.N, 1500.0);
    Vec now(static_cast<std::size_t>(r.N), 1500.0);
    const double most = k, all = 1600.0 / std::log(10.0) / std::max(1, r.N);   // all / months: the rating is the average of all months
    for (int m = 0; m < r.T; ++m) {
        k = std::min(most, all / (m + 1));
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
        if (t > 0 && c.d.month[static_cast<std::size_t>(t)] != c.d.month[static_cast<std::size_t>(t - 1)] && den > 100.0) {
            double top = -1e300, sum = 0.0;
            Vec s(static_cast<std::size_t>(K));
            for (std::size_t k = 0; k < s.size(); ++k) { s[k] = sq[k] > 0.0 ? num[k] / std::sqrt(sq[k] / den) / std::sqrt(kDaysPerYear) : 0.0; top = std::max(top, s[k]); }
            for (std::size_t k = 0; k < s.size(); ++k) { w[k] = std::exp(eta * (s[k] - top)); sum += w[k]; }
            for (double& x : w) x = 0.8 * x / sum + 0.2 / K;
        }
        // Today's results count from tomorrow on: what the coming night's rolls cost is not known yet.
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

Vec title_limits(int attackers, double alpha, int first, int last) {
    constexpr int kWorlds = 20000;
    Vec top(kWorlds, 0.0), limit(static_cast<std::size_t>(last) + 1, 1e300);
    #pragma omp parallel for schedule(static)
    for (int w = 0; w < kWorlds; ++w) {
        Rng r(17, static_cast<std::uint64_t>(w));
        Vec sum(static_cast<std::size_t>(attackers), 0.0);
        double best = 0.0;
        for (int y = 1; y <= last; ++y)
            for (double& s : sum) {
                s += r.normal();
                if (y >= first) best = std::max(best, s / std::sqrt(static_cast<double>(y)) * std::pow(static_cast<double>(y) / last, 0.25));
            }
        top[static_cast<std::size_t>(w)] = best;
    }
    std::sort(top.begin(), top.end());
    const double c = top[static_cast<std::size_t>((1.0 - alpha) * kWorlds)];
    for (int y = first; y <= last; ++y) limit[static_cast<std::size_t>(y)] = c * std::pow(static_cast<double>(last) / y, 0.25);
    return limit;
}

std::vector<int> title_holders(const Derived& d, const std::vector<const Vec*>& net, const Vec& limit, int start, int reps, std::vector<Fight>* log) {
    const int T = d.z.T, K = static_cast<int>(net.size());
    std::vector<int> who(static_cast<std::size_t>(T), 0);
    int holder = 0, years = 0;
    for (int t = start; t < T; ++t) {
        if (t > start && d.year[static_cast<std::size_t>(t)] != d.year[static_cast<std::size_t>(t - 1)] && ++years >= 5) {
            Fight f;
            f.day = t - 1; f.holder = holder; f.attacker = holder;
            f.limit = limit[std::min(static_cast<std::size_t>(years), limit.size() - 1)];
            for (int k = 0; k < K; ++k) {
                if (k == holder) continue;
                const BootDiff b = boot_sharpe_diff(net[static_cast<std::size_t>(k)]->data() + start, net[static_cast<std::size_t>(holder)]->data() + start, t - start, reps, 20.0, 13);
                const double lead = b.se > 0.0 ? b.diff / b.se : 0.0;
                if (f.attacker == holder || lead > f.lead) { f.attacker = k; f.diff = b.diff; f.p = b.p; f.lead = lead; }
            }
            f.won = f.attacker != holder && f.lead >= f.limit;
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
    const int from = a.day("from", 19900101), eval = a.day("eval", from), split_at = a.day("split", 20130101), reps = a.integer("reps", 2000);
    SimCfg s = league_rules();
    s.cost_mult = a.num("cost", s.cost_mult);
    s.lag = a.integer("lag", s.lag);
    s.whole_contracts = a.flag("whole");
    s.capital = a.num("capital", s.capital);
    a.done();
    check_settings(s);
    if (reps < 10) throw std::runtime_error("--reps must be at least 10: without random repeats there are no ranges, and nobody could ever win a title");
    if (who.size() < 2) throw std::runtime_error("arena needs --agents with at least two names");
    some_names("--agents", a.str("agents", ""));
    // Their forecasts would be overwritten by --out, and two columns would have the same name. (`stress` and `sim` take them.)
    for (const char* n : {"council_equal", "council_merit", "title_holder"})
        if (std::count(who.begin(), who.end(), n)) throw std::runtime_error(std::string("--agents: ") + n + " is made here from the others and cannot compete as one of them");
    if (council.empty()) throw std::runtime_error("--council needs at least one name");
    for (const auto& n : council) if (std::count(who.begin(), who.end(), n) != 1) throw std::runtime_error("--council: " + n + " is not one of the --agents");
    const Derived d = derive(p);
    const Ctx c{p, d};
    const int start = p.row_from(from), f0 = p.row_from(eval), f1 = std::max(f0, std::min(p.row_from(split_at), p.T));
    if (f0 < start || f0 >= p.T) throw std::runtime_error("--eval must lie between --from and the end of the data");

    std::vector<std::string> names = who;
    std::string training;
    const std::vector<Mat> f = read_forecasts(in, who, p, &training);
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
        const std::vector<int> holder = title_holders(d, all, title_limits(static_cast<int>(K) - 1), start, reps, &fights);
        Mat title(p.T, p.N);
        for (int t = 0; t < p.T; ++t) std::copy_n(f[static_cast<std::size_t>(holder[static_cast<std::size_t>(t)])].row(t), p.N, title.row(t));
        if (!out.empty()) { write_forecast(out + "_council_equal.forecast", eq, p, training); write_forecast(out + "_council_merit.forecast", me, p, training); write_mat(out + "_merit.weights", w); }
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
    // A month without a position is a game too (the learners rest for some months, by design). Years of sleep are another matter.
    for (std::size_t k = 0; k < K; ++k) {
        int t = f0;
        while (t < p.T && r[k].net[static_cast<std::size_t>(t)] == 0.0) ++t;
        const auto idle = std::count_if(month_end.begin(), month_end.end(), [&](int e) { return e < t; });
        if (idle >= 12) std::fprintf(stderr, "warning: %s earns nothing before %d: %td months in which it sleeps count as games in the Elo (--eval %d counts from there)\n", names[k].c_str(),
                                     p.date[static_cast<std::size_t>(std::min(t, p.T - 1))], idle, p.date[static_cast<std::size_t>(std::min(t, p.T - 1))]);
    }
    std::vector<int> order(static_cast<std::size_t>(M));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return elo(elo.T - 1, x) > elo(elo.T - 1, y); });
    // Among many pairs some look different by luck: a star needs a lead that luck gives to any of them in 5% of contests at most.
    const double star = norm_inv(1.0 - 0.025 / (0.5 * M * (M - 1)));
    std::printf("\nElo after %d monthly rounds, share of duels won, and head-to-head (row beats column in %% of months; * = higher Sharpe ratio beyond luck, 5%% shared by all pairs)\n", monthly.T);
    std::printf("%-15s %5s %6s |", "", "Elo", "won");
    for (int k : order) std::printf(" %7.7s", names[static_cast<std::size_t>(k)].c_str());
    std::printf("\n");
    OutFile duel;
    if (!out.empty()) { duel = open_out(out + "_duels.csv"); duel << "a,b,months_won,sharpe_diff,lo,hi,p,beyond_luck\n"; }
    for (int x : order) {
        double won = 0.0, games = 0.0;
        std::string line;
        for (int y : order) {
            if (x == y) { line += "       -"; continue; }
            double w = 0.0;
            for (int m = 0; m < monthly.T; ++m) w += monthly(m, x) > monthly(m, y) ? 1.0 : monthly(m, x) == monthly(m, y) ? 0.5 : 0.0;
            won += w; games += monthly.T;
            const BootDiff b = boot_sharpe_diff(r[static_cast<std::size_t>(x)].net.data() + f0, r[static_cast<std::size_t>(y)].net.data() + f0, p.T - f0, reps, 20.0, 12);
            const bool sure = b.se > 0.0 && b.diff > star * b.se;
            char s2[32];
            std::snprintf(s2, sizeof s2, " %5.0f%%%c", 100.0 * w / monthly.T, sure ? '*' : ' ');
            line += s2;
            if (duel.is_open()) duel << names[static_cast<std::size_t>(x)] << ',' << names[static_cast<std::size_t>(y)] << ',' << w / monthly.T << ',' << b.diff << ',' << b.lo << ',' << b.hi << ',' << b.p << ',' << sure << '\n';
        }
        std::printf("%-15s %5.0f %5.1f%% |%s\n", names[static_cast<std::size_t>(x)].c_str(), elo(elo.T - 1, x), 100.0 * won / games, line.c_str());
    }
    std::printf("\nTitle fights at the end of each year. Holder at the start: %s. To win, a lead must reach the limit (in standard errors; 5%% shared by all %d attackers and all years)\n", names[0].c_str(), static_cast<int>(K) - 1);
    for (const auto& x : fights)
        std::printf("%d  %-15s %s %-15s  Sharpe difference %+.2f, lead %.1f, limit %.1f\n", p.date[static_cast<std::size_t>(x.day)], names[static_cast<std::size_t>(x.attacker)].c_str(), x.won ? "TAKES THE TITLE FROM" : "fails against", names[static_cast<std::size_t>(x.holder)].c_str(), x.diff, x.lead, x.limit);
    if (!out.empty()) {
        finish(duel, out + "_duels.csv");
        OutFile v = open_out(out + "_title.csv");
        v << "date,holder,attacker,sharpe_diff,p,lead,limit,won\n";
        for (const auto& x : fights) v << p.date[static_cast<std::size_t>(x.day)] << ',' << names[static_cast<std::size_t>(x.holder)] << ',' << names[static_cast<std::size_t>(x.attacker)] << ',' << x.diff << ',' << x.p << ',' << x.lead << ',' << x.limit << ',' << x.won << '\n';
        finish(v, out + "_title.csv");
        std::vector<const Vec*> net;
        for (const auto& q : r) net.push_back(&q.net);
        write_series(out + "_arena_net.csv", p.date, start, p.T, names, net);
        OutFile e = open_out(out + "_elo.csv");
        e << "date";
        for (const auto& n : names) e << ',' << n;
        e << '\n';
        for (int m = 0; m < elo.T; ++m) { e << p.date[static_cast<std::size_t>(month_end[static_cast<std::size_t>(m)])]; for (int k = 0; k < M; ++k) e << ',' << elo(m, k); e << '\n'; }
        finish(e, out + "_elo.csv");
    }
    return 0;
}

}  // namespace cme
