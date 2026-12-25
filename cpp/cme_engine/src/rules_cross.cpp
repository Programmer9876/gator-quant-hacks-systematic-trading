// rules_cross.cpp -- compare markets with each other: buy the strong one, sell the weak one of the same group.
#include "rules.hpp"

namespace cme {
namespace {

using std::size_t;

// Average cumulative move of each risk group; row t, column g. Built from daily averages, so a market that joins or
// leaves does not make a jump.
Mat group_paths(const Ctx& c) {
    Mat g(c.p.T, c.p.groups);
    Vec level(static_cast<size_t>(c.p.groups), 0.0);
    std::vector<int> seen(static_cast<size_t>(c.p.groups), 0);
    for (int t = 0; t < c.p.T; ++t)
        for (int k = 0; k < c.p.groups; ++k) {
            double s = 0.0;
            int n = 0;
            for (int j = 0; j < c.p.N; ++j)
                if (c.p.group[static_cast<size_t>(j)] == k && c.d.live(t, j) == 1.0 && has(c.d.z(t, j))) { s += c.d.z(t, j); ++n; }
            if (n) { level[static_cast<size_t>(k)] += s / n; ++seen[static_cast<size_t>(k)]; }
            g(t, k) = seen[static_cast<size_t>(k)] ? level[static_cast<size_t>(k)] : kNaN;
        }
    return g;
}

Vec column(const Mat& m, int j) {
    Vec v(static_cast<size_t>(m.T));
    for (int t = 0; t < m.T; ++t) v[static_cast<size_t>(t)] = m(t, j);
    return v;
}

Vec cross_over(const Vec& x, int fast) {
    const Vec a = ema(x, fast), b = ema(x, 4.0 * fast);
    Vec y(x.size(), kNaN);
    int n = 0;
    for (size_t k = 0; k < x.size(); ++k) { n += has(x[k]); if (n >= 4 * fast) y[k] = a[k] - b[k]; }
    return y;
}

void past_move(const Ctx& c, Mat& o, int from, int to) {   // cumz(k - to) - cumz(k - from)
    per_market(c, o, [from, to](const Line& s, Vec& y) {
        for (size_t k = static_cast<size_t>(from); k < y.size(); ++k) y[k] = s.cumz[k - static_cast<size_t>(to)] - s.cumz[k - static_cast<size_t>(from)];
    });
}

void flip(Mat& m) { for (double& v : m.a) v = -v; }

}  // namespace

void add_cross_rules(std::vector<Rule>& r) {
    for (int L : {21, 63, 126, 252})
        r.push_back({"xsmom_" + std::to_string(L), "relative momentum", "last " + std::to_string(L) + " days against the average of the same group",
                     [L](const Ctx& c, Mat& o) { past_move(c, o, L, 0); minus_group_mean(c, o, 3); }});
    r.push_back({"xsmom_12_1", "relative momentum", "last year without the last month, against the group (Asness, Moskowitz, Pedersen 2013)",
                 [](const Ctx& c, Mat& o) { past_move(c, o, 252, 21); minus_group_mean(c, o, 3); }});
    for (int L : {5, 21})
        r.push_back({"xsrev_" + std::to_string(L), "relative reversal", "bet that the winners of the last " + std::to_string(L) + " days fall back against their group",
                     [L](const Ctx& c, Mat& o) { past_move(c, o, L, 0); minus_group_mean(c, o, 3); flip(o); }});
    r.push_back({"value_rel_5y", "value", "five-year reversal of the futures return, inside the group",
                 [](const Ctx& c, Mat& o) { past_move(c, o, 1260, 0); minus_group_mean(c, o, 3); flip(o); }});
    r.push_back({"value_spot_5y", "value", "commodities and currencies: price 4.5 to 5.5 years ago against today's, inside the group (Asness, Moskowitz, Pedersen 2013)",
                 [](const Ctx& c, Mat& o) {
                     per_market(c, o, [&c](const Line& s, Vec& y) {
                         const std::string& g = c.p.cls[static_cast<size_t>(s.j)];
                         if (g == "EQUITY" || g == "RATES" || g == "CRYPTO") return;      // their fair value is not a past price
                         Vec x(s.price.size());
                         for (size_t k = 0; k < x.size(); ++k) x[k] = s.price[k] > 0.0 ? std::log(s.price[k]) : kNaN;
                         const Vec m = sma(x, 252);
                         for (size_t k = 1134; k < y.size(); ++k)                          // m[k - 1134]: quotes 1134 to 1385 ago
                             if (has(m[k - 1134]) && has(s.sig[k]) && s.sig[k] > 0.0) y[k] = (m[k - 1134] - x[k]) / (s.sig[k] / s.price[k] * std::sqrt(1260.0));
                     });
                     minus_group_mean(c, o, 3);
                 }});
    r.push_back({"value_5y", "value", "five-year reversal: what has fallen for years is cheap",
                 [](const Ctx& c, Mat& o) { past_move(c, o, 1260, 0); flip(o); }});
    for (int L : {16, 32, 64})
        r.push_back({"group_trend_" + std::to_string(L), "group trend", "trend of the whole risk group (crossover " + std::to_string(L) + "/" + std::to_string(4 * L) + "), same signal for all its markets",
                     [L](const Ctx& c, Mat& o) {
                         const Mat g = group_paths(c);
                         for (int k = 0; k < c.p.groups; ++k) {
                             const Vec y = cross_over(column(g, k), L);
                             for (int j = 0; j < c.p.N; ++j) if (c.p.group[static_cast<size_t>(j)] == k) for (int t = 0; t < c.p.T; ++t) o(t, j) = y[static_cast<size_t>(t)];
                         }
                     }});
    for (int L : {16, 64})
        r.push_back({"own_trend_" + std::to_string(L), "group trend", "trend of the market after taking out its group's average move (crossover " + std::to_string(L) + "/" + std::to_string(4 * L) + ")",
                     [L](const Ctx& c, Mat& o) {
                         const Mat g = group_paths(c);
                         per_market(c, o, [&](const Line& s, Vec& y) {
                             Vec x(s.cumz.size(), kNaN);
                             for (size_t k = 0; k < x.size(); ++k) x[k] = s.cumz[k] - g(s.t[k], c.p.group[static_cast<size_t>(s.j)]);
                             y = cross_over(x, L);
                         });
                         minus_group_mean(c, o, 3);
                     }});
    for (int L : {60, 250})
        r.push_back({"skew_" + std::to_string(L), "skew", "sell markets whose last " + std::to_string(L) + " days had lottery-like jumps up, buy those with crashes (skew premium)",
                     [L](const Ctx& c, Mat& o) {
                         per_market(c, o, [L](const Line& s, Vec& y) {
                             for (size_t k = static_cast<size_t>(L) - 1; k < y.size(); ++k) {
                                 const size_t a = k + 1 - static_cast<size_t>(L);
                                 if (!has(s.z[a])) continue;
                                 double m = 0.0, v = 0.0, q = 0.0;
                                 for (size_t i = a; i <= k; ++i) m += s.z[i];
                                 m /= L;
                                 for (size_t i = a; i <= k; ++i) { const double e = s.z[i] - m; v += e * e; q += e * e * e; }
                                 v /= L;
                                 if (v > 0.0) y[k] = -(q / L) / (v * std::sqrt(v));
                             }
                         });
                     }});
    r.push_back({"skew_rel_250", "skew", "the same one-year skew, compared with the group",
                 [](const Ctx& c, Mat& o) { rule("skew_250").raw(c, o); minus_group_mean(c, o, 3); }});
    r.push_back({"cross_asset", "cross-asset", "stocks and bonds: past-year bond gains are good for both, past-year stock gains good for stocks, bad for bonds (Pitkajarvi et al. 2020)",
                 [](const Ctx& c, Mat& o) {
                     int eq = -1, ra = -1;
                     for (int j = 0; j < c.p.N; ++j) { if (c.p.cls[static_cast<size_t>(j)] == "EQUITY") eq = c.p.group[static_cast<size_t>(j)]; if (c.p.cls[static_cast<size_t>(j)] == "RATES") ra = c.p.group[static_cast<size_t>(j)]; }
                     if (eq < 0 || ra < 0) return;
                     const Mat g = group_paths(c);
                     for (int t = 252; t < c.p.T; ++t) {
                         const double de = g(t, eq) - g(t - 252, eq), db = g(t, ra) - g(t - 252, ra);
                         if (!has(de) || !has(db)) continue;
                         const auto side = [](double gain) { return gain > 0.0 ? 1.0 : gain < 0.0 ? -1.0 : 0.0; };      // 0 = a group without a quote in a whole year
                         const double se = side(de), sb = side(db);
                         for (int j = 0; j < c.p.N; ++j) {
                             const int k = c.p.group[static_cast<size_t>(j)];
                             if (k == eq) o(t, j) = 0.5 * (se + sb);
                             if (k == ra) o(t, j) = 0.5 * (sb - se);
                         }
                     }
                 }});
}

}  // namespace cme
