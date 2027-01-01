// rules_cross_spread.cpp -- spreads with the proportions real traders use: refinery and crushing margins, yield-curve trades,
// gold against silver, small against large stocks ... The older `pairs_*` rules give both legs the same risk and only look at the
// distance from an average; here the spread is held as a package and is traded like a market of its own.
//
// The list and all numbers were written down before the first backtest of any of them.
#include <algorithm>
#include <array>

#include "cross.hpp"

namespace cme {
namespace {

using std::size_t;

const std::vector<BasketSpec>& baskets() {
    static const std::vector<BasketSpec> list = {
        // energy
        {"crack_321", "ENERGY", {"CL", "RB", "HO"}, {-3, 2, 1}, Ratio::Contracts},                 // margin of a refinery
        {"heating_gasoline", "ENERGY", {"HO", "RB"}, {1, -1}, Ratio::Contracts},                   // winter fuel against summer fuel
        {"gas_heating", "ENERGY", {"NG", "HO"}, {1, -1}, Ratio::Risk},                             // two ways to heat a house
        // grains: bushel against bushel, or dollar against dollar
        {"crush", "GRAINS", {"ZS", "ZM", "ZL"}, {-10, 11, 9}, Ratio::Contracts},                   // margin of a soybean mill
        {"wheat_corn", "GRAINS", {"ZW", "ZC"}, {1, -1}, Ratio::Contracts},                         // both feed animals
        {"kansas_chicago", "GRAINS", {"KE", "ZW"}, {1, -1}, Ratio::Contracts},                     // bread wheat against soft wheat
        {"soy_corn", "GRAINS", {"ZS", "ZC"}, {1, -1}, Ratio::Value},                               // they compete for the same fields
        {"oats_corn", "GRAINS", {"ZO", "ZC"}, {1, -1}, Ratio::Value},
        {"meal_oil", "GRAINS", {"ZM", "ZL"}, {1, -1}, Ratio::Value},
        // metals
        {"gold_silver", "METALS", {"GC", "SI"}, {1, -1}, Ratio::Value},
        {"platinum_gold", "METALS", {"PL", "GC"}, {1, -1}, Ratio::Value},
        {"palladium_platinum", "METALS", {"PA", "PL"}, {1, -1}, Ratio::Value},
        {"copper_gold", "METALS", {"HG", "GC"}, {1, -1}, Ratio::Value},
        // Treasury curve
        {"curve_2_10", "RATES", {"ZT", "ZN"}, {1, -1}, Ratio::Risk},
        {"curve_5_30", "RATES", {"ZF", "ZB"}, {1, -1}, Ratio::Risk},
        {"fly_2_5_10", "RATES", {"ZT", "ZF", "ZN"}, {1, -2, 1}, Ratio::Risk},
        {"fly_5_10_30", "RATES", {"ZF", "ZN", "ZB"}, {1, -2, 1}, Ratio::Risk},
        {"bank_treasury", "RATES", {"SR3", "ZT"}, {1, -1}, Ratio::Risk},                           // Eurodollar against two-year note: bank stress
        // stock indexes
        {"small_large", "EQUITY", {"RTY", "ES"}, {1, -1}, Ratio::Value},
        {"mid_large", "EQUITY", {"EMD", "ES"}, {1, -1}, Ratio::Value},
        {"tech_broad", "EQUITY", {"NQ", "ES"}, {1, -1}, Ratio::Value},
        {"dow_broad", "EQUITY", {"YM", "ES"}, {1, -1}, Ratio::Value},
        // currencies
        {"aud_nzd", "FX", {"6A", "6N"}, {1, -1}, Ratio::Value},
        {"eur_chf", "FX", {"6E", "6S"}, {1, -1}, Ratio::Value},
        {"eur_gbp", "FX", {"6E", "6B"}, {1, -1}, Ratio::Value},
        {"aud_cad", "FX", {"6A", "6C"}, {1, -1}, Ratio::Value},
        // meats: fatten a calf with corn, sell the steer
        {"cattle_feeding", "MEATS", {"LE", "GF", "ZC"}, {8, -4, -3}, Ratio::Contracts},
        {"hog_cattle", "MEATS", {"HE", "LE"}, {1, -1}, Ratio::Value},
        // one group against another
        {"stocks_bonds", "MIXED", {"ES", "ZN"}, {1, -1}, Ratio::Risk},
        {"oil_gold", "MIXED", {"CL", "GC"}, {1, -1}, Ratio::Value},
        {"cad_oil", "MIXED", {"6C", "CL"}, {1, -1}, Ratio::Risk},
        {"aud_copper", "MIXED", {"6A", "HG"}, {1, -1}, Ratio::Risk},
        {"gold_bonds", "MIXED", {"GC", "ZB"}, {1, -1}, Ratio::Risk},
    };
    return list;
}

using Signal = std::function<Vec(const Ctx&, const BasketSpec&, const Basket&)>;

// Same signal on every basket, one risk budget per group.
void book(const Ctx& c, Mat& o, const Signal& f) {
    const auto& list = baskets();
    const Vec w = shares(list);
    std::vector<Basket> b(list.size());
    std::vector<Vec> want(list.size());
    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < list.size(); ++i) {
        b[i] = make_basket(c, list[i]);
        if (!b[i].leg.empty()) want[i] = f(c, list[i], b[i]);
    }
    Book k(c, o);
    for (size_t i = 0; i < list.size(); ++i) k.basket(b[i], want[i], w[i]);
}

Vec clipped(Vec y, double cap, double sign = 1.0) {
    for (double& v : y) if (has(v)) v = sign * clip(v, -cap, cap);
    return y;
}

// Bollinger trade: enter two deviations from the average, leave at the average, give up at four.
Vec band_trade(const Vec& z) {
    Vec y(z.size(), kNaN);
    double pos = 0.0;
    bool wait = false;                                     // after a stop: no new trade before the spread has been back at its average
    for (size_t k = 0; k < z.size(); ++k) {
        if (!has(z[k])) { pos = 0.0; continue; }
        if (pos != 0.0 && z[k] * pos >= 0.0) pos = 0.0;     // back at the average (or beyond it)
        if (std::fabs(z[k]) > 4.0) { pos = 0.0; wait = true; }
        if (wait && std::fabs(z[k]) < 0.5) wait = false;
        if (pos == 0.0 && !wait && std::fabs(z[k]) > 2.0) pos = z[k] > 0.0 ? -1.0 : 1.0;
        y[k] = pos;
    }
    return y;
}

// Place of today's margin among the last `days` values, from -1 (lowest) to +1 (highest).
Vec rank_units(const Vec& x, int days) {
    Vec y(x.size(), kNaN);
    for (size_t k = static_cast<size_t>(days) - 1; k < x.size(); ++k) {
        int below = 0, same = 0;
        for (size_t i = k + 1 - static_cast<size_t>(days); i < k; ++i) { below += x[i] < x[k]; same += x[i] == x[k]; }
        y[k] = 2.0 * (below + 0.5 * same) / (days - 1) - 1.0;
    }
    return y;
}

// Average of the same calendar month in earlier years, in standard deviations of a month: needs five years, looks two weekdays ahead.
Vec season_units(const Ctx& c, const Basket& b) {
    std::array<double, 13> sum{}, sq{};
    std::array<int, 13> years{};
    Vec y(b.s.z.size(), kNaN);
    double now = 0.0;
    int cur = 0, days = 0;
    for (size_t k = 0; k < y.size(); ++k) {
        const int date = c.p.date[static_cast<size_t>(b.s.t[k])], m = date / 100;             // with the year: a spread may rest for a whole one
        if (m != cur) {
            if (cur && days >= 15) { const auto u = static_cast<size_t>(cur % 100); sum[u] += now; sq[u] += now * now; ++years[u]; }
            cur = m; now = 0.0; days = 0;
        }
        if (has(b.s.z[k])) { now += b.s.z[k]; ++days; }
        const auto a = static_cast<size_t>(weekdays_after(date, 2) / 100 % 100);
        if (years[a] < 5) continue;
        const double n = years[a], mean = sum[a] / n, var = (sq[a] - n * mean * mean) / (n - 1.0);
        if (var > 0.0) y[k] = clip(mean / std::sqrt(var / n) / 1.5, -2.0, 2.0);        // a t-value of 1.5 = one unit
    }
    return y;
}

Signal combine(std::vector<Signal> parts) {
    return [parts](const Ctx& c, const BasketSpec& q, const Basket& b) {
        Vec y(b.s.z.size(), kNaN);
        std::vector<Vec> x;
        for (const auto& f : parts) x.push_back(f(c, q, b));
        for (size_t k = 0; k < y.size(); ++k) {
            double s = 0.0;
            int n = 0;
            for (const auto& v : x) if (has(v[k])) { s += v[k]; ++n; }
            if (n) y[k] = clip(s / std::sqrt(static_cast<double>(parts.size())), -2.0, 2.0);
        }
        return y;
    };
}

// ---------------------------------------------------------------- pairs picked by a computer: which two markets move back together?

struct Fit { double beta = 0.0, mean = 0.0, sd = 0.0, adf = 0.0; };

// Straight line through two paths, and a Dickey-Fuller test with one lag on what is left over.
Fit cointegration(const double* a, const double* b, int n) {
    double ma = 0.0, mb = 0.0, ab = 0.0, bb = 0.0;
    for (int i = 0; i < n; ++i) { ma += a[i]; mb += b[i]; }
    ma /= n; mb /= n;
    for (int i = 0; i < n; ++i) { ab += (a[i] - ma) * (b[i] - mb); bb += (b[i] - mb) * (b[i] - mb); }
    Fit f;
    if (!(bb > 0.0)) return f;
    f.beta = ab / bb;
    f.mean = ma - f.beta * mb;
    double s = 0.0;
    std::vector<double> e(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) { e[static_cast<size_t>(i)] = a[i] - f.beta * b[i] - f.mean; s += e[static_cast<size_t>(i)] * e[static_cast<size_t>(i)]; }
    f.sd = std::sqrt(s / (n - 2));
    // change(i) = g x e(i - 1) + h x change(i - 1): two equations, t-value of g
    double xx = 0.0, xd = 0.0, dd = 0.0, xy = 0.0, dy = 0.0, yy = 0.0;
    for (size_t i = 2; i < e.size(); ++i) {
        const double x = e[i - 1], d = e[i - 1] - e[i - 2], y = e[i] - e[i - 1];
        xx += x * x; xd += x * d; dd += d * d; xy += x * y; dy += d * y; yy += y * y;
    }
    const double det = xx * dd - xd * xd;
    if (!(det > 0.0)) return f;
    const double g = (dd * xy - xd * dy) / det, h = (xx * dy - xd * xy) / det;
    const double var = (yy - g * xy - h * dy) / (n - 4);
    if (var > 0.0) f.adf = g / std::sqrt(var * dd / det);
    return f;
}

// Every quarter: test all pairs inside a risk group on the last three years, keep the ten that return most surely (test value below
// -3), trade their distance from the average during the next quarter: in at two deviations, out at the average or at four.
void computer_pairs(const Ctx& c, Mat& o) {
    constexpr int kLook = 756, kHold = 63, kMost = 10;
    struct Pick { int a, b; Fit f; };
    std::vector<Pick> now;
    Vec pos;
    const int N = c.p.N;
    Mat path(N, c.p.T);                                     // market first: one path lies in one piece
    for (int j = 0; j < N; ++j) for (int t = 0; t < c.p.T; ++t) path(j, t) = c.d.cumz(t, j);
    for (int t = kLook; t < c.p.T; ++t) {
        if (t % kHold == 0) {
            std::vector<Pick> all;
            #pragma omp parallel for schedule(dynamic)
            for (int a = 0; a < N; ++a) {
                if (c.d.live(t, a) != 1.0 || !has(path(a, t - kLook + 1))) continue;
                for (int b = 0; b < N; ++b) {
                    if (a == b || c.p.group[static_cast<size_t>(a)] != c.p.group[static_cast<size_t>(b)] || c.d.live(t, b) != 1.0 || !has(path(b, t - kLook + 1))) continue;
                    const Fit f = cointegration(&path.a[static_cast<size_t>(a) * static_cast<size_t>(c.p.T) + static_cast<size_t>(t - kLook + 1)],
                                                &path.a[static_cast<size_t>(b) * static_cast<size_t>(c.p.T) + static_cast<size_t>(t - kLook + 1)], kLook);
                    if (f.adf < -3.0 && f.beta > 0.2 && f.beta < 5.0 && f.sd > 1e-6) {      // 1e-6 of a usual day: the same market twice, only rounding is left
                        #pragma omp critical
                        all.push_back({a, b, f});
                    }
                }
            }
            std::sort(all.begin(), all.end(), [](const Pick& x, const Pick& y) { return x.f.adf != y.f.adf ? x.f.adf < y.f.adf : x.a != y.a ? x.a < y.a : x.b < y.b; });
            now.clear();
            for (const Pick& p : all) {
                bool twin = false;                           // A against B and B against A are the same trade
                for (const Pick& q : now) twin = twin || (q.a == p.b && q.b == p.a);
                if (!twin && static_cast<int>(now.size()) < kMost) now.push_back(p);
            }
            pos.assign(now.size(), 0.0);
        }
        for (size_t i = 0; i < now.size(); ++i) {
            const Pick& p = now[i];
            if (c.d.live(t, p.a) != 1.0 || c.d.live(t, p.b) != 1.0) { pos[i] = 0.0; continue; }
            const double z = (path(p.a, t) - p.f.beta * path(p.b, t) - p.f.mean) / p.f.sd;
            if (pos[i] != 0.0 && (z * pos[i] >= 0.0 || std::fabs(z) > 4.0)) pos[i] = 0.0;
            else if (pos[i] == 0.0 && std::fabs(z) > 2.0 && std::fabs(z) < 4.0) pos[i] = z > 0.0 ? -1.0 : 1.0;
            if (pos[i] == 0.0) continue;
            const double k = pos[i] / std::sqrt(1.0 + p.f.beta * p.f.beta);
            o(t, p.a) = (has(o(t, p.a)) ? o(t, p.a) : 0.0) + k;
            o(t, p.b) = (has(o(t, p.b)) ? o(t, p.b) : 0.0) - k * p.f.beta;
        }
    }
}

// ---------------------------------------------------------------- what is left when the common moves are taken out

// The strongest common factors of the live markets' scaled moves (principal components of the past correlations), followed day by
// day with a few steps of orthogonal iteration from yesterday's answer.
class Factors {
public:
    Factors(const Ctx& c, int many, double halflife) : c_(c), corr_(c.d, halflife), K_(many), v_(many, c.p.N, 0.0) {}

    bool step(int t) {
        corr_.step(t);
        who_.clear();
        for (int j = 0; j < c_.p.N; ++j) if (c_.d.live(t, j) == 1.0) who_.push_back(j);
        const int n = static_cast<int>(who_.size());
        if (n < 3 * K_) return false;
        for (int k = 0; k < K_; ++k) for (int j = 0; j < c_.p.N; ++j) if (c_.d.live(t, j) != 1.0) v_(k, j) = 0.0;
        m_.assign(static_cast<size_t>(n) * static_cast<size_t>(n), 0.0);
        for (int a = 0; a < n; ++a) for (int b = 0; b <= a; ++b)
            m_[static_cast<size_t>(a * n + b)] = m_[static_cast<size_t>(b * n + a)] = a == b ? 1.0 : corr_.at(who_[static_cast<size_t>(a)], who_[static_cast<size_t>(b)]);
        for (int round = 0; round < (ready_ ? 3 : 60); ++round) {
            Mat w(K_, c_.p.N, 0.0);
            for (int k = 0; k < K_; ++k) for (int a = 0; a < n; ++a) {
                double s = 0.0;
                for (int b = 0; b < n; ++b) s += m_[static_cast<size_t>(a * n + b)] * v_(k, who_[static_cast<size_t>(b)]);
                w(k, who_[static_cast<size_t>(a)]) = s;
            }
            for (int k = 0; k < K_; ++k) {
                for (int q = 0; q < k; ++q) take_out(w, k, q);
                double s = 0.0;
                for (int j = 0; j < c_.p.N; ++j) s += w(k, j) * w(k, j);
                if (s > 1e-18) for (int j = 0; j < c_.p.N; ++j) w(k, j) /= std::sqrt(s);
                else for (int a = 0; a < n; ++a) w(k, who_[static_cast<size_t>(a)]) = ((a * (k + 3)) % 7 - 3.0) / (2.0 * std::sqrt(static_cast<double>(n)));   // a start
            }
            v_ = w;
        }
        ready_ = true;
        return true;
    }
    const std::vector<int>& who() const { return who_; }
    void residual(Vec& x) const {                             // removes the factors from a vector over all markets
        for (int k = 0; k < K_; ++k) {
            double s = 0.0;
            for (int j : who_) s += v_(k, j) * x[static_cast<size_t>(j)];
            for (int j : who_) x[static_cast<size_t>(j)] -= s * v_(k, j);
        }
    }

private:
    static void take_out(Mat& w, int k, int q) {
        double s = 0.0;
        for (int j = 0; j < w.N; ++j) s += w(k, j) * w(q, j);
        for (int j = 0; j < w.N; ++j) w(k, j) -= s * w(q, j);
    }
    const Ctx& c_;
    Correlation corr_;
    int K_;
    Mat v_;
    std::vector<int> who_;
    Vec m_;
    bool ready_ = false;
};

// Trades what is left of the last `days` moves (without the last `skip`) after five common factors, and keeps the book itself
// free of these factors. sign = +1 follows the rest, -1 bets that it goes back. Kept for `days` / 5 days on average.
void residual_book(const Ctx& c, Mat& o, int days, int skip, double sign) {
    const int N = c.p.N;
    Factors f(c, 5, 250);
    Mat left(c.p.T, N, 0.0);                                   // the residual move of every day, by the factors of the day before
    Vec x(static_cast<size_t>(N)), sum(static_cast<size_t>(N), 0.0), smooth(static_cast<size_t>(N), 0.0);
    std::vector<int> seen(static_cast<size_t>(N), 0);
    const double keep = std::exp(-5.0 / days);
    bool ready = false;
    for (int t = 0; t < c.p.T; ++t) {
        if (ready) {
            for (int j = 0; j < N; ++j) x[static_cast<size_t>(j)] = has(c.d.z(t, j)) ? c.d.z(t, j) : 0.0;
            f.residual(x);
            for (int j : f.who()) left(t, j) = x[static_cast<size_t>(j)];
        }
        for (int j = 0; j < N; ++j) {
            const auto u = static_cast<size_t>(j);
            if (t - skip >= 0) sum[u] += left(t - skip, j);
            if (t - skip - days >= 0) sum[u] -= left(t - skip - days, j);
        }
        ready = f.step(t);
        if (!ready) continue;
        for (int j = 0; j < N; ++j) seen[static_cast<size_t>(j)] = c.d.live(t, j) == 1.0 ? seen[static_cast<size_t>(j)] + 1 : 0;
        for (size_t u = 0; u < x.size(); ++u) x[u] = seen[u] > days + skip ? sign * clip(sum[u] / std::sqrt(static_cast<double>(days)), -2.0, 2.0) : 0.0;
        f.residual(x);
        const double share = 1.0 / std::sqrt(static_cast<double>(f.who().size()));
        for (size_t u = 0; u < x.size(); ++u) {
            smooth[u] = keep * smooth[u] + (1.0 - keep) * x[u];
            if (c.d.live(t, static_cast<int>(u)) == 1.0 && seen[u] > days + skip) o(t, static_cast<int>(u)) = share * smooth[u];
        }
    }
}

}  // namespace

void add_spread_rules(std::vector<Rule>& r) {
    auto add = [&r](const std::string& name, const std::string& text, const Signal& f) {
        r.push_back({name, "spreads", "33 spreads held as packages: " + text, [f](const Ctx& c, Mat& o) { book(c, o, f); }, true});
    };
    const Signal carry = [](const Ctx&, const BasketSpec&, const Basket& b) { Vec y = carry_units(b.s, 20); for (double& v : y) if (has(v)) v = clip(2.0 * v, -2.0, 2.0); return y; };
    const Signal season = [](const Ctx& c, const BasketSpec&, const Basket& b) { return season_units(c, b); };
    const Signal value = [](const Ctx&, const BasketSpec& q, const Basket& b) {
        if (q.ratio == Ratio::Risk) return Vec(b.s.z.size(), kNaN);                      // their value in dollars means nothing
        if (q.ratio == Ratio::Contracts) return clipped(rank_units(b.s.price, 756), 2.0, -2.0);
        return clipped(rank_units(b.s.cumz, 756), 2.0, -2.0);
    };
    auto trend = [](int fast) { return Signal([fast](const Ctx&, const BasketSpec&, const Basket& b) { return clipped(trend_units(b.s.cumz, fast), 2.0); }); };
    for (int L : {10, 60, 250})
        add("spread_rev_" + std::to_string(L), "bet that the spread returns to its " + std::to_string(L) + "-day average",
            [L](const Ctx&, const BasketSpec&, const Basket& b) { return clipped(zscore(b.s.cumz, L), 2.0, -1.0); });
    add("spread_bands_60", "enter two deviations from the 60-day average, leave at the average, give up at four", [](const Ctx&, const BasketSpec&, const Basket& b) { return band_trade(zscore(b.s.cumz, 60)); });
    for (int L : {8, 32, 64})
        add("spread_trend_" + std::to_string(L), "follow the spread (average crossover " + std::to_string(L) + "/" + std::to_string(4 * L) + ")", trend(L));
    add("spread_carry", "hold the side that earns when prices stand still", carry);
    add("spread_season", "average of the same month in earlier years (refinery and harvest cycles)", season);
    add("spread_value_3y", "sell a margin or price ratio that is high for the last three years, buy a low one", value);
    add("spread_combo", "trend 32, carry, season and three-year value together", combine({trend(32), carry, season, value}));
    r.push_back({"computer_pairs", "stat arb", "every quarter the ten pairs with the strongest pull back in three years (cointegration test), traded at two deviations",
                 [](const Ctx& c, Mat& o) { computer_pairs(c, o); }, true});
    r.push_back({"residual_rev_5", "stat arb", "last week's move after taking out five common factors goes back; the book has no exposure to the factors",
                 [](const Ctx& c, Mat& o) { residual_book(c, o, 5, 0, -1.0); }, true});
    r.push_back({"residual_rev_20", "stat arb", "the same with the last month", [](const Ctx& c, Mat& o) { residual_book(c, o, 20, 0, -1.0); }, true});
    r.push_back({"residual_mom_250", "stat arb", "the last year (without the last month) after taking out five common factors goes on",
                 [](const Ctx& c, Mat& o) { residual_book(c, o, 230, 20, 1.0); }, true});
}

}  // namespace cme
