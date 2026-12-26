// rules_cross_lead.cpp -- one market moves first and another follows; hedges; and volatility futures (VX, panel cross_dev only).
//
// Every rule comes from a published idea or from a plain economic link (a commodity exporter's currency follows its export). The
// sign was written down before the test: a rule that loses is a result, it is not turned around afterwards.
#include "cross.hpp"

namespace cme {
namespace {

using std::size_t;

Vec path(const Ctx& c, const std::string& sym) {              // moves in standard deviations, summed up, by row
    const int j = c.p.find(sym);
    if (j < 0) return Vec(static_cast<size_t>(c.p.T), kNaN);
    const Line& s = line_of(c, j);
    return by_row(c, s, s.cumz);
}

Vec trend_of(const Ctx& c, const std::string& sym, int fast) {
    const int j = c.p.find(sym);
    if (j < 0) return Vec(static_cast<size_t>(c.p.T), kNaN);
    const Line& s = line_of(c, j);
    return by_row(c, s, trend_units(s.cumz, fast));
}

Vec capped(Vec x, double k, double cap = 2.0) {
    for (double& v : x) if (has(v)) v = clip(k * v, -cap, cap);
    return x;
}

Vec minus(Vec a, const Vec& b) { for (size_t t = 0; t < a.size(); ++t) a[t] -= b[t]; return a; }

// Move over the last n rows in standard deviations of n days.
Vec move(const Vec& x, int n) {
    Vec y(x.size(), kNaN);
    for (size_t t = static_cast<size_t>(n); t < x.size(); ++t) y[t] = (x[t] - x[t - static_cast<size_t>(n)]) / std::sqrt(static_cast<double>(n));
    return y;
}

// Correlation of two markets' daily moves over the past (halflife 60 days), known at the close.
Vec correlation(const Ctx& c, const std::string& a, const std::string& b) {
    const int i = c.p.find(a), j = c.p.find(b);
    Vec y(static_cast<size_t>(c.p.T), kNaN);
    if (i < 0 || j < 0) return y;
    double ab = 0.0, aa = 0.0, bb = 0.0;
    const double q = std::pow(0.5, 1.0 / 60.0);
    int n = 0;
    for (int t = 0; t < c.p.T; ++t) {
        const double x = c.d.z(t, i), z = c.d.z(t, j);
        if (has(x) && has(z)) { ab = q * ab + x * z; aa = q * aa + x * x; bb = q * bb + z * z; ++n; }
        if (n >= 60 && aa > 0.0 && bb > 0.0) y[static_cast<size_t>(t)] = ab / std::sqrt(aa * bb);
    }
    return y;
}

using Fill = std::function<void(const Ctx&, Book&)>;

// Realised volatility of the S&P future over n days, in points of the VIX.
Vec realised(const Ctx& c, int n) {
    const int j = c.p.find("ES");
    if (j < 0) return Vec(static_cast<size_t>(c.p.T), kNaN);
    const Line& s = line_of(c, j);
    Vec r(s.price.size(), kNaN);
    for (size_t k = 1; k < r.size(); ++k) r[k] = std::pow(s.chg[k] / s.price[k - 1], 2.0);
    Vec v = sma(r, n);
    for (double& x : v) if (has(x)) x = 100.0 * std::sqrt(kDaysPerYear * x);
    return by_row(c, s, v);
}

// Roll yield of the VIX future in points per day: what a long position earns if the curve stays as it is.
Vec vx_roll(const Ctx& c) {
    const int j = c.p.find("VX");
    if (j < 0) return Vec(static_cast<size_t>(c.p.T), kNaN);
    const Line& s = line_of(c, j);
    Vec y(s.price.size(), kNaN);
    double last = kNaN;
    int age = 99;
    for (size_t k = 0; k < y.size(); ++k) {
        const double x = c.p.carry(s.t[k], j);
        if (has(x)) { last = x / kDaysPerYear; age = 0; } else ++age;
        if (age <= 10) y[k] = last;
    }
    return by_row(c, s, y);
}

// Simon and Campasano (2014): short the VIX future when it stands so far above the index that it loses 0.10 a day by waiting, long when it
// gains 0.10 a day; leave when that falls below 0.05.
Vec roll_switch(const Ctx& c) {
    const Vec r = vx_roll(c);
    Vec y(r.size(), kNaN);
    double pos = 0.0;
    for (size_t t = 0; t < r.size(); ++t) {
        if (!has(r[t])) { pos = 0.0; continue; }
        if (pos < 0.0 && r[t] > -0.05) pos = 0.0;
        if (pos > 0.0 && r[t] < 0.05) pos = 0.0;
        if (r[t] < -0.10) pos = -1.0;
        if (r[t] > 0.10) pos = 1.0;
        y[t] = pos;
    }
    return y;
}

Vec times(Vec a, const Vec& b, double k = 1.0) { for (size_t t = 0; t < a.size(); ++t) a[t] *= k * b[t]; return a; }

Vec always(const Ctx& c, double x) { return Vec(static_cast<size_t>(c.p.T), x); }

// Follow the neighbours: the trend of the markets that moved like this one in the past, without its own.
void neighbours(const Ctx& c, Mat& o, int fast) {
    Mat own(c.p.T, c.p.N);
    for (int j = 0; j < c.p.N; ++j) {
        const Line& s = line_of(c, j);
        const Vec y = by_row(c, s, trend_units(s.cumz, fast));
        for (int t = 0; t < c.p.T; ++t) own(t, j) = y[static_cast<size_t>(t)];
    }
    Correlation q(c.d, 500);
    for (int t = 0; t < c.p.T; ++t) {
        q.step(t);
        for (int j = 0; j < c.p.N; ++j) {
            if (c.d.live(t, j) != 1.0) continue;
            double s = 0.0, w = 0.0;
            for (int i = 0; i < c.p.N; ++i) {
                if (i == j || c.d.live(t, i) != 1.0 || !has(own(t, i))) continue;
                const double r = i > j ? q.at(i, j) : q.at(j, i);
                if (std::fabs(r) < 0.2) continue;                        // hardly related
                s += r * own(t, i); w += std::fabs(r);
            }
            if (w > 0.0) o(t, j) = s / w;
        }
    }
}

// A finished forecast table (0 = flat, 10 = average) as positions, plus a position in `hedge` that takes out its past co-movement with it.
void hedged_mix(const Ctx& c, Mat& o, const std::string& name, const std::string& hedge) {
    const int h = c.p.find(hedge);
    if (h < 0) return;
    const Mat f = forecast(rule(name), c);
    Correlation q(c.d, 125);
    Vec w(static_cast<size_t>(c.p.N));
    for (int t = 0; t < c.p.T; ++t) {
        q.step(t);
        if (c.d.live(t, h) != 1.0) continue;
        risk_shares(c.p, c.d, f, t, w.data());
        double beta = 0.0;
        for (int j = 0; j < c.p.N; ++j) {
            const double x = w[static_cast<size_t>(j)];
            if (x <= 0.0) continue;
            o(t, j) = x * f(t, j) / kForecastAvg;
            if (j != h) beta += o(t, j) * (j > h ? q.at(j, h) : q.at(h, j));
        }
        o(t, h) = -beta;                                              // instead of its own forecast
    }
}

}  // namespace

void add_lead_rules(std::vector<Rule>& r) {
    auto add = [&r](const std::string& name, const std::string& family, const std::string& text, const Fill& f) {
        r.push_back({name, family, text, [f](const Ctx& c, Mat& o) { Book b(c, o); f(c, b); }, true});
    };
    // ---------------------------------------------------------------- lead and lag
    add("oil_to_stocks", "lead-lag", "a rise of oil in the last month is bad for stocks in the next (Driesprong, Jacobsen, Maat 2008)", [](const Ctx& c, Book& b) {
        const Vec x = capped(move(path(c, "CL"), 21), -1.0);
        for (const char* m : {"ES", "NQ", "YM", "RTY"}) b.market(m, x, 0.25);
    });
    add("oil_to_bonds", "lead-lag", "rising oil means inflation: sell bonds (three-month trend)", [](const Ctx& c, Book& b) {
        const Vec x = capped(trend_of(c, "CL", 16), -1.0);
        for (const char* m : {"ZF", "ZN", "ZB"}) b.market(m, x, 1.0 / 3.0);
    });
    add("copper_gold_to_bonds", "lead-lag", "copper gaining on gold = growth and higher yields: sell bonds", [](const Ctx& c, Book& b) {
        const Vec x = capped(minus(trend_of(c, "HG", 16), trend_of(c, "GC", 16)), -0.7);
        for (const char* m : {"ZF", "ZN", "ZB"}) b.market(m, x, 1.0 / 3.0);
    });
    add("exports_to_currency", "lead-lag", "currencies follow what the country sells: oil for Canada and Mexico, metals for Australia, milk for New Zealand, soy for Brazil", [](const Ctx& c, Book& b) {
        const Vec oil = trend_of(c, "CL", 16), hg = trend_of(c, "HG", 16), gc = trend_of(c, "GC", 16);
        Vec metal = hg;
        for (size_t t = 0; t < metal.size(); ++t) metal[t] = 0.7 * (hg[t] + gc[t]);
        b.market("6C", capped(oil, 1.0), 0.2); b.market("6M", capped(oil, 1.0), 0.2); b.market("6A", capped(metal, 1.0), 0.2);
        b.market("6N", capped(trend_of(c, "DC", 16), 1.0), 0.2); b.market("6L", capped(trend_of(c, "ZS", 16), 1.0), 0.2);
    });
    add("dollar_to_commodities", "lead-lag", "a rising dollar index is bad for metals, energy and grains", [](const Ctx& c, Book& b) {
        const Vec x = capped(trend_of(c, "_DX", 16), -1.0);
        for (const char* m : {"GC", "SI", "HG", "CL", "HO", "ZC", "ZW", "ZS"}) b.market(m, x, 0.125);
    });
    add("yields_to_gold", "lead-lag", "falling five-year yields are good for gold and silver", [](const Ctx& c, Book& b) {
        const Vec x = capped(trend_of(c, "_FVX", 16), -1.0);
        b.market("GC", x, 0.5); b.market("SI", x, 0.5);
    });
    add("corn_to_cattle", "lead-lag", "dear corn makes feeder cattle cheap", [](const Ctx& c, Book& b) { b.market("GF", capped(trend_of(c, "ZC", 16), -1.0)); });
    add("risk_currencies_to_stocks", "lead-lag", "the Australian dollar gaining on the yen = appetite for risk: buy stocks", [](const Ctx& c, Book& b) {
        const Vec x = capped(minus(trend_of(c, "6A", 8), trend_of(c, "6J", 8)), 0.7);
        for (const char* m : {"ES", "NQ", "YM", "RTY"}) b.market(m, x, 0.25);
    });
    add("credit_to_stocks", "lead-lag", "high-yield bonds gaining on Treasuries: buy stocks (data from 2007)", [](const Ctx& c, Book& b) {
        const Vec x = capped(minus(trend_of(c, "_HYG", 8), trend_of(c, "_IEF", 8)), 0.7);
        for (const char* m : {"ES", "NQ", "YM", "RTY"}) b.market(m, x, 0.25);
    });
    add("steep_curve_to_bonds", "lead-lag", "a steep yield curve pays for holding bonds: size by its slope against the last ten years", [](const Ctx& c, Book& b) {
        const Vec ten = gauge(c, "_TNX"), bill = gauge(c, "_IRX");
        Vec s = minus(ten, bill), y(s.size(), kNaN);
        double m = 0.0, v = 0.0;
        int n = 0;
        for (size_t t = 0; t < s.size(); ++t) {
            if (!has(s[t])) continue;
            ++n;
            const double q = std::max(1.0 / n, 1.0 / 2520.0), e = s[t] - m;
            m += q * e; v += q * (e * (s[t] - m) - v);
            if (n >= 1260 && v > 0.0) y[t] = clip((s[t] - m) / std::sqrt(v), -2.0, 2.0);
        }
        for (const char* k : {"ZF", "ZN", "ZB"}) b.market(k, y, 1.0 / 3.0);
    });
    add("flight_to_bonds", "lead-lag", "after a week in which stocks fell hard (more than 1.5 deviations) hold Treasury notes for a week", [](const Ctx& c, Book& b) {
        const Vec m = move(path(c, "ES"), 5);
        Vec y(m.size(), kNaN);
        int left = 0;
        for (size_t t = 0; t < m.size(); ++t) { if (has(m[t]) && m[t] < -1.5) left = 5; y[t] = left > 0 ? 1.0 : 0.0; if (left > 0) --left; }
        b.market("ZF", y, 0.5); b.market("ZN", y, 0.5);
    });
    for (int L : {16, 64})
        r.push_back({"neighbours_" + std::to_string(L), "lead-lag", "trend of the markets that moved alike in the past, without the market itself (crossover " + std::to_string(L) + "/" + std::to_string(4 * L) + ")",
                     [L](const Ctx& c, Mat& o) { neighbours(c, o, L); }});
    // ---------------------------------------------------------------- hedges
    r.push_back({"trend_hedged", "hedge", "all classic trend rules, with an S&P position that takes out the book's co-movement with stocks", [](const Ctx& c, Mat& o) { hedged_mix(c, o, "combo_trend", "ES"); }, true});
    r.push_back({"carry_hedged", "hedge", "all classic carry rules, hedged against stocks in the same way", [](const Ctx& c, Mat& o) { hedged_mix(c, o, "combo_carry", "ES"); }, true});
    r.push_back({"mix_hedged", "hedge", "the full classic mix, hedged against stocks in the same way", [](const Ctx& c, Mat& o) { hedged_mix(c, o, "combo_all", "ES"); }, true});
    add("stocks_and_bonds", "hedge", "S&P and ten-year notes with the same risk, always long", [](const Ctx& c, Book& b) { b.market("ES", always(c, 0.5)); b.market("ZN", always(c, 0.5)); });
    add("stocks_bonds_gold", "hedge", "S&P, ten-year notes and gold with the same risk, always long", [](const Ctx& c, Book& b) { for (const char* m : {"ES", "ZN", "GC"}) b.market(m, always(c, 1.0 / 3.0)); });
    add("stocks_vix_hedge", "hedge", "S&P with a constant quarter of its risk in long VIX futures as insurance", [](const Ctx& c, Book& b) { b.market("ES", always(c, 1.0)); b.market("VX", always(c, 0.25)); });
    add("stocks_vix_hedge_cheap", "hedge", "S&P with half of its risk in long VIX futures, but only while waiting costs less than 0.05 a day", [](const Ctx& c, Book& b) {
        Vec x = vx_roll(c);
        for (double& v : x) if (has(v)) v = v > -0.05 ? 0.5 : 0.0;
        b.market("ES", always(c, 1.0)); b.market("VX", x);
    });
    // ---------------------------------------------------------------- volatility futures
    add("vx_short", "volatility", "always short the VIX future: the plain insurance premium", [](const Ctx& c, Book& b) { b.market("VX", always(c, -1.0)); });
    add("vx_carry", "volatility", "VIX future by its roll yield, in proportion", [](const Ctx& c, Book& b) {
        const int j = c.p.find("VX");
        if (j < 0) return;
        const Line& s = line_of(c, j);
        b.market("VX", capped(by_row(c, s, carry_units(s, 5)), 1.0));
    });
    add("vx_roll_switch", "volatility", "short in a steep curve, long in an inverted one (Simon, Campasano 2014), without a hedge", [](const Ctx& c, Book& b) { b.market("VX", roll_switch(c)); });
    add("vx_roll_hedged", "volatility", "the same, hedged with the S&P future by their past correlation", [](const Ctx& c, Book& b) {
        const Vec x = roll_switch(c);
        b.market("VX", x); b.market("ES", times(x, correlation(c, "VX", "ES"), -1.0));
    });
    add("vx_calm_only", "volatility", "short the VIX future only while the VIX is below its three-month brother and below 25", [](const Ctx& c, Book& b) {
        const Vec v = gauge(c, "_VIX"), q = gauge(c, "_VIX3M");
        Vec y(v.size(), kNaN);
        for (size_t t = 0; t < y.size(); ++t) if (has(v[t]) && has(q[t])) y[t] = v[t] < 0.95 * q[t] && v[t] < 25.0 ? -1.0 : 0.0;
        b.market("VX", y);
    });
    add("vix_curve_to_stocks", "volatility", "long the S&P while the VIX is below its three-month brother, short when it is above", [](const Ctx& c, Book& b) {
        const Vec v = gauge(c, "_VIX"), q = gauge(c, "_VIX3M");
        Vec y(v.size(), kNaN);
        for (size_t t = 0; t < y.size(); ++t) if (has(v[t]) && has(q[t])) y[t] = v[t] < q[t] ? 1.0 : -1.0;
        b.market("ES", y);
    });
    add("vix_premium_to_stocks", "volatility", "long the S&P in proportion to VIX minus the volatility that really came in the last month (Bollerslev et al. 2009)", [](const Ctx& c, Book& b) {
        const Vec v = gauge(c, "_VIX"), h = realised(c, 21);
        Vec y(v.size(), kNaN);
        for (size_t t = 0; t < y.size(); ++t) if (has(v[t]) && has(h[t])) y[t] = clip((v[t] - h[t]) / 4.0, -2.0, 2.0);
        b.market("ES", y);
    });
    add("vix_spike_to_stocks", "volatility", "buy the S&P for a month when the VIX has been 1.5 times its 60-day average and has come down by a tenth from its peak", [](const Ctx& c, Book& b) {
        const Vec v = gauge(c, "_VIX"), m = sma(v, 60);
        Vec y(v.size(), kNaN);
        double peak = 0.0;
        int left = 0;
        for (size_t t = 0; t < y.size(); ++t) {
            if (has(v[t]) && has(m[t])) {
                if (v[t] > 1.5 * m[t]) peak = std::max(peak, v[t]);
                if (peak > 0.0 && v[t] < 0.9 * peak) { left = 21; peak = 0.0; }
            }
            y[t] = left > 0 ? 1.0 : 0.0;                                  // the month goes on, and ends, on days without a VIX as well
            if (left > 0) --left;
        }
        b.market("ES", y);
    });
}

}  // namespace cme
