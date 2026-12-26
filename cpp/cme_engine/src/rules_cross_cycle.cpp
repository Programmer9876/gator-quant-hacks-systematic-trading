// rules_cross_cycle.cpp -- boom and bust: ride a bubble and get off when it breaks, sell the broken one, buy after a crash once the
// panic is over; and the slower cycles of credit, the yield curve and commodity shortages.
//
// "Large" is always measured against the market's own volatility, so the same rule fits a bond and natural gas: a year's normal move is
// sqrt(252) daily standard deviations.
#include "cross.hpp"

namespace cme {
namespace {

using std::size_t;

double normal_move(int days) { return std::sqrt(static_cast<double>(days)); }

// Straight-line and curved fit of a path over n days: slope and curvature in standard errors, and the share of the variation explained.
struct Curve { double slope = 0.0, bend = 0.0, r2 = 0.0; };
Curve curve(const double* y, int n) {
    // x from -1 to 1; the second regressor x^2 - mean(x^2) is orthogonal to x and to the constant.
    double sxx = 0.0, m2 = 0.0;
    for (int i = 0; i < n; ++i) { const double x = 2.0 * i / (n - 1) - 1.0; m2 += x * x; }
    m2 /= n;
    double sqq = 0.0, sxy = 0.0, sqy = 0.0, my = 0.0;
    for (int i = 0; i < n; ++i) my += y[i];
    my /= n;
    double syy = 0.0;
    for (int i = 0; i < n; ++i) {
        const double x = 2.0 * i / (n - 1) - 1.0, q = x * x - m2, e = y[i] - my;
        sxx += x * x; sqq += q * q; sxy += x * e; sqy += q * e; syy += e * e;
    }
    Curve c;
    if (!(syy > 0.0)) return c;
    c.slope = sxy / sxx; c.bend = sqy / sqq;
    c.r2 = (c.slope * sxy + c.bend * sqy) / syy;
    return c;
}

}  // namespace

void add_cycle_rules(std::vector<Rule>& r) {
    r.push_back({"bubble_ride", "boom and bust", "a year's rise of 1.5 normal years that is speeding up: long until the price closes below its 100-day average; the mirror image for a collapse",
                 [](const Ctx& c, Mat& o) {
                     per_market(c, o, [](const Line& s, Vec& y) {
                         const Vec m = sma(s.adj, 100);
                         double pos = 0.0;
                         for (size_t k = 252; k < y.size(); ++k) {
                             if (!has(m[k]) || !has(s.cumz[k - 252])) continue;
                             const double year = (s.cumz[k] - s.cumz[k - 252]) / normal_move(252), half = s.cumz[k] - s.cumz[k - 126], before = s.cumz[k - 126] - s.cumz[k - 252];
                             if (pos > 0.0 && above(m[k], s.adj[k], s.sig[k])) pos = 0.0;
                             if (pos < 0.0 && above(s.adj[k], m[k], s.sig[k])) pos = 0.0;
                             if (year > 1.5 && half > before && above(s.adj[k], m[k], s.sig[k])) pos = 1.0;
                             if (year < -1.5 && half < before && above(m[k], s.adj[k], s.sig[k])) pos = -1.0;
                             y[k] = pos;
                         }
                     });
                 }});
    r.push_back({"bubble_burst", "boom and bust", "a rise of two normal years within two years is broken (close below the 100-day average): short for up to half a year or until the price is back above it",
                 [](const Ctx& c, Mat& o) {
                     per_market(c, o, [](const Line& s, Vec& y) {
                         const Vec m = sma(s.adj, 100), top = moving_max(s.cumz, 126);
                         int left = 0, armed = 0;
                         for (size_t k = 504; k < y.size(); ++k) {
                             if (!has(m[k]) || !has(s.cumz[k - 504]) || !has(top[k])) continue;
                             if (above(s.adj[k], m[k], s.sig[k])) left = 0;
                             const Vec::const_iterator a = s.cumz.begin() + static_cast<std::ptrdiff_t>(k) - 504, b = s.cumz.begin() + static_cast<std::ptrdiff_t>(k) - 125;
                             if (s.cumz[k] >= top[k] && s.cumz[k] - *std::min_element(a, b) > 2.0 * normal_move(252)) armed = 126;      // a new high after a boom
                             if (armed > 0 && above(m[k], s.adj[k], s.sig[k]) && left == 0) { left = 126; armed = 0; }
                             y[k] = left > 0 ? -1.0 : 0.0;
                             if (left > 0) --left;
                             if (armed > 0) --armed;
                         }
                     });
                 }});
    r.push_back({"crash_rebound", "boom and bust", "at least 1.5 normal years below the two-year high, volatility a quarter below its peak of the last half year and the price back above its 50-day average: long for up to half a year",
                 [](const Ctx& c, Mat& o) {
                     per_market(c, o, [](const Line& s, Vec& y) {
                         const Vec m = sma(s.adj, 50), v = stdev(s.chg, 21), vp = moving_max(v, 126), top = moving_max(s.cumz, 504);
                         int left = 0;
                         bool ready = true;                                    // one trade per fall below the average
                         for (size_t k = 504; k < y.size(); ++k) {
                             if (!has(m[k]) || !has(top[k]) || !has(vp[k])) continue;
                             if (above(m[k], s.adj[k], s.sig[k])) { left = 0; ready = true; }
                             if (ready && above(s.adj[k], m[k], s.sig[k]) && s.cumz[k] < top[k] - 1.5 * normal_move(252) && above(0.75 * vp[k], v[k], s.sig[k])) { left = 126; ready = false; }
                             y[k] = left > 0 ? 1.0 : 0.0;
                             if (left > 0) --left;
                         }
                     });
                 }});
    r.push_back({"long_cycle", "boom and bust", "three years down and the last half year up: the bust is over, buy; three years up and the last half year down: the boom is over, sell",
                 [](const Ctx& c, Mat& o) {
                     per_market(c, o, [](const Line& s, Vec& y) {
                         for (size_t k = 882; k < y.size(); ++k) {
                             if (!has(s.cumz[k - 882])) continue;
                             const double slow = (s.cumz[k - 126] - s.cumz[k - 882]) / normal_move(756), quick = (s.cumz[k] - s.cumz[k - 126]) / normal_move(126);
                             y[k] = slow * quick < 0.0 ? (quick > 0.0 ? 1.0 : -1.0) * std::sqrt(std::fabs(slow * quick)) : 0.0;
                         }
                     });
                 }});
    r.push_back({"shortage", "boom and bust", "commodities at the edge of their three-year range: with the curve. Dear and scarce (positive roll yield) or cheap and scarce: long; dear or cheap with full stores: short",
                 [](const Ctx& c, Mat& o) {
                     per_market(c, o, [&c](const Line& s, Vec& y) {
                         const std::string& g = c.p.cls[static_cast<size_t>(s.j)];
                         if (g != "ENERGY" && g != "GRAINS" && g != "METALS" && g != "MEATS") return;
                         const Vec hi = moving_max(s.adj, 756), lo = moving_min(s.adj, 756), q = carry_units(s, 20);
                         for (size_t k = 0; k < y.size(); ++k) {
                             if (!has(hi[k]) || !(hi[k] > lo[k]) || !has(q[k])) continue;
                             const double place = (s.adj[k] - lo[k]) / (hi[k] - lo[k]);
                             y[k] = above(place, 0.85, 1.0) || above(0.15, place, 1.0) ? (q[k] > 0.0 ? 1.0 : -1.0) : 0.0;
                         }
                     });
                 }});
    r.push_back({"parabola_fade", "boom and bust", "a path of half a year that bends upwards ever faster (curved fit explains 90%) cannot last: short; the mirror image: long (after Sornette)",
                 [](const Ctx& c, Mat& o) {
                     per_market(c, o, [](const Line& s, Vec& y) {
                         for (size_t k = 125; k < y.size(); ++k) {
                             if (!has(s.cumz[k - 125])) continue;
                             const Curve q = curve(&s.cumz[k - 125], 126);
                             y[k] = q.r2 > 0.9 && above(q.slope * q.bend, 0.0, q.slope * q.slope) ? (q.slope > 0.0 ? -1.0 : 1.0) : 0.0;
                         }
                     });
                 }});
    r.push_back({"calm_before_storm", "boom and bust", "stocks: long, but only half after three quiet months (volatility in the lowest fifth of three years), double when volatility is falling from the highest fifth",
                 [](const Ctx& c, Mat& o) {
                     per_market(c, o, [&c](const Line& s, Vec& y) {
                         if (c.p.cls[static_cast<size_t>(s.j)] != "EQUITY") return;
                         const Vec v = stdev(s.z, 63);
                         for (size_t k = 63 + 756; k < y.size(); ++k) {
                             if (!has(v[k - 755])) continue;
                             int below = 0;
                             for (size_t i = k - 755; i < k; ++i) below += above(v[k], v[i], 1.0);
                             const double place = below / 755.0;
                             y[k] = place < 0.2 ? 0.5 : place > 0.8 && above(v[k - 21], v[k], 1.0) ? 2.0 : 1.0;
                         }
                     });
                 }});
    auto add = [&r](const std::string& name, const std::string& text, const std::function<void(const Ctx&, Book&)>& f) {
        r.push_back({name, "boom and bust", text, [f](const Ctx& c, Mat& o) { Book b(c, o); f(c, b); }, true});
    };
    add("recession_switch", "stocks, but five-year notes instead when the yield curve was inverted in the last 18 months and the S&P is below its 200-day average", [](const Ctx& c, Book& b) {
        const Vec ten = gauge(c, "_TNX"), bill = gauge(c, "_IRX");
        const int j = c.p.find("ES");
        if (j < 0) return;
        const Line& s = line_of(c, j);
        const Vec m = sma(s.adj, 200);
        Vec over(m.size(), kNaN);
        for (size_t k = 0; k < m.size(); ++k) if (has(m[k])) over[k] = above(s.adj[k], m[k], s.sig[k]) ? 1.0 : 0.0;
        const Vec up = by_row(c, s, over);
        Vec eq(up.size(), kNaN), no = eq;
        int since = 1 << 20;
        for (size_t t = 0; t < up.size(); ++t) {
            if (has(ten[t]) && has(bill[t]) && ten[t] < bill[t]) since = 0; else ++since;
            if (!has(up[t])) continue;
            const bool out = since <= 378 && up[t] == 0.0;
            eq[t] = out ? 0.0 : 1.0; no[t] = out ? 1.0 : 0.0;
        }
        b.market("ES", eq); b.market("ZF", no);
    });
    add("credit_cycle", "stocks while high-yield bonds beat Treasuries over the last 200 days, five-year notes otherwise (data from 2007)", [](const Ctx& c, Book& b) {
        const Vec h = gauge(c, "_HYG"), q = gauge(c, "_IEF");
        Vec x(h.size(), kNaN);
        for (size_t t = 0; t < x.size(); ++t) if (has(h[t]) && has(q[t])) x[t] = std::log(h[t] / q[t]);
        // The first quote of the younger fund starts the average.
        const Vec m = sma(x, 200);
        Vec eq(x.size(), kNaN), no = eq;
        for (size_t t = 0; t < x.size(); ++t) if (has(m[t])) { eq[t] = x[t] > m[t] ? 1.0 : 0.0; no[t] = 1.0 - eq[t]; }
        b.market("ES", eq); b.market("ZF", no);
    });
    add("breadth", "how many risky markets (stocks, metals, energy, commodity currencies) have risen in the last half year? Most: stocks. Few: Treasury notes", [](const Ctx& c, Book& b) {
        std::vector<Vec> up;
        for (const char* m : {"ES", "NQ", "RTY", "EMD", "YM", "HG", "SI", "PL", "PA", "CL", "HO", "RB", "6A", "6C", "6N", "6M"}) {
            const int j = c.p.find(m);
            if (j < 0) continue;
            const Line& s = line_of(c, j);
            Vec y(s.adj.size(), kNaN);
            for (size_t k = 126; k < y.size(); ++k) y[k] = above(s.adj[k], s.adj[k - 126], s.sig[k]) ? 1.0 : 0.0;
            up.push_back(by_row(c, s, y));
        }
        Vec eq(static_cast<size_t>(c.p.T), kNaN), no = eq;
        for (size_t t = 0; t < eq.size(); ++t) {
            double s = 0.0;
            int n = 0;
            for (const auto& u : up) if (has(u[t])) { s += u[t]; ++n; }
            if (n >= 6) { eq[t] = clip(3.0 * s / n - 1.0, 0.0, 1.0); no[t] = 1.0 - eq[t]; }       // a third: nothing, two thirds: all in stocks
        }
        b.market("ES", eq); b.market("ZN", no);
    });
}

}  // namespace cme
