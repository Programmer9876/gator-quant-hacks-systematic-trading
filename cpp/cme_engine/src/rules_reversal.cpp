// rules_reversal.cpp -- "what moved too far comes back": RSI, Bollinger bands, short-term reversal.
#include "rules.hpp"

namespace cme {
namespace {

using std::size_t;

// Prices move in ticks, so x sits EXACTLY on a limit now and then. Within kTie of a limit counts as on it; otherwise the
// last digit of a sum (which depends on the compiler) would decide about a trade.
constexpr double kTie = 1e-9;

// Textbook band logic: go long when x falls below `lo`, short when it rises above `hi`, leave at `mid`.
void bands(const Vec& x, double lo, double hi, double mid, Vec& y) {
    double pos = 0.0;
    for (size_t k = 0; k < x.size(); ++k) {
        if (!has(x[k])) continue;
        if ((pos > 0.0 && x[k] >= mid - kTie) || (pos < 0.0 && x[k] <= mid + kTie)) pos = 0.0;
        if (x[k] < lo - kTie) pos = 1.0;
        if (x[k] > hi + kTie) pos = -1.0;
        y[k] = pos;
    }
}

Vec zscore(const Vec& x, int n) {
    const Vec m = sma(x, n), s = stdev(x, n);
    Vec y(x.size(), kNaN);
    for (size_t k = 0; k < x.size(); ++k) if (has(s[k]) && s[k] > 0.0) y[k] = (x[k] - m[k]) / s[k];
    return y;
}

}  // namespace

void add_reversal_rules(std::vector<Rule>& r) {
    for (int L : {1, 5, 21})
        r.push_back({"rev_" + std::to_string(L), "reversal", "bet against the move of the last " + std::to_string(L) + (L == 1 ? " day" : " days"),
                     [L](const Ctx& c, Mat& o) {
                         per_market(c, o, [L](const Line& s, Vec& y) { for (size_t k = static_cast<size_t>(L); k < y.size(); ++k) y[k] = s.cumz[k - static_cast<size_t>(L)] - s.cumz[k]; });
                     }});
    r.push_back({"rsi_2", "reversal", "Connors without his 200-day filter: buy when the 2-day RSI is below 10, sell above 90, leave at 50",
                 [](const Ctx& c, Mat& o) { per_market(c, o, [](const Line& s, Vec& y) { bands(rsi(s.chg, 2), 10.0, 90.0, 50.0, y); }); }});
    r.push_back({"rsi_14", "reversal", "Wilder: buy when the 14-day RSI is below 30, sell above 70, leave at 50",
                 [](const Ctx& c, Mat& o) { per_market(c, o, [](const Line& s, Vec& y) { bands(rsi(s.chg, 14), 30.0, 70.0, 50.0, y); }); }});
    r.push_back({"bollinger_20", "reversal", "buy below the lower Bollinger band (20 days, 2 deviations), sell above the upper one, leave at the average",
                 [](const Ctx& c, Mat& o) { per_market(c, o, [](const Line& s, Vec& y) { bands(zscore(s.adj, 20), -2.0, 2.0, 0.0, y); }); }});
    for (int L : {60, 250})
        r.push_back({"zscore_" + std::to_string(L), "reversal", "distance from the " + std::to_string(L) + "-day average in standard deviations, bet on the way back",
                     [L](const Ctx& c, Mat& o) { per_market(c, o, [L](const Line& s, Vec& y) { y = zscore(s.adj, L); for (double& v : y) v = -v; }); }});
    r.push_back({"dip_in_uptrend", "reversal", "Connors: 2-day RSI dips, but only in the direction of the 200-day trend",
                 [](const Ctx& c, Mat& o) {
                     per_market(c, o, [](const Line& s, Vec& y) {
                         const Vec q = rsi(s.chg, 2), m = sma(s.adj, 200);
                         double pos = 0.0;
                         for (size_t k = 0; k < y.size(); ++k) {
                             if (!has(m[k]) || !has(q[k])) continue;
                             const bool up = s.adj[k] > m[k] + 1e-10;
                             if ((pos > 0.0 && (q[k] >= 50.0 - kTie || !up)) || (pos < 0.0 && (q[k] <= 50.0 + kTie || up))) pos = 0.0;
                             if (up && q[k] < 10.0 - kTie) pos = 1.0;
                             if (!up && q[k] > 90.0 + kTie) pos = -1.0;
                             y[k] = pos;
                         }
                     });
                 }});
    r.push_back({"dip_trend_smooth", "reversal", "distance from the 5-day average, used only when it points the same way as the 16/64 trend (Carver)",
                 [](const Ctx& c, Mat& o) {
                     per_market(c, o, [](const Line& s, Vec& y) {
                         const Vec e = ema(s.adj, 5), a = ema(s.adj, 16), b = ema(s.adj, 64);
                         for (size_t k = 64; k < y.size(); ++k) {
                             if (!has(s.sig[k]) || !(s.sig[k] > 0.0)) continue;
                             const double x = (e[k] - s.adj[k]) / s.sig[k], tr = a[k] - b[k];
                             y[k] = x * tr > 0.0 ? x : 0.0;
                         }
                     });
                 }});
}

}  // namespace cme
