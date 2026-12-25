// rules_trend.cpp -- "what went up keeps going up": moving averages, momentum, breakouts.
#include "rules.hpp"

namespace cme {
namespace {

using std::size_t;

Vec lagged_diff(const Vec& x, int n) {
    Vec y(x.size(), kNaN);
    for (size_t i = static_cast<size_t>(n); i < x.size(); ++i) y[i] = x[i] - x[i - static_cast<size_t>(n)];
    return y;
}

// Fast minus slow exponential average of the back-adjusted price, in units of daily volatility.
Vec ewmac(const Line& s, int fast) {
    const Vec a = ema(s.adj, fast), b = ema(s.adj, 4.0 * fast);
    Vec y(a.size(), kNaN);
    for (size_t k = static_cast<size_t>(4 * fast); k < a.size(); ++k) if (has(s.sig[k]) && s.sig[k] > 0.0) y[k] = (a[k] - b[k]) / s.sig[k];
    return y;
}

// Differences below 1e-10 are rounding, not a direction (the smallest price step of any market is 5e-7).
constexpr double kTie = 1e-10;
// A price that rises by the same step every day has a t-value without limit, and scale_forecast() would divide the forecasts of all markets by it for
// ever. Real markets reached 119 up to 2018.
constexpr double kMaxT = 200.0;
double sign(double x) { return x > kTie ? 1.0 : x < -kTie ? -1.0 : 0.0; }

}  // namespace

void add_trend_rules(std::vector<Rule>& r) {
    for (int L : {2, 4, 8, 16, 32, 64})
        r.push_back({"ewmac_" + std::to_string(L), "trend", "exponential average crossover " + std::to_string(L) + "/" + std::to_string(4 * L) + " days",
                     [L](const Ctx& c, Mat& o) { per_market(c, o, [L](const Line& s, Vec& y) { y = ewmac(s, L); }); }});
    for (int L : {21, 63, 126, 252})
        r.push_back({"tsmom_" + std::to_string(L), "trend", "sign of the return over the last " + std::to_string(L) + " days (Moskowitz, Ooi, Pedersen 2012)",
                     [L](const Ctx& c, Mat& o) {
                         per_market(c, o, [L](const Line& s, Vec& y) { y = lagged_diff(s.adj, L); for (double& v : y) if (has(v)) v = sign(v); });
                     }});
    for (int L : {21, 63, 126, 252})
        r.push_back({"zmom_" + std::to_string(L), "trend", "size of the volatility-scaled move over the last " + std::to_string(L) + " days",
                     [L](const Ctx& c, Mat& o) { per_market(c, o, [L](const Line& s, Vec& y) { y = lagged_diff(s.cumz, L); }); }});
    for (int L : {10, 20, 40, 80, 160, 320})
        r.push_back({"breakout_" + std::to_string(L), "trend", "place of the price inside its " + std::to_string(L) + "-day range, smoothed (Donchian channel)",
                     [L](const Ctx& c, Mat& o) {
                         per_market(c, o, [L](const Line& s, Vec& y) {
                             const Vec hi = moving_max(s.adj, L), lo = moving_min(s.adj, L);
                             for (size_t k = 0; k < y.size(); ++k) if (has(hi[k]) && hi[k] > lo[k]) y[k] = (s.adj[k] - 0.5 * (hi[k] + lo[k])) / (hi[k] - lo[k]);
                             y = ema(y, std::max(1, L / 4));
                         });
                     }});
    for (const auto& [in, out] : {std::pair{20, 10}, std::pair{55, 20}})
        r.push_back({"turtle_" + std::to_string(in), "trend", "Turtle system without stops and pyramids: enter on a new " + std::to_string(in) + "-day high or low, leave on the opposite " + std::to_string(out) + "-day one",
                     [in = in, out = out](const Ctx& c, Mat& o) {
                         per_market(c, o, [in, out](const Line& s, Vec& y) {
                             const Vec H = moving_max(s.adj, in), L = moving_min(s.adj, in), h = moving_max(s.adj, out), l = moving_min(s.adj, out);
                             double pos = 0.0;
                             for (size_t k = 1; k < y.size(); ++k) {
                                 if (!has(H[k - 1])) continue;                        // channels end yesterday
                                 if (pos > 0.0 && s.adj[k] < l[k - 1] - kTie) pos = 0.0;
                                 if (pos < 0.0 && s.adj[k] > h[k - 1] + kTie) pos = 0.0;
                                 if (s.adj[k] > H[k - 1] + kTie) pos = 1.0;
                                 if (s.adj[k] < L[k - 1] - kTie) pos = -1.0;
                                 y[k] = pos;
                             }
                         });
                     }});
    r.push_back({"sma_50_200", "trend", "golden cross / death cross: 50-day against 200-day average",
                 [](const Ctx& c, Mat& o) {
                     per_market(c, o, [](const Line& s, Vec& y) { const Vec a = sma(s.adj, 50), b = sma(s.adj, 200); for (size_t k = 0; k < y.size(); ++k) if (has(b[k])) y[k] = sign(a[k] - b[k]); });
                 }});
    r.push_back({"price_sma_200", "trend", "price above or below its 200-day average (Faber's rule, but short instead of flat below it)",
                 [](const Ctx& c, Mat& o) {
                     per_market(c, o, [](const Line& s, Vec& y) { const Vec b = sma(s.adj, 200); for (size_t k = 0; k < y.size(); ++k) if (has(b[k])) y[k] = sign(s.adj[k] - b[k]); });
                 }});
    r.push_back({"macd_12_26_9", "trend", "MACD line minus its signal line, the chart-book settings",
                 [](const Ctx& c, Mat& o) {
                     per_market(c, o, [](const Line& s, Vec& y) {
                         const Vec a = ema(s.adj, 12), b = ema(s.adj, 26);
                         Vec m(a.size());
                         for (size_t k = 0; k < m.size(); ++k) m[k] = a[k] - b[k];
                         const Vec g = ema(m, 9);
                         for (size_t k = 35; k < y.size(); ++k) if (has(s.sig[k]) && s.sig[k] > 0.0) y[k] = (m[k] - g[k]) / s.sig[k];
                     });
                 }});
    for (int L : {63, 252})
        r.push_back({"trend_t_" + std::to_string(L), "trend", "t-statistic of a straight line through the last " + std::to_string(L) + " days (clean trends count more)",
                     [L](const Ctx& c, Mat& o) {
                         per_market(c, o, [L](const Line& s, Vec& y) {
                             const double mx = 0.5 * (L - 1), sxx = L * (static_cast<double>(L) * L - 1.0) / 12.0;
                             for (size_t k = static_cast<size_t>(L) - 1; k < y.size(); ++k) {
                                 const size_t a = k + 1 - static_cast<size_t>(L);
                                 if (!has(s.cumz[a])) continue;
                                 double my = 0.0, sxy = 0.0, syy = 0.0;
                                 for (int i = 0; i < L; ++i) my += s.cumz[a + static_cast<size_t>(i)];
                                 my /= L;
                                 for (int i = 0; i < L; ++i) { const double e = s.cumz[a + static_cast<size_t>(i)] - my; sxy += (i - mx) * e; syy += e * e; }
                                 const double b = sxy / sxx, rss = std::max(syy - b * sxy, 1e-12);
                                 y[k] = clip(b / std::sqrt(rss / (L - 2) / sxx), -kMaxT, kMaxT);
                             }
                         });
                     }});
    for (int L : {16, 32, 64})
        r.push_back({"accel_" + std::to_string(L), "acceleration", "is the " + std::to_string(L) + "-day trend getting stronger? (change of the crossover over " + std::to_string(L) + " days)",
                     [L](const Ctx& c, Mat& o) { per_market(c, o, [L](const Line& s, Vec& y) { y = lagged_diff(ewmac(s, L), L); }); }});
    r.push_back({"smooth_trend_126", "trend", "half-year move divided by the distance travelled (Kaufman's efficiency ratio)",
                 [](const Ctx& c, Mat& o) {
                     per_market(c, o, [](const Line& s, Vec& y) {
                         constexpr size_t L = 126;
                         for (size_t k = L; k < y.size(); ++k) {
                             double path = 0.0;
                             for (size_t i = k - L + 1; i <= k; ++i) path += std::fabs(s.chg[i]);
                             if (path > 0.0) y[k] = (s.adj[k] - s.adj[k - L]) / path;
                         }
                     });
                 }});
    r.push_back({"jump_follow", "trend", "follow moves larger than 2.5 standard deviations for about two weeks",
                 [](const Ctx& c, Mat& o) {
                     per_market(c, o, [](const Line& s, Vec& y) {
                         double m = 0.0;
                         for (size_t k = 0; k < y.size(); ++k) { m *= 0.9; if (has(s.z[k])) { if (std::fabs(s.z[k]) > 2.5) m += s.z[k]; y[k] = m; } }
                     });
                 }});
}

}  // namespace cme
