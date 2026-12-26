// test_option_signals.cpp -- every signal an option strategy may ask for, against its line in opt_smile.hpp.
#include "check.hpp"
#include "opt_math.hpp"
#include "opt_smile.hpp"

namespace cme::test {

using namespace cme::opt;

void option_signals() {
    const World w;
    const Chain c = made_up(700, 31, w);
    const Smile s(c);
    const Vec &close = c.col("close"), &div = c.col("dividend"), &vix = c.col("vix");
    std::map<std::string, Vec> got;
    for (const char* n : {"ret1", "ret5", "ret21", "ret63", "mom", "rv5", "rv", "rv63", "ts", "rate", "iv", "iv90", "term", "vrp", "trend", "trend50", "ivrank", "dd", "put25", "wd", "left", "wleft"}) got[n] = signal(s, n);
    auto day_return = [&](int t) { const auto u = static_cast<size_t>(t); return (close[u] + div[u]) / close[u - 1]; };
    double far = 0.0, far90 = 0.0, wing = 0.0;
    int seen = 0;
    for (int t = 0; t < c.T; ++t) {
        at = "day " + std::to_string(t);
        const auto u = static_cast<size_t>(t);
        for (const auto& [name, n] : {std::pair{"ret1", 1}, {"ret5", 5}, {"ret21", 21}, {"ret63", 63}, {"mom", 252}}) {
            double x = 1.0;
            for (int k = t - n + 1; k <= t; ++k) x *= k > 0 ? day_return(k) : kNaN;
            NEAR(got[name][u], 100.0 * (x - 1.0), 1e-9);
        }
        for (const auto& [name, n] : {std::pair{"rv5", 5}, {"rv", 21}, {"rv63", 63}}) {
            double q = 0.0;
            for (int k = t - n + 1; k <= t; ++k) q += k > 0 ? std::pow(std::log(day_return(k)), 2.0) : kNaN;
            NEAR(got[name][u], 100.0 * std::sqrt(q * 252.0 / n), 1e-9);
        }
        for (const auto& [name, n] : {std::pair{"trend", 200}, {"trend50", 50}}) {
            double m = 0.0;
            for (int k = t - n + 1; k <= t; ++k) m += k >= 0 ? close[static_cast<size_t>(k)] : kNaN;
            NEAR(got[name][u], 100.0 * (close[u] * n / m - 1.0), 1e-9);
        }
        double top = t >= 251 ? 0.0 : kNaN, less = t >= 251 ? 0.0 : kNaN;
        for (int k = std::max(t - 251, 0); k <= t; ++k) { const auto v = static_cast<size_t>(k); if (t >= 251) top = std::max(top, close[v]); less += got["iv"][v] < got["iv"][u] ? 1.0 : 0.0; }
        NEAR(got["dd"][u], 100.0 * (top - close[u]) / top, 1e-9);
        NEAR(got["ivrank"][u], less / 2.52, 1e-9);
        NEAR(got["ts"][u], 100.0 * vix[u] / c.col("vix3m")[u], 1e-9);
        NEAR(got["rate"][u], 2.0, 1e-12);
        NEAR(got["term"][u], got["iv90"][u] - got["iv"][u], 1e-9);
        NEAR(got["vrp"][u], got["iv"][u] - got["rv"][u], 1e-9);
        // The options were priced with the volatility VIX x (1 - 1.2 log(strike / price)), so the answers are known up to the cents of the quotes.
        const auto term = [&](int days) { return vix[u] * (1.0 - 1.2 * w.rate * days / 365.0); };
        far = std::max(far, std::fabs(got["iv"][u] - term(30))); far90 = std::max(far90, std::fabs(got["iv90"][u] - term(90)));
        const double v = vix[u] / 100.0;
        auto strike = [&](double delta) {                     // where the call has this delta, in 30 days
            double lo = 0.7, hi = 1.3;
            for (int i = 0; i < 60; ++i) { const double k = 0.5 * (lo + hi); (black_delta(1.0, k, v * (1.0 - 1.2 * std::log(k)) * std::sqrt(30.0 / 365.0), false) > delta ? lo : hi) = k; }
            return lo;
        };
        wing += got["put25"][u] - 120.0 * v * std::log(strike(0.25) / strike(0.75)); ++seen;
        // The calendar, counted day by day.
        Day d;
        while (d.ymd() < c.date[u]) d.next();
        int left = 0, sessions = 0;
        for (Day q = d; q.m == d.m; q.next()) left += q.w < 5 && q.ymd() > d.ymd();
        for (int k = t + 1; k < c.T && c.date[static_cast<size_t>(k)] / 100 == c.date[u] / 100; ++k) ++sessions;
        CHECK(got["wleft"][u] == left);
        NEAR(got["left"][u], c.date[u] / 100 == c.date.back() / 100 ? kNaN : sessions, 0.0);
        if (t + 1 < c.T) { Day q = d; while (q.ymd() < c.date[u + 1]) q.next(); CHECK(got["wd"][u] == q.w + 1); }
    }
    at = "";
    CHECK(far < 0.5 && far90 < 0.3);
    CHECK(std::fabs(wing / seen) < 0.1);
}

}  // namespace cme::test
