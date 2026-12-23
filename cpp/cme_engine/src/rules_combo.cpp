// rules_combo.cpp -- averages of the rules above, with equal weights fixed in advance (no fitting).
#include "rules.hpp"

namespace cme {
namespace {

void average_of(const Ctx& c, Mat& o, const std::vector<std::string>& names) {
    std::vector<Mat> f;
    f.reserve(names.size());
    for (const auto& n : names) f.push_back(forecast(rule(n), c));
    std::vector<const Mat*> q;
    for (const auto& m : f) q.push_back(&m);
    o = blend(q, c);
}

const std::vector<std::string> kTrend = {"ewmac_8", "ewmac_16", "ewmac_32", "ewmac_64", "breakout_40", "breakout_80", "breakout_160"};
const std::vector<std::string> kCarry = {"carry_5", "carry_20", "carry_60", "carry_120"};
const std::vector<std::string> kRelative = {"xsmom_126", "xsmom_12_1", "carry_rel_60"};

}  // namespace

void add_combo_rules(std::vector<Rule>& r) {
    r.push_back({"combo_trend", "combination", "average of four crossovers and three breakouts: what a plain trend-following fund does",
                 [](const Ctx& c, Mat& o) { average_of(c, o, kTrend); }});
    r.push_back({"combo_trend_calm", "combination", "the same trend average, cut back when volatility is high compared with the market's own history (Carver)",
                 [](const Ctx& c, Mat& o) {
                     average_of(c, o, kTrend);
                     Mat q(c.p.T, c.p.N);
                     per_market(c, q, [](const Line& s, Vec& y) {           // rank of today's volatility among all earlier days
                         std::vector<double> seen;
                         Vec raw(y.size(), kNaN);
                         for (std::size_t k = 0; k < y.size(); ++k) {
                             if (!has(s.sig[k]) || !(s.sig[k] > 0.0) || !(s.price[k] > 0.0)) continue;
                             const double v = s.sig[k] / std::fabs(s.price[k]);
                             const auto it = std::lower_bound(seen.begin(), seen.end(), v);
                             const double rank = seen.empty() ? 0.5 : static_cast<double>(it - seen.begin()) / static_cast<double>(seen.size());
                             seen.insert(it, v);
                             raw[k] = 2.0 - 1.5 * rank;                      // 2x when calm .. 0.5x when wild
                         }
                         y = ema(raw, 10);
                     });
                     for (std::size_t i = 0; i < o.a.size(); ++i) o.a[i] = has(q.a[i]) ? o.a[i] * q.a[i] : o.a[i];
                 }});
    r.push_back({"combo_carry", "combination", "average of four carry speeds", [](const Ctx& c, Mat& o) { average_of(c, o, kCarry); }});
    r.push_back({"combo_trend_carry", "combination", "60% trend, 40% carry: the classic futures fund mix",
                 [](const Ctx& c, Mat& o) {
                     const Mat a = forecast(rule("combo_trend"), c), b = forecast(rule("combo_carry"), c);
                     o = blend({&a, &b}, c, {0.6, 0.4});
                 }});
    r.push_back({"combo_relative", "combination", "relative momentum and relative carry inside each group", [](const Ctx& c, Mat& o) { average_of(c, o, kRelative); }});
    r.push_back({"combo_all", "combination", "equal parts of trend, carry, relative strength, group trend, skew, five-year value and same-month seasonality",
                 [](const Ctx& c, Mat& o) { average_of(c, o, {"combo_trend", "combo_carry", "combo_relative", "group_trend_32", "skew_250", "value_rel_5y", "same_month"}); }});
}

}  // namespace cme
