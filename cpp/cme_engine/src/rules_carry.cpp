// rules_carry.cpp -- "get paid for waiting": a future that is cheaper than the one behind it rises as it nears expiry.
//
// The raw number is the yearly roll yield divided by the yearly volatility (Line::carry): what you would earn per unit of
// risk if nothing else changed.
#include "rules.hpp"

namespace cme {

using std::size_t;

void add_carry_rules(std::vector<Rule>& r) {
    for (int S : {5, 20, 60, 120})
        r.push_back({"carry_" + std::to_string(S), "carry", "roll yield per unit of risk, smoothed over about " + std::to_string(S) + " days (Koijen et al. 2018, Carver)",
                     [S](const Ctx& c, Mat& o) { per_market(c, o, [S](const Line& s, Vec& y) { y = ema(s.carry, S); }); }});
    r.push_back({"carry_250", "carry", "roll yield averaged over a full year, which removes the harvest cycle",
                 [](const Ctx& c, Mat& o) { per_market(c, o, [](const Line& s, Vec& y) { y = ema(s.carry, 250); for (size_t k = 0; k < std::min<size_t>(y.size(), 250); ++k) y[k] = kNaN; }); }});
    r.push_back({"carry_sign_60", "carry", "long if the smoothed roll yield is positive, short if negative",
                 [](const Ctx& c, Mat& o) { per_market(c, o, [](const Line& s, Vec& y) { y = ema(s.carry, 60); for (double& v : y) if (has(v)) v = v > 0.0 ? 1.0 : v < 0.0 ? -1.0 : 0.0; }); }});
    for (int S : {20, 60})
        r.push_back({"carry_rel_" + std::to_string(S), "carry relative", "roll yield compared with the other markets of the same group (smoothed over " + std::to_string(S) + " days)",
                     [S](const Ctx& c, Mat& o) { per_market(c, o, [S](const Line& s, Vec& y) { y = ema(s.carry, S); }); minus_group_mean(c, o, 3); }});
    for (int L : {60, 250})
        r.push_back({"carry_change_" + std::to_string(L), "carry change", "is the roll yield better than " + std::to_string(L) + " days ago?",
                     [L](const Ctx& c, Mat& o) {
                         per_market(c, o, [L](const Line& s, Vec& y) {
                             const Vec e = ema(s.carry, 20);
                             for (size_t k = static_cast<size_t>(L); k < y.size(); ++k) y[k] = e[k] - e[k - static_cast<size_t>(L)];
                         });
                     }});
}

}  // namespace cme
