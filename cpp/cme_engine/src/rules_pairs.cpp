// rules_pairs.cpp -- spreads between related markets: crack, crush, gold/silver, yield curve, stock indices ...
//
// Both legs get the same risk. Spread = running sum of volatility-scaled moves of A minus the one of B. A spread is held
// only while BOTH markets may be held, and a market that belongs to several spreads gets the SUM of its legs: an average
// would shrink one leg and not the other, and the rest would be a plain bet on the direction.
#include <algorithm>

#include "rules.hpp"

namespace cme {
namespace {

using std::size_t;

struct Pair { const char *a, *b; };
constexpr Pair kPairs[] = {
    {"HO", "CL"}, {"RB", "CL"}, {"HO", "RB"},                               // crack spreads
    {"ZM", "ZS"}, {"ZL", "ZS"}, {"ZM", "ZL"},                               // soybean crush
    {"GC", "SI"}, {"PL", "GC"}, {"PA", "PL"},                               // precious metals
    {"ZT", "ZN"}, {"ZF", "ZN"}, {"ZN", "ZB"}, {"ZB", "UB"},                 // yield curve
    {"NQ", "ES"}, {"YM", "ES"}, {"RTY", "ES"}, {"EMD", "ES"},               // stock indices
    {"KE", "ZW"}, {"ZW", "ZC"}, {"ZO", "ZC"},                               // grains
    {"LE", "GF"}, {"HE", "LE"},                                             // meats
    {"6A", "6N"}, {"6E", "6S"}, {"6E", "6B"}, {"6A", "6C"},                 // currencies
};

// z-score of every spread over L days; sign = -1 bets on the way back, +1 follows the spread.
void pairs(const Ctx& c, Mat& o, int L, double sign) {
    for (const Pair& q : kPairs) {
        const int a = c.p.find(q.a), b = c.p.find(q.b);
        if (a < 0 || b < 0) continue;
        std::vector<int> t;
        Vec x;
        for (int i = 0; i < c.p.T; ++i)
            if (c.p.ok(i, a) == 1.0 && c.p.ok(i, b) == 1.0 && has(c.d.cumz(i, a)) && has(c.d.cumz(i, b))) { t.push_back(i); x.push_back(c.d.cumz(i, a) - c.d.cumz(i, b)); }
        const Vec m = sma(x, L), v = stdev(x, L);
        for (size_t k = 0; k < x.size(); ++k) {
            if (!has(v[k]) || !(v[k] > 0.0)) continue;
            const double z = clip((x[k] - m[k]) / v[k], -3.0, 3.0) * sign;
            const int to = k + 1 < x.size() ? std::min(t[k + 1], t[k] + kLiveMaxAge + 1) : std::min(c.p.T, t[k] + kLiveMaxAge + 1);
            for (int i = t[k]; i < to; ++i) {
                if (c.d.live(i, a) != 1.0 || c.d.live(i, b) != 1.0) continue;
                o(i, a) = (has(o(i, a)) ? o(i, a) : 0.0) + z;
                o(i, b) = (has(o(i, b)) ? o(i, b) : 0.0) - z;
            }
        }
    }
}

}  // namespace

void add_pair_rules(std::vector<Rule>& r) {
    for (int L : {20, 60, 250})
        r.push_back({"pairs_rev_" + std::to_string(L), "pairs", "26 classic spreads: bet that a spread returns to its " + std::to_string(L) + "-day average",
                     [L](const Ctx& c, Mat& o) { pairs(c, o, L, -1.0); }});
    r.push_back({"pairs_trend_250", "pairs", "26 classic spreads: follow the one-year direction of the spread", [](const Ctx& c, Mat& o) { pairs(c, o, 250, 1.0); }});
}

}  // namespace cme
