// derived.hpp -- numbers every strategy needs, worked out once. Row t uses only rows <= t.
#pragma once

#include <memory>
#include <vector>

#include "panel.hpp"

namespace cme {

inline constexpr int    kVolFastSpan = 32;      // days; the usual "about a month" volatility
inline constexpr int    kVolSlowSpan = 2520;    // ten years
inline constexpr double kVolSlowShare = 0.30;   // stops positions exploding when a market falls asleep (rates 2010-2015)
inline constexpr int    kVolMinObs = 40;        // quotes needed before a volatility is trusted
inline constexpr int    kLiveMinObs = 252;      // a market joins after one year of quotes ...
inline constexpr int    kLiveMaxAge = 5;        // ... leaves when it has had no quote for this many sessions
// ... and it must be cheap: one trade costs at most 2% of a year's risk (volatility in dollars), a year of rolls at most
// 10%. A market is given up only when it is 1.5 times over a limit, because coming and going costs money as well.
inline constexpr double kMaxTradePerRisk = 0.02;
inline constexpr double kMaxRollsPerRisk = 0.10;
inline constexpr double kLeaveAt = 1.5;
inline constexpr double kMoveCap = 8.0;         // daily moves are capped at 8 standard deviations inside signals (never in P&L)

struct Cache;          // cache.hpp: results that many strategies share
std::shared_ptr<Cache> new_cache();
// Every Derived object has its own. A copy starts with an empty one: whoever makes a copy usually changes it, and then the
// results of the original would be wrong for it.
class OwnCache {
public:
    OwnCache() : p_(new_cache()) {}
    OwnCache(const OwnCache&) : p_(new_cache()) {}
    OwnCache(OwnCache&&) = default;
    OwnCache& operator=(const OwnCache&) { p_ = new_cache(); return *this; }
    OwnCache& operator=(OwnCache&&) = default;
    ~OwnCache() = default;
    Cache& operator*() const { return *p_; }
    Cache* operator->() const { return p_.get(); }

private:
    std::shared_ptr<Cache> p_;
};

struct Derived {
    Mat sig;      // volatility of one day's change, in points, known at the close
    Mat live;     // 1 = we may hold this market
    Mat adj;      // back-adjusted price: first price plus the sum of all changes (rolls removed)
    Mat z;        // the day's change / yesterday's volatility, capped; NaN without a quote
    Mat cumz;     // running sum of z ("price measured in standard deviations")
    std::vector<int> year, month, day, weekday;   // weekday: 0 = Monday
    std::vector<int> day_of_month_no;             // 1st, 2nd, ... session of the month
    std::vector<int> weekdays_left;               // weekdays still to come this month (calendar only, holidays ignored:
                                                  // using the real session list would look into the future)
    // Markets whose outcomes a learner may learn from (`league --teach`); empty = all. The others are seen and traded, but their profits
    // and costs teach nothing. Honoured by ridge, forest, mlp, lstm and rl_learned.
    std::vector<char> learn;
    bool teaches(int j) const { return learn.empty() || learn[static_cast<std::size_t>(j)]; }
    OwnCache cache;                               // filled on first use, lives as long as this object
};

// How much dearer trading was than today: 3x before 1995 (open outcry), 2x in 1995-2004, 1x since. An assumption.
double era_cost(int yyyymmdd);

// Dollars to trade one contract once (one side), and to roll one contract, at normal costs.
double trade_cost(const Panel& p, int j, int yyyymmdd);
double roll_cost(const Panel& p, int j, int yyyymmdd);

Derived derive(const Panel& p);

}  // namespace cme
