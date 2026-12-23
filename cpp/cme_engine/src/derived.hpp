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
inline constexpr int    kLiveMaxAge = 5;        // ... and leaves when it has had no quote for this many sessions
inline constexpr double kMaxCostPerRisk = 0.02; // ... or when one trade costs more than this share of a year's volatility
inline constexpr double kMoveCap = 8.0;         // daily moves are capped at 8 standard deviations inside signals (never in P&L)

struct Cache;          // cache.hpp: results that many strategies share
std::shared_ptr<Cache> new_cache();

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
    std::shared_ptr<Cache> cache;                 // filled on first use, lives as long as this object
};

// How much dearer trading was than today: 3x before 1995 (open outcry), 2x in 1995-2004, 1x since. An assumption.
double era_cost(int yyyymmdd);

// Dollars to trade one contract once (one side) at normal costs.
double trade_cost(const Panel& p, int j, int yyyymmdd);

Derived derive(const Panel& p);

}  // namespace cme
