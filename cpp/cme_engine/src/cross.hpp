// cross.hpp -- building blocks for strategies across markets: baskets of futures that are held in fixed proportions.
//
// A basket (a crack spread, a yield-curve butterfly, gold against silver) is treated like a market of its own: it has a daily
// profit, a volatility, a price path and a roll yield, all worked out from its legs with yesterday's proportions. So the same
// signals work on it as on a single future. Book turns the wanted size of every basket into contracts of the legs; its table
// holds positions, not forecasts, and belongs to rules with `direct` = true.
#pragma once

#include <string>
#include <vector>

#include "rules.hpp"

namespace cme {

enum class Ratio {
    Contracts,      // as given: 3 crude oil against 2 gasoline and 1 heating oil
    Value,          // the same dollars on every side: weight / (price x multiplier)
    Risk,           // the same risk: weight / (volatility x multiplier)
};

struct BasketSpec {
    std::string name, group;            // baskets of one group share a risk budget
    std::vector<std::string> leg;
    std::vector<double> n;              // weight of every leg, negative = sold
    Ratio ratio = Ratio::Contracts;
};

struct Basket {
    std::vector<int> leg;               // columns of the panel; empty if a market is missing there
    // Entry k is the k-th day on which every leg has a quote: row s.t[k]. s.price = value of one basket in dollars, s.chg = its
    // profit since entry k - 1, s.sig = volatility of a day's profit, s.adj = sum of the profits, s.z, s.cumz and s.carry as for a
    // single market (rules.hpp). s.j is -1.
    Line s;
    std::vector<Vec> n;                 // n[k]: contracts of every leg in one basket, by the prices of entry k
};
Basket make_basket(const Ctx& c, const BasketSpec& b);

// Is price a above price b? Two equal prices of a sum of daily changes differ in the last digit, and that must not decide a trade:
// less than a billionth of a normal day (sig) is no difference.
inline bool above(double a, double b, double sig) { return a - b > 1e-9 * sig; }

// ---------------------------------------------------------------- signals of one unit of average size
Vec trend_units(const Vec& path, int fast);             // average fast days minus average 4 x fast days, of a path in standard deviations
Vec zscore(const Vec& path, int days);                  // distance from the moving average in moving standard deviations
Vec carry_units(const Line& s, int span);               // smoothed roll yield; no number for half a year = no opinion

// A signal of one market or gauge, spread over the rows of the panel: known from its quote until the next one, for at most
// `age` sessions (a holiday), NaN before.
Vec by_row(const Ctx& c, const Line& s, const Vec& y, int age = kLiveMaxAge);
Vec gauge(const Ctx& c, const std::string& sym);        // price of a market or gauge by row; all NaN if the panel has none

// Collects positions. A position is `units` of risk: 1 = its daily profit has the volatility `one unit` stands for in sim.hpp.
class Book {
public:
    Book(const Ctx& c, Mat& out) : c_(c), o_(out) {}
    // want[k]: units of risk after entry k of the basket (NaN = none), times `share`. The contracts stay as they are until the
    // wanted size is more than `slack` units away from the size held, or the side changes: a spread is traded as a package.
    void basket(const Basket& b, const Vec& want, double share = 1.0, double slack = 0.25);
    // want[t]: units of risk after row t.
    void market(const std::string& sym, const Vec& want, double share = 1.0);

private:
    void put(int t, int j, double units);
    const Ctx& c_;
    Mat& o_;
};

// Risk budget of every basket: groups share in proportion to the square root of their number of baskets.
Vec shares(const std::vector<BasketSpec>& list);

// ---------------------------------------------------------------- calendar: weekdays only, never the list of future sessions
int weekdays_after(int yyyymmdd, int n);                // date of the n-th weekday after a date
int nth_weekday(int year, int month, int weekday, int n);   // date of the n-th Monday (0) .. Sunday (6) of a month
int weekday_number(int yyyymmdd);                       // 1 = first weekday of its month
int weekdays_between(int from, int to);                 // weekdays in (from, to]; negative if `to` is earlier

}  // namespace cme
