// opt_smile.hpp -- what the quotes of a day say about each expiry: the forward price, and the volatility at every strike.
//
// Forward: a call minus a put with the same strike is worth D x (F - K), so every strike with both quotes gives a forward price.
// We take the middle one of the six strikes where call and put cost most nearly the same. Without such a pair (or when it is more
// than 3% away) F is the price of the fund plus interest. Volatility: from the middle of the quote of the option that is out of
// the money at that strike (cheap, narrow quotes); from the other one if it has no bid, but never
// more than the asking price of the first one allows. Call and put of a strike share it.
#pragma once

#include <map>
#include <memory>
#include <mutex>
#include <string>

#include "opt_chain.hpp"

namespace cme::opt {

class Smile {
public:
    explicit Smile(const Chain& c);
    // atm = volatility x sqrt(years) at the forward price; missing if no strike with a bid lies within 2.5% of it (some far expiries of 2008).
    // A strike further away than that does not count beside a near one when its ask is more than twice its bid.
    struct Exp { double years = 0, F = kNaN, D = 1, atm = kNaN; };

    const Chain& chain;
    const Exp& at(const Expiry* e) const { return x_[chain.number(e)]; }
    // volatility x sqrt(years) at the strike of quote i of this expiry; missing if no quote allows one. Thread-safe.
    double sd(const Expiry* e, std::int64_t i) const;
    double delta(const Expiry* e, std::int64_t i) const;               // negative for puts
    // The same number for one strike (1/1000 dollar) without working out the whole expiry. i, j: its call and put quote, -1 = none.
    double sd_one(const Expiry* e, std::int64_t i, std::int64_t j) const;
    // Volatility per year (0.20 = 20%) at the forward price for a term in calendar days: between the two nearest expiries, along
    // total variance. Outside the quoted terms: the nearest one, but never an expiry of less than 5 days. Missing without quotes.
    double atm_vol(int t, int days) const;

    std::map<std::string, Vec> extra;                                   // signals made elsewhere (--extra), one value per day of the chain

private:
    void solve(const Expiry* e) const;
    std::vector<Exp> x_;
    mutable std::vector<double> sd_;
    std::unique_ptr<std::once_flag[]> done_;
};

// Signals known at the close of day t, one value per day (missing where there is not enough history). Per cent unless noted.
//   vix vix9d vix3m vix6m skew vvix vxn   the volatility indexes
//   ts, ts9       100 x VIX / VIX3M and 100 x VIX9D / VIX: above 100 = the near term is dearer, a sign of stress
//   rate          the bill rate, yearly
//   rv5 rv rv63   volatility of the last 5, 21, 63 daily total returns, yearly
//   iv            own volatility for 30 days at the forward price; iv90 for 90 days; term = iv90 - iv
//   vrp           iv - rv: what the options charge above what the fund did lately
//   ivrank        share of the last 252 days with a lower iv (0 .. 100)
//   put25         volatility of the 25-delta put minus that of the 25-delta call, about 30 days (the nearest expiry that has both)
//   ret1 ret5 ret21 ret63 mom    total return of the last 1, 5, 21, 63, 252 days
//   trend, trend50   price against its average of 200 and 50 days
//   dd            how far below the highest close of 252 days (positive number)
//   any name in Smile::extra: a series made elsewhere
//   wd            weekday of the NEXT trading day, 1 = Monday (the calendar is known); left = trading days left in the month, missing in the last
//                 month of the file;  wleft = weekdays left in the month (holidays count, so that it never depends on where the file ends)
Vec signal(const Smile& s, const std::string& name);

}  // namespace cme::opt
