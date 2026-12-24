// opt_margin.hpp -- how much money a broker or exchange wants to see behind options and stock.
//
// Both rule books return the smallest net value of the account (cash + stock + options at market) that is allowed.
//
//  broker_margin   the strategy-based rules of the Cboe margin manual ("Regulation T").
//    Stock: 25% of its value to hold it, 50% to buy it. Under a sold call it counts only up to the strike. Protected by a bought
//    put it needs no more than 10% of the strike plus the distance from the price down to the strike.
//    A sold option without cover: 20% of the fund's price less the amount it is out of the money, at least 10% of the price (for
//    puts of the strike). A sold option with a bought one of the same kind, same or later expiry: what the pair can still lose,
//    i.e. the distance of the strikes less today's net value. Calls and puts cannot both lose: only the dearer side counts.
//    Other bought options are paid in full.
//  scan_margin     portfolio margin and the futures exchanges (SPAN): the worst loss when the price jumps by up to `down` or `up`
//    and the volatility moves by the share `vol` of itself, at least `minimum` dollars per share on every sold option.
#pragma once

#include <vector>

namespace cme::opt {

struct Held {                      // one option position for the margin rules
    double units = 0;              // shares it is on; negative = sold
    double K = 0;
    bool put = false;
    int last = 0;                  // serial number of the last trading day
    double mark = 0;               // market value per share
    double F = 0, sd = 0, D = 1;   // forward, volatility x sqrt(years), discount: only the scan needs them
};

double broker_margin(const std::vector<Held>& o, double stock, double S, bool to_buy = false, double naked = 0.20, double floor = 0.10);

struct Scan { double down = 0.08, up = 0.06, vol = 0.25, minimum = 0.375; int steps = 3; };
double scan_margin(const std::vector<Held>& o, double stock, double S, const Scan& how);

}  // namespace cme::opt
