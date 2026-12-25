// opt_math.hpp -- option prices on a forward (Black 1976), their sensitivities, implied volatility, and calendar days.
//
// F = forward price for the expiry, K = strike, sd = volatility x sqrt(years to expiry), D = value today of one dollar paid at
// expiry. The options on SPY, QQQ and IWM may be exercised early; for the short and mostly out-of-the-money ones traded here that
// right is worth next to nothing, except just before a dividend, which the simulation handles by itself (opt_sim.hpp).
#pragma once

namespace cme::opt {

int serial(int yyyymmdd);          // days since 1970-01-01
int yyyymmdd(int serial);
int weekday(int serial);           // 0 = Monday ... 6 = Sunday
bool monthly_expiry(int yyyymmdd); // the standard contract of a month: third Friday, or a day before or after it (Saturday
                                   // until January 2015, Thursday when the Friday is a holiday)

int last_trading_day(int yyyymmdd); // serial number: expiries were dated on a Saturday until January 2015, trading ended on Friday,
                                    // and on Thursday when that is Good Friday

double norm_pdf(double x);
double black(double F, double K, double sd, double D, bool put);
double black_delta(double F, double K, double sd, bool put);             // per unit of the spot price: N(d1), or N(d1) - 1
double black_vega(double F, double K, double sd, double D);              // change of the price per unit of sd
// The sd at which `price` is right. Missing when the price is not above the value the option has without any volatility, or
// above what it can be worth at most.
double implied_sd(double price, double F, double K, double D, bool put);

}  // namespace cme::opt
