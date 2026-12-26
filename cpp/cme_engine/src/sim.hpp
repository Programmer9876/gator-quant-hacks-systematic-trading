// sim.hpp -- the backtest: turns a table of forecasts into positions, trades, costs and daily profit.
//
// The rules of the game (the same for every strategy and every AI):
//   1. A forecast is a number between -20 (as short as allowed) and +20 (as long as allowed); 10 is an average position.
//      The forecast of day t may use everything up to the close of day t.
//   2. Position in contracts = forecast/10 x share of risk x capital x daily risk target x scale / (dollar risk of one
//      contract). Risk is shared between risk groups in proportion to the square root of their number of markets, then
//      equally inside a group. `scale` brings the strategy's own past volatility to the target (halflife half a year).
//      Strategies that are often flat, or whose bets cancel, still end up below it: look at `vol` before comparing losses.
//   3. The trade is done at the close of day t + lag (lag = 1: one full day later), only if there is a quote that day.
//      Small changes are not traded: the position may drift 10% of an average position away from the target.
//   4. Profit of day s = position held since yesterday's close x dollars per point x chg(s).
//   5. Costs: commission and half the bid-ask spread on every contract traded; on a roll day two commissions and one
//      half-spread per contract held. More expensive in the past (era_cost). cost_mult is the stress dial.
// Capital is constant (profits are not reinvested) and interest on the cash is not counted.
#pragma once

#include <vector>

#include "derived.hpp"
#include "panel.hpp"

namespace cme {

inline constexpr double kForecastCap = 20.0;
inline constexpr double kForecastAvg = 10.0;
inline constexpr double kDirectCap = 500.0;       // for SimCfg::direct: 50 units of risk in one leg

struct SimCfg {
    double capital = 10e6;
    double vol_target = 0.10;     // of capital per year
    int    lag = 1;               // sessions between the forecast and the trade (0 = same close, too optimistic)
    double buffer = 0.10;         // part of an average position
    double cost_mult = 1.0;       // 2 = everything costs twice as much
    double roll_spreads = 1.0;    // half-spreads paid per contract on a roll: 1 = one calendar-spread order, 2 = two orders
    bool   whole_contracts = false;
    double max_scale = 8.0;       // leaves room for books whose bets cancel each other
    double scale_halflife = 126;  // days
    int    scale_min_obs = 60;
    // Correlation-aware sizing. 0 = off (risk shares as described above). Otherwise the positions are the solution of
    // [ (1 - own) x correlation matrix + own x identity ] x = forecast: markets that move together share one bet instead of
    // each getting a full one. `own` near 1 trusts the correlations little. They are averages over past days only.
    double own = 0.0;
    double corr_halflife = 250;   // days
    // The table holds positions instead of forecasts: 10 = one unit of risk in that market, up to kDirectCap, not shared out by
    // risk group. For spreads and hedges, whose legs must keep their proportions (cross.hpp). `scale` still brings the whole to
    // the target. The no-trade zone is `buffer` of one unit of risk or of the usual position, whichever is smaller: a leg that
    // carries many units (the two sides of a tight spread) may not drift by more than the spread itself can bear.
    // `own` and `cost_buffer` are not used (the command `sim` refuses them; `rules` needs them for its other rules).
    bool   direct = false;
    // Cost-aware trading: the no-trade zone grows with the cube root of the market's trading cost (theory: Rogers 2004),
    // 1 = as wide as `buffer` for a market whose trade costs 0.15% of a year's risk.
    bool   cost_buffer = false;
};

// Throws if a setting makes no sense. Commands call it before they start several threads: an error inside a parallel loop would
// end the program without a message.
void check_settings(const SimCfg& c);

// Exponentially weighted correlation of the scaled moves; one packed lower triangle per day would be large, so the caller
// walks through the days: call step(t) for t = 0, 1, 2 ... and read c(i, j).
class Correlation {
public:
    Correlation(const Derived& d, double halflife);
    void step(int t);
    double at(int i, int j) const;     // 0 until 60 common days have been seen

private:
    const Derived& d_;
    int n_;
    double q_;
    Vec ij_, ii_, jj_, w_;
    std::vector<int> seen_;
};

struct SimResult {
    Vec net, gross, cost;         // per day, as a share of capital (cost is positive)
    Vec leverage;                 // sum of |position| x price x mult / capital
    Mat held;                     // contracts held after the close
    Mat pnl;                      // net profit per market and day, share of capital
    double turnover = 0.0;        // trades per year, counted in average positions (2 = one round trip)
    double trades = 0.0;          // number of orders per year
    int first = 0, last = 0;      // rows [first, last) that were simulated
    // Orders for the first session after the data (needs lag >= 1): a position below next_lo is raised to next_lo, one
    // above next_hi is cut to next_hi, anything between stays. next_want is the middle.
    Vec next_lo, next_hi, next_want;
};

// The sizing equations [ (1 - own) x correlations + own x identity ] x = forecast of every day, factorised once. They depend
// on the markets only, not on the strategy. simulate() makes them on first use and keeps them in Derived::cache, so the
// second and every later backtest is about six times faster.
class RiskModel {
public:
    RiskModel(const Derived& d, double own, double halflife);
    const std::vector<int>& markets(int t) const { return who_[static_cast<std::size_t>(t)]; }      // all live markets of the day
    void solve(int t, Vec& x) const;                                                               // in: forecast / 10, out: position in units of risk

private:
    std::vector<std::vector<int>> who_;
    std::vector<Vec> low_;             // lower triangle of the Cholesky factor, row after row
};

// Risk shares of the markets for which the strategy has an opinion on day t (they sum to 1; 0 elsewhere).
void risk_shares(const Panel& p, const Derived& d, const Mat& forecast, int t, double* w);

SimResult simulate(const Panel& p, const Derived& d, const Mat& forecast, const SimCfg& cfg, int first, int last);

// Rescales raw signals so that their average size is 10 and caps them at 20. The average is taken over all live markets
// and all days up to t, so today's scale never knows tomorrow's signals. NaN until 500 values have been seen.
void scale_forecast(Mat& f, const Derived& d);

}  // namespace cme
