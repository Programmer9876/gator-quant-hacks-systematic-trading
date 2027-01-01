// opt_sim.hpp -- one account that trades option strategies on real end-of-day quotes, day by day.
//
// THE DAY, in this order, all at the close of day t:
//   1  cash earns the bill rate of the day before for the calendar days in between (borrowed cash costs `loan` more, shares sold short for a hedge `borrow`)
//   2  dividends arrive on the ex-day for the shares held at the close before. After a special dividend the exchange lowers the strikes
//      of all options by it: those we hold as well, by the day column "strike_cut" (where the file has one)
//   3  options on their last day are settled at what they are worth at the close (no fee); so are calls that are in the money and
//      would be exercised early: tomorrow is an ex-day and their time value is smaller than the dividend (one we bought is sold
//      instead when the quote pays more than exercising it). If this takes only a part of a structure, the rest of it is closed.
//      The shares that change hands belong to the hedge, if there is one: no more than what is left over is traded in step 7
//   4  structures are closed: `exit` days reached, gain or loss limit reached, `while` condition no longer true (signals of day t-1)
//   5  a margin call from the close before that is still open is met by selling the same share of everything
//   6  new structures are opened (signals of day t-1, strikes from the quotes of day t) and the fund is brought back to `stock`
//   7  the delta hedge is adjusted
//   8  everything is valued: the middle of the quote; without a quote a model price with the contract's last known volatility
// LAG. That is lag 1, the normal one. With lag L all decisions are carried out L - 1 sessions later: signals are those of day t-L, a
//   structure is closed L - 1 sessions after its exit, gain or loss limit was reached, and nothing starts in the first L - 1 sessions or
//   in the L - 1 sessions after an expiry, an early exercise or a forced sale made room. What does not wait: 1, 2, 3, 5, 7, the interval
//   between the parts of a ladder, and the fund, so for a strategy without legs= a lag changes nothing.
// PRICES. We buy at middle + cost x half the bid-ask gap and sell at middle - cost x half of it: cost 1 = the quoted bid and ask.
//   Plus `fee` dollars per contract of 100. The fund itself is traded at the close +/- `stock_half`.
//   An option without a bid is not sold: a new structure waits for another day, and one we want to get rid of is given away for
//   nothing. A strike whose quote says nothing next to those of its neighbours (Chain::poor) is not chosen.
//   Without any quote of a leg a structure is not closed before the next day with quotes (or its last day).
// SIZE. A structure is on size x equity / (ladder x price) shares when it is opened, and keeps that number. The fund is brought back
//   to its share of the equity whenever a structure is opened; while none is open, when it is off by more than 1% of the equity.
//   After a forced sale nothing new is bought for 21 days.
// RESULT. Daily return of the whole account minus the bill rate ("excess"): what the strategy adds to money in bills.
#pragma once

#include "opt_margin.hpp"
#include "opt_smile.hpp"
#include "opt_spec.hpp"

namespace cme::opt {

struct OptCfg {
    double capital = 1e6;
    double cost = 1.0;             // share of the half bid-ask gap that we pay
    double fee = 0.65;             // dollars per option contract
    double stock_half = 0.005;     // dollars per share
    double loan = 0.015;           // yearly, on top of the bill rate
    double borrow = 0;             // yearly fee for the shares that a hedge has sold short
    int    lag = 1;                // sessions from a signal to its trade; see LAG above
    bool   whole = false;          // whole contracts of 100 only, in every leg
    double most = 0;               // new structures only while the shares behind all open ones are worth at most this many times the money; 0 = no limit
    enum class Margin { None, Broker, Scan } margin = Margin::None;      // which rule book can force us to sell
    Scan   scan;
    bool   report = true;          // work out greeks and margin for every day (slower)
};

struct Trade {
    int spec = 0, from = 0, to = -1;     // rows; to = -1: still open at the end
    double shares = 0;                   // size at the start
    double premium = 0;                  // cash received at the start per share (negative = paid)
    double pnl = 0;                      // dollars after costs, of the options alone (without the fund and the hedge)
    double equity = 0;                   // of the account at the start
    char why = ' ';                      // e expiry, x early exercise or the rest after it, d exit day, t take profit, l stop loss, w while, m margin call
};

struct OptResult {
    Vec excess, total, equity, cost;     // excess and total return of the day; costs of the day as a share of equity
    Vec delta, vega, theta;              // at the close, share of equity: per 100% move of the fund, per volatility point, per day
    Vec broker, scan;                    // money the two rule books ask for at the close, share of equity; these five are missing once the equity is gone
    std::vector<Trade> trades;
    int calls = 0;                       // margin calls that forced us to sell
    int modelled = 0, marks = 0;         // how often a model price stood in for a quote
    Vec forced_on, modelled_on, marks_on;   // the same three day by day (only with OptCfg::report)
    bool ruined = false;
};

// Several strategies in one account. gear (optional): T x strategies, multiplies the size of a structure opened on day t (0 = none);
// the caller must have made row t without looking at day t or later, and has put any longer lag into its rows: cfg.lag then moves signals only.
OptResult run_options(const Smile& smile, const std::vector<Spec>& specs, const OptCfg& cfg, int from, int to, const Mat* gear = nullptr);

// The legs that strategy `k` would open at the close of day t, with their quotes and today's inputs of the model; empty = not possible.
struct Picked { double ratio = 0, K = 0, bid = 0, ask = 0, F = 0, sd = 0, D = 1; int last = 0; bool put = false; };
std::vector<Picked> pick_legs(const Smile& smile, const Spec& k, int t);

}  // namespace cme::opt
