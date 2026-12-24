// rules.hpp -- the "normal" trading strategies, about 80 textbook rules in one list.
//
// Every rule turns prices into a raw signal: positive = buy, negative = sell, NaN = no opinion. forecast() then keeps
// only markets that may be held, rescales the signal to an average size of 10 and caps it at 20 (scale_forecast).
// Parameters are the textbook ones, written down before the first backtest; none was tuned on the results.
//
// RULE FOR EVERY RULE: row t may use rows <= t only. The `canary` command replaces the future by junk and checks it.
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "derived.hpp"
#include "panel.hpp"
#include "sim.hpp"

namespace cme {

struct Ctx {
    const Panel& p;
    const Derived& d;
};

// One market without its gaps: entry k is the k-th day with a quote.
struct Line {
    int j = 0, n = 0;
    std::vector<int> t;                                // row in the panel
    Vec price, adj, chg, sig, z, cumz, carry;          // carry here = yearly roll yield / yearly volatility, capped at +-5
};
const Line& line_of(const Ctx& c, int j);              // made once per market, then shared

struct Rule {
    std::string name, family, text;
    std::function<void(const Ctx&, Mat&)> raw;         // fills a T x N table that starts as NaN
    bool direct = false;                               // raw gives positions in units of risk (SimCfg::direct), not forecasts
};

const std::vector<Rule>& all_rules();                  // one market at a time, or against its group: the textbook list
const std::vector<Rule>& cross_rules();                // across markets: spreads, hedges, cycles, flows (panel cross_dev)
const Rule& rule(const std::string& name);             // from both lists; throws if unknown
SimCfg settings_for(const Rule& r, SimCfg cfg);        // the same settings, in the mode the rule needs

Mat forecast(const Rule& r, const Ctx& c);             // raw -> only live markets -> average 10, cap 20
const Mat& shared_forecast(const std::string& name, const Ctx& c);    // the same, but kept for the next caller (3 MB each)
// Average of several finished forecasts (missing ones are left out), rescaled to an average of 10 again.
Mat blend(const std::vector<const Mat*>& parts, const Ctx& c, const std::vector<double>& weights = {});

// ---------------------------------------------------------------- building blocks shared by the rules
// Runs f(line, y) for every market in parallel; y[k] is the signal after quote k and stays valid until the next quote.
void per_market(const Ctx& c, Mat& out, const std::function<void(const Line&, Vec&)>& f);
Vec ema(const Vec& x, double span);                     // exponential average, bias-corrected start, skips NaN
Vec sma(const Vec& x, int n);                           // plain moving average; NaN until n values (NaN input spreads)
Vec stdev(const Vec& x, int n);                         // moving standard deviation (n - 1)
Vec moving_max(const Vec& x, int n);                    // of the last n values including today; NaN until n values
Vec moving_min(const Vec& x, int n);
Vec rsi(const Vec& change, int n);                      // Wilder's RSI, 0..100
void minus_group_mean(const Ctx& c, Mat& m, int min_markets);   // relative to the live markets of the same risk group

void add_trend_rules(std::vector<Rule>& r);
void add_carry_rules(std::vector<Rule>& r);
void add_cross_rules(std::vector<Rule>& r);
void add_reversal_rules(std::vector<Rule>& r);
void add_calendar_rules(std::vector<Rule>& r);
void add_pair_rules(std::vector<Rule>& r);
void add_combo_rules(std::vector<Rule>& r);

void add_spread_rules(std::vector<Rule>& r);           // rules_cross_spread.cpp
void add_lead_rules(std::vector<Rule>& r);             // rules_cross_lead.cpp: hedges, one market leads another, volatility futures
void add_cycle_rules(std::vector<Rule>& r);            // rules_cross_cycle.cpp: boom and bust
void add_flow_rules(std::vector<Rule>& r);             // rules_cross_flow.cpp: who has to trade when

}  // namespace cme
