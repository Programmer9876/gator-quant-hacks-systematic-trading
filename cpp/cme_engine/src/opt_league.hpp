// opt_league.hpp -- AI traders for options: what they see, what they may do, what they learn from, and who wins.
//
// THE GAME. Every trader runs one account in options on SPY, QQQ and IWM. At every close it rates each structure of the same menu
// (opt_menu) on every fund: what do I expect it to earn, in units of its usual risk? The league turns the ratings into sizes, with
// the same rule for everybody, and starts the structures at the closing quotes of the NEXT day, after all costs (opt_sim.hpp). A
// structure keeps the size it was started with until it ends. A trader that prefers to say how much instead of how good sets `sizes`.
//
// WHAT IT LEARNS FROM. A deal = one structure of the menu, decided at the close of day t, started at the close of day t+1, alone in its
// account, held to its end. OptFund::reward holds what it earned after costs (hedge included, above the bill rate), in units of the
// usual result of this structure: +1 = a normal good deal. Every day of the past gives one deal per fund and structure.
//
// THE CONTRACT EVERY TRADER SIGNS
//   * Row t of its tables depends on nothing later than the close of day t. A deal is known from the close of row end(t, k) on: a fit
//     made at the close of row `fit` learns from deals with end <= fit only (OptGame::known). That goes for everything taken from data.
//   * It is refitted once a quarter (quarters()) and forecasts the days until the next one.
//   * It is deterministic: random numbers from Rng(seed, stream), the same result with any number of threads.
//   * `optleague --canary DATE` replaces the future by junk and compares all earlier rows bit by bit.
#pragma once

#include <functional>
#include <memory>

#include "opt_sim.hpp"

namespace cme::opt {

struct OptFund {
    std::string name;
    std::shared_ptr<const Chain> chain;
    std::shared_ptr<const Smile> smile;
    int first = 0;                 // row of the game that is row 0 of the chain; everything before it is missing
    Mat x;                         // T x K: what a trader sees at the close of day t, about -2 .. +2 each; missing = not known
    Mat reward;                    // T x M: result of the deal decided at the close of day t; missing = no deal, or not over
    Mat unit;                      // T x M: size of one unit of risk at the close of day t (`gear` of opt_sim.hpp)
    std::vector<int> end;          // T x M: row at whose close the deal was over; T = never
};

struct OptGame {
    int T = 0, K = 0, M = 0;       // days, inputs, structures
    std::vector<int> date, day;
    std::vector<Spec> menu;
    std::vector<std::string> inputs;
    Vec life;                      // years that structure k is held
    std::vector<OptFund> fund;
    int row_from(int ymd) const;
    int end_row(const OptFund& f, int t, int k) const { return f.end[static_cast<std::size_t>(t) * static_cast<std::size_t>(M) + static_cast<std::size_t>(k)]; }
    bool known(const OptFund& f, int t, int k, int fit) const { return end_row(f, t, k) <= fit && has(f.reward(t, k)); }
};

const char* opt_menu();            // the structures, in the language of opt_spec.hpp

// `cache`: file name for the finished deals ("" = none). It is used only if it was made from the same quotes, costs and structures,
// and if one deal in 97, worked out again, is the same to the last bit (that catches a changed program).
OptGame make_game(std::vector<Chain> chains, const OptCfg& cfg, const std::string& cache = "");

// Rows from .. to-1 are forecast with a fit made at the close of row `fit`, the last day of the quarter before.
struct Quarter { int fit = 0, from = 0, to = 0; };
std::vector<Quarter> quarters(const OptGame& g, int first);

struct OptTraderCfg {
    int first = 0;                 // first row that is traded; earlier rows may stay missing
    std::uint64_t seed = 1;
    bool quick = false;            // smaller and faster, for tests only
};
struct OptTrader {
    std::string name, kind, text;
    std::function<std::vector<Mat>(const OptGame&, const OptTraderCfg&)> trade;      // one table T x M per fund
    bool sizes = false;            // the tables are sizes in units of risk (0 .. 2) and not ratings
};
const std::vector<OptTrader>& opt_traders();
const OptTrader& opt_trader(const std::string& name);
void add_opt_plain(std::vector<OptTrader>& a);     // the yardsticks: simple human rules, and a memory without any insight
void add_opt_price(std::vector<OptTrader>& a);     // opt_ai_price.cpp
void add_opt_ridge(std::vector<OptTrader>& a);     // opt_ai_ridge.cpp
void add_opt_experts(std::vector<OptTrader>& a);   // opt_ai_experts.cpp
void add_opt_analog(std::vector<OptTrader>& a);    // opt_ai_analog.cpp
void add_opt_regimes(std::vector<OptTrader>& a);   // opt_ai_regimes.cpp
void add_opt_network(std::vector<OptTrader>& a);   // opt_ai_network.cpp
void add_opt_forest(std::vector<OptTrader>& a);    // opt_ai_forest.cpp
void add_opt_policy(std::vector<OptTrader>& a);    // opt_ai_policy.cpp

// Ratings -> sizes. Expected yearly result of w units: w'r - w'Cw / 2 with r = rating / sqrt(life) and C = how alike the structures'
// deals have been so far; the best w >= 0, at most 2 each and 1.5 units of risk together. Doubt means small: no good rating, no deal.
// A structure without a rating is never held; one with a bad rating may be, as a hedge of the others.
std::vector<Mat> opt_sizes(const OptGame& g, const std::vector<Mat>& rating, int first);

// The account: each fund gets the same share of the money, from its 252nd day on. A unit of risk is measured in the past, and after calm years a unit of
// hedged puts can be options on eight times the money. So the shares behind all options of a fund together may be worth at most kMostHeld times its money; a
// larger wish is cut in proportion, and what is open from earlier days counts, too: a new structure gets only the room that is left (in the order of the menu),
// for wishes of 3 times the money that change every day would add up to 20 times. A fall of 10% in a day then costs a seller of straddles about a fifth. (Fixed on made-up crashes, before any real price.)
inline constexpr double kMostHeld = 3.0;
struct OptBook { Vec net, cost, size; int deals = 0; };
OptBook opt_book(const OptGame& g, const std::vector<Mat>& sizes, const OptCfg& cfg, int first);

// Joint decisions of several traders: the average of their sizes. Without `net` every voice counts the same; with it (one account per
// trader) the voices of a month follow the results until the day before: weight ~ exp(2 x own Sharpe ratio), results count half after three
// years, and a fifth of the weight is always spread equally so that a fallen trader can come back (as in arena.hpp).
std::vector<Mat> opt_council(const OptGame& g, const std::vector<const std::vector<Mat>*>& sizes, const std::vector<const Vec*>& net, int first);

// Equal risk for the monthly matches: results divided by the trader's own volatility so far. Days without anything at stake do not count: otherwise a trader that
// slept for years would come back many times too large.
Vec opt_even(const Vec& net, int from, int to);

// The whole contest: every trader's account, two councils of the traders that learn, monthly matches. Prints its tables to `to` and returns
// the number of players that saw the future (counted only with `canary`).
struct LeagueCfg {
    std::string out, cache;        // stem of the file with the daily results ("" = none); file of the finished deals
    int from = 20110101, split = 20150101, canary = 0;
    OptTraderCfg trader;
    OptCfg account;
};
int run_league(std::vector<Chain> chains, const std::vector<const OptTrader*>& list, const LeagueCfg& c, std::FILE* to);

}  // namespace cme::opt
