// stats.hpp -- how good is a track record, and could it be luck?
//
// All functions take plain lists of daily returns (share of capital). Yearly figures use 252 days. A list with a missing value has
// no result: its numbers are missing too, and where a p-value is asked for it is 1, never "significant".
#pragma once

#include <cstdint>
#include <vector>

#include "mat.hpp"

namespace cme {

double norm_cdf(double x);
double norm_inv(double p);      // 0 < p < 1

struct Perf {
    int    days = 0;
    double sharpe = kNaN;       // yearly
    double mean = kNaN;         // yearly return, share of capital
    double vol = kNaN;          // yearly
    double t_stat = kNaN;       // of the mean, Newey-West (allows for day-to-day dependence)
    double skew = kNaN, kurt = kNaN;     // kurt = 3 for a normal distribution
    double max_dd = kNaN;       // deepest fall from a high, share of capital (positive)
    double worst_day = kNaN;
    double good_months = kNaN;  // share of 21-day blocks with a profit
};

Perf perf(const double* x, int n);
double sharpe(const double* x, int n);

// Probability that the true Sharpe is above sr0 (both yearly), allowing for fat tails and skew (Bailey & Lopez de Prado).
double prob_sharpe(const Perf& p, double sr0);
// Best yearly Sharpe that `trials` strategies WITHOUT any edge would show by luck, given how much the tried Sharpes spread.
double lucky_sharpe(double trial_sharpe_sd, double trials);

// Stationary bootstrap (random blocks, `block` days long on average): range of the yearly Sharpe and the chance that a
// strategy with zero mean would have done this well.
struct Boot { double lo = kNaN, mid = kNaN, hi = kNaN, p_zero = kNaN; };
Boot boot_sharpe(const double* x, int n, int reps, double block, std::uint64_t seed);

// Same idea for "A has a higher Sharpe than B": resamples both on the same days. p = chance under "no difference",
// se = standard error of the difference.
struct BootDiff { double diff = kNaN, lo = kNaN, hi = kNaN, p = kNaN, se = kNaN; };
BootDiff boot_sharpe_diff(const double* a, const double* b, int n, int reps, double block, std::uint64_t seed);

// Is the best of many strategies better than doing nothing, allowing for the search (Hansen's SPA test, studentised)?
// x: rows = days, columns = strategies. Returns the p-value of the best one.
double spa_pvalue(const Mat& x, int reps, double block, std::uint64_t seed);

// Which of many strategies earn more than nothing, allowing for the search (Romano & Wolf 2005, step-down, studentised)? One
// p-value per column of x: calling every strategy with p < 0.05 good is wrong about even ONE of them in about 5% of cases.
// Not so for sellers of insurance (small gains, a rare crash): among 20 of them without an edge one looks good in four of five cases.
Vec stepdown_pvalues(const Mat& x, int reps, double block, std::uint64_t seed);

// Probability of backtest overfitting (CSCV): split time in `blocks` parts, pick the best strategy on every half, and
// count how often it is below the median on the other half (exactly on it, as with equal strategies: half a time). 0.5 = the choice is worthless, near 0 = it carries over.
struct Pbo { double pbo = kNaN, slope = kNaN, loss = kNaN; int splits = 0; };
Pbo pbo_cscv(const Mat& x, int blocks);

double correlation(const double* a, const double* b, int n);

}  // namespace cme
