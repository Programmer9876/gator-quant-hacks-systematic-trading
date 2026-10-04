// stats_utils.hpp
//
// Plain-words explanation: small, shared math building blocks used by both
// the walk-forward model code and the "heavy statistics" subcommands
// (bootstrap / pbo / permtest). Every function here follows the spec's
// "determinism rules" (section 0): sums are plain sequential loops from the
// first element to the last, never a library "sum the whole array at once"
// call, so the exact same arithmetic happens every run on every machine.
#pragma once

#include <vector>

// Mean of all values in v, computed as a single ascending sequential sum
// divided by the count. Assumes no NaN values (callers filter those first).
double seq_mean(const std::vector<double>& v);

// Population standard deviation (ddof = 0): two-pass, mean first, then the
// sum of squared deviations from that mean, both ascending sequential sums.
double seq_sd_population(const std::vector<double>& v, double mean);

// Sample standard deviation (ddof = 1): same two-pass method, but divides
// the sum of squared deviations by (n - 1) instead of n. Used by the
// bootstrap and PBO Sharpe-ratio calculations.
double seq_sd_sample(const std::vector<double>& v, double mean);

// The "linear" / "type 7" quantile method (this is numpy's default, and
// also R's type-7, and Excel's PERCENTILE.INC). `data` need not be sorted
// in advance -- this function sorts its own copy.
double quantile_linear(std::vector<double> data, double q);

// Pearson correlation coefficient of two equal-length arrays (no NaNs
// allowed in -- callers filter to paired non-NaN values first). Computed
// with the two-pass mean-then-deviations method, sequential sums.
double pearson_correlation(const std::vector<double>& x, const std::vector<double>& y);
