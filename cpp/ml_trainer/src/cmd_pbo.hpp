// cmd_pbo.hpp
//
// CLI glue for the `pbo` subcommand (spec section 5): Probability of
// Backtest Overfitting via CSCV (combinatorially symmetric cross-validation,
// Bailey, Borwein, Lopez de Prado & Zhu 2017). Flags: --matrix --S --out
// (--S defaults to 16, as the spec's own PBO example uses).
//
// Input file (--matrix): one header line of N strategy names (used only to
// count how many strategies there are), then T data rows, each with N
// numbers -- strategy k's return in that time period. No missing values
// allowed (every cell must be a real number).
//
// Output file (--out): a CSV with header "combo_index,lambda_c" followed by
// one line per in-sample / out-of-sample split, numbered 0..C(S, S/2)-1 in the
// lexicographic order the spec describes. The overall probability of backtest
// overfitting (the fraction of those splits with lambda_c <= 0) goes in the
// companion file <out-stem>_summary.csv (header "pbo", then the value) -- see
// notes/ML_SPEC.md section 7.
//
// Limit: S is capped so that C(S, S/2) <= 3,000,000 (S <= 24); a larger S is
// refused up front with a clear error (notes/ML_SPEC.md section 10).
#pragma once

#include <map>
#include <string>

int cmd_pbo(const std::map<std::string, std::string>& flags);
