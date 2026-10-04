// cmd_permtest.hpp
//
// CLI glue for the `permtest` subcommand (spec section 5): a permutation
// test of whether the Pearson correlation between x and y is bigger (in
// absolute value) than you'd expect from two unrelated series. Flags:
// --x --y --reps --seed --out.
//
// Input files (--x, --y): each a single numeric column with a one-line
// header (ignored), same number of rows as each other. Empty cells become
// NaN; a row is only used if BOTH x and y are non-NaN on that row
// ("pairwise non-NaN only", per the spec).
//
// Output file (--out): a CSV --
//   "r_obs,<value>"
//   "p_value,<value>"
//   (blank line)
//   "rep,r_perm" followed by one line per permutation (1..reps, in the
//   order they were drawn) giving that permutation's correlation.
#pragma once

#include <map>
#include <string>

int cmd_permtest(const std::map<std::string, std::string>& flags);
