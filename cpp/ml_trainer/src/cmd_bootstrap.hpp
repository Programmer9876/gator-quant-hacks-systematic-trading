// cmd_bootstrap.hpp
//
// CLI glue for the `bootstrap` subcommand (spec section 5): moving-block
// bootstrap of a return series. Flags: --series --block --reps --seed --out.
//
// Input file (--series): one header line (any text, ignored), then one
// number per line -- the return series r. Empty cells are not expected
// here (a return series should have no missing values); if one is found it
// is treated as an error, since a moving block containing a missing value
// would make the bootstrap statistics meaningless.
//
// Output file (--out): a CSV with two sections --
//   1) header "rep,mean,sharpe" followed by one line per bootstrap
//      repetition (1..reps, in the order they were drawn),
//   2) a blank line, then header "quantile,mean_q,sharpe_q" followed by
//      one line per quantile level in {0.025,0.05,0.10,0.25,0.5,0.75,
//      0.90,0.95,0.975} giving that quantile of the `mean` and `sharpe`
//      columns above (numpy's "linear"/type-7 method).
#pragma once

#include <map>
#include <string>

int cmd_bootstrap(const std::map<std::string, std::string>& flags);
