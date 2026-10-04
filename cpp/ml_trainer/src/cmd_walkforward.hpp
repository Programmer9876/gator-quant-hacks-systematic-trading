// cmd_walkforward.hpp
//
// CLI glue for the `walkforward` subcommand: reads --data/--config, runs
// the walk-forward loop, writes --out (preds.csv) and, for a linear model,
// --coefs (coefs.csv). See walkforward.hpp for the actual algorithm.
#pragma once

#include <map>
#include <string>

int cmd_walkforward(const std::map<std::string, std::string>& flags);
