// arena.hpp -- the competition between finished traders (their forecasts are read from files written by `league`).
#pragma once

#include <string>
#include <vector>

#include "ai.hpp"

namespace cme {

// Elo ratings from monthly matches: in every month each pair plays once and the higher return wins (all traders run at
// the same risk). Everybody starts at 1500; a win against a stronger opponent counts more. Row m = after month m.
Mat elo_path(const Mat& monthly, double k = 8.0);

// Joint decisions of several traders ("councils"). Row t uses past results only.
//   equal   : plain average of the forecasts
//   merit   : weights grow with each trader's own past risk-adjusted profit (exponential weights, refreshed monthly, with
//             a fifth of the weight always spread equally so that a fallen trader can come back)
Mat council_equal(const Ctx& c, const std::vector<const Mat*>& f);
Mat council_merit(const Ctx& c, const std::vector<const Mat*>& f, const std::vector<const Vec*>& net, double eta, Mat* weights);

}  // namespace cme
