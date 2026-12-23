// arena.hpp -- the competition between finished traders (their forecasts are read from files written by `league`).
#pragma once

#include <string>
#include <vector>

#include "ai.hpp"

namespace cme {

// Elo ratings from monthly matches: in every month each pair plays once and the higher return wins (all traders run at
// the same risk). Everybody starts at 1500; a win against a stronger opponent counts more. A game is worth k points at first;
// later the stake shrinks like 1 / months, so that every month counts alike. (With a fixed stake a rating among nine traders
// forgets half of the record within six months, and the first place is a matter of luck.) Row m = after month m.
Mat elo_path(const Mat& monthly, double k = 8.0);

// Joint decisions of several traders ("councils"). Row t uses past results only.
//   equal   : plain average of the forecasts
//   merit   : weights grow with each trader's own past risk-adjusted profit (exponential weights, refreshed monthly, with
//             a fifth of the weight always spread equally so that a fallen trader can come back)
Mat council_equal(const Ctx& c, const std::vector<const Mat*>& f);
Mat council_merit(const Ctx& c, const std::vector<const Mat*>& f, const std::vector<const Vec*>& net, double eta, Mat* weights);


// Title fights. The first trader holds the title at the start. At the end of every year (from the fifth on) all others may
// attack, with their whole record since `start`: the one with the clearest lead takes the title if its Sharpe ratio is
// better than the holder's beyond luck: lead = difference / standard error (block bootstrap), limit[y] = what y years demand.
// Returns the holder for every day. The fight is decided in the first session of the new year: only then is it known that the
// old one is over and what its last night cost. `day` is the last session of the record.
struct Fight { int day = 0, holder = 0, attacker = 0; double diff = 0.0, p = 1.0, lead = 0.0, limit = 0.0; bool won = false; };
std::vector<int> title_holders(const Derived& d, const std::vector<const Vec*>& net, const Vec& limit, int start, int reps, std::vector<Fight>* log);
// The lead (in standard errors) that takes the title after y years (index y; later years: the last value). Who may attack every
// year will be lucky once, so the limit covers all of it: if everybody is equally good, the first holder loses the title in at
// most `alpha` of all contests, all attackers and all fights up to year `last` together. It is c x (last / y)^(1/4), strict as long
// as little is known; c comes from 20,000 made-up contests whose attackers have nothing in common (real ones do: safer still).
Vec title_limits(int attackers, double alpha = 0.05, int first = 5, int last = 40);

}  // namespace cme
