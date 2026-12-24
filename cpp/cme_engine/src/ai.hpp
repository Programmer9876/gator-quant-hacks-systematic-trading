// ai.hpp -- what all AI traders share: inputs, targets, the walk-forward calendar and the list of traders.
//
// THE CONTRACT EVERY AI TRADER SIGNS
//   * It returns a T x N table of raw forecasts (any scale, NaN = no opinion). Row t may depend on rows <= t only.
//   * It is refitted at the turn of every year (or less often) on past data and then forecasts the new year. A training
//     example of day t with horizon h is finished on day t+1+h, so a fit made at the close of day `fit` may use it only if
//     t + 1 + h <= fit. Everything learned from data counts: weights, averages, feature selection, stopping time, settings.
//   * Whether a contract is rolled at the close of day t shows only in the next session (panel.hpp).
//   * It is deterministic: random numbers come from Rng(seed, stream), results do not depend on the number of threads.
//   * The `canary` command replaces the future by junk and compares all earlier forecasts bit by bit.
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "rules.hpp"

namespace cme {

// Inputs: K numbers per market and day, about -2 .. +2 in size; NaN = missing (fill with 0 = "average").
struct Features {
    int T = 0, N = 0, K = 0;
    std::vector<std::string> names;
    std::vector<float> x;                               // x[((t * N) + j) * K + k]
    int column(const std::string& name) const;          // k of an input; an unknown name is an error, never a wrong number
    const float* at(int t, int j) const { return x.data() + (static_cast<std::size_t>(t) * static_cast<std::size_t>(N) + static_cast<std::size_t>(j)) * static_cast<std::size_t>(K); }
    float* at(int t, int j) { return x.data() + (static_cast<std::size_t>(t) * static_cast<std::size_t>(N) + static_cast<std::size_t>(j)) * static_cast<std::size_t>(K); }
};
// The standard set: 34 classic signals (forecast / 10), 4 numbers about volatility and correlation, risk group flags.
Features make_features(const Ctx& c);

// What a trader learns to predict: the move from the close of t+1 (where a forecast of day t is traded) to the close of
// t+1+h, in units of today's volatility times sqrt(h), limited to -4 .. +4. NaN when the market is not live on day t or
// the h days are not over yet.
Mat target(const Ctx& c, int h);

// One step of the walk-forward: learn from everything finished by the close of row `fit`, the last session of a year, then
// forecast rows from .. to-1. `from` is the first session of the new year: before that day nobody can tell from the data that
// the year is over, and the paper account, which gets one day after the other, must do exactly the same as the back-test.
struct Fold { int fit = 0, from = 0, to = 0; };
std::vector<Fold> yearly_folds(const Ctx& c, int first_year, int every = 1);

// Weight of a training example so that every day counts the same whatever the number of markets: risk share on that day.
Mat day_weights(const Ctx& c);

struct AgentCfg {
    int first_year = 1990;        // first year that is forecast (the first fit sees about nine years)
    int every = 1;                // years between two fits (tuning runs use 4 to save time; the league uses 1)
    std::uint64_t seed = 1;
    bool quick = false;           // smaller networks / fewer repeats, for tests only
};

struct Agent {
    std::string name, kind, text;
    std::function<Mat(const Ctx&, const AgentCfg&)> trade;
};
const std::vector<Agent>& all_agents();
const Agent& agent(const std::string& name);
// A trader's forecast the way it is traded: live markets only, in the usual scale.
Mat finished(const Agent& a, const Ctx& c, const AgentCfg& g);

// The standard settings of the league: correlation-aware sizing and cost-aware no-trade zones, chosen on data up to 2012.
SimCfg league_rules();

void add_linear_agents(std::vector<Agent>& a);
void add_tree_agents(std::vector<Agent>& a);
void add_forest_agents(std::vector<Agent>& a);
void add_mlp_agents(std::vector<Agent>& a);
void add_lstm_agents(std::vector<Agent>& a);
void add_rl_agents(std::vector<Agent>& a);
void add_network_agents(std::vector<Agent>& a);
void add_experts_agents(std::vector<Agent>& a);
void add_allocator_agents(std::vector<Agent>& a);
void add_genes_agents(std::vector<Agent>& a);

}  // namespace cme
