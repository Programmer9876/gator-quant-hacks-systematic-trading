// genes.hpp -- a machine that writes trading formulas and is judged only on years it has not seen (ai_genes.cpp).
#pragma once

#include <string>
#include <vector>

#include "ai.hpp"

namespace cme {

struct GenesCfg {
    int    pool = 20000;          // random formulas
    int    people = 600;          // size of the population that evolves
    int    rounds = 5;            // generations per year (twice as many in the first)
    int    keep = 50;             // formulas that vote
    double node_price = 0.02;     // yearly Sharpe ratio that every further node must bring
    double alike = 0.70;          // two voters may not be more correlated than this
};

// Who votes. random: the best of the random pool. evolved: the best of everything bred so far. fresh: the same, but judged by what the
// classic mix does not explain. strict: random, but only formulas better than what scrambled signs of the same weeks show. crowd:
// the whole random pool, every formula weighted by its shrunken t-value.
// Second design. rest: like crowd, for what neither the classic mix nor being long explains. broad: like evolved, for formulas that earn in most of
// four worlds (stocks, rates, currencies, commodities).
enum class Vote { Random, Evolved, Fresh, Strict, Crowd, Rest, Broad };
Vote vote_named(const std::string& s);

struct Voter { int year = 0; double score = 0.0, sign = 0.0; std::string text; };     // who was chosen for which year
Mat genes(const Ctx& c, const AgentCfg& g, const GenesCfg& k, Vote v, std::vector<Voter>* log = nullptr);

}  // namespace cme
