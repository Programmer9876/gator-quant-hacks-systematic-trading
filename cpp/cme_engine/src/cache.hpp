// cache.hpp -- results that many strategies share: worked out on first use, kept as long as the Derived object lives.
//
// Nothing here changes a number, it only avoids doing the same work again: the zoo of 85 rules and the AI traders ask for
// the same market lines, the same classic forecasts and the same sizing equations hundreds of times.
#pragma once

#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "rules.hpp"
#include "sim.hpp"

namespace cme {

struct Cache {
    std::mutex busy;                                                                 // held only while looking up or for short work
    std::map<std::pair<double, double>, std::shared_ptr<const RiskModel>> model;     // by (own, halflife), see sim.hpp
    Mat width;                                                                       // cost-aware part of the no-trade zone at normal costs
    std::vector<Line> line;                                                          // one per market
    std::map<std::string, std::shared_future<std::shared_ptr<const Mat>>> forecast;  // by rule name
};

}  // namespace cme
