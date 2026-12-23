// panel.hpp -- the market data the engine works on (made by  python -m src.cme.data build).
//
// Plain words: one row per trading day, one column per futures market, five tables:
//   price : close of the contract we would be holding
//   chg   : change of the contract held overnight, in price points (new contract minus new contract on a roll day),
//           so  position x mult x chg  is the profit in dollars
//   carry : yearly roll yield in price points, positive = a long position earns it
//   ok    : 1 when there is a real quote that day (only then can we trade)
//   roll  : 1 on the last close in an old contract: a position kept past this close has to be rolled, which costs money
#pragma once

#include <string>
#include <vector>

#include "mat.hpp"

namespace cme {

struct Panel {
    int T = 0, N = 0;
    std::vector<int> date;                 // yyyymmdd, increasing
    std::vector<std::string> sym, cls;     // ticker and risk group
    std::vector<int> group;                // risk group as a number 0..groups-1, in order of first appearance
    int groups = 0;
    Vec mult, tick, fee, half_spread;      // $ per point, smallest step, $ per contract per side, points
    Mat price, chg, carry, ok, roll;

    static Panel load(const std::string& stem);   // reads <stem>.txt and <stem>.bin; throws std::runtime_error
    void save(const std::string& stem) const;
    void index_groups();                          // fills `group` and `groups` from `cls`
    void check() const;                           // throws if the data are inconsistent
    std::uint64_t id() const;                     // fingerprint of everything in here: other data, other number

    int find(const std::string& symbol) const;    // column number, -1 if unknown
    int row_from(int yyyymmdd) const;             // first row on or after that date (T if none)

    Panel head(int rows) const;                   // only the first `rows` days
    // Everything after row t0 replaced by random junk. Nothing computed for rows <= t0 may change: this is the
    // look-ahead test used on every strategy.
    Panel scrambled_after(int t0, std::uint64_t seed) const;
};

}  // namespace cme
