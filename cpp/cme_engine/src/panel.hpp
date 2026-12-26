// panel.hpp -- the market data the engine works on (made by  python -m src.cme.data build).
//
// Plain words: one row per trading day, one column per futures market, five tables:
//   price : close of the contract we would be holding
//   chg   : change of the contract held overnight, in price points (new contract minus new contract on a roll day),
//           so  position x mult x chg  is the profit in dollars
//   carry : yearly roll yield in price points, positive = a long position earns it
//   ok    : 1 when there is a real quote that day (only then can we trade)
//   roll  : 1 on the last close in an old contract: a position kept past this close has to be rolled, which costs money.
//           The data show this only in the next session, by the new contract. So a decision of day t may use the flags of
//           earlier days, not that of day t; only the costs of day t may.
#pragma once

#include <string>
#include <vector>

#include "mat.hpp"

namespace cme {

bool a_day(int yyyymmdd);                  // is there such a day in the calendar?

std::uint32_t crc32(std::uint32_t so_far, const char* bytes, std::size_t n);      // that of zip and zlib; begins with 0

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

    // Only the first `rows` days, as they were known at the last of these closes (if anything is cut off, a roll at that
    // close is not known yet).
    Panel head(int rows) const;
    // Everything after row t0 replaced by random junk, and the roll flags of row t0 turned around. No decision for rows <= t0
    // may change: this is the look-ahead test used on every strategy.
    Panel scrambled_after(int t0, std::uint64_t seed) const;
};

}  // namespace cme
