// opt_chain.hpp -- the end-of-day option chains of one fund (written by src/cme/option_data.py).
//
// Day t has a row of day columns (close, dividend on the ex-day, bill rate, volatility indexes, ...; perhaps strike_cut: dollars by which the
// strikes of all options were lowered before that session) and the quotes
// first(t) .. first(t+1)-1, sorted by expiry, calls before puts, strike. Prices are whole numbers (1/10,000 dollar) in the file
// and exact decimals here. A quote exists only where somebody asked a price; the bid can be 0.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "mat.hpp"

namespace cme::opt {

struct Expiry {                    // one expiry on one day
    int ymd = 0;
    int last = 0;                  // serial number of the last trading day: the date itself, or the Friday before a Saturday (Thursday before Good Friday)
    std::int64_t call = 0, put = 0, end = 0;      // calls [call, put), puts [put, end)
};

class Chain {
public:
    static Chain load(const std::string& stem);
    // For tests: days with their columns, and quotes in any order.
    struct Row { int day; int expiry; int strike; bool put; double bid, ask; int oi, volume; };
    static Chain make(const std::string& name, const std::vector<int>& dates, const std::vector<std::string>& columns, const std::vector<Vec>& values, std::vector<Row> quotes);

    int T = 0;
    std::string sym;
    std::vector<int> date, day;    // yyyymmdd, and the same as a serial number
    const Vec& col(const std::string& name) const;
    bool has_col(const std::string& name) const;

    std::span<const Expiry> expiries(int t) const { return {exp_.data() + efirst_[u(t)], exp_.data() + efirst_[u(t) + 1]}; }
    const Expiry* expiry(int t, int ymd) const;                         // null when that expiry has no quote on the day
    std::int64_t find(int t, int expiry_ymd, bool put, int strike) const;    // -1 = no quote; strike in 1/1000 dollar
    int strike(std::int64_t i) const { return strike_[static_cast<std::size_t>(i)]; }
    double bid(std::int64_t i) const { return bid_[static_cast<std::size_t>(i)] / 10000.0; }
    double ask(std::int64_t i) const { return ask_[static_cast<std::size_t>(i)] / 10000.0; }
    double mid(std::int64_t i) const { return (static_cast<double>(bid_[static_cast<std::size_t>(i)]) + ask_[static_cast<std::size_t>(i)]) / 20000.0; }
    int open_interest(std::int64_t i) const { return oi_[static_cast<std::size_t>(i)]; }
    // Would anybody choose this quote? Not to sell when an option of the same expiry that is never worth more (a put with a lower strike, a call with a
    // higher one) can be sold for more, not to buy when one that is never worth less costs less. Such quotes stand between good ones: bid 0.04, ask 4.89.
    // Nor is a quote believed that is too good to be true: when two of them would give money for nothing, the one with less trading that day is left out for
    // both (with the same trading, the wider one): SPY, 28 January 2008, calls at 134 for 2.13 to 2.15 and at 135 for 3.65 to 3.75.
    bool poor(std::int64_t i, bool to_sell) const { return (poor_[static_cast<std::size_t>(i)] & (to_sell ? 1 : 2)) != 0; }
    std::int64_t quotes() const { return static_cast<std::int64_t>(strike_.size()); }

    std::size_t number(const Expiry* e) const { return static_cast<std::size_t>(e - exp_.data()); }     // 0 .. expiry_days()-1
    std::size_t expiry_days() const { return exp_.size(); }
    // Is this the last day on which contracts of this expiry trade? (On the very last row of the file: only if the date says so.)
    bool last_day(int t, int last) const { return day[u(t)] >= last || (t + 1 < T && day[u(t) + 1] > last); }
    int row_from(int ymd) const;                                        // first row on or after a date

    // The same chain with everything after row t0 replaced by junk: prices, and also which strikes and expiries are quoted and how
    // many. Known in advance and therefore kept: the calendar, and the dividend and the strike change of the next day.
    Chain scrambled_after(int t0, std::uint64_t seed) const;

private:
    static std::size_t u(int t) { return static_cast<std::size_t>(t); }
    void index();                  // builds exp_ and checks everything
    void find_poor();
    std::vector<std::string> names_;
    std::vector<Vec> cols_;
    std::vector<std::int64_t> first_;
    std::vector<int> expiry_, strike_, put_, bid_, ask_, oi_, volume_;
    std::vector<unsigned char> poor_;    // see poor()
    std::vector<Expiry> exp_;
    std::vector<std::size_t> efirst_;
};

}  // namespace cme::opt
