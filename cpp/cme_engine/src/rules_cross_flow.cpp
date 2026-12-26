// rules_cross_flow.cpp -- go with (or ahead of) those who have to trade: pension funds that rebalance at the end of the month, index
// funds that roll, the Treasury that sells new notes, dealers around option expiries, funds that follow trends or a volatility target.
//
// Calendar rules know only weekdays, never the list of future sessions. A decision at the close of day t is traded a day later and
// first earns money on the second weekday after t: that day is called `earn` here.
#include <algorithm>
#include <array>

#include "cross.hpp"

namespace cme {
namespace {

using std::size_t;

struct Day { int date = 0, year = 0, month = 0, number = 0, left = 0; };      // number: which weekday of its month; left: weekdays still to come in it
Day day_of(int date) {
    const int y = date / 10000, m = date / 100 % 100, next = m == 12 ? (y + 1) * 10000 + 101 : y * 10000 + (m + 1) * 100 + 1;
    const int n = weekday_number(date);
    // The first of the next month may be a weekday itself: it does not belong to this month.
    return {date, y, m, n, weekdays_between(date, next) - (weekday_number(next) == 1 ? 1 : 0)};
}
std::vector<Day> earning_days(const Ctx& c) {
    std::vector<Day> d;
    for (int t = 0; t < c.p.T; ++t) d.push_back(day_of(weekdays_after(c.p.date[static_cast<size_t>(t)], 2)));
    return d;
}

// Stocks against ten-year notes since the start of the month, in standard deviations; `done` = the same for the whole month before.
struct Race { Vec now, done; };
Race race(const Ctx& c) {
    Race r{Vec(static_cast<size_t>(c.p.T), kNaN), Vec(static_cast<size_t>(c.p.T), kNaN)};
    const int a = c.p.find("ES"), b = c.p.find("ZN");
    if (a < 0 || b < 0) return r;
    double s = 0.0, last = kNaN;
    int n = 0;
    for (int t = 0; t < c.p.T; ++t) {
        const auto u = static_cast<size_t>(t);
        if (t && c.d.month[u] != c.d.month[u - 1]) { last = n >= 10 ? s / std::sqrt(2.0 * n) : kNaN; s = 0.0; n = 0; }
        if (has(c.d.z(t, a)) && has(c.d.z(t, b))) { s += c.d.z(t, a) - c.d.z(t, b); ++n; }
        r.now[u] = n ? s / std::sqrt(2.0 * n) : kNaN;
        r.done[u] = last;
    }
    return r;
}

// Funds with fixed shares of stocks and bonds sell what has won: against the winner in the last five days of the month (or quarter), with it in
// the first five of the next, when the pressure is gone (Harvey, Mazzoleni, Melone 2025).
void rebalance(const Ctx& c, Book& b, int every) {
    const auto d = earning_days(c);
    const Race r = race(c);
    Vec y(d.size(), kNaN);
    for (size_t t = 0; t < d.size(); ++t) {
        y[t] = 0.0;
        if (d[t].left <= 4 && d[t].month % every == 0) y[t] = -r.now[t];
        else if (d[t].number <= 5 && (d[t].month + every - 1) % every == 0) y[t] = c.d.month[t] == d[t].month ? r.done[t] : r.now[t];
        if (has(y[t])) y[t] = clip(y[t], -2.0, 2.0);
    }
    b.market("ES", y);
    for (double& v : y) v = -v;
    b.market("ZN", y);
}

// Days on which the Federal Reserve announced the result of a scheduled meeting, 1994 to 2026 (the second day of long meetings). After the last
// one the two rules below fall silent: add the new year here and in src/cme/cross_reference.py. Meetings between the scheduled ones are left out,
// nobody knew them in advance. So is 18 March 2020: that meeting was given up on Sunday the 15th, before a decision for it was due.
constexpr std::array kFed = {
    19940204, 19940322, 19940517, 19940706, 19940816, 19940927, 19941115, 19941220, 19950201, 19950328, 19950523, 19950706, 19950822, 19950926, 19951115, 19951219,
    19960131, 19960326, 19960521, 19960703, 19960820, 19960924, 19961113, 19961217, 19970205, 19970325, 19970520, 19970702, 19970819, 19970930, 19971112, 19971216,
    19980204, 19980331, 19980519, 19980701, 19980818, 19980929, 19981117, 19981222, 19990203, 19990330, 19990518, 19990630, 19990824, 19991005, 19991116, 19991221,
    20000202, 20000321, 20000516, 20000628, 20000822, 20001003, 20001115, 20001219, 20010131, 20010320, 20010515, 20010627, 20010821, 20011002, 20011106, 20011211,
    20020130, 20020319, 20020507, 20020626, 20020813, 20020924, 20021106, 20021210, 20030129, 20030318, 20030506, 20030625, 20030812, 20030916, 20031028, 20031209,
    20040128, 20040316, 20040504, 20040630, 20040810, 20040921, 20041110, 20041214, 20050202, 20050322, 20050503, 20050630, 20050809, 20050920, 20051101, 20051213,
    20060131, 20060328, 20060510, 20060629, 20060808, 20060920, 20061025, 20061212, 20070131, 20070321, 20070509, 20070628, 20070807, 20070918, 20071031, 20071211,
    20080130, 20080318, 20080430, 20080625, 20080805, 20080916, 20081029, 20081216, 20090128, 20090318, 20090429, 20090624, 20090812, 20090923, 20091104, 20091216,
    20100127, 20100316, 20100428, 20100623, 20100810, 20100921, 20101103, 20101214, 20110126, 20110315, 20110427, 20110622, 20110809, 20110921, 20111102, 20111213,
    20120125, 20120313, 20120425, 20120620, 20120801, 20120913, 20121024, 20121212, 20130130, 20130320, 20130501, 20130619, 20130731, 20130918, 20131030, 20131218,
    20140129, 20140319, 20140430, 20140618, 20140730, 20140917, 20141029, 20141217, 20150128, 20150318, 20150429, 20150617, 20150729, 20150917, 20151028, 20151216,
    20160127, 20160316, 20160427, 20160615, 20160727, 20160921, 20161102, 20161214, 20170201, 20170315, 20170503, 20170614, 20170726, 20170920, 20171101, 20171213,
    20180131, 20180321, 20180502, 20180613, 20180801, 20180926, 20181108, 20181219, 20190130, 20190320, 20190501, 20190619, 20190731, 20190918, 20191030, 20191211,
    20200129, 20200429, 20200610, 20200729, 20200916, 20201105, 20201216, 20210127, 20210317, 20210428, 20210616, 20210728, 20210922, 20211103, 20211215,
    20220126, 20220316, 20220504, 20220615, 20220727, 20220921, 20221102, 20221214, 20230201, 20230322, 20230503, 20230614, 20230726, 20230920, 20231101, 20231213,
    20240131, 20240320, 20240501, 20240612, 20240731, 20240918, 20241107, 20241218, 20250129, 20250319, 20250507, 20250618, 20250730, 20250917, 20251029, 20251210,
    20260128, 20260318, 20260429, 20260617, 20260729, 20260916, 20261028, 20261209};

const char* const kStocks[] = {"ES", "NQ", "YM", "RTY"};

}  // namespace

void add_flow_rules(std::vector<Rule>& r) {
    auto add = [&r](const std::string& name, const std::string& text, const std::function<void(const Ctx&, Book&)>& f) {
        r.push_back({name, "flow", text, [f](const Ctx& c, Mat& o) { Book b(c, o); f(c, b); }, true});
    };
    auto calendar = [&add](const std::string& name, const std::string& text, std::vector<std::string> markets, const std::function<double(const Day&)>& size) {
        add(name, text, [markets, size](const Ctx& c, Book& b) {
            Vec y;
            for (const Day& d : earning_days(c)) y.push_back(size(d));
            for (const auto& m : markets) b.market(m, y, 1.0 / static_cast<double>(markets.size()));
        });
    };
    add("rebalance_month", "pension funds restore their shares of stocks and bonds at the end of the month: against the winner in the last five days, with it in the first five of the next",
        [](const Ctx& c, Book& b) { rebalance(c, b, 1); });
    add("rebalance_quarter", "the same at the end of a quarter only", [](const Ctx& c, Book& b) { rebalance(c, b, 3); });
    calendar("bond_month_end", "bond indexes get longer at the end of the month and their funds must buy: long notes and bonds in the last five days (Hartley, Schwarz 2019)", {"ZN", "ZB"},
             [](const Day& d) { return d.left <= 4 ? 1.0 : 0.0; });
    calendar("treasury_auction", "dealers make room for new ten- and thirty-year notes: short in the five days up to the auction in the second week, long in the five after (Lou, Yan, Zhang 2013)", {"ZN", "ZB"},
             [](const Day& d) {
                 if (d.year < 2009 && d.month % 3 != 2) return 0.0;                              // once a quarter until 2008, then monthly
                 const int n = weekdays_between(nth_weekday(d.year, d.month, 2, 2), d.date);      // the second Wednesday
                 return n >= -4 && n <= 0 ? -1.0 : n >= 1 && n <= 5 ? 1.0 : 0.0;
             });
    calendar("expiry_week", "stock-index options expire on the third Friday: long stocks in that week, when dealers unwind their hedges (Stivers, Sun 2013)", {kStocks, kStocks + 4},
             [](const Day& d) { const int n = weekdays_between(d.date, nth_weekday(d.year, d.month, 4, 3)); return n >= 0 && n <= 4 ? 1.0 : 0.0; });
    calendar("expiry_hangover", "the week after the third Friday: short stocks", {kStocks, kStocks + 4},
             [](const Day& d) { const int n = weekdays_between(nth_weekday(d.year, d.month, 4, 3), d.date); return n >= 1 && n <= 5 ? -1.0 : 0.0; });
    calendar("fed_day", "long stocks on the day of a scheduled Federal Reserve decision (Lucca, Moench 2015)", {kStocks, kStocks + 4},
             [](const Day& d) { return std::binary_search(kFed.begin(), kFed.end(), d.date) ? 1.0 : 0.0; });
    calendar("fed_weeks", "long stocks in the even weeks after a Federal Reserve meeting: 0, 2, 4 and 6 (Cieslak, Morse, Vissing-Jorgensen 2019)", {kStocks, kStocks + 4},
             [](const Day& d) {
                 const auto next = std::upper_bound(kFed.begin(), kFed.end(), weekdays_after(d.date, 1));     // the meeting of tomorrow counts: its week starts a day early
                 if (next == kFed.begin()) return 0.0;
                 const int n = weekdays_between(*(next - 1), d.date);                                        // -1 = the day before the meeting
                 return n <= 33 && (n + 1) % 10 < 5 ? 1.0 : 0.0;
             });
    r.push_back({"index_fund_roll", "flow", "commodity index funds buy the next contract from the fifth to the ninth weekday: be there first, long from the first to the ninth (after Mou 2011)",
                 [](const Ctx& c, Mat& o) {
                     const auto d = earning_days(c);
                     for (int j = 0; j < c.p.N; ++j) {
                         const std::string& g = c.p.cls[static_cast<size_t>(j)];
                         if (g == "ENERGY" || g == "GRAINS" || g == "METALS" || g == "MEATS") for (int t = 0; t < c.p.T; ++t) o(t, j) = d[static_cast<size_t>(t)].number <= 9 ? 1.0 : 0.0;
                     }
                 }});
    r.push_back({"window_dressing", "flow", "managers show off with the winners of the quarter: winners against losers of a group in its last five days, the other way round in the first five of the next",
                 [](const Ctx& c, Mat& o) {
                     const auto d = earning_days(c);
                     Mat move(c.p.T, c.p.N), whole(c.p.T, c.p.N);
                     for (int j = 0; j < c.p.N; ++j) {
                         double s = 0.0, last = kNaN;
                         int n = 0;
                         for (int t = 0; t < c.p.T; ++t) {
                             const auto u = static_cast<size_t>(t);
                             if (t && (c.d.month[u] - 1) / 3 != (c.d.month[u - 1] - 1) / 3) { last = n >= 40 ? s / std::sqrt(static_cast<double>(n)) : kNaN; s = 0.0; n = 0; }
                             if (has(c.d.z(t, j))) { s += c.d.z(t, j); ++n; }
                             if (n) move(t, j) = s / std::sqrt(static_cast<double>(n));
                             whole(t, j) = last;
                         }
                     }
                     for (int t = 0; t < c.p.T; ++t) {
                         const auto u = static_cast<size_t>(t);
                         const bool end = d[u].left <= 4 && d[u].month % 3 == 0, start = d[u].number <= 5 && d[u].month % 3 == 1;
                         for (int j = 0; j < c.p.N; ++j) o(t, j) = end ? move(t, j) : start ? (c.d.month[u] == d[u].month ? -whole(t, j) : -move(t, j)) : 0.0;
                     }
                     minus_group_mean(c, o, 3);
                 }});
    add("small_january", "small against large stocks from the 18th of December to the 12th of January: tax selling ends", [](const Ctx& c, Book& b) {
        for (const char* m : {"RTY", "EMD"}) {
            const Basket q = make_basket(c, {m, "EQUITY", {m, "ES"}, {1, -1}, Ratio::Value});
            Vec y;
            for (int t : q.s.t) { const int md = weekdays_after(c.p.date[static_cast<size_t>(t)], 2) % 10000; y.push_back(md >= 1218 || md <= 112 ? 1.0 : 0.0); }
            b.basket(q, y, 0.5);
        }
    });
    r.push_back({"trend_fund_flow", "flow", "trend-following funds trade slowly: go where their signal (crossover 32/128) has moved in the last week",
                 [](const Ctx& c, Mat& o) {
                     per_market(c, o, [](const Line& s, Vec& y) { const Vec x = trend_units(s.cumz, 32); for (size_t k = 5; k < y.size(); ++k) y[k] = x[k] - x[k - 5]; });
                 }});
    r.push_back({"stop_cascade", "flow", "a long trend breaks through its 20-day low (or high): the followers' stop orders push on for ten days",
                 [](const Ctx& c, Mat& o) {
                     per_market(c, o, [](const Line& s, Vec& y) {
                         const Vec x = trend_units(s.cumz, 32), lo = moving_min(s.adj, 20), hi = moving_max(s.adj, 20);
                         int left = 0;
                         double side = 0.0;
                         for (size_t k = 20; k < y.size(); ++k) {
                             if (!has(x[k - 1])) continue;
                             if (x[k - 1] > 1.0 && above(lo[k - 1], s.adj[k], s.sig[k])) { left = 10; side = -1.0; }
                             if (x[k - 1] < -1.0 && above(s.adj[k], hi[k - 1], s.sig[k])) { left = 10; side = 1.0; }
                             y[k] = left > 0 ? side : 0.0;
                             if (left > 0) --left;
                         }
                     });
                 }});
    r.push_back({"volatility_fund_flow", "flow", "funds with a volatility target buy stocks and bonds when volatility has fallen and sell when it has risen: go with the change of the last week",
                 [](const Ctx& c, Mat& o) {
                     per_market(c, o, [&c](const Line& s, Vec& y) {
                         const std::string& g = c.p.cls[static_cast<size_t>(s.j)];
                         if (g != "EQUITY" && g != "RATES") return;
                         for (size_t k = 5; k < y.size(); ++k) if (has(s.sig[k - 5]) && s.sig[k] > 0.0 && s.sig[k - 5] > 0.0) y[k] = -std::log(s.sig[k] / s.sig[k - 5]);
                     });
                 }});
}

}  // namespace cme
