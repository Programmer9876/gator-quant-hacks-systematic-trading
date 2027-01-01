// test_options.cpp -- checks of the option part: mathematics, margin rules, the strategy language and the simulation.
//
// The small chains are made up and the sums in the comments are worked out by hand.
#include "check.hpp"
#include "opt_math.hpp"
#include "opt_sim.hpp"

namespace cme::test {

using namespace cme::opt;
using Row = Chain::Row;

namespace {

const std::vector<std::string> kCols = {"close", "dividend", "rate", "vix", "vix3m"};

// A chain with one price per day, no dividends, no interest; quotes are added by the caller.
struct Small {
    std::vector<int> date;
    std::vector<Vec> col;
    std::vector<Row> q;
    explicit Small(const Vec& price, int from = 20180102) : date(weekdays(from, static_cast<int>(price.size()))), col{price, Vec(price.size(), 0.0), Vec(price.size(), 0.0), Vec(price.size(), 20.0), Vec(price.size(), 20.0)} {}
    void quote(int day, int expiry_day, char kind, double K, double bid, double ask) { q.push_back({day, date[static_cast<size_t>(expiry_day)], static_cast<int>(std::lround(K * 1000)), kind == 'P', bid, ask, 10, 10}); }
    Chain chain() const { return Chain::make("TEST", date, kCols, col, q); }
};

OptResult run(const Chain& c, const std::string& spec, OptCfg cfg = {}, const Mat* gear = nullptr) {
    const Smile s(c);
    return run_options(s, read_specs(spec), cfg, 0, c.T, gear);
}

OptCfg plain(double capital = 100000) { OptCfg c; c.capital = capital; return c; }

}  // namespace

// A fund that wanders, with quarterly dividends, and options at Black's prices with a smile: weekly expiries, strikes 1 apart.
Chain made_up(int T, std::uint64_t seed, const World& w) {
    const double rate = w.rate;
    Rng r(seed);
    Vec price, vix, vix3m, div, rates;
    double x = 100, v = 0.18;
    std::vector<int> date = weekdays(w.from, T, true);
    std::vector<int> day;
    for (int d : date) day.push_back(serial(d));
    for (int t = 0; t < T; ++t) {
        v = w.fair ? 0.18 : std::max(0.08, v + 0.04 * (0.18 - v) + 0.008 * r.normal());
        const double d = t % 63 == 40 ? 0.5 : 0.0;
        x = std::round(100 * (x * (t == 100 ? w.leap : 1.0) * std::exp(0.0003 + v / 15.87 * r.normal()) - d)) / 100;
        price.push_back(x); div.push_back(d); vix.push_back(100 * v); vix3m.push_back(100 * (0.5 * v + 0.09)); rates.push_back(rate);
    }
    std::vector<Row> q;
    for (int t = 0; t < T; ++t) {
        const auto i = static_cast<size_t>(t);
        for (int e = day[i] - weekday(day[i]) + 4; e <= day[i] + 95; e += e > day[i] + 40 ? 28 : 7) {
            if (e < day[i]) continue;
            const double y = (e - day[i]) / 365.0, D = std::exp(-rate * y);
            for (int K = static_cast<int>(price[i] * 0.8); K <= price[i] * 1.2; ++K)
                for (const bool put : {false, true}) {
                    const double vol = (w.dear + w.swing * std::sin(t / 40.0)) * vix[i] / 100 * (w.fair ? 1.0 : 1.0 - 1.2 * std::log(K / price[i])), p = black(price[i] / D, K, vol * std::sqrt(y), D, put);
                    const double half = 0.01 + 0.01 * p;
                    if (p + half < 0.015) continue;
                    q.push_back({t, yyyymmdd(e), K * 1000, put, std::max(0.0, std::floor(100 * (p - half)) / 100), std::ceil(100 * (p + half)) / 100, 5, 5});
                }
        }
    }
    Vec vvix, skew;
    for (int t = 0; t < T; ++t) { vvix.push_back(60 + 1.7 * vix[static_cast<size_t>(t)]); skew.push_back(122 + 8 * std::sin(t / 25.0)); }
    std::vector<std::string> cols = kCols;
    cols.insert(cols.end(), {"vvix", "skew"});
    return Chain::make("MADE", date, cols, {price, div, rates, vix, vix3m, vvix, skew}, std::move(q));
}

void option_math() {
    Day d;
    for (int s = 0; s < 25000; ++s, d.next()) {
        if (serial(d.ymd()) != s || yyyymmdd(s) != d.ymd() || weekday(s) != d.w) { CHECK(false); break; }
    }
    for (int e : {20080119, 20150117, 20150220, 20140419, 20220414, 20181221, 20121222}) { at = std::to_string(e); CHECK(monthly_expiry(e)); }
    for (int e : {20080125, 20150213, 20181228, 20181214, 20180329}) { at = std::to_string(e); CHECK(!monthly_expiry(e)); }
    at = "";
    CHECK(last_trading_day(20080322) == serial(20080320) && last_trading_day(20140419) == serial(20140417) && last_trading_day(20140418) == serial(20140417));    // Good Friday
    CHECK(last_trading_day(20190418) == serial(20190418) && last_trading_day(20160325) == serial(20160324) && last_trading_day(20160415) == serial(20160415));
    CHECK(last_trading_day(20080119) == serial(20080118) && last_trading_day(20150220) == serial(20150220));

    // Values from the closed formula in Python.
    NEAR(black(100, 100, 0.2, 1, false), 7.965567455406, 1e-11); NEAR(black(100, 100, 0.2, 1, true), 7.965567455406, 1e-11);
    NEAR(black(110, 100, 0.3, 0.95, false), 17.23396144652, 1e-10); NEAR(black(110, 100, 0.3, 0.95, true), 7.733961446516, 1e-10); NEAR(black_delta(110, 100, 0.3, false), 0.6800006437828, 1e-12);
    CHECK(black(90, 100, 0, 0.5, true) == 5.0 && black(90, 100, 0, 0.5, false) == 0.0 && black_delta(90, 100, 0, true) == -1.0);
    Rng r(5);
    for (int i = 0; i < 3000; ++i) {
        const double F = 20 + 300 * r.uniform(), sd = 0.005 + 0.6 * r.uniform(), K = F * std::exp((r.uniform() - 0.5) * 6 * sd), D = 0.9 + 0.1 * r.uniform();
        const bool put = r.uniform() < 0.5;
        at = "case " + std::to_string(i);
        const double p = black(F, K, sd, D, put), h = 1e-5 * F;
        NEAR(black(F, K, sd, D, false) - black(F, K, sd, D, true), D * (F - K), 1e-10 * F);                 // call and put of a strike
        NEAR(black_delta(F, K, sd, put), (black(F + h, K, sd, 1, put) - black(F - h, K, sd, 1, put)) / (2 * h), 1e-6);
        NEAR(black_vega(F, K, sd, D), (black(F, K, sd + 1e-5, D, put) - black(F, K, sd - 1e-5, D, put)) / 2e-5, 1e-4 * F);
        if (p - D * std::max(put ? K - F : F - K, 0.0) > 1e-7 * F) NEAR(implied_sd(p, F, K, D, put), sd, 1e-7);
    }
    at = "";
    CHECK(std::isnan(implied_sd(10 + 1e-12, 110, 100, 1, false)) && std::isnan(implied_sd(10 + 1e-12, 100, 110, 1, true)) && has(implied_sd(10 + 1e-5, 110, 100, 1, false)));      // rounding is no time value
    CHECK(std::isnan(implied_sd(9.99, 110, 100, 1, false)) && std::isnan(implied_sd(0, 100, 100, 1, true)) && std::isnan(implied_sd(100, 100, 100, 1, false)));
}

void option_margin() {
    const auto o = [](double units, char kind, double K, double mark, int last = 30) { return Held{units, K, kind == 'P', last, mark, 100, 0.1, 1}; };
    NEAR(broker_margin({o(-1, 'P', 95, 1.5)}, 0, 100), 15.0, 1e-12);                                       // 20 - 5 out of the money
    NEAR(broker_margin({o(-1, 'P', 80, 0.2)}, 0, 100), 8.0, 1e-12);                                        // at least 10% of the strike
    NEAR(broker_margin({o(-1, 'C', 125, 0.2)}, 0, 100), 10.0, 1e-12);                                      // at least 10% of the price
    NEAR(broker_margin({o(-1, 'C', 90, 11)}, 0, 100), 20.0, 1e-12);                                        // in the money: 20
    NEAR(broker_margin({o(-1, 'P', 95, 1.5), o(-1, 'C', 102, 1)}, 0, 100), 18.0, 1e-12);                   // strangle: the dearer side only
    NEAR(broker_margin({o(-1, 'P', 95, 1.5), o(1, 'P', 90, 0.5)}, 0, 100), 4.0, 1e-12);                    // 5 wide, already 1 taken in
    NEAR(broker_margin({o(-1, 'P', 95, 1.5), o(1, 'P', 90, 0.5), o(-1, 'C', 105, 1), o(1, 'C', 112, 0.25)}, 0, 100), 5.25, 1e-12);     // condor: 7 - 1 - 0.75
    NEAR(broker_margin({o(1, 'C', 100, 3), o(-1, 'C', 105, 1)}, 0, 100), 2.0, 1e-12);                      // bought spread: what it costs
    NEAR(broker_margin({o(-1, 'C', 100, 2, 30), o(1, 'C', 100, 3, 60)}, 0, 100), 1.0, 1e-12);              // calendar: what it costs
    NEAR(broker_margin({o(-1, 'C', 100, 3, 60), o(1, 'C', 100, 2, 30)}, 0, 100), 22.0, 1e-12);             // the bought one ends first: no cover
    NEAR(broker_margin({o(-2, 'P', 95, 1.5), o(1, 'P', 90, 0.5)}, 0, 100), 19.0, 1e-12);                   // one pair 4, one alone 15
    NEAR(broker_margin({}, 1, 100), 25.0, 1e-12); NEAR(broker_margin({}, 1, 100, true), 50.0, 1e-12); NEAR(broker_margin({}, -1, 100), 30.0, 1e-12);
    NEAR(broker_margin({o(-1, 'C', 105, 1)}, 1, 100), 25.0, 1e-12);                                        // covered call
    NEAR(broker_margin({o(-1, 'C', 80, 21)}, 1, 100), 20.0, 1e-12);                                        // the stock counts up to the strike
    NEAR(broker_margin({o(-2, 'C', 105, 1)}, 1, 100), 40.0, 1e-12);                                        // one covered, one alone 20 - 5
    NEAR(broker_margin({o(1, 'P', 95, 1.5)}, 1, 100), 16.0, 1e-12);                                        // 10% of 95 + 5 + the put itself
    NEAR(broker_margin({o(1, 'P', 95, 1.5), o(-1, 'C', 105, 1)}, 1, 100, true), 51.5, 1e-12);
    NEAR(broker_margin({o(-1, 'C', 105, 1), o(1, 'C', 125, 0.1)}, 1, 100), 25.1, 1e-12);                   // a far call more: the stock is still the cover
    NEAR(broker_margin({o(-1, 'C', 105, 1), o(1, 'C', 125, 0.1)}, 1, 100, true), 50.1, 1e-12);
    NEAR(broker_margin({o(1, 'P', 120, 20), o(1, 'P', 100, 2)}, 1, 100), 32.0, 1e-12);                     // the put at 100 protects better: 10, not 12
    {   // One strike, two last days, one cover: the order of the list must not matter.
        const Held late = o(-2, 'P', 90, 0.61, 60), soon = o(-3, 'P', 90, 0.0, 7), cover = o(2, 'P', 100, 3.71, 60);
        NEAR(broker_margin({late, soon, cover}, 0, 100), broker_margin({soon, late, cover}, 0, 100), 1e-12);
    }
    {   // The least of all ways to cover the sold options, whatever the order of the list. Two sold puts, two bought ones: which one covers which?
        const std::vector<std::pair<std::vector<Held>, double>> cases = {
            // The put at 100 fits both, the one at 95 only the sold one that ends soon.
            {{o(-1, 'P', 105, 6, 30), o(-1, 'P', 100, 4, 60), o(1, 'P', 100, 4.5, 60), o(1, 'P', 95, 1, 30)}, 10 - 6 - 4 + 4.5 + 1},
            // The dearer side is that of the call. A cover of the put costs nothing there: the pair is worth more to us than its width says.
            {{o(-1, 'C', 100, 3), o(-1, 'P', 90, 0.4), o(1, 'P', 70, 0.02)}, 20 - 0.4 + 0.02},
        };
        for (auto [book, least] : cases) {
            std::sort(book.begin(), book.end(), [](const Held& a, const Held& b) { return a.K < b.K; });
            do NEAR(broker_margin(book, 0, 100), least, 1e-9); while (std::next_permutation(book.begin(), book.end(), [](const Held& a, const Held& b) { return std::tie(a.K, a.units, a.last) < std::tie(b.K, b.units, b.last); }));
        }
    }
    {   // Splitting a line, turning the list round and more money for everything: the same answer. Never above any single way to cover.
        Rng r(4);
        for (int i = 0; i < 400; ++i) {
            std::vector<Held> a;
            for (int k = 1 + static_cast<int>(r.below(8)); k > 0; --k) {
                const int days = 30 * (1 + static_cast<int>(r.below(3))), K = 80 + 5 * static_cast<int>(r.below(9));
                const double sd = 0.25 * std::sqrt(days / 365.0);
                const bool put = r.uniform() < 0.5;
                a.push_back({(r.uniform() < 0.5 ? -1.0 : 1.0) * static_cast<double>(1 + r.below(3)), static_cast<double>(K), put, days, black(100, K, sd, 1, put), 100, sd, 1});
            }
            const double stock = static_cast<double>(r.below(4)) - 1.0, x = broker_margin(a, stock, 100);
            std::vector<Held> b(a.rbegin(), a.rend()), c;
            CHECK(broker_margin(b, stock, 100) == x);
            for (Held h : a) { h.units /= 2; c.push_back(h); c.push_back(h); }
            NEAR(broker_margin(c, stock, 100), x, 1e-9);
            for (Held& h : b) h.units *= 700;
            NEAR(broker_margin(b, 700 * stock, 100), 700 * x, 1e-6);
            double alone = std::max(-stock, 0.0) * 30 + std::max(stock, 0.0) * 25, side[2] = {0, 0};      // every option for itself
            for (const Held& h : a) if (h.units > 0) alone += h.units * h.mark; else side[h.put] -= h.units * std::max(20 - std::max(h.put ? 100 - h.K : h.K - 100, 0.0), h.put ? 0.1 * h.K : 10.0);
            CHECK(x <= alone + std::max(side[0], side[1]) + 1e-9);
        }
    }
    CHECK(broker_margin({}, 0, 100) == 0.0);

    const Scan flat{0.10, 0.10, 0.0, 0.0, 3};
    NEAR(scan_margin({}, 2, 100, flat), 20.0, 1e-12); NEAR(scan_margin({}, -2, 100, flat), 20.0, 1e-12);
    NEAR(scan_margin({o(-1, 'C', 100, 4)}, 0, 100, flat), black(110, 100, 0.1, 1, false) - black(100, 100, 0.1, 1, false), 1e-12);
    NEAR(scan_margin({o(-1, 'C', 100, 4)}, 1, 100, flat), 10.0 + black(90, 100, 0.1, 1, false) - black(100, 100, 0.1, 1, false), 1e-12);
    CHECK(scan_margin({o(-1, 'C', 100, 4)}, 0, 100, Scan{}) > scan_margin({o(-1, 'C', 100, 4)}, 0, 100, Scan{0.08, 0.06, 0.0, 0.0, 3}));
    NEAR(scan_margin({o(-4, 'P', 1, 0)}, 0, 100, Scan{}), 1.5, 1e-12);                                     // worthless, but still a sold option
}

void option_language() {
    const Spec s = Spec::parse("condor: legs=-1P:d20,+1P:-5,-0.5C:m103.5,+1C:=@60 dte=45 exit=21 tp=50 sl=200 ladder=3 if=vix>15&ts<100 while=trend>-2.5 hedge=0.1 calm=20 size=1.5 monthly");
    CHECK(s.name == "condor" && s.legs.size() == 4 && s.legs[0].put && s.legs[0].ratio == -1 && s.legs[0].by == Leg::By::Delta && s.legs[0].x == 0.2);
    CHECK(s.legs[1].by == Leg::By::Shift && s.legs[1].x == -0.05 && s.legs[2].by == Leg::By::Money && s.legs[2].ratio == -0.5 && std::fabs(s.legs[2].x - 1.035) < 1e-12);
    CHECK(s.legs[3].by == Leg::By::Same && s.legs[3].dte == 60 && s.dte == 45 && s.exit == 21 && s.tp == 50 && s.sl == 200 && s.ladder == 3 && s.monthly);
    CHECK(s.start.size() == 2 && s.start[1].signal == "ts" && !s.start[1].above && s.stay[0].value == -2.5 && s.hedge == 0.1 && s.calm == 20 && s.size == 1.5);
    CHECK(Spec::parse("x: legs=-1C:atm hedge=daily").hedge == 0.0 && Spec::parse("x: legs=-1C:atm").hedge == -1);
    CHECK(read_specs("a: stock=1; b: legs=-1P:atm # comment").size() == 2);
    for (const char* bad : {"x legs=-1C:atm", "x:", "two words: stock=1", "x: legs=C:atm", "x: legs=-1X:atm", "x: legs=-1C:d0", "x: legs=-1C:d100", "x: legs=-1C:+5", "x: legs=-1C:=", "x: legs=-1C:atm@0",
                            "x: legs=-1C:atm dte=30 exit=30", "x: legs=-1C:atm,+1C:=@20 dte=30 exit=20", "x: legs=-1C:atm nonsense=1", "x: legs=-1C:atm dte=x", "x: legs=-1C:atm tp=5 tp=6", "x: legs=-1C:atm size=0",
                            "x: legs=-1C:atm if=vix", "x: legs=0C:atm", "x: legs=-1C:atm ladder=0", "x: legs=-1C:m10", "x: legs=-1C:atm hedge=-2",
                            "x: stock=1 if=vix>50", "x: stock=1 while=trend>0", "x: stock=1 tp=50", "x: stock=1 size=0.5", "x: stock=1 hedge=daily", "x: stock=1 legs=", "x: legs=-1C:atm,,+1C:+5", "x: legs=-1C:atm,",
                            "x: legs=-1C:atm if=vix>10&", "x,y: stock=1"}) { at = bad; THROWS(Spec::parse(bad)); }
    at = "";
    THROWS(read_specs("a: stock=1; a: stock=2")); THROWS(read_specs(" # nothing"));
}

void option_accounts() {
    {   // Covered call, 1,000 shares. Start: shares +5, call sold at 1.00 (middle 1.05), fee 6.50. End: the call costs 2 per share, shares change hands for 5.
        Small m({100, 101, 102, 103, 104});
        m.quote(0, 4, 'C', 102, 1.00, 1.10); m.quote(1, 4, 'C', 102, 1.20, 1.40); m.quote(2, 4, 'C', 102, 1.30, 1.50); m.quote(3, 4, 'C', 102, 1.70, 1.90); m.quote(4, 4, 'C', 102, 1.90, 2.10);
        const OptResult r = run(m.chain(), "cc: stock=1 legs=-1C:m102 dte=5", plain());
        NEAR_ALL(r.equity.data(), (List{99938.5, 100000 - 5 - 6.5 + 1000 + 1000 - 1300, 100000 - 5 - 6.5 + 2000 + 1000 - 1400, 100000 - 5 - 6.5 + 3000 + 1000 - 1800, 102983.5}), 1e-8);
        CHECK(r.trades.size() == 1 && r.trades[0].why == 'e' && r.trades[0].to == 4);
        NEAR(r.trades[0].pnl, 1000 - 6.5 - 2000 - 5, 1e-9); NEAR(r.trades[0].premium, 0.9935, 1e-12);
        NEAR(r.excess[0], -0.000615, 1e-12); NEAR(r.cost[0], 0.000615, 1e-12); NEAR(r.broker[3], 0.25 * 102 * 1000 / r.equity[3], 1e-12);
        OptCfg free = plain(); free.cost = 0; free.fee = 0; free.stock_half = 0;
        NEAR(run(m.chain(), "cc: stock=1 legs=-1C:m102 dte=5", free).equity[4], 100000 + 4000 + 1050 - 2000, 1e-9);
        OptCfg w = plain(24999); w.whole = true;                                                            // 249 shares: two contracts
        CHECK(run(m.chain(), "cc: legs=-1C:m102 dte=5", w).trades[0].shares == 200);
        w.capital = 9999;
        CHECK(run(m.chain(), "cc: legs=-1C:m102 dte=5", w).trades.empty());
    }
    {   // The evening before the ex-day a call 5 in the money with 0.10 of time value is exercised: we pay 5, not 5.10. With 0.60 it is not.
        Small m({105, 105, 104.5, 104.5});
        m.col[1][2] = 0.5;
        for (int t : {0, 1, 2, 3}) m.quote(t, 3, 'C', 100, t == 1 ? 5.05 : 5.20, t == 1 ? 5.15 : 5.40);
        const OptResult r = run(m.chain(), "c: legs=-1C:m95.3 dte=3", plain(105000));
        CHECK(r.trades.size() == 2 && r.trades[0].why == 'x' && r.trades[0].to == 1);                          // and a new one is sold the same day
        NEAR(r.trades[0].pnl, 1000 * 5.20 - 6.5 - 5000 - 5, 1e-9);
        for (Row& q : m.q) if (q.day == 1) { q.bid = 5.55; q.ask = 5.65; }
        CHECK(run(m.chain(), "c: legs=-1C:m95.3 dte=3", plain(105000)).trades[0].why == 'e');
    }
    {   // Take profit at half the premium (2.00 -> 1.00 or less), stop at a loss of the whole premium, days left, a condition that ends.
        Small m({100, 100, 100, 100, 100, 100});
        const double mid[] = {2.0, 1.5, 0.9, 4.2, 1.0, 0.0};
        for (int t = 0; t < 5; ++t) m.quote(t, 5, 'P', 100, mid[t] - 0.05, mid[t] + 0.05);
        const auto first = [&](const std::string& extra) { const OptResult r = run(m.chain(), "p: legs=-1P:atm dte=7 " + extra, plain()); return std::pair(r.trades.at(0).why, r.trades.at(0).to); };
        CHECK(first("") == std::pair('e', 5)); CHECK(first("tp=50") == std::pair('t', 2)); CHECK(first("sl=100") == std::pair('l', 3)); CHECK(first("exit=5") == std::pair('d', 2));
        CHECK(run(m.chain(), "p: legs=-1P:atm dte=7 exit=3", plain()).trades[0].to == 4);                  // dates: Tue 2 .. Tue 9 January
        m.col[3] = {20, 20, 30, 20, 20, 20};                                                               // VIX: the 30 of day 2 is seen on day 3
        CHECK(first("while=vix<25") == std::pair('w', 3));
        CHECK(run(m.chain(), "p: legs=-1P:atm dte=7 if=vix>25", plain()).trades.at(0).from == 3);
        const OptResult r = run(m.chain(), "p: legs=-1P:atm dte=7 tp=50", plain());
        NEAR(r.trades[0].pnl, 1000 * (1.95 - 0.95) - 13, 1e-9);                                            // sold at the bid, bought at the ask, two fees
        NEAR(run(m.chain(), "p: legs=-1P:atm dte=7 calm=10", plain()).trades[0].shares, 500, 1e-9);        // VIX 20: half the size. No VIX before the first day: no trade until day 1
        CHECK(run(m.chain(), "p: legs=-1P:atm dte=7 calm=10", plain()).trades[0].from == 1);
    }
    {   // Delta hedge: sold put with delta about -0.5, hedge = short about 500 shares; the fund falls by 2 and pays 0.3: the short earns 1.7 a share.
        Small m({100, 98, 98});
        m.col[1][1] = 0.3;
        for (int t : {0, 1}) { m.quote(t, 2, 'P', 100, t ? 2.9 : 1.9, t ? 3.1 : 2.1); m.quote(t, 2, 'C', 100, t ? 0.9 : 1.9, t ? 1.1 : 2.1); }
        const Chain c = m.chain();
        const Smile s(c);
        const double h = 1000 * s.delta(&c.expiries(0)[0], c.find(0, m.date[2], true, 100000));
        NEAR(h, -490.0, 0.01);                                                                             // N(sd/2) - 1 with sd = 0.0501
        const OptResult a = run(c, "p: legs=-1P:atm dte=3", plain()), b = run(c, "p: legs=-1P:atm dte=3 hedge=daily", plain());
        NEAR(b.equity[0] - a.equity[0], -std::fabs(h) * 0.005, 1e-9);
        const double again = std::fabs(1000 * s.delta(&c.expiries(1)[0], c.find(1, m.date[2], true, 100000)) - h) * 0.005;
        NEAR(b.equity[1] - a.equity[1], h * (98 + 0.3 - 100) - std::fabs(h) * 0.005 - again, 1e-9);
        NEAR(b.delta[0], 0.0, 1e-12); NEAR(a.delta[0], -h * 100 / a.equity[0], 1e-12);
    }
    {   // Interest: 100,000 in bills at 3.6% for one weekday = 10 dollars; borrowed money costs 1.5 points more.
        Small m({100, 100, 100});
        m.col[2] = {0.036, 0.036, 0.036};
        OptCfg c = plain(); c.stock_half = 0;
        m.quote(0, 0, 'C', 100, 0.01, 0.02);
        NEAR(run(m.chain(), "s: stock=2", c).equity[1], 100000 - 100000 * 0.051 / 360, 1e-9);
        NEAR(run(m.chain(), "s: stock=2", c).excess[1], -(0.051 + 0.036) / 360, 1e-12);
        NEAR(run(m.chain(), "s: stock=0.000001", c).excess[1], 0.0, 1e-9);
    }
    {   // A quote is missing on day 1: Black's price with the volatility of day 0 stands in.
        Small m({100, 101, 101});
        for (int t : {0, 2}) for (char k : {'C', 'P'}) m.quote(t, 2, k, 100, 1.9, 2.1);
        m.quote(1, 2, 'P', 90, 0.01, 0.03);
        const Chain c = m.chain();
        const OptResult r = run(c, "p: legs=-1P:atm dte=3", plain());
        const double sd = implied_sd(2.0, 100, 100, 1, true) * std::sqrt(0.5);
        CHECK(r.modelled == 1);
        NEAR(r.equity[1], 100000 + 1900 - 6.5 - 1000 * black(101, 100, sd, 1, true), 1e-7);
    }
    {   // Margin: a put sold on 4 x the equity. 20% x 4 = 80% is asked for, fine; after a fall of 10% the equity is too small and we must sell.
        Small m({100, 90, 90, 90});
        for (int t = 0; t < 4; ++t) m.quote(t, 3, 'P', 100, t ? 10.9 : 1.9, t ? 11.1 : 2.1);
        OptCfg c = plain(); c.margin = OptCfg::Margin::Broker;
        const OptResult r = run(m.chain(), "p: legs=-1P:atm size=4 dte=3", c);
        NEAR(r.trades[0].shares, 4000, 1e-9);
        NEAR(r.equity[1], 100000 + 7600 - 26 - 44000, 1e-9);                                               // 63,574 left, 18 x 4,000 = 72,000 needed
        CHECK(r.calls == 1);
        const double keep = 0.95 * 63574 / 72000;
        NEAR(r.broker[2] * r.equity[2], 18 * 4000 * keep, 1e-6); NEAR(r.equity[2], 63574 - 4000 * (1 - keep) * (0.1 + 0.0065), 1e-6);
        NEAR(run(m.chain(), "p: legs=-1P:atm size=8 dte=3", c).trades[0].shares, 0.99 * 5000, 1e-6);        // more than the rules allow: cut to 100,000 / 20
        c.margin = OptCfg::Margin::None;
        CHECK(run(m.chain(), "p: legs=-1P:atm size=4 dte=3", c).calls == 0);
        const OptResult gone = run(m.chain(), "p: legs=-1P:atm size=12 dte=3", c);
        CHECK(gone.ruined && gone.equity[1] < 0 && gone.excess[2] == 0.0);
    }
    {   // After a forced sale the gain and loss limits look at what is left: a put sold at 2.00 costs 5.80, a loss of 190%, and there is no stop at 200%.
        Small m({100, 95, 95, 95, 94, 94});
        const double mid[] = {2.0, 5.8, 5.8, 5.8, 7.0, 7.0};
        for (int t = 0; t < 6; ++t) m.quote(t, 5, 'P', 100, mid[t], mid[t]);
        OptCfg c = plain(); c.margin = OptCfg::Margin::Broker; c.fee = 0;
        const OptResult r = run(m.chain(), "p: legs=-1P:atm size=4.9 dte=7 sl=200", c);
        CHECK(r.calls == 1 && r.trades[0].why == 'l' && r.trades[0].to == 4);                              // 7.00: a loss of 250%
        const double keep = 0.95 * (100000 - 4900 * 3.8) / (4900 * 0.2 * 95);
        NEAR(r.trades[0].pnl, -4900 * (1 - keep) * 3.8 - 4900 * keep * 5, 1e-6);                           // the result of the trade still holds both parts
    }
    {   // Expiry on a holiday (day 1 is a Thursday, the next row a Monday): these options trade for the last time today, nobody opens them any more.
        Small m({100, 100, 90, 90});
        m.date = {20180328, 20180329, 20180402, 20180403};
        for (int t : {0, 1}) m.q.push_back({t, 20180330, 100000, true, 2.0, 2.0, 10, 10});
        const OptResult r = run(m.chain(), "p: legs=-1P:atm dte=1", plain());
        CHECK(r.trades.size() == 1 && r.trades[0].from == 0 && r.trades[0].to == 1);
        NEAR(r.equity[3], 100000 + 2000 - 6.5, 1e-9);
    }
    {   // `monthly` means the third Friday. A Thursday is the month's expiry only when nothing ends on that Friday (a holiday).
        for (const bool holiday : {false, true}) {
            Small m(Vec(24, 100.0), 20180220);
            for (int e : {20180315, 20180316}) if (!holiday || e == 20180315) m.q.push_back({0, e, 100000, true, e == 20180315 ? 1.0 : 2.0, e == 20180315 ? 1.0 : 2.0, 10, 10});
            const OptResult r = run(m.chain(), "p: legs=-1P:atm dte=23 monthly", plain());                 // the Thursday is 23 days away
            CHECK(r.trades.size() == 1); NEAR(r.trades.at(0).premium, (holiday ? 1.0 : 2.0) - 0.0065, 1e-12);
        }
    }
    {   // A forced sale in whole contracts: 500 x (one put bought, two sold) becomes 300 x the same, not 300 bought and 700 sold.
        Small m({100, 90, 90, 90});
        for (int t = 0; t < 4; ++t) { m.quote(t, 3, 'P', 100, t ? 9.9 : 1.9, t ? 10.1 : 2.1); m.quote(t, 3, 'P', 95, t ? 5.4 : 0.6, t ? 5.6 : 0.8); }
        OptCfg c = plain(10000); c.margin = OptCfg::Margin::Broker; c.whole = true;
        const OptResult r = run(m.chain(), "p: legs=+1P:atm,-2P:-5 size=5 dte=3", c);
        CHECK(r.calls == 1 && r.trades[0].shares == 500);
        NEAR(r.broker[2] * r.equity[2], 300 * (10 - 5.5 + 18), 1e-6);
    }
    {   // A call on a day without quotes waits for the next day with quotes: one forced sale, not two.
        Small m({100, 90, 90, 90, 90});
        for (int t : {0, 1, 3, 4}) m.quote(t, 4, 'P', 100, t ? 10.9 : 1.9, t ? 11.1 : 2.1);
        OptCfg c = plain(); c.margin = OptCfg::Margin::Broker;
        const OptResult r = run(m.chain(), "p: legs=-1P:atm size=4 dte=4", c);
        CHECK(r.calls == 1 && r.broker[2] > 1 && r.broker[3] < 1);
    }
    {   // The fund on a loan: 50% of its value must be there to buy it, so three times the equity becomes (0.99 of) two times.
        const Chain c = Small({100, 100}).chain();
        OptCfg k = plain(); k.margin = OptCfg::Margin::Broker;
        NEAR(run(c, "p: stock=3", k).delta[0], 1.98, 1e-3); NEAR(run(c, "p: stock=1.5", k).delta[0], 1.5, 1e-3); NEAR(run(c, "p: stock=3", plain()).delta[0], 3.0, 1e-3);
    }
    {   // Exactly as much as the rules allow is allowed: twice the money. The last digit of a product must not cut it to 1.98 times.
        for (int cents = 1000; cents < 1200; ++cents) { at = std::to_string(cents); OptCfg k = plain(); k.margin = OptCfg::Margin::Broker; NEAR(run(Small({cents / 100.0, 10}).chain(), "p: stock=2", k).delta[0], 2.0, 3e-3); }
        at = "";
    }
    {   // A sold put with a daily hedge: the shares sold short need margin as well, so they count when the size is set. No call the next day.
        Small m({100, 100, 100, 100, 100});
        for (int t = 0; t < 5; ++t) m.quote(t, 4, 'P', 100, 1.9, 2.1);
        OptCfg c = plain(); c.margin = OptCfg::Margin::Broker;
        const OptResult r = run(m.chain(), "p: legs=-1P:atm size=5 dte=5 hedge=daily", c);
        CHECK(r.calls == 0 && r.broker[0] < 1 && r.trades[0].shares > 2000 && r.trades[0].shares < 2300);           // 20 + half of 0.49 x 100 a share
    }
    {   // Whole contracts in every leg: with half a call the smallest structure is on 200 shares, not 150 shares of puts and 50 of calls.
        Small m({100, 90, 90, 90});
        for (int t = 0; t < 4; ++t) { m.quote(t, 3, 'P', 100, t ? 9.9 : 1.9, t ? 10.1 : 2.1); m.quote(t, 3, 'C', 100, t ? 0.0 : 1.9, t ? 0.1 : 2.1); }
        OptCfg c = plain(17000); c.whole = true;
        CHECK(run(m.chain(), "p: legs=-1P:atm,-0.5C:atm size=2 dte=3", c).trades.at(0).shares == 200);     // 340 asked for
        CHECK(run(m.chain(), "p: legs=-1P:atm,-0.5C:atm dte=3", c).trades.empty());                        // 170: too few
        CHECK(run(m.chain(), "p: legs=-1P:atm,-1.25C:atm size=5 dte=3", c).trades.at(0).shares == 800);
        c.capital = 14000; c.margin = OptCfg::Margin::Broker;
        const OptResult r = run(m.chain(), "p: legs=-1P:atm,-0.5C:atm size=4.5 dte=3", c);                  // 600; the next day 9,600 is left and 18 x 600 asked for: 507 may stay
        CHECK(r.calls == 1 && r.trades.at(0).shares == 600); NEAR(r.broker[2] * r.equity[2], 400 * 18, 1e-6);
        THROWS(run(m.chain(), "p: legs=-1P:atm,-0.12345C:atm dte=3", c));
    }
    {   // A put bought and a call sold at the same price: a share of a premium of nothing is no limit, neither for the gain nor for the loss.
        Small m({100, 100, 100, 100});
        for (int t = 0; t < 4; ++t) for (char k : {'P', 'C'}) m.quote(t, 3, k, 100, 2.0, 2.0);
        for (const char* limit : {"tp=50", "sl=50"}) for (const double fee : {0.0, 0.65}) {
            OptCfg c = plain(); c.fee = fee;
            const OptResult r = run(m.chain(), std::string("p: legs=+1P:atm,-1C:atm dte=3 ") + limit, c);
            CHECK(r.trades.size() == 1 && r.trades[0].why == 'e' && r.trades[0].to == 3);
        }
    }
    {   // A gain or loss of exactly the limit is one, whatever the last digit of the sum says.
        for (int cents = 2; cents < 200; cents += 2) for (const bool gain : {false, true}) {
            at = std::to_string(cents);
            Small m({100, 100, 100});
            const double p = cents / 100.0;
            for (int t = 0; t < 3; ++t) { const double x = t != 1 ? p : gain ? p / 2 : 1.5 * p; m.quote(t, 2, 'P', 100, x, x); }
            OptCfg c = plain(); c.fee = 0;
            CHECK(run(m.chain(), gain ? "p: legs=-1P:atm dte=3 tp=50" : "p: legs=-1P:atm dte=3 sl=50", c).trades.at(0).to == 1);
        }
        at = "";
    }
    {   // The nearest expiry has no strike near the price (late 2008): the next one that fits the term is taken, by all legs of that term.
        Small m(Vec(30, 100.0));
        for (int K : {80, 85}) m.quote(0, 20, 'P', K, 1.0, 1.0);
        m.quote(0, 23, 'P', 100, 3.0, 3.0);                                                                // a put, but no call
        for (char k : {'P', 'C'}) m.quote(0, 16, k, 100, 2.0, 2.0);
        m.quote(0, 27, 'C', 100, 4.0, 4.0);
        const Chain c = m.chain();
        const auto premium = [&](const std::string& spec) { OptCfg k = plain(); k.fee = 0; const OptResult r = run(c, spec, k); return r.trades.empty() ? kNaN : r.trades[0].premium; };
        NEAR(premium("p: legs=-1P:atm dte=28"), 3.0, 1e-12);
        NEAR(premium("p: legs=-1P:atm,-1C:atm dte=28"), 4.0, 1e-12); NEAR(premium("p: legs=-1P:atm,-1C:= dte=30"), 4.0, 1e-12);
        CHECK(std::isnan(premium("p: legs=-1P:atm,+1C:atm@21 dte=22")));                                   // two terms, one expiry: still no trade
        NEAR(premium("p: legs=-1P:m82 dte=28"), 1.0, 1e-12);
    }
    {   // A calendar in the money. The sold call ends on the eve of the ex-day; the later one has 0.30 of time value left, less than the dividend. It is worth 5 to exercise and 5.25 to sell.
        for (const double bid : {5.25, 4.90}) {
            Small m({105, 105, 104.5, 104.5, 104.5, 104.5, 104.5, 104.5, 104.5, 104.5});
            m.col[1][2] = 0.5;
            for (int t : {0, 1}) { m.quote(t, 1, 'C', 100, 5.0, 5.0); m.quote(t, 9, 'C', 100, bid, 10.6 - bid); }
            OptCfg c = plain(105000); c.fee = 0; c.stock_half = 0;
            const OptResult r = run(m.chain(), "c: legs=-1C:m95.3@1,+1C:=@11 dte=1", c);
            CHECK(r.trades.size() == 1 && r.trades[0].to == 1 && r.trades[0].why == 'e');
            NEAR(r.trades.at(0).pnl, 1000 * (5.0 - (10.6 - bid) - 5.0 + std::max(5.0, bid)), 1e-9);
        }
    }
    {   // Why a deal ended. Day 1: the call is exercised early, the put has no quote and waits. It goes on day 2 as the rest of that deal, not for a loss limit.
        Small m({105, 105, 104.5, 104.5});
        m.col[1][2] = 0.5;
        for (int t : {0, 2}) m.quote(t, 3, 'P', 100, 0.1, 0.1);
        for (int t : {0, 1, 2}) m.quote(t, 3, 'C', 100, t ? 5.0 : 6.0, t ? 5.1 : 6.1);
        const OptResult r = run(m.chain(), "c: legs=-1C:m95.3,-1P:= dte=3 tp=1", plain());
        CHECK(r.trades.at(0).to == 2 && r.trades[0].why == 'x');
    }
    {   // A special dividend of 1 and all strikes lowered by 1: nobody exercises before it, and who sold the call at 95 owes the one at 94 afterwards.
        Small m({100, 100, 99, 98, 99});
        m.col[1][2] = 1;
        m.col.push_back({0, 0, 1, 0, 0});
        for (int t : {0, 1, 2, 3, 4}) m.quote(t, 4, 'C', t < 2 ? 95 : 94, t == 3 ? 4 : 5, t == 3 ? 4 : 5);
        std::vector<std::string> names = kCols;
        names.push_back("strike_cut");
        const Chain c = Chain::make("TEST", m.date, names, m.col, m.q);
        OptCfg free = plain(); free.fee = 0; free.stock_half = 0;
        const OptResult r = run(c, "c: legs=-1C:m95 dte=6", free);
        CHECK(r.trades.size() == 1 && r.trades[0].to == 4 && r.trades[0].why == 'e' && r.modelled == 0);
        NEAR(r.trades.at(0).pnl, 0, 1e-9); NEAR(r.equity[2], 100000, 1e-9); NEAR(r.equity[3], 101000, 1e-9);
        const Chain junk = c.scrambled_after(1, 3);
        CHECK(junk.col("strike_cut") == c.col("strike_cut"));                                              // the exchange has announced it
        m.col.back()[2] = -1;
        THROWS(Chain::make("TEST", m.date, names, m.col, m.q));
    }
    {   // A quote that says nothing is not chosen, though its middle price has the wanted delta (put at 95.5), nor one that is too good to be true (put at 96.5).
        Small m({100, 100, 100});
        struct Q { double K, bid, ask; };
        for (const Q& q : {Q{94, 1.5, 1.6}, Q{95, 1.7, 1.8}, Q{95.5, 0.1, 4.2}, Q{96, 1.9, 2.0}, Q{96.5, 0.4, 1.4}, Q{97, 2.2, 2.3}}) m.quote(0, 2, 'P', q.K, q.bid, q.ask);
        for (const Q& q : {Q{103, 2.2, 2.3}, Q{103.5, 0.1, 4.2}, Q{104, 1.9, 2.0}, Q{104.5, 2.6, 5.0}, Q{105, 1.7, 1.8}}) m.quote(0, 2, 'C', q.K, q.bid, q.ask);
        const Chain c = m.chain();
        const auto poor = [&](bool put, double K, bool sell) { return c.poor(c.find(0, m.date[2], put, static_cast<int>(std::lround(K * 1000))), sell); };
        for (const bool sell : {true, false}) {
            CHECK(poor(true, 95.5, sell) && poor(true, 96.5, sell) && poor(false, 103.5, sell) && poor(false, 104.5, sell));
            for (const double K : {94.0, 95.0, 96.0, 97.0}) { at = std::to_string(K); CHECK(!poor(true, K, sell)); }
            for (const double K : {103.0, 104.0, 105.0}) { at = std::to_string(K); CHECK(!poor(false, K, sell)); }
        }
        at = "";
        const auto premium = [&](const std::string& legs) { OptCfg k = plain(); k.fee = 0; const OptResult r = run(c, "p: dte=3 legs=" + legs, k); return r.trades.at(0).premium; };
        NEAR(premium("-1P:m95.4"), 1.7, 1e-9); NEAR(premium("+1P:m96.4"), -2.0, 1e-9); NEAR(premium("-1C:m103.6"), 1.9, 1e-9); NEAR(premium("+1C:m104.4"), -2.0, 1e-9);
    }
    {   // SPY, 28 January 2008, calls until 15 February: the quotes at 134, 133 and 131 were too low by a dollar and more, though as narrow as the others. Trading tells which ones to believe.
        Small m({135.24, 135.24, 135.24});
        struct Q { double K, bid, ask; int volume; };
        for (const Q& q : {Q{130, 7.1, 7.2, 2452}, Q{131, 3.18, 3.23, 1082}, Q{132, 5.6, 5.7, 3303}, Q{133, 2.45, 2.5, 4482}, Q{134, 2.13, 2.15, 8810}, Q{135, 3.65, 3.75, 32775}, Q{136, 3.05, 3.15, 24681}, Q{137, 2.54, 2.59, 35460}}) {
            m.quote(0, 2, 'C', q.K, q.bid, q.ask);
            m.q.back().volume = q.volume;
        }
        const Chain c = m.chain();
        for (const bool sell : {true, false}) for (int K = 130; K <= 137; ++K) { at = std::to_string(K); CHECK(c.poor(c.find(0, m.date[2], false, K * 1000), sell) == (K == 131 || K == 133 || K == 134)); }
        at = "";
    }
    {   // "=" is the same strike, not the next one: the nearer of two later expiries has no call at 100.5, so the calendar takes the other one.
        Small m(Vec(30, 100.5));
        m.quote(0, 5, 'C', 100.5, 1, 1);
        for (const double K : {100.0, 101.0}) m.quote(0, 20, 'C', K, 2, 2);
        const std::string calendar = "c: legs=-1C:atm@7,+1C:=@28 dte=7";
        CHECK(run(m.chain(), calendar, plain()).trades.empty());
        m.quote(0, 25, 'C', 100.5, 3, 3);
        OptCfg k = plain(); k.fee = 0;
        NEAR(run(m.chain(), calendar, k).trades.at(0).premium, -2, 1e-12);
    }
    {   // Choice of the legs: 5% further out, the same strike for a later month, the call that pays for the put, the size table.
        Small m(Vec(30, 100.0));
        for (int e : {10, 29}) for (int K = 85; K <= 115; ++K) {
            const double y = 0.01 * std::sqrt(e), p = black(100, K, y * std::sqrt(1.5), 1, true), q = black(100, K, y * std::sqrt(1.5), 1, false);
            m.quote(0, e, 'P', K, std::max(0.0, p - 0.01), p + 0.01); m.quote(0, e, 'C', K, std::max(0.0, q - 0.01), q + 0.01);
        }
        const Chain c = m.chain();
        const Smile s(c);
        const auto legs = [&](const std::string& spec) {                                                   // read back from the premium
            const OptResult r = run(c, spec, plain());
            return r.trades.empty() ? kNaN : r.trades[0].premium;
        };
        const auto px = [&](int e, char k, int K) { return c.mid(c.find(0, m.date[static_cast<size_t>(e)], k == 'P', K * 1000)); };
        const double each = 0.01 + 0.0065;
        NEAR(legs("a: legs=-1P:m98,+1P:-5 dte=14"), px(10, 'P', 98) - px(10, 'P', 93) - 2 * each, 1e-12);
        NEAR(legs("a: legs=-1C:atm,+1C:=@40 dte=14"), px(10, 'C', 100) - px(29, 'C', 100) - 2 * each, 1e-12);
        NEAR(legs("a: legs=+1P:m97,-1C:free dte=14"), px(10, 'C', 103) - px(10, 'P', 97) - 2 * each, 1e-12);       // no smile: the call as far out costs about the same
        CHECK(std::isnan(legs("a: legs=-1P:m70 dte=14")) && std::isnan(legs("a: legs=-1P:atm dte=120")));   // no such strike, no such expiry
        Mat gear(30, 1, 0.5);
        const std::vector<Spec> one = read_specs("a: legs=-1P:m98 dte=14");
        NEAR(run_options(s, one, plain(), 0, 30, &gear).trades[0].shares, 500, 1e-9);
        gear = Mat(30, 1, 0.0);
        CHECK(run_options(s, one, plain(), 0, 30, &gear).trades.empty());
        THROWS(run_options(s, one, plain(), 5, 5)); THROWS(run_options(s, one, plain(), 0, 31));
    }
}

void option_laws() {
    const Chain c = made_up(420, 3);
    const Smile s(c);
    // The volatility read from the quotes is the one the prices were made with (0.01 + 1% wide quotes, rounded to cents).
    double worst = 0;
    for (int t = 0; t < c.T; t += 7) for (const Expiry& e : c.expiries(t)) {
        if (s.at(&e).years < 0.05) continue;
        const double S = c.col("close")[static_cast<size_t>(t)], v = c.col("vix")[static_cast<size_t>(t)] / 100 * (1 - 1.2 * std::log(s.at(&e).F / S));
        worst = std::max(worst, std::fabs(s.at(&e).atm / std::sqrt(s.at(&e).years) - v));
    }
    CHECK(worst < 0.004);
    {   // An expiry with far strikes only says nothing about the volatility at the money: the next one is asked.
        for (const double K : {98.0, 97.0}) {
            Small m({100, 100});
            for (const Row& r : {Row{1, 20180216, static_cast<int>(1000 * K), true, 2.0, 2.1, 10, 10}, Row{1, 20180316, 99000, true, 4.0, 4.1, 10, 10}, Row{1, 20180316, 101000, false, 4.0, 4.1, 10, 10}}) m.q.push_back(r);
            const Chain far = m.chain();
            const Smile y(far);
            CHECK(has(y.at(&far.expiries(1)[0]).atm) == (K == 98.0) && has(y.at(&far.expiries(1)[1]).atm));
            CHECK(has(y.atm_vol(1, 45)) && (std::fabs(y.atm_vol(1, 45) - y.atm_vol(1, 90)) > 1e-6) == (K == 98.0));
        }
    }
    {   // The middle of two numbers that fit is right even when their sum does not fit into an int.
        Small m({100, 100});
        m.quote(0, 1, 'C', 100, 150000, 200000);
        CHECK(m.chain().mid(0) == 175000.0);
    }
    {   // The largest strike that fits into the file is a strike like the others.
        Small m({100, 100});
        m.q.push_back(Row{0, 20180216, 2147483647, false, 1.0, 1.1, 10, 10});                              // no put: this list of strikes is finished
        m.q.push_back(Row{0, 20180316, 100000, true, 4.0, 4.1, 10, 10});
        const Chain far = m.chain();
        const Smile y(far);
        const double sd = y.sd(far.expiry(0, 20180316), 1);
        CHECK(has(y.sd(far.expiry(0, 20180216), 0)));
        CHECK(y.sd(far.expiry(0, 20180316), 1) == sd && has(sd));
    }
    {   // A far put without a bid: the wide quote of the call at its strike must not make it worth more than the 3 cents that are asked for it.
        Small m({100, 100});
        for (const Row& r : {Row{0, 20180216, 50000, false, 49.6, 50.6, 10, 10}, Row{0, 20180216, 50000, true, 0.0, 0.03, 10, 10}, Row{0, 20180216, 150000, false, 0.0, 0.03, 10, 10}, Row{0, 20180216, 150000, true, 49.6, 50.6, 10, 10},
                             Row{0, 20180216, 100000, false, 2.8, 2.9, 10, 10}, Row{0, 20180216, 100000, true, 2.8, 2.9, 10, 10}, Row{0, 20180216, 60000, false, 40.0, 40.02, 10, 10}, Row{0, 20180216, 60000, true, 0.0, 5.0, 10, 10}}) m.q.push_back(r);
        const Chain far = m.chain();
        const Smile y(far);
        const Expiry* e = far.expiry(0, 20180216);
        const auto sd = [&](bool put, int K) { return y.sd(e, far.find(0, 20180216, put, K)); };
        NEAR(black(y.at(e).F, 50, sd(true, 50000), y.at(e).D, true), 0.03, 1e-9); NEAR(black(y.at(e).F, 150, sd(false, 150000), y.at(e).D, false), 0.03, 1e-9);
        CHECK(sd(true, 50000) == sd(false, 50000));
        NEAR(black(y.at(e).F, 60, sd(true, 60000), y.at(e).D, true), 0.01, 1e-9);                          // a call that says less than the ask is believed
    }
    {   // At the money: a put near the price, and nothing but a far call with a senseless quote on the other side. The put decides.
        const auto atm = [](double bid, double ask) {
            Small m({100, 100});
            m.q.push_back(Row{0, 20180216, 99500, true, 2.0, 2.1, 10, 10}); m.q.push_back(Row{0, 20180216, 140000, false, bid, ask, 10, 10});
            const Chain far = m.chain();
            return Smile(far).at(&far.expiries(0)[0]).atm;
        };
        const double alone = implied_sd(2.05, 100, 99.5, 1, true);
        NEAR(atm(0.01, 5.0), alone, 1e-12); CHECK(std::fabs(atm(0.04, 0.05) - alone) > 1e-5);              // a quote that says something still counts
    }
    {   // put25: the expiry nearest to 30 days has no usable quotes, the next one has. Its answer counts, not that of the day before.
        Small m({100, 100});
        const auto fill = [&m](int day, int expiry, double put, double call) {
            const double y = std::sqrt((last_trading_day(expiry) - serial(m.date[static_cast<size_t>(day)])) / 365.0);
            for (int K = 80; K <= 120; ++K) for (const bool p : {false, true}) { const double v = black(100, K, (K < 100 ? put : call) * y, 1, p); if (v > 0.02) m.q.push_back(Row{day, expiry, 1000 * K, p, v - 0.01, v + 0.01, 10, 10}); }
        };
        fill(0, 20180202, 0.30, 0.20); fill(1, 20180216, 0.24, 0.20);
        m.q.push_back(Row{1, 20180202, 100000, true, 0.0, 0.1, 10, 10});
        const Chain two = m.chain();
        const Vec v = signal(Smile(two), "put25");
        CHECK(v[0] > 8.0 && v[0] < 12.0 && v[1] > 3.0 && v[1] < 5.0);
    }
    {   // The junk future is junk in everything: which strikes and expiries are quoted, and how many. The past and the calendar stay.
        const Chain junk = c.scrambled_after(100, 9);
        CHECK(junk.date == c.date && junk.quotes() < c.quotes() * 3 / 4);
        const auto first = [](const Chain& x, int t) { const auto e = x.expiries(t); return e.empty() ? std::pair(0, 0) : std::pair(e[0].ymd, x.strike(e[0].call)); };
        int expiry = 0, strike = 0;
        for (int t = 0; t < c.T; ++t) {
            if (t <= 100) { CHECK(first(junk, t) == first(c, t) && junk.expiries(t).size() == c.expiries(t).size()); continue; }
            expiry += first(junk, t).first != first(c, t).first; strike += first(junk, t).second != first(c, t).second;
        }
        CHECK(expiry > 200 && strike > 200);
    }
    OptCfg cfg;
    const std::vector<std::string> list = {
        "a: legs=-1P:d30 dte=30", "b: legs=-1P:d20,-1C:d20 dte=45 exit=21", "c: legs=-1P:d20,+1P:-5,-1C:d20,+1C:+5 dte=45 exit=10 tp=50 sl=200", "d: legs=-1C:atm@20,+1C:=@50",
        "e: legs=+1P:m95,-1C:free dte=40 exit=5 ladder=3", "f: stock=1 legs=-1C:d30 dte=30 if=vix>15", "g: legs=-1P:atm,-1C:atm dte=30 hedge=daily", "h: legs=-1P:atm,-1C:atm dte=30 hedge=0.1 calm=18 while=vix<25"};
    for (const std::string& spec : list) {
        at = spec;
        const OptResult r = run_options(s, read_specs(spec), cfg, 0, c.T);
        CHECK(r.trades.size() >= 5 && !r.ruined);
        for (int t = 0; t < c.T; ++t) if (!has(r.excess[static_cast<size_t>(t)]) || r.cost[static_cast<size_t>(t)] < 0) { CHECK(false); break; }
        OptCfg dear = cfg; dear.cost = 2;                                                                  // with a gain or loss limit the deals themselves change
        if (spec.find("tp=") == std::string::npos) CHECK(run_options(s, read_specs(spec), dear, 0, c.T).equity.back() < r.equity.back());
        // Nothing before a cut depends on what comes after it.
        for (int cut : {100, 250}) {
            const Chain junk = c.scrambled_after(cut, 9);
            const OptResult q = run_options(Smile(junk), read_specs(spec), cfg, 0, cut + 1);
            CHECK(same_bits(q.equity, r.equity, cut + 1)); CHECK(same_bits(q.excess, r.excess, cut + 1)); CHECK(same_bits(q.broker, r.broker, cut + 1)); CHECK(same_bits(q.scan, r.scan, cut + 1));
        }
    }
    at = "accounting";
    {   // Without interest, fund and hedge the account moves by exactly what the trades say.
        const Chain z = made_up(300, 8, {.rate = 0.0});
        const Smile y(z);
        for (const char* spec : {"a: legs=-1P:d30 dte=30 ladder=2", "b: legs=-1P:d20,+1P:-5,-1C:d20,+1C:+5 dte=45 exit=10 tp=50", "c: legs=-1C:atm@20,+1C:=@50"}) {
            const OptResult r = run_options(y, read_specs(spec), cfg, 0, z.T);
            double sum = 0;
            for (const Trade& t : r.trades) sum += t.pnl;
            NEAR(r.equity.back() - cfg.capital, sum, 1e-6);
        }
        // Bought and sold in one account: every price cancels, costs remain.
        const OptResult r = run_options(y, read_specs("x: legs=-1P:d30 dte=30; y: legs=+1P:d30 dte=30"), cfg, 0, z.T);
        double cost = 0, before = cfg.capital;
        for (int t = 0; t < z.T; ++t) { cost += r.cost[static_cast<size_t>(t)] * before; before = r.equity[static_cast<size_t>(t)]; }
        NEAR(cfg.capital - r.equity.back(), cost, 0.02 * cost);                                            // (the two sizes differ a little: the second trade is sized the same day)
    }
    at = "";
    CHECK(signal(s, "wd")[0] == 3 && signal(s, "ret5")[5] == signal(s, "ret5")[5] && std::isnan(signal(s, "trend")[198]) && has(signal(s, "trend")[199]));
    THROWS(signal(s, "nonsense"));
    Smile own(c);                                                                  // a signal made elsewhere: its name works, and it goes before a built-in one
    own.extra["mine"] = Vec(static_cast<std::size_t>(c.T), 5.0);
    own.extra["wd"] = Vec(static_cast<std::size_t>(c.T), 7.0);
    CHECK(signal(own, "mine")[3] == 5.0 && signal(own, "wd")[0] == 7.0 && signal(own, "ret5")[5] == signal(s, "ret5")[5]);
}

}  // namespace cme::test
