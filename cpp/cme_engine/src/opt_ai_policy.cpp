// opt_ai_policy.cpp -- "policy": learns by playing. It has eleven knobs and turns them until the past, played again, would have gone best.
//
// THE POLICY is written so that a person could follow it. Four heaps of structures (kMenu): hold the fund; sell volatility with the direction
//   hedged away; sell it without a hedge; buy insurance. Each has a size for an ordinary day. A tone for the day is added to both heaps of
//   sellers and taken from the buyers: it answers to how much more options cost than the fund moved lately, to a near term that is dearer than
//   usual, to a fall, and to the level of volatility. Less than nothing is nothing, so between selling and buying there is a zone without deals.
//   The fund's own size leans on its trend and on the level of volatility. The last knob is a cap on all sizes together.
// PLAYING THE PAST AGAIN. Every quarter all finished deals are played with a trial setting. Its score = result - half the squared risk (the
//   league's own rule for sizes) - the worst 63 days once more - a pull towards the setting in kKnob, written down before the first deal. The
//   first part grows with the years seen, the pull does not. All funds of a day are one account: three equal bets are one bet, not three witnesses.
//   A crash is always in the past: if the worst days were milder than kCrash, that is what counts. Without any deal yet it leaves a third of the
//   start for the fund, a bit more than half for the hedged sellers and nothing for the others.
// THE SEARCH turns one knob after the other, up or down, and halves the steps when nothing helps; it starts afresh every quarter and needs no
//   random numbers. It finds a good hill, not always the highest: harder searches (5 or 6 starts, over 5,000 trials) on 56 made-up pasts were more than
//   0.01 better in 13 of them, by about 0.03 at most in all but one. That one was 0.22 better with the buyers off instead of on: where buying is worth next to
//   nothing there are two hills of about the same height, and a quarter can change from one to the other.
// THE STAND-IN. The replay does not run the account, it adds up the finished deals. In five made-up histories of 17 years the quarters of the two went
//   together with a correlation of 0.97 to 0.98, equally wild; the account earned between 0.2% a year less and 0.3% more.
// NUMBERS. Fund: a third of its risk a year (Dimson, Marsh, Staunton 2003). Sellers: 0.5 together, half of what is published (Israelov, Nielsen 2015);
//   buyers lose as much (Coval, Shumway 2001). Answers per step of an input: 0.2 more when options are dear (Goyal, Saretto 2009), 0.2 less when the near
//   term is (Johnson 2017); 0.1: volatility stays dear long after it rose (Lochstoer, Muir 2022), funds above their average go on rising (Faber 2007), high
//   volatility pays holders no more (Moreira, Muir 2017). The room is that of "memory" for the sizes: as if 4 years had been seen; 8 for the fund, 6 for
//   the answers, 25 for those of the fund. kCrash: measured in four made-up falls of 30% in two weeks;
//   the averages of six others were -1.6, -0.4, -3.1 and 1.6, but after very calm years the open sellers lost 8.6.
// TRIED in made-up worlds. Without kCrash the Sharpe ratio was lower in all of eight worlds, and one of five crashes cost 31% instead of 17%. Staying at
//   kKnob for ever was worse in seven of the eight: where options are 8% too cheap it fell by 53% and 36% instead of 13% and 20%.
//   No gain in earlier runs, before kCrash was there: random starts, a cap of 2, answers of 0.3, a past that fades to a third in 8 years, the worst days
//   counted three times. Twice the room was better where options are 30% too dear or cheap, no better where they are 8% too dear.
// FRESH WORLDS, average Sharpe ratio of this trader, "memory" and "pricer". Lifelike, 17 years, five or six each: options 8% too dear 0.38, 0.55, 0.57;
//   8% too cheap 0.14, 0.45, 0.46; the premium comes and goes 1.12, 0.45, 1.07. Three years, eight each: 30% too dear 5.2, 5.7, 5.8; 30% too cheap
//   3.6, 4.9, 4.9; dear for half a year, then cheap 3.3, -2.3, 4.0; fair -0.1, -0.8, -0.8, with sizes of 2% to 9% of those where there is something to win.
// WEAK. A heap is split evenly, so where the premium never changes the others do better: they pick the best structure. A crash is not seen coming, and in
//   its second week it mostly sells more than before, for options look dear. Options 20% too dear for years, then a fall of 30% in two weeks with volatility
//   tripled: at 10% planned volatility that month cost 21%, 17%, 17%, nothing and 24% (memory 8% to 30%, pricer 6% to 28%). Never seen on real prices.
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "opt_league.hpp"

namespace cme::opt {
namespace {

enum Heap : std::size_t { kHold, kHedged, kOpen, kBuy, kHeaps };
struct Member { const char* name; Heap heap; };                       // a heap is split evenly among its structures
constexpr Member kMenu[] = {
    {"long_fund", kHold},
    {"sell_put_h", kHedged}, {"sell_call_h", kHedged}, {"straddle_h", kHedged}, {"straddle_week_h", kHedged},
    {"sell_put", kOpen}, {"sell_put_far", kOpen}, {"sell_put_week", kOpen}, {"strangle", kOpen},
    {"buy_put", kBuy}, {"buy_straddle_h", kBuy}};

// What the policy looks at, about -2 .. +2 each; a missing number counts as 0, an ordinary day.
enum See : std::size_t { kPremium, kStress, kFall, kLevel, kTrend, kSees };

// The knobs: where each starts, and how far it may stray at the price of half a point (1 / room squared = the years that speak for the start).
enum Name : std::size_t { kSizeHold, kSizeHedged, kSizeOpen, kSizeBuy, kOnPremium, kOnStress, kOnFall, kOnLevel, kHoldTrend, kHoldLevel, kCap, kKnobs };
struct Knob { double start, room; };
constexpr std::array<Knob, kKnobs> kKnob = {{{0.35, 0.35}, {0.3, 0.5}, {0.2, 0.5}, {-0.5, 0.5},
                                             {0.2, 0.4}, {-0.2, 0.4}, {0.0, 0.4}, {0.1, 0.4}, {0.1, 0.2}, {-0.1, 0.2}, {1.5, 0.5}}};
constexpr double kMostRisk = 2.0;                                     // the cap may not go above this: the most the league allows for one structure
constexpr int kStretch = 63;                                          // days of the worst stretch
constexpr std::array<double, kHeaps> kCrash = {-2.0, -0.5, -3.5, 1.5}; // a fall of 30% in two weeks: what one unit of each heap makes, in tenths of the account
constexpr double kSee = 2.0;                                          // no input counts for more than two steps

using Setting = std::array<double, kKnobs>;
using Heaps = std::array<double, kHeaps>;

std::size_t u(int t) { return static_cast<std::size_t>(t); }

struct Row {                                                          // one fund on one day
    int t = 0;
    std::size_t fund = 0;
    double share = 0;                                                 // of the account: 1 / funds that exist on this day
    std::array<double, kSees> see{};
    Heaps unit{}, gain{}, risk{};                                     // one unit of each heap: shares behind it; yearly result and risk, once over
};

// The policy itself: what it holds of each heap on such a day.
Heaps act(const Setting& r, const Row& a) {
    const auto& s = a.see;
    const double tone = r[kOnPremium] * s[kPremium] + r[kOnStress] * s[kStress] + r[kOnFall] * s[kFall] + r[kOnLevel] * s[kLevel];
    Heaps w = {r[kSizeHold] + r[kHoldTrend] * s[kTrend] + r[kHoldLevel] * s[kLevel], r[kSizeHedged] + tone, r[kSizeOpen] + tone, r[kSizeBuy] - tone};
    double all = 0, held = 0;
    for (double& x : w) all += x = std::max(x, 0.0);
    const double cap = all > r[kCap] ? r[kCap] / all : 1.0;
    for (std::size_t j = 0; j < kHeaps; ++j) held += (w[j] *= cap) * a.unit[j];
    if (held > kMostHeld) for (double& x : w) x *= kMostHeld / held;  // the league would cut it anyway; so the replay must know it
    return w;
}

// The score of a setting. `path` is room to work in: the result of each day's decisions, in units of risk.
double score(const Setting& r, const std::vector<Row>& past, Vec& path) {
    std::fill(path.begin(), path.end(), 0.0);
    double total = 0;
    for (std::size_t i = 0; i < past.size();) {
        const int t = past[i].t;
        double gain = 0, risk = 0;
        for (; i < past.size() && past[i].t == t; ++i) {
            const Heaps w = act(r, past[i]);
            for (std::size_t j = 0; j < kHeaps; ++j) { gain += w[j] * past[i].gain[j]; risk += w[j] * past[i].risk[j]; }
        }
        total += (gain - 0.5 * risk * risk) / kDaysPerYear;
        path[u(t)] = gain / kDaysPerYear;
    }
    const Heaps usual = act(r, Row{});                                // calm years are no proof of safety: at least one crash is always counted
    double worst = 0, sum = 0;
    for (std::size_t j = 0; j < kHeaps; ++j) worst += usual[j] * kCrash[j];
    worst = std::min(worst, 0.0);
    for (std::size_t t = 0; t < path.size(); ++t) {
        sum += path[t];
        if (t >= kStretch) sum -= path[t - kStretch];
        worst = std::min(worst, sum);
    }
    total += worst;
    for (std::size_t i = 0; i < kKnobs; ++i) { const double far = (r[i] - kKnob[i].start) / kKnob[i].room; total -= 0.5 * far * far; }
    return total;
}

// The best setting for this past: one knob after the other, a step up or down, half the step when no knob helps any more.
Setting improve(const std::vector<Row>& past, int days, double fine) {
    Setting best;
    for (std::size_t i = 0; i < kKnobs; ++i) best[i] = kKnob[i].start;
    Vec path(u(days), 0.0);
    double top = score(best, past, path);
    for (double step = 1; step > fine;) {
        bool moved = false;
        for (std::size_t i = 0; i < kKnobs; ++i) for (const double way : {step, -step}) {
            Setting trial = best;
            trial[i] += way * kKnob[i].room;
            if (i == kCap) trial[i] = clip(trial[i], 0.0, kMostRisk);
            if (const double y = score(trial, past, path); y > top) { top = y; best = trial; moved = true; break; }
        }
        if (!moved) step *= 0.5;
    }
    return best;
}

// Every day of every fund with what could be seen at its close, in the order of time; the results are filled in at each fit.
std::vector<Row> diary(const OptGame& g, const std::vector<int>& heap, const Heaps& many) {
    const auto input = [&](const char* name) {
        const auto it = std::find(g.inputs.begin(), g.inputs.end(), name);
        if (it == g.inputs.end()) throw std::runtime_error(std::string("policy: no input called ") + name);
        return static_cast<int>(it - g.inputs.begin());
    };
    const int premium = input("premium"), premium_q = input("premium_q"), week = input("week"), month = input("month"), rank = input("iv_rank"), trend = input("trend");
    const std::array<int, 2> term = {input("term"), input("vix_term")};
    struct Usual { std::array<double, 2> sum{}; std::array<int, 2> n{}; };
    std::vector<Usual> usual(g.fund.size());
    std::vector<Row> rows;
    for (int t = 0; t < g.T; ++t) {
        int live = 0;                                                 // only the funds that exist by now: nobody may know that another one will come
        for (const OptFund& f : g.fund) live += f.first <= t;
        for (std::size_t i = 0; i < g.fund.size(); ++i) if (const OptFund& f = g.fund[i]; f.first <= t) {
            const auto x = [&](int k) { const double v = f.x(t, k); return has(v) ? clip(v, -kSee, kSee) : 0.0; };
            Row a;
            a.t = t; a.fund = i; a.share = 1.0 / live;
            double stress = 0;                                        // how much dearer the near term is than usual for this fund, so far: a fixed line
            for (std::size_t p = 0; p < 2; ++p) if (const double v = f.x(t, term[p]); has(v)) {     // could have all its days on one side
                Usual& q = usual[i];
                q.sum[p] += v; ++q.n[p];
                stress -= 0.5 * (v - q.sum[p] / q.n[p]);
            }
            a.see = {0.5 * (x(premium) + x(premium_q)), clip(stress, -kSee, kSee), -0.5 * (x(week) + x(month)), x(rank), x(trend)};
            for (int k = 0; k < g.M; ++k) if (heap[u(k)] >= 0 && has(f.unit(t, k))) a.unit[u(heap[u(k)])] += f.unit(t, k) / many[u(heap[u(k)])];
            rows.push_back(a);
        }
    }
    return rows;
}

std::vector<Mat> policy(const OptGame& g, const OptTraderCfg& cfg) {
    std::vector<int> heap(u(g.M), -1);
    Heaps many{};
    for (const Member& m : kMenu) {
        const auto it = std::find_if(g.menu.begin(), g.menu.end(), [&](const Spec& k) { return k.name == m.name; });
        if (it == g.menu.end()) throw std::runtime_error(std::string("policy: not on the menu: ") + m.name);
        heap[static_cast<std::size_t>(it - g.menu.begin())] = static_cast<int>(m.heap);
        many[m.heap] += 1;
    }
    const std::vector<Row> rows = diary(g, heap, many);
    std::vector<Mat> out(g.fund.size(), Mat(g.T, g.M, 0.0));
    const std::vector<Quarter> all = quarters(g, cfg.first);
#pragma omp parallel for schedule(dynamic, 1)
    for (std::size_t n = 0; n < all.size(); ++n) {                    // the quarters do not need each other
        const Quarter q = all[n];
        std::vector<Row> past;
        for (const Row& r : rows) {
            if (r.t >= q.fit) break;
            Row a = r;
            bool over = false;
            for (int k = 0; k < g.M; ++k) if (heap[u(k)] >= 0 && g.known(g.fund[a.fund], a.t, k, q.fit)) {
                const std::size_t j = u(heap[u(k)]);
                const double y = a.share * g.fund[a.fund].reward(a.t, k) / many[j];
                a.risk[j] += y;
                a.gain[j] += y / std::sqrt(g.life[u(k)]);
                over = true;
            }
            if (over) past.push_back(a);
        }
        const Setting now = improve(past, q.fit, cfg.quick ? 0.1 : 0.03);
        for (const Row& a : rows) if (a.t >= q.from && a.t < q.to) {
            const Heaps w = act(now, a);
            for (int k = 0; k < g.M; ++k) if (heap[u(k)] >= 0 && has(g.fund[a.fund].unit(a.t, k))) out[a.fund](a.t, k) = std::min(2.0, w[u(heap[u(k)])] / many[u(heap[u(k)])]);
        }
    }
    return out;
}

}  // namespace

void add_opt_policy(std::vector<OptTrader>& a) {
    a.push_back({"policy", "learner", "eleven knobs, turned every quarter until the finished past, played again, would have gone best", policy, true});
}

}  // namespace cme::opt
