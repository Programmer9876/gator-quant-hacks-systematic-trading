// opt_ai_experts.cpp -- "experts": 56 simple rules vote, and those that earned money get more to say.
//
// AN EXPERT is a rule that a person could follow without a computer: a few structures of one kind and the days on which to start them, such
//   as "sell puts when options cost more than the fund moved lately". On its days it votes for one unit of risk, on all others for nothing.
// ITS WEIGHT says how much of that unit is really bet. All experts of a family (families()) start with the same weight. Every quarter the
//   weights are worked out again from the deals that are over: the weights >= 0 that would have earned most, less half of the squared risk,
//   held back towards the start. This is the online Newton step in its follow-the-leader form (Hazan, Agarwal and Kale 2007). Their proof
//   (behind the best fixed weights by no more than about the logarithm of time) is for results that arrive at once and never fade; ours
//   arrive late and fade, so here it is a guide and no guarantee. Risk is counted for all experts together, so ten with the same bet share
//   one bet. The longer nobody does better than "do nothing", the closer all weights come to zero; that of the fund falls slowest.
// FORGETTING: evidence fades by a tenth a year, for a world that changes once in ten years. The weights drift back to the start, so an
//   expert that was wrong for long can return. That is the job of the "fixed share" of Herbster and Warmuth (1998), done for such weights.
// THE START. Fund: shares grew by 5.3% a year more than bills from 1900 to 2002 (Dimson, Marsh and Staunton 2003). Ups and downs of 20% a year
//   (our assumption) cost 2% of growth, so the average year brought about 7%: a Sharpe ratio of 0.3 to 0.4. Sellers: the volatility sold with
//   covered calls had a Sharpe ratio near 1 before costs (Israelov and Nielsen 2015) and buyers of straddles lost 3% a week (Coval and
//   Shumway 2001); we believe half of that. Buyers start as far below zero and must first earn their place. A near term dearer than the
//   later one is a bad time to sell (Johnson 2017). The years of trust, the ten years of memory and the size of the bet (kBet; 1 and 3 did
//   about as well as 2) are our own choice.
// TRIED IN 72 MADE-UP WORLDS AND DROPPED (18 years, three funds, jumps, in most a crisis in the first year; options dear, very dear, cheap, fair, late to
//   react, or dear for some years only; average Sharpe ratio, this trader 0.80): weights that never move 0.3 to 0.5; every expert judged alone
//   0.6; one gambler per kind of bet who doubles up on winners 0.55; every structure an expert of its own 0.7; three years of memory 0.74.
//   No gain: endless memory, half or twice the years in families(), several learners from doubtful to sure mixed by their success, rare
//   large results counted apart, the usual risk for experts whose days were calm by luck. Experts who vote every day do nearly as well (0.77)
//   while options stay dear or cheap, but lose when they are dear for half a year and cheap for the next (Sharpe ratio -0.5, this trader 2.1).
//   Hedged puts are a family of their own because one family for all hedged sellers earned less in these worlds: a lesson from worlds
//   that we made ourselves, and it puts a quarter of the sellers' start on one structure.
// THE WEAK SPOT is a crash after calm years. In worlds with options 20% too dear in which the fund then fell by 30% in two weeks it lost 39% to
//   82% in a month (holding the fund: 18% to 31%), with hedged puts as the largest single loser of the worst one. With an earlier crash in its
//   past it lost 15% to 19% (fund 11% to 24%).
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "opt_league.hpp"

namespace cme::opt {
namespace {

std::size_t u(int t) { return static_cast<std::size_t>(t); }

// The days on which an expert votes: input >= at (above) or input < at. A missing input counts as 0, an ordinary day.
struct When { const char* input; bool above; double at; };
constexpr When always{"", true, 0},
    dear{"premium", true, 0}, cheap{"premium", false, 0},                   // options cost more, less than the fund moved in the last month
    dearer{"premium", true, 0.67}, cheaper{"premium", false, -0.67},        // the same by a fifth or more
    dear_q{"premium_q", true, 0}, cheap_q{"premium_q", false, 0},           // against the last three months
    high{"iv_rank", true, 0}, low{"iv_rank", false, 0},                     // volatility in the upper, lower half of its last year
    later{"vix_term", true, -1.25}, near{"vix_term", false, -1.25},         // the later, the near term is the dearer one (VIX3M against VIX)
    up{"trend", true, 0}, down{"trend", false, 0},                          // the fund above, below its average of 200 days
    fell{"week", false, -1}, calm{"wilder", false, 0},                      // a bad week; the last week moved less than the last three months
    skewed{"skew", true, 0};                                                // insurance dearer than usual

// A family = structures of one kind and a list of days, one expert for each. start = the yearly Sharpe ratio we believe in before we have
// seen a deal, for the family as a whole; years = how firmly, as if we had seen that many years of it (4: give or take 0.5; 16: 0.25).
struct Family { double start, years; std::vector<const char*> what; std::vector<When> when; };

const std::vector<Family>& families() {
    static const std::vector<When> sell = {always, dear, dearer, dear_q, high, later}, buy = {always, cheap, cheaper, cheap_q, low, near};
    static const std::vector<Family> list = {
        {0.4, 16, {"long_fund"}, {always, up, later, dear, fell, calm}},
        {0.125, 4, {"sell_put", "sell_put_far", "sell_put_week", "sell_spread"}, sell},              // four families of sellers: 0.5 together
        {0.125, 4, {"strangle", "sell_call"}, sell},
        {0.125, 4, {"sell_put_h"}, sell},
        {0.125, 4, {"straddle_h", "straddle_week_h", "sell_call_h"}, sell},
        {-0.25, 4, {"buy_put"}, buy},                                                                 // the other side of the same trade
        {-0.25, 4, {"buy_straddle_h"}, buy},
        {-0.4, 16, {"short_fund"}, {always, down, near}},
        {0, 4, {"calendar"}, {always, near, dear, high}},                                             // one thing against another: no opinion
        {0, 16, {"risk_reversal"}, {always, up, skewed}},
        {0, 16, {"buy_call"}, {always, up, cheap, low}},
    };
    return list;
}
constexpr double kMemory = 10 * kDaysPerYear;       // days after which evidence counts for a third
constexpr double kBet = 2.0;                        // units of risk per point of Sharpe ratio: a fifth of what the Kelly rule would bet
constexpr double kAside = 0.1;                      // see speak()

struct Expert { double start, pull; std::vector<int> what; When when; int input; };

std::vector<Expert> all_experts(const OptGame& g) {
    std::vector<Expert> e;
    for (const Family& l : families()) {
        std::vector<int> what;
        for (int k = 0; k < g.M; ++k) for (const char* name : l.what) if (g.menu[u(k)].name == name) what.push_back(k);
        if (what.size() != l.what.size()) throw std::runtime_error("experts: a structure is not on the menu");
        const double n = static_cast<double>(l.when.size());
        for (const When& w : l.when) {
            const auto in = std::find(g.inputs.begin(), g.inputs.end(), w.input);
            if (*w.input && in == g.inputs.end()) throw std::runtime_error(std::string("experts: no input called ") + w.input);
            e.push_back({l.start / n, l.years * n, what, w, *w.input ? static_cast<int>(in - g.inputs.begin()) : -1});
        }
    }
    return e;
}

bool votes(const Expert& e, const OptFund& f, int t) {
    if (e.input < 0) return true;
    const double x = f.x(t, e.input);
    return ((has(x) ? x : 0.0) >= e.when.at) == e.when.above;
}

// What the experts have shown until the close of row `fit`: the yearly result of one unit of risk of each (sum) and the risk of having two of
// them at once (pair), both times the years seen. A day counts for 1/252 of a year however long its deals live: a unit is renewed bit by bit.
struct Evidence { Vec sum; Mat pair; };

Evidence learn(const OptGame& g, const std::vector<Expert>& e, int fit, int step) {
    const int n = static_cast<int>(e.size());
    Evidence v{Vec(e.size(), 0.0), Mat(n, n, 0.0)};
    for (int t = 0; t < fit; t += step) {
        Vec gain(e.size(), 0.0), risk = gain;
        double live = 0;
        for (const OptFund& f : g.fund) live += t >= f.first;
        for (const OptFund& f : g.fund) if (t >= f.first) for (std::size_t i = 0; i < e.size(); ++i) if (votes(e[i], f, t)) {
            const double part = 1.0 / (live * static_cast<double>(e[i].what.size()));                  // the unit is spread over the funds and the structures
            for (int k : e[i].what) if (g.known(f, t, k, fit)) {
                risk[i] += part * f.reward(t, k);
                gain[i] += part * f.reward(t, k) / std::sqrt(g.life[u(k)]);
            }
        }
        const double day = step / kDaysPerYear * std::exp((t - fit) / kMemory);
        for (int i = 0; i < n; ++i) if (risk[u(i)] != 0) {
            v.sum[u(i)] += day * gain[u(i)];
            for (int j = 0; j < n; ++j) v.pair(i, j) += day * risk[u(i)] * risk[u(j)];
        }
    }
    return v;
}

// The weights w >= 0 with the largest  w'sum - w'pair w / 2 - pull (w - start)^2 / 2 : one after the other, until nothing moves.
Vec weigh(const Evidence& v, const std::vector<Expert>& e) {
    Vec w(e.size(), 0.0);
    for (int round = 0; round < 1000; ++round) {
        double moved = 0;
        for (std::size_t i = 0; i < e.size(); ++i) {
            const double* pair = v.pair.row(static_cast<int>(i));
            double left = v.sum[i] + e[i].pull * e[i].start;
            for (std::size_t j = 0; j < e.size(); ++j) if (j != i) left -= pair[j] * w[j];
            const double best = std::max(0.0, left / (pair[i] + e[i].pull));
            moved = std::max(moved, std::fabs(best - w[i]));
            w[i] = best;
        }
        if (moved < 1e-9) break;
    }
    return w;
}

// How alike the results of the structures have been until row `fit`: the same table that the league uses to make sizes (opt_sizes).
Mat likeness(const OptGame& g, int fit) {
    Mat xy(g.M, g.M, 0.0), xx = xy, C = xy;
    for (const OptFund& f : g.fund) for (int t = f.first; t < fit; ++t)
        for (int i = 0; i < g.M; ++i) if (g.known(f, t, i, fit)) for (int j = 0; j < g.M; ++j) if (g.known(f, t, j, fit)) {
            xy(i, j) += f.reward(t, i) * f.reward(t, j);
            xx(i, j) += f.reward(t, i) * f.reward(t, i);
        }
    for (int i = 0; i < g.M; ++i) for (int j = 0; j < g.M; ++j) {
        const double size = std::sqrt(xx(i, j) * xx(j, i));
        C(i, j) = i == j ? 1.0 : size > 0 ? 0.8 * xy(i, j) / size : 0.8;
    }
    return C;
}

// The votes of a day are sizes, but the league wants ratings and makes the sizes itself. So we say of every structure what it would have to
// earn to deserve its size: then the league's rule ends at just these sizes. A structure without a vote is rated kAside below that. Without
// a rating it would count as one that earns nothing and costs nothing, and the league would buy it as a hedge for the others.
void speak(Mat& out, const OptGame& g, const OptFund& f, const std::vector<Expert>& e, const Vec& w, const Mat& C, const Quarter& q) {
    for (int t = std::max(q.from, f.first); t < q.to; ++t) {
        Vec size(u(g.M), 0.0);
        for (std::size_t i = 0; i < e.size(); ++i) if (w[i] > 0 && votes(e[i], f, t))
            for (int k : e[i].what) size[u(k)] += kBet * w[i] / static_cast<double>(e[i].what.size());
        for (int k = 0; k < g.M; ++k) size[u(k)] = has(f.unit(t, k)) ? std::min(size[u(k)], 2.0) : 0.0;      // no unit of risk known yet: cannot be traded
        for (int k = 0; k < g.M; ++k) {
            double earn = size[u(k)] > 0 ? 0.0 : -kAside;
            for (int j = 0; j < g.M; ++j) earn += C(k, j) * size[u(j)];
            out(t, k) = earn * std::sqrt(g.life[u(k)]);
        }
    }
}

std::vector<Mat> experts(const OptGame& g, const OptTraderCfg& cfg) {
    const std::vector<Expert> e = all_experts(g);
    std::vector<Mat> out(g.fund.size(), Mat(g.T, g.M));
    for (const Quarter& q : quarters(g, cfg.first)) {
        const Vec w = weigh(learn(g, e, q.fit, cfg.quick ? 3 : 1), e);
        const Mat C = likeness(g, q.fit);
        for (std::size_t f = 0; f < g.fund.size(); ++f) speak(out[f], g, g.fund[f], e, w, C, q);
    }
    return out;
}

}  // namespace

void add_opt_experts(std::vector<OptTrader>& a) {
    a.push_back({"experts", "learner", "56 simple rules vote; those that earned money get more to say", experts});
}

}  // namespace cme::opt
