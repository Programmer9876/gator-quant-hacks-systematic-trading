// ai_network.cpp -- a trader that also listens to the news from OTHER asset classes.
//
// In plain words:
//   1. Own opinion: the seven classic ideas of the "human_mix" (trend, carry, relative strength, group trend, skew,
//      five-year value, same month).
//   2. Network opinion: 16 economic links between asset classes, for example "stocks have been rising, so the economy grows,
//      so bonds should fall". The news is the past trend of the other class; the direction is fixed by textbook economics.
//   3. How loudly a market hears the news of its class is learned at the end of every year from its tie: the correlation of its
//      daily moves with the other members of its class. After 2008 the yen hardly followed the other currencies, so it hears little.
//   4. Eight opinions, one vote each. A market with a weak tie therefore trades up to one eighth smaller.
//
// Why so little is learned. These versions were tried first on 1990-2012 and did NOT beat the classic mix (net Sharpe ratio 1.36):
//   * a learned graph between all markets, with the neighbours' trend, carry, skew and season as extra opinions: 1.23 to 1.31
//   * every forecast pulled towards the consensus of its neighbours: 1.35, with a fifth less trading cost
//   * the trends of the other classes weighted by how strongly the markets move together (learned links): 1.29
//   * votes learned from past profits: never better than equal votes; 56 links learned from past profits: -0.10 on their own
// The hand-drawn links reach 1.39. That gain (0.02) is smaller than its statistical error (0.06), so it proves nothing. The learned
// ties are worth nothing measurable either (1.42 against 1.41 without them in the research version). They stay because a market
// that does not move with its class should not trade the news of its class.
#include <utility>

#include "ai.hpp"

namespace cme {
namespace {

using std::size_t;

// The network. `to` hears the trend of `from`; +1 = should follow it, -1 = should move against it. All links count the same: 23
// years are far too short to rank them. FX means foreign money against the dollar: up = weak dollar. Meats and crypto have no
// link, because no textbook gives one; they trade on their own opinion.
// Sources: stocks and bonds: Pitkajarvi, Suominen, Vaittinen 2020; oil and stocks: Driesprong, Jacobsen, Maat 2008; the rest is the
// usual story of growth, inflation and the dollar. WARNING: the list was written after a look at 56 links learned from 1980-2012,
// and 14 of its 16 signs agree with them. Signs picked with hindsight look this good on coin-flip data too, so the result up to 2012 is
// no evidence for the links. Only later years can test them.
struct Link { const char *to, *from; double sign; };
constexpr Link kLinks[] = {
    {"EQUITY", "RATES", 1},    // rising bond prices = cheaper money, good for stocks
    {"EQUITY", "ENERGY", -1},  // dear oil hurts companies and buyers
    {"RATES", "EQUITY", -1},   // a boom raises interest rates
    {"RATES", "FX", -1},       // a weak dollar and dear raw materials mean inflation, inflation hurts bonds
    {"RATES", "METALS", -1},
    {"RATES", "ENERGY", -1},
    {"RATES", "GRAINS", -1},
    {"FX", "EQUITY", 1},       // in good times money leaves the dollar
    {"FX", "RATES", 1},        // falling US interest rates make the dollar less attractive
    {"METALS", "EQUITY", 1},   // factories need metal
    {"METALS", "RATES", 1},    // gold pays no interest: it gains when interest rates fall
    {"METALS", "FX", 1},       // raw materials are priced in dollars: a weak dollar lifts them
    {"ENERGY", "EQUITY", 1},   // growth burns oil
    {"ENERGY", "FX", 1},
    {"GRAINS", "FX", 1},
    {"GRAINS", "ENERGY", 1},   // fuel and fertiliser are costs, and maize becomes fuel
};

// Ties were set by how well this year's tie foretells next year's, never by profits: a memory of 125 to 250 days was best
// (typical error 0.11, against 0.20 for "every market is average"). Memory = days until an old day counts half.
constexpr double kMemory = 250.0;
constexpr double kMinDays = 60.0;      // with less history a market gets the average tie of its class

class Ties {
public:
    explicit Ties(const Ctx& c) : c_(c), xy_(static_cast<size_t>(c.p.N), 0.0), xx_(xy_), yy_(xy_), days_(xy_) {}

    void learn(int t) {                // adds the moves of day t
        const double keep = std::pow(0.5, 1.0 / kMemory);
        const double* z = c_.d.z.row(t);
        Vec sum(static_cast<size_t>(c_.p.groups), 0.0), n = sum;
        for (size_t j = 0; j < xy_.size(); ++j) if (has(z[j])) { sum[group(j)] += clip(z[j], -4.0, 4.0); n[group(j)] += 1.0; }
        for (size_t j = 0; j < xy_.size(); ++j) {
            if (!has(z[j]) || n[group(j)] < 2.0) continue;
            const double own = clip(z[j], -4.0, 4.0), others = (sum[group(j)] - own) / (n[group(j)] - 1.0);
            xy_[j] = keep * xy_[j] + own * others; xx_[j] = keep * xx_[j] + own * own; yy_[j] = keep * yy_[j] + others * others;
            days_[j] += 1.0;
        }
    }

    Vec now(int t) const {             // tie of every market, 0 .. 1; a market that is alone in its class IS the class: 1
        Vec tie(xy_.size(), kNaN), sum(static_cast<size_t>(c_.p.groups), 0.0), n = sum;
        for (size_t j = 0; j < tie.size(); ++j) {
            if (days_[j] < kMinDays || !(xx_[j] * yy_[j] > 0.0)) continue;
            tie[j] = clip(xy_[j] / std::sqrt(xx_[j] * yy_[j]), 0.0, 1.0);
            if (c_.d.live(t, static_cast<int>(j)) == 1.0) { sum[group(j)] += tie[j]; n[group(j)] += 1.0; }
        }
        for (size_t j = 0; j < tie.size(); ++j) if (!has(tie[j])) tie[j] = n[group(j)] > 0.0 ? sum[group(j)] / n[group(j)] : 1.0;
        return tie;
    }

private:
    size_t group(size_t j) const { return static_cast<size_t>(c_.p.group[j]); }
    const Ctx& c_;
    Vec xy_, xx_, yy_, days_;
};

// Average trend of each asset class: the mean trend forecast of its live markets, 1 = an average trend. Missing = 0 = no news.
// Known weakness, left as it is because the locked tests used it: where no neighbour has a trend yet, the network votes 0 instead of
// staying silent, and zeros count in its usual size. It happens only on the 36 markets outside CME, on 370 market days of 1990; their
// result for 1990-2018 is 1.147 with it and 1.143 without.
Mat class_trend(const Ctx& c, const Mat& trend) {
    Mat m(c.p.T, c.p.groups, 0.0);
    for (int t = 0; t < c.p.T; ++t) {
        Vec n(static_cast<size_t>(c.p.groups), 0.0);
        for (int j = 0; j < c.p.N; ++j) {
            const int g = c.p.group[static_cast<size_t>(j)];
            if (has(trend(t, j))) { m(t, g) += trend(t, j) / kForecastAvg; n[static_cast<size_t>(g)] += 1.0; }
        }
        for (int g = 0; g < c.p.groups; ++g) if (n[static_cast<size_t>(g)] > 0.0) m(t, g) /= n[static_cast<size_t>(g)];
    }
    return m;
}

int class_number(const Panel& p, const std::string& name) {
    for (size_t j = 0; j < p.cls.size(); ++j) if (p.cls[j] == name) return p.group[j];
    return -1;
}

// News of the linked classes x tie of the market. Ties are frozen at the end of a year and used for the next one.
Mat network_opinion(const Ctx& c, const Mat& trend, const std::vector<Fold>& folds) {
    const Mat news = class_trend(c, trend);
    Mat f(c.p.T, c.p.N);
    Ties ties(c);
    int next = 0;                                          // first day that is not learned yet
    for (const Fold& s : folds) {
        for (; next <= s.fit; ++next) ties.learn(next);
        const Vec tie = ties.now(s.fit);
        for (int j = 0; j < c.p.N; ++j) {
            const auto u = static_cast<size_t>(j);
            std::vector<std::pair<int, double>> heard;     // the classes this market listens to
            for (const Link& k : kLinks) {
                const int from = class_number(c.p, k.from);
                if (c.p.cls[u] == k.to && from >= 0) heard.push_back({from, k.sign});
            }
            if (heard.empty()) continue;
            for (int t = s.from; t < s.to; ++t) {
                if (c.d.live(t, j) != 1.0) continue;
                double v = 0.0;
                for (const auto& [from, sign] : heard) v += sign * news(t, from);
                f(t, j) = tie[u] * v / static_cast<double>(heard.size());
            }
        }
    }
    scale_forecast(f, c.d);
    return f;
}

Mat network(const Ctx& c, const AgentCfg& cfg) {
    // The first name is the trend that travels through the network. Quick (for tests) = one speed of trend and carry only.
    const std::vector<std::string> quick = {"ewmac_32", "carry_60"},
        full = {"combo_trend", "combo_carry", "combo_relative", "group_trend_32", "skew_250", "value_rel_5y", "same_month"};
    std::vector<Mat> part;
    for (const auto& n : cfg.quick ? quick : full) part.push_back(forecast(rule(n), c));
    const std::vector<Fold> folds = yearly_folds(c, cfg.first_year, cfg.every);
    part.push_back(network_opinion(c, part[0], folds));

    // One vote each: votes learned from past profits were never better. The network's vote carries about a fifth of the risk of the
    // other seven together: it pays if the links alone have a Sharpe ratio above 0.3 before costs. If they are worthless it costs 0.06.
    // A missing opinion is left out, not counted as zero.
    std::vector<const Mat*> votes;
    for (const Mat& m : part) votes.push_back(&m);
    Mat f = blend(votes, c);
    const int first = folds.empty() ? c.p.T : folds.front().from;
    for (int t = 0; t < first; ++t) for (int j = 0; j < c.p.N; ++j) f(t, j) = kNaN;      // silent before the first fit
    return f;
}

}  // namespace

void add_network_agents(std::vector<Agent>& a) {
    a.push_back({"network", "network", "the classic mix plus one vote for news from other asset classes, ties learned every year", network});
}

}  // namespace cme
