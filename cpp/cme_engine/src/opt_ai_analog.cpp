// opt_ai_analog.cpp -- "analog": remembers. What became of such deals after those days of the past that looked most like today?
//
// 1  THE DAY has four sides: how high volatility is, how much more the options charge than the fund moved lately, how much dearer the near
//    term is than the later one, and where the fund comes from. Days are alike when all four are; a memory counts half after 8 years.
// 2  THE BOOK is what one can know before the first deal. A year of holding the fund earns 0.35 of its risk (a century of stocks), a year of
//    selling volatility 0.5 before costs: half of what is published for index options. It earns less while volatility is rising and the near
//    term is the dearest, more after that (Johnson 2017; Cheng 2019; Lochstoer and Muir 2022): a cautious 0.2 per step. How much of the two
//    is in a structure is measured on its deals; what the gap between bid and ask will take is read from today's quotes.
// 3  THE MEMORY keeps what every finished deal earned beyond the book. The average of all corrects the book, the average of today's
//    neighbours corrects the average of all. One month is one witness, however many of its days agree; funds that move together share one
//    voice; the net is cast wider until it holds a year of witnesses. A correction is pulled back as if 8 years had brought no news (right if
//    the book is wrong by about 0.35: 1 / 0.35 squared). Neighbours cannot vouch for safety: their results are cut at 2.5 usual ones.
// 4  THREE WAYS to remember, from a reader who trusts the book to a witness who believes only what he saw, are weighted by how well each would
//    have forecast so far. In a market like ours the reader keeps the weight; where options are far too dear or cheap he loses it. About the
//    fund all three trust the book like the reader: no fund earns twice its risk a year, whatever the last months looked like.
// NUMBERS come from the texts above and from 24 made-up markets (a crisis, jumps, three funds that move together, premiums as published) where
//    the true value of each decision is known. Yearly Sharpe ratio on 32 further markets that had no part in the choice: this trader 0.62, the
//    bare average of the past 0.55, one who knows all true averages 0.73; without the costs 0.60, without book and costs 0.53, the book alone
//    0.52. Without neighbours also 0.61: they show their worth only where options are dear for half a year and then cheap (-0.7 without them,
//    3.0 with them, eight new pairs of funds). Dropped: nets of 0.7 instead of 1.6 (-0.02), a pull of 4 years (-0.025), no cut (-0.01); no clear
//    gain: fading within 3 years or never, all 18 inputs, every day a vote, the premium alone as the measure of likeness, separate averages.
// A CRASH costs it a lot: after years of dear options it holds the fund and two units of sold options; when the fund fell by 30% in two weeks
//    it lost 25% to 41% of the account at the league's sizes (three made-up markets), 2 to 10 points more than the bare average of the past.
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "opt_league.hpp"

namespace cme::opt {
namespace {

constexpr std::size_t kSides = 4;
struct Side { std::size_t side; const char* input; double share; };
constexpr Side kLook[] = {{0, "iv_level", 0.5}, {0, "iv_rank", 0.5}, {1, "premium", 0.5}, {1, "premium_q", 0.5}, {2, "term", -0.5}, {2, "vix_term", -0.5},
                          {3, "month", 0.25}, {3, "quarter", 0.25}, {3, "trend", 0.25}, {3, "fall", -0.25}};

constexpr double kHold = 0.35, kSell = 0.5, kSlope = 0.2;             // the book, all per year and unit of risk
constexpr double kUsual = 0.5;                                        // an ordinary premium: options charge a sixth more than the fund moved
constexpr double kFade = 8, kEnough = 12;                             // years until a memory counts half; months of witnesses we want to hear
constexpr double kWider = 1.25, kWidest = 5;                          // how the net grows, and when it stops
constexpr double kCut = 2.5, kBets = 4, kFee = 0.0065;                // of a neighbour's result; different bets on the menu; dollars per share
constexpr int kStart = 378;                                           // first forecasts after a year and a half: the three ways need a record

struct Way {
    double width;                                                     // of the net, in steps of the inputs
    double wrong;                                                     // by how much the book, and the average of all, may be wrong
    double belief;                                                    // its share before there is any record
};
constexpr std::array<Way, 3> kWays = {{{1.6, 0.35, 0.80}, {1.1, 0.7, 0.16}, {0.8, 2.0, 0.04}}};      // the reader, one in between, the witness

std::size_t u(int t) { return static_cast<std::size_t>(t); }
double pull(double years, double wrong) { return years / (years + 1.0 / (wrong * wrong)); }

struct Day { std::size_t fund = 0; int t = 0, month = 0; std::array<double, kSides> x{}; };

// Every day of every fund, in the order of time. An input that is missing counts as 0, about an ordinary day.
std::vector<Day> diary(const OptGame& g) {
    std::vector<std::size_t> from;
    for (const Side& s : kLook) {
        const auto it = std::find(g.inputs.begin(), g.inputs.end(), s.input);
        if (it == g.inputs.end()) throw std::runtime_error(std::string("no input named ") + s.input);
        from.push_back(static_cast<std::size_t>(it - g.inputs.begin()));
    }
    const auto month = [&](int t) { return g.date[u(t)] / 10000 * 12 + g.date[u(t)] / 100 % 100; };
    std::vector<Day> d;
    for (int t = 0; t < g.T; ++t) for (std::size_t f = 0; f < g.fund.size(); ++f) if (t >= g.fund[f].first) {
        d.push_back({f, t, month(t) - month(0), {}});
        const double* x = g.fund[f].x.row(t);
        for (std::size_t i = 0; i < from.size(); ++i) if (has(x[from[i]])) d.back().x[kLook[i].side] += kLook[i].share * x[from[i]];
    }
    return d;
}

// What the gap between bid and ask and the fees take from a deal, in units of the rewards: at the quotes of day t, smoothed over about a week.
std::vector<Mat> costs(const OptGame& g) {
    std::vector<Mat> c(g.fund.size(), Mat(g.T, g.M));
#pragma omp parallel for collapse(2) schedule(dynamic, 1)
    for (std::size_t f = 0; f < c.size(); ++f) for (int k = 0; k < g.M; ++k) {
        const OptFund& o = g.fund[f];
        const Spec& s = g.menu[u(k)];
        const Vec& close = o.chain->col("close");
        double usual = kNaN;
        for (int t = o.first; t < g.T; ++t) {
            const std::vector<Picked> legs = pick_legs(*o.smile, s, t - o.first);
            double sum = 0;
            for (const Picked& l : legs) {                            // a leg that is closed before its last day pays twice
                const bool early = s.exit > 0 || std::any_of(legs.begin(), legs.end(), [&](const Picked& other) { return other.last < l.last; });
                sum += std::fabs(l.ratio) * (0.5 * (l.ask - l.bid) + kFee) * (early ? 2.0 : 1.0) / close[u(t - o.first)];
            }
            if (!legs.empty()) usual = has(usual) ? usual + 0.2 * (sum - usual) : sum;
            if (const double unit = o.unit(t, k); has(usual) && has(unit)) c[f](t, k) = usual * unit / 0.10 / std::sqrt(g.life[u(k)]);
        }
    }
    return c;
}

// What one knows at the close of row `fit`: the results of all finished deals, what the book makes of them, and what is left to remember.
class Memory {
public:
    Memory(const OptGame& g, const std::vector<Day>& day, const std::vector<Mat>& cost, int fit, bool quick)
        : g_(g), cost_(cost), M(u(g.M)), hold_(place("long_fund")), sell_(place("straddle_h")) {
        std::size_t n = 0, dates = 0;
        while (n < day.size() && day[n].t < fit) { dates += !n || day[n].t != day[n - 1].t; ++n; }
        Vec y(n * M, kNaN);
        for (std::size_t i = 0; i < n; ++i) for (std::size_t k = 0; k < M; ++k) {
            const OptFund& f = g.fund[day[i].fund];
            if (g.known(f, day[i].t, static_cast<int>(k), fit)) y[i * M + k] = f.reward(day[i].t, static_cast<int>(k));
        }
        listen(day, y, n, dates);
        take_apart(y, n);
        all_.assign(M, 0.0); body_ = count_ = all_;
        for (std::size_t i = 0; i < n; ++i) {
            bool any = false;
            for (std::size_t k = 0; k < M; ++k) if (double& e = y[i * M + k]; has(e)) {
                e -= book(day[i], k);
                all_[k] += e;
                e = clip(e, -kCut, kCut);
                body_[k] += e; ++count_[k]; any = true;
            }
            if (!any || (quick && day[i].t % 3)) continue;            // for tests every third day will do: the days beside it say the same
            day_.push_back(day[i]);
            old_.push_back(std::pow(0.5, (g.day[u(fit)] - g.day[u(day[i].t)]) / 365.0 / kFade));
            for (std::size_t k = 0; k < M; ++k) { const double e = y[i * M + k]; left_.push_back(has(e) ? e : 0.0); known_.push_back(has(e) ? 1.0 : 0.0); }
        }
        for (std::size_t k = 0; k < M; ++k) if (count_[k] > 0) { all_[k] /= count_[k]; body_[k] /= count_[k]; }
    }

    double voice = 1;                                                 // of one fund among the others: 1 / funds if they always agree
    bool knows(std::size_t k) const { return count_[k] > 0; }

    // The book, corrected by the average of all and by the neighbours, both pulled back. A structure is part fund: about that part every way doubts
    // the book as little as the reader does. Options may be far too dear, but no fund earns twice its risk a year.
    double forecast(const Day& d, const Way& w, const Vec& better, const Vec& heard, std::size_t k) const {
        const auto years = [&](std::size_t j) { return count_[j] * voice / kDaysPerYear; };
        const double fund = kWays[0].wrong, a = fund_[k] * all_[hold_], b = fund_[k] * better[hold_];
        return book(d, k) + pull(years(hold_), fund) * a + pull(years(k), w.wrong) * (all_[k] - a)
                          + pull(heard[hold_], fund) * b + pull(heard[k], w.wrong) * (better[k] - b);
    }

    // The neighbours of a day: how much better or worse than usual their deals went, and how many years of witnesses were heard.
    void ask(const Day& d, double width, Vec& better, Vec& heard) const {
        const std::size_t n = day_.size(), months = n ? u(day_.back().month) + 1 : 0;
        Vec far(n, 0.0), w(n), one(months), two(months), sum(M), known(M), a(M, 0.0), b(M, 0.0), bb(M, 0.0);
        for (std::size_t i = 0; i < n; ++i) for (std::size_t s = 0; s < kSides; ++s) far[i] += (day_[i].x[s] - d.x[s]) * (day_[i].x[s] - d.x[s]);
        const auto weight = [&](std::size_t m) { return one[m] > 0 ? two[m] / one[m] : 0.0; };      // a month weighs as much as its typical day
        for (;; width *= kWider) {
            std::fill(one.begin(), one.end(), 0.0); std::fill(two.begin(), two.end(), 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                w[i] = old_[i] * std::exp(-0.5 * far[i] / (width * width));
                one[u(day_[i].month)] += w[i]; two[u(day_[i].month)] += w[i] * w[i];
            }
            double x = 0, xx = 0;
            for (std::size_t m = 0; m < months; ++m) { x += weight(m); xx += weight(m) * weight(m); }
            if (x * x >= kEnough * xx || width * kWider > kWidest) break;
        }
        for (std::size_t i = 0; i < n;) {                             // month by month: its days speak with one voice, their weighted average
            const int month = day_[i].month;
            std::fill(sum.begin(), sum.end(), 0.0); std::fill(known.begin(), known.end(), 0.0);
            for (; i < n && day_[i].month == month; ++i) {
                const double *e = &left_[i * M], *h = &known_[i * M], v = w[i];
#pragma omp simd
                for (std::size_t k = 0; k < M; ++k) { sum[k] += v * e[k]; known[k] += v * h[k]; }
            }
            const double v = weight(u(month));
            for (std::size_t k = 0; k < M; ++k) if (known[k] > 0) { a[k] += v * sum[k] / known[k]; b[k] += v; bb[k] += v * v; }
        }
        for (std::size_t k = 0; k < M; ++k) {
            better[k] = b[k] > 0 ? a[k] / b[k] - body_[k] : 0.0;
            heard[k] = b[k] > 0 ? b[k] * b[k] / bb[k] / 12.0 * funds_ * voice : 0.0;
        }
    }

private:
    double book(const Day& d, std::size_t k) const {
        const double sell = clip(kSell + kSlope * (d.x[0] + (d.x[1] - kUsual) - d.x[2]), -0.4, 1.0), c = cost_[d.fund](d.t, static_cast<int>(k));
        return fund_[k] * kHold * std::sqrt(g_.life[hold_]) + vol_[k] * sell * std::sqrt(g_.life[sell_]) - (has(c) ? c : 0.0);
    }
    std::size_t place(const char* name) const {
        for (std::size_t k = 0; k < M; ++k) if (g_.menu[k].name == name) return k;
        throw std::runtime_error(std::string("not on the menu: ") + name);
    }
    // Do the funds agree? Then three of them are hardly more than one witness. Until 252 pairs of deals per structure are over we assume that they do.
    void listen(const std::vector<Day>& day, const Vec& y, std::size_t n, std::size_t dates) {
        double ab = 0, aa = 0, pairs = 0;
        for (std::size_t i = 0; i < n; ++i) for (std::size_t j = i + 1; j < n && day[j].t == day[i].t; ++j) for (std::size_t k = 0; k < M; ++k)
            if (const double a = y[i * M + k], b = y[j * M + k]; has(a) && has(b)) { ab += a * b; aa += 0.5 * (a * a + b * b); ++pairs; }
        const double alike = pairs > kDaysPerYear * static_cast<double>(M) ? clip(ab / aa, 0.0, 1.0) : 0.8;
        funds_ = dates ? static_cast<double>(n) / static_cast<double>(dates) : 1.0;
        voice = 1.0 / (1.0 + alike * (funds_ - 1.0));
    }
    // How much of a structure is the fund, and how much is selling volatility: least squares on the deals of these two from the same day.
    void take_apart(const Vec& y, std::size_t n) {
        fund_.assign(M, 0.0); vol_ = fund_;
        for (std::size_t k = 0; k < M; ++k) {
            double c = 0, a = 0, b = 0, z = 0, aa = 0, bb = 0, ab = 0, az = 0, bz = 0;
            for (std::size_t i = 0; i < n; ++i) {
                const double A = y[i * M + hold_], B = y[i * M + sell_], Z = y[i * M + k];
                if (!has(A) || !has(B) || !has(Z)) continue;
                ++c; a += A; b += B; z += Z; aa += A * A; bb += B * B; ab += A * B; az += A * Z; bz += B * Z;
            }
            if (c < 63) continue;
            aa = 1.02 * (aa - a * a / c); bb = 1.02 * (bb - b * b / c); ab -= a * b / c; az -= a * z / c; bz -= b * z / c;
            if (const double det = aa * bb - ab * ab; det > 0) { fund_[k] = (az * bb - bz * ab) / det; vol_[k] = (bz * aa - az * ab) / det; }
        }
    }

    const OptGame& g_;
    const std::vector<Mat>& cost_;
    std::size_t M, hold_, sell_;
    double funds_ = 1;                                                // on an average day
    Vec fund_, vol_;                                                  // the two shares of every structure
    Vec all_, body_, count_;                                          // average of what the deals earned beyond the book, uncut and cut; their number
    std::vector<Day> day_;                                            // the witnesses,
    Vec old_, left_, known_;                                          // the weight that their age leaves them, what they saw beyond the book, if they saw it
};

std::vector<Mat> analog(const OptGame& g, const OptTraderCfg& cfg) {
    const std::vector<Day> day = diary(g);
    const std::vector<Mat> cost = costs(g);
    const std::size_t M = u(g.M);
    std::vector<Mat> out(g.fund.size(), Mat(g.T, g.M));
    std::array<std::vector<Mat>, kWays.size()> say;                   // what each way said on its day; never worked out again
    say.fill(out);
    std::size_t from = 0, to = 0;
    for (const Quarter& q : quarters(g, std::min(kStart, cfg.first))) {
        const Memory mind(g, day, cost, q.fit, cfg.quick);
        while (from < day.size() && day[from].t < q.from) ++from;
        for (to = from; to < day.size() && day[to].t < q.to;) ++to;
#pragma omp parallel for schedule(dynamic, 8)
        for (std::size_t i = from; i < to; ++i) {
            Vec better(M), heard(M);
            for (std::size_t v = 0; v < kWays.size(); ++v) {
                mind.ask(day[i], kWays[v].width, better, heard);
                Mat& mine = say[v][day[i].fund];
                for (std::size_t k = 0; k < M; ++k) if (mind.knows(k)) mine(day[i].t, static_cast<int>(k)) = mind.forecast(day[i], kWays[v], better, heard, k);
            }
        }
        if (q.to <= cfg.first) continue;
        // The record: how likely were the results so far for each way? Deals that overlap, and funds and structures that are alike, count once.
        std::array<double, kWays.size()> score{};
        for (std::size_t i = 0; i < from; ++i) for (int k = 0; k < g.M; ++k) {
            const OptFund& f = g.fund[day[i].fund];
            if (!g.known(f, day[i].t, k, q.fit) || !has(say[0][day[i].fund](day[i].t, k))) continue;
            const double each = mind.voice * kBets / g.M / std::max(1.0, g.life[u(k)] * kDaysPerYear), y = clip(f.reward(day[i].t, k), -4.0, 4.0);
            for (std::size_t v = 0; v < kWays.size(); ++v) { const double x = say[v][day[i].fund](day[i].t, k); score[v] += each * (y - 0.5 * x) * x; }
        }
        const double best = *std::max_element(score.begin(), score.end());
        double total = 0;
        for (std::size_t v = 0; v < kWays.size(); ++v) total += score[v] = kWays[v].belief * std::exp(score[v] - best);
        for (std::size_t i = from; i < to; ++i) if (day[i].t >= cfg.first) for (int k = 0; k < g.M; ++k) {
            double x = 0;
            for (std::size_t v = 0; v < kWays.size(); ++v) x += score[v] / total * say[v][day[i].fund](day[i].t, k);
            out[day[i].fund](day[i].t, k) = x;                        // still missing where nothing is known yet
        }
    }
    return out;
}

}  // namespace

void add_opt_analog(std::vector<OptTrader>& a) {
    a.push_back({"analog", "learner", "rates every structure by what became of it after the most similar days of the past", analog});
}

}  // namespace cme::opt
