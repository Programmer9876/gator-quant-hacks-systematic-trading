// opt_ai_regimes.cpp -- "regimes": the market has moods. Which one is it in, and what did every structure earn in that mood?
//
// 1  A fund is calm, nervous or in panic. Nobody sees which, but three numbers a day give hints: the size of the move, the level of
//    volatility and how dear near options are against later ones, all three against what was usual for this fund. A hidden Markov
//    model learns from the past what the numbers look like in each mood and how long a mood lasts (EM, once a quarter, from the last
//    solution on). A decision uses the numbers up to its own day only and asks for the chances of TOMORROW's mood.
// 2  Nearly everything on the menu is a mixture of two bets: hold the fund (long_fund) and sell volatility (straddle_h). For these two we
//    start with a belief about every mood and let the deals started in that mood correct it, as far as they count: a year of days is
//    worth a year however many deals overlap in it, funds that move together not three times (likeness 0.6), wild moods count less.
// 3  Every other structure is so much of bet one, so much of bet two and something of its own, again by mood; we expect the last to be 0.
// 4  Rating = sum over the moods of (chance of being there tomorrow) x (what a deal started there should earn).
//
// Where the numbers come from. Three moods and fat tails: Hamilton & Susmel 1994, Bulla 2011. Belief about the fund: about 0.4 a year on
// average, less per unit of risk when it is wild (Moreira & Muir 2017). Belief about sold volatility: it pays on average and most once
// volatility has risen (Bakshi & Kapadia 2003), but hardly when the near term is dearer than the later one (Johnson 2017, Cheng 2019).
// The first picture of the moods (kBelief) and the sizes of doubt (kFirm, kShift, kOwn) are round numbers of our own, compared in made-up
// worlds: some with moods and several kinds of premium, some of the kinds of the truth test (dear, cheap, fair, swing) with other seeds.
// The truth test is therefore no independent check of them: an earlier, firmer setting failed it at its own seed and was replaced.
// Likeness 0.6 of the funds: a round number, too, the same as in "pricer"; if they are more alike than that, we trust the past a bit too much.
//
// Tried in made-up worlds and dropped: one result more for every visit to a mood (moods change so often that a year of monthly deals then
// counted as 1.6 years, and visits counted even on days without a deal). The rest was compared while that was still in: averages without
// moods (blind to a premium that comes and goes); rating every structure by its own averages only, or by the two bets only (misses that
// all options can be too cheap); one fixed size of doubt; moods that hardly learn (kFirm = 1500: stuck in one mood); stress without its
// own past (stuck in one mood on 2 of 8 new seeds of the swinging world, where VIX / VIX3M never leaves 1; no difference in lifelike
// worlds); firmer beliefs (+0.02 in lifelike worlds, but too slow when options are far too dear or cheap); shares of the two bets from
// the pricing formula (no gain, wrong for the calendar); taking today's trading costs apart (+0.02, not worth the lines); ratings four
// times as loud (+0.06, but bets big on a fair market).
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "opt_league.hpp"

namespace cme::opt {
namespace {

constexpr std::size_t kMoods = 3;                                     // calm, nervous, panic
using Three = std::array<double, kMoods>;
using Table = std::array<Three, kMoods>;

struct Moods {
    Table go;                                                         // chance of going from one mood (row) to another (column) in a day
    Table mid, wide;                                                  // by mood: where each of the three numbers lies, and how far it strays
};
// Before any data: calm lasts 50 days, nervous 33, panic 20. The numbers are explained at see_all().
const Moods kBelief = {{{{0.980, 0.018, 0.002}, {0.020, 0.970, 0.010}, {0.002, 0.048, 0.950}}},
                       {{{0.0, -0.5, -0.5}, {0.0, 0.5, 0.4}, {0.0, 1.8, 2.0}}},
                       {{{0.55, 0.6, 0.7}, {0.9, 0.6, 0.7}, {1.8, 0.8, 1.0}}}};
constexpr double kFirm = 500;                                         // days in a mood that weigh as much as kBelief: two years (for `go` twice that)
constexpr double kTail = 5;                                           // Student's t: how fat the tails of the numbers are
constexpr Three kFirst = {0.6, 0.3, 0.1};                             // chances of the moods on the first day of a fund
constexpr Three kFund = {0.5, 0.3, 0.15}, kSold = {0.3, 0.5, 0.1};    // beliefs: yearly Sharpe ratio of the two bets by mood

std::size_t u(int t) { return static_cast<std::size_t>(t); }

// What a day of one fund counts: the funds move together. Only funds that exist on that day share it: what starts later is not known yet.
double alike(const OptGame& g, int t) {
    const auto n = std::count_if(g.fund.begin(), g.fund.end(), [&](const OptFund& f) { return f.first <= t; });
    return 1.0 / (1.0 + 0.6 * (static_cast<double>(n) - 1.0));
}

template <class List, class Name>
int place(const List& list, const std::string& what, const Name& name) {
    const auto it = std::find_if(list.begin(), list.end(), [&](const auto& x) { return name(x) == what; });
    if (it == list.end()) throw std::runtime_error("regimes needs " + what);
    return static_cast<int>(it - list.begin());
}

// The three numbers of every day. Move: total return in units of the usual daily volatility. Level: log(volatility / usual one) / 0.35.
// Stress: (100 x VIX / VIX3M - 90) / 8 less the usual one. Usual = average so far (for volatility of its logarithm), half of it from the
// last 252 days, today not included. Missing = no hint.
Mat see_all(const OptGame& g, const OptFund& f) {
    const Vec &close = f.chain->col("close"), &gift = f.chain->col("dividend"), iv = signal(*f.smile, "iv");
    const int term = place(g.inputs, "vix_term", [](const std::string& x) { return x; });
    const double fade = std::exp2(-1.0 / kDaysPerYear);
    Mat see(g.T, kMoods);
    double usual = kNaN, n = 0, tense = 0, m = kDaysPerYear;             // tense: the usual stress; before the first day 0, worth one year of days
    for (int t = f.first; t < g.T; ++t) {
        const std::size_t i = u(t - f.first);
        if (i && has(usual)) see(t, 0) = std::log((close[i] + gift[i]) / close[i - 1]) * std::sqrt(kDaysPerYear) / (std::exp(usual) / 100.0);
        if (has(iv[i]) && iv[i] > 0) {
            const double x = std::log(iv[i]);
            if (has(usual)) see(t, 1) = (x - usual) / 0.35;
            n = fade * n + 1;
            usual = has(usual) ? usual + (x - usual) / n : x;
        }
        if (const double x = -f.x(t, term); has(x)) { see(t, 2) = x - tense; m = fade * m + 1; tense += (x - tense) / m; }
    }
    return see;
}

Three a_day_later(const Moods& m, const double* now) {
    Three p{};
    for (std::size_t a = 0; a < kMoods; ++a) for (std::size_t b = 0; b < kMoods; ++b) p[b] += now[a] * m.go[a][b];
    return p;
}

// Chances of the moods at the close of every day before row `to`, from nothing but the numbers up to that day.
Mat watch(const Moods& m, const Mat& see, int first, int to) {
    Mat now(to, kMoods);
    for (int t = first; t < to; ++t) {
        const Three before = t > first ? a_day_later(m, now.row(t - 1)) : kFirst;
        Three fits{};                                                 // logarithm of how well each mood explains the numbers
        for (std::size_t s = 0; s < kMoods; ++s) for (std::size_t i = 0; i < kMoods; ++i) if (const double x = see.row(t)[i]; has(x)) {
            const double z = (x - m.mid[s][i]) / m.wide[s][i];
            fits[s] -= std::log(m.wide[s][i]) + 0.5 * (kTail + 1) * std::log1p(z * z / kTail);
        }
        const double top = *std::max_element(fits.begin(), fits.end());
        double sum = 0;
        for (std::size_t s = 0; s < kMoods; ++s) sum += now.row(t)[s] = before[s] * std::exp(fits[s] - top);
        for (std::size_t s = 0; s < kMoods; ++s) now.row(t)[s] /= sum;
    }
    return now;
}

// What the days up to row `fit` add up to if the moods were like m, each day counted as alike() says. Here, and only here, a day is judged
// with what came after it.
struct Past { Table go{}, days{}, w{}, x{}, xx{}; };

Past look_back(const Moods& m, const OptGame& g, const std::vector<Mat>& see, int fit) {
    Past p;
    for (std::size_t f = 0; f < see.size(); ++f) {
        const int first = g.fund[f].first;
        if (first > fit) continue;
        const Mat now = watch(m, see[f], first, fit + 1);
        Three is;                                                     // chances of the moods of day t, all days up to `fit` known
        std::copy_n(now.row(fit), kMoods, is.begin());
        for (int t = fit; t >= first; --t) {
            const double one = alike(g, t);
            for (std::size_t s = 0; s < kMoods; ++s) for (std::size_t i = 0; i < kMoods; ++i) if (const double x = see[f].row(t)[i]; has(x)) {
                const double z = (x - m.mid[s][i]) / m.wide[s][i], w = one * is[s] * (kTail + 1) / (kTail + z * z);      // far away = counts less
                p.days[s][i] += one * is[s]; p.w[s][i] += w; p.x[s][i] += w * x; p.xx[s][i] += w * x * x;
            }
            if (t == first) break;
            const Three next = a_day_later(m, now.row(t - 1));
            Three before{};
            for (std::size_t a = 0; a < kMoods; ++a) for (std::size_t b = 0; b < kMoods; ++b) {
                const double way = now.row(t - 1)[a] * m.go[a][b] * is[b] / next[b];
                before[a] += way; p.go[a][b] += one * way;
            }
            is = before;
        }
    }
    return p;
}

// The moods that explain the past better, pulled towards kBelief.
Moods better(const Past& p) {
    Moods m;
    for (std::size_t s = 0; s < kMoods; ++s) {
        double all = 2 * kFirm;
        for (double x : p.go[s]) all += x;
        for (std::size_t i = 0; i < kMoods; ++i) {
            m.go[s][i] = (p.go[s][i] + 2 * kFirm * kBelief.go[s][i]) / all;
            const double a = kBelief.mid[s][i], b = kBelief.wide[s][i];
            const double c = i == 0 ? 0.0 : (p.x[s][i] + kFirm * a) / (p.w[s][i] + kFirm);                 // moves have no direction
            const double sq = p.xx[s][i] - 2 * c * p.x[s][i] + c * c * p.w[s][i];
            m.mid[s][i] = c;
            m.wide[s][i] = std::sqrt((sq + kFirm * (b * b + (c - a) * (c - a))) / (p.days[s][i] + kFirm));
        }
    }
    // The first mood is always the quietest one and the last the wildest, by moves and options together: they can never swap names.
    std::array<std::size_t, kMoods> by = {0, 1, 2};
    const auto wild = [&](std::size_t s) { return std::log(m.wide[s][0]) + 0.35 * m.mid[s][1]; };
    std::stable_sort(by.begin(), by.end(), [&](std::size_t a, std::size_t b) { return wild(a) < wild(b); });
    const Moods was = m;
    for (std::size_t a = 0; a < kMoods; ++a) {
        m.mid[a] = was.mid[by[a]]; m.wide[a] = was.wide[by[a]];
        for (std::size_t b = 0; b < kMoods; ++b) m.go[a][b] = was.go[by[a]][by[b]];
    }
    return m;
}

// What to expect by mood from a belief and from what was seen (yearly Sharpe ratios; `years` = how many years the seen one is worth).
// Truth = belief + a shift that all moods share + a difference of each mood. So the average of a mood is pulled towards the average of
// all, the more the less it was seen, and that towards the belief. How big shift and differences can be nobody knows: we try three
// sizes of both, mostly small ones, and weigh them by how well they explain what was seen. A clear past overrules the belief.
Three judge(const Three& seen, const Three& years, const Three& belief) {
    constexpr double kShift[3][2] = {{0.25, 0.80}, {1.0, 0.15}, {4.0, 0.05}}, kOwn[3][2] = {{0.15, 0.50}, {0.5, 0.40}, {2.0, 0.10}};
    Three out{};
    double all = 0, top = kNaN;
    for (const auto& shift : kShift) for (const auto& own : kOwn) {
        const double free = own[0] * own[0], wide = shift[0] * shift[0];
        double info = 1 / wide, sum = 0, sq = 0, fits = std::log(shift[1] * own[1]);
        for (std::size_t s = 0; s < kMoods; ++s) if (years[s] > 0) {
            const double v = free + 1 / years[s], d = seen[s] - belief[s];
            info += 1 / v; sum += d / v; sq += d * d / v; fits -= 0.5 * std::log(v);
        }
        fits -= 0.5 * std::log(info * wide) + 0.5 * (sq - sum * sum / info);
        if (!has(top)) top = fits;
        const double weight = std::exp(clip(fits - top, -600.0, 600.0)), common = sum / info;
        for (std::size_t s = 0; s < kMoods; ++s) out[s] += weight * (belief[s] + common + (years[s] > 0 ? free / (free + 1 / years[s]) * (seen[s] - belief[s] - common) : 0.0));
        all += weight;
    }
    for (double& x : out) x /= all;
    return out;
}

// Sums of products of (1, bet one, bet two, a structure) over deals decided on the same day, each day with the chance of a mood.
using Sums = std::array<std::array<double, 4>, 4>;

// How much of the two bets is in the structure: least squares, with a touch of ridge.
std::array<double, 2> slopes(const Sums& s) {
    const double n = std::max(s[0][0], 1e-9);
    const auto co = [&](std::size_t i, std::size_t j) { return s[i][j] / n - s[0][i] / n * s[0][j] / n; };
    const double aa = co(1, 1) + 0.02, bb = co(2, 2) + 0.02, ab = co(1, 2), ay = co(1, 3), by = co(2, 3), det = aa * bb - ab * ab;
    return {(bb * ay - ab * by) / det, (aa * by - ab * ay) / det};
}

struct Rest { double days = 0, mean = 0, var = 0; };                  // the structure less its share of the two bets
Rest rest(const Sums& s, const std::array<double, 2>& share) {
    const double c[4] = {0.0, -share[0], -share[1], 1.0};
    Rest r{s[0][0]};
    if (r.days < 1e-9) return {};
    for (std::size_t i = 1; i < 4; ++i) { r.mean += c[i] * s[0][i] / r.days; for (std::size_t j = 1; j < 4; ++j) r.var += c[i] * c[j] * s[i][j] / r.days; }
    r.var -= r.mean * r.mean;
    return r;
}

std::vector<Mat> regimes(const OptGame& g, const OptTraderCfg& cfg) {
    const auto on_menu = [&](const char* what) { return place(g.menu, what, [](const Spec& k) { return k.name; }); };
    const int bet[2] = {on_menu("long_fund"), on_menu("straddle_h")};
    std::vector<Mat> see, out(g.fund.size(), Mat(g.T, g.M));
    for (const OptFund& f : g.fund) see.push_back(see_all(g, f));
    Moods moods = kBelief;
    int rounds = cfg.quick ? 15 : 60;
    for (const Quarter& q : quarters(g, cfg.first)) {
        for (; rounds > 0; --rounds) moods = better(look_back(moods, g, see, q.fit));
        rounds = cfg.quick ? 2 : 6;                                                               // from the last solution it is not far
        std::vector<Mat> next(g.fund.size(), Mat(q.to, kMoods));                                  // chances of tomorrow's mood, when its deal starts
        for (std::size_t f = 0; f < g.fund.size(); ++f) {
            const Mat now = watch(moods, see[f], g.fund[f].first, q.to);
            for (int t = g.fund[f].first; t < q.to; ++t) { const Three p = a_day_later(moods, now.row(t)); std::copy(p.begin(), p.end(), next[f].row(t)); }
        }
        std::vector<std::array<Sums, kMoods>> sum(u(g.M));
        std::vector<Sums> total(u(g.M));
        for (std::size_t f = 0; f < g.fund.size(); ++f) for (int t = g.fund[f].first; t < q.fit; ++t) {
            const OptFund& x = g.fund[f];
            const double one = alike(g, t);
            if (!g.known(x, t, bet[0], q.fit) || !g.known(x, t, bet[1], q.fit)) continue;
            for (int k = 0; k < g.M; ++k) if (g.known(x, t, k, q.fit)) {
                const double v[4] = {1.0, x.reward(t, bet[0]), x.reward(t, bet[1]), x.reward(t, k)};
                for (std::size_t i = 0; i < 4; ++i) for (std::size_t j = 0; j < 4; ++j) {
                    total[u(k)][i][j] += one * v[i] * v[j];
                    for (std::size_t s = 0; s < kMoods; ++s) sum[u(k)][s][i][j] += one * next[f].row(t)[s] * v[i] * v[j];
                }
            }
        }
        // Yearly Sharpe ratio by mood to expect from structure k less its share of the bets, whose usual size is `size`.
        const auto expect = [&](int k, const std::array<double, 2>& share, double size, const Three& belief) {
            Three seen{}, years{};
            for (std::size_t s = 0; s < kMoods; ++s) if (const Rest r = rest(sum[u(k)][s], share); r.days > 0) {
                seen[s] = r.mean / size / std::sqrt(g.life[u(k)]);
                years[s] = r.days / kDaysPerYear / std::max(1.0, r.var / (size * size));
            }
            return judge(seen, years, belief);
        };
        const Three view[2] = {expect(bet[0], {0, 0}, 1.0, kFund), expect(bet[1], {0, 0}, 1.0, kSold)};
        for (int k = 0; k < g.M; ++k) {
            const bool one = k == bet[0], two = k == bet[1];
            const std::array<double, 2> share = one || two ? std::array<double, 2>{one ? 1.0 : 0.0, two ? 1.0 : 0.0} : slopes(total[u(k)]);
            Three deal{};                                                                         // expected result of one deal by mood
            for (std::size_t j = 0; j < 2; ++j) for (std::size_t s = 0; s < kMoods; ++s) deal[s] += share[j] * std::sqrt(g.life[u(bet[j])]) * view[j][s];
            if (!one && !two) {
                const double size = std::sqrt(std::max(rest(total[u(k)], share).var, 1e-4));
                const Three own = expect(k, share, size, Three{});
                for (std::size_t s = 0; s < kMoods; ++s) deal[s] += own[s] * size * std::sqrt(g.life[u(k)]);
            }
            for (std::size_t f = 0; f < g.fund.size(); ++f) for (int t = std::max(q.from, g.fund[f].first); t < q.to; ++t) {
                double y = 0;
                for (std::size_t s = 0; s < kMoods; ++s) y += next[f].row(t)[s] * deal[s];
                out[f](t, k) = y;
            }
        }
    }
    return out;
}

}  // namespace

void add_opt_regimes(std::vector<OptTrader>& a) {
    a.push_back({"regimes", "learner", "three moods of the market, seen through a hidden Markov model, and what every structure earned in each", regimes});
}

}  // namespace cme::opt
