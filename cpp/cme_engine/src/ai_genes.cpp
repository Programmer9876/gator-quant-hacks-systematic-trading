// ai_genes.cpp -- traders that write their own formulas: a random and a genetic search, walk-forward.
//
// THE DESIGN, WRITTEN BEFORE ITS FIRST RESULT (first design)
//  * Letters: moves over 1 to 252 days, distance from the year's high, five-year value, roll yield, volatility against its past, skew, own
//    season; the moves of whole groups of other markets; gauges (VIX, bill rate, slope of the yield curve, dollar); the calendar.
//  * Words: change, average, lag, sign, size, squash, against the group, against all, mean of the group, + - x min max, and "b if a > 0".
//    At most 9 nodes. The same formula holds for all markets, with one sign.
//  * Judge: every fifth day the formula sets positions at the usual risk shares, trades them at the next close and holds five days, after the
//    trading costs of the market and its time. Score = yearly net Sharpe ratio of ALL finished weeks up to the fit, less 0.02 per node; both
//    halves of the past must have earned something. The sign comes from the past too.
//  * Once a year, on data up to the last session of the old year, the voters are chosen: the 50 best scores of which no two are correlated
//    by more than 0.7. They get equal votes for the new year. Nothing else is kept from a formula but its past.
//  * Five versions (genes.hpp): random, evolved, fresh, strict, crowd. "evolved" is the main one for trading alone, "fresh" for adding to
//    the classic mix. Neighbours to be shown: 25 and 100 voters, half and double pool, no and double price per node.
//  * What we expect: Allen and Karjalainen (1999) found nothing after costs with the best evolved rule on stocks; Chen, Lopez-Lira and
//    Zimmermann (2022) find that wide mining keeps about half of its return out of sample. So many weak votes, and little of it.
//  * Control: the whole procedure again on markets whose daily moves got random signs (synthetic.coin_flip).
//
// THE SECOND DESIGN, WRITTEN AFTER THE FIRST RESULT AND BEFORE ITS OWN
//  The first one, on the substitute panel 2005 to 2018, found mostly what is known: hold what has been calm or pays to be held, follow trends.
//  "fresh" lost money: with one more thing taken out, picking the 50 best picked noise, and expensive noise. Two repairs, no others:
//  * "rest": no picking. Like crowd, the whole random pool by shrunken t-values, but of what neither the classic mix nor always being long
//    explains. If anything new is there, thousands of small votes should show it.
//  * "broad": bred like evolved, but a formula must earn in at least three of four worlds (stocks, rates, currencies, commodities), and its score
//    is the average of its Sharpe ratios there. What works everywhere is less likely to be luck.
//  Expected: rest slightly above zero and unlike the mix; broad like evolved, with a smaller fall from the past to the new years.
//
// A week that starts with the decision of row t is paid by the closes t+2 .. t+6. It may be used by a fit only if t + 6 <= fit.
// All formulas are worked out for all days at once; that is allowed because no word looks ahead, and a fit reads finished weeks only.
#include "genes.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

#include "cross.hpp"
#include "rng.hpp"

namespace cme {
namespace {

using std::size_t;
using FVec = std::vector<float>;
constexpr int kStep = 5, kMaxNodes = 9, kMinWeeks = 100;

// ---------------------------------------------------------------- the words
enum Word : int { Sgn, Abs, Squash, Plus, Ema5, Ema21, Ema63, Chg5, Chg21, Chg63, Lag21, Even, VsGroup, VsAll, Group, kUnary, Add = kUnary, Sub, Mul, Min, Max, Gate, kWords };
const char* const kName[kWords] = {"sign", "abs", "squash", "plus", "ema5", "ema21", "ema63", "chg5", "chg21", "chg63", "lag21", "even", "vsgroup", "vsall", "group", "+", "-", "*", "min", "max", "if"};

using Formula = std::vector<int>;               // postfix; a word is its number, a letter is kWords + its number
int arity(int g) { return g >= kWords ? 0 : g < kUnary ? 1 : 2; }

// First gene of the subtree that ends at `end`.
int start_of(const Formula& f, int end) {
    int need = 1, i = end;
    for (;; --i) { need += arity(f[static_cast<size_t>(i)]) - 1; if (need == 0) return i; }
}

struct Board {
    int T = 0, N = 0, K = 0, groups = 0, first = 0;     // K weeks; weeks before `first` have too few markets
    std::vector<std::string> name;                      // letters
    std::vector<FVec> letter;
    std::vector<int> world;                             // of every market: stocks 0, rates 1, currencies 2, the rest 3
    std::vector<int> col, group;                        // column of the panel, group of every market that can be traded
    std::vector<unsigned char> live;
    FVec pay, fee;                                      // K x N: profit of one unit held for the week, cost of trading one unit
    size_t cells() const { return static_cast<size_t>(T) * static_cast<size_t>(N); }
    size_t at(int t, int j) const { return static_cast<size_t>(t) * static_cast<size_t>(N) + static_cast<size_t>(j); }
    int weeks_done(int fit) const { return std::clamp((fit - 1) / kStep, 0, K); }       // weeks k with 5 k + 6 <= fit
};

std::string spell(const Board& b, const Formula& f) {
    std::vector<std::string> s;
    for (const int g : f) {
        if (g >= kWords) { s.push_back(b.name[static_cast<size_t>(g - kWords)]); continue; }
        const std::string y = s.back();
        if (arity(g) == 1) { s.back() = std::string(kName[g]) + "(" + y + ")"; continue; }
        s.pop_back();
        const std::string x = s.back();
        s.back() = g >= Min ? std::string(kName[g]) + "(" + x + ", " + y + ")" : "(" + x + " " + kName[g] + " " + y + ")";
    }
    return s.back();
}

// ---------------------------------------------------------------- the letters
Board make_board(const Ctx& c) {
    Board b;
    b.T = c.p.T; b.groups = c.p.groups;
    for (int j = 0; j < c.p.N; ++j) if (c.p.cls[static_cast<size_t>(j)] != "GAUGE") { b.col.push_back(j); b.group.push_back(c.p.group[static_cast<size_t>(j)]); }
    for (const int j : b.col) { const std::string& s = c.p.cls[static_cast<size_t>(j)]; b.world.push_back(s == "EQUITY" ? 0 : s == "RATES" ? 1 : s == "FX" ? 2 : 3); }
    b.N = static_cast<int>(b.col.size());
    b.live.assign(b.cells(), 0);
    for (int t = 0; t < b.T; ++t) for (int j = 0; j < b.N; ++j) b.live[b.at(t, j)] = c.d.live(t, b.col[static_cast<size_t>(j)]) == 1.0;

    auto add = [&](const std::string& n, auto&& value) {
        FVec x(b.cells(), 0.0f);
        for (int t = 0; t < b.T; ++t) for (int j = 0; j < b.N; ++j) { const double v = value(t, b.col[static_cast<size_t>(j)]); if (has(v)) x[b.at(t, j)] = static_cast<float>(clip(v, -5.0, 5.0)); }
        b.name.push_back(n); b.letter.push_back(std::move(x));
    };
    auto lines = [&](const std::string& n, const std::function<void(const Line&, Vec&)>& f) {
        Mat m(c.p.T, c.p.N);
        per_market(c, m, f);
        add(n, [&](int t, int j) { return m(t, j); });
    };
    auto move = [&](int L, int t, int j) { return t >= L ? (c.d.cumz(t, j) - c.d.cumz(t - L, j)) / std::sqrt(static_cast<double>(L)) : kNaN; };
    for (const int L : {1, 5, 21, 63, 126, 252}) add("move" + std::to_string(L), [&](int t, int j) { return move(L, t, j); });
    add("value5y", [&](int t, int j) { return -move(1260, t, j); });
    lines("below_high", [](const Line& s, Vec& y) { const Vec m = moving_max(s.cumz, 252); for (size_t k = 0; k < y.size(); ++k) y[k] = (s.cumz[k] - m[k]) / 8.0 + 1.0; });
    lines("carry", [](const Line& s, Vec& y) { y = ema(s.carry, 10); });
    lines("carry_year", [](const Line& s, Vec& y) { y = ema(s.carry, 250); });
    lines("vol", [](const Line& s, Vec& y) { const Vec m = ema(s.sig, 250); for (size_t k = 0; k < y.size(); ++k) if (has(s.sig[k]) && s.sig[k] > 0.0 && m[k] > 0.0) y[k] = 3.0 * std::log(s.sig[k] / m[k]); });
    lines("skew", [](const Line& s, Vec& y) { Vec q(s.z.size()); for (size_t k = 0; k < q.size(); ++k) q[k] = s.z[k] * s.z[k] * s.z[k]; y = ema(q, 250); });
    lines("season", [](const Line& s, Vec& y) {          // the next 42 sessions, as they were in up to ten earlier years
        for (size_t k = 0; k < y.size(); ++k) {
            double sum = 0.0, n = 0.0;
            for (size_t a = 1; a <= 10 && a * 252 <= k; ++a) { const double v = s.cumz[k - a * 252 + 42] - s.cumz[k - a * 252]; if (has(v)) { sum += v; n += 1.0; } }
            if (n > 0.0) y[k] = sum / std::sqrt(42.0 * n);
        }
    });
    // What the other markets did: the average move of a whole group, the same number for every market.
    for (const char* cls : {"EQUITY", "RATES", "FX", "METALS", "ENERGY", "GRAINS"}) {
        std::vector<int> who;
        for (const int j : b.col) if (c.p.cls[static_cast<size_t>(j)] == cls) who.push_back(j);
        if (who.empty()) continue;
        for (const int L : {21, 126}) {
            Vec m(static_cast<size_t>(b.T), kNaN);
            for (int t = 0; t < b.T; ++t) {
                double s = 0.0, n = 0.0;
                for (const int j : who) if (c.d.live(t, j) == 1.0) { const double v = move(L, t, j); if (has(v)) { s += v; n += 1.0; } }
                if (n > 0.0) m[static_cast<size_t>(t)] = s / n;
            }
            add(std::string(cls) + std::to_string(L), [&](int t, int) { return m[static_cast<size_t>(t)]; });
        }
    }
    // Gauges, where the panel has them.
    auto read = [&](const char* s) {
        Vec x = gauge(c, s);
        for (size_t t = 1; t < x.size(); ++t) if (!has(x[t])) x[t] = x[t - 1];
        return x;
    };
    auto ago = [](const Vec& x, int t, int L) { return t >= L ? x[static_cast<size_t>(t)] - x[static_cast<size_t>(t - L)] : kNaN; };
    if (c.p.find("_VIX") >= 0) {
        Vec v = read("_VIX");
        for (double& x : v) x = x > 0.0 ? std::log(x) : kNaN;
        const Vec m = ema(v, 250);
        add("vix", [&](int t, int) { return 4.0 * (v[static_cast<size_t>(t)] - m[static_cast<size_t>(t)]); });
        add("vix_chg21", [&](int t, int) { return 4.0 * ago(v, t, 21); });
    }
    if (c.p.find("_IRX") >= 0 && c.p.find("_TNX") >= 0) {
        const Vec bill = read("_IRX"), ten = read("_TNX");
        add("slope", [&](int t, int) { return ten[static_cast<size_t>(t)] - bill[static_cast<size_t>(t)] - 1.5; });
        add("bill_chg126", [&](int t, int) { return 2.0 * ago(bill, t, 126); });
        add("yield_chg63", [&](int t, int) { return 2.0 * ago(ten, t, 63); });
    }
    if (c.p.find("_DX") >= 0) {
        const Vec v = read("_DX");
        add("dollar126", [&](int t, int) { return t >= 126 ? 20.0 * std::log(v[static_cast<size_t>(t)] / v[static_cast<size_t>(t - 126)]) : kNaN; });
    }
    auto season = [&](int t) { return 6.283185307179586 * (c.d.month[static_cast<size_t>(t)] - 1 + c.d.day[static_cast<size_t>(t)] / 31.0) / 12.0; };
    add("winter", [&](int t, int) { return std::cos(season(t)); });
    add("spring", [&](int t, int) { return std::sin(season(t)); });
    add("month_turn", [&](int t, int) { return c.d.day_of_month_no[static_cast<size_t>(t)] <= 3 || c.d.weekdays_left[static_cast<size_t>(t)] <= 2 ? 1.0 : -0.3; });
    add("one", [](int, int) { return 1.0; });

    // The judge's table: what one unit in every market earns and costs in every week.
    const Mat w = day_weights(c);
    b.K = b.T / kStep;
    b.pay.assign(static_cast<size_t>(b.K) * static_cast<size_t>(b.N), 0.0f); b.fee = b.pay;
    b.first = b.K;
    for (int k = 0; k < b.K; ++k) {
        const int t = k * kStep;
        int n = 0;
        for (int j = 0; j < b.N; ++j) {
            const int q = b.col[static_cast<size_t>(j)];
            if (!b.live[b.at(t, j)] || !(c.d.sig(t, q) > 0.0)) {
                if (k > 0) b.fee[b.at(k, j)] = b.fee[b.at(k - 1, j)];     // no new position, but an old one has to be closed: at the last known cost
                continue;
            }
            ++n;
            double s = 0.0;
            for (int i = t + 2; i <= t + 1 + kStep && i < b.T; ++i) s += c.p.chg(i, q);
            const size_t m = b.at(k, j);
            b.pay[m] = static_cast<float>(w(t, q) * s / c.d.sig(t, q));
            b.fee[m] = static_cast<float>(w(t, q) * std::min(1.0, trade_cost(c.p, q, c.p.date[static_cast<size_t>(t)]) / (c.d.sig(t, q) * c.p.mult[static_cast<size_t>(q)])));
        }
        if (n >= 5 && k < b.first) b.first = k;
    }
    return b;
}

// ---------------------------------------------------------------- working out a formula
struct Desk { std::vector<FVec> a; };              // one table per level of the stack

void unary(const Board& b, int g, FVec& x, FVec& tmp) {
    const int T = b.T, N = b.N;
    const size_t n = b.cells(), row = static_cast<size_t>(N);
    float* v = x.data();
    auto smooth = [&](float span) {
        const float a = 2.0f / (span + 1.0f);
        for (size_t j = 0; j < row; ++j) v[j] *= a;
        for (size_t i = row; i < n; ++i) v[i] = v[i - row] + a * (v[i] - v[i - row]);
    };
    auto shift = [&](int L, bool change) {
        const size_t s = static_cast<size_t>(L) * row;
        tmp = x;
        for (size_t i = 0; i < n; ++i) v[i] = i < s ? 0.0f : change ? tmp[i] - tmp[i - s] : tmp[i - s];
    };
    switch (g) {
        case Sgn: for (size_t i = 0; i < n; ++i) v[i] = v[i] > 0.0f ? 1.0f : v[i] < 0.0f ? -1.0f : 0.0f; break;
        case Abs: for (size_t i = 0; i < n; ++i) v[i] = std::fabs(v[i]); break;
        case Squash: for (size_t i = 0; i < n; ++i) v[i] = v[i] / (1.0f + std::fabs(v[i])); break;
        case Plus: for (size_t i = 0; i < n; ++i) v[i] = v[i] > 0.0f ? v[i] : 0.0f; break;
        case Ema5: smooth(5.0f); break;
        case Ema21: smooth(21.0f); break;
        case Ema63: smooth(63.0f); break;
        case Chg5: shift(5, true); break;
        case Chg21: shift(21, true); break;
        case Chg63: shift(63, true); break;
        case Lag21: shift(21, false); break;
        case Even: {                               // in units of its own usual size of the last half year
            FVec u(row, 0.0f);
            for (int t = 0; t < T; ++t) for (size_t j = 0; j < row; ++j) {
                float& y = v[static_cast<size_t>(t) * row + j];
                u[j] += (std::fabs(y) - u[j]) * (2.0f / 127.0f);
                y = std::clamp(y / (u[j] + 0.05f), -5.0f, 5.0f);
            }
            break;
        }
        default: {                                 // against or instead of the mean of the live markets
            const bool all = g == VsAll;
            std::array<float, 64> s{}, m{};
            for (int t = 0; t < T; ++t) {
                s.fill(0.0f); m.fill(0.0f);
                float* r = v + static_cast<size_t>(t) * row;
                for (int j = 0; j < N; ++j) if (b.live[b.at(t, j)]) { const auto q = static_cast<size_t>(all ? 0 : b.group[static_cast<size_t>(j)]); s[q] += r[j]; m[q] += 1.0f; }
                for (int j = 0; j < N; ++j) {
                    const auto q = static_cast<size_t>(all ? 0 : b.group[static_cast<size_t>(j)]);
                    const float mean = m[q] > 0.0f ? s[q] / m[q] : 0.0f;
                    r[j] = g == Group ? mean : r[j] - mean;
                }
            }
        }
    }
}

void binary(int g, FVec& x, const FVec& y) {
    const size_t n = x.size();
    float* a = x.data();
    const float* b = y.data();
    switch (g) {
        case Add: for (size_t i = 0; i < n; ++i) a[i] += b[i]; break;
        case Sub: for (size_t i = 0; i < n; ++i) a[i] -= b[i]; break;
        case Mul: for (size_t i = 0; i < n; ++i) { const float v = a[i] * b[i]; a[i] = v > 25.0f ? 25.0f : v < -25.0f ? -25.0f : v; } break;
        case Min: for (size_t i = 0; i < n; ++i) a[i] = a[i] < b[i] ? a[i] : b[i]; break;
        case Max: for (size_t i = 0; i < n; ++i) a[i] = a[i] > b[i] ? a[i] : b[i]; break;
        default: for (size_t i = 0; i < n; ++i) a[i] = a[i] > 0.0f ? b[i] : 0.0f;
    }
}

// The position of every market and day: usual size 1 (by the past), at most 2.
const FVec& work_out(const Board& b, const Formula& f, Desk& d) {
    d.a.resize(kMaxNodes + 2);
    size_t top = 0;
    for (const int g : f) {
        if (g >= kWords) d.a[++top] = b.letter[static_cast<size_t>(g - kWords)];
        else if (arity(g) == 1) unary(b, g, d.a[top], d.a[0]);
        else { binary(g, d.a[top - 1], d.a[top]); --top; }
    }
    FVec& x = d.a[1];
    double sum = 0.0, n = 0.0;
    for (int t = 0; t < b.T; ++t) {
        float* r = x.data() + b.at(t, 0);
        if (t % kStep == 0) for (int j = 0; j < b.N; ++j) if (b.live[b.at(t, j)]) { sum += std::fabs(static_cast<double>(r[j])); n += 1.0; }
        const float s = n >= 100.0 && sum > 1e-9 * n ? static_cast<float>(n / sum) : 0.0f;
        for (int j = 0; j < b.N; ++j) r[j] = b.live[b.at(t, j)] ? std::clamp(r[j] * s, -2.0f, 2.0f) : 0.0f;
    }
    return x;
}

// ---------------------------------------------------------------- all formulas tried so far, with their weekly record
struct Archive {
    std::vector<Formula> f;
    std::vector<FVec> gain, fee;                    // per week, before cost and the cost
    bool worlds = false;                            // keep the profit of the four worlds as well
    std::vector<FVec> part;                         // per week and world
    std::unordered_set<std::string> seen;

    // Adds those of the list that are new and do something else than those known; returns their numbers.
    std::vector<int> add(const Board& b, const std::vector<Formula>& list) {
        std::vector<Formula> fresh;
        for (const Formula& q : list) if (seen.insert(std::string(reinterpret_cast<const char*>(q.data()), q.size() * sizeof(int))).second) fresh.push_back(q);
        std::vector<FVec> g(fresh.size()), c(fresh.size()), w(fresh.size());
        #pragma omp parallel
        {
            Desk d;
            #pragma omp for schedule(dynamic, 8)
            for (size_t i = 0; i < fresh.size(); ++i) {
                const FVec& x = work_out(b, fresh[i], d);
                g[i].assign(static_cast<size_t>(b.K), 0.0f); c[i] = g[i];
                if (worlds) w[i].assign(static_cast<size_t>(b.K) * 4, 0.0f);
                for (int k = 0; k < b.K; ++k) {
                    const float *now = x.data() + b.at(k * kStep, 0), *old = k ? x.data() + b.at((k - 1) * kStep, 0) : nullptr;
                    const float *pay = b.pay.data() + b.at(k, 0), *fee_ = b.fee.data() + b.at(k, 0);
                    float s = 0.0f, u = 0.0f;
                    for (int j = 0; j < b.N; ++j) { s += now[j] * pay[j]; u += std::fabs(now[j] - (old ? old[j] : 0.0f)) * fee_[j]; }
                    if (worlds) for (int j = 0; j < b.N; ++j) w[i][static_cast<size_t>(k * 4 + b.world[static_cast<size_t>(j)])] += now[j] * pay[j];
                    g[i][static_cast<size_t>(k)] = s; c[i][static_cast<size_t>(k)] = u;
                }
            }
        }
        std::vector<int> id;
        for (size_t i = 0; i < fresh.size(); ++i) { id.push_back(static_cast<int>(f.size())); f.push_back(std::move(fresh[i])); gain.push_back(std::move(g[i])); fee.push_back(std::move(c[i])); if (worlds) part.push_back(std::move(w[i])); }
        return id;
    }
};

struct Mark { double score = -1e9, t = 0.0; float sign = 1.0f; };

// Several weekly returns, each without what those before it explain in the weeks first .. end-1: then their slopes can be taken one by one.
using Base = std::vector<Vec>;
double slope(const Board& b, int end, const Vec& x, const auto& y) {
    double sx = 0.0, sy = 0.0, xx = 0.0, xy = 0.0;
    for (int k = b.first; k < end; ++k) { const double u = x[static_cast<size_t>(k)], v = static_cast<double>(y[static_cast<size_t>(k)]); sx += u; sy += v; xx += u * u; xy += u * v; }
    const double n = end - b.first, var = xx - sx * sx / n;
    return var > 1e-14 ? (xy - sx * sy / n) / var : 0.0;
}
Base apart(const Board& b, int end, Base x) {
    for (size_t i = 1; i < x.size(); ++i) for (size_t q = 0; q < i; ++q) { const double s = slope(b, end, x[q], x[i]); for (size_t k = 0; k < x[i].size(); ++k) x[i][k] -= s * x[q][k]; }
    return x;
}

// The record of weeks first .. end-1. `base`: judge only what these weekly returns (made by apart) do not explain.
Mark mark(const Board& b, const Archive& a, int i, int end, const Base& base, double node_price) {
    const FVec &g = a.gain[static_cast<size_t>(i)], &c = a.fee[static_cast<size_t>(i)];
    const int n = end - b.first;
    Mark m;
    if (n < kMinWeeks) return m;
    Vec y(g.begin(), g.begin() + end);
    for (const Vec& x : base) { const double s = slope(b, end, x, g); for (int k = b.first; k < end; ++k) y[static_cast<size_t>(k)] -= s * x[static_cast<size_t>(k)]; }
    double sum = 0.0, s1 = 0.0, s = 0.0, q = 0.0;
    for (int k = b.first; k < end; ++k) sum += y[static_cast<size_t>(k)];
    m.sign = sum >= 0.0 ? 1.0f : -1.0f;
    const int half = b.first + n / 2;
    for (int k = b.first; k < end; ++k) {
        const double v = static_cast<double>(m.sign) * y[static_cast<size_t>(k)] - static_cast<double>(c[static_cast<size_t>(k)]);
        s += v; q += v * v;
        if (k == half - 1) s1 = s;
    }
    const double var = q / n - s / n * (s / n), year = std::sqrt(kDaysPerYear / kStep);
    if (!(var > 1e-14)) return m;
    m.t = s / n / std::sqrt(var) * std::sqrt(static_cast<double>(n));
    if (s1 <= 0.0 || s - s1 <= 0.0) return m;
    const double nodes = node_price * static_cast<double>(a.f[static_cast<size_t>(i)].size());
    if (!a.worlds) { m.score = m.t * year / std::sqrt(static_cast<double>(n)) - nodes; return m; }
    double good = 0.0, all = 0.0;
    const FVec& part = a.part[static_cast<size_t>(i)];
    for (int w = 0; w < 4; ++w) {
        double u = 0.0, uu = 0.0;
        for (int k = b.first; k < end; ++k) { const double v = static_cast<double>(m.sign * part[static_cast<size_t>(k * 4 + w)]); u += v; uu += v * v; }
        const double sd = std::sqrt(std::max(0.0, uu / n - u / n * (u / n)));
        if (sd > 1e-9) { good += u > 0.0; all += u / n / sd * year / 4.0; }
    }
    if (good >= 3.0) m.score = all - nodes / 2.0;                    // the average of four is about half as large as the whole
    return m;
}

std::vector<Mark> marks(const Board& b, const Archive& a, int end, const Base& base, double price) {
    std::vector<Mark> m(a.f.size());
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < m.size(); ++i) m[i] = mark(b, a, static_cast<int>(i), end, base, price);
    return m;
}

// ---------------------------------------------------------------- writing formulas
void grow(const Board& b, Rng& r, Formula& f, int room) {           // a subtree of at most `room` nodes
    const double u = r.uniform();
    if (room >= 3 && u < 0.40) { const int left = 1 + r.below(room - 2); grow(b, r, f, left); grow(b, r, f, room - 1 - left); f.push_back(kUnary + r.below(kWords - kUnary)); }
    else if (room >= 2 && u < 0.75) { grow(b, r, f, room - 1); f.push_back(r.below(kUnary)); }
    else f.push_back(kWords + r.below(static_cast<int>(b.name.size())));
}
Formula random_formula(const Board& b, Rng& r) { Formula f; grow(b, r, f, 1 + r.below(kMaxNodes)); return f; }

Formula child(const Board& b, const Formula& x, const Formula& y, Rng& r) {
    const int e = r.below(static_cast<int>(x.size())), s = start_of(x, e);
    const double u = r.uniform();
    if (u < 0.2) {                                                  // another word or letter of the same kind
        Formula f = x;
        int& g = f[static_cast<size_t>(e)];
        g = arity(g) == 0 ? kWords + r.below(static_cast<int>(b.name.size())) : arity(g) == 1 ? r.below(kUnary) : kUnary + r.below(kWords - kUnary);
        return f;
    }
    Formula part;
    if (u < 0.45) grow(b, r, part, 1 + r.below(4));                 // a new piece
    else { const int e2 = r.below(static_cast<int>(y.size())), s2 = start_of(y, e2); part.assign(y.begin() + s2, y.begin() + e2 + 1); }      // a piece of the other parent
    Formula f(x.begin(), x.begin() + s);
    f.insert(f.end(), part.begin(), part.end());
    f.insert(f.end(), x.begin() + e + 1, x.end());
    return static_cast<int>(f.size()) <= kMaxNodes ? f : x;
}

std::vector<int> best(const std::vector<Mark>& m, size_t n) {
    std::vector<int> o;
    for (size_t i = 0; i < m.size(); ++i) if (m[i].score > -1e8) o.push_back(static_cast<int>(i));
    std::sort(o.begin(), o.end(), [&](int x, int y) { const double p = m[static_cast<size_t>(x)].score, q = m[static_cast<size_t>(y)].score; return p != q ? p > q : x < y; });
    if (o.size() > n) o.resize(n);
    return o;
}

// The best `keep` scores of which no two move together.
std::vector<int> elect(const Board& b, const Archive& a, const std::vector<Mark>& m, int end, const GenesCfg& cfg) {
    std::vector<int> won;
    std::vector<Vec> z;
    for (const int i : best(m, 5000)) {
        if (m[static_cast<size_t>(i)].score <= 0.0 || static_cast<int>(won.size()) >= cfg.keep) break;
        const int n = end - b.first;
        Vec v(static_cast<size_t>(n));
        double s = 0.0, q = 0.0;
        for (int k = 0; k < n; ++k) { v[static_cast<size_t>(k)] = static_cast<double>(m[static_cast<size_t>(i)].sign * a.gain[static_cast<size_t>(i)][static_cast<size_t>(b.first + k)]); s += v[static_cast<size_t>(k)]; }
        for (double& x : v) { x -= s / n; q += x * x; }
        for (double& x : v) x /= std::sqrt(q);
        bool own = true;
        for (const Vec& o : z) if (std::inner_product(o.begin(), o.end(), v.begin(), 0.0) > cfg.alike) { own = false; break; }
        if (own) { won.push_back(i); z.push_back(std::move(v)); }
    }
    return won;
}

// How large must a t-value be so that at most a fifth of those above it are luck? Luck = the same weeks with random signs, the same for
// all formulas. Infinite if no level is good enough.
double fair_level(const Board& b, const Archive& a, const std::vector<Mark>& m, int end, std::uint64_t seed) {
    constexpr int kDraws = 50, kLevels = 60;                         // levels 1.0, 1.1 ... 6.9
    const size_t some = std::min<size_t>(4000, a.f.size());
    std::vector<std::array<int, kLevels>> count(kDraws + 1);
    for (auto& q : count) q.fill(0);
    std::vector<FVec> flip(kDraws, FVec(static_cast<size_t>(b.K), 1.0f));
    for (size_t i = 0; i < kDraws; ++i) { Rng r(seed, 900000 + i); for (float& x : flip[i]) x = r.uniform() < 0.5 ? -1.0f : 1.0f; }
    const int n = end - b.first;
    auto put = [&](std::array<int, kLevels>& q, double t) { for (int l = 0; l < kLevels && t >= 1.0 + 0.1 * l; ++l) ++q[static_cast<size_t>(l)]; };
    #pragma omp parallel for schedule(static)
    for (int d = 0; d <= kDraws; ++d)
        for (size_t i = 0; i < some; ++i) {
            if (d == kDraws) { put(count[static_cast<size_t>(d)], m[i].t); continue; }
            const float *g = a.gain[i].data(), *c = a.fee[i].data(), *f = flip[static_cast<size_t>(d)].data();
            double s = 0.0, q = 0.0, u = 0.0;
            for (int k = b.first; k < end; ++k) { const double v = static_cast<double>(g[k]); s += static_cast<double>(f[k]) * v; q += v * v; u += static_cast<double>(c[k]); }
            if (q > 0.0) put(count[static_cast<size_t>(d)], (std::fabs(s) - u) / n / std::sqrt(q / n) * std::sqrt(static_cast<double>(n)));
        }
    for (size_t l = 0; l < kLevels; ++l) {
        double luck = 0.0;
        for (size_t d = 0; d < kDraws; ++d) luck += count[d][l];
        if (count[kDraws][l] >= 20 && luck / kDraws <= 0.2 * count[kDraws][l]) return 1.0 + 0.1 * static_cast<double>(l);
    }
    return std::numeric_limits<double>::infinity();
}

}  // namespace

Vote vote_named(const std::string& s) {
    const char* const names[] = {"random", "evolved", "fresh", "strict", "crowd", "rest", "broad"};
    for (int i = 0; i < 7; ++i) if (s == names[i]) return static_cast<Vote>(i);
    throw std::runtime_error("no such version of the formula writer: " + s);
}

Mat genes(const Ctx& c, const AgentCfg& g, const GenesCfg& cfg, Vote v, std::vector<Voter>* log) {
    const Board b = make_board(c);
    const std::vector<Fold> folds = yearly_folds(c, g.first_year, g.every);
    const bool breed = v == Vote::Evolved || v == Vote::Fresh || v == Vote::Broad, crowd = v == Vote::Crowd || v == Vote::Rest;
    Archive a;
    a.worlds = v == Vote::Broad;
    Rng r(g.seed, 77);
    {
        std::vector<Formula> f;
        for (int i = 0; i < cfg.pool; ++i) f.push_back(random_formula(b, r));
        a.add(b, f);
    }
    Base known;                                                      // what these made in the same weeks
    auto know = [&](const std::string& name) {
        const Mat& f = shared_forecast(name, c);
        Vec x(static_cast<size_t>(b.K), 0.0);
        for (int k = 0; k < b.K; ++k) for (int j = 0; j < b.N; ++j) { const double u = f(k * kStep, b.col[static_cast<size_t>(j)]); if (has(u)) x[static_cast<size_t>(k)] += u / 10.0 * static_cast<double>(b.pay[b.at(k, j)]); }
        known.push_back(std::move(x));
    };
    if (v == Vote::Fresh || v == Vote::Rest) know("combo_all");
    if (v == Vote::Rest) know("long_only");
    std::vector<std::vector<std::pair<int, float>>> vote(folds.size());
    bool first = true;                                               // the first year with enough weeks, not the first of the calendar
    for (size_t s = 0; s < folds.size(); ++s) {
        const int end = b.weeks_done(folds[s].fit);
        if (end - b.first < kMinWeeks) continue;
        const Base against = apart(b, end, known);
        std::vector<Mark> m = marks(b, a, end, against, cfg.node_price);
        if (breed)
            for (int round = 0; round < (first ? 2 : 1) * cfg.rounds; ++round) {
                const std::vector<int> pop = best(m, static_cast<size_t>(cfg.people));
                if (pop.size() < 2) break;
                auto parent = [&] { int q = static_cast<int>(pop.size()); for (int i = 0; i < 4; ++i) q = std::min(q, r.below(static_cast<int>(pop.size()))); return pop[static_cast<size_t>(q)]; };
                std::vector<Formula> kids;
                for (int i = 0; i < cfg.people; ++i) {
                    if (i % 10 == 0) { kids.push_back(random_formula(b, r)); continue; }
                    const int x = parent(), y = parent();
                    kids.push_back(child(b, a.f[static_cast<size_t>(x)], a.f[static_cast<size_t>(y)], r));
                }
                const std::vector<int> id = a.add(b, kids);
                m.resize(a.f.size());
                #pragma omp parallel for schedule(static)
                for (size_t i = 0; i < id.size(); ++i) m[static_cast<size_t>(id[i])] = mark(b, a, id[i], end, against, cfg.node_price);
            }
        first = false;
        if (crowd) {
            for (size_t i = 0; i < m.size(); ++i) if (m[i].t > 1.0) vote[s].push_back({static_cast<int>(i), m[i].sign * static_cast<float>(m[i].t - 1.0 / m[i].t)});
            continue;
        }
        if (v == Vote::Strict) {
            const double level = fair_level(b, a, m, end, g.seed);
            for (Mark& q : m) if (q.t < level) q.score = -1e9;
        }
        for (const int i : elect(b, a, m, end, cfg)) {
            vote[s].push_back({i, m[static_cast<size_t>(i)].sign});
            if (log) log->push_back({c.d.year[static_cast<size_t>(folds[s].from)], m[static_cast<size_t>(i)].score, static_cast<double>(m[static_cast<size_t>(i)].sign), spell(b, a.f[static_cast<size_t>(i)])});
        }
    }
    // Every formula that ever votes is worked out once more, day by day. Sums are taken in a fixed order, whatever the threads do.
    std::vector<std::vector<std::pair<int, float>>> jobs(a.f.size());
    for (size_t s = 0; s < folds.size(); ++s) for (const auto& [i, w] : vote[s]) jobs[static_cast<size_t>(i)].push_back({static_cast<int>(s), w});
    std::vector<int> todo;
    for (size_t i = 0; i < jobs.size(); ++i) if (!jobs[i].empty()) todo.push_back(static_cast<int>(i));
    FVec sum(b.cells(), 0.0f);
    constexpr size_t kBatch = 16;
    std::vector<Desk> desk(kBatch);
    for (size_t from = 0; from < todo.size(); from += kBatch) {
        const size_t n = std::min(kBatch, todo.size() - from);
        #pragma omp parallel for schedule(dynamic)
        for (size_t i = 0; i < n; ++i) work_out(b, a.f[static_cast<size_t>(todo[from + i])], desk[i]);
        #pragma omp parallel for schedule(static)
        for (size_t s = 0; s < folds.size(); ++s)
            for (size_t i = 0; i < n; ++i)
                for (const auto& [fold, w] : jobs[static_cast<size_t>(todo[from + i])])
                    if (fold == static_cast<int>(s)) for (size_t q = b.at(folds[s].from, 0); q < b.at(folds[s].to, 0); ++q) sum[q] += w * desk[i].a[1][q];
    }
    Mat out(c.p.T, c.p.N);
    for (size_t s = 0; s < folds.size(); ++s)
        if (!vote[s].empty())
            for (int t = folds[s].from; t < folds[s].to; ++t) for (int j = 0; j < b.N; ++j) if (b.live[b.at(t, j)]) out(t, b.col[static_cast<size_t>(j)]) = static_cast<double>(sum[b.at(t, j)]);
    return out;
}

void add_genes_agents(std::vector<Agent>& a) {
    const std::pair<const char*, const char*> list[] = {
        {"random", "50 best of 20,000 random formulas"}, {"evolved", "50 best of everything bred so far"}, {"fresh", "the same, judged by what the classic mix does not explain"},
        {"strict", "random formulas beyond what scrambled weeks show"}, {"crowd", "all random formulas, weighted by shrunken evidence"},
        {"rest", "the same, for what neither the classic mix nor being long explains"}, {"broad", "evolved, for formulas that earn in most kinds of markets"}};
    for (const auto& [name, text] : list)
        a.push_back({std::string("formulas_") + name, "formulas", text, [v = vote_named(name)](const Ctx& c, const AgentCfg& g) {
            GenesCfg k;
            if (g.quick) { k.pool = 300; k.people = 40; k.rounds = 1; k.keep = 10; }
            return genes(c, g, k, v);
        }});
}

}  // namespace cme
