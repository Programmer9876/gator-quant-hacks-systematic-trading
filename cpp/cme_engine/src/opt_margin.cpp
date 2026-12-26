#include "opt_margin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <tuple>

#include "opt_math.hpp"

namespace cme::opt {
namespace {

// For large books: one way to cover after the other, in a sensible order.
// near_first: a sold option takes the bought one that ends first, so that a later one stays free for a sold option that needs it.
// stock_first: a sold call takes the shares we hold before it takes a bought call: otherwise a cheap far call would undo a covered call.
double paired_margin(const std::vector<Held>& all, double stock, double S, bool to_buy, double naked, double floor, bool near_first, bool stock_first) {
    struct Part { double n, call; };                                           // shares under a sold call with this strike
    std::vector<Part> shares;
    std::vector<Held> guard;                                                   // bought puts that are free to protect the stock
    double need = 0, side[2] = {0, 0}, left = std::max(stock, 0.0);
    for (const bool put : {false, true}) {
        std::vector<Held> sold, bought;
        for (const Held& h : all) if (h.put == put && h.units != 0) (h.units < 0 ? sold : bought).push_back(h);
        // Cover the most dangerous sold option first (lowest call, highest put), with the bought option that covers it best.
        // Of two with one strike the one that ends later comes first: the answer must not depend on the order of the list.
        const auto dearer = [put](const Held& a, const Held& b) { return a.K != b.K ? (put ? a.K > b.K : a.K < b.K) : a.last > b.last; };
        std::stable_sort(sold.begin(), sold.end(), dearer);
        std::stable_sort(bought.begin(), bought.end(), dearer);
        if (near_first) std::stable_sort(bought.begin(), bought.end(), [](const Held& a, const Held& b) { return a.last < b.last; });
        for (const Held& h : sold) {
            double open = -h.units;
            const double plain = std::max(naked * S - std::max(put ? S - h.K : h.K - S, 0.0), floor * (put ? h.K : S));
            const auto by_stock = [&] {
                if (put || open <= 0 || left <= 0) return;
                const double n = std::min(open, left);
                shares.push_back({n, h.K});
                left -= n; open -= n;
            };
            if (stock_first) by_stock();
            for (Held& b : bought) {
                const double gap = std::max(put ? h.K - b.K : b.K - h.K, 0.0), n = std::min(open, b.units);
                if (n <= 0 || b.last < h.last || gap - h.mark >= plain) continue;
                side[put] += n * gap;
                need -= n * (h.mark - b.mark);
                b.units -= n; open -= n;
            }
            by_stock();
            side[put] += open * plain;
        }
        for (const Held& b : bought) {
            need += b.units * b.mark;
            if (put && b.units > 0) guard.push_back(b);
        }
    }
    // The put that protects a share best goes first.
    const auto risk = [S](const Held& h) { return 0.10 * h.K + std::max(S - h.K, 0.0); };
    std::stable_sort(guard.begin(), guard.end(), [&](const Held& a, const Held& b) { return risk(a) < risk(b); });
    if (left > 0) shares.push_back({left, std::numeric_limits<double>::infinity()});
    std::size_t g = 0;
    for (Part p : shares) {
        const double base = (to_buy ? 0.50 : 0.25) * std::min(S, p.call);
        while (p.n > 0) {
            const bool safe = !to_buy && g < guard.size();
            const double n = safe ? std::min(p.n, guard[g].units) : p.n;
            need += n * (safe ? std::min(base, risk(guard[g])) : base);
            p.n -= n;
            if (safe && (guard[g].units -= n) <= 0) ++g;
        }
    }
    if (stock < 0) need += -stock * S * (to_buy ? 0.50 : 0.30);
    return std::max(need + std::max(side[0], side[1]), 0.0);
}

// The least of all ways to cover, as a linear programme: which share of every sold option and of the stock is covered by what. Solved with the simplex method,
// from the start "nothing is covered". `all`: every contract once, in a fixed order.
double least_margin(const std::vector<Held>& all, double stock, double S, bool to_buy, double naked, double floor) {
    std::vector<Held> sold, bought;
    double fixed = std::max(-stock, 0.0) * S * (to_buy ? 0.50 : 0.30), most = std::max(stock, 0.0);
    for (const Held& h : all) {
        (h.units < 0 ? sold : bought).push_back(h);
        if (h.units > 0) fixed += h.units * h.mark;
        most = std::max(most, std::fabs(h.units));
    }
    if (most == 0) return fixed;
    const std::size_t m = sold.size(), n = bought.size(), shares = m, side = m + 1 + n, R = side + 2;      // rows: sold options, the stock, bought options, puts and calls
    struct Way { double cost, risk; bool put; std::array<std::size_t, 3> uses; };                           // one unit of it: money, what its side can lose, the rows it takes from
    std::vector<Way> way;
    const std::size_t none = R;
    for (std::size_t i = 0; i < m; ++i) way.push_back({0.0, std::max(naked * S - std::max(sold[i].put ? S - sold[i].K : sold[i].K - S, 0.0), floor * (sold[i].put ? sold[i].K : S)), sold[i].put, {i, none, none}});
    const double part = to_buy ? 0.50 : 0.25;
    way.push_back({part * S, 0.0, false, {shares, none, none}});
    for (std::size_t i = 0; i < m; ++i) for (std::size_t j = 0; j < n; ++j)
        if (sold[i].put == bought[j].put && bought[j].last >= sold[i].last)
            way.push_back({-sold[i].mark, std::max(sold[i].put ? sold[i].K - bought[j].K : bought[j].K - sold[i].K, 0.0), sold[i].put, {i, m + 1 + j, none}});
    if (stock > 0) {                                                                                       // under a sold call, over a bought put, or both
        for (std::size_t i = 0; i <= m; ++i) if (i == m || !sold[i].put) {
            const double base = part * (i == m ? S : std::min(S, sold[i].K));
            if (i < m) way.push_back({base, 0.0, false, {i, shares, none}});
            for (std::size_t j = 0; j < n; ++j) if (const double risk = 0.10 * bought[j].K + std::max(S - bought[j].K, 0.0); !to_buy && bought[j].put && risk < base) way.push_back({risk, 0.0, false, {shares, m + 1 + j, i < m ? i : none}});
        }
    }
    // Columns: the ways, one for each bought option that covers nothing, the dearer side, its distance from puts and calls, the right side.
    const std::size_t spare = way.size(), top = spare + n, C = top + 4;
    std::vector<double> x((R + 1) * C, 0.0);
    std::vector<std::size_t> base(R);
    const auto at = [&](std::size_t r, std::size_t c) -> double& { return x[r * C + c]; };
    for (std::size_t w = 0; w < way.size(); ++w) {
        for (const std::size_t r : way[w].uses) if (r != none) at(r, w) = 1.0;
        at(side + !way[w].put, w) = way[w].risk;
        at(R, w) = way[w].cost;
    }
    for (std::size_t i = 0; i < m; ++i) at(i, C - 1) = -sold[i].units / most;
    at(shares, C - 1) = std::max(stock, 0.0) / most;
    for (std::size_t j = 0; j < n; ++j) { at(m + 1 + j, spare + j) = 1.0; at(m + 1 + j, C - 1) = bought[j].units / most; }
    for (const std::size_t k : {0, 1}) { at(side + k, top) = -1.0; at(side + k, top + 1 + k) = 1.0; }
    at(R, top) = 1.0;
    const auto turn = [&](std::size_t r, std::size_t c) {                                                  // column c enters the solution in row r
        const double by = at(r, c);
        for (std::size_t k = 0; k < C; ++k) at(r, k) /= by;
        for (std::size_t q = 0; q <= R; ++q) if (const double f = at(q, c); q != r && f != 0) for (std::size_t k = 0; k < C; ++k) at(q, k) -= f * at(r, k);
        base[r] = c;
    };
    for (std::size_t i = 0; i <= m; ++i) turn(i, i);
    for (std::size_t j = 0; j < n; ++j) base[m + 1 + j] = spare + j;
    const std::size_t dear = at(side, C - 1) <= at(side + 1, C - 1) ? 0 : 1;                               // here the right sides are minus what the sides can lose
    turn(side + dear, top);
    base[side + 1 - dear] = top + 2 - dear;
    for (std::size_t round = 0; round < 50 * R; ++round) {
        std::size_t in = C, out = R;
        for (std::size_t c = 0; c + 1 < C; ++c) if (at(R, c) < -1e-11 * S && (in == C || (round < 5 * R && at(R, c) < at(R, in)))) in = c;     // the best one; after many rounds the first: that cannot go in circles
        if (in == C) break;
        for (std::size_t r = 0; r < R; ++r) if (at(r, in) > 1e-9) {
            const double a = at(r, C - 1) / at(r, in), b = out < R ? at(out, C - 1) / at(out, in) : 0;
            if (out == R || a < b || (a == b && base[r] < base[out])) out = r;
        }
        if (out == R) break;                                                                               // cannot happen: every way takes from a row
        turn(out, in);
    }
    return std::max(fixed - at(R, C - 1) * most, 0.0);
}

}  // namespace

double broker_margin(const std::vector<Held>& o, double stock, double S, bool to_buy, double naked, double floor) {
    std::vector<Held> all;                                                     // every contract once: the answer must not depend on the order or the splitting of the list
    for (const Held& h : o) if (h.units != 0) all.push_back(h);
    const auto key = [](const Held& h) { return std::tuple(h.put, h.K, h.last, h.units < 0, h.mark, h.units); };
    std::sort(all.begin(), all.end(), [&](const Held& a, const Held& b) { return key(a) < key(b); });
    std::size_t n = 0, sold = 0;
    for (const Held& h : all) {
        if (n && all[n - 1].put == h.put && all[n - 1].K == h.K && all[n - 1].last == h.last && all[n - 1].mark == h.mark && (all[n - 1].units < 0) == (h.units < 0)) all[n - 1].units += h.units;
        else all[n++] = h;
    }
    all.resize(n);
    for (const Held& h : all) sold += h.units < 0;
    if (sold * (n - sold) <= 900) return least_margin(all, stock, S, to_buy, naked, floor);
    double least = std::numeric_limits<double>::infinity();
    for (const bool near_first : {false, true}) for (const bool stock_first : {false, true}) least = std::min(least, paired_margin(all, stock, S, to_buy, naked, floor, near_first, stock_first));
    return least;
}

double scan_margin(const std::vector<Held>& o, double stock, double S, const Scan& how) {
    double worst = 0, sold = 0;
    for (const Held& h : o) sold += std::max(-h.units, 0.0);
    for (int k = -how.steps; k <= how.steps; ++k) {
        const double move = k < 0 ? how.down * k / how.steps : how.up * k / how.steps;
        for (const double v : {1.0 - how.vol, 1.0 + how.vol}) {
            double change = stock * S * move;
            for (const Held& h : o) change += h.units * (black(h.F * (1.0 + move), h.K, h.sd * v, h.D, h.put) - black(h.F, h.K, h.sd, h.D, h.put));
            worst = std::max(worst, -change);
        }
    }
    return std::max(worst, how.minimum * sold);
}

}  // namespace cme::opt
