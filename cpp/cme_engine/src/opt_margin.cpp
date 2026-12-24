#include "opt_margin.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "opt_math.hpp"

namespace cme::opt {
namespace {

// near_first: a sold option takes the bought one that ends first, so that a later one stays free for a sold option that needs it.
double paired_margin(const std::vector<Held>& all, double stock, double S, bool to_buy, double naked, double floor, bool near_first) {
    struct Part { double n, call; };                                           // shares under a sold call with this strike
    std::vector<Part> shares;
    std::vector<Held> guard;                                                   // bought puts that are free to protect the stock
    double need = 0, side[2] = {0, 0}, left = std::max(stock, 0.0);
    for (const bool put : {false, true}) {
        std::vector<Held> sold, bought;
        for (const Held& h : all) if (h.put == put && h.units != 0) (h.units < 0 ? sold : bought).push_back(h);
        // Cover the most dangerous sold option first (lowest call, highest put), with the bought option that covers it best.
        const auto dearer = [put](const Held& a, const Held& b) { return put ? a.K > b.K : a.K < b.K; };
        std::stable_sort(sold.begin(), sold.end(), dearer);
        std::stable_sort(bought.begin(), bought.end(), dearer);
        if (near_first) std::stable_sort(bought.begin(), bought.end(), [](const Held& a, const Held& b) { return a.last < b.last; });
        for (const Held& h : sold) {
            double open = -h.units;
            const double plain = std::max(naked * S - std::max(put ? S - h.K : h.K - S, 0.0), floor * (put ? h.K : S));
            for (Held& b : bought) {
                const double gap = std::max(put ? h.K - b.K : b.K - h.K, 0.0), n = std::min(open, b.units);
                if (n <= 0 || b.last < h.last || gap - h.mark >= plain) continue;
                side[put] += n * gap;
                need -= n * (h.mark - b.mark);
                b.units -= n; open -= n;
            }
            if (!put && open > 0 && left > 0) {
                const double n = std::min(open, left);
                shares.push_back({n, h.K});
                left -= n; open -= n;
            }
            side[put] += open * plain;
        }
        for (const Held& b : bought) {
            need += b.units * b.mark;
            if (put && b.units > 0) guard.push_back(b);
        }
    }
    if (left > 0) shares.push_back({left, std::numeric_limits<double>::infinity()});
    std::size_t g = 0;
    for (Part p : shares) {
        const double base = (to_buy ? 0.50 : 0.25) * std::min(S, p.call);
        while (p.n > 0) {
            const bool safe = !to_buy && g < guard.size();
            const double n = safe ? std::min(p.n, guard[g].units) : p.n;
            need += n * (safe ? std::min(base, 0.10 * guard[g].K + std::max(S - guard[g].K, 0.0)) : base);
            p.n -= n;
            if (safe && (guard[g].units -= n) <= 0) ++g;
        }
    }
    if (stock < 0) need += -stock * S * (to_buy ? 0.50 : 0.30);
    return std::max(need + std::max(side[0], side[1]), 0.0);
}

}  // namespace

double broker_margin(const std::vector<Held>& all, double stock, double S, bool to_buy, double naked, double floor) {
    return std::min(paired_margin(all, stock, S, to_buy, naked, floor, false), paired_margin(all, stock, S, to_buy, naked, floor, true));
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
