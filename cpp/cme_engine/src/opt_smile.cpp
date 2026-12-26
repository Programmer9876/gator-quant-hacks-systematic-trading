#include "opt_smile.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>

#include "opt_math.hpp"
#include "stats.hpp"

namespace cme::opt {
namespace {

std::size_t u(int t) { return static_cast<std::size_t>(t); }

}  // namespace

Smile::Smile(const Chain& c) : chain(c), x_(c.expiry_days()), sd_(static_cast<std::size_t>(c.quotes()), kNaN), done_(new std::once_flag[c.expiry_days()]) {
    const Vec &close = c.col("close"), &rate = c.col("rate");
#pragma omp parallel for schedule(dynamic, 16)
    for (int t = 0; t < c.T; ++t) {
        for (const Expiry& e : c.expiries(t)) {
            Exp& x = x_[c.number(&e)];
            x.years = std::max(e.last - c.day[u(t)], 0) / 365.0;
            x.D = std::exp(-rate[u(t)] * x.years);
            const double plain = close[u(t)] / x.D;
            x.F = plain;
            std::vector<std::pair<double, double>> pair;         // |call - put|, forward
            for (std::int64_t i = e.call, j = e.put; i < e.put && j < e.end;) {
                if (c.strike(i) < c.strike(j)) { ++i; continue; }
                if (c.strike(i) > c.strike(j)) { ++j; continue; }
                if (c.bid(i) > 0 && c.bid(j) > 0) {
                    const double d = c.mid(i) - c.mid(j);
                    pair.emplace_back(std::fabs(d), c.strike(i) / 1000.0 + d / x.D);
                }
                ++i; ++j;
            }
            const std::size_t n = std::min<std::size_t>(pair.size(), 6);
            if (n) {
                std::partial_sort(pair.begin(), pair.begin() + static_cast<std::ptrdiff_t>(n), pair.end());
                Vec f;
                for (std::size_t k = 0; k < n; ++k) f.push_back(pair[k].second);
                std::sort(f.begin(), f.end());
                const double m = 0.5 * (f[(n - 1) / 2] + f[n / 2]);
                if (std::fabs(m / plain - 1.0) <= 0.03) x.F = m;
            }
            // At the forward: between the volatilities of the strike below (put) and the strike above (call).
            std::int64_t lo = -1, hi = -1;
            for (std::int64_t i = e.put; i < e.end; ++i) if (c.strike(i) / 1000.0 <= x.F && c.bid(i) > 0) lo = i;
            for (std::int64_t i = e.put - 1; i >= e.call; --i) if (c.strike(i) / 1000.0 > x.F && c.bid(i) > 0) hi = i;
            const auto wild = [&](std::int64_t i) { return i >= 0 && std::fabs(c.strike(i) / 1000.0 - x.F) > 0.025 * x.F && c.ask(i) > 2 * c.bid(i); };
            if (wild(lo) && !wild(hi)) lo = -1; else if (wild(hi) && !wild(lo)) hi = -1;                   // far away and quoted at any price: it says nothing here
            const double kl = lo < 0 ? kNaN : c.strike(lo) / 1000.0, kh = hi < 0 ? kNaN : c.strike(hi) / 1000.0;
            const double a = lo < 0 ? kNaN : implied_sd(c.mid(lo), x.F, kl, x.D, true), b = hi < 0 ? kNaN : implied_sd(c.mid(hi), x.F, kh, x.D, false);
            x.atm = has(a) && has(b) ? a + (b - a) * (x.F - kl) / (kh - kl) : has(a) ? a : b;
            const double near = std::fmin(x.F - kl, kh - x.F);                             // fmin takes no notice of a missing one
            if (!(near <= 0.025 * x.F)) x.atm = kNaN;
        }
    }
}

double Smile::sd_one(const Expiry* e, std::int64_t i, std::int64_t j) const {
    const Exp& x = at(e);
    const double K = chain.strike(i >= 0 ? i : j) / 1000.0;
    const auto from = [&](std::int64_t q, bool put) { return q >= 0 && chain.bid(q) > 0 ? implied_sd(chain.mid(q), x.F, K, x.D, put) : kNaN; };
    const bool below = K <= x.F;                                                   // below the forward the put is out of the money
    const double v = below ? from(j, true) : from(i, false);
    if (has(v)) return v;
    // No bid there: the other option of the strike decides, but its wide quote must not make the first one worth more than its own asking price.
    const double other = below ? from(i, false) : from(j, true);
    const std::int64_t q = below ? j : i;
    const double most = q >= 0 && chain.bid(q) <= 0 ? implied_sd(chain.ask(q), x.F, K, x.D, below) : kNaN;
    return has(other) && has(most) ? std::min(other, most) : other;
}

void Smile::solve(const Expiry* e) const {
    std::int64_t i = e->call, j = e->put;
    while (i < e->put || j < e->end) {
        const int ki = i < e->put ? chain.strike(i) : 2147483647, kj = j < e->end ? chain.strike(j) : 2147483647, k = std::min(ki, kj);
        const double v = sd_one(e, i < e->put && ki == k ? i : -1, j < e->end && kj == k ? j : -1);
        if (i < e->put && ki == k) sd_[static_cast<std::size_t>(i++)] = v;
        if (j < e->end && kj == k) sd_[static_cast<std::size_t>(j++)] = v;
    }
}

double Smile::sd(const Expiry* e, std::int64_t i) const {
    std::call_once(done_[chain.number(e)], [&] { solve(e); });
    return sd_[static_cast<std::size_t>(i)];
}

double Smile::delta(const Expiry* e, std::int64_t i) const {
    const double s = sd(e, i);
    return has(s) ? black_delta(at(e).F, chain.strike(i) / 1000.0, s, i >= e->put) : kNaN;
}

double Smile::atm_vol(int t, int days) const {
    const Expiry *a = nullptr, *b = nullptr;                                       // the nearest expiry not after the term, and after it
    for (const Expiry& e : chain.expiries(t)) {
        const int d = e.last - chain.day[u(t)];
        if (d < 5 || !has(at(&e).atm)) continue;
        if (d <= days) a = &e; else if (!b) b = &e;
    }
    if (!a && !b) return kNaN;
    const auto var = [&](const Expiry* e) { return at(e).atm * at(e).atm; };
    if (!a || !b) { const Expiry* e = a ? a : b; return std::sqrt(var(e) / at(e).years); }
    const double y = days / 365.0, w = (y - at(a).years) / (at(b).years - at(a).years);
    return std::sqrt(std::max(var(a) + w * (var(b) - var(a)), 0.0) / y);
}

Vec signal(const Smile& s, const std::string& name) {
    if (const auto it = s.extra.find(name); it != s.extra.end()) return it->second;
    const Chain& c = s.chain;
    const int T = c.T;
    const Vec& close = c.col("close");
    Vec out(u(T), kNaN), total(u(T), 0.0);                                         // total = log of the total-return index
    for (int t = 1; t < T; ++t) total[u(t)] = total[u(t) - 1] + std::log((close[u(t)] + c.col("dividend")[u(t)]) / close[u(t) - 1]);
    const auto ago = [&](int n) { for (int t = n; t < T; ++t) out[u(t)] = 100.0 * std::expm1(total[u(t)] - total[u(t - n)]); };
    const auto realised = [&](int n) {
        for (int t = n; t < T; ++t) {
            double q = 0;
            for (int k = t - n + 1; k <= t; ++k) { const double r = total[u(k)] - total[u(k) - 1]; q += r * r; }
            out[u(t)] = 100.0 * std::sqrt(q / n * kDaysPerYear);
        }
    };
    const auto own = [&](int days) { for (int t = 0; t < T; ++t) { const double v = s.atm_vol(t, days); out[u(t)] = has(v) ? 100.0 * v : t ? out[u(t) - 1] : kNaN; } };
    const auto against_mean = [&](int n) {
        for (int t = n - 1; t < T; ++t) { double m = 0; for (int k = t - n + 1; k <= t; ++k) m += close[u(k)]; out[u(t)] = 100.0 * (close[u(t)] / (m / n) - 1.0); }
    };
    const auto both = [&](const char* a, const char* b, auto f) { const Vec x = signal(s, a), y = signal(s, b); for (std::size_t t = 0; t < u(T); ++t) out[t] = f(x[t], y[t]); };
    const auto minus = [](double x, double y) { return x - y; };
    const auto ratio = [](double x, double y) { return 100.0 * x / y; };

    static const std::map<std::string, int> kReturn = {{"ret1", 1}, {"ret5", 5}, {"ret21", 21}, {"ret63", 63}, {"mom", 252}}, kReal = {{"rv5", 5}, {"rv", 21}, {"rv63", 63}};
    if (name.substr(0, 3) == "vix" || name == "skew" || name == "vvix" || name == "vxn") out = c.col(name);
    else if (name == "rate") { out = c.col("rate"); for (double& x : out) x *= 100.0; }
    else if (kReturn.count(name)) ago(kReturn.at(name));
    else if (kReal.count(name)) realised(kReal.at(name));
    else if (name == "ts") both("vix", "vix3m", ratio);
    else if (name == "ts9") both("vix9d", "vix", ratio);
    else if (name == "iv") own(30);
    else if (name == "iv90") own(90);
    else if (name == "term") both("iv90", "iv", minus);
    else if (name == "vrp") both("iv", "rv", minus);
    else if (name == "trend") against_mean(200);
    else if (name == "trend50") against_mean(50);
    else if (name == "ivrank") {
        const Vec v = signal(s, "iv");
        for (int t = 251; t < T; ++t) {
            int less = 0;
            for (int k = t - 251; k <= t; ++k) less += v[u(k)] < v[u(t)];
            if (has(v[u(t - 251)])) out[u(t)] = 100.0 * less / 252.0;
        }
    } else if (name == "dd") {
        for (int t = 251; t < T; ++t) out[u(t)] = 100.0 * (1.0 - close[u(t)] / *std::max_element(close.begin() + t - 251, close.begin() + t + 1));
    } else if (name == "put25") {
#pragma omp parallel for schedule(dynamic, 16)
        for (int t = 0; t < T; ++t) {
            std::vector<const Expiry*> by;                                         // nearest to 30 days first; the first one that has both options decides
            for (const Expiry& e : c.expiries(t)) if (e.last - c.day[u(t)] >= 15) by.push_back(&e);
            std::stable_sort(by.begin(), by.end(), [&](const Expiry* a, const Expiry* b) { return std::abs(a->last - c.day[u(t)] - 30) < std::abs(b->last - c.day[u(t)] - 30); });
            for (std::size_t n = 0; n < by.size() && !has(out[u(t)]); ++n) {
                const auto near = [&](std::int64_t a, std::int64_t b, double want) {
                    double v = kNaN, gap = 0.1;
                    for (std::int64_t i = a; i < b; ++i) if (const double d = s.delta(by[n], i); std::fabs(d - want) < gap) { gap = std::fabs(d - want); v = s.sd(by[n], i); }
                    return v;
                };
                out[u(t)] = 100.0 * (near(by[n]->put, by[n]->end, -0.25) - near(by[n]->call, by[n]->put, 0.25)) / std::sqrt(s.at(by[n]).years);
            }
        }
        for (std::size_t t = 1; t < u(T); ++t) if (!has(out[t])) out[t] = out[t - 1];
    } else if (name == "wleft") {
        for (int t = 0; t < T; ++t) {
            const int day = c.day[u(t)], ym = c.date[u(t)] / 100, y = ym / 100, m = ym % 100;
            const int last = day - c.date[u(t)] % 100 + std::array{31, y % 4 == 0 && (y % 100 != 0 || y % 400 == 0) ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31}[u(m - 1)];
            int n = 0;
            for (int q = day + 1; q <= last; ++q) n += weekday(q) < 5;
            out[u(t)] = n;
        }
    } else if (name == "wd" || name == "left") {
        for (int t = 0; t < T; ++t) {
            const int next = t + 1 < T ? c.day[u(t) + 1] : c.day[u(t)] + (weekday(c.day[u(t)]) == 4 ? 3 : 1);
            if (name == "wd") { out[u(t)] = weekday(next) + 1; continue; }
            int n = 0;                                                             // trading days after t in the month, as far as the file goes
            for (int k = t + 1; k < T && c.date[u(k)] / 100 == c.date[u(t)] / 100; ++k) ++n;
            if (t + n + 1 < T) out[u(t)] = n;
        }
    } else throw std::runtime_error("no signal named " + name);
    return out;
}

}  // namespace cme::opt
