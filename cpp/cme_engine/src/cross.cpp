#include "cross.hpp"

#include "opt_math.hpp"

namespace cme {

using std::size_t;

namespace {
constexpr int kCarryAge = 130;          // a roll yield counts for half a year of quotes, as in rules_carry.cpp
}

Basket make_basket(const Ctx& c, const BasketSpec& b) {
    Basket q;
    const size_t L = b.leg.size();
    for (const auto& x : b.leg) q.leg.push_back(c.p.find(x));
    for (int j : q.leg) if (j < 0) { q.leg.clear(); return q; }
    Line& s = q.s;
    s.j = -1;
    Vec moved(L, 0.0), roll(L, kNaN), units, last;
    std::vector<int> age(L, kCarryAge + 1);
    double fast = 0.0, slow = 0.0, sig = kNaN, adj = 0.0, cz = 0.0;
    int n = 0;
    for (int t = 0; t < c.p.T; ++t) {
        bool all = true;
        for (size_t k = 0; k < L; ++k) {
            const int j = q.leg[k];
            moved[k] += c.p.chg(t, j);
            all = all && c.p.ok(t, j) == 1.0 && has(c.d.sig(t, j)) && c.d.sig(t, j) > 0.0 && (b.ratio != Ratio::Value || c.p.price(t, j) > 0.0);
            if (c.p.ok(t, j) == 1.0) { if (has(c.p.carry(t, j))) { roll[k] = c.p.carry(t, j); age[k] = 0; } else ++age[k]; }
        }
        if (!all) continue;
        double value = 0.0, gain = 0.0, earn = 0.0;
        units.assign(L, 0.0);
        for (size_t k = 0; k < L; ++k) {
            const int j = q.leg[k];
            const double m = c.p.mult[static_cast<size_t>(j)];
            units[k] = b.ratio == Ratio::Contracts ? b.n[k] : b.n[k] / (m * (b.ratio == Ratio::Value ? c.p.price(t, j) : c.d.sig(t, j)));
            value += units[k] * m * c.p.price(t, j);
            earn += age[k] <= kCarryAge ? units[k] * m * roll[k] : kNaN;
            if (!last.empty()) gain += last[k] * m * moved[k];
        }
        std::fill(moved.begin(), moved.end(), 0.0);
        double z = kNaN;
        if (!last.empty()) {
            adj += gain;
            if (has(sig) && sig > 0.0) { z = clip(gain / sig, -kMoveCap, kMoveCap); cz += z; }
            ++n;
            fast += std::max(2.0 / (kVolFastSpan + 1.0), 1.0 / n) * (gain * gain - fast);
            slow += std::max(2.0 / (kVolSlowSpan + 1.0), 1.0 / n) * (gain * gain - slow);
            if (n >= kVolMinObs) sig = (1.0 - kVolSlowShare) * std::sqrt(fast) + kVolSlowShare * std::sqrt(slow);
        }
        last = units;
        s.t.push_back(t);
        q.n.push_back(units);
        s.price.push_back(value); s.chg.push_back(gain); s.adj.push_back(adj); s.sig.push_back(sig); s.z.push_back(z);
        s.cumz.push_back(n > kVolMinObs ? cz : kNaN);
        s.carry.push_back(has(earn) && has(sig) && sig > 0.0 ? clip(earn / (sig * std::sqrt(kDaysPerYear)), -5.0, 5.0) : kNaN);
    }
    s.n = static_cast<int>(s.t.size());
    return q;
}

// For a path of independent steps of size one, the average size of fast minus slow average is sqrt(fast / 16) / 0.375 (Carver's table).
Vec trend_units(const Vec& path, int fast) {
    const Vec a = ema(path, fast), b = ema(path, 4.0 * fast);
    Vec y(path.size(), kNaN);
    int n = 0;
    for (size_t k = 0; k < y.size(); ++k) { n += has(path[k]); if (n >= 4 * fast) y[k] = 0.375 * std::sqrt(16.0 / fast) * (a[k] - b[k]); }
    return y;
}

Vec zscore(const Vec& path, int days) {
    const Vec m = sma(path, days), s = stdev(path, days);
    Vec y(path.size(), kNaN);
    for (size_t k = 0; k < y.size(); ++k) if (has(s[k]) && s[k] > 0.0) y[k] = (path[k] - m[k]) / s[k];
    return y;
}

Vec carry_units(const Line& s, int span) {
    Vec x(s.carry.size(), kNaN);
    double last = kNaN;
    int age = kCarryAge + 1;
    for (size_t k = 0; k < x.size(); ++k) {
        if (has(s.carry[k])) { last = s.carry[k]; age = 0; } else ++age;
        if (age <= kCarryAge) x[k] = last;
    }
    Vec y = ema(x, span);
    for (size_t k = 0; k < y.size(); ++k) if (!has(x[k])) y[k] = kNaN;
    return y;
}

Vec by_row(const Ctx& c, const Line& s, const Vec& y, int age) {
    Vec r(static_cast<size_t>(c.p.T), kNaN);
    for (size_t k = 0; k < y.size(); ++k) {
        const int to = std::min(k + 1 < y.size() ? s.t[k + 1] : c.p.T, s.t[k] + age + 1);
        for (int t = s.t[k]; t < to; ++t) r[static_cast<size_t>(t)] = y[k];
    }
    return r;
}

Vec gauge(const Ctx& c, const std::string& sym) {
    const int j = c.p.find(sym);
    if (j < 0) return Vec(static_cast<size_t>(c.p.T), kNaN);
    const Line& s = line_of(c, j);
    return by_row(c, s, s.price);
}

void Book::put(int t, int j, double units) {
    if (units != 0.0) o_(t, j) = (has(o_(t, j)) ? o_(t, j) : 0.0) + units;
}

void Book::basket(const Basket& b, const Vec& want, double share, double slack) {
    const size_t L = b.leg.size();
    if (!L) return;
    Vec held(L, 0.0);                                    // contracts per dollar of daily risk
    double units = 0.0;                                  // baskets per dollar of daily risk
    for (size_t k = 0; k < want.size(); ++k) {
        const int from = b.s.t[k], to = std::min(k + 1 < want.size() ? b.s.t[k + 1] : c_.p.T, from + kLiveMaxAge + 1);
        bool live = has(want[k]) && has(b.s.sig[k]) && b.s.sig[k] > 0.0;
        for (int j : b.leg) live = live && c_.d.live(from, j) == 1.0;
        const double w = live ? want[k] : 0.0, now = has(b.s.sig[k]) ? units * b.s.sig[k] : 0.0;
        if (w == 0.0) { units = 0.0; std::fill(held.begin(), held.end(), 0.0); }
        else if (now == 0.0 || (w > 0.0) != (now > 0.0) || std::fabs(w - now) > slack) {
            units = w / b.s.sig[k];
            for (size_t i = 0; i < L; ++i) held[i] = units * b.n[k][i];
        }
        if (units == 0.0) continue;
        for (int t = from; t < to; ++t) for (size_t i = 0; i < L; ++i) put(t, b.leg[i], share * held[i] * c_.p.mult[static_cast<size_t>(b.leg[i])] * c_.d.sig(t, b.leg[i]));
    }
}

void Book::market(const std::string& sym, const Vec& want, double share) {
    const int j = c_.p.find(sym);
    if (j < 0) return;
    for (int t = 0; t < c_.p.T; ++t) if (has(want[static_cast<size_t>(t)])) put(t, j, share * want[static_cast<size_t>(t)]);
}

Vec shares(const std::vector<BasketSpec>& list) {
    Vec w;
    for (const auto& a : list) {
        double m = 0.0;
        for (const auto& b : list) m += a.group == b.group;
        w.push_back(1.0 / std::sqrt(m));                 // square root of the group's number, shared by its members
    }
    double total = 0.0;
    for (double x : w) total += x;
    for (double& x : w) x /= total;
    return w;
}

// ---------------------------------------------------------------- calendar

int weekdays_after(int date, int n) {
    int s = opt::serial(date);
    while (n > 0) if (opt::weekday(++s) < 5) --n;
    return opt::yyyymmdd(s);
}

int nth_weekday(int year, int month, int day, int n) {
    const int first = opt::serial(year * 10000 + month * 100 + 1);
    return opt::yyyymmdd(first + (day - opt::weekday(first) + 7) % 7 + 7 * (n - 1));
}

int weekday_number(int date) {
    const int s = opt::serial(date), first = opt::serial(date / 100 * 100 + 1);
    int n = 0;
    for (int q = first; q <= s; ++q) n += opt::weekday(q) < 5;
    return n;
}

int weekdays_between(int from, int to) {
    if (to < from) return -weekdays_between(to, from);
    int n = 0;
    for (int q = opt::serial(from) + 1; q <= opt::serial(to); ++q) n += opt::weekday(q) < 5;
    return n;
}

}  // namespace cme
