#include "rules.hpp"

#include <deque>
#include <stdexcept>

namespace cme {

Line line_of(const Ctx& c, int j) {
    Line s;
    s.j = j;
    for (int t = 0; t < c.p.T; ++t) {
        if (c.p.ok(t, j) != 1.0) continue;
        const double sig = c.d.sig(t, j), ca = c.p.carry(t, j);
        s.t.push_back(t);
        s.price.push_back(c.p.price(t, j));
        s.adj.push_back(c.d.adj(t, j));
        s.chg.push_back(s.n == 0 ? 0.0 : c.p.chg(t, j));
        s.sig.push_back(sig);
        s.z.push_back(c.d.z(t, j));
        s.cumz.push_back(c.d.cumz(t, j));
        s.carry.push_back(has(ca) && has(sig) && sig > 0.0 ? clip(ca / (sig * std::sqrt(kDaysPerYear)), -5.0, 5.0) : kNaN);
        ++s.n;
    }
    return s;
}

void per_market(const Ctx& c, Mat& out, const std::function<void(const Line&, Vec&)>& f) {
    #pragma omp parallel for schedule(dynamic)
    for (int j = 0; j < c.p.N; ++j) {
        const Line s = line_of(c, j);
        Vec y(static_cast<std::size_t>(s.n), kNaN);
        if (s.n) f(s, y);
        for (int k = 0; k < s.n; ++k) {
            const int to = k + 1 < s.n ? s.t[static_cast<std::size_t>(k + 1)] : c.p.T;
            for (int t = s.t[static_cast<std::size_t>(k)]; t < to; ++t) out(t, j) = y[static_cast<std::size_t>(k)];
        }
    }
}

Vec ema(const Vec& x, double span) {
    Vec y(x.size(), kNaN);
    const double q = 1.0 - 2.0 / (span + 1.0);
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (has(x[i])) { num = q * num + x[i]; den = q * den + 1.0; }
        if (den > 0.0) y[i] = num / den;
    }
    return y;
}

Vec sma(const Vec& x, int n) {
    Vec y(x.size(), kNaN);
    // Recomputed from scratch at every step on purpose: a running sum would carry rounding errors (and one NaN) forever.
    for (std::size_t i = static_cast<std::size_t>(n) - 1; i < x.size(); ++i) {
        double s = 0.0;
        for (std::size_t k = i + 1 - static_cast<std::size_t>(n); k <= i; ++k) s += x[k];
        y[i] = s / n;
    }
    return y;
}

Vec stdev(const Vec& x, int n) {
    Vec y(x.size(), kNaN);
    const Vec m = sma(x, n);
    for (std::size_t i = static_cast<std::size_t>(n) - 1; i < x.size(); ++i) {
        double s = 0.0;
        for (std::size_t k = i + 1 - static_cast<std::size_t>(n); k <= i; ++k) s += (x[k] - m[i]) * (x[k] - m[i]);
        y[i] = std::sqrt(s / (n - 1));
    }
    return y;
}

namespace {
template <class Worse> Vec moving_extreme(const Vec& x, int n, Worse worse) {
    Vec y(x.size(), kNaN);
    std::deque<std::size_t> q;
    for (std::size_t i = 0; i < x.size(); ++i) {
        while (!q.empty() && worse(x[q.back()], x[i])) q.pop_back();
        q.push_back(i);
        if (q.front() + static_cast<std::size_t>(n) <= i) q.pop_front();
        if (i + 1 >= static_cast<std::size_t>(n)) y[i] = x[q.front()];
    }
    return y;
}
}  // namespace

Vec moving_max(const Vec& x, int n) { return moving_extreme(x, n, [](double a, double b) { return a <= b; }); }
Vec moving_min(const Vec& x, int n) { return moving_extreme(x, n, [](double a, double b) { return a >= b; }); }

Vec rsi(const Vec& c, int n) {
    Vec y(c.size(), kNaN);
    double up = 0.0, dn = 0.0;
    for (std::size_t i = 1; i < c.size(); ++i) {
        const double u = std::max(c[i], 0.0), v = std::max(-c[i], 0.0), k = static_cast<double>(std::min(i, static_cast<std::size_t>(n)));
        up += (u - up) / k; dn += (v - dn) / k;
        if (i >= static_cast<std::size_t>(n)) y[i] = up + dn > 0.0 ? 100.0 * up / (up + dn) : 50.0;
    }
    return y;
}

void minus_group_mean(const Ctx& c, Mat& m, int min_markets) {
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < m.T; ++t) {
        for (int g = 0; g < c.p.groups; ++g) {
            double s = 0.0;
            int n = 0;
            for (int j = 0; j < m.N; ++j)
                if (c.p.group[static_cast<std::size_t>(j)] == g && c.d.live(t, j) == 1.0 && has(m(t, j))) { s += m(t, j); ++n; }
            for (int j = 0; j < m.N; ++j)
                if (c.p.group[static_cast<std::size_t>(j)] == g) m(t, j) = n >= min_markets && has(m(t, j)) ? m(t, j) - s / n : kNaN;
        }
    }
}

Mat forecast(const Rule& r, const Ctx& c) {
    Mat f(c.p.T, c.p.N);
    r.raw(c, f);
    for (std::size_t i = 0; i < f.a.size(); ++i) if (c.d.live.a[i] != 1.0) f.a[i] = kNaN;
    scale_forecast(f, c.d);
    return f;
}

Mat blend(const std::vector<const Mat*>& parts, const Ctx& c, const std::vector<double>& weights) {
    Mat f(c.p.T, c.p.N);
    for (std::size_t i = 0; i < f.a.size(); ++i) {
        double s = 0.0, w = 0.0;
        for (std::size_t k = 0; k < parts.size(); ++k) {
            const double v = parts[k]->a[i], q = weights.empty() ? 1.0 : weights[k];
            if (has(v) && q > 0.0) { s += q * v; w += q; }
        }
        if (w > 0.0) f.a[i] = s / w;
    }
    scale_forecast(f, c.d);
    return f;
}

const std::vector<Rule>& all_rules() {
    static const std::vector<Rule> list = [] {
        std::vector<Rule> r;
        r.push_back({"long_only", "benchmark", "always long, equal risk (risk parity); not a skill, the bar to beat",
                     [](const Ctx&, Mat& o) { std::fill(o.a.begin(), o.a.end(), 1.0); }});
        add_trend_rules(r); add_carry_rules(r); add_cross_rules(r); add_reversal_rules(r); add_calendar_rules(r); add_pair_rules(r);
        add_combo_rules(r);
        return r;
    }();
    return list;
}

const Rule& rule(const std::string& name) {
    for (const auto& r : all_rules()) if (r.name == name) return r;
    throw std::runtime_error("unknown rule: " + name);
}

}  // namespace cme
