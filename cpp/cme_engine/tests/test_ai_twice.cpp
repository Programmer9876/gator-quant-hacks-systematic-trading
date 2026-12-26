// test_ai_twice.cpp -- the inputs of the learners and the two linear traders once more, by plain loops from the text of ai.hpp and
// ai_linear.cpp. Whether a trader looks ahead is tested elsewhere; here: does it compute what it says?
#include "ai.hpp"
#include "check.hpp"

namespace cme::test {
namespace {

// Rows of a market with a quote.
std::vector<int> quotes(const Panel& p, int j) {
    std::vector<int> r;
    for (int t = 0; t < p.T; ++t) if (p.ok(t, j) == 1.0) r.push_back(t);
    return r;
}

// A raw signal the way every signal becomes a forecast: live markets only, average size 10.
Mat dressed(Mat f, const Ctx& c) {
    for (int t = 0; t < f.T; ++t) for (int j = 0; j < f.N; ++j) if (c.d.live(t, j) != 1.0) f(t, j) = kNaN;
    scale_forecast(f, c.d);
    return f;
}

Mat classic(const Ctx& c, const std::string& name) { return forecast(rule(name), c); }

// All two-month moves that began within a month of today's date in earlier years, as averages over 42 days, divided by 2800 days of doubt more.
Mat season(const Ctx& c) {
    Mat o(c.p.T, c.p.N);
    for (int j = 0; j < c.p.N; ++j) {
        const auto r = quotes(c.p, j);
        for (int k = 0; k < static_cast<int>(r.size()); ++k) {
            double moves = 0.0, days = 0.0;
            for (int back = 1;; ++back) {
                int seen = 0;                                   // quotes up to this date `back` years ago
                while (seen < static_cast<int>(r.size()) && c.p.date[static_cast<size_t>(r[static_cast<size_t>(seen)])] <= c.p.date[static_cast<size_t>(r[static_cast<size_t>(k)])] - 10000 * back) ++seen;
                if (seen < 21 || !has(c.d.cumz(r[static_cast<size_t>(seen - 21)], j))) break;
                if (seen - 21 + 84 > k) continue;
                double before = 0.0, after = 0.0;
                for (int i = seen - 21; i < seen + 21; ++i) { before += c.d.cumz(r[static_cast<size_t>(i)], j); after += c.d.cumz(r[static_cast<size_t>(i + 42)], j); }
                moves += (after - before) / 42.0; days += 63.0;
            }
            const int to = k + 1 < static_cast<int>(r.size()) ? r[static_cast<size_t>(k + 1)] : c.p.T;
            for (int t = r[static_cast<size_t>(k)]; t < to; ++t) o(t, j) = days > 0.0 ? moves / (days + 2800.0) : kNaN;
        }
    }
    return dressed(o, c);
}

// Average of the group's roll yields in risk units, each smoothed over 60 days.
Mat group_carry(const Ctx& c) {
    Mat own(c.p.T, c.p.N), o(c.p.T, c.p.N);
    for (int j = 0; j < c.p.N; ++j) {
        double num = 0.0, den = 0.0;
        for (int t = 0; t < c.p.T; ++t) {
            const double x = c.p.carry(t, j) / (c.d.sig(t, j) * std::sqrt(252.0));
            if (c.p.ok(t, j) == 1.0 && has(x) && c.d.sig(t, j) > 0.0) { num = num * 59.0 / 61.0 + std::min(5.0, std::max(-5.0, x)); den = den * 59.0 / 61.0 + 1.0; }
            own(t, j) = den > 0.0 ? num / den : kNaN;
        }
    }
    for (int t = 0; t < c.p.T; ++t) for (int j = 0; j < c.p.N; ++j) {
        double s = 0.0, n = 0.0;
        for (int i = 0; i < c.p.N; ++i) if (c.p.cls[static_cast<size_t>(i)] == c.p.cls[static_cast<size_t>(j)] && c.d.live(t, i) == 1.0 && has(own(t, i))) { s += own(t, i); n += 1.0; }
        o(t, j) = n > 0.0 ? s / n : kNaN;
    }
    return dressed(o, c);
}

Mat premium(const Ctx& c) {
    Mat o(c.p.T, c.p.N);
    for (int t = 0; t < c.p.T; ++t) for (int j = 0; j < c.p.N; ++j) if (c.p.cls[static_cast<size_t>(j)] != "RATES") o(t, j) = 1.0;
    return dressed(o, c);
}

// Solves a x = b by elimination with exchange of rows.
Vec eliminate(std::vector<Vec> a, Vec b) {
    const size_t n = b.size();
    for (size_t i = 0; i < n; ++i) {
        size_t m = i;
        for (size_t r = i; r < n; ++r) if (std::fabs(a[r][i]) > std::fabs(a[m][i])) m = r;
        std::swap(a[i], a[m]); std::swap(b[i], b[m]);
        for (size_t r = i + 1; r < n; ++r) {
            const double q = a[r][i] / a[i][i];
            for (size_t k = i; k < n; ++k) a[r][k] -= q * a[i][k];
            b[r] -= q * b[i];
        }
    }
    for (size_t i = n; i-- > 0;) { for (size_t k = i + 1; k < n; ++k) b[i] -= a[i][k] * b[k]; b[i] /= a[i][i]; }
    return b;
}

}  // namespace

void linear_traders_twice() {
    const Panel p = market(1800, 20000103, 41);
    const Derived d = derive(p);
    const Ctx c{p, d};
    const Features f = make_features(c);

    // The numbers about volatility and togetherness, and the flags of the groups.
    const auto now = static_cast<size_t>(f.column("vol_now")), rank = static_cast<size_t>(f.column("vol_rank")), all = static_cast<size_t>(f.column("togetherness")), mates = static_cast<size_t>(f.column("group_vol"));
    Mat wild(p.T, p.N), place(p.T, p.N);
    for (int j = 0; j < p.N; ++j) {
        double a = 0.0, an = 0.0, b = 0.0, bn = 0.0;
        Vec before;
        for (int t = 0; t < p.T; ++t) {
            if (t) { wild(t, j) = wild(t - 1, j); place(t, j) = place(t - 1, j); }
            if (p.ok(t, j) != 1.0) continue;
            if (has(d.z(t, j))) { const double q = d.z(t, j) * d.z(t, j); a = a * 19.0 / 21.0 + q; an = an * 19.0 / 21.0 + 1.0; b = b * 249.0 / 251.0 + q; bn = bn * 249.0 / 251.0 + 1.0; }
            wild(t, j) = bn > 0.0 ? clip(std::log(a / an / (b / bn)), -2.0, 2.0) : kNaN;
            const double v = d.sig(t, j) / std::fabs(p.price(t, j));
            if (!has(v)) continue;
            double less = 0.0;
            for (double x : before) less += x < v;
            place(t, j) = before.size() >= 250 ? 2.0 * less / static_cast<double>(before.size()) - 1.0 : kNaN;
            before.push_back(v);
        }
    }
    double num = 0.0, den = 0.0, gap_now = 0.0, gap_rank = 0.0, gap_all = 0.0, gap_mates = 0.0;
    int flags = 0;
    const auto worse = [](double& g, float x, double y) { g = has(static_cast<double>(x)) != has(y) ? INFINITY : has(y) ? std::max(g, std::fabs(static_cast<double>(x) - y)) : g; };
    for (int t = 0; t < p.T; ++t) {
        double sum = 0.0, size = 0.0;
        int n = 0;
        for (int j = 0; j < p.N; ++j) if (d.live(t, j) == 1.0 && has(d.z(t, j))) { sum += d.z(t, j); size += std::fabs(d.z(t, j)); ++n; }
        if (n >= 5) { num = 0.98 * num + sum * sum / n; den = 0.98 * den + size * size / n / n; }
        for (int j = 0; j < p.N; ++j) {
            if (d.live(t, j) != 1.0) continue;
            const float* x = f.at(t, j);
            double g = 0.0, m = 0.0;
            for (int i = 0; i < p.N; ++i) if (p.cls[static_cast<size_t>(i)] == p.cls[static_cast<size_t>(j)] && d.live(t, i) == 1.0 && has(wild(t, i))) { g += wild(t, i); m += 1.0; }
            worse(gap_now, x[now], wild(t, j)); worse(gap_rank, x[rank], place(t, j)); worse(gap_mates, x[mates], m > 0.0 ? g / m : 0.0);
            worse(gap_all, x[all], den > 0.0 ? clip(num / den - 1.5, -2.0, 4.0) : 0.0);
            for (const char* k : {"EQUITY", "RATES", "METALS"}) flags += x[static_cast<size_t>(f.column(std::string("is_") + k))] != (p.cls[static_cast<size_t>(j)] == k ? 1.0f : 0.0f);
        }
    }
    CHECK(gap_now < 1e-6 && gap_rank < 1e-6 && gap_all < 1e-6 && gap_mates < 1e-6 && flags == 0);

    // ridge: the normal equations of all finished examples, every day with the same total weight, and a penalty from a prior of 0.03.
    AgentCfg g;
    g.first_year = 2003;
    const Mat got = agent("ridge").trade(c, g);
    const int K = f.K, h = 21;
    double worst = 0.0;
    int spoken = 0;
    for (const Fold& s : yearly_folds(c, 2003)) {
        std::vector<Vec> a(static_cast<size_t>(K), Vec(static_cast<size_t>(K), 0.0));
        Vec b(static_cast<size_t>(K), 0.0);
        for (int t = 0; t + 1 + h <= s.fit; ++t) {
            std::map<std::string, double> mine;
            for (int j = 0; j < p.N; ++j) mine[p.cls[static_cast<size_t>(j)]] += d.live(t, j);
            double parts = 0.0;
            for (const auto& [k, n] : mine) parts += std::sqrt(n);
            for (int j = 0; j < p.N; ++j) {
                if (d.live(t, j) != 1.0) continue;
                double y = 0.0;
                for (int q = t + 2; q <= t + 1 + h; ++q) y += p.chg(q, j);                 // traded a day later, held for 21 days
                y = clip(y / (d.sig(t, j) * std::sqrt(21.0)), -4.0, 4.0);
                const double w = 1.0 / std::sqrt(mine[p.cls[static_cast<size_t>(j)]]) / parts;
                const auto x = [&](int k) { const double v = f.at(t, j)[k]; return has(v) ? v : 0.0; };
                for (int k = 0; k < K; ++k) { b[static_cast<size_t>(k)] += w * x(k) * y; for (int q = 0; q < K; ++q) a[static_cast<size_t>(k)][static_cast<size_t>(q)] += w * x(k) * x(q); }
            }
        }
        for (size_t k = 0; k < a.size(); ++k) a[k][k] += 2.1 / 0.0009;
        const Vec beta = eliminate(a, b);
        for (int t = s.from; t < s.to; ++t) for (int j = 0; j < p.N; ++j) {
            CHECK(has(got(t, j)) == (d.live(t, j) == 1.0));
            if (!has(got(t, j))) continue;
            double v = 0.0;
            for (int k = 0; k < K; ++k) if (const double x = f.at(t, j)[k]; has(x)) v += beta[static_cast<size_t>(k)] * x;
            worst = std::max(worst, std::fabs(got(t, j) - v)); spoken += std::fabs(v) > 1e-3;
        }
    }
    CHECK(worst < 1e-9 && spoken > 5000);

    // linear: twelve ideas; the speeds of an idea are averaged first, seven ideas count in full and five by half.
    const auto from = [&](const std::vector<std::string>& names) { std::vector<Mat> m; for (const auto& n : names) m.push_back(classic(c, n)); return m; };
    std::vector<std::pair<double, std::vector<Mat>>> ideas;
    ideas.push_back({1.0, from({"ewmac_8", "ewmac_16", "ewmac_32", "ewmac_64", "breakout_40", "breakout_80", "breakout_160"})});
    ideas.push_back({1.0, from({"carry_5", "carry_20", "carry_60", "carry_120"})});
    ideas.push_back({1.0, from({"xsmom_126", "xsmom_12_1", "carry_rel_60"})});
    for (const char* n : {"group_trend_32", "skew_250", "value_rel_5y"}) ideas.push_back({1.0, from({n})});
    ideas.push_back({1.0, {season(c)}});
    ideas.push_back({0.5, from({"carry_change_60", "carry_change_250"})});
    ideas.push_back({0.5, from({"accel_16", "accel_32", "accel_64"})});
    ideas.push_back({0.5, from({"cross_asset"})});
    ideas.push_back({0.5, {group_carry(c)}});
    ideas.push_back({0.5, {premium(c)}});
    Mat want(p.T, p.N, 0.0);
    for (const auto& [weight, parts] : ideas) {
        Mat view(p.T, p.N);
        for (size_t i = 0; i < view.a.size(); ++i) {
            double s = 0.0, n = 0.0;
            for (const Mat& m : parts) if (has(m.a[i])) { s += m.a[i]; n += 1.0; }
            if (n > 0.0) view.a[i] = s / n;
        }
        scale_forecast(view, d);
        for (size_t i = 0; i < view.a.size(); ++i) if (has(view.a[i])) want.a[i] += weight * view.a[i];
    }
    const Mat lin = agent("linear").trade(c, g);
    worst = 0.0; spoken = 0;
    for (int t = 0; t < p.T; ++t) for (int j = 0; j < p.N; ++j) {
        const bool open = t >= p.row_from(20030101) && d.live(t, j) == 1.0;
        CHECK(has(lin(t, j)) == open);
        if (open) { worst = std::max(worst, std::fabs(lin(t, j) - want(t, j))); ++spoken; }
    }
    CHECK(worst < 1e-8 && spoken > 5000);
}

}  // namespace cme::test
