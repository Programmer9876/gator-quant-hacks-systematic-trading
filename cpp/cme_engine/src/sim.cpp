#include "sim.hpp"

#include <stdexcept>

#include "cache.hpp"

namespace cme {

void risk_shares(const Panel& p, const Derived& d, const Mat& f, int t, double* w) {
    std::vector<int> n(static_cast<std::size_t>(p.groups), 0);
    for (int j = 0; j < p.N; ++j) {
        w[j] = 0.0;
        if (d.live(t, j) == 1.0 && has(f(t, j))) ++n[static_cast<std::size_t>(p.group[static_cast<std::size_t>(j)])];
    }
    double total = 0.0;
    for (int g : n) total += std::sqrt(static_cast<double>(g));
    if (total <= 0.0) return;
    for (int j = 0; j < p.N; ++j) {
        if (d.live(t, j) != 1.0 || !has(f(t, j))) continue;
        const double m = n[static_cast<std::size_t>(p.group[static_cast<std::size_t>(j)])];
        w[j] = std::sqrt(m) / total / m;
    }
}

Correlation::Correlation(const Derived& d, double halflife) : d_(d), n_(d.z.N), q_(std::pow(0.5, 1.0 / halflife)) {
    const auto m = static_cast<std::size_t>(n_) * static_cast<std::size_t>(n_);
    ij_.assign(m, 0.0); ii_ = jj_ = w_ = ij_;
    seen_.assign(m, 0);
}

void Correlation::step(int t) {
    const double* z = d_.z.row(t);
    for (int i = 0; i < n_; ++i) {
        if (!has(z[i])) continue;
        const double a = clip(z[i], -4.0, 4.0);
        for (int j = 0; j < i; ++j) {
            if (!has(z[j])) continue;
            const double b = clip(z[j], -4.0, 4.0);
            const auto k = static_cast<std::size_t>(i) * static_cast<std::size_t>(n_) + static_cast<std::size_t>(j);
            ij_[k] = q_ * ij_[k] + a * b; ii_[k] = q_ * ii_[k] + a * a; jj_[k] = q_ * jj_[k] + b * b;
            ++seen_[k];
        }
    }
}

double Correlation::at(int i, int j) const {
    if (i == j) return 1.0;
    const auto k = static_cast<std::size_t>(std::max(i, j)) * static_cast<std::size_t>(n_) + static_cast<std::size_t>(std::min(i, j));
    return seen_[k] >= 60 && ii_[k] > 0.0 && jj_[k] > 0.0 ? ij_[k] / std::sqrt(ii_[k] * jj_[k]) : 0.0;
}

namespace {

// Cholesky factor of a symmetric positive definite matrix, in place. Only the lower triangle is stored, row after row.
double* row_of(Vec& L, std::size_t i) { return L.data() + i * (i + 1) / 2; }
const double* row_of(const Vec& L, std::size_t i) { return L.data() + i * (i + 1) / 2; }

void factorise(Vec& L, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        double* a = row_of(L, i);
        for (std::size_t j = 0; j <= i; ++j) {
            const double* b = row_of(L, j);
            double s = a[j];
            #pragma omp simd reduction(- : s)
            for (std::size_t k = 0; k < j; ++k) s -= a[k] * b[k];
            if (i != j) { a[j] = s / b[j]; continue; }
            if (!(s > 0.0)) throw std::runtime_error("simulate: correlation matrix is not positive definite (choose a larger --own)");
            a[i] = std::sqrt(s);
        }
    }
}

void solve_factorised(const Vec& L, Vec& x) {
    const std::size_t n = x.size();
    for (std::size_t i = 0; i < n; ++i) {
        const double* a = row_of(L, i);
        double s = x[i];
        #pragma omp simd reduction(- : s)
        for (std::size_t k = 0; k < i; ++k) s -= a[k] * x[k];
        x[i] = s / a[i];
    }
    for (std::size_t i = n; i-- > 0;) {
        const double* a = row_of(L, i);
        const double v = x[i] /= a[i];
        #pragma omp simd
        for (std::size_t k = 0; k < i; ++k) x[k] -= a[k] * v;
    }
}

Vec sizing_matrix(const Correlation& c, const std::vector<int>& who, double own) {
    Vec L;
    L.reserve(who.size() * (who.size() + 1) / 2);
    for (std::size_t a = 0; a < who.size(); ++a)
        for (std::size_t b = 0; b <= a; ++b) L.push_back(a == b ? 1.0 : (1.0 - own) * c.at(who[a], who[b]));
    return L;
}

}  // namespace

RiskModel::RiskModel(const Derived& d, double own, double halflife) : who_(static_cast<std::size_t>(d.z.T)), low_(static_cast<std::size_t>(d.z.T)) {
    Correlation c(d, halflife);
    for (int t = 0; t < d.z.T; ++t) {
        const auto u = static_cast<std::size_t>(t);
        c.step(t);
        for (int j = 0; j < d.z.N; ++j) if (d.live(t, j) == 1.0) who_[u].push_back(j);
        low_[u] = sizing_matrix(c, who_[u], own);
    }
    bool bad = false;                                  // an exception must not leave a parallel loop
    #pragma omp parallel for schedule(dynamic, 64) reduction(|| : bad)
    for (std::size_t t = 0; t < low_.size(); ++t) try { factorise(low_[t], who_[t].size()); } catch (const std::exception&) { bad = true; }
    if (bad) throw std::runtime_error("simulate: correlation matrix is not positive definite (choose a larger --own)");
}

void RiskModel::solve(int t, Vec& x) const { solve_factorised(low_[static_cast<std::size_t>(t)], x); }

namespace {

std::shared_ptr<const RiskModel> risk_model(const Derived& d, double own, double halflife) {
    const std::lock_guard<std::mutex> lock(d.cache->busy);
    auto& m = d.cache->model[{own, halflife}];
    if (!m) m = std::make_shared<const RiskModel>(d, own, halflife);
    return m;
}

const Mat& zone_width(const Panel& p, const Derived& d) {
    const std::lock_guard<std::mutex> lock(d.cache->busy);
    Mat& w = d.cache->width;
    if (w.T == 0) {
        Mat q(p.T, p.N);
        for (int t = 0; t < p.T; ++t)
            for (int j = 0; j < p.N; ++j)
                if (d.live(t, j) == 1.0)
                    q(t, j) = std::cbrt(trade_cost(p, j, p.date[static_cast<std::size_t>(t)]) / (0.0015 * d.sig(t, j) * p.mult[static_cast<std::size_t>(j)] * std::sqrt(kDaysPerYear)));
        w = std::move(q);
    }
    return w;
}

}  // namespace

void check_settings(const SimCfg& c) {
    if (!(c.capital > 0.0 && has(c.capital) && c.vol_target > 0.0 && has(c.vol_target))) throw std::runtime_error("the capital and the risk target must be above 0");
    if (c.lag < 0) throw std::runtime_error("a trade cannot come before its signal: the lag must be 0 or more");
    if (!(c.buffer >= 0.0 && has(c.buffer) && c.cost_mult >= 0.0 && has(c.cost_mult) && c.roll_spreads >= 0.0 && has(c.roll_spreads))) throw std::runtime_error("the no-trade zone and the costs must be 0 or more");
    if (!(c.own >= 0.0 && c.own <= 1.0 && c.corr_halflife > 0.0 && has(c.corr_halflife))) throw std::runtime_error("--own must lie between 0 and 1, --corr-halflife above 0");
    if (!(c.max_scale > 0.0 && c.scale_halflife > 0.0 && c.scale_min_obs > 0)) throw std::runtime_error("the settings of the scale must be above 0");
}

SimResult simulate(const Panel& p, const Derived& d, const Mat& f, const SimCfg& cfg, int first, int last) {
    const int T = p.T, N = p.N;
    if (f.T != T || f.N != N) throw std::runtime_error("simulate: the forecast table has the wrong shape");
    if (first < 0 || last > T || first > last) throw std::runtime_error("simulate: bad first or last day");
    check_settings(cfg);
    SimResult r;
    r.first = first; r.last = last;
    r.net.assign(static_cast<std::size_t>(T), 0.0); r.gross = r.cost = r.leverage = r.net;
    r.held = Mat(T, N, 0.0); r.pnl = Mat(T, N, 0.0);

    const double day_risk = cfg.vol_target / std::sqrt(kDaysPerYear);
    const double decay = std::pow(0.5, 1.0 / cfg.scale_halflife);
    // unit(t, j): the position before the final scale; avg(t, j): the same for an average forecast (sizes the no-trade zone)
    Mat unit(T, N, 0.0), avg(T, N, 0.0);
    Vec scale(static_cast<std::size_t>(T), 0.0), w(static_cast<std::size_t>(N));
    // Positions given in units of risk are believed at first (as if 30 days had shown exactly that risk): a rule that trades on eight
    // days a year would otherwise wait for years.
    double num = cfg.direct ? 30.0 * day_risk * day_risk : 0.0, den = cfg.direct ? 30.0 : 0.0;
    int obs = cfg.direct ? cfg.scale_min_obs : 0;
    // Correlation-aware sizing: the usual case (an opinion on every live market) takes the factorised equations from the cache.
    const std::shared_ptr<const RiskModel> model = cfg.own > 0.0 && !cfg.direct ? risk_model(d, cfg.own, cfg.corr_halflife) : nullptr;
    auto opinions = [&](int t) {
        std::vector<int> v;
        for (int j = 0; j < N; ++j) if (d.live(t, j) == 1.0 && has(f(t, j))) v.push_back(j);
        return v;
    };
    bool partial = false;
    for (int t = 0; model && t < T && !partial; ++t) for (int j : model->markets(t)) partial = partial || !has(f(t, j));
    std::unique_ptr<Correlation> corr = partial ? std::make_unique<Correlation>(d, cfg.corr_halflife) : nullptr;
    Vec usual(static_cast<std::size_t>(N), 0.0), usual_w = usual, x;        // past average of |x|: "an average position"
    const double keep = std::pow(0.5, 1.0 / 126.0);
    for (int t = 0; t < T; ++t) {
        // Profit today of the unscaled, cost-free strategy that trades with the same lag: this is what `scale` looks at.
        const int src = t - 1 - cfg.lag;
        if (src >= 0) {
            double u = 0.0;
            bool any = false;
            for (int j = 0; j < N; ++j) {
                const double q = unit(src, j);
                if (q != 0.0) { u += q * p.mult[static_cast<std::size_t>(j)] * p.chg(t, j); any = true; }
            }
            if (any) {
                u /= cfg.capital;
                num = decay * num + u * u;
                den = decay * den + 1.0;
                ++obs;
            }
        }
        if (obs >= cfg.scale_min_obs && num > 0.0) scale[static_cast<std::size_t>(t)] = std::min(cfg.max_scale, day_risk / std::sqrt(num / den));
        if (cfg.direct) {
            for (int j = 0; j < N; ++j) {
                if (d.live(t, j) != 1.0 || !has(f(t, j))) continue;
                const auto u = static_cast<std::size_t>(j);
                const double v = clip(f(t, j), -kDirectCap, kDirectCap) / kForecastAvg, one = cfg.capital * day_risk / (p.mult[u] * d.sig(t, j));
                if (v != 0.0) { usual[u] = keep * usual[u] + std::fabs(v); usual_w[u] = keep * usual_w[u] + 1.0; }      // over the days with a position
                unit(t, j) = one * v;
                avg(t, j) = usual_w[u] > 0.0 ? one * std::min(1.0, usual[u] / usual_w[u]) : 0.0;
            }
            continue;
        }
        if (cfg.own > 0.0) {
            if (corr) corr->step(t);
            const std::vector<int> who = corr ? opinions(t) : model->markets(t);
            const int n = static_cast<int>(who.size());
            if (n == 0) continue;
            x.resize(who.size());
            for (std::size_t a = 0; a < who.size(); ++a) x[a] = clip(f(t, who[a]), -kForecastCap, kForecastCap) / kForecastAvg;
            if (who.size() == model->markets(t).size()) model->solve(t, x);
            else { Vec L = sizing_matrix(*corr, who, cfg.own); factorise(L, who.size()); solve_factorised(L, x); }
            for (int a = 0; a < n; ++a) {
                const auto u = static_cast<std::size_t>(who[static_cast<std::size_t>(a)]);
                const double v = x[static_cast<std::size_t>(a)];
                usual[u] = keep * usual[u] + std::fabs(v); usual_w[u] = keep * usual_w[u] + 1.0;
                const double one = cfg.capital * day_risk / (std::sqrt(static_cast<double>(n)) * p.mult[u] * d.sig(t, static_cast<int>(u)));
                unit(t, static_cast<int>(u)) = one * v;
                avg(t, static_cast<int>(u)) = one * std::max(usual[u] / usual_w[u], 1e-9);
            }
            continue;
        }
        risk_shares(p, d, f, t, w.data());
        for (int j = 0; j < N; ++j) {
            if (w[static_cast<std::size_t>(j)] <= 0.0) continue;
            const double a = w[static_cast<std::size_t>(j)] * cfg.capital * day_risk / (p.mult[static_cast<std::size_t>(j)] * d.sig(t, j));
            avg(t, j) = a;
            unit(t, j) = a * clip(f(t, j), -kForecastCap, kForecastCap) / kForecastAvg;
        }
    }

    // Wanted position and the edges of the no-trade zone, decided on day src.
    const Mat* width = cfg.cost_buffer ? &zone_width(p, d) : nullptr;
    const double cost_root = std::cbrt(cfg.cost_mult);
    auto limits = [&](int src, int j, double& want, double& lo, double& hi) {
        double zone = cfg.buffer;
        if (width && !cfg.direct && avg(src, j) > 0.0) zone *= clip((*width)(src, j) * cost_root, 0.5, 5.0);
        const double k = scale[static_cast<std::size_t>(src)], slack = zone * avg(src, j) * k;
        want = unit(src, j) * k;
        lo = want - slack; hi = want + slack;
        if (cfg.whole_contracts) { lo = std::round(lo); hi = std::round(hi); }
    };

    Vec held(static_cast<std::size_t>(N), 0.0);
    double moved = 0.0, orders = 0.0;
    for (int t = first; t < last; ++t) {
        const auto ut = static_cast<std::size_t>(t);
        const double era = era_cost(p.date[ut]) * cfg.cost_mult;
        double gross = 0.0, cost = 0.0, lev = 0.0;
        const int src = t - cfg.lag;
        for (int j = 0; j < N; ++j) {
            const auto u = static_cast<std::size_t>(j);
            const double g = held[u] * p.mult[u] * p.chg(t, j);
            double c = 0.0;
            if (p.ok(t, j) == 1.0 && src >= 0) {
                double want, lo, hi;
                limits(src, j, want, lo, hi);
                const double k = scale[static_cast<std::size_t>(src)];
                const double now = held[u] < lo ? lo : held[u] > hi ? hi : held[u];
                const double size = std::fabs(now - held[u]);
                if (size > 0.0) {
                    c += size * (p.fee[u] + p.half_spread[u] * p.mult[u]) * era;
                    if (avg(src, j) * k > 0.0) moved += size / (avg(src, j) * k);
                    orders += 1.0;
                    held[u] = now;
                }
            }
            if (p.roll(t, j) == 1.0 && held[u] != 0.0) c += std::fabs(held[u]) * (2.0 * p.fee[u] + cfg.roll_spreads * p.half_spread[u] * p.mult[u]) * era;
            r.held(t, j) = held[u];
            r.pnl(t, j) = (g - c) / cfg.capital;
            gross += g; cost += c;
            if (held[u] != 0.0) lev += std::fabs(held[u] * p.price(t, j)) * p.mult[u];
        }
        r.gross[ut] = gross / cfg.capital; r.cost[ut] = cost / cfg.capital; r.net[ut] = (gross - cost) / cfg.capital;
        r.leverage[ut] = lev / cfg.capital;
    }
    const double years = std::max(1.0, static_cast<double>(last - first)) / kDaysPerYear;
    double live = 0.0;
    for (int t = first; t < last; ++t) for (int j = 0; j < N; ++j) live += avg(t, j) > 0.0;
    live /= std::max(1, last - first);
    r.turnover = live > 0.0 ? moved / years / live : 0.0;
    r.trades = orders / years;
    if (last == T && cfg.lag >= 1 && T - cfg.lag >= 0) {
        r.next_lo.assign(static_cast<std::size_t>(N), 0.0); r.next_hi = r.next_want = r.next_lo;
        for (int j = 0; j < N; ++j) limits(T - cfg.lag, j, r.next_want[static_cast<std::size_t>(j)], r.next_lo[static_cast<std::size_t>(j)], r.next_hi[static_cast<std::size_t>(j)]);
    }
    return r;
}

void scale_forecast(Mat& f, const Derived& d) {
    double sum = 0.0, n = 0.0;
    for (int t = 0; t < f.T; ++t) {
        for (int j = 0; j < f.N; ++j)
            if (d.live(t, j) == 1.0 && has(f(t, j))) { sum += std::fabs(f(t, j)); n += 1.0; }
        const double k = n >= 500.0 && sum > 0.0 ? kForecastAvg * n / sum : kNaN;
        for (int j = 0; j < f.N; ++j) f(t, j) = has(f(t, j)) && has(k) ? clip(f(t, j) * k, -kForecastCap, kForecastCap) : kNaN;
    }
}

}  // namespace cme
