#include "stats.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>

#include "rng.hpp"

namespace cme {
namespace {

const double kRootYear = std::sqrt(kDaysPerYear);

// Is there any risk at all? The variance of a constant series is not exactly zero: rounding leaves about 1e-32 x its squared mean, and
// dividing by that gives Sharpe ratios of 1e16.
bool moves(double variance, double mean) { return variance > 1e-12 * mean * mean; }

double mean_of(const double* x, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += x[i];
    return n > 0 ? s / n : kNaN;
}

// Fills idx with one stationary-bootstrap resample of 0..n-1 (blocks wrap around the end).
void resample(std::vector<int>& idx, Rng& r, double block) {
    const int n = static_cast<int>(idx.size());
    const double p = 1.0 / block;
    int at = r.below(n);
    for (int i = 0; i < n; ++i) {
        idx[static_cast<std::size_t>(i)] = at;
        at = r.uniform() < p ? r.below(n) : (at + 1 == n ? 0 : at + 1);
    }
}

double sharpe_at(const double* x, const std::vector<int>& idx) {
    double s = 0.0, q = 0.0;
    for (int i : idx) { s += x[i]; q += x[i] * x[i]; }
    const double n = static_cast<double>(idx.size()), m = s / n, v = (q - n * m * m) / (n - 1.0);
    return moves(v, m) ? m / std::sqrt(v) * kRootYear : 0.0;
}

// Mean of every column of x and the standard deviation of sqrt(days) x mean that the stationary bootstrap itself implies
// (Politis & Romano 1994). Without any risk it is infinite: such a column has the t-value 0 and never wins, as its Sharpe ratio is 0.
void block_moments(const Mat& x, double block, Vec& m, Vec& sd) {
    const int T = x.T, K = x.N;
    m.assign(static_cast<std::size_t>(K), 0.0); sd = m;
    #pragma omp parallel for schedule(static)
    for (int k = 0; k < K; ++k) {
        Vec c(static_cast<std::size_t>(T));
        for (int t = 0; t < T; ++t) c[static_cast<std::size_t>(t)] = x(t, k);
        const double mu = mean_of(c.data(), T), q = 1.0 / block;
        for (double& v : c) v -= mu;
        double v = 0.0;
        for (double e : c) v += e * e;
        v /= T;
        const bool risk = !has(v) || moves(v, mu);
        const int L = std::min(T - 1, static_cast<int>(8.0 * block));
        for (int l = 1; l <= L; ++l) {
            double g = 0.0;
            for (int i = l; i < T; ++i) g += c[static_cast<std::size_t>(i)] * c[static_cast<std::size_t>(i - l)];
            const double kern = (1.0 - static_cast<double>(l) / T) * std::pow(1.0 - q, l) + static_cast<double>(l) / T * std::pow(1.0 - q, T - l);
            v += 2.0 * kern * g / T;
        }
        m[static_cast<std::size_t>(k)] = mu;
        sd[static_cast<std::size_t>(k)] = risk ? std::sqrt(std::max(v, 1e-300)) : INFINITY;
    }
}

double quantile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    const double k = p * (static_cast<double>(v.size()) - 1.0);
    const auto i = static_cast<std::size_t>(k);
    return i + 1 < v.size() ? v[i] + (k - static_cast<double>(i)) * (v[i + 1] - v[i]) : v.back();
}

}  // namespace

double norm_cdf(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }

double norm_inv(double p) {  // bisection on norm_cdf is exact enough and has no magic constants
    if (!(p > 0.0 && p < 1.0)) return kNaN;
    double lo = -40.0, hi = 40.0;
    for (int i = 0; i < 200; ++i) { const double m = 0.5 * (lo + hi); (norm_cdf(m) < p ? lo : hi) = m; }
    return 0.5 * (lo + hi);
}

double sharpe(const double* x, int n) {
    if (n < 2) return kNaN;
    const double m = mean_of(x, n);
    double v = 0.0;
    for (int i = 0; i < n; ++i) v += (x[i] - m) * (x[i] - m);
    v /= n - 1;
    if (!has(v)) return kNaN;
    return moves(v, m) ? m / std::sqrt(v) * kRootYear : 0.0;
}

Perf perf(const double* x, int n) {
    Perf p;
    p.days = n;
    if (n < 2) return p;
    const double m = mean_of(x, n);
    if (!has(m)) return p;
    double s2 = 0.0, s3 = 0.0, s4 = 0.0, top = 0.0, sum = 0.0;
    p.max_dd = 0.0; p.worst_day = x[0];
    for (int i = 0; i < n; ++i) {
        const double e = x[i] - m;
        s2 += e * e; s3 += e * e * e; s4 += e * e * e * e;
        sum += x[i]; top = std::max(top, sum);
        p.max_dd = std::max(p.max_dd, top - sum);
        p.worst_day = std::min(p.worst_day, x[i]);
    }
    const double sd = std::sqrt(s2 / (n - 1)), sp = std::sqrt(s2 / n);
    p.mean = m * kDaysPerYear; p.vol = sd * kRootYear;
    if (!moves(sd * sd, m)) { p.sharpe = 0.0; p.t_stat = 0.0; p.skew = 0.0; p.kurt = 3.0; p.good_months = 0.0; return p; }
    p.sharpe = m / sd * kRootYear;
    p.skew = s3 / n / (sp * sp * sp);
    p.kurt = s4 / n / (sp * sp * sp * sp);
    // Newey-West with the usual automatic number of lags
    const int L = std::min(n - 1, static_cast<int>(std::floor(4.0 * std::pow(n / 100.0, 2.0 / 9.0))));
    double lrv = s2 / n;
    for (int k = 1; k <= L; ++k) {
        double g = 0.0;
        for (int i = k; i < n; ++i) g += (x[i] - m) * (x[i - k] - m);
        lrv += 2.0 * (1.0 - k / (L + 1.0)) * g / n;
    }
    p.t_stat = lrv > 0.0 ? m / std::sqrt(lrv / n) : kNaN;
    int months = 0, good = 0;
    for (int i = 0; i + 21 <= n; i += 21) {
        double s = 0.0;
        for (int k = 0; k < 21; ++k) s += x[i + k];
        ++months; good += s > 0.0;
    }
    p.good_months = months ? static_cast<double>(good) / months : kNaN;
    return p;
}

double prob_sharpe(const Perf& p, double sr0) {
    const double s = p.sharpe / kRootYear, s0 = sr0 / kRootYear;
    const double v = 1.0 - p.skew * s + (p.kurt - 1.0) / 4.0 * s * s;
    return v > 0.0 && p.days > 1 ? norm_cdf((s - s0) * std::sqrt((p.days - 1.0) / v)) : kNaN;
}

double lucky_sharpe(double sd, double n) {
    if (!(n > 1.0)) return 0.0;
    constexpr double kEuler = 0.57721566490153286;
    return sd * ((1.0 - kEuler) * norm_inv(1.0 - 1.0 / n) + kEuler * norm_inv(1.0 - 1.0 / (n * std::exp(1.0))));
}

Boot boot_sharpe(const double* x, int n, int reps, double block, std::uint64_t seed) {
    Boot b;
    if (n < 20 || reps < 10) return b;
    const double m = mean_of(x, n), s = sharpe(x, n);
    if (!has(s)) { b.p_zero = 1.0; return b; }
    Vec c(static_cast<std::size_t>(n)), dist(static_cast<std::size_t>(reps)), zero(static_cast<std::size_t>(reps));
    for (int i = 0; i < n; ++i) c[static_cast<std::size_t>(i)] = x[i] - m;
    #pragma omp parallel
    {
        std::vector<int> idx(static_cast<std::size_t>(n));
        #pragma omp for schedule(static)
        for (int k = 0; k < reps; ++k) {
            Rng r(seed, static_cast<std::uint64_t>(k));
            resample(idx, r, block);
            dist[static_cast<std::size_t>(k)] = sharpe_at(x, idx);
            zero[static_cast<std::size_t>(k)] = sharpe_at(c.data(), idx);
        }
    }
    int ge = 0;
    for (double z : zero) ge += z >= s;
    b.lo = quantile(dist, 0.025); b.mid = quantile(dist, 0.5); b.hi = quantile(dist, 0.975);
    b.p_zero = (1.0 + ge) / (1.0 + reps);
    return b;
}

BootDiff boot_sharpe_diff(const double* a, const double* b, int n, int reps, double block, std::uint64_t seed) {
    BootDiff o;
    if (n < 20 || reps < 10) return o;
    o.diff = sharpe(a, n) - sharpe(b, n);
    if (!has(o.diff)) { o.p = 1.0; return o; }
    Vec dist(static_cast<std::size_t>(reps));
    #pragma omp parallel
    {
        std::vector<int> idx(static_cast<std::size_t>(n));
        #pragma omp for schedule(static)
        for (int k = 0; k < reps; ++k) {
            Rng r(seed, static_cast<std::uint64_t>(k));
            resample(idx, r, block);
            dist[static_cast<std::size_t>(k)] = sharpe_at(a, idx) - sharpe_at(b, idx);
        }
    }
    int ge = 0;
    for (double v : dist) ge += v - o.diff >= o.diff;     // the distribution shifted so that "no difference" holds
    const double mid = mean_of(dist.data(), reps);
    double sq = 0.0;
    for (double v : dist) sq += (v - mid) * (v - mid);
    o.se = std::sqrt(sq / (reps - 1));
    o.lo = quantile(dist, 0.025); o.hi = quantile(dist, 0.975);
    o.p = (1.0 + ge) / (1.0 + reps);
    return o;
}

double spa_pvalue(const Mat& x, int reps, double block, std::uint64_t seed) {
    const int T = x.T, K = x.N;
    if (T < 20 || K < 1) return kNaN;
    Vec m, sd, shift(static_cast<std::size_t>(K), 0.0);
    block_moments(x, block, m, sd);
    double stat = 0.0;
    const double root = std::sqrt(static_cast<double>(T)), edge = std::sqrt(2.0 * std::log(std::log(static_cast<double>(T))));
    for (int k = 0; k < K; ++k) {
        const auto u = static_cast<std::size_t>(k);
        const double t = root * m[u] / sd[u];
        stat = std::max(stat, t);
        shift[u] = t >= -edge ? m[u] : 0.0;     // hopeless strategies do not count as competitors ("consistent" version)
    }
    Vec top(static_cast<std::size_t>(reps));
    #pragma omp parallel
    {
        std::vector<int> idx(static_cast<std::size_t>(T));
        Vec sum(static_cast<std::size_t>(K));
        #pragma omp for schedule(static)
        for (int b = 0; b < reps; ++b) {
            Rng r(seed, static_cast<std::uint64_t>(b));
            resample(idx, r, block);
            std::fill(sum.begin(), sum.end(), 0.0);
            for (int i : idx) { const double* q = x.row(i); for (int k = 0; k < K; ++k) sum[static_cast<std::size_t>(k)] += q[k]; }
            double best = 0.0;
            for (int k = 0; k < K; ++k) { const auto u = static_cast<std::size_t>(k); best = std::max(best, root * (sum[u] / T - shift[u]) / sd[u]); }
            top[static_cast<std::size_t>(b)] = best;
        }
    }
    int ge = 0;
    for (double v : top) ge += v >= stat;
    return (1.0 + ge) / (1.0 + reps);
}

Vec stepdown_pvalues(const Mat& x, int reps, double block, std::uint64_t seed) {
    const int T = x.T, K = x.N;
    const auto uk = static_cast<std::size_t>(K);
    Vec p(uk, kNaN), m, sd, t(uk);
    if (T < 20 || K < 1) return p;
    block_moments(x, block, m, sd);
    const double root = std::sqrt(static_cast<double>(T));
    for (std::size_t k = 0; k < uk; ++k) t[k] = has(m[k]) ? root * m[k] / sd[k] : -INFINITY;     // a gap: last place, p = 1
    std::vector<std::size_t> order(uk);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return t[a] > t[b]; });
    // How often is the best of the strategies ranked i and below, all without an edge, as good as number i?
    std::vector<int> count(uk, 0);
    #pragma omp parallel
    {
        std::vector<int> idx(static_cast<std::size_t>(T)), mine(uk, 0);
        Vec sum(uk);
        #pragma omp for schedule(static)
        for (int b = 0; b < reps; ++b) {
            Rng r(seed, static_cast<std::uint64_t>(b));
            resample(idx, r, block);
            std::fill(sum.begin(), sum.end(), 0.0);
            for (int i : idx) { const double* q = x.row(i); for (std::size_t k = 0; k < uk; ++k) sum[k] += q[k]; }
            double best = -1e300;
            for (std::size_t i = uk; i-- > 0;) {
                const std::size_t k = order[i];
                best = std::max(best, root * (sum[k] / T - m[k]) / sd[k]);
                mine[i] += best >= t[k];
            }
        }
        #pragma omp critical
        for (std::size_t i = 0; i < uk; ++i) count[i] += mine[i];
    }
    double worst = 0.0;
    for (std::size_t i = 0; i < uk; ++i) p[order[i]] = worst = std::max(worst, (1.0 + count[i]) / (1.0 + reps));
    return p;
}

Pbo pbo_cscv(const Mat& x, int S) {
    if (S < 4 || S % 2 || S > 20 || x.N < 2 || x.T < 2 * S) throw std::runtime_error("pbo: bad settings");
    if (!std::all_of(x.a.begin(), x.a.end(), has)) throw std::runtime_error("pbo: a strategy has days without a result");
    const int T = x.T, K = x.N;
    const auto uk = static_cast<std::size_t>(K);
    std::vector<Vec> s1(static_cast<std::size_t>(S), Vec(uk, 0.0)), s2 = s1;
    Vec cnt(static_cast<std::size_t>(S), 0.0);
    for (int t = 0; t < T; ++t) {
        const auto b = static_cast<std::size_t>(static_cast<long long>(t) * S / T);
        cnt[b] += 1.0;
        for (std::size_t k = 0; k < uk; ++k) { const double v = x(t, static_cast<int>(k)); s1[b][k] += v; s2[b][k] += v * v; }
    }
    std::vector<unsigned> splits;
    for (unsigned m = 0; m < (1u << S); ++m) if (__builtin_popcount(m) == S / 2) splits.push_back(m);
    const int M = static_cast<int>(splits.size());
    Vec logit(splits.size()), is(splits.size()), os(splits.size());
    #pragma omp parallel for schedule(static)
    for (int q = 0; q < M; ++q) {
        Vec a1(uk, 0.0), a2(uk, 0.0), b1(uk, 0.0), b2(uk, 0.0);
        double na = 0.0, nb = 0.0;
        for (int b = 0; b < S; ++b) {
            const auto ub = static_cast<std::size_t>(b);
            const bool in = splits[static_cast<std::size_t>(q)] >> b & 1u;
            (in ? na : nb) += cnt[ub];
            for (std::size_t k = 0; k < uk; ++k) { (in ? a1 : b1)[k] += s1[ub][k]; (in ? a2 : b2)[k] += s2[ub][k]; }
        }
        auto sr = [](double s, double ss, double n) { const double m = s / n, v = ss / n - m * m; return moves(v, m) ? m / std::sqrt(v) * kRootYear : 0.0; };
        std::size_t best = 0;
        double top = -1e300;
        for (std::size_t k = 0; k < uk; ++k) { const double s = sr(a1[k], a2[k], na); if (s > top) { top = s; best = k; } }
        const double got = sr(b1[best], b2[best], nb);
        double rank = 0.0;
        for (std::size_t k = 0; k < uk; ++k) { const double s = sr(b1[k], b2[k], nb); rank += s < got ? 1.0 : s == got ? 0.5 : 0.0; }
        const double w = (rank + 0.5) / (static_cast<double>(K) + 1.0);
        logit[static_cast<std::size_t>(q)] = std::log(w / (1.0 - w));
        is[static_cast<std::size_t>(q)] = top; os[static_cast<std::size_t>(q)] = got;
    }
    Pbo o;
    o.splits = M;
    double low = 0.0, loss = 0.0;
    for (std::size_t q = 0; q < splits.size(); ++q) { low += logit[q] < 0.0 ? 1.0 : logit[q] == 0.0 ? 0.5 : 0.0; loss += os[q] < 0.0; }
    o.pbo = low / M; o.loss = loss / M;
    const double mi = mean_of(is.data(), M), mo = mean_of(os.data(), M);
    double sxy = 0.0, sxx = 0.0;
    for (std::size_t q = 0; q < splits.size(); ++q) { sxy += (is[q] - mi) * (os[q] - mo); sxx += (is[q] - mi) * (is[q] - mi); }
    o.slope = sxx > 0.0 ? sxy / sxx : kNaN;
    return o;
}

double correlation(const double* a, const double* b, int n) {
    const double ma = mean_of(a, n), mb = mean_of(b, n);
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (int i = 0; i < n; ++i) { ab += (a[i] - ma) * (b[i] - mb); aa += (a[i] - ma) * (a[i] - ma); bb += (b[i] - mb) * (b[i] - mb); }
    return aa > 0.0 && bb > 0.0 ? ab / std::sqrt(aa * bb) : kNaN;
}

}  // namespace cme
