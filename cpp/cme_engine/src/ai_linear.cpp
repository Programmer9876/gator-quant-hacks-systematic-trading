// ai_linear.cpp -- the simplest learner: one weight per input, the same for all markets.
//
// Ridge regression. The penalty is not tuned: it follows from how much a weight can plausibly matter. If a classic signal
// is worth a yearly Sharpe of about 0.3 on one market, its weight on a 21-day move is about 0.03 standard deviations.
#include "ai.hpp"

namespace cme {
namespace {

using std::size_t;

// Solves (A + diag) w = b by Cholesky; A is K x K.
Vec solve(Vec A, Vec b, const Vec& diag) {
    const size_t K = b.size();
    for (size_t i = 0; i < K; ++i) A[i * K + i] += diag[i];
    for (size_t i = 0; i < K; ++i)
        for (size_t j = 0; j <= i; ++j) {
            double s = A[i * K + j];
            for (size_t k = 0; k < j; ++k) s -= A[i * K + k] * A[j * K + k];
            A[i * K + j] = i == j ? std::sqrt(std::max(s, 1e-12)) : s / A[j * K + j];
        }
    for (size_t i = 0; i < K; ++i) { for (size_t k = 0; k < i; ++k) b[i] -= A[i * K + k] * b[k]; b[i] /= A[i * K + i]; }
    for (size_t i = K; i-- > 0;) { for (size_t k = i + 1; k < K; ++k) b[i] -= A[k * K + i] * b[k]; b[i] /= A[i * K + i]; }
    return b;
}

Mat ridge(const Ctx& c, const AgentCfg& cfg, int h, double sd_weight) {
    const Features f = make_features(c);
    const Mat y = target(c, h), w = day_weights(c);
    const size_t K = static_cast<size_t>(f.K);
    Mat out(c.p.T, c.p.N);
    Vec A(K * K, 0.0), b(K, 0.0);
    int next = 0;                                                  // first row that is not in A and b yet
    for (const Fold& s : yearly_folds(c, cfg.first_year, cfg.every)) {
        for (; next + 1 + h <= s.fit; ++next)
            for (int j = 0; j < c.p.N; ++j) {
                if (!has(y(next, j)) || w(next, j) <= 0.0) continue;
                const float* x = f.at(next, j);
                for (size_t k = 0; k < K; ++k) {
                    const double v = has(x[k]) ? w(next, j) * static_cast<double>(x[k]) : 0.0;
                    if (v == 0.0) continue;
                    b[k] += v * y(next, j);
                    for (size_t q = 0; q <= k; ++q) if (has(x[q])) A[k * K + q] += v * static_cast<double>(x[q]);
                }
            }
        // Each day has total weight 1 and holds about ten independent bets; days overlap h-fold.
        const Vec beta = solve(A, b, Vec(K, h / 10.0 / (sd_weight * sd_weight)));
        for (int t = s.from; t < s.to; ++t)
            for (int j = 0; j < c.p.N; ++j) {
                if (c.d.live(t, j) != 1.0) continue;
                const float* x = f.at(t, j);
                double v = 0.0;
                for (size_t k = 0; k < K; ++k) if (has(x[k])) v += beta[k] * static_cast<double>(x[k]);
                out(t, j) = v;
            }
    }
    return out;
}

}  // namespace

void add_linear_agents(std::vector<Agent>& a) {
    a.push_back({"ridge", "linear", "ridge regression on all inputs, 21-day target, refitted every year", [](const Ctx& c, const AgentCfg& g) { return ridge(c, g, 21, 0.03); }});
}

}  // namespace cme
