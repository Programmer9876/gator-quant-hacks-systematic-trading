// models.cpp -- see models.hpp for the plain-words explanation.
#include "models.hpp"

#include <algorithm>
#include <cmath>

#include "detmath.hpp"
#include "linalg.hpp"

// ORDER OF A PREDICTION (notes/ML_SPEC.md section 3: "pred = ybar + x'^T b", "t = b0 + x'^T b"):
// first the dot product x'^T b as its own sequential sum starting from 0, THEN the intercept is
// added once -- exactly like the Python reference (ybar + seq_dot(x, b)). This code used to start
// the running sum AT the intercept and add the terms one by one, which is the same number in real
// arithmetic but a different rounding, so every ridge / enet / logit prediction differed from
// Python's in the last bit (and, through inner-cv scores, could tip a near-tie between two lambdas).
double linear_score(double intercept, const std::vector<double>& coef, const std::vector<double>& x_std) {
    double dot = 0.0;
    for (size_t k = 0; k < coef.size(); ++k) dot += coef[k] * x_std[k];
    return intercept + dot;
}

double predict_linear(const FitResult& fit, const std::vector<double>& x_std) {
    return linear_score(fit.intercept, fit.coef, x_std);
}

// exp() and log1p() below are the trainers' OWN det_exp() / det_log1p() (detmath.hpp), not the
// standard library's: the library rounds the last bit differently from Python's, which made the
// two trainers' logistic-regression answers drift apart by up to ~2e-8 (notes/ML_SPEC.md
// sections 11 and 12).
double sigmoid_stable(double t) {
    // Two algebraically-equal formulas, chosen so neither ever computes
    // exp() of a large positive number (which would overflow to +infinity).
    if (t >= 0.0) {
        double z = det_exp(-t);
        return 1.0 / (1.0 + z);
    } else {
        double z = det_exp(t);
        return z / (1.0 + z);
    }
}

double predict_logit_prob(const FitResult& fit, const std::vector<double>& x_std) {
    return sigmoid_stable(linear_score(fit.intercept, fit.coef, x_std));
}

double stable_logloss(double t, double u) {
    double at = std::fabs(t);
    return det_log1p(det_exp(-at)) + std::max(t, 0.0) - u * t;
}

// ---------------------------------------------------------------------
// Ridge: (X'^T X' / n + lambda*I) b = X'^T (y - ybar) / n, via Cholesky.
// ---------------------------------------------------------------------
FitResult fit_ridge(const std::vector<std::vector<double>>& Xs, const std::vector<double>& y,
                     double ybar, double lambda, size_t p) {
    size_t n = Xs.size();

    std::vector<std::vector<double>> A(p, std::vector<double>(p, 0.0));
    std::vector<double> rhs(p, 0.0);

    for (size_t k = 0; k < p; ++k) {
        for (size_t l = k; l < p; ++l) {
            double sum = 0.0;
            for (size_t j = 0; j < n; ++j) sum += Xs[j][k] * Xs[j][l];
            double val = sum / static_cast<double>(n);
            A[k][l] = val;
            A[l][k] = val;
        }
        double sumr = 0.0;
        for (size_t j = 0; j < n; ++j) sumr += Xs[j][k] * (y[j] - ybar);
        rhs[k] = sumr / static_cast<double>(n);
        A[k][k] += lambda;
    }

    FitResult result;
    result.intercept = ybar;
    std::vector<double> b;
    if (!cholesky_solve(A, rhs, b)) {
        result.ok = false;
        return result;
    }
    result.ok = true;
    result.coef = b;
    return result;
}

// ---------------------------------------------------------------------
// Elastic net: cyclic coordinate descent (spec section 3, "enet").
// ---------------------------------------------------------------------
namespace {
double soft_threshold(double a, double t) {
    double mag = std::fabs(a) - t;
    if (mag <= 0.0) return 0.0;
    return (a >= 0.0 ? 1.0 : -1.0) * mag;
}
} // namespace

FitResult fit_enet(const std::vector<std::vector<double>>& Xs, const std::vector<double>& y,
                    double ybar, double lambda, double alpha, int max_iter, double tol, size_t p) {
    size_t n = Xs.size();

    std::vector<double> b(p, 0.0);
    std::vector<double> r(n); // residual: y - ybar - X'*b, kept up to date as b changes
    for (size_t i = 0; i < n; ++i) r[i] = y[i] - ybar;

    // z_k = (1/n) * sum_i x'_ik^2 does not depend on b, so it is the same
    // every sweep -- compute it once up front (a pure speed optimisation;
    // the numeric value is identical to recomputing it every sweep).
    std::vector<double> z(p, 0.0);
    for (size_t k = 0; k < p; ++k) {
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) sum += Xs[i][k] * Xs[i][k];
        z[k] = sum / static_cast<double>(n);
    }

    for (int sweep = 0; sweep < max_iter; ++sweep) {
        double max_delta = 0.0;
        for (size_t k = 0; k < p; ++k) {
            double rho = 0.0;
            for (size_t i = 0; i < n; ++i) rho += Xs[i][k] * (r[i] + Xs[i][k] * b[k]);
            rho /= static_cast<double>(n);

            double denom = z[k] + lambda * (1.0 - alpha);
            double b_new = (denom <= 1e-14) ? 0.0 : soft_threshold(rho, lambda * alpha) / denom;

            double delta = b_new - b[k];
            if (delta != 0.0) {
                for (size_t i = 0; i < n; ++i) r[i] -= Xs[i][k] * delta;
            }
            max_delta = std::max(max_delta, std::fabs(delta));
            b[k] = b_new;
        }
        if (max_delta < tol) break;
    }

    FitResult result;
    result.ok = true;
    result.intercept = ybar;
    result.coef = b;
    return result;
}

// ---------------------------------------------------------------------
// Logistic regression: damped (line-searched) Newton's method
// (spec section 3, "logit").
// ---------------------------------------------------------------------
namespace {

double logit_objective(const std::vector<std::vector<double>>& Xs, const std::vector<double>& u,
                        const std::vector<double>& theta, double lambda) {
    size_t n = Xs.size();
    size_t p = theta.size() - 1;
    double total = 0.0;
    for (size_t j = 0; j < n; ++j) {
        double t = theta[0];
        for (size_t k = 0; k < p; ++k) t += theta[k + 1] * Xs[j][k];
        total += stable_logloss(t, u[j]);
    }
    total /= static_cast<double>(n);
    double penalty = 0.0;
    for (size_t k = 0; k < p; ++k) penalty += theta[k + 1] * theta[k + 1];
    return total + 0.5 * lambda * penalty;
}

} // namespace

FitResult fit_logit(const std::vector<std::vector<double>>& Xs, const std::vector<double>& y,
                     double lambda, double tol, size_t p) {
    size_t n = Xs.size();
    size_t dim = p + 1; // theta = [b0, b_1..b_p]

    std::vector<double> u(n);
    for (size_t j = 0; j < n; ++j) u[j] = (y[j] > 0.0) ? 1.0 : 0.0;

    std::vector<double> theta(dim, 0.0);

    for (int iter = 0; iter < 100; ++iter) {
        // Gradient g and Hessian H, both built as sequential sums over the
        // training rows in ascending order (spec section 0).
        //
        // HESSIAN ORDER (notes/ML_SPEC.md section 3, "logit", and section 11): floating-point
        // multiplication is not associative, so (w * x_a) * x_b and (w * x_b) * x_a can differ in
        // the last bit. The Hessian is therefore built from its UPPER triangle only (a <= b), every
        // entry as the product (w * x_a) * x_b with the LOWER feature index a multiplied first, and
        // the lower triangle is then a plain COPY of the upper one. That is exactly what the Python
        // reference (trainer_py.fit_logit) does. This code used to fill every entry (a, b) as
        // (w * x_a) * x_b -- so its lower triangle, the half Cholesky actually reads, held
        // (w * x_larger) * x_smaller, a different last bit from Python's -- and the two trainers
        // then solved slightly different matrices (coefficients off by up to ~1e-8).
        std::vector<double> g(dim, 0.0);
        std::vector<std::vector<double>> H(dim, std::vector<double>(dim, 0.0));

        for (size_t j = 0; j < n; ++j) {
            double t = theta[0];
            for (size_t k = 0; k < p; ++k) t += theta[k + 1] * Xs[j][k];
            double pj = sigmoid_stable(t);
            double w = pj * (1.0 - pj);
            double diff = pj - u[j];

            g[0] += diff;
            for (size_t k = 0; k < p; ++k) g[k + 1] += diff * Xs[j][k];

            H[0][0] += w;
            for (size_t k = 0; k < p; ++k) {
                double wk = w * Xs[j][k]; // (w * x_k), grouped first -- the left factor of every product below
                H[0][k + 1] += wk;
                for (size_t l = k; l < p; ++l) {
                    H[k + 1][l + 1] += wk * Xs[j][l]; // (w * x_k) * x_l, upper triangle only (k <= l)
                }
            }
        }

        for (size_t a = 0; a < dim; ++a) g[a] /= static_cast<double>(n);
        for (size_t a = 0; a < dim; ++a)
            for (size_t c = a; c < dim; ++c) H[a][c] /= static_cast<double>(n);
        // Copy (not recompute) the upper triangle into the lower one, so H is exactly symmetric.
        for (size_t a = 0; a < dim; ++a)
            for (size_t c = a + 1; c < dim; ++c) H[c][a] = H[a][c];

        // Penalize b (not the intercept), plus a tiny ridge on every
        // diagonal entry to keep the Hessian safely solvable.
        for (size_t k = 0; k < p; ++k) {
            g[k + 1] += lambda * theta[k + 1];
            H[k + 1][k + 1] += lambda;
        }
        for (size_t a = 0; a < dim; ++a) H[a][a] += 1e-12;

        std::vector<double> delta;
        if (!cholesky_solve(H, g, delta)) {
            FitResult fail;
            fail.ok = false;
            return fail;
        }

        // Line search: start at full step, halve up to 30 times until the
        // objective does not get worse.
        double obj0 = logit_objective(Xs, u, theta, lambda);
        double step = 1.0;
        std::vector<double> theta_new(dim);
        for (int half = 0; half <= 30; ++half) {
            for (size_t a = 0; a < dim; ++a) theta_new[a] = theta[a] - step * delta[a];
            double obj1 = logit_objective(Xs, u, theta_new, lambda);
            if (obj1 <= obj0 || half == 30) break;
            step *= 0.5;
        }

        double max_change = 0.0;
        for (size_t a = 0; a < dim; ++a) max_change = std::max(max_change, std::fabs(step * delta[a]));
        theta = theta_new;
        if (max_change < tol) break;
    }

    FitResult result;
    result.ok = true;
    result.intercept = theta[0];
    result.coef.assign(theta.begin() + 1, theta.end());
    return result;
}
