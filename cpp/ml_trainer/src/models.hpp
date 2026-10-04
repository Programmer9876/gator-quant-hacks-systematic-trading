// models.hpp
//
// Plain-words explanation: the three "linear" models from
// notes/ML_SPEC.md section 3 -- ridge regression, elastic-net, and
// logistic regression. Each takes an already-standardized training matrix
// (see preprocessing.hpp) and produces a FitResult: an intercept plus one
// coefficient per feature, all on the standardized scale. (The tree
// booster, "gbm", is different enough -- no coefficients, a tree instead --
// that it lives in its own file, gbm.hpp.)
#pragma once

#include <vector>

struct FitResult {
    bool ok = true;              // false only if a Cholesky pivot failed (see linalg.hpp)
    double intercept = 0.0;      // ridge/enet: this is ybar; logit: the fitted b0
    std::vector<double> coef;    // one entry per feature, standardized scale
};

// Ridge regression: solves (X'^T X' / n + lambda*I) b = X'^T (y - ybar) / n.
// `Xs` is n rows x p columns (already standardized); `y` is the n raw
// training targets; `ybar` is their mean. Prediction = ybar + dot(coef, x).
// `p` is the feature count -- passed explicitly (not read from Xs[0].size())
// because Xs can legitimately have ZERO rows (min_train=0 lets a row train
// on an empty set), and an empty vector has no "row 0" to ask for its size.
// Reading Xs[0].size() there used to be an out-of-bounds read in release
// builds and an out-of-range coefficient vector (ragged coefs.csv) even when
// it happened not to crash -- see notes/ML_SPEC.md "Integration notes".
FitResult fit_ridge(const std::vector<std::vector<double>>& Xs, const std::vector<double>& y,
                     double ybar, double lambda, size_t p);

// Elastic-net via cyclic coordinate descent (spec section 3, "enet"). Same
// `p`-is-explicit reasoning as fit_ridge above.
FitResult fit_enet(const std::vector<std::vector<double>>& Xs, const std::vector<double>& y,
                    double ybar, double lambda, double alpha, int max_iter, double tol, size_t p);

// Logistic regression via damped Newton's method (spec section 3, "logit").
// The label for row j is 1 if y[j] > 0 else 0. `lambda` penalizes the
// coefficients (not the intercept). Returns ok=false if a Newton step's
// linear solve ever fails (Cholesky pivot <= 1e-14). Same `p`-is-explicit
// reasoning as fit_ridge above. The gradient and Hessian are built in the exact
// floating-point order written down in notes/ML_SPEC.md section 3 (upper triangle
// of the Hessian only, product (w*x_a)*x_c with the lower feature index first,
// lower triangle = copy), identical to the Python reference.
FitResult fit_logit(const std::vector<std::vector<double>>& Xs, const std::vector<double>& y,
                     double lambda, double tol, size_t p);

// Shared helpers used by walkforward.cpp (and by inner-cv scoring):
// intercept + (coef . x_std): the dot product is summed on its own, from 0, and the intercept is
// added last (spec section 3) -- the same rounding as the Python reference.
double linear_score(double intercept, const std::vector<double>& coef, const std::vector<double>& x_std);
double predict_linear(const FitResult& fit, const std::vector<double>& x_std);
double sigmoid_stable(double t);
double predict_logit_prob(const FitResult& fit, const std::vector<double>& x_std);

// Stable binary log-loss for one sample: log1p(exp(-|t|)) + max(t,0) - u*t,
// where t is the linear predictor (b0 + dot(coef,x)) and u in {0,1}. The exp() and log1p()
// here (and in sigmoid_stable) are det_exp() / det_log1p() from detmath.hpp, so the Python
// reference computes the very same bits (notes/ML_SPEC.md section 12).
double stable_logloss(double t, double u);
