// walkforward.cpp -- see walkforward.hpp for the plain-words explanation.
#include "walkforward.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "gbm.hpp"
#include "models.hpp"
#include "parallel_guard.hpp"
#include "preprocessing.hpp"
#include "stats_utils.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

const double NaN = std::numeric_limits<double>::quiet_NaN();

// One lambda candidate's validation score for one inner-cv fold. Lower is
// better. `Xtr`/`ytr` are the (already standardized) inner-training rows,
// `Xva`/`yva` the inner-validation rows (standardized with the SAME
// preprocessing as the training rows, exactly like the outer test row is).
double score_fold(const std::string& model, const std::vector<std::vector<double>>& Xtr,
                   const std::vector<double>& ytr, double ybar, double lambda, double alpha,
                   int max_iter, double tol, const std::vector<std::vector<double>>& Xva,
                   const std::vector<double>& yva, size_t p) {
    if (model == "ridge" || model == "enet") {
        FitResult fit = (model == "ridge") ? fit_ridge(Xtr, ytr, ybar, lambda, p)
                                            : fit_enet(Xtr, ytr, ybar, lambda, alpha, max_iter, tol, p);
        if (!fit.ok) return std::numeric_limits<double>::infinity();
        double sum = 0.0;
        for (size_t i = 0; i < Xva.size(); ++i) {
            double d = predict_linear(fit, Xva[i]) - yva[i];
            sum += d * d;
        }
        return sum / static_cast<double>(Xva.size());
    }
    // model == "logit"
    FitResult fit = fit_logit(Xtr, ytr, lambda, tol, p);
    if (!fit.ok) return std::numeric_limits<double>::infinity();
    double sum = 0.0;
    for (size_t i = 0; i < Xva.size(); ++i) {
        double t = linear_score(fit.intercept, fit.coef, Xva[i]); // b0 + (coef . x), dot summed first
        double u = (yva[i] > 0.0) ? 1.0 : 0.0;
        sum += stable_logloss(t, u);
    }
    return sum / static_cast<double>(Xva.size());
}

// Picks the lambda from cfg.lambda_grid with the lowest mean inner-cv
// score (spec section 3, "inner_cv"). Ties are broken in favour of the
// LARGER lambda (more regularization), exactly as specified.
double select_lambda_inner_cv(const Dataset& ds, const std::vector<int>& Ti, const Config& cfg) {
    int n = static_cast<int>(Ti.size());
    int K = cfg.inner_folds + 1;

    // Split Ti into K contiguous chunks of near-equal size: the first
    // (n % K) chunks get one extra row. K = inner_folds + 1 can be <= 0 if
    // someone sets a nonsensical inner_folds <= -1 in the config; guard the
    // division instead of crashing (inner_folds <= -1 means "zero usable
    // folds" below anyway, so chunk_start just stays all-zero).
    std::vector<int> chunk_start(std::max(K, 0) + 1, 0);
    if (K > 0) {
        int base = n / K;
        int extra_chunks = n % K;
        for (int c = 0; c < K; ++c) {
            int size_c = base + (c < extra_chunks ? 1 : 0);
            chunk_start[c + 1] = chunk_start[c] + size_c;
        }
    }

    // Mirrors trainer_py.py's select_lambda exactly: `best_score`/`best_lambda`
    // start UNSET (Python: `None`), not seeded with +-infinity sentinels. That
    // matters for a subtle case beyond the "every lambda has zero folds" bug
    // fixed below: if the very first scorable lambda's mean score happens to be
    // NaN (e.g. a fold's fit "succeeds" but predicts NaN on some pathological
    // standardized input), Python unconditionally accepts it as the initial
    // best (`best_score is None` short-circuits the comparison), while
    // seeding `best_score` at +infinity would make `NaN < best_score` and
    // `NaN == best_score` both false -- silently rejecting a real candidate
    // that should have won by default for having no competition yet.
    bool have_best = false;
    double best_score = 0.0;
    double best_lambda = 0.0;

    for (double lambda : cfg.lambda_grid) {
        double total_score = 0.0;
        int folds_counted = 0;

        for (int f = 1; f <= cfg.inner_folds; ++f) {
            int train_end = chunk_start[f];       // train pool = Ti[0 .. train_end-1]
            int valid_begin = chunk_start[f];
            int valid_end = chunk_start[f + 1];
            if (train_end == 0 || valid_end == valid_begin) continue; // nothing to train or validate on

            long long first_day_of_chunk_f = ds.decision_day[Ti[valid_begin]];

            // Purge: keep only training-pool rows whose target fully
            // resolved before this validation chunk starts.
            std::vector<int> filtered_train;
            for (int pos = 0; pos < train_end; ++pos) {
                int row = Ti[pos];
                if (ds.target_end_day[row] < first_day_of_chunk_f) filtered_train.push_back(row);
            }
            if (filtered_train.empty()) continue;

            std::vector<int> validate_rows(Ti.begin() + valid_begin, Ti.begin() + valid_end);

            Preprocessing pp = fit_preprocessing(ds, filtered_train);
            std::vector<std::vector<double>> Xtr = standardize_rows(ds, filtered_train, pp);
            std::vector<double> ytr(filtered_train.size());
            for (size_t i = 0; i < filtered_train.size(); ++i) ytr[i] = ds.y[filtered_train[i]];
            double ybar = seq_mean(ytr);

            std::vector<std::vector<double>> Xva = standardize_rows(ds, validate_rows, pp);
            std::vector<double> yva(validate_rows.size());
            for (size_t i = 0; i < validate_rows.size(); ++i) yva[i] = ds.y[validate_rows[i]];

            double score = score_fold(cfg.model, Xtr, ytr, ybar, lambda, cfg.alpha, cfg.max_iter, cfg.tol,
                                       Xva, yva, pp.dropped.size());
            total_score += score;
            ++folds_counted;
        }

        // BUG FIX (notes/ML_SPEC.md "Integration notes"): when NOT EVEN ONE fold could
        // be scored for this lambda (every fold was empty or fully purged), skip this
        // lambda entirely -- same as trainer_py.py's `if not fold_scores: continue`.
        // The old code instead scored it as +inf and let it compete in the tie-break
        // below; once EVERY lambda in the grid hits this (small training set, long
        // target horizon), every candidate ties at +inf, and "ties prefer the larger
        // lambda" would silently pick the single LARGEST grid value instead of ever
        // reaching the cfg.lambda fallback a few lines down -- which is the opposite of
        // what that fallback (and the Python reference) does.
        if (folds_counted == 0) continue;
        double mean_score = total_score / folds_counted;
        bool better = !have_best || mean_score < best_score;
        bool tie_prefers_larger = have_best && mean_score == best_score && lambda > best_lambda;
        if (better || tie_prefers_larger) {
            best_score = mean_score;
            best_lambda = lambda;
            have_best = true;
        }
    }

    if (!have_best) {
        // No fold could ever be evaluated for any candidate lambda (training
        // set too small relative to inner_folds) -- fall back to the fixed
        // config lambda instead of crashing.
        return cfg.lambda;
    }
    return best_lambda;
}

// Computes everything needed for one test row: builds its training set,
// fits the configured model, predicts. Reads `ds`/`cfg` only (never
// writes them), so many of these can run in parallel threads safely.
void process_row(const Dataset& ds, int i, const Config& cfg, PredRow& pred_out, CoefRow& coef_out) {
    int p = static_cast<int>(ds.feature_names.size());
    coef_out.b0 = NaN;
    coef_out.coef.assign(p, NaN);

    // Build T_i: every row with a realized y whose target window closed
    // (plus embargo) strictly before this row's decision date.
    std::vector<int> Ti;
    int N = static_cast<int>(ds.X.size());
    for (int j = 0; j < N; ++j) {
        if (std::isnan(ds.y[j])) continue;
        if (ds.target_end_day[j] + cfg.embargo_days < ds.decision_day[i]) Ti.push_back(j);
    }

    int n = static_cast<int>(Ti.size());
    pred_out.n_train = n;

    if (n < cfg.min_train) {
        pred_out.pred = NaN;
        pred_out.prob = NaN;
        pred_out.lambda_used = NaN;
        pred_out.n_features_used = 0;
        pred_out.status = "too_few";
        return;
    }

    Preprocessing pp = fit_preprocessing(ds, Ti);
    std::vector<std::vector<double>> Xs = standardize_rows(ds, Ti, pp);
    std::vector<double> y(n);
    for (int t = 0; t < n; ++t) y[t] = ds.y[Ti[t]];
    double ybar = seq_mean(y);
    std::vector<double> xtest = standardize_single_row(ds, i, pp);

    int n_features_used = 0;
    for (int k = 0; k < p; ++k) {
        if (!pp.dropped[k]) ++n_features_used;
    }
    pred_out.n_features_used = n_features_used;

    if (cfg.model == "gbm") {
        GbmModel model = fit_gbm(Xs, y, ybar, pp.dropped, cfg.gbm_n_trees, cfg.gbm_lr, cfg.gbm_max_depth,
                                  cfg.gbm_min_leaf);
        pred_out.pred = predict_gbm(model, xtest);
        pred_out.prob = NaN;
        pred_out.lambda_used = NaN; // gbm has no lambda
        pred_out.status = "ok";
        return; // gbm has no coefs.csv row (no linear coefficients to report)
    }

    double lambda = cfg.inner_cv ? select_lambda_inner_cv(ds, Ti, cfg) : cfg.lambda;
    pred_out.lambda_used = lambda;

    if (cfg.model == "ridge") {
        FitResult fit = fit_ridge(Xs, y, ybar, lambda, static_cast<size_t>(p));
        if (!fit.ok) {
            pred_out.pred = NaN;
            pred_out.prob = NaN;
            pred_out.status = "fail";
            return;
        }
        pred_out.pred = predict_linear(fit, xtest);
        pred_out.prob = NaN;
        pred_out.status = "ok";
        coef_out.b0 = fit.intercept;
        coef_out.coef = fit.coef;
    } else if (cfg.model == "enet") {
        FitResult fit = fit_enet(Xs, y, ybar, lambda, cfg.alpha, cfg.max_iter, cfg.tol, static_cast<size_t>(p));
        pred_out.pred = predict_linear(fit, xtest);
        pred_out.prob = NaN;
        pred_out.status = "ok"; // coordinate descent cannot fail the way Cholesky can
        coef_out.b0 = fit.intercept;
        coef_out.coef = fit.coef;
    } else { // "logit"
        FitResult fit = fit_logit(Xs, y, lambda, cfg.tol, static_cast<size_t>(p));
        if (!fit.ok) {
            pred_out.pred = NaN;
            pred_out.prob = NaN;
            pred_out.status = "fail";
            return;
        }
        double prob = predict_logit_prob(fit, xtest);
        pred_out.pred = prob - 0.5;
        pred_out.prob = prob;
        pred_out.status = "ok";
        coef_out.b0 = fit.intercept;
        coef_out.coef = fit.coef;
    }
}

} // namespace

void run_walkforward(const Dataset& ds, const Config& cfg, std::vector<PredRow>& preds_out,
                      std::vector<CoefRow>& coefs_out) {
    int N = static_cast<int>(ds.X.size());
    preds_out.assign(N, PredRow{});
    coefs_out.assign(N, CoefRow{});

    int nthreads = 1;
#ifdef _OPENMP
    nthreads = (cfg.n_threads > 0) ? cfg.n_threads : omp_get_max_threads();
#endif

    // Every loop iteration only reads `ds`/`cfg` (shared, never modified)
    // and writes to its own slot of preds_out/coefs_out, so this is safe
    // for any number of threads and always gives the same answer -- the
    // spec's "parallel across independent fits" rule.
    //
    // An exception must never leave an OpenMP loop (the C++ runtime would call
    // std::terminate() and the program would die with "terminate called after
    // throwing ..." instead of printing a clean "Error: ..."). Each row's work
    // therefore runs inside `trap`, which catches whatever is thrown -- typically
    // std::bad_alloc, because every fit allocates p x p matrices PER THREAD -- and
    // we re-throw the first error here, after the loop, where main() can report it.
    ParallelErrorTrap trap;
#pragma omp parallel for schedule(dynamic) num_threads(nthreads)
    for (int i = 0; i < N; ++i) {
        trap.run([&] { process_row(ds, i, cfg, preds_out[i], coefs_out[i]); });
    }
    trap.rethrow_if_failed();
}
