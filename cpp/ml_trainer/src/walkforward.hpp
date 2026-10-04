// walkforward.hpp
//
// Plain-words explanation: this file runs the actual "walk-forward"
// backtest of a model (spec section 2): for every row of the dataset, in
// file order, pretend you are standing at that row's decision date, build
// a training set out of only the rows whose outcome is already fully known
// by then (purged + embargoed), fit the chosen model on that training set
// only, and predict for the current row. This is repeated independently
// for every row -- which is exactly why it can be split across CPU
// threads: row i's answer never depends on row j's answer.
#pragma once

#include <string>
#include <vector>

#include "config.hpp"
#include "csv_io.hpp"

// One line of preds.csv (spec section 4).
struct PredRow {
    int n_train = 0;
    double pred = 0.0;
    double prob = 0.0;          // NaN unless model == "logit"
    double lambda_used = 0.0;   // NaN for "gbm" (it has no lambda)
    int n_features_used = 0;
    std::string status;         // "ok" | "too_few" | "fail"
};

// One line of coefs.csv (spec section 4) -- only meaningful for ridge /
// enet / logit. `has_row` is false for "gbm" (coefs.csv is skipped
// entirely for that model, see cmd_walkforward.cpp).
struct CoefRow {
    double b0 = 0.0;     // ybar for ridge/enet, fitted intercept for logit
    std::vector<double> coef; // NaN-filled when the row's status != "ok"
};

// Runs the whole walk-forward loop over every row of `ds` using the
// settings in `cfg`. Parallelized internally with OpenMP (one thread per
// batch of rows, schedule(dynamic)) when compiled with -fopenmp; produces
// bit-identical results regardless of how many threads are used, because
// each row's fit only reads the shared, never-modified dataset and writes
// to its own output slot.
void run_walkforward(const Dataset& ds, const Config& cfg, std::vector<PredRow>& preds_out,
                      std::vector<CoefRow>& coefs_out);
