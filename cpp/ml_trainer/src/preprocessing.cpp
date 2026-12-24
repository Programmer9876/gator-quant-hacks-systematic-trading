// preprocessing.cpp -- see preprocessing.hpp for the plain-words explanation.
#include "preprocessing.hpp"

#include <cmath>

Preprocessing fit_preprocessing(const Dataset& ds, const std::vector<int>& train_rows) {
    size_t p = ds.feature_names.size();
    Preprocessing pp;
    pp.mean.assign(p, 0.0);
    pp.sd.assign(p, 0.0);
    pp.dropped.assign(p, 0);

    for (size_t k = 0; k < p; ++k) {
        // Pass 1: mean over the non-NaN training values, sequential sum in
        // the order `train_rows` was given (ascending by convention).
        double sum = 0.0;
        int count = 0;
        for (int row : train_rows) {
            double v = ds.X[row][k];
            if (!std::isnan(v)) {
                sum += v;
                ++count;
            }
        }
        if (count == 0) {
            pp.dropped[k] = 1;
            continue; // no data at all for this feature -> drop it
        }
        double mean = sum / static_cast<double>(count);

        // Pass 2: population standard deviation (ddof = 0) around that mean.
        double sumsq = 0.0;
        for (int row : train_rows) {
            double v = ds.X[row][k];
            if (!std::isnan(v)) {
                double d = v - mean;
                sumsq += d * d;
            }
        }
        double sd = std::sqrt(sumsq / static_cast<double>(count));

        pp.mean[k] = mean;
        pp.sd[k] = sd;
        // Drop the feature if it is near-constant (sd < 1e-12) OR if its sd is not a finite
        // number (NaN or inf). The second test is a BUG FIX (notes/ML_SPEC.md section 10):
        // a non-finite sd happens when the column holds a literal inf (a ratio that divided by
        // zero -- pandas writes it as "inf") or when the values are so large that their sum
        // overflows, which makes the mean inf or NaN. "NaN < 1e-12" is false, so such a
        // feature used to be KEPT; every standardized value became NaN and the models then did
        // different things with the NaN (the Python trainer's soft-threshold turned it into 0,
        // the C++ one kept NaN; gbm sorted NaN keys, which is formally undefined behaviour for
        // std::stable_sort). Dropping it instead means this fit simply ignores the unusable
        // column (its standardized value is 0, its coefficient 0, not counted in
        // n_features_used) and every other feature is fitted normally. trainer_py.py does the
        // same.
        if (sd < 1e-12 || !std::isfinite(sd)) {
            pp.dropped[k] = 1;
        }
    }
    return pp;
}

std::vector<std::vector<double>> standardize_rows(const Dataset& ds, const std::vector<int>& rows,
                                                   const Preprocessing& pp) {
    size_t p = ds.feature_names.size();
    std::vector<std::vector<double>> out(rows.size(), std::vector<double>(p, 0.0));
    for (size_t r = 0; r < rows.size(); ++r) {
        int row = rows[r];
        for (size_t k = 0; k < p; ++k) {
            if (pp.dropped[k]) continue; // stays 0.0
            double v = ds.X[row][k];
            out[r][k] = std::isfinite(v) ? (v - pp.mean[k]) / pp.sd[k] : 0.0; // NaN and inf = missing
        }
    }
    return out;
}

std::vector<double> standardize_single_row(const Dataset& ds, int row, const Preprocessing& pp) {
    size_t p = ds.feature_names.size();
    std::vector<double> out(p, 0.0);
    for (size_t k = 0; k < p; ++k) {
        if (pp.dropped[k]) continue;
        double v = ds.X[row][k];
        out[k] = std::isfinite(v) ? (v - pp.mean[k]) / pp.sd[k] : 0.0; // NaN and inf = missing
    }
    return out;
}
