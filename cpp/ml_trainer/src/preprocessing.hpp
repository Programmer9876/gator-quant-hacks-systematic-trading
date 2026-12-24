// preprocessing.hpp
//
// Plain-words explanation: before any model (ridge, elastic-net, logistic,
// or the tree booster) sees the data, every feature column gets
// "standardized" using ONLY the training rows: subtract that feature's
// training mean, divide by its training standard deviation. This is
// notes/ML_SPEC.md section 2. A feature that has no usable training values
// at all, or that barely varies (standard deviation under 1e-12), is
// "dropped": treated as all-zero for every row (train, validate, and the
// test row) instead of dividing by (near) zero.
//
// This logic is shared by THREE callers: the main walk-forward fit for a
// test row, the inner-cross-validation folds used to pick lambda, and (via
// the same two functions) standardizing the held-out test/validation row.
// Keeping it in one place means all three always treat "missing" and
// "near-constant" features exactly the same way.
#pragma once

#include <vector>

#include "csv_io.hpp"

struct Preprocessing {
    std::vector<double> mean;  // per feature, training mean (0 if dropped)
    std::vector<double> sd;    // per feature, training population sd (0 if dropped)
    std::vector<char> dropped; // 1 if this feature is dropped, else 0
};

// Fits mean/sd/dropped-ness for every feature using only the training rows
// listed in `train_rows` (indices into ds.X, any order -- but by convention
// everywhere in this program they are passed in ascending order so that the
// "sequential, ascending index" sums required by the spec are exactly the
// sums computed here).
Preprocessing fit_preprocessing(const Dataset& ds, const std::vector<int>& train_rows);

// Applies an already-fitted Preprocessing to a set of rows, producing a
// dense matrix out[i][k] = standardized value of feature k for the i-th row
// in `rows` (same order as `rows`). Missing (NaN) values become 0, matching
// a dropped feature's value. An infinite value is treated as missing too: one
// "inf" in the row to predict would otherwise make the prediction infinite.
std::vector<std::vector<double>> standardize_rows(const Dataset& ds, const std::vector<int>& rows,
                                                   const Preprocessing& pp);

// Same idea but for a single row (typically the test/validation row).
std::vector<double> standardize_single_row(const Dataset& ds, int row, const Preprocessing& pp);
