// config.hpp
//
// Plain-words explanation: the `walkforward` subcommand reads its model
// settings (which model, how much regularization, etc.) from a plain text
// file of "key=value" lines, e.g.:
//   model=ridge
//   lambda=1.0
// This file defines the Config struct (one field per setting, matching
// notes/ML_SPEC.md section 1 exactly) and the function that reads such a
// file and fills in defaults for anything not mentioned.
#pragma once

#include <string>
#include <vector>

struct Config {
    std::string model; // "ridge" | "enet" | "logit" | "gbm" -- required, no default
    double lambda = 1.0;
    double alpha = 0.5;
    int min_train = 36;
    int embargo_days = 0;
    bool inner_cv = false;
    std::vector<double> lambda_grid = {0.01, 0.1, 1.0, 10.0, 100.0};
    int inner_folds = 5;
    int gbm_n_trees = 100;
    double gbm_lr = 0.05;
    int gbm_max_depth = 2;
    int gbm_min_leaf = 5;
    int max_iter = 10000;
    double tol = 1e-10;
    int n_threads = 0; // 0 means "use all available threads"
};

// Reads a key=value config file. Blank lines and lines starting with '#'
// are ignored (comments). Throws std::runtime_error if the file cannot be
// opened, if `model` is missing or not one of the four known models, if
// embargo_days is negative, or if a value cannot be parsed as the expected
// type. Unknown keys are ignored (lets a config file carry extra notes
// without breaking the program).
Config parse_config_file(const std::string& path);
