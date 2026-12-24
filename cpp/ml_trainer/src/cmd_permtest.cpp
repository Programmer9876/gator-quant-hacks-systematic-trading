// cmd_permtest.cpp -- see cmd_permtest.hpp for the plain-words explanation.
#include "cmd_permtest.hpp"

#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

#include "cli_utils.hpp"
#include "csv_io.hpp"
#include "splitmix64.hpp"
#include "stats_utils.hpp"

int cmd_permtest(const std::map<std::string, std::string>& flags) {
    // A misspelled flag must be an error, not silently ignored (see reject_unknown_flags).
    reject_unknown_flags(flags, {"x", "y", "reps", "seed", "out"}, "permtest");
    std::string x_path = require_flag(flags, "x");
    std::string y_path = require_flag(flags, "y");
    long long reps = parse_int_strict(require_flag(flags, "reps"), "--reps");
    uint64_t seed = parse_seed_u64(require_flag(flags, "seed"), "--seed");
    std::string out_path = require_flag(flags, "out");

    std::vector<double> x = read_single_column_csv(x_path);
    std::vector<double> y = read_single_column_csv(y_path);
    if (x.size() != y.size()) {
        throw std::runtime_error("--x (" + std::to_string(x.size()) + " rows) and --y (" +
                                  std::to_string(y.size()) + " rows) must have the same length");
    }
    if (reps < 1) throw std::runtime_error("--reps must be at least 1");

    // Keep only rows where both x and y are present (spec: "pairwise
    // non-NaN only"), in their original ascending order.
    std::vector<double> xf, yf;
    for (size_t i = 0; i < x.size(); ++i) {
        if (!std::isnan(x[i]) && !std::isnan(y[i])) {
            xf.push_back(x[i]);
            yf.push_back(y[i]);
        }
    }
    long long n = static_cast<long long>(xf.size());
    if (n < 2) throw std::runtime_error("fewer than 2 paired (non-missing) rows between --x and --y");

    double r_obs = pearson_correlation(xf, yf);
    double abs_r_obs = std::fabs(r_obs);

    SplitMix64 rng(seed);
    std::vector<double> rep_r(reps);
    long long at_least_as_extreme = 0;

    std::vector<double> y_perm(yf);
    for (long long rep = 0; rep < reps; ++rep) {
        y_perm = yf; // start fresh each repetition
        // Fisher-Yates shuffle, exactly as the spec specifies: walk i from
        // n-1 down to 1, swap position i with a uniformly random position
        // j in [0, i].
        for (long long i = n - 1; i >= 1; --i) {
            long long j = static_cast<long long>(rng.next_below(static_cast<uint64_t>(i + 1)));
            std::swap(y_perm[i], y_perm[j]);
        }
        double r_perm = pearson_correlation(xf, y_perm);
        rep_r[rep] = r_perm;
        // 1e-12: a permutation that ties exactly with the observed r can differ in the last bit
        if (std::fabs(r_perm) >= abs_r_obs - 1e-12) ++at_least_as_extreme;
    }

    double p_value = (1.0 + static_cast<double>(at_least_as_extreme)) / (static_cast<double>(reps) + 1.0);
    // Without an observed correlation (a constant series) there is nothing to test. Counting finds no
    // permutation as extreme and gives 1/(reps + 1), the most significant p-value there is.
    if (std::isnan(r_obs)) p_value = std::numeric_limits<double>::quiet_NaN();

    // --out holds ONLY the per-rep table, 0-based `rep` to match the Python
    // reference's own loop index; r_obs/p_value go in a separate companion
    // file -- see notes/ML_SPEC.md "Integration notes" (same reasoning as
    // cmd_bootstrap.cpp/cmd_pbo.cpp).
    //
    // Both files are written through open_output_file() / finish_output_file(): a write that
    // fails part-way (disk full, ...) is an "Error: ..." and exit code 1, not a silently
    // truncated file (notes/ML_SPEC.md section 11).
    std::ofstream out = open_output_file(out_path);
    out << "rep,r_perm\n";
    for (long long rep = 0; rep < reps; ++rep) {
        out << rep << ',' << fmt17g(rep_r[rep]) << '\n';
    }
    finish_output_file(out, out_path);

    const std::string summary_file = summary_path(out_path);
    std::ofstream summary = open_output_file(summary_file, "summary output");
    summary << "r_obs,p_value\n";
    summary << fmt17g(r_obs) << ',' << fmt17g(p_value) << '\n';
    finish_output_file(summary, summary_file, "summary output");

    return 0;
}
