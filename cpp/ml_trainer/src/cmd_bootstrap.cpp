// cmd_bootstrap.cpp -- see cmd_bootstrap.hpp for the plain-words explanation.
#include "cmd_bootstrap.hpp"

#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

#include "cli_utils.hpp"
#include "csv_io.hpp"
#include "splitmix64.hpp"
#include "stats_utils.hpp"

namespace {
const double NaN = std::numeric_limits<double>::quiet_NaN();
const double QUANTILE_LEVELS[] = {0.025, 0.05, 0.10, 0.25, 0.5, 0.75, 0.90, 0.95, 0.975};
} // namespace

int cmd_bootstrap(const std::map<std::string, std::string>& flags) {
    // A misspelled flag must be an error, not silently ignored (see reject_unknown_flags).
    reject_unknown_flags(flags, {"series", "block", "reps", "seed", "out"}, "bootstrap");
    std::string series_path = require_flag(flags, "series");
    long long block = parse_int_strict(require_flag(flags, "block"), "--block");
    long long reps = parse_int_strict(require_flag(flags, "reps"), "--reps");
    uint64_t seed = parse_seed_u64(require_flag(flags, "seed"), "--seed");
    std::string out_path = require_flag(flags, "out");

    std::vector<double> r = read_single_column_csv(series_path);
    long long n = static_cast<long long>(r.size());
    // BUG FIX (notes/ML_SPEC.md "Integration notes", pass 3): this used to only reject NaN.
    // strtod() also happily accepts the text "inf"/"-inf", and a resample containing both
    // +inf and -inf averages to NaN (inf + -inf = NaN); quantile_linear() then std::sort()s
    // a vector that can contain that NaN, which breaks std::sort's strict-weak-ordering
    // precondition (undefined behaviour) and produced a non-monotone quantile column in
    // practice. Rejecting any non-finite value up front (same hard-error policy already
    // used for a missing/NaN value) avoids ever reaching that broken sort.
    for (double v : r) {
        if (!std::isfinite(v)) {
            throw std::runtime_error("series in " + series_path +
                                      " contains a missing or non-finite (inf) value; the bootstrap needs "
                                      "a complete, finite series");
        }
    }
    if (n < 1) throw std::runtime_error("series in " + series_path + " is empty");
    if (block < 1 || block > n) {
        throw std::runtime_error("--block must be between 1 and the series length (" +
                                  std::to_string(n) + "), got " + std::to_string(block));
    }
    if (reps < 1) throw std::runtime_error("--reps must be at least 1");

    SplitMix64 rng(seed);
    long long num_blocks = (n + block - 1) / block; // ceil(n / block)
    long long max_start = n - block + 1;             // valid starts: 0 .. n-block (inclusive)

    std::vector<double> rep_mean(reps), rep_sharpe(reps);
    std::vector<double> concatenated;
    concatenated.reserve(static_cast<size_t>(num_blocks * block));

    for (long long rep = 0; rep < reps; ++rep) {
        concatenated.clear();
        for (long long blk = 0; blk < num_blocks; ++blk) {
            long long s = static_cast<long long>(rng.next_below(static_cast<uint64_t>(max_start)));
            for (long long off = 0; off < block; ++off) concatenated.push_back(r[s + off]);
        }
        concatenated.resize(static_cast<size_t>(n)); // truncate to n values

        double mean = seq_mean(concatenated);
        double sd = seq_sd_sample(concatenated, mean);
        rep_mean[rep] = mean;
        rep_sharpe[rep] = (sd == 0.0 || is_constant(concatenated)) ? NaN : (mean / sd) * std::sqrt(252.0);
    }

    // --out holds ONLY the per-rep table (one row per bootstrap resample),
    // 0-based `rep` to match the Python reference's own loop index exactly.
    // The quantile summary goes in a SEPARATE companion file instead of
    // being appended after a blank line in the same file -- see
    // notes/ML_SPEC.md "Integration notes" for why: a file with two
    // different tables in it cannot be read by a plain one-header CSV
    // reader (like pandas.read_csv, which the comparison harness uses), so
    // keeping them apart is what lets --out from both languages be diffed
    // as an ordinary single table.
    //
    // Both files are written through open_output_file() / finish_output_file(), so a write that
    // fails part-way (disk full, ...) is an "Error: ..." and exit code 1, not a silently
    // truncated file (notes/ML_SPEC.md section 11). --out is finished (flushed, closed, checked)
    // BEFORE the summary file is touched.
    std::ofstream out = open_output_file(out_path);
    out << "rep,mean,sharpe\n";
    for (long long rep = 0; rep < reps; ++rep) {
        out << rep << ',' << fmt17g(rep_mean[rep]) << ',' << fmt17g(rep_sharpe[rep]) << '\n';
    }
    finish_output_file(out, out_path);

    const std::string summary_file = summary_path(out_path);
    std::ofstream summary = open_output_file(summary_file, "summary output");
    // A NaN sharpe (a constant resample) is excluded from the sharpe
    // quantiles, same as the Python reference's `finite_sharpes` filter --
    // std::sort's ordering is undefined once a NaN is in the mix, so this
    // also avoids relying on undefined behaviour.
    std::vector<double> finite_sharpes;
    for (double s : rep_sharpe) {
        if (!std::isnan(s)) finite_sharpes.push_back(s);
    }
    summary << "quantile,mean,sharpe\n";
    for (double q : QUANTILE_LEVELS) {
        double sharpe_q = finite_sharpes.empty() ? NaN : quantile_linear(finite_sharpes, q);
        summary << fmt17g(q) << ',' << fmt17g(quantile_linear(rep_mean, q)) << ','
                << fmt17g(sharpe_q) << '\n';
    }
    finish_output_file(summary, summary_file, "summary output");

    return 0;
}
