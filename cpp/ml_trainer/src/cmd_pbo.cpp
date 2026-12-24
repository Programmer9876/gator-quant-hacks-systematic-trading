// cmd_pbo.cpp -- see cmd_pbo.hpp for the plain-words explanation.
#include "cmd_pbo.hpp"

#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

#include "cli_utils.hpp"
#include "csv_io.hpp"
#include "parallel_guard.hpp"
#include "stats_utils.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// The most in-sample/out-of-sample splits C(S, S/2) that pbo agrees to enumerate
// (notes/ML_SPEC.md section 10). C(16,8) = 12,870 is the default; C(24,12) = 2,704,156
// is the biggest even S that fits under this limit; C(26,13) = 10.4 million does not.
// Without a limit an innocent-looking `--S 40` asks for C(40,20) = 1.4e11 splits: terabytes
// of memory, then days of CPU. MUST equal MAX_PBO_COMBINATIONS in src/ml/trainer_py.py so
// both trainers refuse exactly the same inputs.
const long long MAX_PBO_COMBINATIONS = 3000000;

// C(S, S/2) -- but it stops early and returns limit + 1 as soon as the count is known to be
// bigger than `limit`, so a silly S (say 100000000) never overflows a number or loops long.
//
// How: C(S, k) with k = S/2 is the product, for i = 1..k, of (k + i) / i, built one factor
// at a time. After i factors the running value is C(k + i, i) -- always a whole number, and
// it only grows with i -- so the first time it passes `limit` we can stop.
long long pbo_combination_count(long long S, long long limit) {
    const long long k = S / 2;
    long long count = 1;
    for (long long i = 1; i <= k; ++i) {
        // The next value is C(k+i, i), which is at least k+i. If k+i is already over the
        // limit we are done (and we also never multiply by a huge number below).
        if (k + i > limit) return limit + 1;
        count = count * (k + i) / i; // exact division; count <= limit and k+i <= limit, so no overflow
        if (count > limit) return limit + 1;
    }
    return count;
}

// The biggest even S that is within the limit (24 today); only used in the error message.
long long pbo_largest_allowed_S() {
    long long S = 2;
    while (pbo_combination_count(S + 2, MAX_PBO_COMBINATIONS) <= MAX_PBO_COMBINATIONS) S += 2;
    return S;
}

// The Sharpe ratio of one strategy over some rows, not annualized. A constant column has none:
// -infinity, so it is never picked as the in-sample winner.
double plain_sharpe(const std::vector<double>& col) {
    double mean = seq_mean(col);
    double sd = seq_sd_sample(col, mean);
    if (sd == 0.0 || is_constant(col)) return -std::numeric_limits<double>::infinity();
    return mean / sd;
}

// Recursively builds every K-element subset of {0, ..., S-1}, in
// lexicographic order, by choosing elements left to right in increasing
// order. This simple "choose the next element from where you left off"
// recursion is a standard way to produce combinations already in lex order,
// with no separate sorting step needed.
//
// To keep memory small the finished subsets are appended to ONE flat array of
// bytes (K bytes per subset, one byte per block number) instead of one
// std::vector<int> per subset, which cost ~108 bytes each. (A block number is
// below S, and S is at most 24 here -- see MAX_PBO_COMBINATIONS -- so it fits
// in a byte.)
void generate_combinations(int S, int K, int start, std::vector<unsigned char>& current,
                            std::vector<unsigned char>& out) {
    if (static_cast<int>(current.size()) == K) {
        out.insert(out.end(), current.begin(), current.end());
        return;
    }
    // Stop early once there are no longer enough remaining elements to
    // finish a K-element subset.
    for (int v = start; v <= S - (K - static_cast<int>(current.size())); ++v) {
        current.push_back(static_cast<unsigned char>(v));
        generate_combinations(S, K, v + 1, current, out);
        current.pop_back();
    }
}

} // namespace

int cmd_pbo(const std::map<std::string, std::string>& flags) {
    // A misspelled flag must be an error, not silently ignored: `--s 4` (lower case) used to
    // be dropped and the command ran with the default S=16 (see reject_unknown_flags).
    reject_unknown_flags(flags, {"matrix", "S", "out"}, "pbo");
    std::string matrix_path = require_flag(flags, "matrix");
    long long S = parse_int_strict(optional_flag(flags, "S", "16"), "--S");
    std::string out_path = require_flag(flags, "out");

    std::vector<std::string> column_names;
    std::vector<std::vector<double>> rows = read_matrix_csv(matrix_path, &column_names);
    long long T = static_cast<long long>(rows.size());
    long long N = static_cast<long long>(column_names.size());

    // BUG FIX (notes/ML_SPEC.md "Integration notes"): S=0 used to sail past the
    // "even" and "S > T" checks below (0 is even and not > T), then crash with an
    // integer divide-by-zero at `T % S` a few lines down. A negative S happened to
    // be rejected too, but only "by accident" (via std::vector's internal
    // max_size() check on a huge/negative-as-unsigned count) -- reject both
    // directly and clearly here instead of relying on that.
    if (S <= 0) throw std::runtime_error("--S must be a positive even number, got " + std::to_string(S));
    if (S % 2 != 0) throw std::runtime_error("--S must be even, got " + std::to_string(S));
    if (S > T) {
        throw std::runtime_error("--S (" + std::to_string(S) + ") must not exceed the number of rows (" +
                                  std::to_string(T) + ") in " + matrix_path);
    }
    // BUG FIX (notes/ML_SPEC.md section 10): refuse a split count that would exhaust memory or
    // take forever -- BEFORE building anything. The old code only checked S > 0, even, and
    // S <= T, then stored all C(S, S/2) subsets in memory: `--S 40` on a 60-row matrix meant
    // 1.4e11 subsets (~15 TB) and ended in "Error: std::bad_alloc" (or a crash) after eating
    // the machine's memory; even S=26 needs over 1 GB and a minute.
    if (pbo_combination_count(S, MAX_PBO_COMBINATIONS) > MAX_PBO_COMBINATIONS) {
        throw std::runtime_error("--S " + std::to_string(S) + " would need C(" + std::to_string(S) + "," +
                                  std::to_string(S / 2) + ") combinations, more than the limit of " +
                                  std::to_string(MAX_PBO_COMBINATIONS) + " (the largest allowed S is " +
                                  std::to_string(pbo_largest_allowed_S()) + "); use a smaller --S");
    }
    // Same hard-error policy as cmd_bootstrap.cpp, and for the same reason (notes/ML_SPEC.md
    // "Integration notes", pass 3): reject a non-finite (inf) cell too, not just NaN, so a
    // stray "inf"/"-inf" in the input can never quietly poison a Sharpe ratio downstream.
    for (const auto& row : rows) {
        for (double v : row) {
            if (!std::isfinite(v)) {
                throw std::runtime_error("matrix in " + matrix_path +
                                          " contains a missing or non-finite (inf) value; pbo needs a "
                                          "complete, finite matrix");
            }
        }
    }

    // Drop the first (T mod S) rows, then split the rest into S equal
    // contiguous blocks.
    long long remainder = T % S;
    long long kept = T - remainder;
    long long block_size = kept / S;
    std::vector<std::pair<long long, long long>> block_range(S); // [first_row, last_row] inclusive, into `rows`
    for (long long b = 0; b < S; ++b) {
        long long first = remainder + b * block_size;
        block_range[b] = {first, first + block_size - 1};
    }

    // Every way to choose S/2 of the S blocks to be "in sample", in
    // lexicographic order of the chosen block-index set. `combos` holds them
    // back to back: subset number c occupies bytes [c*K, c*K + K).
    const int K = static_cast<int>(S / 2);
    const size_t K_size = static_cast<size_t>(K);
    const long long C = pbo_combination_count(S, MAX_PBO_COMBINATIONS); // exact: it is <= the limit here
    std::vector<unsigned char> combos;
    combos.reserve(static_cast<size_t>(C) * K_size);
    std::vector<unsigned char> current;
    generate_combinations(static_cast<int>(S), K, 0, current, combos);

    std::vector<double> lambda_c(C);

    int nthreads = 1;
#ifdef _OPENMP
    nthreads = omp_get_max_threads();
#endif
    // An exception must never leave an OpenMP loop (it would call std::terminate() and the
    // program would die with exit code 3 instead of a clean "Error: ..."). Each combination's
    // work runs inside `trap`, which remembers the first error; we re-throw it after the loop.
    // See parallel_guard.hpp.
    ParallelErrorTrap trap;
#pragma omp parallel for schedule(dynamic) num_threads(nthreads)
    for (long long c = 0; c < C; ++c) {
        trap.run([&] {
            std::vector<char> is_chosen(S, 0);
            const unsigned char* chosen_blocks = &combos[static_cast<size_t>(c) * K_size];
            for (size_t j = 0; j < K_size; ++j) is_chosen[chosen_blocks[j]] = 1;

            // Walk the blocks in order, in-sample and out-of-sample rows each
            // collected in ascending (true time) order.
            std::vector<int> is_rows, oos_rows;
            for (long long b = 0; b < S; ++b) {
                for (long long r = block_range[b].first; r <= block_range[b].second; ++r) {
                    (is_chosen[b] ? is_rows : oos_rows).push_back(static_cast<int>(r));
                }
            }

            std::vector<double> sharpe_is(N), sharpe_oos(N);
            for (long long k = 0; k < N; ++k) {
                std::vector<double> is_col(is_rows.size()), oos_col(oos_rows.size());
                for (size_t i = 0; i < is_rows.size(); ++i) is_col[i] = rows[is_rows[i]][k];
                for (size_t i = 0; i < oos_rows.size(); ++i) oos_col[i] = rows[oos_rows[i]][k];

                sharpe_is[k] = plain_sharpe(is_col);
                sharpe_oos[k] = plain_sharpe(oos_col);
            }

            // n* = the strategy with the best in-sample Sharpe (ties -> lowest index).
            long long n_star = 0;
            for (long long k = 1; k < N; ++k) {
                if (sharpe_is[k] > sharpe_is[n_star]) n_star = k;
            }

            long long worse_count = 0;
            for (long long k = 0; k < N; ++k) {
                if (sharpe_oos[k] < sharpe_oos[n_star]) ++worse_count;
            }
            double omega = (1.0 + static_cast<double>(worse_count)) / (static_cast<double>(N) + 1.0);
            lambda_c[c] = std::log(omega / (1.0 - omega));
        });
    }
    trap.rethrow_if_failed();

    long long overfit_count = 0;
    for (double lc : lambda_c) {
        if (lc <= 0.0) ++overfit_count;
    }
    double pbo = static_cast<double>(overfit_count) / static_cast<double>(C);

    // --out holds ONLY the per-combination table, 0-based `combo_index` to
    // match the Python reference's own loop index; the single PBO number
    // goes in a separate companion file -- see notes/ML_SPEC.md
    // "Integration notes" (same reasoning as cmd_bootstrap.cpp).
    //
    // Both files are written through open_output_file() / finish_output_file(): a write that
    // fails part-way (disk full, ...) is an "Error: ..." and exit code 1, not a silently
    // truncated file (notes/ML_SPEC.md section 11).
    std::ofstream out = open_output_file(out_path);
    out << "combo_index,lambda_c\n";
    for (long long c = 0; c < C; ++c) {
        out << c << ',' << fmt17g(lambda_c[c]) << '\n';
    }
    finish_output_file(out, out_path);

    const std::string summary_file = summary_path(out_path);
    std::ofstream summary = open_output_file(summary_file, "summary output");
    summary << "pbo\n" << fmt17g(pbo) << '\n';
    finish_output_file(summary, summary_file, "summary output");

    return 0;
}
