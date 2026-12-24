// csv_io.hpp
//
// Plain-words explanation: this file knows how to read the plain-text CSV
// (comma separated values) files this program uses as input, and turn them
// into plain C++ data (numbers, strings) that the rest of the program can
// work with. It deliberately does NOT support quoted fields ("a,b" as one
// cell) -- every file this project produces or consumes is simple enough
// not to need that, and skipping it keeps this reader short and easy to
// read. An empty cell always means "missing value" (NaN for numbers).
#pragma once

#include <string>
#include <vector>

// One row of the main training dataset (see notes/ML_SPEC.md section 1):
//   row_id,decision_ts,target_end,y,<feature columns...>
struct Dataset {
    std::vector<std::string> row_id;       // kept as text, written back verbatim
    std::vector<std::string> decision_ts;  // kept as text, written back verbatim
    std::vector<long long> decision_day;   // decision_ts converted to a day-number
    std::vector<long long> target_end_day; // target_end converted to a day-number
                                            // (only valid/used when y is not NaN --
                                            // see read_dataset_csv for the check)
    std::vector<double> y;                 // NaN means "not realized yet"
    std::vector<std::string> feature_names;
    std::vector<std::vector<double>> X;    // X[row][feature], NaN means missing
};

// Reads and fully validates a dataset CSV. Throws std::runtime_error (with a
// message naming the file/line/column) for: a missing file, a header that
// doesn't start with row_id,decision_ts,target_end,y, a ragged row (wrong
// number of columns), a quoted cell, a non-numeric feature/y cell, a badly
// formed date, a row with y present but target_end missing, a target_end
// before its own decision_ts, or decision_ts values that are not sorted in
// non-decreasing order.
Dataset read_dataset_csv(const std::string& path);

// Reads a single numeric column from a CSV with a one-line header (the
// header text itself is ignored -- only its presence is required, so the
// file is self-describing to a human reader). Empty cells become NaN.
// Used for `bootstrap`'s --series and `permtest`'s --x/--y.
std::vector<double> read_single_column_csv(const std::string& path);

// Reads a T-row by N-column numeric matrix from a CSV: one header line
// (column names, e.g. strategy names -- used only for the row's column
// count, not interpreted further) followed by T data rows of N numbers
// each. Used for `pbo`'s --matrix (a table of per-strategy returns, one
// strategy per column, one time period per row).
std::vector<std::vector<double>> read_matrix_csv(const std::string& path, std::vector<std::string>* column_names_out);
