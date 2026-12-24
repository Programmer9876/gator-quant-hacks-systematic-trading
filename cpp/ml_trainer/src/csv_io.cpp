// csv_io.cpp -- see csv_io.hpp for the plain-words explanation.
#include "csv_io.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "cli_utils.hpp"
#include "date_utils.hpp"

namespace {

const double NAN_VALUE = std::numeric_limits<double>::quiet_NaN();
// Sentinel meaning "this row's target_end was left blank". It is only ever
// allowed on rows whose y is also blank (checked below); every row that is
// used for training has y != NaN and therefore a real target_end_day.
const long long NO_DAY = std::numeric_limits<long long>::min();

// Reads every non-blank line of a file. Blank lines (just whitespace) are
// skipped, which lets a file end with a trailing newline without trouble.
// Only safe for formats where a real data row can never be entirely blank
// (the main dataset and matrix CSVs: every row has at least a row_id, or at
// least one comma, even when every individual cell is empty) -- see
// read_lines_keep_blanks() below for the one format where that is NOT true.
//
// The actual file reading lives in read_text_lines() (cli_utils.cpp), shared by
// every input file: it removes the Windows "\r\n" endings and refuses a file
// that uses bare "\r" (old Mac) line endings, which used to be read as ONE
// giant line (notes/ML_SPEC.md section 10).
std::vector<std::string> read_lines(const std::string& path) {
    std::vector<std::string> lines;
    for (std::string& line : read_text_lines(path)) {
        if (!trim(line).empty()) lines.push_back(std::move(line));
    }
    return lines;
}

// Reads every line of a file, KEEPING blank ones (a file that ends with a
// newline gets no extra empty last line -- that is read_text_lines()'s rule,
// the same as std::getline's).
//
// This is used ONLY for the single-column series format (--series/--x/--y):
// see src/ml/make_synthetic.py's write_series_csv for why a genuinely blank
// LINE there means "this value is NaN" and must be kept at its position,
// not silently dropped like read_lines() does above. Dropping it would
// shift every later value's row index -- exactly the bug that used to make
// Python's permtest crash with mismatched x/y shapes once nan_frac > 0, and
// the same bug here in C++ would have silently misaligned pairs instead of
// crashing (see notes/ML_SPEC.md "Integration notes").
std::vector<std::string> read_lines_keep_blanks(const std::string& path) {
    return read_text_lines(path);
}

} // namespace

Dataset read_dataset_csv(const std::string& path) {
    std::vector<std::string> lines = read_lines(path);
    if (lines.empty()) {
        throw std::runtime_error("dataset file is empty: " + path);
    }

    std::vector<std::string> header = split_csv_line(lines[0]);
    if (header.size() < 4 || header[0] != "row_id" || header[1] != "decision_ts" ||
        header[2] != "target_end" || header[3] != "y") {
        throw std::runtime_error(
            "dataset header must start with row_id,decision_ts,target_end,y in file: " + path);
    }

    Dataset ds;
    size_t ncols = header.size();
    size_t p = ncols - 4;
    for (size_t k = 0; k < p; ++k) ds.feature_names.push_back(header[4 + k]);

    long long prev_decision_day = std::numeric_limits<long long>::min();
    for (size_t li = 1; li < lines.size(); ++li) {
        size_t row_index = li - 1; // 0-based data row index, used in error messages
        std::vector<std::string> cells = split_csv_line(lines[li]);
        if (cells.size() != ncols) {
            throw std::runtime_error("ragged row at data row " + std::to_string(row_index) +
                                      " in " + path + ": expected " + std::to_string(ncols) +
                                      " columns, got " + std::to_string(cells.size()));
        }

        std::string rid = trim(cells[0]);
        if (rid.empty()) {
            throw std::runtime_error("empty row_id at data row " + std::to_string(row_index) +
                                      " in " + path);
        }

        std::string dctx = "data row " + std::to_string(row_index) + ", column decision_ts in " + path;
        std::string decision_ts_text = trim(cells[1]);
        if (decision_ts_text.empty()) {
            throw std::runtime_error("empty decision_ts at " + dctx);
        }
        long long decision_day = parse_iso_date_to_day_number(decision_ts_text, dctx);

        // Spec requires the file to already be sorted by decision_ts
        // (ascending, ties allowed). We check that here and refuse to run
        // on a file that is not sorted, rather than silently re-sorting it
        // (a silent re-sort could hide a real bug in whatever produced the
        // file).
        if (decision_day < prev_decision_day) {
            throw std::runtime_error("decision_ts not sorted ascending at data row " +
                                      std::to_string(row_index) + " (row_id=" + rid + ") in " + path);
        }
        prev_decision_day = decision_day;

        std::string target_end_text = trim(cells[2]);
        long long target_end_day = NO_DAY;
        if (!target_end_text.empty()) {
            std::string tctx = "data row " + std::to_string(row_index) + ", column target_end in " + path;
            target_end_day = parse_iso_date_to_day_number(target_end_text, tctx);
            // Such a row would count as realized for test rows decided months before its own
            // features existed.
            if (target_end_day < decision_day) {
                throw std::runtime_error("target_end is before decision_ts at data row " +
                                          std::to_string(row_index) + " (row_id=" + rid + ") in " + path);
            }
        }

        std::string y_text = trim(cells[3]);
        double y = NAN_VALUE;
        if (!y_text.empty()) {
            std::string yctx = "data row " + std::to_string(row_index) + ", column y in " + path;
            y = parse_double_strict(y_text, yctx);
        }

        // A row that will ever be used for TRAINING (y not NaN) must know
        // when its target window ended, otherwise the purge/embargo rule
        // (section 2 of the spec) has nothing to compare against.
        if (!std::isnan(y) && target_end_day == NO_DAY) {
            throw std::runtime_error("row_id=" + rid + " in " + path +
                                      " has a value for y but target_end is blank");
        }

        std::vector<double> feats(p, NAN_VALUE);
        for (size_t k = 0; k < p; ++k) {
            std::string ftext = trim(cells[4 + k]);
            if (!ftext.empty()) {
                std::string fctx = "data row " + std::to_string(row_index) + ", column " +
                                    ds.feature_names[k] + " in " + path;
                feats[k] = parse_double_strict(ftext, fctx);
            }
        }

        ds.row_id.push_back(rid);
        ds.decision_ts.push_back(decision_ts_text);
        ds.decision_day.push_back(decision_day);
        ds.target_end_day.push_back(target_end_day);
        ds.y.push_back(y);
        ds.X.push_back(std::move(feats));
    }

    return ds;
}

std::vector<double> read_single_column_csv(const std::string& path) {
    // Uses read_lines_keep_blanks(), NOT read_lines(): a blank line here is a
    // real data value (NaN), not formatting noise -- see that function's
    // comment and notes/ML_SPEC.md "Integration notes".
    std::vector<std::string> lines = read_lines_keep_blanks(path);
    if (lines.empty()) {
        throw std::runtime_error("file is empty: " + path);
    }
    std::vector<double> out;
    for (size_t li = 1; li < lines.size(); ++li) { // line 0 is the header, skipped
        // split_csv_line on a blank line returns one empty cell, same as a
        // line that has a cell but it's empty -- both mean NaN here.
        std::vector<std::string> cells = split_csv_line(lines[li]);
        std::string text = cells.empty() ? "" : trim(cells[0]);
        std::string ctx = "line " + std::to_string(li + 1) + " in " + path;
        out.push_back(text.empty() ? NAN_VALUE : parse_double_strict(text, ctx));
    }
    return out;
}

std::vector<std::vector<double>> read_matrix_csv(const std::string& path,
                                                  std::vector<std::string>* column_names_out) {
    std::vector<std::string> lines = read_lines(path);
    if (lines.empty()) {
        throw std::runtime_error("file is empty: " + path);
    }
    std::vector<std::string> header = split_csv_line(lines[0]);
    if (column_names_out) *column_names_out = header;
    size_t ncols = header.size();

    std::vector<std::vector<double>> rows;
    for (size_t li = 1; li < lines.size(); ++li) {
        std::vector<std::string> cells = split_csv_line(lines[li]);
        if (cells.size() != ncols) {
            throw std::runtime_error("ragged row at line " + std::to_string(li + 1) + " in " + path +
                                      ": expected " + std::to_string(ncols) + " columns, got " +
                                      std::to_string(cells.size()));
        }
        std::vector<double> row(ncols, NAN_VALUE);
        for (size_t k = 0; k < ncols; ++k) {
            std::string text = trim(cells[k]);
            if (!text.empty()) {
                std::string ctx = "line " + std::to_string(li + 1) + ", column " + std::to_string(k) +
                                   " in " + path;
                row[k] = parse_double_strict(text, ctx);
            }
        }
        rows.push_back(std::move(row));
    }
    return rows;
}
