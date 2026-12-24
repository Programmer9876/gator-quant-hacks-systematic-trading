// cli_utils.hpp
//
// Small shared helpers used by every subcommand:
//  - parse_flags(): turns "--data foo.csv --block 10" into a lookup table.
//  - reject_unknown_flags(): refuses a flag the command does not know (a typo).
//  - fmt17g(): prints a double the way the spec requires (%.17g, with NaN
//    and +/-infinity spelled out the same way Python's `repr()` does, so a
//    text diff between the C++ output and the Python output is meaningful).
//  - parse_double_strict() / parse_int_strict(): turn text into a number,
//    throwing a clear error if the text is not a valid number (used for
//    CSV cells and config values alike).
//  - read_text_lines(): reads an input file into lines (one place for all files).
//  - open_output_file() / finish_output_file(): the ONE way every command writes a result
//    file, so that a write that fails (disk full, drive gone, pipe closed) is reported.
#pragma once

#include <cstdint>
#include <fstream>
#include <map>
#include <string>
#include <vector>

// Parses argv[start..argc-1] as a sequence of "--name value" or
// "--name=value" pairs into a name->value map. Throws if a "--name" has no
// value following it.
std::map<std::string, std::string> parse_flags(int argc, char** argv, int start);

// Returns flags.at(name), or throws a clear "missing required flag" error
// if it is not present.
std::string require_flag(const std::map<std::string, std::string>& flags, const std::string& name);

// Throws a clear error if `flags` contains any name that is not in `allowed`.
// parse_flags() accepts ANY "--name", and each command only looks up the names
// it knows -- so a typo such as "--s 4" (instead of "--S 4") used to be ignored
// silently and the command ran with its default. Every cmd_*() calls this first
// so a misspelled or unknown flag is refused instead (like Python's argparse
// does). `command` is only used in the error message.
void reject_unknown_flags(const std::map<std::string, std::string>& flags,
                          const std::vector<std::string>& allowed, const std::string& command);

// Returns flags.at(name) if present, else default_value.
std::string optional_flag(const std::map<std::string, std::string>& flags, const std::string& name,
                           const std::string& default_value);

// Formats a double exactly as the spec requires: "%.17g", except NaN/inf
// are printed as the literal words "nan"/"inf"/"-inf" (matching Python's
// repr() of those same special values) so results compare cleanly as text.
std::string fmt17g(double x);

// Strict numeric parsing: the WHOLE string (after trimming whitespace) must
// be a valid number, otherwise std::runtime_error is thrown with `context`
// describing where the bad value came from (e.g. "row 5, column foo").
// Decimal digits only: no "0x1p3", no "nan(7)" -- the same rules as decimal_number()
// and whole_number() in src/ml/trainer_py.py.
double parse_double_strict(const std::string& text, const std::string& context);
long long parse_int_strict(const std::string& text, const std::string& context);

// Parses a --seed value exactly the way the Python reference's SplitMix64
// constructor treats it: `int(seed) & MASK64` -- i.e. the low 64 BITS of
// whatever (possibly huge, possibly negative) integer was typed, never
// rejected or silently clamped to the signed 64-bit range. A plain
// `parse_int_strict` + cast to uint64_t is NOT the same thing: it goes
// through `strtoll`, which silently SATURATES at 2^63-1 for anything >=
// 2^63 instead of wrapping, so e.g. seed 2^63+12345 would quietly become
// 2^63-1 (a completely different RNG stream) rather than 2^63+12345 mod
// 2^64 -- see notes/ML_SPEC.md "Integration notes".
uint64_t parse_seed_u64(const std::string& text, const std::string& context);

// Trims leading/trailing ASCII whitespace.
std::string trim(const std::string& s);

// Given an --out path like "dir/preds.csv", returns "dir/preds_summary.csv"
// -- the single aggregate number(s) for a heavy-statistics command (bootstrap
// quantiles, pbo's PBO value, permtest's r_obs/p_value) go in this companion
// file, never appended into --out itself. This mirrors Python's
// _summary_path() exactly so both trainers write the same two files with the
// same two names (see notes/ML_SPEC.md "Integration notes").
std::string summary_path(const std::string& out_path);

// ---------------------------------------------------------------------------------------
// Writing result files (notes/ML_SPEC.md section 11).
//
// Opening a file for writing can succeed and the writes can still fail afterwards: the disk
// fills up, a network drive or USB stick disappears, or the program reading a pipe hangs up.
// A std::ofstream then quietly switches into a "failed" state, every later `out << ...` does
// nothing, and a program that only checked "did the file open?" used to carry on, print
// nothing and exit with code 0 -- leaving a TRUNCATED result file that the caller (a script
// that only looks at the exit code) would trust. Every command now writes through these two
// functions instead:
//
//     std::ofstream out = open_output_file(path);      // throws if the file cannot be opened
//     out << ...;                                       // write everything
//     finish_output_file(out, path);                    // throws if ANY write failed
//
// `what` only changes the wording of the error message ("output" or "summary output").
// The error is a std::runtime_error, so main() prints "Error: ..." and exits with code 1.
// A file that failed part-way is left on disk as it is (like cp or Python do) -- the message
// says it is incomplete, and the non-zero exit code is how a script finds out.
// ---------------------------------------------------------------------------------------

// Opens `path` for writing (an existing file is overwritten). Throws "cannot open ... file for
// writing" if it cannot be opened.
std::ofstream open_output_file(const std::string& path, const std::string& what = "output");

// Call once everything has been written. Flushes what is still buffered, CLOSES the file, and
// throws if any earlier write, the final flush or the close failed. After it returns normally
// the whole file has been handed to the operating system.
void finish_output_file(std::ofstream& out, const std::string& path, const std::string& what = "output");

// Splits a line on commas. No quoting support -- this project's CSV files
// never contain commas inside a field, which keeps the reader tiny and easy
// to follow (documented in README.md). A line with a double quote is refused:
// a quoted comma would shift every cell after it.
std::vector<std::string> split_csv_line(const std::string& line);

// Reads a whole text file and returns its lines, line endings removed. This is
// the ONE place every input file (dataset, config, series, matrix) is read, and
// it mirrors read_text_lines() in src/ml/trainer_py.py so both trainers split a
// file into lines identically:
//   * a line ends at LF (the "newline" character); a CR (carriage return)
//     directly before it -- the Windows CRLF pair -- is dropped;
//   * a file ending in a newline does not get an extra empty last line (blank
//     lines in the middle ARE returned -- callers decide whether to skip them);
//   * a "bare" CR (one NOT followed by LF: classic-Mac / Excel "CSV
//     (Macintosh)" line endings) throws a clear error. std::getline used to see
//     such a file as ONE giant line, so the whole file became the header and a
//     dataset gave "success, 0 rows" (notes/ML_SPEC.md section 10).
// Throws std::runtime_error if the file cannot be opened or a read fails part-way.
std::vector<std::string> read_text_lines(const std::string& path);
