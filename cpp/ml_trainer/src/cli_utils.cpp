// cli_utils.cpp -- see cli_utils.hpp for the plain-words explanation.
#include "cli_utils.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>

std::string trim(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::vector<std::string> split_csv_line(const std::string& line) {
    if (line.find('"') != std::string::npos) {
        throw std::runtime_error("quoted cells are not supported: " + line.substr(0, 80));
    }
    std::vector<std::string> out;
    std::string cur;
    for (char c : line) {
        if (c == ',') {
            out.push_back(cur);
            cur.clear();
        } else if (c != '\r') { // tolerate Windows line endings
            cur.push_back(c);
        }
    }
    out.push_back(cur);
    return out;
}

std::vector<std::string> read_text_lines(const std::string& path) {
    // Binary mode: we want the raw bytes (no hidden CRLF translation, no special
    // meaning for a Ctrl-Z byte), so the '\r' check below sees what is really there.
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("cannot open file: " + path);
    }
    // Read the file in 64 KB chunks. (Deliberately NOT the one-liner
    // std::string(std::istreambuf_iterator<char>(in), {}): in this compiler's
    // libstdc++ 13.1 that constructor calls _M_dispose() on a string whose length is not
    // set yet, which the UBSan "unreachable" check -- correctly -- traps on as soon as the
    // file is longer than 15 bytes and the leftover stack garbage happens to be > 15.)
    std::string text;
    std::vector<char> chunk(65536);
    while (in) {
        in.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
        text.append(chunk.data(), static_cast<size_t>(in.gcount()));
    }
    if (in.bad()) { // the disk failed part-way: do not go on with half a file
        throw std::runtime_error("error while reading file: " + path);
    }

    // Every '\r' must be the first half of a "\r\n" pair (a Windows line ending).
    // A '\r' on its own is the old classic-Mac line ending: refuse it, loudly.
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\r' && (i + 1 >= text.size() || text[i + 1] != '\n')) {
            throw std::runtime_error(path + ": found a carriage return ('\\r') that is not followed by a "
                                     "newline (byte " + std::to_string(i) + "); old Mac-style line endings "
                                     "are not supported -- re-save the file with LF or CRLF line endings");
        }
    }

    // Cut the text into lines at each '\n' (dropping the '\r' of a "\r\n" pair).
    // Like std::getline: "a\nb\n" gives {"a", "b"} (no phantom empty last line),
    // while "a\n\n" gives {"a", ""} (a real blank line is kept).
    std::vector<std::string> lines;
    size_t start = 0;
    while (start < text.size()) {
        size_t newline_pos = text.find('\n', start);
        size_t end = (newline_pos == std::string::npos) ? text.size() : newline_pos;
        size_t stop = end;
        if (stop > start && text[stop - 1] == '\r') --stop; // the '\r' of "\r\n"
        lines.push_back(text.substr(start, stop - start));
        start = end + 1;
    }
    return lines;
}

void reject_unknown_flags(const std::map<std::string, std::string>& flags,
                          const std::vector<std::string>& allowed, const std::string& command) {
    for (const auto& entry : flags) {
        if (std::find(allowed.begin(), allowed.end(), entry.first) == allowed.end()) {
            std::string list;
            for (const std::string& name : allowed) list += " --" + name;
            throw std::runtime_error("unknown flag --" + entry.first + " for '" + command +
                                     "' (allowed:" + list + ")");
        }
    }
}

std::map<std::string, std::string> parse_flags(int argc, char** argv, int start) {
    std::map<std::string, std::string> flags;
    for (int i = start; i < argc; ++i) {
        std::string tok = argv[i];
        if (tok.rfind("--", 0) != 0) {
            throw std::runtime_error("unexpected argument '" + tok + "' (flags must start with --)");
        }
        std::string name = tok.substr(2);
        auto eq = name.find('=');
        if (eq != std::string::npos) {
            // "--name=value" form.
            flags[name.substr(0, eq)] = name.substr(eq + 1);
        } else {
            // "--name value" form: the next argv token is the value.
            if (i + 1 >= argc) {
                throw std::runtime_error("flag --" + name + " is missing its value");
            }
            flags[name] = argv[i + 1];
            ++i;
        }
    }
    return flags;
}

std::string require_flag(const std::map<std::string, std::string>& flags, const std::string& name) {
    auto it = flags.find(name);
    if (it == flags.end()) {
        throw std::runtime_error("missing required flag: --" + name);
    }
    return it->second;
}

std::string optional_flag(const std::map<std::string, std::string>& flags, const std::string& name,
                           const std::string& default_value) {
    auto it = flags.find(name);
    return it == flags.end() ? default_value : it->second;
}

std::string fmt17g(double x) {
    if (std::isnan(x)) return "nan";
    if (std::isinf(x)) return x > 0 ? "inf" : "-inf";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", x);
    return std::string(buf);
}

double parse_double_strict(const std::string& text, const std::string& context) {
    std::string t = trim(text);
    if (t.empty()) {
        throw std::runtime_error("expected a number but found an empty value at " + context);
    }
    const char* start = t.c_str();
    char* end = nullptr;
    double v = std::strtod(start, &end);
    // strtod also reads hexadecimal numbers ("0x1p3") and "nan(7)". Neither belongs in a data
    // file, and the Python trainer refuses them too.
    if (end != start + t.size() || t.find_first_of("xX(") != std::string::npos) {
        throw std::runtime_error("non-numeric cell '" + text + "' at " + context);
    }
    return v;
}

std::string summary_path(const std::string& out_path) {
    // Split off the directory (everything up to and including the last '/'
    // or '\\', so this works with paths typed either way on Windows).
    size_t slash = out_path.find_last_of("/\\");
    std::string dir = (slash == std::string::npos) ? "" : out_path.substr(0, slash + 1);
    std::string filename = (slash == std::string::npos) ? out_path : out_path.substr(slash + 1);
    // Drop the filename's extension (everything from the last '.' onward),
    // same as Python's Path.stem.
    size_t dot = filename.find_last_of('.');
    std::string stem = (dot == std::string::npos) ? filename : filename.substr(0, dot);
    return dir + stem + "_summary.csv";
}

std::ofstream open_output_file(const std::string& path, const std::string& what) {
    std::ofstream out(path);
    if (!out.is_open()) {
        throw std::runtime_error("cannot open " + what + " file for writing: " + path);
    }
    return out;
}

void finish_output_file(std::ofstream& out, const std::string& path, const std::string& what) {
    // 1. Push everything still waiting in the program's write buffer out to the file. A write
    //    that fails here (disk full, drive gone, pipe closed) puts the stream into its "failed"
    //    state -- as does a write that failed earlier, whose later `out << ...` were then no-ops.
    out.flush();
    bool ok = !out.fail(); // fail() is true if the stream's failbit OR badbit is set

    // 2. Close the file. Closing flushes once more and can fail too (typical for network drives
    //    that only report a full disk when the file is closed). Close even after a failure so the
    //    operating-system handle is released before the error travels up to main().
    if (out.is_open()) {
        out.close();
        ok = ok && !out.fail();
    }
    if (ok) return;

    // (The operating system's own error number is deliberately NOT quoted: Windows reports a
    // closed pipe as "Invalid argument", which would only mislead. The usual suspects are listed.)
    throw std::runtime_error("failed while writing the " + what + " file " + path +
                             ": not all of the data could be written (disk full? drive or network "
                             "share gone? the program reading it stopped?). "
                             "The file is incomplete -- do not use it");
}

long long parse_int_strict(const std::string& text, const std::string& context) {
    std::string t = trim(text);
    if (t.empty()) {
        throw std::runtime_error("expected an integer but found an empty value at " + context);
    }
    const char* start = t.c_str();
    char* end = nullptr;
    long long v = std::strtoll(start, &end, 10);
    if (end != start + t.size()) {
        throw std::runtime_error("non-integer value '" + text + "' at " + context);
    }
    return v;
}

uint64_t parse_seed_u64(const std::string& text, const std::string& context) {
    std::string t = trim(text);
    if (t.empty()) {
        throw std::runtime_error("expected an integer but found an empty value at " + context);
    }
    bool negative = false;
    size_t start_idx = 0;
    if (t[0] == '+' || t[0] == '-') {
        negative = (t[0] == '-');
        start_idx = 1;
    }
    std::string digits = t.substr(start_idx);
    if (digits.empty() || digits.find_first_not_of("0123456789") != std::string::npos) {
        throw std::runtime_error("non-integer value '" + text + "' at " + context);
    }
    // uint64_t arithmetic wraps around at 2^64, so this keeps exactly the low 64 bits of a
    // number of any length.
    uint64_t mag = 0;
    for (char c : digits) mag = mag * 10 + static_cast<uint64_t>(c - '0');
    // Two's-complement negation, matching Python's `(-mag) & MASK64`.
    return negative ? (static_cast<uint64_t>(0) - mag) : mag;
}
