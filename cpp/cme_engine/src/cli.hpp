// cli.hpp -- reads "--name value" options and writes small tables.
#pragma once

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include "mat.hpp"
#include "panel.hpp"

namespace cme {

class Args {
public:
    Args(int argc, char** argv, int from) {
        for (int i = from; i < argc; ++i) {
            const std::string a = argv[i];
            if (a.rfind("--", 0) != 0) throw std::runtime_error("unexpected argument: " + a);
            const bool alone = i + 1 >= argc || std::string(argv[i + 1]).rfind("--", 0) == 0;
            const std::string name = a.substr(2);
            v_[name] = alone ? "1" : argv[++i];
            if (alone) bare_.insert(name); else bare_.erase(name);
        }
    }
    // A name without a value is a "yes" for flag() only: read as a number it would be a risk of 100% a year, as a path a file named 1.
    std::string str(const std::string& k, const std::string& def) {
        used_[k] = true;
        if (bare_.count(k)) throw std::runtime_error("--" + k + " needs a value");
        const auto it = v_.find(k);
        return it == v_.end() ? def : it->second;
    }
    double num(const std::string& k, double def) {
        const std::string s = str(k, "");
        if (!v_.count(k)) return def;
        std::size_t n = 0;
        double x = kNaN;
        try { x = std::stod(s, &n); } catch (const std::exception&) { n = 0; }
        if (s.empty() || n != s.size() || !std::isfinite(x)) throw std::runtime_error("not a number: --" + k + " " + s);
        return x;
    }
    int integer(const std::string& k, int def) {
        const double x = num(k, def);
        if (std::fabs(x) > 2e9 || x != static_cast<int>(x)) throw std::runtime_error("not a whole number: --" + k + " " + str(k, ""));
        return static_cast<int>(x);
    }
    // A date must be a real day. A year alone, 2013, would be a day before all data, and the program would silently begin at the first row.
    int day(const std::string& k, int def) {
        const int x = integer(k, def);
        if (v_.count(k) && !a_day(x)) throw std::runtime_error("not a date (yyyymmdd): --" + k + " " + str(k, ""));
        return x;
    }
    int year(const std::string& k, int def) {
        const int x = integer(k, def);
        if (v_.count(k) && (x < 1000 || x > 9999)) throw std::runtime_error("not a year: --" + k + " " + str(k, ""));
        return x;
    }
    // "--whole" alone means yes. Python writes whole=False as "--whole False": that must not switch it on.
    bool flag(const std::string& k) {
        const std::string s = bare_.count(k) ? "1" : str(k, "0");
        used_[k] = true;
        for (const char* w : {"1", "true", "True", "yes", "on"}) if (s == w) return true;
        for (const char* w : {"0", "false", "False", "no", "off"}) if (s == w) return false;
        throw std::runtime_error("neither yes nor no: --" + k + " " + s);
    }
    void done() const { for (const auto& [k, x] : v_) if (!used_.count(k)) throw std::runtime_error("unknown option --" + k + " " + x); }

private:
    std::map<std::string, std::string> v_;
    std::map<std::string, bool> used_;
    std::set<std::string> bare_;                    // given without a value
};

inline std::vector<std::string> split(const std::string& s, char by = ',') {
    std::vector<std::string> out;
    std::string w;
    for (char c : s) { if (c == by) { if (!w.empty()) out.push_back(w); w.clear(); } else w += c; }
    if (!w.empty()) out.push_back(w);
    return out;
}

// A list of traders. Nobody would hold nothing (and `orders` would sell all there is); the same name twice would count twice.
inline std::vector<std::string> some_names(const std::string& option, const std::string& s) {
    const auto names = split(s);
    if (names.empty()) throw std::runtime_error(option + " needs at least one name");
    if (std::set<std::string>(names.begin(), names.end()).size() != names.size()) throw std::runtime_error(option + " names somebody twice: " + s);
    return names;
}

// A file that is being written: it has a name of its own (<path>.<process>.part) until finish() gives it the real one. So whoever reads
// the real name finds a complete file, the old one or the new one, also when two programs write it at once or one of them fails.
class OutFile : public std::ofstream {
public:
    OutFile() = default;
    OutFile(const std::string& path, std::ios::openmode how) {
        namespace fs = std::filesystem;
        std::error_code none;
        const bool there = fs::exists(path, none);
        path_ = there ? fs::canonical(path, none).string() : path;                   // behind a link: the file itself is replaced
        if (!there || fs::is_regular_file(path_, none)) {
#ifdef _WIN32
            part_ = path_ + "." + std::to_string(_getpid()) + ".part";
#else
            part_ = path_ + "." + std::to_string(getpid()) + ".part";
#endif
            if (there && !std::ofstream(path_, std::ios::app)) { setstate(std::ios::failbit); part_.clear(); return; }      // write-protected
        }
        open(part_.empty() ? path_ : part_, how);                                    // /dev/null and the like are written directly
    }
    OutFile(OutFile&& f) noexcept : std::ofstream(std::move(f)), path_(std::exchange(f.path_, {})), part_(std::exchange(f.part_, {})) {}
    OutFile& operator=(OutFile&& f) noexcept {
        drop();
        std::ofstream::operator=(std::move(f));
        path_ = std::exchange(f.path_, {}); part_ = std::exchange(f.part_, {});
        return *this;
    }
    ~OutFile() override { drop(); }
    bool finish() {
        close();
        if (fail()) return false;
        std::error_code wrong;
        if (!part_.empty()) std::filesystem::rename(part_, path_, wrong);
        if (!wrong) part_.clear();
        return !wrong;
    }

private:
    void drop() {
        if (part_.empty()) return;
        close();
        std::remove(part_.c_str());
        part_.clear();
    }
    std::string path_, part_;                        // part_ is empty when there is nothing to rename or to throw away
};

// Every file is opened and finished with these two, so that a wrong path or a full disk stops the program with an error.
inline OutFile open_out(const std::string& path, std::ios::openmode how = std::ios::out) {
    OutFile f(path, how);
    if (!f) throw std::runtime_error("cannot write " + path);
    return f;
}
inline void finish(OutFile& f, const std::string& path) {
    if (!f.finish()) throw std::runtime_error("cannot write " + path);
}

// Daily series side by side: date, then one column per name.
inline void write_series(const std::string& path, const std::vector<int>& date, int from, int to, const std::vector<std::string>& names, const std::vector<const Vec*>& cols) {
    OutFile f = open_out(path);
    f << "date";
    for (const auto& n : names) f << ',' << n;
    f << '\n';
    char b[40];
    for (int t = from; t < to; ++t) {
        f << date[static_cast<std::size_t>(t)];
        for (const Vec* c : cols) { std::snprintf(b, sizeof b, ",%.17g", (*c)[static_cast<std::size_t>(t)]); f << b; }
        f << '\n';
    }
    finish(f, path);
}

// A table: "T N" as two int32, then T x N doubles. A forecast ends with the fingerprint of the market data it was made from and
// a few words on how its trader was trained.
inline void write_mat(const std::string& path, const Mat& m, const std::uint64_t* data = nullptr, const std::string& training = "") {
    OutFile f = open_out(path, std::ios::binary);
    const std::int32_t h[2] = {m.T, m.N};
    f.write(reinterpret_cast<const char*>(h), sizeof h);
    f.write(reinterpret_cast<const char*>(m.a.data()), static_cast<std::streamsize>(m.a.size() * sizeof(double)));
    if (data) f.write(reinterpret_cast<const char*>(data), sizeof *data) << training;
    finish(f, path);
}

inline Mat read_mat(const std::string& path, std::uint64_t* data = nullptr, std::string* training = nullptr) {      // data = 0: no fingerprint in the file
    std::ifstream f(path, std::ios::binary);
    std::int32_t h[2] = {0, 0};
    f.read(reinterpret_cast<char*>(h), sizeof h);
    if (!f || h[0] <= 0 || h[1] <= 0 || h[0] > 10000000 || h[1] > 100000) throw std::runtime_error("cannot read " + path);
    Mat m(h[0], h[1]);
    f.read(reinterpret_cast<char*>(m.a.data()), static_cast<std::streamsize>(m.a.size() * sizeof(double)));
    if (data) *data = 0;
    if (data && f && f.peek() != std::char_traits<char>::eof()) f.read(reinterpret_cast<char*>(data), sizeof *data);
    if (training && f) training->assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    if (!f || f.peek() != std::char_traits<char>::eof()) throw std::runtime_error("wrong length: " + path);
    return m;
}

}  // namespace cme
