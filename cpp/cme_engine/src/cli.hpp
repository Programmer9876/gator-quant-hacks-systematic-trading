// cli.hpp -- reads "--name value" options and writes small tables.
#pragma once

#include <cstdio>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "mat.hpp"

namespace cme {

class Args {
public:
    Args(int argc, char** argv, int from) {
        for (int i = from; i < argc; ++i) {
            const std::string a = argv[i];
            if (a.rfind("--", 0) != 0) throw std::runtime_error("unexpected argument: " + a);
            const bool alone = i + 1 >= argc || std::string(argv[i + 1]).rfind("--", 0) == 0;
            v_[a.substr(2)] = alone ? "1" : argv[++i];
        }
    }
    std::string str(const std::string& k, const std::string& def) { used_[k] = true; const auto it = v_.find(k); return it == v_.end() ? def : it->second; }
    double num(const std::string& k, double def) {
        const std::string s = str(k, "");
        if (s.empty()) return def;
        std::size_t n = 0;
        const double x = std::stod(s, &n);
        if (n != s.size()) throw std::runtime_error("not a number: --" + k + " " + s);
        return x;
    }
    int integer(const std::string& k, int def) {
        const double x = num(k, def);
        if (x != static_cast<int>(x)) throw std::runtime_error("not a whole number: --" + k);
        return static_cast<int>(x);
    }
    // "--whole" alone means yes. Python writes whole=False as "--whole False": that must not switch it on.
    bool flag(const std::string& k) {
        const std::string s = str(k, "0");
        for (const char* w : {"1", "true", "True", "yes", "on"}) if (s == w) return true;
        for (const char* w : {"0", "false", "False", "no", "off"}) if (s == w) return false;
        throw std::runtime_error("neither yes nor no: --" + k + " " + s);
    }
    void done() const { for (const auto& [k, x] : v_) if (!used_.count(k)) throw std::runtime_error("unknown option --" + k + " " + x); }

private:
    std::map<std::string, std::string> v_;
    std::map<std::string, bool> used_;
};

inline std::vector<std::string> split(const std::string& s, char by = ',') {
    std::vector<std::string> out;
    std::string w;
    for (char c : s) { if (c == by) { if (!w.empty()) out.push_back(w); w.clear(); } else w += c; }
    if (!w.empty()) out.push_back(w);
    return out;
}

// Every file is opened and finished with these two, so that a wrong path or a full disk stops the program. An order file that
// was never written, with an old one still lying there, would otherwise pass for today's orders.
inline std::ofstream open_out(const std::string& path, std::ios::openmode how = std::ios::out) {
    std::ofstream f(path, how);
    if (!f) throw std::runtime_error("cannot write " + path);
    return f;
}
inline void finish(std::ofstream& f, const std::string& path) {
    if (!f.flush()) throw std::runtime_error("cannot write " + path);
}

// Daily series side by side: date, then one column per name.
inline void write_series(const std::string& path, const std::vector<int>& date, int from, int to, const std::vector<std::string>& names, const std::vector<const Vec*>& cols) {
    std::ofstream f = open_out(path);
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
    std::ofstream f = open_out(path, std::ios::binary);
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
