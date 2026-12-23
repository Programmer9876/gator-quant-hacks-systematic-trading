// cli.hpp -- reads "--name value" options and writes small tables.
#pragma once

#include <cstdio>
#include <fstream>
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
    bool flag(const std::string& k) { return str(k, "0") != "0"; }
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

// Daily series side by side: date, then one column per name.
inline void write_series(const std::string& path, const std::vector<int>& date, int from, int to, const std::vector<std::string>& names, const std::vector<const Vec*>& cols) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("cannot write " + path);
    f << "date";
    for (const auto& n : names) f << ',' << n;
    f << '\n';
    char b[40];
    for (int t = from; t < to; ++t) {
        f << date[static_cast<std::size_t>(t)];
        for (const Vec* c : cols) { std::snprintf(b, sizeof b, ",%.17g", (*c)[static_cast<std::size_t>(t)]); f << b; }
        f << '\n';
    }
    if (!f) throw std::runtime_error("cannot write " + path);
}

inline void write_mat(const std::string& path, const Mat& m) {   // "T N" as two int32, then T x N doubles
    std::ofstream f(path, std::ios::binary);
    const std::int32_t h[2] = {m.T, m.N};
    f.write(reinterpret_cast<const char*>(h), sizeof h);
    f.write(reinterpret_cast<const char*>(m.a.data()), static_cast<std::streamsize>(m.a.size() * sizeof(double)));
    if (!f) throw std::runtime_error("cannot write " + path);
}

inline Mat read_mat(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::int32_t h[2] = {0, 0};
    f.read(reinterpret_cast<char*>(h), sizeof h);
    if (!f || h[0] <= 0 || h[1] <= 0 || h[0] > 10000000 || h[1] > 100000) throw std::runtime_error("cannot read " + path);
    Mat m(h[0], h[1]);
    f.read(reinterpret_cast<char*>(m.a.data()), static_cast<std::streamsize>(m.a.size() * sizeof(double)));
    if (!f || f.peek() != std::char_traits<char>::eof()) throw std::runtime_error("wrong length: " + path);
    return m;
}

}  // namespace cme
