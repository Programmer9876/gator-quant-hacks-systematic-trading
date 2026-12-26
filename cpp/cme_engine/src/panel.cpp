#include "panel.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

#include "rng.hpp"

namespace cme {
namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("panel: " + what); }

constexpr const char* kFields[] = {"price", "chg", "carry", "ok", "roll"};
static_assert(std::endian::native == std::endian::little, "the .bin file is little-endian");

}  // namespace

bool a_day(int ymd) {
    const int y = ymd / 10000, m = ymd / 100 % 100, d = ymd % 100;
    return std::chrono::year_month_day(std::chrono::year(y), std::chrono::month(static_cast<unsigned>(std::max(m, 0))), std::chrono::day(static_cast<unsigned>(std::max(d, 0)))).ok() && y >= 1000 && y <= 9999;
}

std::uint32_t crc32(std::uint32_t so_far, const char* bytes, std::size_t n) {
    static const auto table = [] {
        std::array<std::uint32_t, 256> t{};
        for (std::uint32_t i = 0; i < 256; ++i) { t[i] = i; for (int k = 0; k < 8; ++k) t[i] = t[i] & 1 ? 0xEDB88320u ^ (t[i] >> 1) : t[i] >> 1; }
        return t;
    }();
    std::uint32_t c = ~so_far;
    for (std::size_t i = 0; i < n; ++i) c = table[(c ^ static_cast<unsigned char>(bytes[i])) & 0xFFu] ^ (c >> 8);
    return ~c;
}

Panel Panel::load(const std::string& stem) {
    std::ifstream f(stem + ".txt");
    if (!f) fail("cannot open " + stem + ".txt (build it with: python -m src.cme.data build)");
    std::string line;
    std::getline(f, line);
    if (line != "CMEPANEL 1") fail("bad first line in " + stem + ".txt");
    Panel p;
    int F = 0;
    std::getline(f, line);
    std::string crc;                                      // of the .bin; panels made before 2026-12-26 have none
    {
        std::istringstream s(line);
        if (!(s >> p.T >> p.N >> F) || p.T <= 0 || p.N <= 0 || F <= 0 || (s >> crc && !(s >> std::ws).eof())) fail("bad size line");
    }
    std::getline(f, line);
    std::vector<std::string> names;
    {
        std::istringstream s(line);
        for (std::string w; s >> w;) names.push_back(w);
    }
    if (static_cast<int>(names.size()) != F) fail("bad field list");
    for (const char* k : kFields) if (std::count(names.begin(), names.end(), k) != 1) fail(std::string("the table ") + k + " must be there exactly once");
    std::getline(f, line);
    {
        std::istringstream s(line);
        for (int d; s >> d;) p.date.push_back(d);
    }
    if (static_cast<int>(p.date.size()) != p.T) fail("bad date list");
    for (int j = 0; j < p.N; ++j) {
        std::string s, c;
        double m = 0, tk = 0, fe = 0, hs = 0;
        // eof() right after a line was read: its end-of-line sign is missing, so the file was cut off, perhaps inside a number
        if (!std::getline(f, line) || f.eof() || !(std::istringstream(line) >> s >> c >> m >> tk >> fe >> hs)) fail("bad or cut-off market line " + std::to_string(j));
        p.sym.push_back(s); p.cls.push_back(c);
        p.mult.push_back(m); p.tick.push_back(tk); p.fee.push_back(fe); p.half_spread.push_back(hs);
    }
    if (f.peek() != std::char_traits<char>::eof()) fail("more lines than the size line says in " + stem + ".txt");
    std::ifstream b(stem + ".bin", std::ios::binary);
    if (!b) fail("cannot open " + stem + ".bin");
    const std::map<std::string, Mat*> where = {{"price", &p.price}, {"chg", &p.chg}, {"carry", &p.carry}, {"ok", &p.ok}, {"roll", &p.roll}};
    std::uint32_t sum = 0;
    for (const auto& n : names) {
        const auto it = where.find(n);
        if (it == where.end()) fail("unknown field " + n);
        *it->second = Mat(p.T, p.N);
        b.read(reinterpret_cast<char*>(it->second->a.data()), static_cast<std::streamsize>(it->second->a.size() * sizeof(double)));
        if (!b) fail(stem + ".bin is too short");
        sum = crc32(sum, reinterpret_cast<const char*>(it->second->a.data()), it->second->a.size() * sizeof(double));
    }
    if (b.peek() != std::char_traits<char>::eof()) fail(stem + ".bin is too long");
    char told[16];
    std::snprintf(told, sizeof told, "%08x", sum);
    if (!crc.empty() && crc != told) fail(stem + ".txt and .bin are not of the same build: make the panel again");
    p.index_groups();
    p.check();
    return p;
}

void Panel::save(const std::string& stem) const {
    std::ofstream f(stem + ".txt");
    f.precision(17);
    f << "CMEPANEL 1\n" << T << ' ' << N << ' ' << 5 << '\n';
    for (int k = 0; k < 5; ++k) f << kFields[k] << (k < 4 ? ' ' : '\n');
    for (int t = 0; t < T; ++t) f << date[static_cast<std::size_t>(t)] << (t + 1 < T ? ' ' : '\n');
    for (std::size_t j = 0; j < sym.size(); ++j) f << sym[j] << ' ' << cls[j] << ' ' << mult[j] << ' ' << tick[j] << ' ' << fee[j] << ' ' << half_spread[j] << '\n';
    std::ofstream b(stem + ".bin", std::ios::binary);
    for (const Mat* m : {&price, &chg, &carry, &ok, &roll}) b.write(reinterpret_cast<const char*>(m->a.data()), static_cast<std::streamsize>(m->a.size() * sizeof(double)));
    if (!f.flush() || !b.flush()) fail("cannot write " + stem);
}

void Panel::index_groups() {
    group.clear();
    std::vector<std::string> seen;
    for (const auto& c : cls) {
        const auto it = std::find(seen.begin(), seen.end(), c);
        group.push_back(static_cast<int>(it - seen.begin()));
        if (it == seen.end()) seen.push_back(c);
    }
    groups = static_cast<int>(seen.size());
}

void Panel::check() const {
    for (int d : date) if (!a_day(d)) fail("not a date: " + std::to_string(d));
    for (std::size_t j = 0; j < sym.size(); ++j) if (std::count(sym.begin(), sym.end(), sym[j]) != 1) fail("the market " + sym[j] + " is there twice");
    for (int t = 1; t < T; ++t)
        if (date[static_cast<std::size_t>(t)] <= date[static_cast<std::size_t>(t - 1)]) fail("dates are not increasing");
    for (int j = 0; j < N; ++j) {
        const auto u = static_cast<std::size_t>(j);
        if (!(mult[u] > 0) || !(tick[u] > 0) || !(fee[u] >= 0) || !(half_spread[u] >= 0)) fail("bad contract terms for " + sym[u]);
        for (int t = 0; t < T; ++t) {
            if (ok(t, j) != 0.0 && ok(t, j) != 1.0) fail("ok must be 0 or 1");
            if (roll(t, j) != 0.0 && roll(t, j) != 1.0) fail("roll must be 0 or 1");
            if (!has(chg(t, j))) fail("chg must be a number everywhere");
            if (ok(t, j) == 1.0 && !has(price(t, j))) fail("a quoted day without a price");
            if (t > 0 && has(price(t - 1, j)) && !has(price(t, j))) fail("the last known price must be kept on days without a quote");
        }
    }
}

std::uint64_t Panel::id() const {
    std::uint64_t h = 1;
    const auto add = [&](std::uint64_t w) { h ^= w; h = splitmix64(h); };
    for (int d : date) add(static_cast<std::uint64_t>(d));
    for (const auto* names : {&sym, &cls}) for (const auto& s : *names) { for (char ch : s) add(static_cast<unsigned char>(ch)); add(256); }
    for (const Vec* v : {&mult, &tick, &fee, &half_spread, &price.a, &chg.a, &carry.a, &ok.a, &roll.a}) for (double x : *v) add(std::bit_cast<std::uint64_t>(x));
    return h;
}

int Panel::find(const std::string& s) const {
    const auto it = std::find(sym.begin(), sym.end(), s);
    return it == sym.end() ? -1 : static_cast<int>(it - sym.begin());
}

int Panel::row_from(int d) const { return static_cast<int>(std::lower_bound(date.begin(), date.end(), d) - date.begin()); }

Panel Panel::head(int rows) const {
    if (rows < 1 || rows > T) fail("head: bad number of rows");
    Panel q = *this;
    q.T = rows;
    q.date.resize(static_cast<std::size_t>(rows));
    for (Mat* m : {&q.price, &q.chg, &q.carry, &q.ok, &q.roll}) {
        m->T = rows;
        m->a.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(N));
    }
    if (rows < T) for (int j = 0; j < N; ++j) q.roll(rows - 1, j) = 0.0;
    return q;
}

Panel Panel::scrambled_after(int t0, std::uint64_t seed) const {
    Panel q = *this;
    for (int j = 0; j < N; ++j) {
        Rng r(seed, static_cast<std::uint64_t>(j));
        if (t0 >= 0 && t0 < T) q.roll(t0, j) = 1.0 - roll(t0, j);
        for (int t = t0 + 1; t < T; ++t) {
            const double base = has(price(t, j)) ? std::fabs(price(t, j)) + 1.0 : 100.0;
            q.price(t, j) = base * (0.5 + 2.0 * r.uniform());
            q.chg(t, j) = base * 0.3 * r.normal();
            q.carry(t, j) = r.uniform() < 0.1 ? kNaN : base * 0.5 * r.normal();
            q.ok(t, j) = r.uniform() < 0.8 ? 1.0 : 0.0;
            q.roll(t, j) = r.uniform() < 0.05 ? 1.0 : 0.0;
        }
    }
    return q;
}

}  // namespace cme
