#include "opt_chain.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <tuple>

#include "opt_math.hpp"
#include "rng.hpp"

namespace cme::opt {
namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("option chain: " + what); }
static_assert(std::endian::native == std::endian::little, "the .bin file is little-endian");

template <class V> void read(std::ifstream& f, V& v, const std::string& name) {
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(v[0])));
    if (!f) fail(name + " is too short");
}

}  // namespace

Chain Chain::load(const std::string& stem) {
    std::ifstream f(stem + ".txt");
    if (!f) fail("cannot open " + stem + ".txt (build it with: python -m src.cme options build)");
    std::string line;
    if (!std::getline(f, line) || line != "CMECHAIN 1") fail("bad first line in " + stem + ".txt");
    Chain c;
    std::getline(f, c.sym);
    std::int64_t n = 0;
    int k = 0;
    std::getline(f, line);
    if (!(std::istringstream(line) >> c.T >> n >> k) || c.T <= 1 || n <= 0 || k <= 0 || n > 2000000000) fail("bad size line");
    std::getline(f, line);
    { std::istringstream s(line); for (std::string w; s >> w;) c.names_.push_back(w); }
    std::getline(f, line);
    { std::istringstream s(line); for (int d; s >> d;) c.date.push_back(d); }
    if (static_cast<int>(c.names_.size()) != k || static_cast<int>(c.date.size()) != c.T) fail("bad lists in " + stem + ".txt");

    std::ifstream b(stem + ".bin", std::ios::binary);
    if (!b) fail("cannot open " + stem + ".bin");
    Vec table(u(c.T) * u(k));
    read(b, table, stem + ".bin");
    c.cols_.assign(u(k), Vec(u(c.T)));
    for (int t = 0; t < c.T; ++t) for (int i = 0; i < k; ++i) c.cols_[u(i)][u(t)] = table[u(t) * u(k) + u(i)];
    c.first_.resize(u(c.T) + 1);
    read(b, c.first_, stem + ".bin");
    for (auto* v : {&c.expiry_, &c.strike_, &c.put_, &c.bid_, &c.ask_, &c.oi_, &c.volume_}) { v->resize(static_cast<std::size_t>(n)); read(b, *v, stem + ".bin"); }
    if (b.peek() != std::char_traits<char>::eof()) fail(stem + ".bin is too long");
    c.index();
    return c;
}

Chain Chain::make(const std::string& name, const std::vector<int>& dates, const std::vector<std::string>& columns, const std::vector<Vec>& values, std::vector<Row> q) {
    Chain c;
    c.sym = name; c.T = static_cast<int>(dates.size()); c.date = dates; c.names_ = columns; c.cols_ = values;
    std::sort(q.begin(), q.end(), [](const Row& a, const Row& b) { return std::tie(a.day, a.expiry, a.put, a.strike) < std::tie(b.day, b.expiry, b.put, b.strike); });
    c.first_.assign(u(c.T) + 1, 0);
    for (const Row& r : q) {
        if (r.day < 0 || r.day >= c.T) fail("a quote on a day that does not exist");
        ++c.first_[u(r.day) + 1];
        c.expiry_.push_back(r.expiry); c.strike_.push_back(r.strike); c.put_.push_back(r.put); c.oi_.push_back(r.oi); c.volume_.push_back(r.volume);
        c.bid_.push_back(static_cast<int>(std::lround(r.bid * 10000))); c.ask_.push_back(static_cast<int>(std::lround(r.ask * 10000)));
    }
    for (std::size_t t = 0; t < u(c.T); ++t) c.first_[t + 1] += c.first_[t];
    c.index();
    return c;
}

void Chain::index() {
    day.clear();
    for (int t = 0; t < T; ++t) {
        if (serial(date[u(t)]) < 0 || yyyymmdd(serial(date[u(t)])) != date[u(t)]) fail("not a date: " + std::to_string(date[u(t)]));
        day.push_back(serial(date[u(t)]));
        if (t && day[u(t)] <= day[u(t) - 1]) fail("dates are not increasing");
    }
    for (const Vec& v : cols_) if (static_cast<int>(v.size()) != T) fail("a day column has the wrong length");
    for (const char* k : {"close", "dividend", "rate"}) for (double x : col(k)) if (!has(x) || x < (k[0] == 'c' ? 1e-9 : k[0] == 'r' ? -0.05 : 0.0)) fail(std::string("bad value in column ") + k);
    if (has_col("strike_cut")) for (double x : col("strike_cut")) if (!(x >= 0 && x < 1000)) fail("bad value in column strike_cut");
    if (first_.front() != 0 || first_.back() != quotes()) fail("the days do not cover the quotes");
    exp_.clear();
    efirst_.assign(1, 0);
    for (int t = 0; t < T; ++t) {
        if (first_[u(t) + 1] < first_[u(t)]) fail("bad day index");
        for (std::int64_t i = first_[u(t)]; i < first_[u(t) + 1]; ++i) {
            const auto s = static_cast<std::size_t>(i);
            const bool put = put_[s] != 0;
            if (bid_[s] < 0 || ask_[s] <= 0 || bid_[s] > ask_[s] || strike_[s] <= 0 || (put_[s] != 0 && put_[s] != 1)) fail("bad quote on " + std::to_string(date[u(t)]));
            if (i == first_[u(t)] || expiry_[s] != expiry_[s - 1]) {
                if (i != first_[u(t)] && expiry_[s] < expiry_[s - 1]) fail("expiries out of order on " + std::to_string(date[u(t)]));
                if (yyyymmdd(serial(expiry_[s])) != expiry_[s] || serial(expiry_[s]) < day[u(t)]) fail("bad expiry on " + std::to_string(date[u(t)]));
                if (exp_.size() > efirst_.back()) exp_.back().end = i;
                exp_.push_back({expiry_[s], last_trading_day(expiry_[s]), i, put ? i : -1, i});
            } else {
                if (std::tie(put_[s - 1], strike_[s - 1]) >= std::tie(put_[s], strike_[s])) fail("strikes out of order on " + std::to_string(date[u(t)]));
                if (put && exp_.back().put < 0) exp_.back().put = i;
            }
        }
        if (exp_.size() > efirst_.back()) exp_.back().end = first_[u(t) + 1];
        for (std::size_t e = efirst_.back(); e < exp_.size(); ++e) if (exp_[e].put < 0) exp_[e].put = exp_[e].end;
        efirst_.push_back(exp_.size());
    }
    find_poor();
}

void Chain::find_poor() {
    poor_.assign(strike_.size(), 0);
    std::vector<std::size_t> o;                                                    // the quotes of one kind and expiry, from the worst option to the best
    for (const Expiry& e : exp_) for (const bool put : {false, true}) {
        o.clear();
        for (std::int64_t k = put ? e.put : e.call; k < (put ? e.end : e.put); ++k) o.push_back(static_cast<std::size_t>(k));
        if (!put) std::reverse(o.begin(), o.end());
        // Two quotes at which one could earn money for nothing cannot both be true. The one with more trading that day is believed, then the narrower one.
        int most = -1;
        bool gift = false;
        for (const std::size_t i : o) { gift |= most > ask_[i]; most = std::max(most, bid_[i]); }
        if (gift) {
            std::vector<std::size_t> by(o.size()), good;                           // places in o, the quote one believes most first
            std::iota(by.begin(), by.end(), std::size_t{0});
            const auto rank = [&](std::size_t a) { return std::tuple(-volume_[o[a]], ask_[o[a]] - bid_[o[a]]); };
            std::stable_sort(by.begin(), by.end(), [&](std::size_t a, std::size_t b) { return rank(a) < rank(b); });
            for (const std::size_t a : by) {
                if (std::any_of(good.begin(), good.end(), [&](std::size_t b) { return a > b ? bid_[o[b]] > ask_[o[a]] : bid_[o[a]] > ask_[o[b]]; })) poor_[o[a]] = 7;
                else good.push_back(a);
            }
        }
        most = -1;                                                                 // best bid of the worse options
        for (const std::size_t i : o) if (!(poor_[i] & 4)) { if (bid_[i] < most) poor_[i] |= 1; most = std::max(most, bid_[i]); }
        int least = 2147483647;                                                    // lowest ask of the better ones
        for (std::size_t n = o.size(); n-- > 0;) if (const std::size_t i = o[n]; !(poor_[i] & 4)) { if (ask_[i] > least) poor_[i] |= 2; least = std::min(least, ask_[i]); }
    }
}

bool Chain::has_col(const std::string& name) const { return std::find(names_.begin(), names_.end(), name) != names_.end(); }

const Vec& Chain::col(const std::string& name) const {
    const auto it = std::find(names_.begin(), names_.end(), name);
    if (it == names_.end()) fail("no day column " + name);
    return cols_[static_cast<std::size_t>(it - names_.begin())];
}

const Expiry* Chain::expiry(int t, int ymd) const {
    const auto e = expiries(t);
    const auto it = std::lower_bound(e.begin(), e.end(), ymd, [](const Expiry& a, int b) { return a.ymd < b; });
    return it == e.end() || it->ymd != ymd ? nullptr : &*it;
}

std::int64_t Chain::find(int t, int ymd, bool put, int k) const {
    const Expiry* e = expiry(t, ymd);
    if (!e) return -1;
    const auto a = strike_.begin() + (put ? e->put : e->call), b = strike_.begin() + (put ? e->end : e->put);
    const auto it = std::lower_bound(a, b, k);
    return it == b || *it != k ? -1 : it - strike_.begin();
}

int Chain::row_from(int d) const { return static_cast<int>(std::lower_bound(date.begin(), date.end(), d) - date.begin()); }

Chain Chain::scrambled_after(int t0, std::uint64_t seed) const {
    Chain c = *this;
    Rng r(seed);
    for (std::size_t k = 0; k < c.cols_.size(); ++k)
        for (int t = t0 + 1; t < T; ++t) {
            if ((names_[k] == "dividend" || names_[k] == "strike_cut") && t == t0 + 1) continue;
            double& x = c.cols_[k][u(t)];
            x = names_[k] == "strike_cut" ? 0.0 : names_[k] == "dividend" ? (r.uniform() < 0.05 ? 1.0 : 0.0) : names_[k] == "rate" ? 0.1 * r.uniform() : (has(x) ? std::fabs(x) + 1.0 : 50.0) * (0.5 + r.uniform());
        }
    // Later days get other strikes and expiries (all of a day moved by the same steps, so that their order stays) and lose half of their quotes.
    std::size_t kept = static_cast<std::size_t>(first_[u(std::min(t0 + 1, T))]);
    for (int t = t0 + 1; t < T; ++t) {
        const int up = 1 + r.below(5000), later = 1 + r.below(6);
        for (std::int64_t i = first_[u(t)]; i < first_[u(t) + 1]; ++i) {
            const auto s = static_cast<std::size_t>(i);
            if (r.below(2)) continue;
            c.expiry_[kept] = yyyymmdd(serial(expiry_[s]) + later); c.strike_[kept] = std::min(strike_[s], 2147483647 - up) + up; c.put_[kept] = put_[s];
            c.bid_[kept] = r.below(200000);
            c.ask_[kept] = c.bid_[kept] + 1 + r.below(5000);
            c.oi_[kept] = r.below(1000);
            c.volume_[kept++] = r.below(1000);
        }
        c.first_[u(t) + 1] = static_cast<std::int64_t>(kept);
    }
    for (auto* v : {&c.expiry_, &c.strike_, &c.put_, &c.bid_, &c.ask_, &c.oi_, &c.volume_}) v->resize(kept);
    c.index();
    return c;
}

}  // namespace cme::opt
