#include "opt_spec.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

#include "cli.hpp"

namespace cme::opt {
namespace {

double number(const std::string& s, const std::string& where) {
    std::size_t n = 0;
    double x = 0;
    try { x = std::stod(s, &n); } catch (const std::exception&) { n = 0; }
    if (s.empty() || n != s.size() || !std::isfinite(x)) throw std::runtime_error("strategy: '" + s + "' is not a number in " + where);
    return x;
}

int whole(const std::string& s, const std::string& where) {
    const double x = number(s, where);
    if (x != std::floor(x) || std::fabs(x) > 10000) throw std::runtime_error("strategy: not a whole number in " + where);
    return static_cast<int>(x);
}

Leg leg(const std::string& w, bool first) {
    const auto bad = [&](const char* why) -> std::runtime_error { return std::runtime_error("strategy: leg '" + w + "': " + why); };
    const std::size_t c = w.find(':'), a = w.find('@');
    if (c == std::string::npos || c < 2) throw bad("write it like -1C:d30");
    Leg l;
    if (w[c - 1] != 'C' && w[c - 1] != 'P') throw bad("C or P is missing");
    l.put = w[c - 1] == 'P';
    l.ratio = number(w.substr(0, c - 1), w);
    if (l.ratio == 0) throw bad("nothing bought or sold");
    if (a != std::string::npos && (l.dte = whole(w.substr(a + 1), w)) < 1) throw bad("days to expiry must be 1 or more");
    const std::string s = w.substr(c + 1, a == std::string::npos ? a : a - c - 1);
    if (s == "atm") { l.by = Leg::By::Money; l.x = 1.0; }
    else if (s == "=") l.by = Leg::By::Same;
    else if (s == "free") l.by = Leg::By::Free;
    else if (s[0] == 'd') { l.x = number(s.substr(1), w) / 100; if (!(l.x > 0 && l.x < 1)) throw bad("a delta is between 1 and 99"); }
    else if (s[0] == 'm') { l.by = Leg::By::Money; l.x = number(s.substr(1), w) / 100; if (!(l.x > 0.3 && l.x < 3)) throw bad("a strike is 30% to 300% of the price"); }
    else if (s[0] == '+' || s[0] == '-') { l.by = Leg::By::Shift; l.x = number(s, w) / 100; if (l.x == 0) throw bad("use = for the same strike"); }
    else throw bad("unknown way to choose the strike");
    if (first && (l.by == Leg::By::Shift || l.by == Leg::By::Same || l.by == Leg::By::Free)) throw bad("the first leg has no leg before it");
    return l;
}

// split() leaves out what is empty; in a strategy an empty piece is something forgotten.
std::vector<std::string> pieces(const std::string& s, char by, const char* what) {
    if (s.empty() || s.front() == by || s.back() == by || s.find(std::string(2, by)) != std::string::npos) throw std::runtime_error(std::string("strategy: an empty ") + what + " in '" + s + "'");
    return split(s, by);
}

std::vector<Condition> conditions(const std::string& s) {
    std::vector<Condition> out;
    for (const std::string& w : pieces(s, '&', "condition")) {
        const std::size_t i = w.find_first_of("<>");
        if (i == std::string::npos || i == 0) throw std::runtime_error("strategy: condition '" + w + "' needs < or >");
        out.push_back({w.substr(0, i), w[i] == '>', number(w.substr(i + 1), w)});
    }
    return out;
}

}  // namespace

Spec Spec::parse(const std::string& line) {
    Spec s;
    s.text = line;
    const std::size_t c = line.find(':');
    std::istringstream head(line.substr(0, c)), body(c == std::string::npos ? "" : line.substr(c + 1));
    std::string rest;
    if (c == std::string::npos || !(head >> s.name) || (head >> rest)) throw std::runtime_error("strategy: a line starts with a name and a colon: " + line);
    if (s.name.find(',') != std::string::npos) throw std::runtime_error("strategy: a name without commas, it becomes a column of a table: " + s.name);
    std::set<std::string> seen;
    for (std::string w; body >> w;) {
        const std::size_t e = w.find('=');
        const std::string k = w.substr(0, e), v = e == std::string::npos ? "" : w.substr(e + 1);
        if (!seen.insert(k).second) throw std::runtime_error("strategy " + s.name + ": " + k + " is there twice");
        if (k == "legs") for (const std::string& l : pieces(v, ',', "leg")) s.legs.push_back(leg(l, s.legs.empty()));
        else if (k == "stock") s.stock = number(v, w);
        else if (k == "size") s.size = number(v, w);
        else if (k == "dte") s.dte = whole(v, w);
        else if (k == "exit") s.exit = whole(v, w);
        else if (k == "tp") s.tp = number(v, w);
        else if (k == "sl") s.sl = number(v, w);
        else if (k == "ladder") s.ladder = whole(v, w);
        else if (k == "calm") s.calm = number(v, w);
        else if (k == "hedge") s.hedge = v == "daily" ? 0.0 : number(v, w);
        else if (k == "if") s.start = conditions(v);
        else if (k == "while") s.stay = conditions(v);
        else if (w == "monthly") s.monthly = true;
        else throw std::runtime_error("strategy " + s.name + ": unknown setting " + w);
    }
    if (s.legs.empty()) for (const std::string& k : seen) if (k != "stock") throw std::runtime_error("strategy " + s.name + ": " + k + " says something about options, but there are no legs= (the fund alone is always held)");
    int near = s.legs.empty() ? s.dte : 1 << 30;
    for (const Leg& l : s.legs) near = std::min(near, l.dte ? l.dte : s.dte);
    if (s.dte < 1 || s.exit < 0 || s.exit >= near || s.ladder < 1 || s.tp < 0 || s.sl < 0 || s.calm < 0 || !(s.size > 0) || (s.legs.empty() && s.stock == 0) || (s.hedge != -1 && s.hedge < 0))
        throw std::runtime_error("strategy " + s.name + ": settings out of range");
    return s;
}

std::vector<Spec> read_specs(const std::string& arg) {
    std::vector<std::string> lines;
    std::ifstream f(arg);
    if (f) for (std::string l; std::getline(f, l);) lines.push_back(l);
    else lines = split(arg, ';');
    std::vector<Spec> out;
    std::set<std::string> names;
    for (std::string l : lines) {
        l = l.substr(0, l.find('#'));
        if (l.find_first_not_of(" \t\r") == std::string::npos) continue;
        out.push_back(Spec::parse(l));
        if (!names.insert(out.back().name).second) throw std::runtime_error("two strategies are named " + out.back().name);
    }
    if (out.empty()) throw std::runtime_error("no strategy in " + arg);
    return out;
}

}  // namespace cme::opt
