// cmd_inventory.cpp -- see cmd_inventory.hpp for the plain-words explanation of the rules.
//
// Layout of this file:
//   1. read_params()  reads params.csv (3 numbers).
//   2. read_steps()   reads steps.csv into plain column vectors and groups the rows by step_id.
//   3. solve_step()   the whole allocation rule for ONE step (the part that must match Python).
//   4. cmd_inventory() glues them together and writes out.csv.
//
// Exact-match notes (so the Python and C++ numbers agree to the last bit):
//   * every sum runs over the rows of the step in file order. src/bot/inventory.py adds with
//     Python's built-in sum(), and since Python 3.12 sum() of floats is a COMPENSATED
//     (Neumaier) sum whose last bit differs from a plain loop in ~0.2% of steps. So by default
//     (params key py_sum = 1) this file adds exactly the way CPython does; py_sum = 0 gives the
//     plain left-to-right loop (use it if the Python side is changed to explicit loops);
//   * no fused multiply-add (build.sh compiles with -ffp-contract=off);
//   * "-0" is never printed: a zero result is always written as 0;
//   * numbers are read with std::from_chars and written with std::to_chars (general format,
//     17 significant digits = the same text as printf("%.17g")); both are exactly rounded, like
//     strtod/printf, and about 20x faster than MinGW's strtod/snprintf (checked on 3 million values).
#include "cmd_inventory.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "cli_utils.hpp"

namespace {

// The three numbers params.csv must contain.
struct Params {
    double gross_cap_usd = 0.0;
    double part_cap = 0.0;
    double neutral_tol = 0.0;
    bool py_sum = true;        // optional key py_sum: 1 = add like CPython's sum(), 0 = plain loop
};

// Adds numbers one at a time, either like a plain loop (total += x) or like CPython 3.12+'s
// built-in sum() of floats: Neumaier's compensated sum, with the first number taken as the
// starting total (see Python/bltinmodule.c, builtin_sum_impl, float branch).
class Adder {
public:
    explicit Adder(bool like_python) : like_python_(like_python) {}
    void add(double x) {
        if (!like_python_) {
            total_ += x;
        } else if (!started_) {
            total_ = 0.0 + x;
            started_ = true;
        } else {
            const double t = total_ + x;
            if (std::fabs(total_) >= std::fabs(x)) comp_ += (total_ - t) + x;
            else comp_ += (x - t) + total_;
            total_ = t;
        }
    }
    double value() const {
        return (like_python_ && comp_ != 0.0 && std::isfinite(comp_)) ? total_ + comp_ : total_;
    }
private:
    bool like_python_;
    bool started_ = false;
    double total_ = 0.0;
    double comp_ = 0.0;
};

// All rows of steps.csv, one vector per column (row r = element r of every vector).
struct Table {
    std::vector<std::string> step_id;
    std::vector<std::string> stock;
    std::vector<double> net;
    std::vector<double> current;
    std::vector<double> limit;
    std::vector<double> hv;       // hour_usd_volume_now
    std::vector<size_t> group;    // which step (0,1,2,...) row r belongs to
    size_t n_groups = 0;
    std::vector<double> target;   // results, filled by solve_step()
    std::vector<double> order;
};

// Returns the index of column `name` in `header`, or throws if it is missing.
size_t find_column(const std::vector<std::string>& header, const std::string& name, const std::string& path) {
    for (size_t i = 0; i < header.size(); ++i) {
        if (trim(header[i]) == name) return i;
    }
    throw std::runtime_error("column '" + name + "' is missing from the header of " + path);
}

// Reads a number and insists it is a finite number (no nan / inf).
double finite_number(const std::string& text, const std::string& context) {
    double v = parse_double_strict(text, context);
    if (!std::isfinite(v)) throw std::runtime_error("number is not finite at " + context);
    return v;
}

// Reads one cell of steps.csv (blanks around it are ignored) as a finite number. Throws a
// message that names the column and the line if the whole cell is not a finite number.
double read_cell(std::string_view cell, const char* column, size_t line_no, const std::string& path) {
    size_t b = 0;
    size_t e = cell.size();
    while (b < e && std::isspace(static_cast<unsigned char>(cell[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(cell[e - 1]))) --e;
    // from_chars does not accept a leading '+', strtod does: allow "+5" but not "+-5"
    if (e - b >= 2 && cell[b] == '+' && cell[b + 1] != '-' && cell[b + 1] != '+') ++b;
    double v = 0.0;
    const char* first = cell.data() + b;
    const char* last = cell.data() + e;
    auto res = std::from_chars(first, last, v);
    if (first == last || res.ec != std::errc() || res.ptr != last || !std::isfinite(v)) {
        throw std::runtime_error("cell '" + std::string(cell) + "' in column " + column + " at line " +
                                  std::to_string(line_no) + " of " + path + " is not a finite number");
    }
    return v;
}

// Cuts a line at its commas into views of the line (nothing is copied).
void split_views(const std::string& line, std::vector<std::string_view>& cells) {
    cells.clear();
    size_t start = 0;
    while (true) {
        size_t comma = line.find(',', start);
        if (comma == std::string::npos) {
            cells.emplace_back(line.data() + start, line.size() - start);
            return;
        }
        cells.emplace_back(line.data() + start, comma - start);
        start = comma + 1;
    }
}

std::string trimmed(std::string_view v) {
    return trim(std::string(v));
}

bool is_blank(const std::string& line) {
    for (char ch : line) {
        if (!std::isspace(static_cast<unsigned char>(ch))) return false;
    }
    return true;
}

// A zero is always stored as +0 so that "-0" never reaches the output file.
double no_negative_zero(double x) {
    return x == 0.0 ? 0.0 : x;
}

// Appends x with 17 significant digits (same text as printf("%.17g")).
void append_number(std::string& buf, double x) {
    char tmp[40];
    auto res = std::to_chars(tmp, tmp + sizeof(tmp), x, std::chars_format::general, 17);
    buf.append(tmp, res.ptr);
}

Params read_params(const std::string& path) {
    std::vector<std::string> lines = read_text_lines(path);
    if (lines.empty()) throw std::runtime_error("params file is empty: " + path);
    std::vector<std::string> header = split_csv_line(lines[0]);
    if (header.size() != 2 || trim(header[0]) != "key" || trim(header[1]) != "value") {
        throw std::runtime_error("params header must be exactly key,value in " + path);
    }
    std::unordered_map<std::string, double> values;
    for (size_t li = 1; li < lines.size(); ++li) {
        if (trim(lines[li]).empty()) continue;
        std::vector<std::string> cells = split_csv_line(lines[li]);
        if (cells.size() != 2) {
            throw std::runtime_error("params line " + std::to_string(li + 1) + " in " + path +
                                      " must have exactly 2 columns");
        }
        std::string key = trim(cells[0]);
        if (values.count(key)) throw std::runtime_error("params key '" + key + "' appears twice in " + path);
        values[key] = finite_number(cells[1], "params key '" + key + "' in " + path);
    }
    auto need = [&](const std::string& key) {
        auto it = values.find(key);
        if (it == values.end()) throw std::runtime_error("params key '" + key + "' is missing from " + path);
        if (it->second < 0.0) throw std::runtime_error("params key '" + key + "' must not be negative");
        return it->second;
    };
    Params p;
    p.gross_cap_usd = need("gross_cap_usd");
    p.part_cap = need("part_cap");
    p.neutral_tol = need("neutral_tol");
    auto flag = values.find("py_sum");
    if (flag != values.end()) {
        if (flag->second != 0.0 && flag->second != 1.0) {
            throw std::runtime_error("params key 'py_sum' must be 0 or 1 in " + path);
        }
        p.py_sum = (flag->second == 1.0);
    }
    return p;
}

Table read_steps(const std::string& path) {
    std::vector<std::string> lines = read_text_lines(path);
    if (lines.empty()) throw std::runtime_error("steps file is empty: " + path);
    std::vector<std::string> header = split_csv_line(lines[0]);
    const size_t c_step = find_column(header, "step_id", path);
    const size_t c_stock = find_column(header, "stock", path);
    const size_t c_net = find_column(header, "net_usd", path);
    const size_t c_cur = find_column(header, "current_usd", path);
    const size_t c_lim = find_column(header, "limit_usd", path);
    const size_t c_hv = find_column(header, "hour_usd_volume_now", path);

    Table tb;
    std::unordered_map<std::string, size_t> group_of; // step_id text -> step number
    std::vector<std::string_view> cells;
    const size_t ncols = header.size();
    std::string last_step;      // consecutive rows usually share their step_id: skip the map lookup
    size_t last_group = 0;
    bool have_last = false;
    for (size_t li = 1; li < lines.size(); ++li) {
        if (is_blank(lines[li])) continue;
        const size_t line_no = li + 1;
        split_views(lines[li], cells);
        if (cells.size() != ncols) {
            throw std::runtime_error("ragged row at line " + std::to_string(line_no) + " in " + path +
                                      ": expected " + std::to_string(ncols) + " columns, got " +
                                      std::to_string(cells.size()));
        }
        std::string step = trimmed(cells[c_step]);
        std::string stock = trimmed(cells[c_stock]);
        if (step.empty()) throw std::runtime_error("empty step_id at line " + std::to_string(line_no) + " in " + path);
        if (stock.empty()) throw std::runtime_error("empty stock at line " + std::to_string(line_no) + " in " + path);
        const double net = read_cell(cells[c_net], "net_usd", line_no, path);
        const double cur = read_cell(cells[c_cur], "current_usd", line_no, path);
        const double lim = read_cell(cells[c_lim], "limit_usd", line_no, path);
        const double hv = read_cell(cells[c_hv], "hour_usd_volume_now", line_no, path);
        if (lim < 0.0) throw std::runtime_error("limit_usd is negative at line " + std::to_string(line_no) + " in " + path);
        if (hv < 0.0) throw std::runtime_error("hour_usd_volume_now is negative at line " + std::to_string(line_no) + " in " + path);

        size_t g;
        if (have_last && step == last_step) {
            g = last_group;
        } else {
            auto it = group_of.find(step);
            if (it == group_of.end()) {
                g = group_of.size();
                group_of.emplace(step, g);
            } else {
                g = it->second;
            }
            last_step = step;
            last_group = g;
            have_last = true;
        }
        tb.step_id.push_back(std::move(step));
        tb.stock.push_back(std::move(stock));
        tb.net.push_back(net);
        tb.current.push_back(cur);
        tb.limit.push_back(lim);
        tb.hv.push_back(hv);
        tb.group.push_back(g);
    }
    tb.n_groups = group_of.size();
    tb.target.assign(tb.net.size(), 0.0);
    tb.order.assign(tb.net.size(), 0.0);
    return tb;
}

// Working space reused for every step, so the loop does not allocate memory per step.
struct Scratch {
    std::vector<double> t;      // net clipped to the limit
    std::vector<double> a;      // position after the decreases
    std::vector<double> inc;    // size of the increase wanted (0 = none)
    std::vector<double> tg;     // final target
    std::vector<size_t> queue;  // stocks that want to increase, in serving order
};

// The allocation rule for one step. idx[0..n-1] are the row numbers of the step's stocks,
// in file order. Fills tb.target and tb.order for those rows.
void solve_step(Table& tb, const size_t* idx, size_t n, const Params& p, Scratch& s) {
    s.t.resize(n);
    s.a.resize(n);
    s.inc.resize(n);
    s.tg.resize(n);
    s.queue.clear();

    // Rules 1 and 2: clip to the limit, then apply the decreases.
    for (size_t k = 0; k < n; ++k) {
        const size_t r = idx[k];
        const double lim = tb.limit[r];
        const double x = tb.net[r];
        const double c = tb.current[r];
        const double t = x > lim ? lim : (x < -lim ? -lim : x);
        double a;
        if (c == 0.0 || t == 0.0 || (t > 0.0) != (c > 0.0)) {
            a = 0.0;   // nothing held, or going flat, or flips side (first goes to zero)
        } else {
            a = (std::fabs(t) < std::fabs(c)) ? t : c; // shrinks, or stays (increase handled below)
        }
        s.t[k] = t;
        s.a[k] = a;
        s.inc[k] = std::fabs(t) - std::fabs(a);
        s.tg[k] = a;
        if (s.inc[k] > 0.0) s.queue.push_back(k);
    }

    // Rule 3: share the room among the increases, least allocated stock first.
    Adder used(p.py_sum);
    for (size_t k = 0; k < n; ++k) used.add(std::fabs(s.a[k]));
    double room = p.gross_cap_usd - used.value();
    std::sort(s.queue.begin(), s.queue.end(), [&](size_t i, size_t j) {
        const double ri = std::fabs(tb.current[idx[i]]) / tb.limit[idx[i]];
        const double rj = std::fabs(tb.current[idx[j]]) / tb.limit[idx[j]];
        if (ri != rj) return ri < rj;
        return tb.stock[idx[i]] < tb.stock[idx[j]];
    });
    bool room_short = false;                           // did a stock get less than it asked for?
    for (size_t k : s.queue) {
        const double avail = room > 0.0 ? room : 0.0;
        double give;
        if (s.inc[k] <= avail) {
            give = s.inc[k];
            s.tg[k] = s.t[k];                          // full increase: exactly the clipped target
        } else {
            room_short = true;
            give = avail;                              // room is short: take what is left
            if (give > 0.0) s.tg[k] = std::copysign(std::fabs(s.a[k]) + give, s.t[k]);
        }
        room = room - give;
    }

    // Rule 4: keep the long side and the short side the same size.
    Adder long_sum(p.py_sum);
    Adder short_sum(p.py_sum);
    for (size_t k = 0; k < n; ++k) {
        if (s.tg[k] > 0.0) long_sum.add(s.tg[k]);
        if (s.tg[k] < 0.0) short_sum.add(-s.tg[k]);
    }
    const double long_total = long_sum.value();
    const double short_total = short_sum.value();
    const double gross = long_total + short_total;
    if (gross > 0.0 && std::fabs(long_total - short_total) > p.neutral_tol * gross) {
        if (room_short) {
            // Selling what is held to make place for this step's increases would free room that the
            // next step hands out again: two stocks of one side then swap dollars for ever. So take
            // the increases back first; sell what is held only if it breaks the tolerance by itself.
            const double side = long_total > short_total ? 1.0 : -1.0;   // the larger side
            const double smaller = std::min(long_total, short_total);
            const double larger = std::max(long_total, short_total);
            Adder kept_sum(p.py_sum);
            for (size_t k = 0; k < n; ++k) if (s.tg[k] * side > 0.0) kept_sum.add(std::fabs(s.a[k]));
            const double kept = kept_sum.value();
            const double share = kept < smaller ? (smaller - kept) / (larger - kept) : 0.0;
            const double hold = kept - smaller > p.neutral_tol * (kept + smaller) ? smaller / kept : 1.0;
            for (size_t k = 0; k < n; ++k) {
                if (s.tg[k] * side > 0.0) s.tg[k] = s.a[k] * hold + (s.tg[k] - s.a[k]) * share;
            }
        } else if (long_total > short_total) {
            const double f = short_total / long_total;
            for (size_t k = 0; k < n; ++k) if (s.tg[k] > 0.0) s.tg[k] = s.tg[k] * f;
        } else {
            const double f = long_total / short_total;
            for (size_t k = 0; k < n; ++k) if (s.tg[k] < 0.0) s.tg[k] = s.tg[k] * f;
        }
    }

    // Rule 5: orders, limited to a share of this hour's traded dollars.
    for (size_t k = 0; k < n; ++k) {
        const size_t r = idx[k];
        const double d = s.tg[k] - tb.current[r];
        const double cap = p.part_cap * tb.hv[r];
        const double o = d > cap ? cap : (d < -cap ? -cap : d);
        tb.target[r] = no_negative_zero(s.tg[k]);
        tb.order[r] = no_negative_zero(o);
    }
}

} // namespace

int cmd_inventory(const std::map<std::string, std::string>& flags) {
    reject_unknown_flags(flags, {"steps", "params", "out"}, "inventory");
    const std::string steps_path = require_flag(flags, "steps");
    const std::string params_path = require_flag(flags, "params");
    const std::string out_path = require_flag(flags, "out");

    const Params params = read_params(params_path);
    Table tb = read_steps(steps_path);
    const size_t n_rows = tb.net.size();

    // Bucket the row numbers by step (counting sort; rows keep their file order inside a step).
    std::vector<size_t> start(tb.n_groups + 1, 0);
    for (size_t r = 0; r < n_rows; ++r) ++start[tb.group[r] + 1];
    for (size_t g = 0; g < tb.n_groups; ++g) start[g + 1] += start[g];
    std::vector<size_t> fill(start.begin(), start.end() - 1);
    std::vector<size_t> by_group(n_rows);
    for (size_t r = 0; r < n_rows; ++r) by_group[fill[tb.group[r]]++] = r;

    Scratch scratch;
    std::vector<const std::string*> names;
    for (size_t g = 0; g < tb.n_groups; ++g) {
        const size_t* idx = by_group.data() + start[g];
        const size_t n = start[g + 1] - start[g];
        // The same stock twice in one step would be double counted: refuse it.
        names.clear();
        for (size_t k = 0; k < n; ++k) names.push_back(&tb.stock[idx[k]]);
        std::sort(names.begin(), names.end(), [](const std::string* x, const std::string* y) { return *x < *y; });
        for (size_t k = 1; k < n; ++k) {
            if (*names[k] == *names[k - 1]) {
                throw std::runtime_error("stock '" + *names[k] + "' appears twice in step_id '" +
                                          tb.step_id[idx[0]] + "'");
            }
        }
        solve_step(tb, idx, n, params, scratch);
    }

    // Write the results in input row order; flush in big pieces, then check the stream state.
    std::ofstream out = open_output_file(out_path);
    out << "step_id,stock,target_usd,order_usd\n";
    std::string buf;
    for (size_t r = 0; r < n_rows; ++r) {
        buf += tb.step_id[r];
        buf += ',';
        buf += tb.stock[r];
        buf += ',';
        append_number(buf, tb.target[r]);
        buf += ',';
        append_number(buf, tb.order[r]);
        buf += '\n';
        if (buf.size() > (1u << 20)) {
            out.write(buf.data(), static_cast<std::streamsize>(buf.size()));
            buf.clear();
        }
    }
    out.write(buf.data(), static_cast<std::streamsize>(buf.size()));
    finish_output_file(out, out_path);
    return 0;
}
