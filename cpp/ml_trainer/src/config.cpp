// config.cpp -- see config.hpp for the plain-words explanation.
#include "config.hpp"

#include <limits>
#include <sstream>
#include <stdexcept>

#include "cli_utils.hpp"

namespace {

std::vector<double> parse_double_list(const std::string& text, const std::string& context) {
    std::vector<double> out;
    std::stringstream ss(text);
    std::string piece;
    while (std::getline(ss, piece, ',')) {
        out.push_back(parse_double_strict(piece, context));
    }
    if (out.empty()) {
        throw std::runtime_error("expected a comma-separated list of numbers at " + context);
    }
    return out;
}

// BUG FIX (notes/ML_SPEC.md "Integration notes", pass 3): every Config field below is a
// plain C++ `int`, but used to be filled in with a bare `static_cast<int>(parse_int_strict(...))`
// -- no range check at all. parse_int_strict() returns a `long long` (up to 64 bits), so a
// config value that does not fit in a 32-bit int (e.g. min_train=4294967296, which is exactly
// 2^32) silently WRAPS when cast -- min_train=2^32 becomes min_train=0, embargo_days=2^32+5
// becomes embargo_days=5 -- a completely different, and wrong, configuration, with no error at
// all. Python's int() has no such limit, so the two trainers would silently run different
// programs on the same config file. Rejecting anything that does not fit in a 32-bit int here
// closes that gap with a clean error instead.
int parse_int32_strict(const std::string& val, const std::string& context) {
    long long v = parse_int_strict(val, context);
    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
        throw std::runtime_error(context + ": value " + std::to_string(v) +
                                  " does not fit in a 32-bit integer");
    }
    return static_cast<int>(v);
}

// Like parse_int32_strict, but with an extra, TIGHTER [lo, hi] bound for settings whose
// arithmetic can overflow or blow up memory well BEFORE the value reaches the edge of a
// 32-bit int. Two concrete examples that motivated this (notes/ML_SPEC.md "Integration
// notes", pass 3): inner_folds=2147483647 fits in an `int`, but walkforward.cpp computes
// `K = inner_folds + 1`, which overflows (undefined behaviour) and then reads past the end
// of a 1-element array; gbm_min_leaf=1500000000 also fits in an `int`, but gbm.cpp computes
// `2 * min_leaf`, which overflows too. Even a value that does NOT overflow (e.g. inner_folds
// = 500,000,000) is still unsafe: it allocates a huge per-row, per-thread array. `lo`/`hi`
// below are chosen generously -- far beyond anything a real config would ever need -- purely
// to keep that downstream arithmetic and memory use safe.
int parse_bounded_int(const std::string& val, const std::string& context, long long lo, long long hi) {
    long long v = parse_int_strict(val, context);
    if (v < lo || v > hi) {
        throw std::runtime_error(context + ": value " + std::to_string(v) +
                                  " is outside the allowed range [" + std::to_string(lo) + ", " +
                                  std::to_string(hi) + "]");
    }
    return static_cast<int>(v);
}

} // namespace

Config parse_config_file(const std::string& path) {
    // read_text_lines() (cli_utils.cpp) is the shared file reader: it throws "cannot
    // open file" if the file is missing, removes Windows "\r\n" endings, and refuses a
    // bare "\r" (old Mac line endings) -- the same rules the Python trainer applies.
    const std::vector<std::string> lines = read_text_lines(path);

    Config cfg;
    bool model_seen = false;
    int line_no = 0;
    for (const std::string& line : lines) {
        ++line_no;
        // The UTF-8 byte-order mark of some Windows editors is not part of the first key.
        const bool has_bom = line_no == 1 && line.rfind("\xEF\xBB\xBF", 0) == 0;
        std::string t = trim(has_bom ? line.substr(3) : line);
        if (t.empty() || t[0] == '#') continue; // blank line or comment

        auto eq = t.find('=');
        if (eq == std::string::npos) {
            throw std::runtime_error("config line " + std::to_string(line_no) + " in " + path +
                                      " is not of the form key=value: '" + t + "'");
        }
        std::string key = trim(t.substr(0, eq));
        std::string val = trim(t.substr(eq + 1));
        std::string ctx = "config line " + std::to_string(line_no) + " (" + key + ") in " + path;

        if (key == "model") {
            if (val != "ridge" && val != "enet" && val != "logit" && val != "gbm") {
                throw std::runtime_error("unknown model '" + val + "' at " + ctx +
                                          " (expected ridge, enet, logit or gbm)");
            }
            cfg.model = val;
            model_seen = true;
        } else if (key == "lambda") {
            cfg.lambda = parse_double_strict(val, ctx);
        } else if (key == "alpha") {
            cfg.alpha = parse_double_strict(val, ctx);
        } else if (key == "min_train") {
            cfg.min_train = parse_int32_strict(val, ctx);
        } else if (key == "embargo_days") {
            cfg.embargo_days = parse_int32_strict(val, ctx);
        } else if (key == "inner_cv") {
            long long v = parse_int_strict(val, ctx);
            if (v != 0 && v != 1) {
                throw std::runtime_error("inner_cv must be 0 or 1 at " + ctx);
            }
            cfg.inner_cv = (v == 1);
        } else if (key == "lambda_grid") {
            cfg.lambda_grid = parse_double_list(val, ctx);
        } else if (key == "inner_folds") {
            // Tighter bound than plain int32 -- see parse_bounded_int's comment above
            // (walkforward.cpp computes inner_folds + 1 and allocates an array sized
            // from it). Negative values are still allowed through (inner_folds <= -1
            // already means "zero usable folds" -- walkforward.cpp falls back to the
            // fixed config lambda cleanly), only an absurdly large value is rejected.
            cfg.inner_folds = parse_bounded_int(val, ctx, -1'000'000, 1'000'000);
        } else if (key == "gbm_n_trees") {
            cfg.gbm_n_trees = parse_int32_strict(val, ctx);
        } else if (key == "gbm_lr") {
            cfg.gbm_lr = parse_double_strict(val, ctx);
        } else if (key == "gbm_max_depth") {
            cfg.gbm_max_depth = parse_int32_strict(val, ctx);
        } else if (key == "gbm_min_leaf") {
            // Tighter bound than plain int32 -- see parse_bounded_int's comment above
            // (gbm.cpp computes 2 * min_leaf). The dedicated "gbm_min_leaf must be >= 1"
            // check a few lines down still gives the clearer error for <= 0.
            cfg.gbm_min_leaf = parse_bounded_int(val, ctx, -1'000'000, 1'000'000);
        } else if (key == "max_iter") {
            cfg.max_iter = parse_int32_strict(val, ctx);
        } else if (key == "tol") {
            cfg.tol = parse_double_strict(val, ctx);
        } else if (key == "n_threads") {
            cfg.n_threads = parse_int32_strict(val, ctx);
        }
        // Unknown keys are silently ignored by design -- see header comment.
    }

    if (!model_seen) {
        throw std::runtime_error("missing required config key 'model' in " + path);
    }
    // BUG FIX (notes/ML_SPEC.md "Integration notes"): gbm.cpp's split search walks
    // `c` from `min_leaf` to `n - min_leaf` and reads `order[c - 1]`. With
    // gbm_min_leaf <= 0 that loop can start at c <= 0, reading order[-1] (or worse)
    // -- an out-of-bounds read that crashes release builds and aborts debug/UBSan
    // ones instead of giving a clean error. A leaf with zero or negative rows makes
    // no sense anyway, so reject it here, the same way an unknown `model` is
    // rejected above.
    if (cfg.gbm_min_leaf < 1) {
        throw std::runtime_error("gbm_min_leaf must be >= 1 (got " + std::to_string(cfg.gbm_min_leaf) +
                                  ") in " + path);
    }
    // A negative embargo would let a row train on targets that end after its decision.
    if (cfg.embargo_days < 0) {
        throw std::runtime_error("embargo_days must be >= 0 (got " + std::to_string(cfg.embargo_days) +
                                  ") in " + path);
    }
    return cfg;
}
