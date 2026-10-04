// gbm.cpp -- see gbm.hpp for the plain-words explanation.
#include "gbm.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace {

// Grows one node (and, recursively, its whole subtree) for the sample
// indices in `rows` (kept in ascending original-row-index order, as the
// spec requires). Appends nodes to `arena.nodes` and returns the new
// node's own index within that array (NOT necessarily the tree's root --
// see gbm.hpp's comment on GbmTree::root). `r` is the current residual for
// every training row (indexed by original row number, same indexing as Xs).
int build_node(const std::vector<std::vector<double>>& Xs, const std::vector<double>& r,
                const std::vector<char>& dropped, const std::vector<int>& rows, int depth, int max_depth,
                int min_leaf, double learning_rate, GbmTree& arena) {
    int n = static_cast<int>(rows.size());

    auto make_leaf = [&]() -> int {
        double sum = 0.0;
        for (int row : rows) sum += r[row]; // sequential, ascending row order
        GbmNode leaf;
        leaf.leaf = true;
        leaf.value = learning_rate * (sum / static_cast<double>(n));
        int idx = static_cast<int>(arena.nodes.size());
        arena.nodes.push_back(leaf);
        return idx;
    };

    // BUG FIX (notes/ML_SPEC.md "Integration notes", pass 3): `n` and `min_leaf` are both
    // plain `int`s, so `2 * min_leaf` overflows (undefined behaviour) once gbm_min_leaf is
    // above roughly 2^30 -- config.cpp now rejects a min_leaf that extreme before it ever
    // reaches here, but computing this comparison in 64-bit is a free, independent defence
    // against the same bug if that bound is ever loosened.
    if (depth == max_depth || static_cast<long long>(n) < 2LL * static_cast<long long>(min_leaf)) {
        return make_leaf();
    }

    size_t p = Xs[0].size();

    double best_gain = -std::numeric_limits<double>::infinity();
    int best_feature = -1;
    double best_threshold = 0.0;

    for (size_t k = 0; k < p; ++k) {
        if (dropped[k]) continue;

        // Sort this node's rows by (feature value, row index) ascending.
        // `rows` is already in ascending row-index order, and std::stable_sort
        // preserves that relative order for equal feature values, which is
        // exactly the tie-break the spec asks for.
        std::vector<int> order = rows;
        std::stable_sort(order.begin(), order.end(),
                          [&](int a, int b) { return Xs[a][k] < Xs[b][k]; });

        // Prefix sums of the residual, in that sorted order (sequential,
        // ascending position). IMPORTANT (see notes/ML_SPEC.md "Integration
        // notes"): "total" in the gain formula below is prefix[n], i.e. the
        // residual sum RE-ADDED in this feature's own sorted order -- not a
        // single sum computed once in row-index order and reused across
        // features. Floating-point addition is not associative, so summing
        // the same numbers in a different order can land on a different
        // last bit; the spec ties "total" to the prefix array built two
        // lines above it, so every feature gets its own total consistent
        // with its own prefix sums (this matches the Python reference).
        std::vector<double> prefix(n + 1, 0.0);
        for (int c = 0; c < n; ++c) prefix[c + 1] = prefix[c] + r[order[c]];
        double total_s = prefix[n];

        for (int c = min_leaf; c <= n - min_leaf; ++c) {
            double v_prev = Xs[order[c - 1]][k];
            double v_cur = Xs[order[c]][k];
            if (!(v_prev < v_cur)) continue; // not a distinct boundary -- skip

            double nL = c;
            double nR = n - c;
            double sL = prefix[c];
            double sR = total_s - sL;
            double gain = (sL * sL) / nL + (sR * sR) / nR - (total_s * total_s) / n;

            // threshold = midpoint of the two neighbouring values. When v_prev and
            // v_cur are ADJACENT doubles (nothing representable in between), their
            // true mathematical average can round to exactly v_cur -- then "x <=
            // threshold" would wrongly pull the v_cur rows into the LEFT child too
            // (even making the right child empty), contradicting the nL/nR split
            // sizes just used for the gain above. Per notes/ML_SPEC.md "Integration
            // notes": if that happens, fall back to v_prev as the threshold instead
            // (still strictly between the two groups, since v_prev < v_cur).
            double mid = (v_prev + v_cur) / 2.0;
            double threshold = (mid == v_cur) ? v_prev : mid;

            if (gain > best_gain) { // strict > : first (lowest k, then lowest c) wins ties
                best_gain = gain;
                best_feature = static_cast<int>(k);
                best_threshold = threshold;
            }
        }
    }

    if (best_feature == -1 || best_gain <= 1e-12) {
        return make_leaf();
    }

    // Partition by the ACTUAL threshold comparison (spec section 3: "Children:
    // L = {x'_k <= threshold}, R = rest"), not by the sorted CUT POSITION used
    // above to search for the gain. These usually agree, but can disagree right
    // at the adjacent-double rounding case handled above -- filtering by value
    // here (instead of slicing best_order at best_cut) keeps the actual children
    // consistent with the leaf/prediction routing, which also compares by value
    // (see eval_tree below and notes/ML_SPEC.md "Integration notes"). `rows` is
    // already in ascending row-index order, so both outputs stay in that order
    // too -- no re-sort needed.
    std::vector<int> left, right;
    left.reserve(rows.size());
    right.reserve(rows.size());
    for (int row : rows) {
        if (Xs[row][best_feature] <= best_threshold) {
            left.push_back(row);
        } else {
            right.push_back(row);
        }
    }

    // Both children are fully built (and already appended to arena.nodes)
    // BEFORE this node itself is appended below -- which is exactly why
    // this node's own index will end up higher than either child's, and
    // why the overall tree's root (this function's top-level call) ends up
    // as the LAST node in the array, not the first. See gbm.hpp.
    int left_idx = build_node(Xs, r, dropped, left, depth + 1, max_depth, min_leaf, learning_rate, arena);
    int right_idx = build_node(Xs, r, dropped, right, depth + 1, max_depth, min_leaf, learning_rate, arena);

    GbmNode internal;
    internal.leaf = false;
    internal.feature = best_feature;
    internal.threshold = best_threshold;
    internal.left = left_idx;
    internal.right = right_idx;
    int idx = static_cast<int>(arena.nodes.size());
    arena.nodes.push_back(internal);
    return idx;
}

double eval_tree(const GbmTree& tree, int idx, const std::vector<double>& x) {
    const GbmNode& node = tree.nodes[idx];
    if (node.leaf) return node.value;
    if (x[node.feature] <= node.threshold) return eval_tree(tree, node.left, x);
    return eval_tree(tree, node.right, x);
}

} // namespace

GbmModel fit_gbm(const std::vector<std::vector<double>>& Xs, const std::vector<double>& y, double ybar,
                  const std::vector<char>& dropped, int n_trees, double learning_rate, int max_depth,
                  int min_leaf) {
    int n = static_cast<int>(Xs.size());
    GbmModel model;
    model.ybar = ybar;

    std::vector<double> F(n, ybar); // current running prediction for every training row

    for (int m = 0; m < n_trees; ++m) {
        std::vector<double> r(n);
        for (int i = 0; i < n; ++i) r[i] = y[i] - F[i];

        std::vector<int> all_rows(n);
        for (int i = 0; i < n; ++i) all_rows[i] = i;

        GbmTree tree;
        // Capture the ACTUAL root index build_node() returns (see gbm.hpp --
        // it is the last node appended, not node 0). Discarding this return
        // value and assuming the root is always index 0 was the bug that
        // used to make every gbm prediction silently read the wrong leaf.
        tree.root = build_node(Xs, r, dropped, all_rows, 0, max_depth, min_leaf, learning_rate, tree);

        for (int i = 0; i < n; ++i) F[i] += eval_tree(tree, tree.root, Xs[i]);
        model.trees.push_back(std::move(tree));
    }

    return model;
}

double predict_gbm(const GbmModel& model, const std::vector<double>& x_std) {
    // ML_SPEC.md section 3: "Prediction for the test row: ybar + SUM_m leaf_m(x'_test)"
    // -- sum every tree's leaf contribution FIRST (sequentially, in tree order), and
    // only add ybar once at the very end. Folding ybar into a running total from the
    // start instead (`s = ybar; s += leaf_1; s += leaf_2; ...`) is mathematically the
    // same number but is a DIFFERENT floating-point parenthesization -- addition is not
    // associative, so that used to disagree with the Python reference by 1 ULP after
    // enough boosting rounds compounded the difference (see notes/ML_SPEC.md
    // "Integration notes"). This matches training's F_j accumulation style (ybar first,
    // then F_j += each round) for TRAINING rows because the spec itself describes that
    // as a round-by-round running update -- but the TEST prediction formula above is a
    // one-shot closed-form sum, so it gets the sum-then-add order instead.
    double leaf_sum = 0.0;
    for (const auto& tree : model.trees) leaf_sum += eval_tree(tree, tree.root, x_std);
    return model.ybar + leaf_sum;
}
