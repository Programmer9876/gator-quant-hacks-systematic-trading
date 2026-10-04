// gbm.hpp
//
// Plain-words explanation: the "gbm" model (spec section 3) is gradient
// boosting with squared-error loss: start by predicting the training
// average (ybar) for everyone, then repeatedly grow one small regression
// tree that predicts the CURRENT mistakes (residuals), and nudge every
// prediction a little bit (gbm_lr) towards fixing those mistakes. After
// gbm_n_trees rounds, the final prediction is ybar plus the sum of every
// tree's contribution.
//
// Each tree is grown depth-first: at every node we try every (non-dropped)
// feature and every possible split point, and keep whichever split reduces
// the sum of squared residuals the most. A node becomes a leaf once it is
// too deep, too small to split further, or no split helps enough.
#pragma once

#include <vector>

// One node of one tree. Leaves have leaf=true and `value` already includes
// the gbm_lr shrinkage (so predicting is just "add up every leaf value you
// land in"). Internal nodes route: x[feature] <= threshold -> left,
// else -> right. Nodes are stored in one flat array per tree (a small
// "arena"); `left`/`right` are indices into that array `nodes`.
struct GbmNode {
    bool leaf = true;
    double value = 0.0;
    int feature = -1;
    double threshold = 0.0;
    int left = -1;
    int right = -1;
};

// One whole tree: a flat array of nodes, plus WHICH index in that array is
// the root. The tree is grown depth-first, and every node is appended to
// `nodes` only once both of ITS children are already finished and appended
// (see build_node() in gbm.cpp) -- so a node's own index is always higher
// than either of its children's. That means the root (which has no parent)
// always ends up as the LAST node appended, not the first -- `root` records
// that index explicitly instead of assuming it is 0 (an earlier version of
// this file assumed root==0 and silently evaluated the wrong node for every
// single prediction; see notes/ML_SPEC.md "Integration notes").
struct GbmTree {
    std::vector<GbmNode> nodes;
    int root = -1;
};

struct GbmModel {
    double ybar = 0.0;
    std::vector<GbmTree> trees;
};

// Fits gbm_n_trees trees. `Xs` is n x p standardized training features,
// `y` the n raw training targets, `ybar` their mean, `dropped` marks which
// feature columns to skip when looking for splits (see preprocessing.hpp).
GbmModel fit_gbm(const std::vector<std::vector<double>>& Xs, const std::vector<double>& y, double ybar,
                  const std::vector<char>& dropped, int n_trees, double learning_rate, int max_depth,
                  int min_leaf);

// Predicts for one standardized feature vector: ybar + sum of every tree's
// contribution for that row.
double predict_gbm(const GbmModel& model, const std::vector<double>& x_std);
