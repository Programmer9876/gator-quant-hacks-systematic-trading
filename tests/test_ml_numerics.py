"""
tests/test_ml_numerics.py -- NUMERICAL correctness of both ML trainers, checked against
INDEPENDENT libraries and hand calculations (not just "Python agrees with C++").

Why this file exists (plain words)
----------------------------------
src/ml/compare_py_cpp.py already proves the Python trainer (src/ml/trainer_py.py) and the
C++ trainer (cpp/ml_trainer/build/ml_trainer.exe) give the SAME numbers. But two programs
can agree and both be wrong. This file checks each model against a third, independent
source of truth:

  ridge  -> numpy closed form, and scikit-learn Ridge (alpha = lambda * n)
  enet   -> scikit-learn ElasticNet (alpha = lambda, l1_ratio = spec's alpha)
  logit  -> scikit-learn LogisticRegression (C = 1 / (lambda * n), intercept unpenalized)
            and statsmodels GLM with an L2 penalty that skips the intercept
  gbm    -> a brute-force tree builder written below (tries every split, no prefix sums)
  bootstrap -> our own re-implementation + numpy.quantile
  pbo    -> a 4-block example worked out BY HAND (see the comment in that test)
  permtest  -> numpy correlation + p-value range / null-distribution sanity
  plus "does it recover a known true relationship?" checks.

How a test talks to the trainers
--------------------------------
Every walk-forward test builds a tiny CSV where rows 0..n-1 are "history" and the LAST row
is the one we predict. min_train = n, so only that last row is actually fitted (all earlier
rows have fewer than n training rows and come back "too_few"). We then read the last line
of preds.csv / coefs.csv from BOTH trainers and compare each one to the reference.

Tests marked `xfail(strict=True)` document a REAL BUG found in this review: they currently
fail on purpose. When someone fixes the bug, the test will start passing, pytest will
report "XPASS(strict)" as a failure, and that is the signal to delete the xfail marker.

All files are written under results/tmp/ml_numerics_tests/ (inside the project folder).
Sizes are tiny: the whole file runs in well under a minute.
"""
from __future__ import annotations

import csv
import datetime as dt
import math
import subprocess
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from src.ml import trainer_py as tp

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "cpp" / "ml_trainer" / "build" / "ml_trainer.exe"
WORK = ROOT / "results" / "tmp" / "ml_numerics_tests"

needs_cpp = pytest.mark.skipif(not EXE.exists(), reason="cpp/ml_trainer/build/ml_trainer.exe not built")


# ======================================================================================
# Small helpers: write inputs, run each trainer, read outputs
# ======================================================================================
@pytest.fixture
def work(request) -> Path:
    """A fresh folder per test, inside the project (rule: never write outside it)."""
    d = WORK / request.node.name.replace("[", "_").replace("]", "").replace("/", "_")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _f(v: float) -> str:
    """Write a float so it reads back bit-for-bit identical ('' for NaN)."""
    v = float(v)
    return "" if math.isnan(v) else repr(v)


def month(i: int, start_year: int = 2010) -> str:
    """i-th month start as 'YYYY-MM-01' (i = 0 -> January of start_year)."""
    return f"{start_year + i // 12}-{i % 12 + 1:02d}-01"


def write_dataset(path: Path, X: np.ndarray, y: np.ndarray, dates=None, target_ends=None) -> None:
    """row_id,decision_ts,target_end,y,f0..f{p-1}. By default: monthly dates from 2010,
    target_end == decision_ts, so row i may train on every earlier row."""
    n, p = X.shape
    dates = dates or [month(i) for i in range(n)]
    target_ends = target_ends or dates
    lines = ["row_id,decision_ts,target_end,y," + ",".join(f"f{k}" for k in range(p))]
    for i in range(n):
        cells = [f"r{i}", dates[i], target_ends[i], _f(y[i])] + [_f(v) for v in X[i]]
        lines.append(",".join(cells))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_config(path: Path, **kv) -> None:
    kv.setdefault("n_threads", 1)
    path.write_text("".join(f"{k}={v}\n" for k, v in kv.items()), encoding="utf-8")


def _read_csv(path: Path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def run_walkforward(which: str, work: Path, data: Path, cfg: Path):
    """Runs one trainer ('py' or 'cpp'); returns (preds rows, coefs rows) as dict lists."""
    out, coefs = work / f"{which}_preds.csv", work / f"{which}_coefs.csv"
    argv = ["walkforward", "--data", str(data), "--config", str(cfg), "--out", str(out), "--coefs", str(coefs)]
    if which == "py":
        tp.main(argv)
    else:
        proc = subprocess.run([str(EXE)] + argv, capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, f"C++ trainer failed: {proc.stderr}"
    return _read_csv(out), (_read_csv(coefs) if coefs.exists() else [])


def run_stat(which: str, argv: list[str]):
    if which == "py":
        tp.main(argv)
    else:
        proc = subprocess.run([str(EXE)] + argv, capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, f"C++ trainer failed: {proc.stderr}"


TRAINERS = ["py", pytest.param("cpp", marks=needs_cpp)]


def last_row_fit(which, work, X_hist, y_hist, x_test, **cfg):
    """History rows + one test row; only the test row is fitted (min_train = n).
    Returns (pred, prob, b0, coef vector, status, lambda_used) for that last row."""
    n, p = X_hist.shape
    X = np.vstack([X_hist, x_test[None, :]])
    y = np.append(y_hist, np.nan)
    write_dataset(work / "data.csv", X, y)
    cfg.setdefault("min_train", n)
    write_config(work / "cfg.txt", **cfg)
    preds, coefs = run_walkforward(which, work, work / "data.csv", work / "cfg.txt")
    pr = preds[-1]
    b0, b = float("nan"), np.full(p, np.nan)
    if coefs:
        c = coefs[-1]
        b0 = float(c["b0"])
        b = np.array([float(c[f"f{k}"]) for k in range(p)])
    return float(pr["pred"]), float(pr["prob"]), b0, b, pr["status"], float(pr["lambda_used"])


def standardize_ref(X_hist: np.ndarray, x_test: np.ndarray):
    """Reference standardization with plain numpy: mean / population sd per column."""
    mu, sd = X_hist.mean(axis=0), X_hist.std(axis=0, ddof=0)
    return (X_hist - mu) / sd, (x_test - mu) / sd


def make_linear(n, p, seed, beta=None, noise=0.5):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)) * rng.uniform(0.5, 3.0, size=p) + rng.normal(size=p)
    beta = rng.normal(size=p) if beta is None else np.asarray(beta, float)
    y = X @ beta + noise * rng.normal(size=n) + 0.3
    return X, y, rng.normal(size=p)


# ======================================================================================
# 0. Building blocks: RNG and calendar
# ======================================================================================
def test_splitmix64_matches_published_reference_values():
    """splitmix64 seeded with 0 has well-known first outputs (Vigna's reference code)."""
    rng = tp.SplitMix64(0)
    assert [rng.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


def test_days_from_civil_matches_python_datetime():
    """Python's day-number helper vs datetime's own ordinal, across 1600-2400."""
    rng = np.random.default_rng(0)
    epoch = dt.date(1970, 1, 1).toordinal()
    for ordinal in rng.integers(dt.date(1600, 1, 1).toordinal(), dt.date(2400, 12, 31).toordinal(), 3000):
        d = dt.date.fromordinal(int(ordinal))
        assert tp.days_from_civil(d.year, d.month, d.day) == d.toordinal() - epoch


@needs_cpp
def test_cpp_handles_dates_across_march_2000(work):
    """Monthly data 1999-01 .. 2001-12 (perfectly valid input) must run and match Python."""
    X, y, _ = make_linear(36, 2, seed=1)
    dates = [month(i, start_year=1999) for i in range(36)]
    write_dataset(work / "data.csv", X, y, dates=dates)
    write_config(work / "cfg.txt", model="ridge", min_train=5)
    py, _ = run_walkforward("py", work, work / "data.csv", work / "cfg.txt")
    cpp, _ = run_walkforward("cpp", work, work / "data.csv", work / "cfg.txt")
    for a, b in zip(py, cpp):
        assert a["n_train"] == b["n_train"]


@needs_cpp
def test_cpp_no_lookahead_when_targets_cross_march_2000(work):
    n = 9
    X = np.random.default_rng(0).normal(size=(n, 1))
    y = np.arange(n, dtype=float)
    dates = [f"1999-{m:02d}-01" for m in range(6, 13)] + ["2000-01-01", "2000-02-01"]
    ends = [f"1999-12-01", "2000-01-01", "2000-02-01"] + [f"2000-{m:02d}-01" for m in range(3, 9)]
    write_dataset(work / "data.csv", X, y, dates=dates, target_ends=ends)
    write_config(work / "cfg.txt", model="ridge", min_train=1)
    py, _ = run_walkforward("py", work, work / "data.csv", work / "cfg.txt")
    cpp, _ = run_walkforward("cpp", work, work / "data.csv", work / "cfg.txt")
    assert [r["n_train"] for r in cpp] == [r["n_train"] for r in py]
    assert py[0]["n_train"] == "0"     # nothing had finished before 1999-06-01


# ======================================================================================
# 1. Ridge vs numpy closed form and scikit-learn
# ======================================================================================
@pytest.mark.parametrize("which", TRAINERS)
@pytest.mark.parametrize("lam", [0.01, 1.0, 25.0])
def test_ridge_matches_closed_form_and_sklearn(which, lam, work):
    from sklearn.linear_model import Ridge

    X, y, x_test = make_linear(60, 4, seed=11)
    pred, _, b0, b, status, _ = last_row_fit(which, work, X, y, x_test, model="ridge", **{"lambda": lam})
    assert status == "ok"
    Xs, xs = standardize_ref(X, x_test)
    n, p = Xs.shape

    # closed form from the spec: (Xs'Xs/n + lam I) b = Xs'(y - ybar)/n
    b_ref = np.linalg.solve(Xs.T @ Xs / n + lam * np.eye(p), Xs.T @ (y - y.mean()) / n)
    np.testing.assert_allclose(b, b_ref, rtol=1e-10, atol=1e-12)
    assert b0 == pytest.approx(y.mean(), rel=1e-12)
    assert pred == pytest.approx(y.mean() + xs @ b_ref, rel=1e-10, abs=1e-12)

    # scikit-learn: minimizes ||y - Xb||^2 + alpha ||b||^2  ->  alpha = lam * n
    sk = Ridge(alpha=lam * n, fit_intercept=True, solver="cholesky").fit(Xs, y)
    np.testing.assert_allclose(b, sk.coef_, rtol=1e-9, atol=1e-11)
    assert pred == pytest.approx(sk.predict(xs[None, :])[0], rel=1e-9, abs=1e-11)


@pytest.mark.parametrize("which", TRAINERS)
def test_ridge_with_missing_features_matches_spec_formula(which, work):
    """NaN features: mean/sd from non-NaN values only, NaN -> 0 after standardizing."""
    X, y, x_test = make_linear(50, 3, seed=12)
    X[[3, 10, 17], 1] = np.nan
    x_test[2] = np.nan
    pred, _, _, b, status, _ = last_row_fit(which, work, X, y, x_test, model="ridge", **{"lambda": 0.5})
    assert status == "ok"
    mu, sd = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
    Xs = np.nan_to_num((X - mu) / sd)
    xs = np.nan_to_num((x_test - mu) / sd)
    n = len(y)
    b_ref = np.linalg.solve(Xs.T @ Xs / n + 0.5 * np.eye(3), Xs.T @ (y - y.mean()) / n)
    np.testing.assert_allclose(b, b_ref, rtol=1e-10, atol=1e-12)
    assert pred == pytest.approx(y.mean() + xs @ b_ref, rel=1e-10)


@pytest.mark.parametrize("which", TRAINERS)
def test_ridge_singular_system_reports_fail(which, work):
    """Two identical columns and lambda = 0 -> Cholesky pivot ~0 -> status 'fail', NaN pred."""
    X, y, x_test = make_linear(40, 2, seed=13)
    X[:, 1] = X[:, 0]
    x_test[1] = x_test[0]
    pred, _, _, _, status, _ = last_row_fit(which, work, X, y, x_test, model="ridge", **{"lambda": 0.0})
    assert status == "fail" and math.isnan(pred)


@pytest.mark.parametrize("which", TRAINERS)
def test_constant_feature_is_dropped_with_zero_coefficient(which, work):
    X, y, x_test = make_linear(40, 3, seed=14)
    X[:, 2] = 7.0
    pred, _, _, b, status, _ = last_row_fit(which, work, X, y, x_test, model="ridge", **{"lambda": 1.0})
    assert status == "ok" and b[2] == 0.0


# ======================================================================================
# 2. Elastic net vs scikit-learn ElasticNet
# ======================================================================================
@pytest.mark.parametrize("which", TRAINERS)
@pytest.mark.parametrize("lam,alpha", [(0.05, 0.5), (0.3, 0.9), (0.5, 0.1), (2.0, 1.0)])
def test_enet_matches_sklearn(which, lam, alpha, work):
    from sklearn.linear_model import ElasticNet

    X, y, x_test = make_linear(80, 5, seed=21, beta=[1.5, -0.8, 0.0, 0.05, 0.0])
    pred, _, b0, b, status, _ = last_row_fit(which, work, X, y, x_test, model="enet",
                                             **{"lambda": lam, "alpha": alpha, "tol": 1e-13, "max_iter": 100000})
    assert status == "ok"
    Xs, xs = standardize_ref(X, x_test)
    # sklearn: (1/2n)||y - Xb - c||^2 + a*l1*||b||_1 + a*(1-l1)/2*||b||^2  -> a = lam, l1 = alpha
    sk = ElasticNet(alpha=lam, l1_ratio=alpha, fit_intercept=True, tol=1e-14, max_iter=1_000_000).fit(Xs, y)
    np.testing.assert_allclose(b, sk.coef_, atol=1e-6)
    assert pred == pytest.approx(sk.predict(xs[None, :])[0], abs=1e-6)
    # exact zeros must agree too (that is the whole point of the L1 part)
    assert list(b == 0.0) == list(sk.coef_ == 0.0)


# ======================================================================================
# 3. Logistic regression vs scikit-learn and statsmodels
# ======================================================================================
def make_logistic(n, p, seed, beta, b0=0.3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)) * 2.0 + 1.0
    t = b0 + ((X - X.mean(0)) / X.std(0)) @ np.asarray(beta, float)
    u = rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-t))
    y = np.where(u, rng.uniform(0.01, 1.0, n), -rng.uniform(0.01, 1.0, n))   # label = y > 0
    return X, y, rng.normal(size=p)


@pytest.mark.parametrize("which", TRAINERS)
@pytest.mark.parametrize("lam", [0.001, 0.05, 1.0])
def test_logit_matches_sklearn_and_statsmodels(which, lam, work):
    from sklearn.linear_model import LogisticRegression
    import statsmodels.api as sm

    X, y, x_test = make_logistic(120, 3, seed=31, beta=[1.0, -0.7, 0.0])
    pred, prob, b0, b, status, _ = last_row_fit(which, work, X, y, x_test, model="logit",
                                                **{"lambda": lam, "tol": 1e-12})
    assert status == "ok"
    Xs, xs = standardize_ref(X, x_test)
    u = (y > 0).astype(int)
    n = len(y)

    # sklearn: 0.5||b||^2 + C * sum(logloss); ours * (1/lam): -> C = 1/(lam*n); intercept unpenalized
    sk = LogisticRegression(C=1.0 / (lam * n), solver="newton-cholesky", tol=1e-14, max_iter=1000).fit(Xs, u)
    np.testing.assert_allclose(b, sk.coef_[0], atol=1e-6)
    assert b0 == pytest.approx(sk.intercept_[0], abs=1e-6)
    assert prob == pytest.approx(sk.predict_proba(xs[None, :])[0, 1], abs=1e-6)
    assert pred == pytest.approx(prob - 0.5, abs=1e-15)

    # statsmodels: -loglik/n + alpha_k * b_k^2 / 2 (L1_wt=0), alpha_0 = 0 leaves intercept free.
    # Its coordinate-descent solver stops early (gradient ~1e-5 at its answer, checked), so it
    # gets a looser 1e-4; the exact optimality check below is the precise one.
    glm = sm.GLM(u, sm.add_constant(Xs), family=sm.families.Binomial())
    res = glm.fit_regularized(method="elastic_net", alpha=np.r_[0.0, [lam] * 3], L1_wt=0.0,
                              cnvrg_tol=1e-14, maxiter=1000)
    np.testing.assert_allclose(np.r_[b0, b], res.params, atol=1e-4)

    # Optimality (no library needed): at the minimum the gradient of
    # (1/n) sum logloss + lam/2 ||b||^2 must be zero in every coordinate.
    prob_train = 1.0 / (1.0 + np.exp(-(b0 + Xs @ b)))
    grad = np.r_[np.mean(prob_train - u), Xs.T @ (prob_train - u) / n + lam * b]
    assert np.abs(grad).max() < 1e-10


# ======================================================================================
# 4. Gradient boosting vs a brute-force tree builder written here
# ======================================================================================
def brute_tree(X, r, rows, depth, max_depth, min_leaf, lr):
    """Tries EVERY feature and EVERY midpoint between distinct values, scoring each split by
    the actual drop in sum of squared errors (numpy, no prefix sums). Returns a nested tuple:
    ('leaf', value) or ('split', k, thr, left, right)."""
    rr = r[rows]
    if depth == max_depth or len(rows) < 2 * min_leaf:
        return ("leaf", lr * rr.mean())
    sse_parent = ((rr - rr.mean()) ** 2).sum()
    best = (-np.inf, None, None)
    for k in range(X.shape[1]):
        vals = np.unique(X[rows, k])
        for lo, hi in zip(vals[:-1], vals[1:]):
            thr = (lo + hi) / 2.0
            left = rows[X[rows, k] <= thr]
            right = rows[X[rows, k] > thr]
            if len(left) < min_leaf or len(right) < min_leaf:
                continue
            sse = ((r[left] - r[left].mean()) ** 2).sum() + ((r[right] - r[right].mean()) ** 2).sum()
            if sse_parent - sse > best[0]:
                best = (sse_parent - sse, k, thr)
    if best[1] is None or best[0] <= 1e-12:
        return ("leaf", lr * rr.mean())
    _, k, thr = best
    left, right = rows[X[rows, k] <= thr], rows[X[rows, k] > thr]
    return ("split", k, thr, brute_tree(X, r, left, depth + 1, max_depth, min_leaf, lr),
            brute_tree(X, r, right, depth + 1, max_depth, min_leaf, lr))


def route(tree, x):
    while tree[0] == "split":
        tree = tree[3] if x[tree[1]] <= tree[2] else tree[4]
    return tree[1]


def brute_gbm_predict(Xs, y, xs, n_trees, lr, max_depth, min_leaf):
    F = np.full(len(y), y.mean())
    total = 0.0
    rows = np.arange(len(y))
    for _ in range(n_trees):
        tree = brute_tree(Xs, y - F, rows, 0, max_depth, min_leaf, lr)
        F += np.array([route(tree, Xs[j]) for j in rows])
        total += route(tree, xs)
    return y.mean() + total


@pytest.mark.parametrize("which", TRAINERS)
@pytest.mark.parametrize("depth,min_leaf", [(1, 3), (2, 5), (3, 4)])
def test_gbm_matches_brute_force_tree_builder(which, depth, min_leaf, work):
    X, y, x_test = make_linear(50, 3, seed=41)
    y = y + 2.0 * (X[:, 0] > X[:, 0].mean())        # a step, so trees have something to find
    cfg = dict(model="gbm", gbm_n_trees=15, gbm_lr=0.1, gbm_max_depth=depth, gbm_min_leaf=min_leaf)
    pred, *_ = last_row_fit(which, work, X, y, x_test, **cfg)
    Xs, xs = standardize_ref(X, x_test)
    ref = brute_gbm_predict(Xs, y, xs, 15, 0.1, depth, min_leaf)
    assert pred == pytest.approx(ref, rel=1e-9, abs=1e-12)


def _adjacent_float_feature(clusters_before: int):
    """Find a value a such that, after standardization, a and nextafter(a) become two
    ADJACENT doubles whose midpoint rounds UP to the larger one. Layout of the feature
    column: `clusters_before` groups of 10 at -5, -4, ... then 10 x a, 10 x nextafter(a)."""
    for a in np.linspace(0.1, 3.0, 50001):
        b = np.nextafter(a, 10.0)
        col = np.array([-5.0 + i for i in range(clusters_before) for _ in range(10)] + [a] * 10 + [b] * 10)
        m, s, _ = tp.standardize_fit(col[:, None])
        ap, bp = (a - m[0]) / s[0], (b - m[0]) / s[0]
        if np.nextafter(ap, 10.0) == bp and (ap + bp) / 2.0 == bp:
            return col, float(b)
    pytest.skip("no suitable adjacent-float value found")


@needs_cpp
def test_gbm_split_between_adjacent_doubles(work):
    """One feature: 10 rows at -5 (y=0), 10 at a (y=0), 10 at nextafter(a) (y=1). The best
    split is between a and nextafter(a). Both trainers must run and agree with each other
    and with the brute-force builder (which keeps v[c-1] <= thr < v[c] by construction
    only when the midpoint does not round -- so we compare the two trainers directly)."""
    col, b = _adjacent_float_feature(clusters_before=1)
    y = np.array([0.0] * 20 + [1.0] * 10)
    cfg = dict(model="gbm", gbm_n_trees=1, gbm_lr=1.0, gbm_max_depth=1, gbm_min_leaf=5)
    cpp = last_row_fit("cpp", work, col[:, None], y, np.array([b]), **cfg)[0]
    py = last_row_fit("py", work, col[:, None], y, np.array([b]), **cfg)[0]
    assert py == cpp
    # Sanity: a row equal to the training rows at nextafter(a) (all y=1) should get pred 1.
    assert cpp == pytest.approx(1.0)


# ======================================================================================
# 5. inner_cv (lambda selection) edge case: every inner fold purged
# ======================================================================================
@needs_cpp
def test_inner_cv_all_folds_purged_py_and_cpp_agree(work):
    rng = np.random.default_rng(0)
    n = 40
    X = rng.normal(size=(n, 2))
    y = X[:, 0] + rng.normal(size=n)
    dates = [month(i) for i in range(n)]
    ends = [month(i + 24) for i in range(n)]       # each target needs 24 months to realize
    write_dataset(work / "data.csv", X, y, dates=dates, target_ends=ends)
    write_config(work / "cfg.txt", model="ridge", min_train=8, inner_cv=1, **{"lambda": 1.0})
    py, _ = run_walkforward("py", work, work / "data.csv", work / "cfg.txt")
    cpp, _ = run_walkforward("cpp", work, work / "data.csv", work / "cfg.txt")
    for a, c in zip(py, cpp):
        assert float(a["lambda_used"]) == pytest.approx(float(c["lambda_used"]), nan_ok=True), a["row_id"]


# ======================================================================================
# 6. Bootstrap: per-rep values vs our own re-implementation, quantiles vs numpy
# ======================================================================================
class _SM64:
    """Independent splitmix64 (re-typed from the spec, not imported from trainer_py)."""
    def __init__(self, s):
        self.s = s & (2**64 - 1)

    def next(self):
        self.s = (self.s + 0x9E3779B97F4A7C15) & (2**64 - 1)
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & (2**64 - 1)
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & (2**64 - 1)
        return z ^ (z >> 31)


def _write_series(path: Path, r) -> None:
    path.write_text("r\n" + "".join(_f(v) + "\n" for v in r), encoding="utf-8")


def _bootstrap_out(which, work, r, block, reps, seed):
    _write_series(work / "s.csv", r)
    out = work / f"{which}_boot.csv"
    run_stat(which, ["bootstrap", "--series", str(work / "s.csv"), "--block", str(block),
                     "--reps", str(reps), "--seed", str(seed), "--out", str(out)])
    rows = _read_csv(out)
    summ = _read_csv(work / f"{which}_boot_summary.csv")
    reps_arr = np.array([[float(x["mean"]), float(x["sharpe"])] for x in rows])
    return reps_arr, summ


@pytest.mark.parametrize("which", TRAINERS)
def test_bootstrap_reps_match_independent_reimplementation(which, work):
    r = np.random.default_rng(51).normal(0.0005, 0.01, 103)
    block, reps, seed = 7, 200, 2024
    got, _ = _bootstrap_out(which, work, r, block, reps, seed)
    rng = _SM64(seed)
    n = len(r)
    for b in range(reps):
        starts = [rng.next() % (n - block + 1) for _ in range(math.ceil(n / block))]
        sample = np.concatenate([r[s:s + block] for s in starts])[:n]
        m, sd = sample.mean(), sample.std(ddof=1)
        assert got[b, 0] == pytest.approx(m, rel=1e-12, abs=1e-18)
        assert got[b, 1] == pytest.approx(m / sd * math.sqrt(252), rel=1e-11)


def _quantile_cases(which, work):
    """Several (series length, reps, seed) combos; yields (C++/Py summary, numpy quantiles)."""
    rng = np.random.default_rng(5)
    for trial in range(12):
        r = rng.normal(0.0005, 0.01, 97 + trial)
        got, summ = _bootstrap_out(which, work, r, 4, 37 + 13 * trial, trial)
        for row in summ:
            q = float(row["quantile"])
            yield float(row["mean"]), float(np.quantile(got[:, 0], q, method="linear"))
            yield float(row["sharpe"]), float(np.quantile(got[~np.isnan(got[:, 1]), 1], q, method="linear"))


@pytest.mark.parametrize("which", TRAINERS)
def test_bootstrap_quantiles_within_one_ulp_of_numpy(which, work):
    for got, exp in _quantile_cases(which, work):
        assert abs(got - exp) <= 2 * np.spacing(abs(exp))


def test_bootstrap_quantiles_exactly_numpy_python(work):
    for got, exp in _quantile_cases("py", work):
        assert got == exp


@needs_cpp
def test_bootstrap_quantiles_exactly_numpy_cpp(work):
    for got, exp in _quantile_cases("cpp", work):
        assert got == exp


# ======================================================================================
# 7. PBO on a hand-built 4-block example
# ======================================================================================
# S = 4 blocks of 2 rows, N = 3 strategies. H = [1, 3], L = [-1, 1], M = [0, 2].
#   A: H H L L     B: L L H H     C: M M M M
# Sharpe (mean / sd ddof=1) over 2 blocks:
#   [H,H] = 2/sqrt(4/3) = 1.732   [L,L] = 0   [H,L] = 1/sqrt(8/3) = 0.612   [M,M] = 0.866
# Combos in lexicographic order: {0,1} {0,2} {0,3} {1,2} {1,3} {2,3}
#   {0,1}: IS best A (1.732); OOS blocks 2,3: A=0, B=1.732, C=0.866 -> 0 below A
#          -> omega = 1/4 -> lambda = ln(1/3)
#   {0,2},{0,3},{1,2},{1,3}: IS A=B=0.612 < C=0.866 -> C; OOS A=B=0.612 < C -> 2 below C
#          -> omega = 3/4 -> lambda = ln 3
#   {2,3}: IS best B; OOS blocks 0,1: B=0 -> omega = 1/4 -> ln(1/3)
#   PBO = #(lambda <= 0) / 6 = 2/6 = 1/3
# Two extra "junk" rows go on top: T = 10, T mod S = 2, so they must be DROPPED. They hold
# huge values for B; if they were (wrongly) kept, B would win in-sample everywhere.
@pytest.mark.parametrize("which", TRAINERS)
def test_pbo_hand_example(which, work):
    H, L, M = [1.0, 3.0], [-1.0, 1.0], [0.0, 2.0]
    A, B, C = H + H + L + L, L + L + H + H, M * 4
    rows = [[0.0, 100.0, 0.0], [0.0, 101.0, 0.0]] + [list(t) for t in zip(A, B, C)]
    (work / "m.csv").write_text("A,B,C\n" + "".join(",".join(repr(v) for v in rw) + "\n" for rw in rows),
                                encoding="utf-8")
    out = work / f"{which}_pbo.csv"
    run_stat(which, ["pbo", "--matrix", str(work / "m.csv"), "--S", "4", "--out", str(out)])
    lam = [float(r["lambda_c"]) for r in _read_csv(out)]
    ln3 = math.log(3.0)
    np.testing.assert_allclose(lam, [-ln3, ln3, ln3, ln3, ln3, -ln3], rtol=1e-12)
    pbo = float(_read_csv(work / f"{which}_pbo_summary.csv")[0]["pbo"])
    assert pbo == pytest.approx(1.0 / 3.0, rel=1e-15)


# ======================================================================================
# 8. Permutation test: correlation vs numpy, p-value range and null behaviour
# ======================================================================================
def _permtest(which, work, x, y, reps, seed):
    _write_series(work / "x.csv", x)
    _write_series(work / "y.csv", y)
    out = work / f"{which}_perm.csv"
    run_stat(which, ["permtest", "--x", str(work / "x.csv"), "--y", str(work / "y.csv"),
                     "--reps", str(reps), "--seed", str(seed), "--out", str(out)])
    perms = np.array([float(r["r_perm"]) for r in _read_csv(out)])
    s = _read_csv(work / f"{which}_perm_summary.csv")[0]
    return float(s["r_obs"]), float(s["p_value"]), perms


@pytest.mark.parametrize("which", TRAINERS)
def test_permtest_matches_numpy_and_reimplementation(which, work):
    rng = np.random.default_rng(61)
    x = rng.normal(size=80)
    y = 0.3 * x + rng.normal(size=80)
    x[[5, 40]] = np.nan
    y[[5, 12]] = np.nan                            # pairwise: drop rows 5, 12, 40
    reps, seed = 300, 77
    r_obs, p, perms = _permtest(which, work, x, y, reps, seed)
    keep = ~np.isnan(x) & ~np.isnan(y)
    xs, ys = x[keep], y[keep]
    assert r_obs == pytest.approx(np.corrcoef(xs, ys)[0, 1], rel=1e-12)
    rng2, count = _SM64(seed), 0
    for b in range(reps):
        yw = ys.copy()
        for i in range(len(yw) - 1, 0, -1):
            j = rng2.next() % (i + 1)
            yw[i], yw[j] = yw[j], yw[i]
        rb = np.corrcoef(xs, yw)[0, 1]
        assert perms[b] == pytest.approx(rb, rel=1e-10, abs=1e-14)
        count += abs(rb) >= abs(np.corrcoef(xs, ys)[0, 1])
    assert p == pytest.approx((1 + count) / (reps + 1), rel=1e-15)
    assert 1.0 / (reps + 1) <= p <= 1.0


@pytest.mark.parametrize("which", TRAINERS)
def test_permtest_p_value_extremes(which, work):
    """Strong relation -> smallest possible p = 1/(B+1). y = -x is just as extreme (|r|)."""
    x = np.random.default_rng(62).normal(size=60)
    reps = 99
    assert _permtest(which, work, x, 3.0 * x + 1.0, reps, 1)[1] == pytest.approx(1.0 / 100)
    assert _permtest(which, work, x, -x, reps, 2)[1] == pytest.approx(1.0 / 100)


def test_permtest_null_p_values_roughly_uniform():
    """Under no relation the p-value is ~Uniform(0,1): across 40 independent datasets the
    mean p should be near 0.5 and only a few should fall below 0.05 (Python only, fast)."""
    rng = np.random.default_rng(63)
    ps = [tp.run_permtest(rng.normal(size=40), rng.normal(size=40), 99, s)[2] for s in range(40)]
    assert 0.35 < np.mean(ps) < 0.65
    assert sum(p < 0.05 for p in ps) <= 6
    assert all(0.01 <= p <= 1.0 for p in ps)


@pytest.mark.parametrize("which", TRAINERS)
@pytest.mark.xfail(strict=True, reason=(
    "Sanity defect (both trainers; spec silent): constant y gives r_obs = NaN, every "
    "|r_perm| >= |NaN| comparison is False, so p = 1/(B+1) -- the MOST significant value "
    "possible -- for data with no information. Should be NaN (or 1.0) / an error."))
def test_permtest_constant_series_is_not_significant(which, work):
    x = np.random.default_rng(64).normal(size=30)
    r_obs, p, _ = _permtest(which, work, x, np.full(30, 2.5), 49, 3)
    assert math.isnan(r_obs)
    assert math.isnan(p) or p >= 0.5


# ======================================================================================
# 9. Known true relation -> the fitted model recovers it
# ======================================================================================
@pytest.mark.parametrize("which", TRAINERS)
def test_ridge_recovers_true_coefficients(which, work):
    beta = np.array([2.0, -1.0, 0.0])
    X, y, x_test = make_linear(300, 3, seed=71, beta=beta, noise=0.05)
    pred, _, _, b, _, _ = last_row_fit(which, work, X, y, x_test, model="ridge", **{"lambda": 1e-8})
    raw_scale = b / X.std(axis=0)                  # coefficients are on the standardized scale
    np.testing.assert_allclose(raw_scale, beta, atol=0.01)
    assert pred == pytest.approx(x_test @ beta + 0.3, abs=0.05)


@pytest.mark.parametrize("which", TRAINERS)
def test_enet_zeroes_out_irrelevant_features(which, work):
    X, y, x_test = make_linear(200, 4, seed=72, beta=[1.0, 0.0, -1.0, 0.0], noise=0.3)
    _, _, _, b, _, _ = last_row_fit(which, work, X, y, x_test, model="enet", **{"lambda": 0.1, "alpha": 1.0})
    assert b[1] == 0.0 and b[3] == 0.0
    assert b[0] > 0.3 and b[2] < -0.3


@pytest.mark.parametrize("which", TRAINERS)
def test_logit_recovers_true_coefficients(which, work):
    beta = [1.5, -1.0, 0.0]
    X, y, x_test = make_logistic(600, 3, seed=73, beta=beta, b0=0.3)
    _, _, b0, b, _, _ = last_row_fit(which, work, X, y, x_test, model="logit", **{"lambda": 1e-6})
    np.testing.assert_allclose(b, beta, atol=0.3)   # ~2.5 standard errors at n = 600
    assert b0 == pytest.approx(0.3, abs=0.3)


@pytest.mark.parametrize("which", TRAINERS)
def test_gbm_learns_a_step_function(which, work):
    rng = np.random.default_rng(74)
    X = rng.normal(size=(80, 2))
    y = np.where(X[:, 0] > 0.0, 1.0, 0.0)
    cfg = dict(model="gbm", gbm_n_trees=40, gbm_lr=0.5, gbm_max_depth=1, gbm_min_leaf=5)
    hi = last_row_fit(which, work, X, y, np.array([1.5, 0.0]), **cfg)[0]
    lo = last_row_fit(which, work, X, y, np.array([-1.5, 0.0]), **cfg)[0]
    assert hi == pytest.approx(1.0, abs=0.01) and lo == pytest.approx(0.0, abs=0.01)


# ======================================================================================
# ROUND 2 (independent numerics tester). Everything below adds checks that round 1 did
# not cover: unpenalized / separable logit, enet optimality (KKT) conditions, p > n ridge,
# gbm on tied / missing / duplicated features, PBO vs an independent numpy version and a
# second hand example built around TIES, inner_cv vs an independent re-implementation,
# bootstrap edge cases, and numerical-robustness defects (marked xfail, see reasons).
# ======================================================================================

# --------------------------------------------------------------------------------------
# 10. Logistic regression: lambda = 0 (plain maximum likelihood), separable data, y == 0
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("which", TRAINERS)
def test_logit_lambda0_matches_statsmodels_mle(which, work):
    """lambda = 0 is ordinary logistic regression, which statsmodels' Newton solver nails
    to ~1e-12. Our answer must agree (the spec's extra 1e-12 on the diagonal is harmless)."""
    import statsmodels.api as sm

    X, y, x_test = make_logistic(150, 3, seed=101, beta=[0.8, -0.5, 0.3])
    pred, prob, b0, b, status, _ = last_row_fit(which, work, X, y, x_test, model="logit",
                                                **{"lambda": 0.0, "tol": 1e-13})
    assert status == "ok"
    Xs, xs = standardize_ref(X, x_test)
    u = (y > 0).astype(float)
    res = sm.Logit(u, sm.add_constant(Xs)).fit(method="newton", tol=1e-14, maxiter=200, disp=0)
    np.testing.assert_allclose(np.r_[b0, b], res.params, atol=1e-8)
    assert prob == pytest.approx(float(res.predict(np.r_[1.0, xs][None, :])[0]), abs=1e-9)


@pytest.mark.parametrize("which", TRAINERS)
def test_logit_separable_data_with_penalty_matches_sklearn(which, work):
    """Perfectly separable labels: without a penalty the MLE runs off to infinity, but
    with lambda > 0 there is a unique finite answer that sklearn must also find."""
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(102)
    X = rng.normal(size=(80, 2))
    y = np.where(X[:, 0] > 0.1, 0.5, -0.5)            # label decided by feature 0 alone
    x_test = np.array([0.3, -0.2])
    lam = 0.01
    pred, prob, b0, b, status, _ = last_row_fit(which, work, X, y, x_test, model="logit",
                                                **{"lambda": lam, "tol": 1e-13})
    assert status == "ok"
    Xs, xs = standardize_ref(X, x_test)
    n = len(y)
    sk = LogisticRegression(C=1.0 / (lam * n), solver="newton-cholesky", tol=1e-15, max_iter=1000)
    sk.fit(Xs, (y > 0).astype(int))
    np.testing.assert_allclose(b, sk.coef_[0], atol=1e-6)
    assert b0 == pytest.approx(sk.intercept_[0], abs=1e-6)
    assert b[0] > 3.0                                    # big, but finite


@pytest.mark.parametrize("which", TRAINERS)
def test_logit_label_rule_is_strictly_positive(which, work):
    """Spec: u = 1 only if y > 0. Rows with y == 0 exactly must count as label 0."""
    from sklearn.linear_model import LogisticRegression

    X, y, x_test = make_logistic(100, 2, seed=103, beta=[1.0, 0.5])
    y[::4] = 0.0                                          # a quarter of the targets are exactly 0
    lam = 0.05
    _, prob, b0, b, status, _ = last_row_fit(which, work, X, y, x_test, model="logit", **{"lambda": lam})
    assert status == "ok"
    Xs, xs = standardize_ref(X, x_test)
    sk = LogisticRegression(C=1.0 / (lam * len(y)), solver="newton-cholesky", tol=1e-15, max_iter=1000)
    sk.fit(Xs, (y > 0).astype(int))
    np.testing.assert_allclose(np.r_[b0, b], np.r_[sk.intercept_, sk.coef_[0]], atol=1e-6)


# --------------------------------------------------------------------------------------
# 11. Elastic net: optimality conditions, the "lambda_max" boundary, alpha = 0 == ridge
# --------------------------------------------------------------------------------------
def _enet_gradient_parts(Xs, y, b):
    """(1/n) X'^T (y - ybar - X' b): the 'correlation with the residual' for each feature."""
    n = len(y)
    r = y - y.mean() - Xs @ b
    return Xs.T @ r / n


@pytest.mark.parametrize("which", TRAINERS)
@pytest.mark.parametrize("lam,alpha", [(0.1, 0.7), (0.02, 0.3)])
def test_enet_satisfies_kkt_conditions(which, lam, alpha, work):
    """The exact answer of the enet problem must satisfy (KKT, no library needed):
       nonzero b_k:  c_k - lam*(1-alpha)*b_k == lam*alpha*sign(b_k)
       zero    b_k:  |c_k| <= lam*alpha
    where c_k = (1/n) x'_k . (y - ybar - X'b)."""
    X, y, x_test = make_linear(90, 6, seed=111, beta=[1.0, -0.6, 0.0, 0.02, 0.0, 0.3])
    _, _, _, b, status, _ = last_row_fit(which, work, X, y, x_test, model="enet",
                                         **{"lambda": lam, "alpha": alpha, "tol": 1e-14, "max_iter": 200000})
    assert status == "ok"
    Xs, _ = standardize_ref(X, x_test)
    c = _enet_gradient_parts(Xs, y, b)
    for k in range(len(b)):
        if b[k] != 0.0:
            assert c[k] - lam * (1 - alpha) * b[k] == pytest.approx(lam * alpha * np.sign(b[k]), abs=1e-9)
        else:
            assert abs(c[k]) <= lam * alpha + 1e-12
    assert np.count_nonzero(b) >= 1


@pytest.mark.parametrize("which", TRAINERS)
def test_enet_lambda_max_boundary(which, work):
    """lambda_max = max_k |x'_k . (y - ybar)| / (n * alpha) is the smallest penalty that
    zeroes EVERY coefficient. Just above it: all zero. Just below it: exactly the one
    feature with the largest |correlation| switches on."""
    alpha = 0.6
    X, y, x_test = make_linear(70, 4, seed=112)
    Xs, _ = standardize_ref(X, x_test)
    corr = Xs.T @ (y - y.mean()) / len(y)
    lam_max = np.abs(corr).max() / alpha
    _, _, _, b_hi, *_ = last_row_fit(which, work, X, y, x_test, model="enet",
                                     **{"lambda": lam_max * 1.001, "alpha": alpha})
    assert np.all(b_hi == 0.0)
    _, _, _, b_lo, *_ = last_row_fit(which, work, X, y, x_test, model="enet",
                                     **{"lambda": lam_max * 0.99, "alpha": alpha})
    assert list(np.nonzero(b_lo)[0]) == [int(np.argmax(np.abs(corr)))]


@pytest.mark.parametrize("which", TRAINERS)
def test_enet_with_alpha0_equals_ridge_closed_form(which, work):
    """alpha = 0 removes the L1 part, so enet must land on the ridge closed form."""
    X, y, x_test = make_linear(60, 5, seed=113)
    lam = 0.3
    pred, _, _, b, _, _ = last_row_fit(which, work, X, y, x_test, model="enet",
                                       **{"lambda": lam, "alpha": 0.0, "tol": 1e-15, "max_iter": 200000})
    Xs, xs = standardize_ref(X, x_test)
    n, p = Xs.shape
    b_ref = np.linalg.solve(Xs.T @ Xs / n + lam * np.eye(p), Xs.T @ (y - y.mean()) / n)
    np.testing.assert_allclose(b, b_ref, atol=1e-10)
    assert pred == pytest.approx(y.mean() + xs @ b_ref, abs=1e-10)


# --------------------------------------------------------------------------------------
# 12. Ridge: more features than rows, and features with huge offsets / tiny scales
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("which", TRAINERS)
def test_ridge_more_features_than_rows(which, work):
    """p = 20 > n = 12: X'^T X' is singular, but + lambda*I makes it solvable."""
    from sklearn.linear_model import Ridge

    X, y, x_test = make_linear(12, 20, seed=121)
    lam = 0.5
    pred, _, _, b, status, _ = last_row_fit(which, work, X, y, x_test, model="ridge", **{"lambda": lam})
    assert status == "ok"
    Xs, xs = standardize_ref(X, x_test)
    n = len(y)
    sk = Ridge(alpha=lam * n, fit_intercept=True, solver="svd").fit(Xs, y)
    np.testing.assert_allclose(b, sk.coef_, rtol=1e-9, atol=1e-11)
    assert pred == pytest.approx(sk.predict(xs[None, :])[0], rel=1e-9)


@pytest.mark.parametrize("which", TRAINERS)
def test_ridge_is_invariant_to_feature_units(which, work):
    """Standardization means feature UNITS cannot matter: shifting a column by 1e9 and
    shrinking another to the 1e-7 scale must give the same prediction (to ~1e-6 relative,
    the precision left in a value like 1e9 + 0.01)."""
    X, y, x_test = make_linear(50, 3, seed=122)
    base = last_row_fit(which, work, X, y, x_test, model="ridge", **{"lambda": 0.2})[0]
    X2, xt2 = X.copy(), x_test.copy()
    X2[:, 0] += 1e9
    xt2[0] += 1e9
    X2[:, 2] *= 1e-7
    xt2[2] *= 1e-7
    moved = last_row_fit(which, work, X2, y, xt2, model="ridge", **{"lambda": 0.2})[0]
    assert moved == pytest.approx(base, rel=1e-6)


# --------------------------------------------------------------------------------------
# 13. gbm vs the brute-force builder on harder inputs: tied values, NaNs, a dropped
#     (all-missing) column and a DUPLICATED column (gain tie -> lower feature index wins)
# --------------------------------------------------------------------------------------
def standardize_ref_nan(X_hist, x_test):
    """numpy reference of spec section 2: mean/population-sd over non-NaN values, NaN -> 0,
    a column with no data or sd < 1e-12 -> all zeros."""
    Xs, xs = np.zeros_like(X_hist), np.zeros_like(x_test)
    for k in range(X_hist.shape[1]):
        col = X_hist[:, k]
        ok = ~np.isnan(col)
        if not ok.any() or col[ok].std() < 1e-12:
            continue
        mu, sd = col[ok].mean(), col[ok].std()
        Xs[:, k] = np.where(ok, (col - mu) / sd, 0.0)
        xs[k] = 0.0 if np.isnan(x_test[k]) else (x_test[k] - mu) / sd
    return Xs, xs


def _messy_gbm_data(seed):
    rng = np.random.default_rng(seed)
    n = 60
    f0 = rng.integers(0, 4, n).astype(float)             # only 4 distinct values -> many ties
    f1 = rng.normal(size=n)
    f1[rng.choice(n, 8, replace=False)] = np.nan         # some missing values
    f2 = np.full(n, np.nan)                              # never observed -> dropped
    f3 = f0.copy()                                       # exact duplicate of f0
    X = np.c_[f0, f1, f2, f3]
    y = 1.5 * (f0 >= 2) + 0.5 * np.nan_to_num(f1) + 0.2 * rng.normal(size=n)
    return X, y


@pytest.mark.parametrize("which", TRAINERS)
@pytest.mark.parametrize("depth,min_leaf,n_trees", [(1, 5, 10), (2, 4, 12), (3, 6, 8)])
def test_gbm_messy_features_match_brute_force(which, depth, min_leaf, n_trees, work):
    X, y = _messy_gbm_data(seed=131)
    # The test row disagrees between f0 and its copy f3: the trees must route on f0
    # (the LOWER index wins an exact gain tie), so the answer reveals which one was used.
    x_test = np.array([3.0, np.nan, 1.0, 0.0])
    cfg = dict(model="gbm", gbm_n_trees=n_trees, gbm_lr=0.2, gbm_max_depth=depth, gbm_min_leaf=min_leaf)
    pred, *_ = last_row_fit(which, work, X, y, x_test, **cfg)
    Xs, xs = standardize_ref_nan(X, x_test)
    ref = brute_gbm_predict(Xs, y, xs, n_trees, 0.2, depth, min_leaf)
    assert pred == pytest.approx(ref, rel=1e-9, abs=1e-12)
    # Power check: routing on the copy (f3) instead would have given a clearly different answer.
    wrong = brute_gbm_predict(Xs, y, np.array([xs[3], xs[1], xs[2], xs[0]]), n_trees, 0.2, depth, min_leaf)
    assert abs(wrong - ref) > 0.05


@pytest.mark.parametrize("which", TRAINERS)
@pytest.mark.parametrize("n_hist", [9, 10])
def test_gbm_min_leaf_boundary(which, n_hist, work):
    """min_leaf = 5: 10 rows can split exactly once (5 | 5); 9 rows can never split, so
    every tree is one leaf and the prediction is the same for any test row."""
    rng = np.random.default_rng(132)
    X = np.sort(rng.normal(size=(n_hist, 1)), axis=0)
    y = np.r_[np.zeros(5), np.ones(n_hist - 5)]
    cfg = dict(model="gbm", gbm_n_trees=5, gbm_lr=0.5, gbm_max_depth=2, gbm_min_leaf=5)
    lo = last_row_fit(which, work, X, y, np.array([X[0, 0]]), **cfg)[0]
    hi = last_row_fit(which, work, X, y, np.array([X[-1, 0]]), **cfg)[0]
    Xs, _ = standardize_ref(X, X[0])
    ref_lo = brute_gbm_predict(Xs, y, Xs[0], 5, 0.5, 2, 5)
    ref_hi = brute_gbm_predict(Xs, y, Xs[-1], 5, 0.5, 2, 5)
    assert lo == pytest.approx(ref_lo, abs=1e-12) and hi == pytest.approx(ref_hi, abs=1e-12)
    if n_hist == 10:
        assert hi - lo == pytest.approx(1.0 - 0.5 ** 5, abs=1e-12)  # 5 rounds of lr = 0.5
    else:
        assert hi == lo


# --------------------------------------------------------------------------------------
# 14. PBO: an independent numpy version on random data, and a hand example with TIES
# --------------------------------------------------------------------------------------
def _pbo_numpy(M, S):
    """Re-written from the spec with numpy (not trainer_py): drop T mod S rows, S blocks,
    every C(S, S/2) in-sample choice, rank of the in-sample winner out of sample."""
    M = M[M.shape[0] % S:]
    blocks = np.array_split(np.arange(M.shape[0]), S)
    N = M.shape[1]

    def sharpe(rows):
        sd = M[rows].std(axis=0, ddof=1)
        return np.where(sd == 0.0, -np.inf, M[rows].mean(axis=0) / np.where(sd == 0.0, 1.0, sd))

    lams = []
    for combo in combinations(range(S), S // 2):
        is_rows = np.concatenate([blocks[b] for b in combo])
        oos_rows = np.concatenate([blocks[b] for b in range(S) if b not in combo])
        n_star = int(np.argmax(sharpe(is_rows)))                 # argmax: first index wins ties
        oos = sharpe(oos_rows)
        omega = (1 + np.sum(oos < oos[n_star])) / (N + 1)
        lams.append(math.log(omega / (1 - omega)))
    return np.array(lams), float(np.mean(np.array(lams) <= 0))


def _run_pbo(which, work, M, S):
    header = ",".join(f"s{k}" for k in range(M.shape[1])) + "\n"
    body = "".join(",".join(repr(float(v)) for v in row) + "\n" for row in M)
    (work / "m.csv").write_text(header + body, encoding="utf-8")
    out = work / f"{which}_pbo.csv"
    run_stat(which, ["pbo", "--matrix", str(work / "m.csv"), "--S", str(S), "--out", str(out)])
    lam = np.array([float(r["lambda_c"]) for r in _read_csv(out)])
    return lam, float(_read_csv(work / f"{which}_pbo_summary.csv")[0]["pbo"])


@pytest.mark.parametrize("which", TRAINERS)
@pytest.mark.parametrize("S,T,N", [(6, 64, 5), (8, 83, 7)])
def test_pbo_matches_independent_numpy_version(which, S, T, N, work):
    rng = np.random.default_rng(141 + S)
    M = rng.normal(0.001, 0.02, size=(T, N)) + rng.normal(0, 0.003, size=N)   # different drifts
    lam, pbo = _run_pbo(which, work, M, S)
    lam_ref, pbo_ref = _pbo_numpy(M, S)
    np.testing.assert_allclose(lam, lam_ref, rtol=1e-12)
    assert pbo == pytest.approx(pbo_ref, rel=1e-15)
    assert 0.0 <= pbo <= 1.0


# Hand example with ties. S = 2 blocks of 2 rows (T = 5 -> the first row is junk and is
# dropped), N = 3 strategies:
#            block 0     block 1
#     A:     [1, 3]      [0, 2]
#     B:     [1, 3]      [5, 7]
#     C:     [0, 1]      [0, 2]
# Sharpe (mean/sd, ddof=1): [1,3] -> 2/sqrt2 = 1.414  [0,2] -> 1/sqrt2 = 0.707
#                           [5,7] -> 6/sqrt2 = 4.243  [0,1] -> 0.5/0.707 = 0.707
# combo {0}: IS A = B = 1.414 (exact TIE) -> lowest index -> A. OOS: A = 0.707, B = 4.243,
#            C = 0.707 (exact tie with A, NOT strictly below) -> 0 below -> omega = 1/4
#            -> lambda = ln(1/3)
# combo {1}: IS best B (4.243). OOS: A = B = 1.414, C = 0.707 -> 1 below B -> omega = 2/4
#            -> lambda = ln(1) = 0, which COUNTS as overfit (lambda <= 0)
# PBO = 2/2 = 1.
@pytest.mark.parametrize("which", TRAINERS)
def test_pbo_hand_example_with_ties(which, work):
    M = np.array([[50.0, -50.0, 9.0],        # junk row, must be dropped
                  [1.0, 1.0, 0.0], [3.0, 3.0, 1.0],
                  [0.0, 5.0, 0.0], [2.0, 7.0, 2.0]])
    lam, pbo = _run_pbo(which, work, M, 2)
    assert lam[0] == pytest.approx(math.log(1.0 / 3.0), rel=1e-15)
    assert lam[1] == 0.0
    assert pbo == 1.0


# --------------------------------------------------------------------------------------
# 15. inner_cv: lambda choice vs an independent re-implementation (numpy closed form)
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("which", TRAINERS)
def test_inner_cv_ridge_matches_independent_selection(which, work):
    rng = np.random.default_rng(151)
    n, p = 48, 3
    X = rng.normal(size=(n, p))
    y = X @ np.array([0.6, 0.0, -0.3]) + rng.normal(size=n)
    dates = [month(i) for i in range(n)]
    ends = [month(i + 2) for i in range(n)]          # 2-month targets -> purging matters
    write_dataset(work / "data.csv", X, y, dates=dates, target_ends=ends)
    grid = [0.01, 0.1, 1.0, 10.0, 100.0]
    write_config(work / "cfg.txt", model="ridge", min_train=20, inner_cv=1, inner_folds=4,
                 lambda_grid=",".join(map(str, grid)))
    preds, _ = run_walkforward(which, work, work / "data.csv", work / "cfg.txt")

    day = [dt.date.fromisoformat(d).toordinal() for d in dates]
    tday = [dt.date.fromisoformat(d).toordinal() for d in ends]

    def ridge(Xtr, ytr, Xev, lam):
        mu, sd = Xtr.mean(0), Xtr.std(0)
        A, B = (Xtr - mu) / sd, (Xev - mu) / sd
        b = np.linalg.solve(A.T @ A / len(ytr) + lam * np.eye(p), A.T @ (ytr - ytr.mean()) / len(ytr))
        return ytr.mean() + B @ b

    checked = 0
    for i, row in enumerate(preds):
        T = [j for j in range(n) if tday[j] < day[i]]
        if len(T) < 20:
            continue
        K = 5
        sizes = [len(T) // K + (1 if c < len(T) % K else 0) for c in range(K)]
        starts = np.r_[0, np.cumsum(sizes)]
        scores = {}
        for lam in grid:
            fold = []
            for f in range(1, K):
                val = T[starts[f]:starts[f + 1]]
                tr = [j for j in T[:starts[f]] if tday[j] < day[val[0]]]
                if not tr or not val:
                    continue
                e = y[val] - ridge(X[tr], y[tr], X[val], lam)
                fold.append(np.mean(e ** 2))
            scores[lam] = np.mean(fold)
        best = min(grid, key=lambda l: (scores[l], -l))
        assert float(row["lambda_used"]) == best, (row["row_id"], scores)
        assert float(row["pred"]) == pytest.approx(ridge(X[T], y[T], X[i:i + 1], best)[0], rel=1e-9)
        checked += 1
    assert checked >= 20


# --------------------------------------------------------------------------------------
# 16. Bootstrap edge cases: block = n (no randomness left) and block = 1 (iid bootstrap)
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("which", TRAINERS)
def test_bootstrap_block_equal_to_n_reproduces_the_series(which, work):
    r = np.random.default_rng(161).normal(0.001, 0.01, 40)
    reps, summ = _bootstrap_out(which, work, r, 40, 25, 9)
    assert np.all(reps[:, 0] == reps[0, 0]) and np.all(reps[:, 1] == reps[0, 1])
    assert reps[0, 0] == pytest.approx(math.fsum(r) / 40, rel=1e-14)
    assert reps[0, 1] == pytest.approx(r.mean() / r.std(ddof=1) * math.sqrt(252), rel=1e-12)
    for row in summ:
        assert float(row["mean"]) == reps[0, 0]


@pytest.mark.parametrize("which", TRAINERS)
def test_bootstrap_block1_matches_iid_theory(which, work):
    """block = 1 is the classic iid bootstrap: the resampled means are centred on the
    sample mean with standard deviation sd_pop(r)/sqrt(n) (checked to ~10%)."""
    r = np.random.default_rng(162).normal(0.0, 0.01, 60)
    reps, _ = _bootstrap_out(which, work, r, 1, 3000, 4)
    se = r.std(ddof=0) / math.sqrt(len(r))
    assert abs(reps[:, 0].mean() - r.mean()) < 0.1 * se
    assert reps[:, 0].std() == pytest.approx(se, rel=0.1)


# --------------------------------------------------------------------------------------
# 17. Numerical-robustness DEFECTS shared by both trainers (spec-literal, but wrong math)
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("which", TRAINERS)
@pytest.mark.xfail(strict=True, reason=(
    "Robustness defect (both trainers, follows spec's literal 'sd == 0' test): a constant "
    "series whose value is not exactly representable (0.1) has a sequential mean that is "
    "off by ~1 ulp, so the two-pass sd comes out ~1e-17 instead of 0 and the bootstrap "
    "Sharpe is ~3.8e16 instead of NaN."))
def test_bootstrap_constant_series_has_undefined_sharpe(which, work):
    reps, _ = _bootstrap_out(which, work, np.full(50, 0.1), 5, 10, 1)
    assert np.all(np.isnan(reps[:, 1]))


@pytest.mark.parametrize("which", TRAINERS)
@pytest.mark.xfail(strict=True, reason=(
    "Robustness defect (both trainers): a constant 0.1 strategy column should have Sharpe "
    "-inf (sd = 0, spec section 5) and never be the in-sample winner; instead its sd is "
    "~1e-17 so its Sharpe is ~1e16, it wins EVERY in-sample selection and drags PBO to 0. "
    "An exact-zero column (0.0) is handled correctly, so the two must agree."))
def test_pbo_constant_column_is_never_selected(which, work):
    rng = np.random.default_rng(171)
    M = rng.normal(0.0, 0.02, size=(40, 3))
    lam0, pbo0 = _run_pbo(which, work, np.c_[M, np.zeros(40)], 4)
    lam1, pbo1 = _run_pbo(which, work, np.c_[M, np.full(40, 0.1)], 4)
    np.testing.assert_allclose(lam1, lam0)
    assert pbo1 == pbo0


@pytest.mark.parametrize("which", TRAINERS)
@pytest.mark.xfail(strict=True, reason=(
    "p-value defect (both trainers, spec's literal float '>=' test): with tied data "
    "(binary x and y) many permutations have EXACTLY the same |r| as observed, but their "
    "floating-point r differs from r_obs in the last bit, so a share of them are not "
    "counted and p comes out too small (anti-conservative). Libraries such as "
    "scipy.stats.permutation_test compare with a relative tolerance (~100 eps) for this."))
def test_permtest_counts_exactly_tied_permutations(which, work):
    from fractions import Fraction

    x = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], float)
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1, 0, 0], float) * 0.1 + 0.3
    reps, seed = 400, 5
    _, p, _ = _permtest(which, work, x, y, reps, seed)

    def r_squared(a, b):                                   # exact rational arithmetic
        A, B = [Fraction(v) for v in a], [Fraction(v) for v in b]
        ma, mb = sum(A) / len(A), sum(B) / len(B)
        sab = sum((u - ma) * (v - mb) for u, v in zip(A, B))
        return sab * sab / (sum((u - ma) ** 2 for u in A) * sum((v - mb) ** 2 for v in B))

    rng, count, r2_obs = _SM64(seed), 0, r_squared(x, y)
    for _ in range(reps):
        yw = y.copy()
        for i in range(len(yw) - 1, 0, -1):
            j = rng.next() % (i + 1)
            yw[i], yw[j] = yw[j], yw[i]
        count += r_squared(x, yw) >= r2_obs
    assert p == (1 + count) / (reps + 1)
