"""
test_ml_py_smoke.py -- smoke tests for src/ml/trainer_py.py (the Python REFERENCE
implementation of notes/ML_SPEC.md).

These are "smoke tests": they check the plumbing works end-to-end (CLI, CSV formats,
determinism) and spot-check each model against an INDEPENDENTLY computed expected answer
(using plain numpy/statistics formulas written here, never by importing the module's own
seq_sum/seq_dot helpers to check themselves) on tiny synthetic data. They do not try to
prove every line of notes/ML_SPEC.md -- byte-for-byte agreement with the C++ implementation
is checked separately by src/ml/compare_py_cpp.py.
"""
from __future__ import annotations

import csv
import math
from datetime import date, timedelta

import numpy as np
import pytest

import src.ml.trainer_py as trainer

# ---------------------------------------------------------------------------------------------
# small helpers shared by several tests below
# ---------------------------------------------------------------------------------------------
START_DATE = date(2020, 1, 20)   # deliberately crosses Feb 2020 (a leap year) and a month end,
                                  # so the dataset also exercises days_from_civil()'s date math.


def _iso(day_offset: int) -> str:
    return (START_DATE + timedelta(days=day_offset)).isoformat()


def _write_config(tmp_path, **overrides) -> str:
    """Writes a key=value config file; `overrides` replaces trainer_py's own defaults.
    `lambda` is a Python keyword so it can't be passed as `lambda=...` -- callers use
    `lam=...` instead, and it is renamed to the real config key here."""
    if "lam" in overrides:
        overrides["lambda"] = overrides.pop("lam")
    settings = dict(trainer._CONFIG_DEFAULTS)
    settings.update({k: str(v) for k, v in overrides.items()})
    path = tmp_path / "config.txt"
    path.write_text("\n".join(f"{k}={v}" for k, v in settings.items()), encoding="utf-8")
    return str(path)


def _write_linear_dataset(tmp_path, n=40, slope=2.0, intercept=1.0, horizon_days=2,
                           filename="data.csv", binary_label=False) -> str:
    """A single-feature dataset where y is an EXACT linear (or, if binary_label, a step)
    function of x1 -- which makes "what should the model predict?" easy to check
    independently. decision_ts advances one calendar day per row; target_end is
    `horizon_days` later, so a test row's training set is every earlier row whose target
    has already "landed" (purges the last `horizon_days` rows automatically, no separate
    embargo needed). The very last row's y is left blank, like a live/not-yet-realized row.
    """
    path = tmp_path / filename
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_id", "decision_ts", "target_end", "y", "x1"])
        for r in range(n):
            x1 = float(r)
            if binary_label:
                y = 1.0 if x1 > n / 2 else -1.0
            else:
                y = slope * x1 + intercept
            y_text = "" if r == n - 1 else repr(y)
            w.writerow([str(r), _iso(r), _iso(r + horizon_days), y_text, repr(x1)])
    return str(path)


def _read_csv_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------------------------
# 1. splitmix64 RNG
# ---------------------------------------------------------------------------------------------
def test_splitmix64_is_deterministic_and_well_formed():
    a = trainer.SplitMix64(seed=42)
    b = trainer.SplitMix64(seed=42)
    seq_a = [a.next_u64() for _ in range(20)]
    seq_b = [b.next_u64() for _ in range(20)]
    assert seq_a == seq_b                       # same seed -> same stream, every time
    assert all(0 <= v <= trainer.MASK64 for v in seq_a)

    c = trainer.SplitMix64(seed=43)
    seq_c = [c.next_u64() for _ in range(20)]
    assert seq_a != seq_c                       # a different seed gives a different stream

    rng = trainer.SplitMix64(seed=7)
    draws = [rng.below(10) for _ in range(500)]
    assert all(0 <= d < 10 for d in draws)
    assert len(set(draws)) > 1                  # not degenerately returning one value forever


# ---------------------------------------------------------------------------------------------
# 2. civil-date day numbers
# ---------------------------------------------------------------------------------------------
def test_days_from_civil_matches_python_datetime_ordinal():
    # Any correct Gregorian day-count function differs from datetime.toordinal() by only a
    # constant offset -- so comparing DIFFERENCES is a fully independent correctness check,
    # including across the Feb 2020 leap day and a year boundary.
    d0 = date(2019, 12, 1)
    offset = trainer.days_from_civil(2019, 12, 1) - d0.toordinal()
    for probe in [date(2019, 12, 31), date(2020, 1, 1), date(2020, 2, 28),
                  date(2020, 2, 29), date(2020, 3, 1), date(2021, 1, 1)]:
        got = trainer.days_from_civil(probe.year, probe.month, probe.day)
        assert got - offset == probe.toordinal()


# ---------------------------------------------------------------------------------------------
# 3. sequential math helpers + Cholesky
# ---------------------------------------------------------------------------------------------
def test_seq_helpers_basic_values():
    assert trainer.seq_sum([1.0, 2.0, 3.5]) == pytest.approx(6.5)
    assert trainer.seq_dot([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]) == pytest.approx(32.0)
    assert trainer.seq_mean([2.0, 4.0, 6.0]) == pytest.approx(4.0)
    assert trainer.seq_var([2.0, 4.0, 6.0], ddof=0) == pytest.approx(8.0 / 3.0)
    assert trainer.seq_var([2.0, 4.0, 6.0], ddof=1) == pytest.approx(4.0)
    assert trainer.soft_threshold(5.0, 2.0) == pytest.approx(3.0)
    assert trainer.soft_threshold(-5.0, 2.0) == pytest.approx(-3.0)
    assert trainer.soft_threshold(1.0, 2.0) == 0.0


def test_cholesky_solve_matches_numpy_on_a_known_system():
    A = np.array([[4.0, 1.0], [1.0, 3.0]])   # symmetric positive-definite
    rhs = np.array([1.0, 2.0])
    got = trainer.cholesky_solve(A, rhs)
    expected = np.linalg.solve(A, rhs)        # independent solver, used only in the test
    assert got == pytest.approx(expected, abs=1e-12)


def test_cholesky_solve_fails_on_a_singular_system():
    # A dropped feature's column is all zeros; with lambda=0 the matching diagonal entry
    # of the ridge system is exactly 0 -- below the 1e-14 pivot threshold -> None.
    A = np.array([[1.0, 0.0], [0.0, 0.0]])
    assert trainer.cholesky_solve(A, np.array([1.0, 0.0])) is None


# ---------------------------------------------------------------------------------------------
# 4. load_dataset / load_config
# ---------------------------------------------------------------------------------------------
def test_load_dataset_and_config_roundtrip(tmp_path):
    data_path = _write_linear_dataset(tmp_path, n=10)
    ds = trainer.load_dataset(data_path)
    assert ds.feature_names == ["x1"]
    assert len(ds.row_ids) == 10
    assert math.isnan(ds.y[-1])                 # last row's target left blank on purpose
    assert ds.X.shape == (10, 1)
    assert ds.day_decision[1] - ds.day_decision[0] == 1   # one calendar day apart

    cfg_path = _write_config(tmp_path, model="enet", lambda_grid="0.1,1,10", min_train=7)
    cfg = trainer.load_config(cfg_path)
    assert cfg.model == "enet"
    assert cfg.lambda_grid == [0.1, 1.0, 10.0]
    assert cfg.min_train == 7
    assert cfg.n_threads == 0                   # untouched default


# ---------------------------------------------------------------------------------------------
# 5. ridge / enet -- checked against an independent closed-form computation
# ---------------------------------------------------------------------------------------------
def test_ridge_walkforward_matches_independent_closed_form(tmp_path):
    n, slope, intercept, horizon = 40, 2.0, 1.0, 2
    data_path = _write_linear_dataset(tmp_path, n=n, slope=slope, intercept=intercept, horizon_days=horizon)
    cfg_path = _write_config(tmp_path, model="ridge", lam="1e-9", min_train=10, embargo_days=0, n_threads=1)

    ds = trainer.load_dataset(data_path)
    cfg = trainer.load_config(cfg_path)
    results = trainer.walkforward(ds, cfg)
    assert len(results) == n

    # Rows with fewer than min_train eligible training rows must say so, and report no fit.
    early = results[5]
    assert early.status == "too_few"
    assert math.isnan(early.pred)
    assert early.coefs == [pytest.approx(float("nan"), nan_ok=True)]

    # Pick a row with plenty of training data and hand-verify it against plain numpy.
    i = 25
    row = results[i]
    assert row.status == "ok"
    train_n = i - horizon  # by construction: rows 0..i-horizon-1 are eligible (see docstring)
    assert row.n_train == train_n

    x_train = np.arange(train_n, dtype=np.float64)
    y_train = slope * x_train + intercept
    mean_x, sd_x = x_train.mean(), x_train.std(ddof=0)   # numpy used only on the TEST side
    xprime_test = (float(i) - mean_x) / sd_x
    expected_pred = slope * float(i) + intercept         # true y at the test row (noise-free data)

    assert row.pred == pytest.approx(expected_pred, rel=1e-6)
    assert row.b0 == pytest.approx(y_train.mean(), rel=1e-9)
    assert row.coefs[0] == pytest.approx(slope * sd_x, rel=1e-5)   # standardized-scale slope
    assert row.n_features_used == 1

    # Last row has a blank y but is still a normal test row (walk-forward never needs the
    # CURRENT row's own y, only earlier ones) -- it should get an "ok" prediction too.
    assert results[-1].status == "ok"


def test_enet_walkforward_recovers_similar_slope_as_ridge(tmp_path):
    n, slope, horizon = 30, 3.0, 1
    data_path = _write_linear_dataset(tmp_path, n=n, slope=slope, intercept=0.5, horizon_days=horizon)
    cfg_path = _write_config(tmp_path, model="enet", lam="1e-6", alpha="0.0", min_train=8,
                              max_iter=2000, tol="1e-12", n_threads=1)
    ds = trainer.load_dataset(data_path)
    cfg = trainer.load_config(cfg_path)
    results = trainer.walkforward(ds, cfg)

    row = results[20]
    assert row.status == "ok"
    x_train = np.arange(row.n_train, dtype=np.float64)
    sd_x = x_train.std(ddof=0)
    assert row.coefs[0] == pytest.approx(slope * sd_x, rel=1e-3)
    assert row.pred == pytest.approx(slope * 20.0 + 0.5, rel=1e-3)


def test_enet_large_lambda_shrinks_coefficients_toward_zero(tmp_path):
    data_path = _write_linear_dataset(tmp_path, n=30, slope=5.0, intercept=0.0, horizon_days=1)
    cfg_path = _write_config(tmp_path, model="enet", lam="1e6", alpha="0.5", min_train=8, n_threads=1)
    ds = trainer.load_dataset(data_path)
    cfg = trainer.load_config(cfg_path)
    row = trainer.walkforward(ds, cfg)[20]
    assert row.status == "ok"
    assert row.coefs[0] == pytest.approx(0.0, abs=1e-9)     # huge penalty -> coefficient crushed to 0
    assert row.pred == pytest.approx(row.b0, abs=1e-9)       # prediction collapses to the mean


# ---------------------------------------------------------------------------------------------
# 6. logit
# ---------------------------------------------------------------------------------------------
def test_logit_walkforward_separates_classes_and_pred_matches_prob(tmp_path):
    n = 30
    data_path = _write_linear_dataset(tmp_path, n=n, horizon_days=1, binary_label=True)
    cfg_path = _write_config(tmp_path, model="logit", lam="0.01", min_train=10, n_threads=1)
    ds = trainer.load_dataset(data_path)
    cfg = trainer.load_config(cfg_path)
    results = trainer.walkforward(ds, cfg)

    row = results[25]      # x1=25, which is in the "y>0" half of the data (n/2 == 15)
    assert row.status == "ok"
    assert 0.0 <= row.prob <= 1.0
    assert row.pred == pytest.approx(row.prob - 0.5, abs=1e-12)
    assert row.prob > 0.5          # a clearly positive-class test point should score > 0.5
    assert row.n_features_used == 1
    assert len(row.coefs) == 1 and not math.isnan(row.coefs[0])


def test_logit_fit_never_fails_on_well_behaved_data():
    rng = np.random.default_rng(0)
    Xp = rng.normal(size=(40, 2))
    y = np.where(Xp[:, 0] + 0.5 * Xp[:, 1] > 0, 1.0, -1.0)
    fit = trainer.fit_logit(Xp, y, lam=0.1, max_iter=100, tol=1e-10)
    assert fit is not None
    b0, b = fit
    assert np.isfinite(b0) and np.all(np.isfinite(b))


# ---------------------------------------------------------------------------------------------
# 7. gbm -- check the tree-growing primitive directly on a hand-built tiny case
# ---------------------------------------------------------------------------------------------
def test_gbm_tree_splits_on_the_obvious_threshold():
    # 4 rows, 1 feature; residual is clearly higher for x>=2 -- the only sensible split is
    # between row index 1 (x=1) and row index 2 (x=2).
    Xp = np.array([[0.0], [1.0], [2.0], [3.0]])
    r = [0.0, 0.0, 10.0, 10.0]
    tree = trainer._grow_gbm_tree([0, 1, 2, 3], depth=0, Xp=Xp, r=r,
                                   max_depth=1, min_leaf=1, active_features=[0], lr=1.0)
    assert tree.is_leaf is False
    assert tree.feature == 0
    assert tree.threshold == pytest.approx(1.5)   # halfway between x=1 and x=2
    assert tree.left.is_leaf and tree.right.is_leaf
    assert tree.left.value == pytest.approx(0.0)   # lr=1 * mean(r) of the left leaf {0,0}
    assert tree.right.value == pytest.approx(10.0)


def test_gbm_walkforward_runs_and_predicts_finite_values(tmp_path):
    data_path = _write_linear_dataset(tmp_path, n=25, slope=1.0, horizon_days=1)
    cfg_path = _write_config(tmp_path, model="gbm", min_train=8, gbm_n_trees="10",
                              gbm_max_depth="2", gbm_min_leaf="2", n_threads=1)
    ds = trainer.load_dataset(data_path)
    cfg = trainer.load_config(cfg_path)
    results = trainer.walkforward(ds, cfg)
    ok_rows = [r for r in results if r.status == "ok"]
    assert len(ok_rows) > 0
    assert all(math.isfinite(r.pred) for r in ok_rows)
    assert all(math.isnan(r.b0) and all(math.isnan(c) for c in r.coefs) for r in ok_rows)  # no linear coefs for gbm


# ---------------------------------------------------------------------------------------------
# 8. inner_cv
# ---------------------------------------------------------------------------------------------
def test_inner_cv_picks_a_lambda_from_the_grid(tmp_path):
    data_path = _write_linear_dataset(tmp_path, n=30, slope=2.0, horizon_days=1)
    cfg_path = _write_config(tmp_path, model="ridge", inner_cv=1, inner_folds=2,
                              lambda_grid="0.01,1,100", min_train=12, n_threads=1)
    ds = trainer.load_dataset(data_path)
    cfg = trainer.load_config(cfg_path)
    results = trainer.walkforward(ds, cfg)
    ok_rows = [r for r in results if r.status == "ok"]
    assert len(ok_rows) > 0
    for row in ok_rows:
        assert row.lambda_used in cfg.lambda_grid


# ---------------------------------------------------------------------------------------------
# 9. parallelism must not change the answer (spec section 0)
# ---------------------------------------------------------------------------------------------
def test_results_identical_regardless_of_thread_count(tmp_path):
    data_path = _write_linear_dataset(tmp_path, n=25, slope=1.5, horizon_days=1)
    ds = trainer.load_dataset(data_path)
    cfg1 = trainer.load_config(_write_config(tmp_path, model="ridge", min_train=8, n_threads=1))
    cfg2 = trainer.load_config(_write_config(tmp_path, model="ridge", min_train=8, n_threads=2))

    results_1 = trainer.walkforward(ds, cfg1)
    results_2 = trainer.walkforward(ds, cfg2)
    assert len(results_1) == len(results_2)
    for a, b in zip(results_1, results_2):
        assert a.status == b.status
        assert a.row_id == b.row_id
        if a.status == "ok":
            assert a.pred == pytest.approx(b.pred, abs=0) or (math.isnan(a.pred) and math.isnan(b.pred))
            assert a.coefs == pytest.approx(b.coefs, abs=0, nan_ok=True)


# ---------------------------------------------------------------------------------------------
# 10. CLI: walkforward end to end, checking CSV shape and repr-style numbers
# ---------------------------------------------------------------------------------------------
def test_cli_walkforward_writes_expected_csv_shapes(tmp_path):
    data_path = _write_linear_dataset(tmp_path, n=20, horizon_days=1)
    cfg_path = _write_config(tmp_path, model="ridge", lam="0.5", min_train=6, n_threads=1)
    preds_path = tmp_path / "preds.csv"
    coefs_path = tmp_path / "coefs.csv"

    trainer.main(["walkforward", "--data", data_path, "--config", cfg_path,
                  "--out", str(preds_path), "--coefs", str(coefs_path)])

    preds_rows = _read_csv_rows(preds_path)
    assert len(preds_rows) == 20
    assert list(preds_rows[0].keys()) == ["row_id", "decision_ts", "n_train", "pred", "prob",
                                           "lambda_used", "n_features_used", "status"]
    for row in preds_rows:
        assert row["status"] in ("ok", "too_few", "fail")
        float(row["pred"])          # every cell must round-trip through float(), even "nan"
        float(row["prob"])

    coefs_rows = _read_csv_rows(coefs_path)
    assert len(coefs_rows) == 20
    assert list(coefs_rows[0].keys()) == ["row_id", "b0", "x1"]
    for row in coefs_rows:
        float(row["b0"])
        float(row["x1"])


# ---------------------------------------------------------------------------------------------
# 11. bootstrap / pbo / permtest
# ---------------------------------------------------------------------------------------------
def test_bootstrap_constant_series_gives_nan_sharpe_every_rep():
    # 0.5 is exactly representable in binary floating point, so repeated sequential sums of
    # it stay bit-exact -- which keeps the two-pass variance exactly 0.0 (not just "close to
    # 0"). A value like 0.01 is NOT exact in binary, so summing twelve copies of it and
    # dividing back down can miss the original bit pattern by ~1e-18, making the variance a
    # tiny but nonzero number instead of literally 0 -- that's a real (and, since both
    # implementations do the same arithmetic in the same order, SHARED) property of the
    # spec's literal two-pass-sequential-sum algorithm, not a bug, so this test picks an
    # input value where the distinction doesn't arise.
    r = np.full(12, 0.5)
    means, sharpes = trainer.run_bootstrap(r, block=4, reps=15, seed=1)
    assert means == pytest.approx(np.full(15, 0.5))
    assert np.all(np.isnan(sharpes))     # sd is exactly 0 for a constant series


def test_cli_bootstrap_outputs_reps_and_summary(tmp_path):
    rng = np.random.default_rng(3)
    series = rng.normal(0.001, 0.01, 30)
    series_path = tmp_path / "series.csv"
    with open(series_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["r"])
        for v in series:
            w.writerow([repr(float(v))])

    out_path = tmp_path / "boot.csv"
    trainer.main(["bootstrap", "--series", str(series_path), "--block", "5", "--reps", "25",
                  "--seed", "99", "--out", str(out_path)])

    reps = _read_csv_rows(out_path)
    assert len(reps) == 25
    for row in reps:
        float(row["mean"])
        float(row["sharpe"])

    summary = _read_csv_rows(tmp_path / "boot_summary.csv")
    assert len(summary) == len(trainer._QUANTILE_LEVELS)
    assert list(summary[0].keys()) == ["quantile", "mean", "sharpe"]

    # same seed -> byte-identical results (determinism, spec section 0)
    out_path2 = tmp_path / "boot2.csv"
    trainer.main(["bootstrap", "--series", str(series_path), "--block", "5", "--reps", "25",
                  "--seed", "99", "--out", str(out_path2)])
    assert out_path.read_text() == out_path2.read_text()


def test_pbo_runs_and_returns_a_valid_probability(tmp_path):
    rng = np.random.default_rng(5)
    T, N, S = 16, 3, 4
    matrix = rng.normal(0.0005, 0.01, size=(T, N))
    matrix[:, 0] += 0.004     # strategy 0 is clearly the best on average

    matrix_path = tmp_path / "matrix.csv"
    with open(matrix_path, "w", newline="") as f:
        w = csv.writer(f)
        for row in matrix:
            w.writerow([repr(float(v)) for v in row])

    out_path = tmp_path / "pbo.csv"
    trainer.main(["pbo", "--matrix", str(matrix_path), "--S", str(S), "--out", str(out_path)])

    combo_rows = _read_csv_rows(out_path)
    assert len(combo_rows) == math.comb(S, S // 2)
    for row in combo_rows:
        float(row["lambda_c"])   # may be +/-inf as plain text, but must still parse

    summary = _read_csv_rows(tmp_path / "pbo_summary.csv")
    pbo_value = float(summary[0]["pbo"])
    assert 0.0 <= pbo_value <= 1.0


def test_permtest_perfect_correlation_gives_small_p_value(tmp_path):
    x = np.arange(1, 21, dtype=np.float64)
    y = 2.0 * x + 5.0
    x_path, y_path = tmp_path / "x.csv", tmp_path / "y.csv"
    x_path.write_text("\n".join(repr(float(v)) for v in x), encoding="utf-8")
    y_path.write_text("\n".join(repr(float(v)) for v in y), encoding="utf-8")

    out_path = tmp_path / "perm.csv"
    reps = 40
    trainer.main(["permtest", "--x", str(x_path), "--y", str(y_path), "--reps", str(reps),
                  "--seed", "11", "--out", str(out_path)])

    rep_rows = _read_csv_rows(out_path)
    assert len(rep_rows) == reps

    summary = _read_csv_rows(tmp_path / "perm_summary.csv")
    r_obs = float(summary[0]["r_obs"])
    p_value = float(summary[0]["p_value"])
    assert r_obs == pytest.approx(1.0, abs=1e-9)
    assert p_value <= 2.0 / (reps + 1)   # near-perfect correlation should almost never be beaten


def test_permtest_ignores_pairwise_nan_rows():
    x = np.array([1.0, 2.0, float("nan"), 4.0, 5.0])
    y = np.array([2.0, 4.0, 6.0, float("nan"), 10.0])
    r_obs, r_perms, p_value = trainer.run_permtest(x, y, reps=10, seed=1)
    # only rows 0, 1, 4 have both x and y present -> perfectly correlated (y = 2x) among those
    assert r_obs == pytest.approx(1.0, abs=1e-9)
    assert len(r_perms) == 10
    assert 0.0 <= p_value <= 1.0
