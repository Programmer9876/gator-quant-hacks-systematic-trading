"""
tests/test_conf_c1.py -- unit + smoke tests for src/conf_c1_nowcast.py (CONFIDENCE PACK item C1).

Unit tests build small synthetic monthly panels by hand (no dependency on the real data files)
so the no-look-ahead guard, the min-training-history rule, the COVID-exclusion rules, the placebo
machinery and the calibrated statistics can be checked exactly. A few integration tests at the
bottom run the real pipeline end to end (into a temporary folder, never touching results/).

Sections
  1. the pre-registered nowcast (original tests, unchanged)
  2. the shared plan / no-look-ahead / benchmark definitions
  3. the placebo engine (fast batched OLS vs a slow explicit loop)
  4. the calibrated statistics (R^2 gain, nested Clark-West, rank p-values, Newey-West)
  5. calibration properties: the retired bar flags pure noise, the placebo verdict does not
  6. end to end: outputs, report claims, run log
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats

import src.conf_c1_nowcast as c1
from src.conf_c1_nowcast import (
    MIN_TRAIN_MONTHS,
    SPEC_DEFS,
    build_plan,
    calibrated_metrics,
    clark_west,
    clark_west_hac,
    compute_metrics,
    draw_stats,
    lag1_autocorr,
    load_panel,
    placebo_forecasts,
    r2_oos,
    rank_pvalue,
    run_spec,
    segment_stats,
    shift_perms,
    shuffle_perms,
    signal_col,
    spec_forecasts,
    surprise_hac,
    used_rows,
    verdict_label,
)


# --------------------------------------------------------------------------------------- helpers
def _make_panel(n=40, seed=0, true_coef=2.0, start="2010-01-01"):
    """
    A synthetic, clean monthly panel: mytarget = true_coef * mysignal + noise, plus a real
    aviation-style TFMSC column (longrange_excess_natl) for the timing tests, plus two extra
    independent noise signals (s2, s3) for the multi-signal tests. decision_ts/
    ngcb_public use the same offsets (20 / 27 days after month end) as the real pipeline
    (src/step7_features.py), so the real no-look-ahead ordering (ngcb_public(s) < decision_ts(t)
    for every s < t) holds here too -- checked once below in test_synthetic_panel_timing_sane.
    """
    rng = np.random.default_rng(seed)
    month_starts = pd.date_range(start, periods=n, freq="MS")
    months = [d.strftime("%Y-%m") for d in month_starts]
    month_ends = month_starts + pd.offsets.MonthEnd(0)

    signal = rng.normal(0, 1, n)
    panel = pd.DataFrame({
        "decision_ts": month_ends + pd.Timedelta(days=20),
        "ngcb_public": month_ends + pd.Timedelta(days=27),
        "dev_sample": True,
        "covid_flag": 0,
        "covid_base_flag": 0,
        "mysignal": signal,
        "mytarget": true_coef * signal + rng.normal(0, 0.5, n),
        "longrange_excess_natl": signal * 3.0,
    }, index=months)
    panel["longrange_excess_natl_prev"] = panel["longrange_excess_natl"].shift(1)
    panel["s2"] = rng.normal(0, 1, n)   # drawn last so every earlier column is unchanged
    panel["s3"] = rng.normal(0, 1, n)
    return panel


def _noise_panel(n, rng, rho_y=0.0, rho_x=0.0):
    """Target and signal are INDEPENDENT AR(1) noise (the null hypothesis is true by construction)."""
    panel = _make_panel(n=n, seed=int(rng.integers(1_000_000)))
    x, y = np.zeros(n), np.zeros(n)
    ex, ey = rng.normal(0, 1, n), rng.normal(0, 1, n)
    for t in range(n):
        x[t] = (rho_x * x[t - 1] if t else 0.0) + ex[t]
        y[t] = (rho_y * y[t - 1] if t else 0.0) + ey[t]
    panel["mysignal"], panel["mytarget"] = x, y
    return panel


def test_synthetic_panel_timing_sane():
    """Sanity check on the helper itself: every earlier month's NGCB release is before every
    later month's decision time, matching the real pipeline's own timing (verified against
    data/model_data.csv + data/ml/features_monthly.csv: true for all 128 real rows)."""
    panel = _make_panel(n=10)
    for i in range(1, len(panel)):
        assert panel["ngcb_public"].iloc[i - 1] < panel["decision_ts"].iloc[i]


# =========================================================================================
# 1. THE PRE-REGISTERED NOWCAST (original tests)
# =========================================================================================
# --------------------------------------------------------------------------------------- signal_col
def test_signal_col_timing():
    assert signal_col("excess_natl", "live") == "excess_natl"
    assert signal_col("excess_natl", "cons") == "excess_natl"  # OPSNET-only signal: timing-invariant
    assert signal_col("longrange_excess_natl", "live") == "longrange_excess_natl"
    assert signal_col("longrange_excess_natl", "cons") == "longrange_excess_natl_prev"
    assert signal_col("lr_share_chg", "cons") == "lr_share_chg_prev"


def test_spec_defs_match_pre_registered_pairings():
    """notes/ANALYSIS_PLAN.md C1: natural pairings + all3 for every target; strip has no single-
    signal pairing. A change here would silently change what the confidence-pack checks."""
    pairs = {(t, s) for t, s, _ in SPEC_DEFS}
    assert ("bacc_handle_yoy", "longrange_excess_natl") in pairs
    assert ("bacc_handle_yoy", "lr_share_chg") in pairs
    assert ("slot_handle_yoy", "excess_natl") in pairs
    assert all(spec == "all3" for (t, spec, _) in SPEC_DEFS if t == "strip_total_win_yoy")
    assert MIN_TRAIN_MONTHS == 24


# --------------------------------------------------------------------------------------- run_spec
def test_run_spec_enforces_min_train_months():
    panel = _make_panel(n=30, seed=1)
    df = run_spec(panel, "mytarget", ["mysignal"], "live", None)
    assert len(df) > 0
    first_pos = list(panel.index).index(df["month"].iloc[0])
    assert first_pos == MIN_TRAIN_MONTHS  # exactly MIN_TRAIN_MONTHS prior rows is the boundary
    assert panel.index[MIN_TRAIN_MONTHS - 1] not in set(df["month"])  # one short -> excluded


def test_run_spec_excludes_late_release_from_training_no_lookahead():
    """The core no-look-ahead guard: a training month whose own NGCB release lands AFTER the
    evaluated month's decision time must be dropped, however extreme its target value -- not just
    "most" of the time, exactly like dropping that month from the panel entirely."""
    panel = _make_panel(n=40, seed=2)
    t = panel.index[30]
    s = panel.index[29]

    corrupted = panel.copy()
    corrupted.loc[s, "ngcb_public"] = corrupted.loc[t, "decision_ts"] + pd.Timedelta(days=5)
    corrupted.loc[s, "mytarget"] = 1_000_000.0  # would wreck the OLS fit if it leaked in
    row_corrupted = run_spec(corrupted, "mytarget", ["mysignal"], "live", None)
    row_corrupted = row_corrupted[row_corrupted["month"] == t].iloc[0]

    excluded = panel.drop(index=s)  # same effective training set IF the guard works
    row_excluded = run_spec(excluded, "mytarget", ["mysignal"], "live", None)
    row_excluded = row_excluded[row_excluded["month"] == t].iloc[0]

    assert row_corrupted["n_train"] == row_excluded["n_train"]
    assert row_corrupted["forecast"] == pytest.approx(row_excluded["forecast"], abs=1e-9)


def test_run_spec_excludes_covid_months_from_eval_and_training():
    panel = _make_panel(n=40, seed=3)
    covid_month = panel.index[35]
    panel.loc[covid_month, "covid_flag"] = 1

    df = run_spec(panel, "mytarget", ["mysignal"], "live", None)
    assert covid_month not in set(df["month"])

    later = panel.index[36]
    row = df[df["month"] == later].iloc[0]
    assert row["n_train"] == 35  # 36 prior rows minus the dropped covid month


def test_run_spec_skip_covid_base_variant_drops_extra_months():
    panel = _make_panel(n=40, seed=4)
    cb_month = panel.index[35]
    panel.loc[cb_month, "covid_base_flag"] = 1

    primary = run_spec(panel, "mytarget", ["mysignal"], "live", None)
    skip_base = run_spec(panel, "mytarget", ["mysignal"], "live", "covid_base_flag")

    assert cb_month in set(primary["month"])       # primary rule only excludes covid_flag
    assert cb_month not in set(skip_base["month"])  # D21 variant also excludes covid_base_flag


def test_run_spec_dev_sample_gate():
    """A month outside the dev sample (D20) is never evaluated, however good its data."""
    panel = _make_panel(n=30, seed=5)
    holdout_month = panel.index[-1]
    panel.loc[holdout_month, "dev_sample"] = False
    df = run_spec(panel, "mytarget", ["mysignal"], "live", None)
    assert holdout_month not in set(df["month"])


# --------------------------------------------------------------------------------------- clark_west
def test_clark_west_degenerate_cases_return_nan_not_crash():
    stat, p = clark_west(np.array([1.0]), np.array([1.0]), np.array([1.0]))
    assert math.isnan(stat) and math.isnan(p)

    a = np.array([5.0, 5.0, 5.0, 5.0])  # zero-variance f_t: model, benchmark, actual all equal
    stat, p = clark_west(a, a, a)
    assert math.isnan(stat) and math.isnan(p)


# --------------------------------------------------------------------------------------- compute_metrics
def test_compute_metrics_perfect_forecast_beats_noisy_benchmark():
    rng = np.random.default_rng(6)
    n = 30
    benchmark = rng.normal(10, 2, n)
    actual = benchmark + rng.normal(0, 3, n)
    df = pd.DataFrame({"actual": actual, "forecast": actual.copy(), "benchmark": benchmark})
    m = compute_metrics(df)
    assert m["n"] == n
    assert m["r2_os"] == pytest.approx(1.0)
    assert m["cw_pvalue"] < 0.05


def test_compute_metrics_forecast_equals_benchmark_gives_zero_r2os():
    rng = np.random.default_rng(7)
    benchmark = rng.normal(0, 1, 20)
    actual = benchmark + rng.normal(0, 1, 20)
    df = pd.DataFrame({"actual": actual, "forecast": benchmark.copy(), "benchmark": benchmark})
    m = compute_metrics(df)
    assert m["r2_os"] == pytest.approx(0.0, abs=1e-9)


def test_compute_metrics_hit_rate_and_surprise_regression():
    benchmark = np.full(6, 10.0)
    edge = np.array([1.0, -1.0, 2.0, -2.0, 0.5, -0.5])        # forecast - benchmark
    noise = np.array([0.1, -0.1, 0.05, -0.05, 0.02, -0.02])
    surprise = 2.0 * edge + noise                              # actual - benchmark
    df = pd.DataFrame({"actual": benchmark + surprise, "forecast": benchmark + edge, "benchmark": benchmark})
    m = compute_metrics(df)
    assert m["hit_rate"] == pytest.approx(1.0)
    assert m["surprise_beta"] == pytest.approx(2.0, abs=0.05)
    assert m["surprise_pvalue"] < 0.01


def test_compute_metrics_empty_df_returns_nan_not_crash():
    df = pd.DataFrame(columns=["actual", "forecast", "benchmark"])
    m = compute_metrics(df)
    assert m["n"] == 0
    assert all(pd.isna(m[k]) for k in ("r2_os", "cw_pvalue", "hit_rate", "surprise_beta"))


# --------------------------------------------------------------------------------------- integration
def test_integration_real_data_smoke():
    """Runs one real spec end to end against the project's actual data files: no crash, sane
    shape, and -- most importantly -- the D20 holdout boundary (2025+) is never touched here."""
    panel = load_panel()
    df = run_spec(panel, "slot_handle_yoy", ["excess_natl"], "live", None)
    assert len(df) >= 20
    assert df[["forecast", "actual", "benchmark"]].notna().all().all()
    assert (df["n_train"].diff().dropna() >= 0).all()  # expanding window never shrinks
    assert all(m < "2025-01" for m in df["month"])      # dev only (D20) -- holdout stays untouched


# =========================================================================================
# 2. THE SHARED PLAN, THE NO-SIGNAL FORECAST AND THE BENCHMARK WINDOW
# =========================================================================================
def test_build_plan_real_data_respects_release_dates_and_filters():
    """The plan is the single source of 'who is evaluated and what each fit may see'. On the real
    panel, for the stricter D21 rule: every training row is earlier, already released (NGCB) before
    the evaluated month's decision time, non-COVID, non-covid_base and complete; the evaluated
    month itself is dev, non-COVID, and forecast BEFORE its own release."""
    panel = load_panel()
    y = panel["slot_handle_yoy"].to_numpy(float)
    X = panel[["excess_natl"]].to_numpy(float)
    plan = build_plan(panel, y, X, "covid_base_flag")
    dec = panel["decision_ts"].to_numpy("datetime64[ns]")
    rel = panel["ngcb_public"].to_numpy("datetime64[ns]")
    covid = panel["covid_flag"].to_numpy()
    base = panel["covid_base_flag"].to_numpy()
    assert len(plan) > 30
    for i, tr in plan:
        assert dec[i] < rel[i]
        assert bool(panel["dev_sample"].iloc[i]) and covid[i] != 1 and base[i] != 1
        assert len(tr) >= MIN_TRAIN_MONTHS and (tr < i).all()
        assert (rel[tr] < dec[i]).all()
        assert (covid[tr] == 0).all() and (base[tr] == 0).all()
        assert not np.isnan(y[tr]).any() and not np.isnan(X[tr]).any()


def test_forecast_null_and_benchmark_definitions():
    """forecast_null is the plain mean of the SAME training rows (an intercept-only OLS); the
    benchmark is the mean of the last 12 of them; bench_start labels the oldest of those 12."""
    panel = _make_panel(n=45, seed=11)
    df, plan, y, X = spec_forecasts(panel, "mytarget", ["mysignal"], "live", None)
    assert len(df) == len(plan) > 10
    for k, (i, tr) in enumerate(plan):
        assert df["forecast_null"].iloc[k] == pytest.approx(y[tr].mean(), abs=1e-12)
        assert df["benchmark"].iloc[k] == pytest.approx(y[tr][-12:].mean(), abs=1e-12)
        assert df["bench_start"].iloc[k] == panel.index[tr[-12]]
        assert df["actual"].iloc[k] == pytest.approx(y[i], abs=1e-12)


def test_benchmark_window_is_last_12_non_covid_rows_and_reaches_back_across_the_gap():
    """With a COVID gap in the middle, 'trailing 12' means the last 12 NON-COVID training rows, so
    right after the gap the window reaches back before it (the report states this)."""
    panel = _make_panel(n=60, seed=12)
    panel.loc[panel.index[30:38], "covid_flag"] = 1
    df, plan, y, X = spec_forecasts(panel, "mytarget", ["mysignal"], "live", None)
    month = panel.index[40]
    row = df[df["month"] == month].iloc[0]
    train_rows = [r for r in range(40) if r not in range(30, 38)]
    window = train_rows[-12:]                      # rows 20..29 plus 38, 39
    assert window[0] == 20 and window[-1] == 39
    assert row["bench_start"] == panel.index[20]
    assert row["benchmark"] == pytest.approx(y[window].mean(), abs=1e-12)
    assert row["n_train"] == len(train_rows)


# =========================================================================================
# 3. THE PLACEBO ENGINE
# =========================================================================================
@pytest.mark.parametrize("signals", [["mysignal"], ["mysignal", "s2", "s3"]])
def test_placebo_engine_identity_permutation_reproduces_real_forecasts(signals):
    panel = _make_panel(n=45, seed=21)
    df, plan, y, X = spec_forecasts(panel, "mytarget", signals, "live", None)
    m = len(used_rows(plan))
    F = placebo_forecasts(y, X, plan, np.arange(m)[None, :])
    np.testing.assert_allclose(F[0], df["forecast"].to_numpy(), rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("signals", [["mysignal"], ["mysignal", "s2", "s3"]])
def test_placebo_engine_matches_a_slow_explicit_loop(signals):
    """The batched normal-equation engine must give the same forecast as 'permute the signal rows,
    then run an ordinary least-squares fit month by month' for arbitrary permutations."""
    panel = _make_panel(n=45, seed=22)
    df, plan, y, X = spec_forecasts(panel, "mytarget", signals, "live", None)
    used = used_rows(plan)
    perms = shuffle_perms(len(used), 5, np.random.default_rng(3))
    F = placebo_forecasts(y, X, plan, perms)
    assert F.shape == (5, len(plan))
    for b in range(5):
        Xp = X.copy()
        Xp[used] = X[used][perms[b]]                     # draw b: used row k gets used row perms[b,k]'s signals
        for e, (i, tr) in enumerate(plan):
            A = np.column_stack([np.ones(len(tr)), Xp[tr]])
            beta, *_ = np.linalg.lstsq(A, y[tr], rcond=None)
            assert F[b, e] == pytest.approx(beta[0] + Xp[i] @ beta[1:], abs=1e-7)


def test_placebo_engine_never_uses_the_future_target():
    """The placebo forecast for month t is built from training rows only: wrecking the targets of
    month t and every later month leaves it bit-for-bit unchanged."""
    panel = _make_panel(n=50, seed=23)
    df, plan, y, X = spec_forecasts(panel, "mytarget", ["mysignal"], "live", None)
    perms = shuffle_perms(len(used_rows(plan)), 4, np.random.default_rng(5))
    e = 10
    i = plan[e][0]
    y_bad = y.copy()
    y_bad[i:] = 1e6
    F_good = placebo_forecasts(y, X, plan, perms)
    F_bad = placebo_forecasts(y_bad, X, plan, perms)
    np.testing.assert_array_equal(F_good[:, :e + 1], F_bad[:, :e + 1])


def test_shift_perms_are_rotations_respecting_the_minimum_shift():
    m, lo = 30, 6
    P = shift_perms(m, lo)
    assert P.shape == (m - 2 * lo + 1, m)                  # shifts lo .. m-lo inclusive
    for s, row in zip(range(lo, m - lo + 1), P):
        np.testing.assert_array_equal(row, (np.arange(m) + s) % m)
        assert not np.array_equal(row, np.arange(m))        # never the identity
    assert shift_perms(10, 6).shape[0] == 0                 # too short a history: no valid shift


def test_shuffle_perms_are_permutations_and_seeded():
    a = shuffle_perms(20, 50, np.random.default_rng(1))
    b = shuffle_perms(20, 50, np.random.default_rng(1))
    c = shuffle_perms(20, 50, np.random.default_rng(2))
    assert a.shape == (50, 20)
    assert (np.sort(a, axis=1) == np.arange(20)).all()      # every row is a permutation of 0..19
    np.testing.assert_array_equal(a, b)                     # same seed -> same draws
    assert not np.array_equal(a, c)
    assert len({tuple(r) for r in a}) > 45                  # the rows differ from each other


def test_used_rows_is_the_union_of_evaluated_and_training_rows():
    plan = [(5, np.array([0, 1, 2])), (6, np.array([0, 1, 2, 5]))]
    np.testing.assert_array_equal(used_rows(plan), [0, 1, 2, 5, 6])


# =========================================================================================
# 4. THE CALIBRATED STATISTICS
# =========================================================================================
def test_draw_stats_agrees_with_the_scalar_metrics():
    """draw_stats scores many draws at once; for a single real forecast it must reproduce the
    pre-registered scalar metrics (and the gain vs the no-signal model)."""
    rng = np.random.default_rng(31)
    n = 40
    bench = rng.normal(0, 1, n)
    null = bench + rng.normal(0, 0.5, n)
    actual = rng.normal(0, 2, n)
    f = 0.5 * actual + rng.normal(0, 1, n)
    df = pd.DataFrame({"actual": actual, "forecast": f, "benchmark": bench})
    m = compute_metrics(df)
    st = draw_stats(actual, bench, null, np.vstack([f, null]))     # 2 draws: the model and the null itself
    assert st["r2_os"][0] == pytest.approx(m["r2_os"], abs=1e-12)
    assert st["r2_gain"][0] == pytest.approx(r2_oos(actual, f, null), abs=1e-12)
    assert st["cw_p_bench"][0] == pytest.approx(m["cw_pvalue"], abs=1e-12)
    assert st["surprise_t"][0] == pytest.approx(m["surprise_t"], abs=1e-9)
    assert st["hit_rate"][0] == pytest.approx(m["hit_rate"], abs=1e-12)
    assert st["r2_gain"][1] == pytest.approx(0.0, abs=1e-12)        # the null scored against itself


def test_r2_identity_between_the_two_benchmarks():
    """SSE_f/SSE_bench = (SSE_f/SSE_null) * (SSE_null/SSE_bench), i.e.
    1 - R2_OS = (1 - R2_gain) * (1 - R2_OS of the no-signal model)."""
    panel = _make_panel(n=50, seed=32)
    df, plan, y, X = spec_forecasts(panel, "mytarget", ["mysignal", "s2", "s3"], "live", None)
    m = compute_metrics(df)
    cal = calibrated_metrics(df, plan, y, X, panel["covid_base_flag"].to_numpy(float), np.random.default_rng(0), 40)
    assert (1 - m["r2_os"]) == pytest.approx((1 - cal["r2_gain"]) * (1 - cal["r2_os_nosignal"]), abs=1e-10)


def test_rank_pvalue_formula():
    placebo = np.arange(9, dtype=float)                       # 9 placebo scores 0..8
    assert rank_pvalue(100.0, placebo) == pytest.approx(1 / 10)     # beats all 9: (1+0)/(1+9)
    assert rank_pvalue(-1.0, placebo) == pytest.approx(1.0)         # beaten by all 9: (1+9)/(1+9)
    assert rank_pvalue(5.0, np.array([5.0, 5.0, 1.0])) == pytest.approx(3 / 4)   # ties count against us
    assert rank_pvalue(2.0, np.array([np.nan, 1.0, 3.0])) == pytest.approx(2 / 3)  # NaN placebos ignored
    assert math.isnan(rank_pvalue(float("nan"), placebo))
    assert math.isnan(rank_pvalue(1.0, np.array([])))
    for obs in np.linspace(-2, 10, 25):                             # always within (0, 1]
        assert 0 < rank_pvalue(obs, placebo) <= 1


def test_verdict_label():
    assert verdict_label(0.10, 0.001, 0.02) == "yes"
    assert verdict_label(0.10, 0.001, 0.20) == "partly"
    assert verdict_label(0.10, 0.20, 0.02) == "partly"
    assert verdict_label(0.10, 0.20, 0.30) == "no"
    assert verdict_label(-0.10, 0.001, 0.001) == "no"              # a negative effect never passes
    assert verdict_label(0.0, 0.001, 0.001) == "no"
    assert verdict_label(float("nan"), 0.001, 0.001) == "no"
    assert verdict_label(0.10, float("nan"), 0.001) == "no"
    assert verdict_label(0.10, 0.05, 0.05) == "no"                 # strictly below alpha


def test_nested_clark_west_matches_hand_formula_and_hac_with_zero_lags_is_the_iid_test():
    rng = np.random.default_rng(33)
    n = 45
    y = rng.normal(0, 1, n)
    f0 = rng.normal(0, 0.3, n)
    f = f0 + 0.4 * y + rng.normal(0, 0.2, n)                # a bigger model that adds real information
    d = (y - f0) ** 2 - ((y - f) ** 2 - (f0 - f) ** 2)
    z = d.mean() / (d.std(ddof=1) / math.sqrt(n))
    stat, p = clark_west(y, f, f0)
    assert stat == pytest.approx(z, abs=1e-12)
    assert p == pytest.approx(1 - scipy_stats.norm.cdf(z), abs=1e-12)
    assert p < 0.05
    stat0, p0 = clark_west_hac(y, f, f0, lags=0)
    assert stat0 == pytest.approx(stat, abs=1e-12) and p0 == pytest.approx(p, abs=1e-12)
    _, p3 = clark_west_hac(y, f, f0, lags=3)
    assert 0 < p3 < 1


def _manual_newey_west_t(x, y, lags):
    """Slope t-statistic of y = a + b*x with a Bartlett-kernel Newey-West (1987) covariance, written
    out longhand (no small-sample correction), as an independent check on statsmodels' HAC."""
    X = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    u = y - X @ beta
    n = len(y)
    S = (X * u[:, None]).T @ (X * u[:, None])
    for l in range(1, lags + 1):
        G = (X[l:] * u[l:, None]).T @ (X[:-l] * u[:-l, None])
        S += (1 - l / (lags + 1)) * (G + G.T)
    XtXi = np.linalg.inv(X.T @ X)
    V = XtXi @ S @ XtXi
    return beta[1] / math.sqrt(V[1, 1]), n


def test_surprise_hac_matches_a_manual_newey_west_calculation():
    rng = np.random.default_rng(34)
    n = 54
    edge = np.zeros(n)
    for t in range(1, n):                                    # autocorrelated regressor
        edge[t] = 0.6 * edge[t - 1] + rng.normal()
    surprise = 0.8 * edge + rng.normal(0, 1, n)
    t_manual, _ = _manual_newey_west_t(edge, surprise, lags=3)
    t_fn, p_fn = surprise_hac(edge, surprise, lags=3)
    assert t_fn == pytest.approx(t_manual, abs=1e-8)
    assert p_fn == pytest.approx(2 * scipy_stats.norm.sf(abs(t_manual)), abs=1e-8)   # two-sided, normal reference
    assert math.isnan(surprise_hac(np.zeros(10), np.arange(10.0))[0])                 # constant edge: nan, no crash


def test_segment_stats_split_the_evaluated_months_into_three_stretches():
    """Same layout as the real panel: evaluation starts 2018-01; COVID 2020-03..2022-06; D21 base-effect
    flag 2021-03..2023-06 (so 2022-07..2023-06 are the evaluated base-effect months)."""
    panel = _make_panel(n=106, seed=35, start="2016-01-01")          # 2016-01 .. 2024-10
    panel.loc["2020-03":"2022-06", "covid_flag"] = 1
    panel.loc["2021-03":"2023-06", "covid_base_flag"] = 1
    df, plan, y, X = spec_forecasts(panel, "mytarget", ["mysignal"], "live", None)
    seg = segment_stats(df, panel["covid_base_flag"].to_numpy(float), plan)
    assert (seg["n_pre"], seg["n_base"], seg["n_later"]) == (26, 12, 16)
    assert seg["n_pre"] + seg["n_base"] + seg["n_later"] == len(df) == 54
    df2, plan2, *_ = spec_forecasts(panel, "mytarget", ["mysignal"], "live", "covid_base_flag")
    seg2 = segment_stats(df2, panel["covid_base_flag"].to_numpy(float), plan2)
    assert seg2["n_base"] == 0 and math.isnan(seg2["r2_gain_base"])   # D21 removes the base-effect stretch


def test_calibrated_metrics_refuses_to_run_if_the_placebo_engine_disagrees_with_the_real_fit(monkeypatch):
    panel = _make_panel(n=40, seed=36)
    df, plan, y, X = spec_forecasts(panel, "mytarget", ["mysignal"], "live", None)
    monkeypatch.setattr(c1, "placebo_forecasts", lambda y, X, plan, perms: np.zeros((perms.shape[0], len(plan))))
    with pytest.raises(RuntimeError, match="placebo engine"):
        calibrated_metrics(df, plan, y, X, panel["covid_base_flag"].to_numpy(float), np.random.default_rng(0), 10)


def test_lag1_autocorr_uses_consecutive_months_only():
    assert lag1_autocorr(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])) == pytest.approx(1.0)
    gap = pd.Series([1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 8.0])           # pairs: (2,1) (5,4) (6,5) (8,6)
    expect = np.corrcoef([2.0, 5.0, 6.0, 8.0], [1.0, 4.0, 5.0, 6.0])[0, 1]
    assert lag1_autocorr(gap) == pytest.approx(expect)


# =========================================================================================
# 5. CALIBRATION PROPERTIES (the reason this module changed after review)
# =========================================================================================
def _noise_run(S, B, n, rho_y, rho_x, seed):
    """Many panels in which the signal is pure noise unrelated to the target (H0 true). Returns
    the share that pass the RETIRED bar, the share with shuffle p < 0.10, and the share that get a
    'yes' verdict (both placebo p < 0.05)."""
    rng = np.random.default_rng(seed)
    old = shuffle10 = yes = 0
    for _ in range(S):
        panel = _noise_panel(n, rng, rho_y, rho_x)
        df, plan, y, X = spec_forecasts(panel, "mytarget", ["mysignal"], "live", None)
        m = compute_metrics(df)
        cal = calibrated_metrics(df, plan, y, X, panel["covid_base_flag"].to_numpy(float), rng, B)
        old += bool(m["r2_os"] > 0 and m["cw_pvalue"] < 0.10)
        shuffle10 += cal["placebo_p_shuffle"] < 0.10
        yes += cal["verdict"] == "yes"
    return old / S, shuffle10 / S, yes / S


def test_retired_bar_flags_pure_noise_but_the_placebo_verdict_does_not():
    """The reviewer's finding, reproduced on synthetic data where the truth is known: with an
    independent noise signal the old bar ('R^2_OS > 0 and Clark-West p < 0.10' vs the trailing-12 mean)
    is passed by a large share of runs, while the shuffled-signal p-value is close to its nominal 10%
    and a 'yes' verdict (both placebo p < 0.05) is rare."""
    # (400-panel runs gave: old bar passed 0.54, shuffle p < 0.10 in 0.09, 'yes' in 0.01 -- thresholds leave >3 s.e. of room)
    old, shuffle10, yes = _noise_run(S=100, B=150, n=70, rho_y=0.0, rho_x=0.0, seed=2026)
    assert old > 0.30, f"retired bar passed only {old:.2f} of pure-noise runs"
    assert shuffle10 < 0.20, f"shuffle p < 0.10 in {shuffle10:.2f} of pure-noise runs"
    assert yes <= 0.10, f"'yes' verdict in {yes:.2f} of pure-noise runs"


def test_placebo_verdict_stays_calibrated_when_target_and_signal_are_persistent():
    """With AR(1) noise (rho = 0.6) the plain shuffle is too generous (it destroys the signal's
    persistence), which is exactly why the verdict also needs the circular-shift placebo."""
    # (400-panel runs gave: old bar passed 0.52, shuffle p < 0.10 in 0.21 -- inflated, 'yes' in 0.07 -- near the nominal 0.05)
    old, shuffle10, yes = _noise_run(S=100, B=150, n=70, rho_y=0.6, rho_x=0.6, seed=2027)
    assert old > 0.30
    assert yes <= 0.18, f"'yes' verdict in {yes:.2f} of persistent-noise runs"


def test_placebo_test_detects_a_real_signal():
    panel = _make_panel(n=60, seed=41, true_coef=2.0)               # target = 2 * signal + small noise
    df, plan, y, X = spec_forecasts(panel, "mytarget", ["mysignal"], "live", None)
    cal = calibrated_metrics(df, plan, y, X, panel["covid_base_flag"].to_numpy(float), np.random.default_rng(1), 300)
    assert cal["r2_gain"] > 0.5
    assert cal["placebo_p_shuffle"] < 0.05 and cal["placebo_p_shift"] < 0.05
    assert cal["verdict"] == "yes" and cal["surprise_verdict"] == "yes"
    assert cal["cw_nested_p"] < 0.01
    # and the p-values can never be below their resolution
    assert cal["placebo_p_shuffle"] >= 1 / (1 + cal["n_shuffles"]) and cal["placebo_p_shift"] >= 1 / (1 + cal["n_shifts"])


def test_pseudo_real_signals_on_the_real_panel_get_roughly_uniform_placebo_p_values():
    """On the REAL targets, windows and benchmark: replace the real signal by a shuffled copy of itself
    (so it is useless by construction) and the shuffled-placebo p-value must look uniform. This catches
    wrong-direction, off-by-one or structurally biased p-values that synthetic panels could miss."""
    panel = load_panel()
    base_flag = panel["covid_base_flag"].to_numpy(float)
    rng = np.random.default_rng(2028)
    p_values = []
    for _ in range(30):
        fake = panel.copy()
        fake["excess_natl"] = rng.permutation(panel["excess_natl"].to_numpy())
        df, plan, y, X = spec_forecasts(fake, "slot_handle_yoy", ["excess_natl"], "live", None)
        cal = calibrated_metrics(df, plan, y, X, base_flag, rng, 100)
        p_values.append(cal["placebo_p_shuffle"])
    p = np.array(p_values)
    assert 0.33 < p.mean() < 0.67                                    # uniform p has mean 0.5
    assert (p < 0.05).mean() <= 0.20
    assert (p < 0.20).mean() <= 0.42


# =========================================================================================
# 6. END TO END (into a temporary folder; results/ is never touched)
# =========================================================================================
@pytest.fixture(scope="module")
def small_run(tmp_path_factory):
    """The whole pipeline once on the real data with 200 shuffles per spec, outputs redirected."""
    tmp = tmp_path_factory.mktemp("c1_out")
    runs_csv = c1.ROOT / "results" / "runs.csv"
    size_before = runs_csv.stat().st_size if runs_csv.exists() else 0
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(c1, "RESULTS_MD", tmp / "conf_c1_nowcast.md")
        mp.setattr(c1, "SUMMARY_CSV", tmp / "conf_c1_summary.csv")
        mp.setattr(c1, "FORECASTS_CSV", tmp / "conf_c1_forecasts.csv")
        mp.setattr(c1, "PLACEBO_PNG", tmp / "conf_c1_placebo.png")
        mp.setattr(c1, "PLOTS", tmp)
        mp.setattr(c1, "TABLES", tmp)
        c1.main(log=False, n_shuffles=200)
    size_after = runs_csv.stat().st_size if runs_csv.exists() else 0
    return {
        "dir": tmp,
        "summary": pd.read_csv(tmp / "conf_c1_summary.csv"),
        "forecasts": pd.read_csv(tmp / "conf_c1_forecasts.csv", dtype={"month": str, "bench_start": str}),
        "md": (tmp / "conf_c1_nowcast.md").read_text(encoding="utf-8"),
        "runs_size": (size_before, size_after),
    }


def test_end_to_end_writes_all_outputs_and_leaves_the_run_log_alone(small_run):
    d = small_run["dir"]
    for name in ("conf_c1_summary.csv", "conf_c1_forecasts.csv", "conf_c1_nowcast.md", "conf_c1_placebo.png",
                 "conf_c1_bacc_handle_yoy.png", "conf_c1_slot_handle_yoy.png", "conf_c1_strip_total_win_yoy.png"):
        assert (d / name).exists() and (d / name).stat().st_size > 1000, name
        if name.endswith(".png"):
            assert (d / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert small_run["runs_size"][0] == small_run["runs_size"][1]     # log=False: results/runs.csv untouched


def test_end_to_end_summary_keeps_the_preregistered_columns_and_adds_the_calibrated_ones(small_run):
    s = small_run["summary"]
    assert len(s) == 22
    pre = ["target", "spec", "tfmsc_variant", "covid_variant", "n", "r2_os", "cw_stat", "cw_pvalue",
           "corr_forecast_actual", "hit_rate", "surprise_beta", "surprise_t", "surprise_pvalue", "surprise_r2"]
    assert list(s.columns[:len(pre)]) == pre                          # original columns, original order
    for col in ("r2_gain", "cw_nested_p", "cw_nested_p_nw3", "placebo_p_shuffle", "placebo_p_shift", "placebo_p",
                "verdict", "surprise_p_hac", "surprise_p_placebo_shuffle", "surprise_p_placebo_shift",
                "surprise_verdict", "old_bar_noise_rate", "n_pre", "n_base", "n_later", "n_bench_stale"):
        assert col in s.columns
    assert (s["n"] >= 30).all()
    assert s["verdict"].isin(["yes", "partly", "no"]).all()
    assert (s["placebo_p"] == s[["placebo_p_shuffle", "placebo_p_shift"]].max(axis=1)).all()
    assert (s["n_pre"] + s["n_base"] + s["n_later"] == s["n"]).all()
    assert (s.loc[s["covid_variant"] == "skip_covid_base", "n_base"] == 0).all()


def test_end_to_end_stays_inside_the_dev_sample_and_outside_covid(small_run):
    f = small_run["forecasts"]
    panel = load_panel()
    assert f["month"].max() < "2025-01"
    r = panel.loc[f["month"]]
    assert (r["ngcb_public"].to_numpy() <= pd.Timestamp("2024-12-31")).all()    # D20 for C1: release <= 2024-12-31
    assert (r["covid_flag"].to_numpy() == 0).all()
    d21 = f[f["covid_variant"] == "skip_covid_base"]
    assert (panel.loc[d21["month"], "covid_base_flag"].to_numpy() == 0).all()
    assert set(f["tfmsc_variant"]) == {"live", "cons"}
    assert (f["forecast_null"].notna() & f["bench_start"].notna()).all()


def test_end_to_end_report_explains_the_benchmark_problem_and_the_fix(small_run):
    low = small_run["md"].lower()
    assert "not nested" in low                                        # the benchmark is not nested in the model
    assert "expanding" in low and "no-signal model" in low and "intercept-only" in low
    assert "placebo" in low and "circular" in low and "shuffled" in low
    assert "newey" in low
    assert "last 12 non-covid months" in low                          # benchmark definition, not 12 calendar months
    assert "conservative" in low and "t-1" in low                     # the assumption-free timing is discussed
    for ref in ("Campbell", "Clark", "Newey", "Phipson"):
        assert ref in small_run["md"]


def test_end_to_end_report_does_not_repeat_the_retired_overclaim(small_run):
    low = small_run["md"].lower()
    assert "holds under both timings" not in low
    assert "fragile under either timing" not in low
    # the retired bar may be described, but never used as the bottom line
    assert "bottom line: 6 of 6" not in low


def test_end_to_end_short_answer_is_consistent_with_the_summary_table(small_run):
    s, md = small_run["summary"], small_run["md"]
    prim, d21 = s[s["covid_variant"] == "primary"], s[s["covid_variant"] == "skip_covid_base"]
    whale = prim["target"].isin(c1.WHALE_TARGETS)
    expect_yes = ((prim[whale & (prim["tfmsc_variant"] == "live")]["verdict"] == "yes").all()
                  and (prim[whale & (prim["tfmsc_variant"] == "cons")]["verdict"] == "yes").sum() == 0
                  and (d21[d21["target"] == c1.SLOT]["verdict"] == "yes").sum() == 0)
    lead = "**Yes for baccarat handle and total Strip win if you accept the live-ADS-B assumption"
    assert (lead in md) == expect_yes
    if not expect_yes:
        assert "**Mixed:" in md


def test_end_to_end_report_tables_match_the_summary(small_run):
    s, md = small_run["summary"], small_run["md"]
    for _, r in s.iterrows():                                         # pre-registered table, first six columns
        assert f"| {r.target} | {r.spec} | {r.tfmsc_variant} | {r.covid_variant} | {r.n} | {r.r2_os:.3f} |" in md
    for _, r in s[s["covid_variant"] == "primary"].iterrows():        # headline table: gain and verdict per row
        row = (f"| {c1.TARGET_LABEL[r.target]} | {c1.SPEC_LABEL[r.spec]} | "
               f"{c1.timing_label(r.target, r.spec, r.tfmsc_variant)} | {r.n} | {r.r2_os:+.3f} | {r.r2_gain:+.3f} |")
        assert row in md
        assert f"| {r.verdict} |" in md
    for t in c1.TARGETS:
        assert f"plots/conf_c1_{t}.png" in md and "plots/conf_c1_placebo.png" in md
    assert f"For {int(s[s['covid_variant'] == 'primary']['n_bench_stale'].max())} of the evaluated months" in md


def test_every_summary_column_is_documented_in_the_report_column_guide(small_run):
    documented = {c for names, _ in c1.COLUMN_NOTES for c in names}
    cols = list(small_run["summary"].columns)
    assert set(cols) <= documented, sorted(set(cols) - documented)
    assert "## 9. Column guide" in small_run["md"]
    for c in cols:
        assert f"`{c}`" in small_run["md"]
    assert "`forecast_null`" in small_run["md"] and "`bench_start`" in small_run["md"]


def test_run_all_logs_one_row_per_variant_in_the_expected_format(tmp_path, monkeypatch):
    import src.lib.runlog as runlog
    monkeypatch.setattr(runlog, "RUNS_CSV", tmp_path / "runs.csv")
    summary, _ = c1.run_all(load_panel(), n_shuffles=30, log=True)
    runs = pd.read_csv(tmp_path / "runs.csv")
    assert len(runs) == len(summary) == 22
    assert (runs["step"] == "confidence").all() and (runs["sleeve"] == "C1").all() and (runs["sample"] == "dev").all()
    assert runs["notes"].str.startswith("C1 nowcast").all()
    assert runs["notes"].str.contains("NON-nested").all()             # the log says the old CW p is not a valid test
    keys = {(json.loads(p)["target"], v) for p, v in zip(runs["params_json"], runs["variant"])}
    assert len(keys) == 22
    assert int(runs["primary"].sum()) == 6                            # live timing + primary COVID rule only
    assert all(json.loads(p)["n_shuffles"] == 30 for p in runs["params_json"])
