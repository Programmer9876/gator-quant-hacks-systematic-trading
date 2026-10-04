"""
test_engine_metrics.py -- adversarial tests for src/lib/metrics.py (tester round 1, lens: metrics).

Every metric is RE-IMPLEMENTED here independently (plain numpy / explicit loops) and compared to
src/lib/metrics.py on random series (several seeds) and on edge cases (all zeros, single trade,
NaNs, constant returns). Conventions checked against notes/ENGINE_SPEC.md "Module: src/lib/metrics.py":
  ann_return = mean*252, ann_vol = std(ddof=1)*sqrt(252), sharpe = mean/std*sqrt(252),
  max_drawdown on cumprod(1+r) (negative number), calmar = ann_return/|max_dd|,
  trade_t_stat = mean/(std/sqrt(n)), trade_sharpe_ann = mean/std*sqrt(trades per year),
  vol_target scale_t uses vol of returns up to t-1 only.

Pure synthetic data -- never touches data/ or results/.
Run:  python -m pytest tests/test_engine_metrics.py -q
"""
import math

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from src.lib.engine import BacktestResult
from src.lib.metrics import capacity_curve, drawdown_series, newey_west_t, summarize, vol_target

SEEDS = [0, 1, 7, 42, 2024]


# --------------------------------------------------------------------------- reference implementations
def ref_daily_stats(r, periods=252):
    """Independent ann_return / ann_vol / sharpe with plain numpy."""
    x = np.asarray(r, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    mean = x.sum() / n
    var = ((x - mean) ** 2).sum() / (n - 1)
    sd = math.sqrt(var)
    return mean * periods, sd * math.sqrt(periods), mean / sd * math.sqrt(periods)


def ref_max_drawdown(r, include_start=True):
    """Max drawdown of the equity curve 1 -> cumprod(1+r). By default the starting equity (1.0)
    counts as a peak, the usual convention (a loss on day 1 IS a drawdown)."""
    eq = 1.0
    peak = 1.0 if include_start else None
    worst = 0.0
    for v in r:
        v = 0.0 if (v is None or np.isnan(v)) else v
        eq *= 1.0 + v
        peak = eq if peak is None else max(peak, eq)
        worst = min(worst, eq / peak - 1.0)
    return worst


def ref_trade_stats(t):
    x = np.asarray(t, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    mean = x.mean()
    sd = x.std(ddof=1)
    hit = (x > 0).sum() / n
    tstat = mean / (sd / math.sqrt(n))
    return n, hit, mean, tstat, sd


def ref_newey_west_t(x, lags, small_sample=False):
    """Bartlett-kernel Newey-West t-stat for H0: mean = 0, written out by hand."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    mu = x.mean()
    e = x - mu
    s = (e @ e) / n
    for j in range(1, lags + 1):
        w = 1.0 - j / (lags + 1.0)
        s += 2.0 * w * (e[j:] @ e[:-j]) / n
    var_mean = s / n
    if small_sample:
        var_mean *= n / (n - 1)          # optional df correction; statsmodels HAC default is OFF
    return mu / math.sqrt(var_mean)


def ref_vol_target(r, target=0.10, lookback=60, cap=5.0):
    """scale_t = target / (std(r[t-lookback .. t-1], ddof=1)*sqrt(252)), capped. NaN until enough history."""
    x = np.asarray(r, dtype=float)
    out = np.full(len(x), np.nan)
    for t in range(len(x)):
        if t < lookback:
            continue
        window = x[t - lookback:t]          # strictly before t
        if np.isnan(window).any():
            continue
        vol = window.std(ddof=1) * math.sqrt(252)
        out[t] = cap if vol == 0 else min(target / vol, cap)
    return out


def rand_daily(seed, n=500, with_zeros=True):
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0004, 0.012, n)
    if with_zeros:
        r[rng.random(n) < 0.3] = 0.0     # flat days, like an event-trade book
    idx = pd.bdate_range("2016-01-04", periods=n)
    return pd.Series(r, index=idx)


def rand_trades(seed, n=40, dated=True):
    rng = np.random.default_rng(seed + 100)
    t = rng.normal(0.004, 0.03, n)
    if dated:
        idx = pd.DatetimeIndex(sorted(pd.Timestamp("2016-01-15") + pd.to_timedelta(rng.integers(0, 2000, n), "D")))
        return pd.Series(t, index=idx)
    return pd.Series(t)


# --------------------------------------------------------------------------- daily-return metrics
@pytest.mark.parametrize("seed", SEEDS)
def test_ann_return_vol_sharpe_match_reference(seed):
    r = rand_daily(seed)
    m = summarize(r)
    ann_ret, ann_vol, sharpe = ref_daily_stats(r.values)
    assert m["ann_return"] == pytest.approx(ann_ret, rel=1e-12)
    assert m["ann_vol"] == pytest.approx(ann_vol, rel=1e-12)
    assert m["sharpe"] == pytest.approx(sharpe, rel=1e-12)
    # identity check: sharpe == ann_return / ann_vol (both annualized with 252)
    assert m["sharpe"] == pytest.approx(m["ann_return"] / m["ann_vol"], rel=1e-12)


@pytest.mark.parametrize("periods", [12, 52, 252])
def test_periods_argument_used_consistently(periods):
    r = rand_daily(3, n=200)
    m = summarize(r, periods=periods)
    ann_ret, ann_vol, sharpe = ref_daily_stats(r.values, periods=periods)
    assert m["ann_return"] == pytest.approx(ann_ret, rel=1e-12)
    assert m["ann_vol"] == pytest.approx(ann_vol, rel=1e-12)
    assert m["sharpe"] == pytest.approx(sharpe, rel=1e-12)


def test_spec_default_annualization_is_252():
    r = rand_daily(11, n=300)
    m_default = summarize(r)
    m_252 = summarize(r, periods=252)
    for k in ("ann_return", "ann_vol", "sharpe"):
        assert m_default[k] == m_252[k]
    assert m_default["ann_return"] == pytest.approx(r.mean() * 252, rel=1e-12)


@pytest.mark.parametrize("seed", SEEDS)
def test_max_drawdown_and_calmar_random(seed):
    """Random walks rise early (positive drift) so the starting-equity question rarely bites here;
    compare against the reference max drawdown and calmar = ann_return/|max_dd|."""
    r = rand_daily(seed)
    # force the first day to be a gain so both peak conventions agree on this test
    r.iloc[0] = abs(r.iloc[0]) + 0.001
    m = summarize(r)
    mdd = ref_max_drawdown(r.values)
    assert m["max_drawdown"] <= 0
    assert m["max_drawdown"] == pytest.approx(mdd, rel=1e-10, abs=1e-14)
    ann_ret = ref_daily_stats(r.values)[0]
    assert m["calmar"] == pytest.approx(ann_ret / abs(mdd), rel=1e-10)


@pytest.mark.parametrize("seed", SEEDS)
def test_drawdown_series_matches_reference_pathwise(seed):
    r = rand_daily(seed)
    r.iloc[0] = abs(r.iloc[0]) + 0.001
    dd = drawdown_series(r)
    assert dd.index.equals(r.index)
    assert (dd <= 1e-15).all()
    eq = np.cumprod(1 + r.values)
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    np.testing.assert_allclose(dd.values, eq / peak - 1.0, rtol=0, atol=1e-13)


def test_max_drawdown_counts_loss_from_starting_equity():
    """Equity starts at 1.0. Two -10% days then +5%: trough 0.81 -> max drawdown -19%.
    (Round-1 bug, since fixed: drawdown_series used to take the FIRST curve value (0.9) as the initial
    peak and report -10%. It now treats the starting equity 1.0 as a peak, so day 1 itself is -10%.)"""
    r = pd.Series([-0.10, -0.10, 0.05], index=pd.bdate_range("2020-01-02", periods=3))
    m = summarize(r)
    assert m["max_drawdown"] == pytest.approx(-0.19, abs=1e-12)
    assert drawdown_series(r).iloc[0] == pytest.approx(-0.10, abs=1e-12)


def test_max_drawdown_monotone_losing_series():
    """A strategy that only loses must have max_dd == total loss, not (total loss minus first day)."""
    r = pd.Series([-0.02] * 10)
    expected = (0.98 ** 10) - 1.0
    assert summarize(r)["max_drawdown"] == pytest.approx(expected, rel=1e-12)


def test_exposure_share():
    r = pd.Series([0.0, 0.01, 0.0, -0.02, 0.0, 0.0, 0.03, 0.0])
    assert summarize(r)["exposure_share"] == pytest.approx(3 / 8)


# --------------------------------------------------------------------------- trade metrics
@pytest.mark.parametrize("seed", SEEDS)
def test_trade_stats_match_reference(seed):
    r = rand_daily(seed)
    t = rand_trades(seed)
    m = summarize(r, t)
    n, hit, mean, tstat, sd = ref_trade_stats(t.values)
    assert m["n_trades"] == n
    assert m["hit_rate"] == pytest.approx(hit, rel=1e-12)
    assert m["mean_trade"] == pytest.approx(mean, rel=1e-12)
    assert m["trade_t_stat"] == pytest.approx(tstat, rel=1e-12)
    # trades/year from the trade dates' span (datetime index)
    span_years = (t.index.max() - t.index.min()).days / 365.25
    tpy = n / span_years
    assert m["trade_sharpe_ann"] == pytest.approx(mean / sd * math.sqrt(tpy), rel=1e-12)


def test_trade_sharpe_ann_falls_back_to_daily_span_for_rangeindex():
    """engine.run_trades().trades has a RangeIndex -> trades/year must come from daily_ret's span."""
    r = rand_daily(5, n=504)
    t = rand_trades(5, n=24, dated=False)
    m = summarize(r, t)
    n, hit, mean, tstat, sd = ref_trade_stats(t.values)
    span_years = (r.index.max() - r.index.min()).days / 365.25
    assert m["trade_sharpe_ann"] == pytest.approx(mean / sd * math.sqrt(n / span_years), rel=1e-12)


def test_hit_rate_counts_zero_as_not_a_hit():
    t = pd.Series([0.01, 0.0, -0.01, 0.02])
    m = summarize(pd.Series([0.001, -0.001, 0.002]), t)
    assert m["hit_rate"] == pytest.approx(0.5)


def test_single_trade():
    m = summarize(pd.Series([0.01, -0.005, 0.0]), pd.Series([0.05]))
    assert m["n_trades"] == 1
    assert m["hit_rate"] == 1.0
    assert m["mean_trade"] == pytest.approx(0.05)
    assert np.isnan(m["trade_t_stat"])
    assert np.isnan(m["trade_sharpe_ann"])


def test_empty_trades():
    m = summarize(pd.Series([0.01, -0.005]), pd.Series([], dtype=float))
    assert m["n_trades"] == 0
    for k in ("hit_rate", "mean_trade", "trade_t_stat", "trade_sharpe_ann"):
        assert np.isnan(m[k])


def test_no_trade_ret_means_no_trade_keys():
    m = summarize(rand_daily(1, n=50))
    assert "n_trades" not in m


# --------------------------------------------------------------------------- edge cases
def test_all_zero_returns():
    m = summarize(pd.Series([0.0] * 30), pd.Series([0.0, 0.0, 0.0]))
    assert m["ann_return"] == 0.0
    assert m["ann_vol"] == 0.0
    assert np.isnan(m["sharpe"])
    assert m["max_drawdown"] == 0.0
    assert np.isnan(m["calmar"])
    assert m["exposure_share"] == 0.0
    assert m["hit_rate"] == 0.0
    assert np.isnan(m["trade_t_stat"])


def test_empty_and_all_nan_daily():
    for r in (pd.Series([], dtype=float), pd.Series([np.nan, np.nan])):
        m = summarize(r)
        for k in ("ann_return", "ann_vol", "sharpe", "max_drawdown", "calmar", "exposure_share"):
            assert np.isnan(m[k])


def test_single_daily_observation():
    m = summarize(pd.Series([0.01]))
    assert m["ann_return"] == pytest.approx(2.52)
    assert np.isnan(m["sharpe"])
    assert m["exposure_share"] == 1.0


@pytest.mark.parametrize("seed", SEEDS[:3])
def test_nans_are_dropped_not_zeroed_in_summarize(seed):
    r = rand_daily(seed, n=300)
    t = rand_trades(seed)
    rn, tn = r.copy(), t.copy()
    rng = np.random.default_rng(seed)
    rn.iloc[rng.choice(300, 20, replace=False)] = np.nan
    tn.iloc[[0, 5, 9]] = np.nan
    m = summarize(rn, tn)
    m_ref = summarize(rn.dropna(), tn.dropna())
    for k, v in m_ref.items():
        assert m[k] == pytest.approx(v, nan_ok=True)
    ann_ret, ann_vol, sharpe = ref_daily_stats(rn.values)  # ref drops NaN too
    assert m["sharpe"] == pytest.approx(sharpe, rel=1e-12)
    assert m["n_trades"] == len(t) - 3


def test_drawdown_series_treats_nan_as_flat():
    r = pd.Series([0.1, np.nan, -0.2, np.nan, 0.05])
    dd = drawdown_series(r)
    assert not dd.isna().any()
    np.testing.assert_allclose(dd.values, [0.0, 0.0, -0.2, -0.2, -0.16], atol=1e-12)


def test_constant_nonzero_daily_returns_sharpe_not_astronomical():
    """Constant 10 bp/day: true std is 0 -> Sharpe undefined (NaN) or inf, never a finite ~1e16 number.
    Floating-point noise in pandas' std (~2e-19 here) slips past the `std_d > 0` guard."""
    m = summarize(pd.Series([0.001] * 100))
    assert m["ann_return"] == pytest.approx(0.252)
    s = m["sharpe"]
    assert np.isnan(s) or np.isinf(s) or abs(s) < 1e6, f"sharpe={s}"


def test_constant_trade_returns_t_stat_not_astronomical():
    m = summarize(pd.Series([0.01, -0.01, 0.02]), pd.Series([0.003] * 30))
    t = m["trade_t_stat"]
    assert np.isnan(t) or np.isinf(t) or abs(t) < 1e6, f"trade_t_stat={t}"


# --------------------------------------------------------------------------- Newey-West
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("lags", [0, 1, 5, 10])
def test_newey_west_matches_hand_and_statsmodels(seed, lags):
    rng = np.random.default_rng(seed)
    # AR(1) series with a small mean so HAC matters
    e = rng.normal(0, 0.01, 400)
    x = np.empty(400)
    x[0] = e[0]
    for i in range(1, 400):
        x[i] = 0.4 * x[i - 1] + e[i]
    x += 0.001
    s = pd.Series(x)
    got = newey_west_t(s, lags=lags)
    sm_t = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags}).tvalues[0]
    assert got == pytest.approx(sm_t, rel=1e-10)
    assert got == pytest.approx(ref_newey_west_t(x, lags, small_sample=False), rel=1e-10)


def test_newey_west_lag0_equals_iid_t_up_to_df():
    """With 0 lags, HAC t = mean / sqrt(sum(e^2)/n/n): the ordinary one-sample t-stat (ddof=1)
    times sqrt(n/(n-1)) because statsmodels' HAC uses no small-sample correction by default."""
    x = rand_trades(9, n=60, dated=False)
    n, hit, mean, tstat, sd = ref_trade_stats(x.values)
    assert newey_west_t(x, lags=0) == pytest.approx(tstat * math.sqrt(n / (n - 1)), rel=1e-10)


def test_newey_west_default_lags_is_5_and_drops_nan():
    x = rand_trades(4, n=80, dated=False)
    xn = x.copy()
    xn.iloc[[3, 10]] = np.nan
    assert newey_west_t(x) == pytest.approx(newey_west_t(x, lags=5))
    assert newey_west_t(xn, lags=5) == pytest.approx(ref_newey_west_t(xn.values, 5), rel=1e-10)


def test_newey_west_short_and_degenerate():
    assert np.isnan(newey_west_t(pd.Series([0.01])))
    assert np.isnan(newey_west_t(pd.Series([], dtype=float)))
    assert np.isnan(newey_west_t(pd.Series([0.0] * 50)))


def test_newey_west_constant_nonzero_not_astronomical():
    t = newey_west_t(pd.Series([0.01] * 50))
    assert np.isnan(t) or np.isinf(t) or abs(t) < 1e6, f"newey_west_t={t}"


# --------------------------------------------------------------------------- vol_target
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("lookback,target,cap", [(60, 0.10, 5.0), (20, 0.15, 2.0)])
def test_vol_target_matches_reference(seed, lookback, target, cap):
    r = rand_daily(seed, n=300)
    got = vol_target(r, target=target, lookback=lookback, cap=cap)
    assert got.index.equals(r.index)
    exp = ref_vol_target(r.values, target=target, lookback=lookback, cap=cap)
    np.testing.assert_allclose(got.values, exp, rtol=1e-10, equal_nan=True)
    assert got.iloc[:lookback].isna().all()
    assert got.iloc[lookback:].notna().all()
    assert (got.dropna() <= cap + 1e-15).all()


def test_vol_target_is_lagged_no_lookahead():
    """Changing r_t must not change scale_t (only scale_{t+1..})."""
    r = rand_daily(8, n=200)
    base = vol_target(r)
    r2 = r.copy()
    r2.iloc[150] = 0.25  # huge shock on day 150
    bumped = vol_target(r2)
    pd.testing.assert_series_equal(base.iloc[:151], bumped.iloc[:151])
    assert bumped.iloc[151] < base.iloc[151]


def test_vol_target_scaled_series_hits_target_roughly():
    """i.i.d. returns with 20% vol -> scale ~0.5 -> scaled series vol ~10%."""
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0, 0.20 / math.sqrt(252), 3000))
    scaled = (r * vol_target(r, target=0.10, lookback=60)).dropna()
    realized = scaled.std(ddof=1) * math.sqrt(252)
    assert realized == pytest.approx(0.10, rel=0.08)


def test_vol_target_zero_vol_hits_cap():
    s = vol_target(pd.Series([0.0] * 70), cap=5.0)
    assert (s.iloc[60:] == 5.0).all()


# --------------------------------------------------------------------------- capacity_curve
def _fake_result(notional, seed=0):
    """Synthetic BacktestResult whose returns degrade with size (like impact costs)."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2019-01-02", periods=250)
    drag = 1e-5 * math.sqrt(notional / 1e6)
    net = rng.normal(0.0005, 0.01, len(idx)) - drag
    daily = pd.DataFrame({"net_ret": net, "gross_ret": net + drag}, index=idx)
    tr = rng.normal(0.004, 0.02, 12) - 10 * drag
    trades = pd.DataFrame({
        "net_ret": list(tr) + [np.nan, np.nan],
        "skipped_reason": [""] * 12 + ["exit_before_entry", "no_active_basket"],
    })
    return BacktestResult(trades=trades, daily=daily)


def test_capacity_curve_rows_match_summarize():
    notionals = [1e5, 1e6, 1e7]
    calls = []

    def run_fn(n):
        calls.append(n)
        return _fake_result(n)

    df = capacity_curve(run_fn, notionals=notionals)
    assert calls == notionals
    assert list(df["notional"]) == notionals
    for i, n in enumerate(notionals):
        res = _fake_result(n)
        ok = res.trades["skipped_reason"] == ""
        exp = summarize(res.daily["net_ret"], res.trades.loc[ok, "net_ret"])
        for k, v in exp.items():
            assert df.loc[i, k] == pytest.approx(v, nan_ok=True), (n, k)
        assert df.loc[i, "n_trades"] == 12  # skipped rows excluded
        # independent check of the Sharpe column
        assert df.loc[i, "sharpe"] == pytest.approx(ref_daily_stats(res.daily["net_ret"].values)[2], rel=1e-12)
    # bigger size -> lower net Sharpe in this synthetic setup
    assert df["sharpe"].is_monotonic_decreasing


def test_capacity_curve_default_notionals_match_spec():
    df = capacity_curve(lambda n: _fake_result(n))
    assert list(df["notional"]) == [1e5, 2.5e5, 5e5, 1e6, 2e6, 5e6, 1e7, 2e7]


def test_capacity_curve_empty_result():
    empty = BacktestResult(trades=pd.DataFrame(columns=["net_ret", "skipped_reason"]),
                           daily=pd.DataFrame(columns=["net_ret"]))
    df = capacity_curve(lambda n: empty, notionals=[1e6])
    assert df.loc[0, "n_trades"] == 0
    assert np.isnan(df.loc[0, "sharpe"])


# =========================================================================== ROUND 2 (tester round 2, lens: metrics)
# More adversarial checks: a second independent reference (scipy / dollar-equity loop), invariance
# properties (scale / sign / leading flat days), input immutability, NaN propagation in vol_target,
# Newey-West corner cases (lags >= n, tz-aware index, explicit no-correction), and an END-TO-END
# capacity_curve run on the real engine.run_trades with a fully synthetic PriceStore (minute={} so
# no disk reads), including holdout-dated trades that must never reach the metrics.
import scipy.stats as st

from src.lib.calendar import next_trading_day, trading_days
from src.lib.costs import CostModel
from src.lib.engine import LegSpec, Trade, run_trades
from src.lib.prices import PriceStore


def ref_max_dd_dollar_loop(r, start_equity=1_000_000.0):
    """Second, different reference: track a DOLLAR equity account and its high-water mark
    (initialised to the starting capital) and return the worst (equity - hwm) / hwm."""
    equity = start_equity
    hwm = start_equity
    worst = 0.0
    for v in r:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        equity = equity + equity * v
        hwm = max(hwm, equity)
        worst = min(worst, (equity - hwm) / hwm)
    return worst


@pytest.mark.parametrize("seed", SEEDS)
def test_r2_max_drawdown_random_including_first_day_loss(seed):
    """Round 1 forced day 1 to be a gain; here day 1 is FORCED to be a loss (the hard case)."""
    r = rand_daily(seed)
    r.iloc[0] = -abs(r.iloc[0]) - 0.003
    m = summarize(r)
    exp = ref_max_dd_dollar_loop(r.values)
    assert m["max_drawdown"] == pytest.approx(exp, rel=1e-10, abs=1e-14)
    assert m["calmar"] == pytest.approx(r.mean() * 252 / abs(exp), rel=1e-10)
    dd = drawdown_series(r)
    assert dd.iloc[0] == pytest.approx(r.iloc[0], rel=1e-12)
    assert dd.min() == pytest.approx(exp, rel=1e-10)


@pytest.mark.parametrize("seed", SEEDS)
def test_r2_sharpe_and_trade_t_match_scipy(seed):
    """trade_t_stat == scipy's one-sample t-test; sharpe == t-stat of daily mean * sqrt(252/n)."""
    r = rand_daily(seed, n=700)
    t = rand_trades(seed, n=55)
    m = summarize(r, t)
    t_scipy = st.ttest_1samp(t.values, 0.0).statistic
    assert m["trade_t_stat"] == pytest.approx(t_scipy, rel=1e-10)
    d_t = st.ttest_1samp(r.values, 0.0).statistic
    assert m["sharpe"] == pytest.approx(d_t * math.sqrt(252 / len(r)), rel=1e-10)
    assert m["ann_vol"] == pytest.approx(st.tstd(r.values) * math.sqrt(252), rel=1e-10)
    assert m["hit_rate"] == pytest.approx(np.mean(t.values > 0), rel=1e-12)


@pytest.mark.parametrize("seed", SEEDS[:3])
@pytest.mark.parametrize("c", [0.1, 3.0])
def test_r2_scale_and_sign_invariance(seed, c):
    r = rand_daily(seed, n=300)
    t = rand_trades(seed)
    m, mc, mneg = summarize(r, t), summarize(c * r, c * t), summarize(-r, -t)
    assert mc["sharpe"] == pytest.approx(m["sharpe"], rel=1e-10)
    assert mc["ann_vol"] == pytest.approx(c * m["ann_vol"], rel=1e-10)
    assert mc["ann_return"] == pytest.approx(c * m["ann_return"], rel=1e-10)
    assert mc["trade_t_stat"] == pytest.approx(m["trade_t_stat"], rel=1e-10)
    assert mc["trade_sharpe_ann"] == pytest.approx(m["trade_sharpe_ann"], rel=1e-10)
    assert mneg["sharpe"] == pytest.approx(-m["sharpe"], rel=1e-10)
    assert mneg["trade_t_stat"] == pytest.approx(-m["trade_t_stat"], rel=1e-10)
    assert mneg["hit_rate"] == pytest.approx(1.0 - m["hit_rate"], rel=1e-12)  # no exact-zero trades
    assert newey_west_t(c * t, lags=3) == pytest.approx(newey_west_t(t, lags=3), rel=1e-10)
    assert newey_west_t(-t, lags=3) == pytest.approx(-newey_west_t(t, lags=3), rel=1e-10)


def test_r2_leading_flat_days_do_not_change_drawdown():
    r = pd.Series([0.0] * 5 + [-0.05, 0.02, -0.03, 0.04])
    r2 = pd.Series([-0.05, 0.02, -0.03, 0.04])
    assert summarize(r)["max_drawdown"] == pytest.approx(summarize(r2)["max_drawdown"], rel=1e-12)
    assert summarize(r)["max_drawdown"] == pytest.approx(ref_max_dd_dollar_loop(r2.values), rel=1e-12)


def test_r2_negative_return_gives_negative_calmar():
    r = pd.Series([0.01, -0.03, 0.005, -0.02, 0.004])
    m = summarize(r)
    assert m["ann_return"] < 0 and m["calmar"] < 0
    assert m["calmar"] == pytest.approx(r.mean() * 252 / abs(ref_max_dd_dollar_loop(r.values)), rel=1e-12)


def test_r2_constant_returns_report_zero_vol():
    """Constant 10 bp/day: ann_vol must be (numerically) zero, consistent with sharpe being NaN."""
    m = summarize(pd.Series([0.001] * 250))
    assert abs(m["ann_vol"]) < 1e-12
    assert np.isnan(m["sharpe"])
    assert m["max_drawdown"] == 0.0
    assert np.isnan(m["calmar"])        # no drawdown -> calmar undefined (NaN), documented choice


def test_r2_inputs_not_mutated():
    r = rand_daily(3, n=120)
    r.iloc[[4, 9]] = np.nan
    t = rand_trades(3, n=15)
    t.iloc[2] = np.nan
    r0, t0 = r.copy(), t.copy()
    summarize(r, t)
    drawdown_series(r)
    vol_target(r, lookback=20)
    newey_west_t(t)
    pd.testing.assert_series_equal(r, r0)
    pd.testing.assert_series_equal(t, t0)


def test_r2_trade_sharpe_ann_tz_aware_index_and_same_day_fallback():
    # tz-aware trade dates (e.g. trades indexed by info_ts in ET) must work like naive dates
    idx = pd.date_range("2020-01-01 09:00", periods=6, freq="30D", tz="America/New_York")
    t = pd.Series([0.01, 0.02, -0.01, 0.03, 0.0, 0.015], index=idx)
    m = summarize(pd.Series([0.001, -0.002, 0.003]), t)
    span = (idx.max() - idx.min()).days / 365.25
    n, _, mean, _, sd = ref_trade_stats(t.values)
    assert m["trade_sharpe_ann"] == pytest.approx(mean / sd * math.sqrt(n / span), rel=1e-12)
    # all trades on ONE date -> zero trade span -> must fall back to the daily_ret span
    d = rand_daily(1, n=252)
    t1 = pd.Series([0.01, 0.02, -0.01], index=pd.DatetimeIndex(["2016-03-02"] * 3))
    m1 = summarize(d, t1)
    dspan = (d.index.max() - d.index.min()).days / 365.25
    n, _, mean, _, sd = ref_trade_stats(t1.values)
    assert m1["trade_sharpe_ann"] == pytest.approx(mean / sd * math.sqrt(n / dspan), rel=1e-12)


def test_r2_trade_sharpe_ann_rangeindex_both_uses_periods():
    """Neither index datetime-like -> trades/year = n / (len(daily)/periods)."""
    d = pd.Series(np.random.default_rng(5).normal(0, 0.01, 504))
    t = rand_trades(5, n=24, dated=False)
    n, _, mean, _, sd = ref_trade_stats(t.values)
    assert summarize(d, t)["trade_sharpe_ann"] == pytest.approx(mean / sd * math.sqrt(n / 2.0), rel=1e-12)


# --------------------------------------------------------------------------- Newey-West round 2
def test_r2_newey_west_lags_at_least_n_matches_hand_formula():
    """lags >= n: Bartlett weights for j >= n multiply empty sums -> same as hand formula."""
    for x, lags in (([0.01, 0.03], 5), ([0.01, 0.02, -0.005], 5), ([0.004, -0.001, 0.006, 0.002], 3)):
        got = newey_west_t(pd.Series(x), lags=lags)
        assert np.isfinite(got)
        assert got == pytest.approx(ref_newey_west_t(np.array(x), lags), rel=1e-10)


@pytest.mark.parametrize("seed", SEEDS)
def test_r2_newey_west_vs_statsmodels_explicit_no_correction_tz_index(seed):
    rng = np.random.default_rng(seed + 50)
    n = 260
    e = rng.normal(0, 0.01, n)
    x = np.convolve(e, [1.0, 0.6, 0.3], mode="full")[:n] + 0.0008   # MA(2): true autocorrelation
    s = pd.Series(x, index=pd.date_range("2018-01-02", periods=n, freq="B", tz="America/New_York"))
    sm_t = sm.OLS(x, np.ones(n)).fit(cov_type="HAC", cov_kwds={"maxlags": 5, "use_correction": False}).tvalues[0]
    assert newey_west_t(s) == pytest.approx(sm_t, rel=1e-10)
    # with positive autocorrelation the HAC t must be smaller in magnitude than the naive t
    naive = x.mean() / (x.std(ddof=0) / math.sqrt(n))
    assert abs(newey_west_t(s)) < abs(naive)


def test_r2_newey_west_accepts_list_and_ndarray():
    x = [0.01, 0.02, -0.01, 0.03, 0.0, 0.01]
    a = newey_west_t(x, lags=2)
    assert a == pytest.approx(newey_west_t(np.array(x), lags=2))
    assert a == pytest.approx(ref_newey_west_t(np.array(x), 2), rel=1e-10)


# --------------------------------------------------------------------------- vol_target round 2
def test_r2_vol_target_nan_in_window_propagates_exactly_lookback_days():
    r = rand_daily(2, n=150)
    r.iloc[90] = np.nan
    got = vol_target(r, lookback=20)
    exp = ref_vol_target(r.values, lookback=20)
    np.testing.assert_allclose(got.values, exp, rtol=1e-10, equal_nan=True)
    assert got.iloc[91:111].isna().all() and got.iloc[111:].notna().all()
    assert got.iloc[90] == pytest.approx(exp[90])        # day 90's OWN NaN does not affect scale_90


@pytest.mark.parametrize("seed", SEEDS[:3])
def test_r2_vol_target_scale_equivariance(seed):
    """Doubling the returns halves the (uncapped) scale factor."""
    r = rand_daily(seed, n=200)
    a = vol_target(r, cap=1e9)
    b = vol_target(2.0 * r, cap=1e9)
    np.testing.assert_allclose(b.dropna().values, a.dropna().values / 2.0, rtol=1e-10)


def test_r2_vol_target_annualizes_with_252():
    """vol_target hard-codes sqrt(252) (spec: daily series); check the convention explicitly."""
    r = rand_daily(4, n=80)
    s = vol_target(r, target=0.10, lookback=60, cap=1e9)
    vol = r.iloc[:60].std(ddof=1) * math.sqrt(252)
    assert s.iloc[60] == pytest.approx(0.10 / vol, rel=1e-12)


# --------------------------------------------------------------------------- END-TO-END capacity_curve on the real engine
E2E_SYMS = {"AAA": (60.0, 1.5e7), "BBB": (140.0, 2.5e7), "HHH": (35.0, 1.0e7)}   # start px, dollar volume


def _e2e_store(minute=None):
    """minute: optional {sym: 1-minute bars} (round 3 uses it to force a leg_fill_mismatch);
    default {} -> no minute data at all, so every leg uses the daily-open fallback together."""
    days = trading_days("2023-01-03", "2025-04-30")
    rng = np.random.default_rng(123)
    rows = []
    for sym, (px, dv) in E2E_SYMS.items():
        for d in days:
            open_px = px * (1 + rng.normal(0, 0.004))
            px = open_px * (1 + rng.normal(0.0002, 0.015))
            rows.append({"date": d, "ticker": sym, "open": open_px, "high": max(open_px, px),
                         "low": min(open_px, px), "close": px, "adj_close": px,
                         "volume": dv / px, "dollar_volume": dv})
    return PriceStore(daily=pd.DataFrame(rows), minute=minute or {})   # a dict -> never reads disk


def _e2e_trades():
    rng = np.random.default_rng(7)
    out = []
    # monthly trades 2023-04 .. 2025-02; the 2025-01 / 2025-02 ones are HOLDOUT and must be dropped
    for month in pd.period_range("2023-04", "2025-02", freq="M"):
        d = next_trading_day(month.start_time, include_self=True)
        info = pd.Timestamp(d.strftime("%Y-%m-%d") + " 08:00", tz="America/New_York")
        out.append(Trade(sleeve="T", signal_month=str(month), info_ts=info,
                         exit_rule=("hold_days", 8), weight=float(rng.choice([-1.5, -1.0, 0.5, 1.0, 2.0]))))
    return out


@pytest.fixture(scope="module")
def e2e():
    return _e2e_store(), _e2e_trades(), LegSpec(long_basket=["AAA", "BBB"], hedge=["HHH"], hedge_mode="dollar")


NOTIONALS = [1e5, 1e6, 1e7, 5e7]


def test_r2_e2e_capacity_curve_matches_summarize_and_excludes_holdout(e2e):
    store, trades, legs = e2e
    cm = CostModel()
    df = capacity_curve(lambda n: run_trades(trades, legs, store, cm, base_notional=n, sample="dev"),
                        notionals=NOTIONALS)
    assert list(df["notional"]) == NOTIONALS
    n_dev = sum(1 for t in trades if t.info_ts.tz_localize(None) <= pd.Timestamp("2024-12-31 23:59"))
    assert n_dev == len(trades) - 2
    assert (df["n_trades"] == n_dev).all()               # 2025 entries never reach the metrics
    for i, n in enumerate(NOTIONALS):
        res = run_trades(trades, legs, store, cm, base_notional=n, sample="dev")
        assert (pd.to_datetime(res.trades["d0"]) <= pd.Timestamp("2024-12-31")).all()
        ok = res.trades["skipped_reason"] == ""
        tr = res.trades.loc[ok, "net_ret"].astype(float).values
        dr = res.daily["net_ret"].astype(float).values
        ann_ret, ann_vol, sharpe = ref_daily_stats(dr)
        assert df.loc[i, "sharpe"] == pytest.approx(sharpe, rel=1e-10)
        assert df.loc[i, "ann_return"] == pytest.approx(ann_ret, rel=1e-10)
        assert df.loc[i, "max_drawdown"] == pytest.approx(ref_max_dd_dollar_loop(dr), rel=1e-10, abs=1e-15)
        k, hit, mean, tstat, _ = ref_trade_stats(tr)
        assert df.loc[i, "mean_trade"] == pytest.approx(mean, rel=1e-10)
        assert df.loc[i, "trade_t_stat"] == pytest.approx(tstat, rel=1e-10)
        assert df.loc[i, "hit_rate"] == pytest.approx(hit)
        # exposure_share (nonzero-return days) agrees with the engine's own exposure column here
        assert df.loc[i, "exposure_share"] == pytest.approx((res.daily["exposure"] > 0).mean())
    # impact grows with size -> net mean trade and net ann_return strictly fall with notional
    assert df["mean_trade"].is_monotonic_decreasing and df["mean_trade"].is_unique
    assert df["ann_return"].is_monotonic_decreasing


def test_r2_e2e_gross_capacity_is_size_invariant(e2e):
    store, trades, legs = e2e
    df = capacity_curve(lambda n: run_trades(trades, legs, store, CostModel.zero(), base_notional=n, sample="dev"),
                        notionals=NOTIONALS)
    for col in ("sharpe", "ann_return", "ann_vol", "max_drawdown", "mean_trade", "trade_t_stat", "hit_rate"):
        np.testing.assert_allclose(df[col].values, df[col].iloc[0], rtol=1e-9, err_msg=col)


def test_r2_e2e_capacity_curve_propagates_holdout_guard(e2e, monkeypatch):
    store, trades, legs = e2e
    monkeypatch.delenv("RUN_HOLDOUT", raising=False)
    for sample in ("all", "holdout"):
        with pytest.raises(PermissionError):
            capacity_curve(lambda n: run_trades(trades, legs, store, CostModel(), base_notional=n, sample=sample),
                           notionals=[1e6])


# =========================================================================== ROUND 3 (first tester round after the OWNER DECISIONS, lens: metrics)
# notes/ENGINE_SPEC.md "OWNER DECISIONS on engine edge cases" (binding). The metrics-relevant ones:
#   #1 "default to trade doesn't go thru": a trade whose legs can't all fill at the same moment is
#      skipped (skipped_reason="leg_fill_mismatch"). It must NOT reach any metric (n_trades, hit
#      rate, Sharpe, drawdown) and must NOT stretch the daily calendar with extra flat days.
#   #5 "if its 0 weight why is it a trade": weight-0 signals are skipped ("zero_weight"), with the
#      same requirement: invisible to every metric.
# Plus stricter degenerate-series checks (a constant series -> NaN exactly, never ~1e16 and not inf).
from src.lib.engine import TRADE_COLUMNS  # noqa: E402


def _metrics_equal(a: pd.DataFrame, b: pd.DataFrame):
    """Every column of two capacity_curve tables agrees (NaN counts as equal to NaN)."""
    assert list(a.columns) == list(b.columns)
    for col in a.columns:
        np.testing.assert_allclose(a[col].astype(float).values, b[col].astype(float).values,
                                   rtol=1e-12, atol=0, equal_nan=True, err_msg=col)


def _zero_weight_trades():
    """Weight-0 (and -0.0) signals placed BEFORE the first real trade, in the middle, and late in the
    dev window. If one leaked into the daily calendar it would add flat days and change Sharpe and
    exposure_share. If one leaked into the trade list it would change n_trades and hit_rate."""
    out = []
    for info, w in (("2023-01-10 08:00", 0.0), ("2023-11-15 08:00", -0.0), ("2024-12-20 08:00", 0.0)):
        out.append(Trade(sleeve="T", signal_month=info[:7], info_ts=pd.Timestamp(info, tz="America/New_York"),
                         exit_rule=("hold_days", 8), weight=w))
    return out


@pytest.mark.parametrize("cost_zero", [False, True])
def test_r3_zero_weight_trades_are_invisible_to_metrics(e2e, cost_zero):
    """OWNER DECISION #5. Adding weight-0 trades must leave every metric unchanged."""
    store, trades, legs = e2e
    cm = CostModel.zero() if cost_zero else CostModel()
    base = capacity_curve(lambda n: run_trades(trades, legs, store, cm, base_notional=n, sample="dev"),
                          notionals=NOTIONALS)
    with_zero = trades + _zero_weight_trades()
    got = capacity_curve(lambda n: run_trades(with_zero, legs, store, cm, base_notional=n, sample="dev"),
                         notionals=NOTIONALS)
    _metrics_equal(base, got)

    res0 = run_trades(trades, legs, store, cm, base_notional=1e6, sample="dev")
    res1 = run_trades(with_zero, legs, store, cm, base_notional=1e6, sample="dev")
    # the daily calendar is NOT stretched back to the 2023-01-10 zero-weight "trade"
    assert res1.daily.index.equals(res0.daily.index)
    pd.testing.assert_frame_equal(res1.daily, res0.daily)
    # the three zero-weight rows are recorded (audit trail) but carry no P&L at all
    zw = res1.trades[res1.trades["skipped_reason"] == "zero_weight"]
    assert len(zw) == 3
    assert zw["net_ret"].isna().all() and zw["gross_ret"].isna().all() and zw["cost_ret"].isna().all()
    # hit rate / n_trades denominator = filled trades only (independent recount)
    ok = res1.trades["skipped_reason"] == ""
    k, hit, _mean, _, _ = ref_trade_stats(res1.trades.loc[ok, "net_ret"].astype(float).values)
    m = summarize(res1.daily["net_ret"], res1.trades.loc[ok, "net_ret"])
    assert m["n_trades"] == k == len(trades) - 2      # 2 holdout trades dropped, 3 zero-weight skipped
    assert m["hit_rate"] == pytest.approx(hit, rel=1e-12)


def test_r3_only_zero_weight_trades_give_empty_metrics(e2e):
    """A run made ONLY of weight-0 signals has no trades and no daily rows -> NaN metrics, n_trades 0."""
    store, _trades, legs = e2e
    df = capacity_curve(lambda n: run_trades(_zero_weight_trades(), legs, store, CostModel(),
                                             base_notional=n, sample="dev"), notionals=[1e6])
    assert df.loc[0, "n_trades"] == 0
    for k in ("sharpe", "ann_return", "max_drawdown", "calmar", "hit_rate", "trade_t_stat"):
        assert np.isnan(df.loc[0, k]), k


def _intraday_bars(day, start="09:30", n=61, base=60.0):
    """Synthetic RTH 1-minute bars for ONE symbol on ONE day (same columns as the parquet files)."""
    ts = pd.date_range(pd.Timestamp(f"{day} {start}", tz="America/New_York"), periods=n, freq="1min")
    opens = [base + 0.01 * i for i in range(n)]
    return pd.DataFrame({"ts": ts, "open": opens, "high": opens, "low": opens, "close": opens,
                         "volume": 1000, "rth": True})


def test_r3_leg_fill_mismatch_trades_are_invisible_to_metrics(e2e):
    """OWNER DECISION #1 ("default to trade doesn't go thru"). AAA gets 1-minute bars on two days;
    BBB/HHH have none. A 10:00 intraday signal on those days fills AAA at 10:00 via '1m', while
    BBB/HHH would fall back to the NEXT session's open, so the legs disagree and the whole trade is
    skipped. The first such day (2023-02-15) is BEFORE the first real trade, so a leak would stretch
    the daily calendar. The second sits mid-sample. Metrics must equal the run without those trades."""
    store, trades, legs = e2e
    store_m = _e2e_store(minute={"AAA": pd.concat([_intraday_bars("2023-02-15"), _intraday_bars("2024-06-12")],
                                                  ignore_index=True)})
    bad = [Trade(sleeve="T", signal_month=d[:7], info_ts=pd.Timestamp(f"{d} 10:00", tz="America/New_York"),
                 exit_rule=("hold_days", 8), weight=1.0) for d in ("2023-02-15", "2024-06-12")]
    cm = CostModel()
    res = run_trades(trades + bad, legs, store_m, cm, base_notional=1e6, sample="dev")
    mism = res.trades[res.trades["skipped_reason"] == "leg_fill_mismatch"]
    assert len(mism) == 2, res.trades["skipped_reason"].value_counts()
    assert mism["net_ret"].isna().all()
    # the real (08:00, all-daily-open) trades fill exactly as with the minute-free store
    base = run_trades(trades, legs, store, cm, base_notional=1e6, sample="dev")
    assert res.daily.index.equals(base.daily.index)
    pd.testing.assert_frame_equal(res.daily, base.daily, rtol=1e-12)

    got = capacity_curve(lambda n: run_trades(trades + bad, legs, store_m, cm, base_notional=n, sample="dev"),
                         notionals=NOTIONALS)
    exp = capacity_curve(lambda n: run_trades(trades, legs, store, cm, base_notional=n, sample="dev"),
                         notionals=NOTIONALS)
    _metrics_equal(exp, got)
    assert (got["n_trades"] == len(trades) - 2).all()


def test_r3_trades_table_columns_stable():
    """capacity_curve relies on the engine's 'net_ret' and 'skipped_reason' columns (public API)."""
    assert "net_ret" in TRADE_COLUMNS and "skipped_reason" in TRADE_COLUMNS


# --------------------------------------------------------------------------- degenerate series: NaN, not 1e16
CONST_LEVELS = [0.001, -0.002, 1e-6, 0.1 + 0.2, 1.0 / 3.0, 0.5, 100.0]


@pytest.mark.parametrize("v", CONST_LEVELS)
@pytest.mark.parametrize("n", [2, 3, 7, 100, 1000])
def test_r3_constant_series_strictly_nan(v, n):
    """A constant series has std 0, so Sharpe and the t-stats are UNDEFINED -> exactly NaN (stricter
    than round 1, which also accepted inf). Levels like 0.1+0.2 and 1/3 make pandas' std come out
    as float noise (~1e-17) instead of exactly 0 -- the case that used to give ~1e16."""
    s = pd.Series([v] * n)
    with np.errstate(over="ignore"):
        m = summarize(s, s)
    for k in ("sharpe", "trade_t_stat", "trade_sharpe_ann"):
        assert np.isnan(m[k]), (k, m[k])
    assert np.isnan(newey_west_t(s))
    assert np.isnan(newey_west_t(s, lags=0))
    assert m["hit_rate"] == (1.0 if v > 0 else 0.0)
    assert m["mean_trade"] == pytest.approx(v, rel=1e-12)


def test_r3_constant_after_nan_drop_is_nan():
    s = pd.Series([np.nan, 1 / 3, np.nan, 1 / 3, 1 / 3, np.nan])
    m = summarize(s, s)
    assert np.isnan(m["sharpe"]) and np.isnan(m["trade_t_stat"]) and np.isnan(newey_west_t(s))


def test_r3_zero_series_drawdown_calmar():
    m = summarize(pd.Series([0.0] * 252))
    assert m["max_drawdown"] == 0.0 and np.isnan(m["calmar"]) and np.isnan(m["sharpe"])
    assert m["exposure_share"] == 0.0


@pytest.mark.parametrize("bump", [1e-4, 1e-6])
def test_r3_degenerate_guard_does_not_fire_on_real_small_variance(bump):
    """Near-constant but genuinely varying: the NaN guard must NOT fire, and the values must match
    the independent formulas and statsmodels HAC."""
    x = np.array([0.001] * 99 + [0.001 + bump])
    s = pd.Series(x)
    m = summarize(s, s)
    _, _, sharpe = ref_daily_stats(x)
    assert np.isfinite(m["sharpe"]) and m["sharpe"] == pytest.approx(sharpe, rel=1e-8)
    assert m["trade_t_stat"] == pytest.approx(ref_trade_stats(x)[3], rel=1e-8)
    for lags in (0, 5):
        sm_t = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags}).tvalues[0]
        assert newey_west_t(s, lags=lags) == pytest.approx(sm_t, rel=1e-8)


@pytest.mark.parametrize("v", [0.0, 0.001, 1.0 / 3.0, -0.02])
def test_r3_vol_target_constant_window_is_exactly_cap(v):
    """Zero realized vol (including float-noise std) -> scale is the cap, never inf or 1e16."""
    s = vol_target(pd.Series([v] * 80), target=0.10, lookback=60, cap=5.0)
    assert s.iloc[:60].isna().all()
    assert (s.iloc[60:] == 5.0).all()


# --------------------------------------------------------------------------- vol_target lag, many t
@pytest.mark.parametrize("seed", SEEDS[:2])
def test_r3_vol_target_scale_t_never_depends_on_r_t_or_later(seed):
    """For many t: replace r_t .. r_end with garbage. scale_0 .. scale_t must not move at all."""
    r = rand_daily(seed, n=160)
    base = vol_target(r, lookback=30)
    rng = np.random.default_rng(seed)
    for t in rng.choice(np.arange(30, 160), 15, replace=False):
        r2 = r.copy()
        r2.iloc[t:] = rng.normal(0, 0.2, len(r2) - t)
        got = vol_target(r2, lookback=30)
        pd.testing.assert_series_equal(got.iloc[:t + 1], base.iloc[:t + 1])


# --------------------------------------------------------------------------- MDD / Calmar on real engine output
def test_r3_e2e_mdd_and_calmar_vs_dollar_loop_long_and_short(e2e):
    """Same trades, all long then all short: MDD must match the dollar-account reference (which
    counts a first-session loss from the starting capital) and Calmar = ann_return / |MDD|."""
    store, trades, legs = e2e
    for w in (-1.0, 1.0):
        flipped = [Trade(t.sleeve, t.signal_month, t.info_ts, t.exit_rule, w) for t in trades]
        res = run_trades(flipped, legs, store, CostModel(), base_notional=1e6, sample="dev")
        dr = res.daily["net_ret"].astype(float)
        m = summarize(dr)
        mdd = ref_max_dd_dollar_loop(dr.values)
        assert m["max_drawdown"] == pytest.approx(mdd, rel=1e-10, abs=1e-15)
        assert m["calmar"] == pytest.approx(dr.mean() * 252 / abs(mdd), rel=1e-10)
        if dr.iloc[0] < 0:
            assert drawdown_series(dr).iloc[0] == pytest.approx(dr.iloc[0], rel=1e-12)


# --------------------------------------------------------------------------- spec item 6
# FIXED (round 3): run_trades(sample="dev") now drops any trade whose exit spills past DEV_END
# (skipped_reason="straddles_holdout"), so its January-2025 P&L never reaches a dev result.
def test_r3_dev_metrics_contain_no_holdout_sessions(e2e):
    store, trades, legs = e2e
    late = Trade(sleeve="T", signal_month="2024-12", exit_rule=("hold_days", 5), weight=1.0,
                 info_ts=pd.Timestamp("2024-12-26 08:00", tz="America/New_York"))
    res = run_trades(trades + [late], legs, store, CostModel(), base_notional=1e6, sample="dev")
    assert res.daily.index.max() <= pd.Timestamp("2024-12-31")
    row = res.trades[res.trades["info_ts"] == late.info_ts]
    assert row.empty or (row["skipped_reason"] == "straddles_holdout").all()


# --------------------------------------------------------------------------- ROUND 6: scale-invariant degenerate guard
@pytest.mark.parametrize("scale", [1e-11, 1e-6, 1e2, 1e3])   # (>= 1e4 overflows the equity cumprod, nothing to do with the guard)
def test_round6_sharpe_and_t_stats_do_not_depend_on_the_unit_of_the_returns(scale):
    """The old _std_is_zero used an ABSOLUTE 1e-12 floor, so summarize(1e-11 * r) called a genuinely
    varying series 'constant' (Sharpe NaN) while summarize(r) gave a number. Sharpe / t-stats are
    ratios: multiplying every return by a constant must not change them."""
    r = rand_daily(11, n=200)
    base = summarize(r, r)
    scaled = summarize(scale * r, scale * r)
    for k in ("sharpe", "trade_t_stat", "trade_sharpe_ann"):
        assert np.isfinite(base[k]), k
        assert scaled[k] == pytest.approx(base[k], rel=1e-9), k
    assert scaled["hit_rate"] == base["hit_rate"]
    assert newey_west_t(scale * r) == pytest.approx(newey_west_t(r), rel=1e-9)


def test_round6_tiny_constant_series_is_still_reported_as_degenerate():
    """Scale-invariance must not re-open the float-noise hole: 100 identical 1e-11 returns have a
    std of ~1e-27 (noise), which is still 'zero' relative to their own size."""
    s = pd.Series([1e-11] * 100)
    m = summarize(s, s)
    assert np.isnan(m["sharpe"]) and np.isnan(m["trade_t_stat"]) and np.isnan(newey_west_t(s))
    assert np.isnan(summarize(pd.Series([0.0] * 100))["sharpe"])
