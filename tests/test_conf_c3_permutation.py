"""
tests/test_conf_c3_permutation.py -- tests for src/conf_c3_permutation.py (CONFIDENCE PACK item C3)
and for the shared machinery that C2 (src/conf_c2_placebo.py) and C4 (src/conf_c4_consistency.py) import.

All SYNTHETIC: nothing here reads a real results file, real signal or real price. Four kinds of check:

  1. Hand-worked formulas: the (1 + count) / (B + 1) p-value (ties, NaN draws, bounds), the Sharpe from
     running sums vs pandas / src.lib.metrics.summarize, the t statistic vs scipy, the permutation
     generator (every row is a permutation; masked positions stay put; seeded).
  2. The PathCache algebra on random arrays: the Sharpe of ANY weight vector from the Gram matrices
     equals the brute-force Sharpe of the summed daily series; chunking does not matter.
  3. The claim that makes 10,000 permutations cheap AND exact: cached unit paths re-weighted to new
     weights reproduce what the REAL engine (src.lib.engine.run_trades, with the real CostModel) books
     for those weights -- dollar hedge, beta hedge, no hedge, overlapping trades, sign flips, sizes from
     0.05 to 2 -- so there is no cost approximation to apologise for.
  4. Statistical behaviour of the test: a planted signal gives the smallest possible p, pure noise gives
     p-values that are (conservatively) uniform, results are seeded, and main() runs end to end on a
     synthetic backend (outputs to tmp_path, run-log calls recorded not performed).

The helpers at the top (make_world, make_backend ...) are reused by tests/test_conf_c2_placebo.py and
tests/test_conf_c4_consistency.py.

Run:  python -m pytest tests/test_conf_c3_permutation.py -q
"""
from __future__ import annotations

import dataclasses
import math
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src import conf_c3_permutation as c3
from src.config import TZ
from src.lib import calendar as cal
from src.lib.costs import CostModel
from src.lib.engine import LegSpec, Trade, run_trades
from src.lib.metrics import summarize
from src.lib.prices import PriceStore

@pytest.fixture(autouse=True, scope="module")
def _few_blas_threads():
    """The matrices here are tiny; a 12-thread BLAS pool only spins and burns the shared machine's CPU."""
    with c3.limit_threads():
        yield


def test_limit_threads_caps_the_blas_pool_and_restores_it():
    from threadpoolctl import threadpool_info
    blas = ("openblas", "mkl", "blis")
    before = [lib["num_threads"] for lib in threadpool_info() if lib["internal_api"] in blas]
    assert all(n <= c3.BLAS_THREADS for n in before)                    # the module fixture already caps the pool
    with c3.limit_threads(1):
        assert all(lib["num_threads"] == 1 for lib in threadpool_info() if lib["internal_api"] in blas)
    assert [lib["num_threads"] for lib in threadpool_info() if lib["internal_api"] in blas] == before     # restored
    assert c3.BLAS_THREADS == 2


# =================================================================================================
# Synthetic world (shared with the C2 / C4 test files)
# =================================================================================================
SYMS = {"AAA": 40.0, "BBB": 95.0, "HHH": 45.0, "KKK": 60.0, "SPY": 420.0, "XXX": 30.0, "YYY": 55.0}


def make_daily(seed: int = 7, start: str = "2021-01-04", end: str = "2023-12-29", syms=None) -> pd.DataFrame:
    """Long-format daily OHLCV (PriceStore's `daily` shape): a random walk per symbol, no splits."""
    sessions = cal.trading_days(start, end)
    rng = np.random.default_rng(seed)
    frames = []
    for sym, p0 in (syms or SYMS).items():
        close = p0 * np.cumprod(1 + rng.normal(0.0003, 0.02, len(sessions)))
        open_ = np.r_[p0, close[:-1]]
        vol = rng.integers(200_000, 400_000, len(sessions)).astype(float)
        frames.append(pd.DataFrame({
            "date": sessions, "ticker": sym, "open": open_, "high": np.maximum(open_, close),
            "low": np.minimum(open_, close), "close": close, "adj_close": close,
            "volume": vol, "dollar_volume": vol * close}))
    return pd.concat(frames, ignore_index=True)


def make_trades(weights, first_month: str = "2022-02", hold_sessions: int = 6, sleeve: str = "T") -> list:
    """One trade per month: info 17:00 ET on the 20th (next session if not one) -> daily-open fill the
    next session; exit `hold_sessions` sessions later. Weight 0 / NaN entries are skipped (no trade)."""
    trades = []
    months = pd.period_range(first_month, periods=len(weights), freq="M")
    for m, w in zip(months, weights):
        if w == 0 or not np.isfinite(w):
            continue
        day = cal.next_trading_day(pd.Timestamp(year=m.year, month=m.month, day=20), include_self=True)
        info = pd.Timestamp(year=day.year, month=day.month, day=day.day, hour=17, tz=TZ)
        exit_day = cal.shift_trading_days(cal.next_trading_day(day), hold_sessions)
        trades.append(Trade(sleeve=sleeve, signal_month=str(m), info_ts=info,
                            exit_rule=("close_on", exit_day), weight=float(w)))
    return trades


def cost_model() -> CostModel:
    # ADV of ~$10M against notionals of $50k-$1M makes the square-root impact term matter (tens of bp).
    return CostModel(fee_bps=1.0, default_half_spread_bps=3.0, impact_k=0.7, borrow_annual=0.005)


def make_backend(hedge=("HHH", "KKK"), mode: str = "dollar", weights=None, sleeve: str = "A",
                 hold_sessions: int = 6, seed: int = 7, z=None, prices=None, first_month: str = "2022-02",
                 n_months: int = 18):
    """A c3.Backend over the synthetic world. Config 'S' is the sleeve under test. For sleeve 'A'/'B'
    the trades carry md['w'] as weights; for sleeve 'C' md['z'] is thresholded at params['threshold_k']
    (default 1.0) -> +1 / -1 / no trade, so the pool builder (threshold_k = 0) prices every month."""
    rng = np.random.default_rng(1)
    T = n_months
    if weights is None:
        weights = rng.choice([-1, 1], T) * rng.uniform(0.1, 2.0, T)
    weights = np.asarray(weights, dtype=float)
    md = pd.DataFrame({"month": [str(m) for m in pd.period_range(first_month, periods=len(weights), freq="M")],
                       "w": weights})
    if z is not None:
        md["z"] = np.asarray(z, dtype=float)

    def build_trades(cfg, md_):
        if cfg["sleeve"] == "C":
            k = cfg.get("build_kwargs", {}).get("params", {}).get("threshold_k", 1.0)
            w = np.where(md_["z"] < -k, 1.0, np.where(md_["z"] > k, -1.0, 0.0))
        else:
            w = md_["w"].to_numpy()
        return make_trades(w, first_month=md_["month"].iloc[0], hold_sessions=hold_sessions, sleeve=cfg["sleeve"])

    def build_legs(cfg):
        return LegSpec(long_basket=["AAA", "BBB"], hedge=list(cfg["hedge"]), hedge_mode=cfg["hedge_mode"])

    cfg = {"name": "S", "sleeve": sleeve, "primary": True, "build_kwargs": {}, "hedge": list(hedge), "hedge_mode": mode}
    store = prices if prices is not None else PriceStore(daily=make_daily(seed), minute={})
    return c3.Backend(configs={"S": cfg}, md=md, build_trades=build_trades, build_legs=build_legs,
                      run_trades=run_trades, prices=store, cost_model=cost_model(), trading_days=cal.trading_days)


# =================================================================================================
# 1. Formulas
# =================================================================================================
def test_mc_pvalue_hand_worked():
    null = [0, 1, 2, 3, 4, 5]
    # observed 3: draws >= 3 are {3,4,5} -> (1 + 3) / (6 + 1)
    assert c3.mc_pvalue(null, 3.0) == pytest.approx(4 / 7)
    # beaten by none -> only the +1 term: 1 / (B + 1), never zero
    assert c3.mc_pvalue(null, 99.0) == pytest.approx(1 / 7)
    # beaten by all -> (1 + B) / (B + 1) = 1
    assert c3.mc_pvalue(null, -1.0) == pytest.approx(1.0)
    # a tie counts as 'at least as good' (against the signal)
    assert c3.mc_pvalue(null, 5.0) == pytest.approx(2 / 7)


def test_mc_pvalue_ties_within_tolerance_and_nan_draws():
    # float noise of 1e-13 must not turn a tie into a win
    assert c3.mc_pvalue([1.0 + 1e-13, 0.0, 0.0, 0.0], 1.0) == pytest.approx(2 / 5)
    assert c3.mc_pvalue([1.0 - 1e-13, 0.0, 0.0, 0.0], 1.0) == pytest.approx(2 / 5)
    # a NaN draw is never >= anything but still counts in B
    assert c3.mc_pvalue([np.nan, 2.0, 0.0], 1.0) == pytest.approx((1 + 1) / (3 + 1))
    # a NaN observation has no p-value
    assert math.isnan(c3.mc_pvalue([0.0, 1.0], float("nan")))


def test_mc_pvalue_is_never_below_one_over_b_plus_one_and_matches_formula_on_random_draws():
    rng = np.random.default_rng(0)
    for _ in range(50):
        null = rng.normal(size=int(rng.integers(5, 200)))
        obs = float(rng.normal())
        expected = (1 + np.sum(null >= obs)) / (len(null) + 1)
        assert c3.mc_pvalue(null, obs) == pytest.approx(expected)
        assert c3.mc_pvalue(null, obs) >= 1 / (len(null) + 1)


def test_sharpe_ratio_matches_pandas_and_the_project_metrics():
    rng = np.random.default_rng(3)
    r = rng.normal(0.0004, 0.01, 500)
    r[rng.random(500) < 0.6] = 0.0                    # flat days, as in a sleeve's daily series
    ref = r.mean() / pd.Series(r).std(ddof=1) * math.sqrt(252)
    assert c3.sharpe_ratio(r) == pytest.approx(ref, rel=1e-12)
    assert c3.sharpe_ratio(r) == pytest.approx(summarize(pd.Series(r))["sharpe"], rel=1e-12)
    # constant / empty / one point -> NaN, like metrics.summarize
    assert math.isnan(c3.sharpe_ratio(np.full(50, 0.001)))
    assert math.isnan(c3.sharpe_ratio(np.zeros(50)))
    assert math.isnan(c3.sharpe_ratio([0.01]))


def test_sharpe_from_moments_matches_sharpe_ratio_row_by_row():
    rng = np.random.default_rng(4)
    R = rng.normal(0.0003, 0.01, (7, 300))
    got = c3.sharpe_from_moments(R.sum(axis=1), (R ** 2).sum(axis=1), R.shape[1])
    want = [c3.sharpe_ratio(row) for row in R]
    assert got == pytest.approx(want, rel=1e-10)
    # zero-variance rows are NaN, others unaffected
    R[2] = 0.002
    got = c3.sharpe_from_moments(R.sum(axis=1), (R ** 2).sum(axis=1), R.shape[1])
    assert math.isnan(got[2]) and np.isfinite(got[[0, 1, 3]]).all()


def test_t_stat_matches_scipy():
    rng = np.random.default_rng(5)
    x = rng.normal(0.002, 0.01, 40)
    assert c3.t_stat(x) == pytest.approx(stats.ttest_1samp(x, 0.0).statistic, rel=1e-12)
    assert math.isnan(c3.t_stat([0.1]))
    assert math.isnan(c3.t_stat([0.1, 0.1, 0.1]))
    assert c3.t_stat([0.1, np.nan, 0.3, 0.2]) == pytest.approx(stats.ttest_1samp([0.1, 0.3, 0.2], 0.0).statistic)


def test_permute_weights_rows_are_permutations_and_seeded():
    w = np.array([1.5, -0.4, 0.0, 2.0, -1.0, 0.7])
    P = c3.permute_weights(w, 500, np.random.default_rng(1))
    assert P.shape == (500, 6)
    assert all(sorted(row) == sorted(w) for row in P)
    assert len({tuple(row) for row in P}) > 100                       # genuinely different shuffles
    P2 = c3.permute_weights(w, 500, np.random.default_rng(1))
    assert np.array_equal(P, P2)                                      # same seed -> same shuffles
    assert not np.array_equal(P, c3.permute_weights(w, 500, np.random.default_rng(2)))


def test_permute_weights_every_value_lands_in_every_position_equally_often():
    w = np.array([1.0, 2.0, 3.0, 4.0])
    P = c3.permute_weights(w, 40_000, np.random.default_rng(9))
    for pos in range(4):
        shares = np.array([(P[:, pos] == v).mean() for v in w])
        assert shares == pytest.approx([0.25] * 4, abs=0.01)


def test_permute_weights_mask_keeps_unmasked_positions():
    w = np.array([0.0, 1.0, -1.0, 0.0, 1.0, 0.0, -1.0])
    mask = w != 0
    P = c3.permute_weights(w, 300, np.random.default_rng(3), mask)
    assert (P[:, ~mask] == 0).all()                                   # the flat months stay flat
    assert all(sorted(row[mask]) == sorted(w[mask]) for row in P)
    assert len({tuple(row) for row in P}) > 1
    # a mask with a single position cannot shuffle anything
    only_one = np.array([False, True, False, False, False, False, False])
    P1 = c3.permute_weights(w, 5, np.random.default_rng(3), only_one)
    assert (P1 == w).all()


# =================================================================================================
# 2. PathCache algebra on random arrays
# =================================================================================================
def random_cache(T: int = 9, N: int = 70, seed: int = 0) -> c3.PathCache:
    """A PathCache built from random but properly signed paths: costs <= 0, gross at -1 = -gross at +1."""
    rng = np.random.default_rng(seed)
    U = np.zeros((T, N))
    Fp, Fm, Mp, Mm = (np.zeros((T, N)) for _ in range(4))
    for i in range(T):
        a = int(rng.integers(0, N - 8))
        b = a + int(rng.integers(3, 8))                                # trade i lives on days a..b
        U[i, a:b + 1] = rng.normal(0.0005, 0.01, b - a + 1)
        for arr, scale in ((Fp, 3e-4), (Fm, 3.2e-4), (Mp, 2e-4), (Mm, 2e-4)):
            arr[i, a] = -abs(rng.normal(scale, scale / 4))
            arr[i, b] = -abs(rng.normal(scale, scale / 4))
    months = [str(m) for m in pd.period_range("2022-01", periods=T, freq="M")]
    days = pd.bdate_range("2022-01-03", periods=N)
    w = rng.choice([-1, 1], T) * rng.uniform(0.2, 2.0, T)
    return c3.PathCache(label="rand", months=months, obs_weights=w, days=days, gross=U, net_pos=U + Fp,
                        net_neg=-U + Fm, imp_pos=Mp, imp_neg=Mm), (U, Fp, Fm, Mp, Mm)


def brute_daily(arrays, w) -> np.ndarray:
    """Straight-from-the-definition daily net series, trade by trade."""
    U, Fp, Fm, Mp, Mm = arrays
    r = np.zeros(U.shape[1])
    for i, wi in enumerate(w):
        if wi > 0:
            r += wi * U[i] + wi * Fp[i] + wi ** 1.5 * Mp[i]
        elif wi < 0:
            m = -wi
            r += -m * U[i] + m * Fm[i] + m ** 1.5 * Mm[i]
    return r


def test_pathcache_sharpe_equals_brute_force_for_random_weights():
    cache, arrays = random_cache()
    rng = np.random.default_rng(1)
    W = np.vstack([cache.obs_weights,
                   rng.permutation(cache.obs_weights),
                   rng.choice([-1, 0, 1], cache.n_trades) * rng.uniform(0.05, 2.0, cache.n_trades),
                   np.zeros(cache.n_trades) + 0.5,
                   -np.abs(cache.obs_weights)])
    got = cache.sharpe(W)
    want = [c3.sharpe_ratio(brute_daily(arrays, w)) for w in W]
    assert got == pytest.approx(want, rel=1e-9)
    # gross version: only the unit gross paths
    got_g = cache.sharpe(W, net=False)
    want_g = [c3.sharpe_ratio(w @ arrays[0]) for w in W]
    assert got_g == pytest.approx(want_g, rel=1e-9)


def test_pathcache_daily_returns_and_trade_pnl_match_the_definition():
    cache, arrays = random_cache(seed=2)
    w = cache.obs_weights.copy()
    w[3] = 0.0
    assert cache.daily_returns(w) == pytest.approx(brute_daily(arrays, w), abs=1e-15)
    assert cache.daily_returns(w, net=False) == pytest.approx(w @ arrays[0], abs=1e-15)
    per_trade = cache.trade_pnl(w)[0]
    U, Fp, Fm, Mp, Mm = arrays
    for i in range(cache.n_trades):
        one = np.zeros(cache.n_trades)
        one[i] = w[i]
        assert per_trade[i] == pytest.approx(brute_daily(arrays, one).sum(), abs=1e-15)
    assert cache.trade_pnl(w, net=False)[0] == pytest.approx(w * U.sum(axis=1), abs=1e-15)
    assert per_trade[3] == 0.0                                          # weight 0 = not a trade


def test_pathcache_chunking_does_not_change_the_answer():
    cache, _ = random_cache(seed=3)
    W = c3.permute_weights(cache.obs_weights, 25, np.random.default_rng(0))
    assert np.array_equal(cache.sharpe(W, chunk=25), cache.sharpe(W, chunk=4))


def test_pathcache_rejects_mismatched_inputs():
    cache, arrays = random_cache()
    with pytest.raises(ValueError):
        cache.sharpe(np.ones((2, cache.n_trades + 1)))
    with pytest.raises(ValueError):
        c3.PathCache(label="x", months=cache.months[:-1], obs_weights=cache.obs_weights, days=cache.days,
                     gross=cache.gross, net_pos=cache.net_pos, net_neg=cache.net_neg, imp_pos=cache.imp_pos,
                     imp_neg=cache.imp_neg)


# =================================================================================================
# 3. The cached-path claim, against the REAL engine on synthetic prices
# =================================================================================================
def reweighted_engine_sharpe(backend, cache, w_new) -> float:
    """The real engine's Sharpe when the cache's trades are re-run with weights w_new (0 = no trade)."""
    cfg = backend.configs["S"]
    legs = backend.build_legs(cfg)
    base = {t.signal_month: t for t in backend.pool_trades("S")}
    trades = [dataclasses.replace(base[m], weight=float(w)) for m, w in zip(cache.months, w_new) if w != 0]
    res = backend.run_trades(trades, legs, backend.prices, backend.cost_model,
                             base_notional=backend.base_notional, sample="dev")
    assert (res.trades["skipped_reason"] == "").all()
    # same span convention as the cache: first pool entry .. last pool exit (zeros when flat)
    net = res.daily["net_ret"].reindex(cache.days, fill_value=0.0)
    return float(summarize(net)["sharpe"])


@pytest.mark.parametrize("hedge,mode", [(("HHH", "KKK"), "dollar"), (("SPY",), "beta"), (("HHH",), "none")])
def test_cached_paths_reproduce_the_real_engine_for_any_reweighting(hedge, mode):
    backend = make_backend(hedge=hedge, mode=mode, n_months=10)
    cache = c3.build_cache_for_config(backend, "S")
    assert cache.meta["recon_max_abs_diff"] < 1e-12                    # at the real weights
    assert cache.n_engine_calls == 4 * 10 + 1
    rng = np.random.default_rng(11)
    T = cache.n_trades
    cases = [cache.obs_weights,
             rng.permutation(cache.obs_weights),
             rng.permutation(cache.obs_weights),
             rng.choice([-1, 1], T) * rng.uniform(0.05, 2.0, T),        # new sizes AND flipped signs
             np.where(rng.random(T) < 0.3, 0.0, rng.choice([-1, 1], T) * 1.0)]   # some months flat
    for w in cases:
        assert cache.sharpe(w)[0] == pytest.approx(reweighted_engine_sharpe(backend, cache, w), abs=1e-9)


def test_cached_paths_are_exact_when_trades_overlap_in_time():
    # 30-session holds with month-spaced entries: consecutive trades overlap by ~9 sessions
    backend = make_backend(hold_sessions=30, n_months=8)
    cache = c3.build_cache_for_config(backend, "S")
    assert cache.meta["recon_max_abs_diff"] < 1e-12
    rng = np.random.default_rng(5)
    for _ in range(3):
        w = rng.permutation(cache.obs_weights)
        assert cache.sharpe(w)[0] == pytest.approx(reweighted_engine_sharpe(backend, cache, w), abs=1e-9)


def test_a_linear_cost_assumption_would_not_be_exact():
    """Why the cache keeps the impact path separate: scaling the observed net result linearly with |w|
    (the 'unit-weight net returns re-weighted' shortcut) is NOT what the engine books, because market
    impact grows as |w|**1.5. Documented here with the synthetic world's own numbers."""
    backend = make_backend(n_months=8)
    cache = c3.build_cache_for_config(backend, "S")
    w_obs = cache.obs_weights
    w_new = np.sign(w_obs) * 2.0                                       # every trade at size 2
    exact = cache.sharpe(w_new)[0]
    # shortcut: per-unit net path at the observed size, scaled by the new size
    gross_unit = cache.gross
    net_unit = np.vstack([
        (cache.net_pos[i] + cache.imp_pos[i] * math.sqrt(abs(w_obs[i]))) if w_obs[i] > 0
        else (cache.net_neg[i] + cache.imp_neg[i] * math.sqrt(abs(w_obs[i])))
        for i in range(cache.n_trades)])
    shortcut = c3.sharpe_ratio((np.abs(w_new)[:, None] * net_unit).sum(axis=0))
    assert abs(exact - shortcut) > 1e-3
    assert gross_unit.shape == net_unit.shape


def test_build_path_cache_stops_on_a_dev_boundary_breach():
    """Nothing that ends after 2024-12-31 may enter a cache (D20) -- even if an engine stand-in returned it."""
    backend = make_backend()

    class Res:
        def __init__(self, trades, daily):
            self.trades, self.daily = trades, daily

    def late_engine(trades, legs, prices, costs, base_notional=1e6, sample="dev"):
        d = cal.trading_days("2025-01-02", "2025-01-06")
        tr = pd.DataFrame({"skipped_reason": [""], "signal_month": [trades[0].signal_month]})
        w = trades[0].weight                                            # linear in the weight, like the real engine
        daily = pd.DataFrame({"gross_ret": 0.001 * w, "net_ret": 0.0009 * w}, index=d)
        return Res(tr, daily)

    backend.run_trades = late_engine
    trades = backend.pool_trades("S")[:2]
    with pytest.raises(RuntimeError, match="D20"):
        c3.build_path_cache(trades, backend.build_legs(backend.configs["S"]), backend, {})


def test_build_path_cache_drops_skipped_trades_and_records_why():
    backend = make_backend(n_months=8)
    real_run = backend.run_trades
    pool = backend.pool_trades("S")
    bad_month = pool[3].signal_month

    def picky(trades, legs, prices, costs, base_notional=1e6, sample="dev"):
        res = real_run(trades, legs, prices, costs, base_notional=base_notional, sample=sample)
        if trades[0].signal_month == bad_month:
            res.trades.loc[:, "skipped_reason"] = "leg_fill_mismatch"
        return res

    backend.run_trades = picky
    cache = c3.build_path_cache(pool, backend.build_legs(backend.configs["S"]), backend, {})
    assert bad_month not in cache.months and cache.dropped == [(bad_month, "leg_fill_mismatch")]
    assert cache.n_trades == 7 and cache.n_engine_calls == 4 * 8
    # ... but a month the sleeve really traded must never silently vanish from the pool:
    with pytest.raises(RuntimeError, match="missing from the pool"):
        c3.build_cache_for_config(backend, "S")


# =================================================================================================
# 4. Behaviour of the permutation test
# =================================================================================================
def synthetic_cache_with_signal(strength: float, seed: int, T: int = 14, N: int = 90):
    """Random daily paths where trade i's gross return mean is `strength` * its signed weight direction."""
    rng = np.random.default_rng(seed)
    w = rng.choice([-1, 1], T) * rng.uniform(0.3, 2.0, T)
    U = np.zeros((T, N))
    Fp = np.zeros((T, N))
    for i in range(T):
        a = 6 * i % (N - 6)
        U[i, a:a + 6] = rng.normal(0, 0.01, 6) + strength * np.sign(w[i]) / 6
        Fp[i, a] = Fp[i, a + 5] = -2e-4
    months = [str(m) for m in pd.period_range("2022-01", periods=T, freq="M")]
    cache = c3.PathCache(label="sig", months=months, obs_weights=w, days=pd.bdate_range("2022-01-03", periods=N),
                         gross=U, net_pos=U + Fp, net_neg=-U + Fp, imp_pos=np.zeros_like(U), imp_neg=np.zeros_like(U))
    return cache


def test_planted_signal_gets_the_smallest_possible_p_value():
    # 30 trades: a random shuffle matches every direction with probability ~1/C(30,15), so no luck involved
    cache = synthetic_cache_with_signal(strength=0.08, seed=1, T=30, N=200)
    res = c3.permutation_test(cache, n_perm=999, seed=3)
    assert res["p_value"] == pytest.approx(1 / 1000)                   # (1 + 0) / (999 + 1)
    assert res["observed"] > res["null_p99"]
    assert res["null_mean"] < res["observed"]


def test_pure_noise_gives_conservatively_uniform_p_values():
    ps = []
    for seed in range(250):
        cache = synthetic_cache_with_signal(strength=0.0, seed=seed)
        ps.append(c3.permutation_test(cache, n_perm=99, seed=seed)["p_value"])
    ps = np.array(ps)
    assert (ps <= 0.05).mean() < 0.10                                  # size ~5% (exact test), generous bound
    assert 0.4 < ps.mean() < 0.62                                      # roughly uniform on (0, 1]
    assert ps.min() >= 1 / 100


def test_permutation_test_is_seeded_and_reports_the_observed_value():
    cache = synthetic_cache_with_signal(strength=0.02, seed=4)
    a = c3.permutation_test(cache, n_perm=300, seed=11)
    b = c3.permutation_test(cache, n_perm=300, seed=11)
    c = c3.permutation_test(cache, n_perm=300, seed=12)
    assert np.array_equal(a["null"], b["null"]) and a["p_value"] == b["p_value"]
    assert not np.array_equal(a["null"], c["null"])
    assert a["observed"] == pytest.approx(cache.sharpe(cache.obs_weights)[0])
    assert a["n_perm"] == 300 and len(a["null"]) == 300


def test_permutation_domain_executed_only_leaves_flat_months_flat():
    cache = synthetic_cache_with_signal(strength=0.02, seed=5)
    cache.obs_weights = np.where(np.arange(cache.n_trades) % 3 == 0, 0.0, cache.obs_weights)   # a C20-like vector
    rng = np.random.default_rng(0)
    mask = cache.obs_weights != 0
    P = c3.permute_weights(cache.obs_weights, 50, rng, mask)
    assert (P[:, ~mask] == 0).all()
    res_all = c3.permutation_test(cache, n_perm=200, seed=1, domain="all")
    res_exec = c3.permutation_test(cache, n_perm=200, seed=1, domain="executed")
    assert res_all["observed"] == pytest.approx(res_exec["observed"])
    assert res_all["domain"] == "all" and res_exec["domain"] == "executed"
    with pytest.raises(ValueError):
        c3.permutation_test(cache, n_perm=10, domain="nonsense")


def test_gross_and_net_tests_use_the_same_shuffles():
    cache = synthetic_cache_with_signal(strength=0.03, seed=6)
    net = c3.permutation_test(cache, n_perm=200, seed=2, net=True)
    gross = c3.permutation_test(cache, n_perm=200, seed=2, net=False)
    # same seed -> same permutations; with positive costs the net null sits below the gross null
    assert net["null_mean"] < gross["null_mean"]
    assert gross["observed"] > net["observed"]


def test_threshold_sleeve_pool_prices_every_month_and_keeps_the_real_directions():
    z = np.array([-1.8, 0.3, 1.4, -0.2, 2.1, -1.3, 0.9, -0.5, 1.1, 0.1])
    backend = make_backend(sleeve="C", z=z, n_months=10)
    cache = c3.build_cache_for_config(backend, "S")
    assert cache.n_trades == 10                                         # every month is in the pool
    assert int(np.count_nonzero(cache.obs_weights)) == int((np.abs(z) > 1).sum())
    traded = cache.obs_weights != 0
    assert np.array_equal(np.sign(cache.obs_weights[traded]), np.where(z[traded] < 0, 1.0, -1.0))
    assert cache.meta["n_executed"] == int(traded.sum()) and cache.meta["recon_max_abs_diff"] < 1e-12
    # the engine span is shorter than (or equal to) the pool span
    assert cache.meta["engine_days"] <= cache.n_days
    res = c3.permutation_test(cache, n_perm=200, seed=1, domain="executed")
    assert np.isfinite(res["observed"])


# =================================================================================================
# 5. Bookkeeping: Step 3 cross-check, IC test wrapper, backend, main()
# =================================================================================================
def test_cache_builders_refuse_inconsistent_pools():
    backend = make_backend(n_months=6)
    legs = backend.build_legs(backend.configs["S"])
    real = backend.build_trades(backend.configs["S"], backend.md)
    # the same month twice
    with pytest.raises(ValueError, match="duplicate signal month"):
        c3.build_path_cache(real + real[:1], legs, backend, {})
    # a pool trade that points the other way from the real one (threshold sleeve) is a bug, not a result
    flipped = [dataclasses.replace(t, weight=-t.weight) for t in real]
    with pytest.raises(RuntimeError, match="direction differs"):
        c3.cache_for_trades(backend, "S", real, legs, pool_trades=flipped, sleeve="C")
    # a sleeve that executes nothing has no cache
    with pytest.raises(RuntimeError, match="executed no trade"):
        c3.cache_for_trades(backend, "S", [], legs, sleeve="A")


def test_null_summary_with_too_few_finite_draws():
    out = c3.null_summary(np.array([np.nan, np.nan, 1.0]))
    assert math.isnan(out["null_mean"]) and out["n_nan"] == 2
    ok = c3.null_summary(np.arange(101.0))
    assert ok["null_mean"] == pytest.approx(50.0) and ok["null_p50"] == pytest.approx(50.0)
    assert ok["null_p05"] == pytest.approx(5.0) and ok["null_p95"] == pytest.approx(95.0) and ok["null_p99"] == pytest.approx(99.0)
    assert ok["null_sd"] == pytest.approx(np.arange(101.0).std(ddof=1)) and ok["n_nan"] == 0


def test_calibration_sentence_quotes_the_measured_rates_or_says_nothing(monkeypatch):
    monkeypatch.setattr(c3, "CALIBRATION", ())
    assert c3.calibration_sentence() == ""
    monkeypatch.setattr(c3, "CALIBRATION", ((0.0, 0.055, 0.055, 0.039), (0.8, 0.149, 0.091, 0.069)))
    text = c3.calibration_sentence()
    assert "0 / 0.8" in text and "6% / 15%" in text and "4% / 7%" in text and "--calibrate" in text
    shift = c3.calibration_sentence("shift")
    assert "6% / 9%" in shift and "4% / 7%" in shift and "circular-shift" in shift and "shuffle test" not in shift
    # the sentence reaches the report's exchangeability caveat
    row = {"config": "A", "sleeve": "A", "domain": "all", "primary_test": True, "n_executed": 60, "n_pool": 60,
           "p_shift": 0.2, "p_shift_enum": 0.2, "p_shift_decision": 0.2,
           "n_pool_dropped": 0, "pool_days": 900, "engine_days": 900, "sharpe_engine": 0.6, "sharpe_net": 0.6, "n_perm": 10000,
           "seed": 42000, "null_mean": -0.3, "null_sd": 0.4, "null_p05": -0.9, "null_p50": -0.3, "null_p95": 0.4,
           "null_p99": 0.7, "p_net": 0.2, "sharpe_gross": 0.9, "p_gross": 0.1, "ic_r": 0.2, "ic_p": 0.1, "ic_backend": "python",
           "ic_error": "", "recon_max_abs_diff": 1e-17, "step3_check": "match", "step3_sharpe": 0.6, "n_engine_calls": 100,
           "seconds_cache": 1.0}
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as d:
        md = c3.write_markdown(pd.DataFrame([row]), pathlib.Path(d) / "x.md").read_text(encoding="utf-8")
    assert "6% / 15%" in md


def test_step3_crosscheck(tmp_path):
    p = tmp_path / "sleeves_net.csv"
    assert c3.step3_crosscheck("A", 0.5, 66, p)["status"].startswith("not checked")
    pd.DataFrame({"config": ["A", "A", "C20"], "cost_variant": ["gross", "net", "net"],
                  "sharpe": [0.9, 0.5, -0.1], "n_trades": [66, 66, 31]}).to_csv(p, index=False)
    assert c3.step3_crosscheck("A", 0.5, 66, p)["status"] == "match"
    assert c3.step3_crosscheck("A", 0.5 + 1e-9, 66, p)["status"] == "match"
    assert c3.step3_crosscheck("A", 0.51, 66, p)["status"].startswith("MISMATCH")
    assert c3.step3_crosscheck("A", 0.5, 65, p)["status"].startswith("MISMATCH")
    assert c3.step3_crosscheck("B_live", 0.5, 66, p)["status"].startswith("not checked")
    pd.DataFrame({"foo": [1]}).to_csv(p, index=False)
    assert c3.step3_crosscheck("A", 0.5, 66, p)["status"].startswith("not checked")


def test_ic_permtest_wrapper_detects_a_planted_correlation_or_reports_why_not():
    rng = np.random.default_rng(0)
    x = rng.normal(size=40)
    y = 0.8 * x + rng.normal(scale=0.5, size=40)
    out = c3.ic_permtest(x, y, reps=499, seed=1, backend="python")
    if out["ic_error"]:
        pytest.skip(f"src.lib.overfit not importable right now: {out['ic_error']}")
    assert out["ic_backend"] == "python"
    assert out["ic_r"] == pytest.approx(np.corrcoef(x, y)[0, 1], abs=1e-9)
    assert out["ic_p"] == pytest.approx(1 / 500)                       # the +1 rule again: (1 + 0) / (499 + 1)
    # an unusable input is reported, not raised
    bad = c3.ic_permtest([1.0, 2.0], [1.0], reps=10, seed=1, backend="python")
    assert bad["ic_error"] != "" and math.isnan(bad["ic_p"])


def test_backend_derives_the_no_impact_cost_model():
    b = make_backend()
    assert b.cost_model.impact_k == 0.7 and b.cost_model_noimpact.impact_k == 0.0
    assert b.cost_model_noimpact.fee_bps == b.cost_model.fee_bps
    assert b.cost_model_noimpact.borrow_annual == b.cost_model.borrow_annual


def test_importing_the_three_modules_does_not_import_the_other_jobs_files_or_yfinance():
    """One fresh interpreter imports C3, C2 and C4: none of them may pull in Step 2 / Step 3, the ML-trainer glue
    (src.lib.overfit) or yfinance at import time -- those load lazily, only when a run needs them."""
    code = ("import sys; import src.conf_c3_permutation, src.conf_c2_placebo, src.conf_c4_consistency; "
            "bad = [m for m in ('src.step2_sleeves', 'src.step3_costs', 'src.lib.overfit', 'yfinance') if m in sys.modules]; "
            "print('IMPORTED:' + ','.join(bad))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().endswith("IMPORTED:"), out.stdout


def test_main_dry_run_touches_nothing(capsys, tmp_path):
    class Boom:
        def __getattr__(self, name):
            raise AssertionError("dry run must not touch the backend")

    assert c3.main(["--dry-run"], backend=Boom(), out_dir=tmp_path, results_dir=tmp_path) is None
    text = capsys.readouterr().out
    assert "10,000 permutations" in text and "A, B_live, C20" in text
    assert list(tmp_path.iterdir()) == []


def test_main_end_to_end_on_a_synthetic_backend(tmp_path, monkeypatch):
    z = np.array([-1.8, 0.3, 1.4, -0.2, 2.1, -1.3, 0.9, -0.5, 1.1, 0.1, -0.9, 1.7, -1.5, 0.6])
    base = make_backend(z=z, n_months=14)
    configs = {}
    for name, sleeve in (("A", "A"), ("B_live", "B"), ("C20", "C")):
        configs[name] = {**base.configs["S"], "name": name, "sleeve": sleeve}
    backend = dataclasses.replace(base, configs=configs)
    orig = c3.ic_permtest                                               # keep the test off the C++ binary
    monkeypatch.setattr(c3, "ic_permtest", lambda x, y, reps, seed, backend="auto": orig(x, y, reps=reps, seed=seed, backend="python"))
    logged = []
    table = c3.main(["--n-perm", "400"], backend=backend, out_dir=tmp_path, results_dir=tmp_path,
                    log_run_fn=lambda **kw: logged.append(kw) or "id", sleeves_net_path=tmp_path / "none.csv")
    csv = pd.read_csv(tmp_path / "conf_c3_permutation.csv")
    assert list(csv["config"]) == ["A", "B_live", "C20", "C20"]
    assert list(csv["domain"]) == ["all", "all", "all", "executed"]
    assert csv["primary_test"].tolist() == [True, True, True, False]
    assert (csv["p_net"] >= 1 / 401).all() and (csv["p_net"] <= 1).all()
    # the circular-shift cross-check sits on the primary rows only: 3 distinct shifts of >= 6 months among 14 trades
    prim = csv[csv["primary_test"]]
    assert prim["p_shift_enum"].between(1 / 4, 1).all() and prim["p_shift"].between(1 / 1001, 1).all()
    assert (prim["p_shift_decision"] >= prim[["p_shift", "p_shift_enum"]].max(axis=1) - 1e-12).all()
    assert csv[~csv["primary_test"]]["p_shift_decision"].isna().all()
    assert (csv["recon_max_abs_diff"] < 1e-9).all()
    assert (csv["n_perm"] == 400).all() and csv["step3_check"].str.startswith("not checked").all()
    assert len(table) == 4
    md = (tmp_path / "conf_c3_permutation.md").read_text(encoding="utf-8")
    assert "## Bottom line" in md and "Phipson" in md and "North, B.V." in md and "10.2202/1544-6115.1585" in md
    assert "second domain: only the months the sleeve actually traded" in md      # the C20 executed-months table
    # run-log rows: one per primary-test row, confidence step, never primary, and NO Sharpe value logged
    assert [k["variant"] for k in logged] == ["c3_permutation_A", "c3_permutation_B_live", "c3_permutation_C20"]
    assert all(k["step"] == "confidence" and k["primary"] is False and k["sample"] == "dev" for k in logged)
    assert all("sharpe" not in k["metrics"] and set(k["metrics"]) == {"n_trades"} for k in logged)


def test_markdown_wording_follows_the_numbers(tmp_path):
    def row(config, p, sleeve, primary=True, shift=None):
        shift = p if shift is None else shift
        return {"config": config, "sleeve": sleeve, "domain": "all" if primary else "executed", "primary_test": primary,
                "p_shift": shift, "p_shift_enum": shift, "p_shift_decision": shift,
                "n_executed": 60, "n_pool": 60, "n_pool_dropped": 0, "pool_days": 900, "engine_days": 900,
                "sharpe_engine": 0.6, "sharpe_net": 0.6, "n_perm": 10000, "seed": 42000, "null_mean": -0.3, "null_sd": 0.4,
                "null_p05": -0.9, "null_p50": -0.3, "null_p95": 0.4, "null_p99": 0.7, "p_net": p, "sharpe_gross": 0.9,
                "p_gross": p / 2, "ic_r": 0.2, "ic_p": 0.1, "ic_backend": "python", "ic_error": "",
                "recon_max_abs_diff": 1e-17, "step3_check": "match", "step3_sharpe": 0.6, "n_engine_calls": 100,
                "seconds_cache": 1.0}

    none_sig = pd.DataFrame([row("A", 0.3, "A"), row("B_live", 0.5, "B"), row("C20", 0.9, "C")])
    text = c3.write_markdown(none_sig, tmp_path / "a.md", seconds=5).read_text(encoding="utf-8")
    assert "None of the three primary sleeves clears p < 0.05" in text and "does NOT show there is no edge" in text
    one_sig = pd.DataFrame([row("A", 0.01, "A"), row("B_live", 0.5, "B"), row("C20", 0.9, "C")])
    text = c3.write_markdown(one_sig, tmp_path / "b.md").read_text(encoding="utf-8")
    assert "1 of 3 primary sleeves (A) have p < 0.05" in text and "0.0167" in text
    assert "(p = 0.0100)" in text and "1.00% of 10,000 shuffles" in text
    assert "Note:" not in text                                           # shuffle and shift agree: no warning
    flipped = pd.DataFrame([row("A", 0.01, "A", shift=0.30), row("B_live", 0.5, "B"), row("C20", 0.9, "C")])
    text = c3.write_markdown(flipped, tmp_path / "c.md").read_text(encoding="utf-8")
    assert "**Note:** for A the plain shuffle gives p < 0.05 but the circular-shift cross-check does not" in text
    assert "Cross-check that keeps the signal's persistence (circular shifts): p = 0.3000" in text
