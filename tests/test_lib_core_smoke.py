"""
test_lib_core_smoke.py -- smoke test for src/lib/{costs,engine,metrics,runlog}.py.

Uses the REAL calendar.py / prices.py (data-layer modules, built in parallel by another agent --
imported here by their spec names) together with a small synthetic PriceStore built from an
injected DataFrame, so nothing here touches the real data/ files. The main engine test
hand-checks run_trades()'s dollar P&L and costs against an independently-computed reference
(not a copy of engine.py's own loop), per notes/ENGINE_SPEC.md's "tests will hand-check" note.
"""
import numpy as np
import pandas as pd
import pytest

import src.lib.runlog as runlog_mod
from src.lib.calendar import trading_days
from src.lib.costs import CostModel, load_half_spreads
from src.lib.engine import BacktestResult, LegSpec, Trade, run_trades
from src.lib.metrics import capacity_curve, drawdown_series, newey_west_t, summarize, vol_target
from src.lib.prices import PriceStore

# ---------------------------------------------------------------------------------------------
# Shared fixture: three trading sessions (Jan 2-4, 2024, back-to-back NYSE sessions) with EXACT
# returns per symbol, preceded by ~40 days of seeded-random history so PriceStore.sigma_adv has
# something to measure. adj_close == close throughout (no splits/dividends in this fixture).
# ---------------------------------------------------------------------------------------------
ENTRY_DATE = pd.Timestamp("2024-01-02")
MID_DATE = pd.Timestamp("2024-01-03")
EXIT_DATE = pd.Timestamp("2024-01-04")

R_AAA = [0.01, 0.02, -0.01]
R_BBB = [-0.02, 0.03, 0.01]
R_HHH = [0.004, -0.006, 0.002]       # the hedge leg

FILL_PX = {"AAA": 100.0, "BBB": 50.0, "HHH": 200.0}
DOLLAR_VOL = {"AAA": 20_000_000.0, "BBB": 15_000_000.0, "HHH": 30_000_000.0}
ALL_RETS = {"AAA": R_AAA, "BBB": R_BBB, "HHH": R_HHH}


def _build_daily_df() -> pd.DataFrame:
    hist_days = trading_days("2023-11-01", "2023-12-29")
    target_days = trading_days(ENTRY_DATE, EXIT_DATE)
    assert list(target_days) == [ENTRY_DATE, MID_DATE, EXIT_DATE]

    rng = np.random.default_rng(42)
    rows = []
    for sym, start_px in (("AAA", 90.0), ("BBB", 48.0), ("HHH", 190.0)):
        px = start_px
        for d in hist_days:
            px = px * (1 + rng.normal(0, 0.012))
            rows.append({"date": d, "ticker": sym, "open": px, "high": px, "low": px, "close": px,
                         "adj_close": px, "volume": 1_000_000, "dollar_volume": DOLLAR_VOL[sym]})
        fill = FILL_PX[sym]
        c0 = fill * (1 + ALL_RETS[sym][0])
        c1 = c0 * (1 + ALL_RETS[sym][1])
        c2 = c1 * (1 + ALL_RETS[sym][2])
        for d, c in zip(target_days, (c0, c1, c2)):
            open_px = fill if d == ENTRY_DATE else c
            rows.append({"date": d, "ticker": sym, "open": open_px, "high": c, "low": c, "close": c,
                         "adj_close": c, "volume": 1_000_000, "dollar_volume": DOLLAR_VOL[sym]})
    return pd.DataFrame(rows)


def _make_store() -> PriceStore:
    # minute={} (not None) so PriceStore never tries to read real parquet files from disk.
    return PriceStore(daily=_build_daily_df(), minute={})


def _entry_info_ts() -> pd.Timestamp:
    # Pre-market (before the 09:30 open), so the daily_open fallback (no minute data injected)
    # resolves to THIS session's own open -- the FILL_PX fixture values below. An info_ts AFTER
    # the open (e.g. 09:35) would correctly roll the fallback to the NEXT session's open instead
    # (PriceStore.entry_price never fills before info_ts); see notes/ENGINE_SPEC.md.
    return pd.Timestamp("2024-01-02 09:00", tz="America/New_York")


# ---------------------------------------------------------------------------------------------
# costs.py
# ---------------------------------------------------------------------------------------------
def test_cost_model_side_cost_formula():
    cm = CostModel(fee_bps=1.0, half_spread_bps={"AAA": 2.5}, default_half_spread_bps=3.0,
                    spread_mult=1.0, impact_k=0.7)
    frac = cm.side_cost("AAA", notional=500_000.0, sigma_daily=0.02, adv_dollars=10_000_000.0)
    expected = 1.0e-4 + 1.0 * 2.5e-4 + 0.7 * 0.02 * (500_000.0 / 10_000_000.0) ** 0.5
    assert frac == pytest.approx(expected)

    # missing symbol -> falls back to default_half_spread_bps
    frac2 = cm.side_cost("ZZZ", notional=500_000.0, sigma_daily=0.02, adv_dollars=10_000_000.0)
    expected2 = 1.0e-4 + 1.0 * 3.0e-4 + 0.7 * 0.02 * (500_000.0 / 10_000_000.0) ** 0.5
    assert frac2 == pytest.approx(expected2)

    # NaN sigma/ADV (e.g. not enough history yet) -> impact term is 0, not a crash
    frac3 = cm.side_cost("AAA", notional=500_000.0, sigma_daily=float("nan"), adv_dollars=float("nan"))
    assert frac3 == pytest.approx(1.0e-4 + 2.5e-4)


def test_cost_model_borrow_and_zero():
    cm = CostModel(borrow_annual=0.01)
    assert cm.borrow_cost(1_000_000.0, 365) == pytest.approx(10_000.0)
    assert cm.borrow_cost(-1_000_000.0, 365) == pytest.approx(10_000.0)  # sign of notional doesn't matter

    z = CostModel.zero()
    assert z.side_cost("AAA", 1_000_000.0, 0.02, 1e7) == 0.0
    assert z.borrow_cost(1_000_000.0, 100) == 0.0


def test_load_half_spreads(tmp_path):
    assert load_half_spreads(tmp_path / "missing.csv") == {}

    csv_path = tmp_path / "half_spread.csv"
    pd.DataFrame({"symbol": ["mgm", "WYNN"], "half_spread_bps": [2.1, 3.4]}).to_csv(csv_path, index=False)
    assert load_half_spreads(csv_path) == {"MGM": 2.1, "WYNN": 3.4}


# ---------------------------------------------------------------------------------------------
# engine.py -- main hand-checked accounting test
# ---------------------------------------------------------------------------------------------
def test_engine_dollar_hedge_trade_hand_check():
    store = _make_store()
    costs = CostModel()  # spec defaults: 1bp fee, 3bp default half-spread, impact_k 0.7, borrow 0.5%/yr
    legs = LegSpec(long_basket=["AAA", "BBB"], hedge=["HHH"], hedge_mode="dollar")
    trade = Trade(sleeve="TEST", signal_month="2024-01", info_ts=_entry_info_ts(),
                   exit_rule=("hold_days", 2), weight=1.0)

    result = run_trades([trade], legs, store, costs, base_notional=1_000_000.0, sample="dev")
    assert isinstance(result, BacktestResult)
    assert len(result.trades) == 1
    row = result.trades.iloc[0]
    assert row["skipped_reason"] == ""
    assert row["d0"] == ENTRY_DATE
    assert row["d1"] == EXIT_DATE
    assert row["fill_source"] == "daily_open"      # no minute data injected -> falls back
    assert row["hedge_ratio"] == pytest.approx(1.0)

    # --- reference gross P&L: directional_notional * (prod(1+r) - 1), computed independently ---
    def compound_pnl(directional, rets):
        total = directional
        for r in rets:
            total *= (1 + r)
        return total - directional

    pnl_aaa = compound_pnl(500_000.0, R_AAA)
    pnl_bbb = compound_pnl(500_000.0, R_BBB)
    pnl_hhh = compound_pnl(-1_000_000.0, R_HHH)   # dollar hedge: short $1,000,000 of HHH
    gross_pnl = pnl_aaa + pnl_bbb + pnl_hhh
    base_total = 1_000_000.0

    # --- reference costs: call CostModel ourselves with sigma/ADV pulled straight from the store
    # (the same values run_trades() would have used) ---
    def leg_cost(sym, notional):
        sigma, adv = store.sigma_adv(sym, ENTRY_DATE)
        frac = costs.side_cost(sym, notional, sigma, adv)
        return 2 * frac * notional  # entry + exit, same frac both times

    total_cost = leg_cost("AAA", 500_000.0) + leg_cost("BBB", 500_000.0) + leg_cost("HHH", 1_000_000.0)
    total_cost += costs.borrow_cost(1_000_000.0, (EXIT_DATE - ENTRY_DATE).days)  # HHH leg is short

    expected_gross_ret = gross_pnl / base_total
    expected_cost_ret = -total_cost / base_total
    expected_net_ret = expected_gross_ret + expected_cost_ret

    assert row["gross_ret"] == pytest.approx(expected_gross_ret, rel=1e-9)
    assert row["cost_ret"] == pytest.approx(expected_cost_ret, rel=1e-9)
    assert row["net_ret"] == pytest.approx(expected_net_ret, rel=1e-9)
    assert row["basket_ret"] == pytest.approx((pnl_aaa + pnl_bbb) / base_total, rel=1e-9)
    assert row["hedge_ret"] == pytest.approx(pnl_hhh / base_total, rel=1e-9)

    # --- daily table: independent day-by-day cross-check ---
    def daily_pnls(directional, rets):
        out, prev = [], directional
        for r in rets:
            out.append(prev * r)
            prev *= (1 + r)
        return out

    aaa_days = daily_pnls(500_000.0, R_AAA)
    bbb_days = daily_pnls(500_000.0, R_BBB)
    hhh_days = daily_pnls(-1_000_000.0, R_HHH)
    dates = [ENTRY_DATE, MID_DATE, EXIT_DATE]
    expected_gross_by_day = {d: a + b + h for d, a, b, h in zip(dates, aaa_days, bbb_days, hhh_days)}

    sigma_aaa, adv_aaa = store.sigma_adv("AAA", ENTRY_DATE)
    sigma_bbb, adv_bbb = store.sigma_adv("BBB", ENTRY_DATE)
    sigma_hhh, adv_hhh = store.sigma_adv("HHH", ENTRY_DATE)
    frac_aaa = costs.side_cost("AAA", 500_000.0, sigma_aaa, adv_aaa)
    frac_bbb = costs.side_cost("BBB", 500_000.0, sigma_bbb, adv_bbb)
    frac_hhh = costs.side_cost("HHH", 1_000_000.0, sigma_hhh, adv_hhh)
    entry_cost_total = frac_aaa * 500_000.0 + frac_bbb * 500_000.0 + frac_hhh * 1_000_000.0
    exit_cost_total = entry_cost_total + costs.borrow_cost(1_000_000.0, 2)

    assert len(result.daily) == 3
    for d in dates:
        assert result.daily.loc[d, "exposure"] == pytest.approx(1.0)
    assert result.daily.loc[ENTRY_DATE, "gross_pnl"] == pytest.approx(expected_gross_by_day[ENTRY_DATE], rel=1e-9)
    assert result.daily.loc[MID_DATE, "gross_pnl"] == pytest.approx(expected_gross_by_day[MID_DATE], rel=1e-9)
    assert result.daily.loc[EXIT_DATE, "gross_pnl"] == pytest.approx(expected_gross_by_day[EXIT_DATE], rel=1e-9)
    assert result.daily.loc[ENTRY_DATE, "cost_pnl"] == pytest.approx(-entry_cost_total, rel=1e-9)
    assert result.daily.loc[MID_DATE, "cost_pnl"] == pytest.approx(0.0, abs=1e-9)
    assert result.daily.loc[EXIT_DATE, "cost_pnl"] == pytest.approx(-exit_cost_total, rel=1e-9)
    assert result.daily["net_pnl"].sum() == pytest.approx(gross_pnl - total_cost, rel=1e-9)


def test_engine_hedge_mode_none():
    store = _make_store()
    legs = LegSpec(long_basket=["AAA", "BBB"], hedge=["HHH"], hedge_mode="none")
    trade = Trade(sleeve="TEST", signal_month="2024-01", info_ts=_entry_info_ts(),
                   exit_rule=("hold_days", 2), weight=1.0)
    result = run_trades([trade], legs, store, CostModel(), sample="dev")
    row = result.trades.iloc[0]
    assert row["hedge_ratio"] == 0.0
    assert row["hedge_ret"] == 0.0


def test_engine_exit_before_entry_is_skipped():
    store = _make_store()
    legs = LegSpec(long_basket=["AAA"], hedge=[], hedge_mode="none")
    trade = Trade(sleeve="TEST", signal_month="2024-01", info_ts=_entry_info_ts(),
                   exit_rule=("close_on", "2024-01-01"), weight=1.0)  # rolls to Jan 2 == d0
    result = run_trades([trade], legs, store, CostModel(), sample="dev")
    assert len(result.trades) == 1
    row = result.trades.iloc[0]
    assert row["skipped_reason"] == "exit_before_entry"
    assert pd.isna(row["net_ret"])
    assert len(result.daily) == 0


def test_engine_holdout_guard_blocks_without_env(monkeypatch):
    monkeypatch.delenv("RUN_HOLDOUT", raising=False)
    store = _make_store()
    legs = LegSpec(long_basket=["AAA"], hedge=[], hedge_mode="none")
    trade = Trade(sleeve="TEST", signal_month="2024-01", info_ts=_entry_info_ts(),
                   exit_rule=("hold_days", 1), weight=1.0)
    with pytest.raises(PermissionError):
        run_trades([trade], legs, store, CostModel(), sample="holdout")
    with pytest.raises(PermissionError):
        run_trades([trade], legs, store, CostModel(), sample="all")


def test_engine_holdout_guard_allows_with_env(monkeypatch):
    monkeypatch.setenv("RUN_HOLDOUT", "1")
    store = _make_store()
    legs = LegSpec(long_basket=["AAA"], hedge=[], hedge_mode="none")
    trade = Trade(sleeve="TEST", signal_month="2024-01", info_ts=_entry_info_ts(),
                   exit_rule=("hold_days", 1), weight=1.0)
    result = run_trades([trade], legs, store, CostModel(), sample="all")
    assert len(result.trades) == 1  # a dev-period trade still shows up when sample="all"


def test_engine_dev_sample_excludes_post_cutoff_entries(monkeypatch):
    monkeypatch.delenv("RUN_HOLDOUT", raising=False)
    days = trading_days("2025-01-06", "2025-01-10")
    rows = [{"date": d, "ticker": "AAA", "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0,
             "adj_close": 10.0, "volume": 1000, "dollar_volume": 1e7} for d in days]
    store2 = PriceStore(daily=pd.DataFrame(rows), minute={})
    legs = LegSpec(long_basket=["AAA"], hedge=[], hedge_mode="none")
    trade = Trade(sleeve="TEST", signal_month="2025-01",
                   info_ts=pd.Timestamp("2025-01-06 09:35", tz="America/New_York"),
                   exit_rule=("hold_days", 1), weight=1.0)
    result = run_trades([trade], legs, store2, CostModel(), sample="dev")
    assert len(result.trades) == 0  # entry date (2025) is after config.DEV_END -> not in "dev" at all
    assert len(result.daily) == 0


# ---------------------------------------------------------------------------------------------
# metrics.py
# ---------------------------------------------------------------------------------------------
def test_summarize_basic():
    rets = pd.Series([0.01, -0.005] * 5)
    stats = summarize(rets)
    assert stats["ann_return"] == pytest.approx(rets.mean() * 252)
    assert stats["ann_vol"] == pytest.approx(rets.std(ddof=1) * (252 ** 0.5))
    assert stats["sharpe"] == pytest.approx((rets.mean() / rets.std(ddof=1)) * (252 ** 0.5))
    assert stats["max_drawdown"] <= 0

    trade_ret = pd.Series([0.02, -0.01, 0.015, -0.005])
    stats2 = summarize(rets, trade_ret)
    assert stats2["n_trades"] == 4
    assert stats2["hit_rate"] == 0.5
    assert stats2["mean_trade"] == pytest.approx(trade_ret.mean())


def test_drawdown_series_known_case():
    rets = pd.Series([0.10, -0.20, 0.05])
    dd = drawdown_series(rets)
    assert dd.iloc[0] == pytest.approx(0.0)
    assert dd.iloc[1] == pytest.approx(-0.2)
    assert dd.iloc[2] == pytest.approx((1.10 * 0.80 * 1.05) / 1.10 - 1.0)


def test_vol_target_shape_and_scale():
    rng = np.random.default_rng(0)
    rets = pd.Series(rng.normal(0, 0.01, 120))
    scale = vol_target(rets, target=0.10, lookback=60, cap=5.0)
    assert scale.iloc[:60].isna().all()      # no history yet for the first `lookback` rows
    assert scale.iloc[60:].notna().all()
    assert (scale.iloc[60:] <= 5.0 + 1e-9).all()


def test_newey_west_t_close_to_naive_for_iid():
    rng = np.random.default_rng(1)
    s = pd.Series(rng.normal(0.001, 0.01, 500))
    naive_t = s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))
    hac_t = newey_west_t(s, lags=5)
    assert np.isfinite(hac_t)
    assert hac_t == pytest.approx(naive_t, rel=0.3)  # HAC ~= naive on ~iid data


def test_capacity_curve_shape():
    store = _make_store()
    legs = LegSpec(long_basket=["AAA", "BBB"], hedge=["HHH"], hedge_mode="dollar")
    trade = Trade(sleeve="TEST", signal_month="2024-01", info_ts=_entry_info_ts(),
                   exit_rule=("hold_days", 2), weight=1.0)

    def run_fn(notional):
        return run_trades([trade], legs, store, CostModel(), base_notional=notional, sample="dev")

    df = capacity_curve(run_fn, notionals=[1e5, 1e6])
    assert list(df["notional"]) == [1e5, 1e6]
    assert "sharpe" in df.columns


# ---------------------------------------------------------------------------------------------
# runlog.py
# ---------------------------------------------------------------------------------------------
def test_log_run_appends_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(runlog_mod, "RUNS_CSV", tmp_path / "runs.csv")

    run_id1 = runlog_mod.log_run(
        step="step2", sleeve="A", variant="primary", params={"k": 1}, sample="dev",
        metrics={"n_trades": 10, "sharpe": 1.23, "mean_trade_gross": 0.01, "mean_trade_net": 0.008},
        notes="first", primary=True,
    )
    run_id2 = runlog_mod.log_run(
        step="step2", sleeve="B", variant="robust", params={"k": 2}, sample="dev",
        metrics={"n_trades": 5}, notes="second",
    )

    assert run_id1 != run_id2
    df = pd.read_csv(tmp_path / "runs.csv")
    assert list(df.columns) == runlog_mod.COLUMNS
    assert len(df) == 2
    assert df.loc[0, "sharpe"] == pytest.approx(1.23)
    assert df.loc[1, "sleeve"] == "B"
    assert bool(df.loc[0, "primary"])
