"""
test_step4_review.py -- independent skeptical REVIEW tests for job "step4"
(src/step4_metrics.py, src/step4_blend_framework.py). Written by the round-1 tester, not the builder.

Everything here uses a FAKE engine / synthetic data (no real backtest is run). Tests marked
`xfail(strict=True)` document defects found in review: they are expected to fail against the
current code, and will start "XPASS -> fail" once the defect is fixed (then remove the marker).

Run: python -m pytest tests/test_step4_review.py -q
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

import src.step4_metrics as s4
import src.step4_blend_framework as bf

TRADE_COLUMNS = [
    "sleeve", "signal_month", "info_ts", "entry_ts", "d0", "d1", "weight",
    "gross_ret", "cost_ret", "net_ret", "basket_ret", "hedge_ret", "hedge_ratio",
    "fill_source", "skipped_reason",
]
DAILY_COLUMNS = ["gross_pnl", "cost_pnl", "net_pnl", "gross_ret", "net_ret", "exposure"]


@dataclass
class FakeResult:
    trades: pd.DataFrame
    daily: pd.DataFrame


def fake_result(trade_net, trade_gross=None, skipped=None, daily_net=None, start="2023-01-02"):
    """BacktestResult-shaped fake. daily_net may be longer than the trade list (flat days = 0)."""
    n = len(trade_net)
    trade_gross = trade_gross if trade_gross is not None else list(trade_net)
    skipped = skipped if skipped is not None else [""] * n
    d = pd.bdate_range(start, periods=max(n, 1))[:n]
    trades = pd.DataFrame({
        "sleeve": "A", "signal_month": [f"2023-{(i % 12) + 1:02d}" for i in range(n)],
        "info_ts": d, "entry_ts": d, "d0": d, "d1": d, "weight": 1.0,
        "gross_ret": trade_gross, "cost_ret": np.array(trade_gross) - np.array(trade_net),
        "net_ret": trade_net, "basket_ret": trade_net, "hedge_ret": 0.0, "hedge_ratio": 1.0,
        "fill_source": "1m", "skipped_reason": skipped,
    }, columns=TRADE_COLUMNS)
    daily_net = list(daily_net) if daily_net is not None else list(trade_net)
    idx = pd.bdate_range(start, periods=len(daily_net))
    daily = pd.DataFrame({"gross_pnl": 0.0, "cost_pnl": 0.0, "net_pnl": np.array(daily_net) * 1e6,
                          "gross_ret": daily_net, "net_ret": daily_net, "exposure": 1.0},
                         index=idx, columns=DAILY_COLUMNS)
    return FakeResult(trades, daily)


# =================================================================================================
# 1. Metric definitions / annualization
# =================================================================================================
def test_sharpe_mdd_calmar_definitions_on_daily_series_with_flat_days():
    # Daily series with flat (0) days: Sharpe must be over ALL sessions, x sqrt(252), ddof=1.
    daily = [0.0, 0.01, 0.0, -0.02, 0.0, 0.015, 0.0, 0.0, -0.005, 0.02]
    trades = [0.01, -0.02, 0.015, -0.005, 0.02]
    row = s4.sleeve_metrics_row(fake_result(trades, daily_net=daily), "A")
    x = np.array(daily)
    assert row["sharpe"] == pytest.approx(x.mean() / x.std(ddof=1) * np.sqrt(252), rel=1e-12)
    assert row["ann_return"] == pytest.approx(x.mean() * 252, rel=1e-12)
    assert row["ann_vol"] == pytest.approx(x.std(ddof=1) * np.sqrt(252), rel=1e-12)
    eq = np.concatenate([[1.0], np.cumprod(1 + x)])
    mdd = (eq / np.maximum.accumulate(eq) - 1).min()
    assert row["max_drawdown"] == pytest.approx(mdd, rel=1e-12)
    assert row["max_drawdown"] < 0
    assert row["calmar"] == pytest.approx(x.mean() * 252 / abs(mdd), rel=1e-12)
    assert row["exposure_share"] == pytest.approx(5 / 10)


def test_day_one_loss_counts_as_drawdown():
    row = s4.sleeve_metrics_row(fake_result([-0.05, 0.01, 0.01], daily_net=[-0.05, 0.01, 0.01]), "A")
    assert row["max_drawdown"] == pytest.approx(-0.05, rel=1e-12)


def test_trade_stats_t_and_newey_west_independent():
    rng = np.random.default_rng(7)
    net = list(rng.normal(0.004, 0.02, 40))
    gross = [r + 0.001 for r in net]
    skipped = [""] * 40
    skipped[3] = "leg_fill_mismatch"  # must be excluded from trade stats
    gross[3] = 99.0  # a skipped trade's junk value must not leak into mean_trade_gross
    row = s4.sleeve_metrics_row(fake_result(net, gross, skipped), "A")
    kept = np.array([r for i, r in enumerate(net) if i != 3])
    assert row["n_trades"] == 39
    assert row["mean_trade_net"] == pytest.approx(kept.mean(), rel=1e-12)
    assert row["mean_trade_gross"] == pytest.approx(kept.mean() + 0.001, rel=1e-9)
    assert row["hit_rate"] == pytest.approx((kept > 0).mean())
    assert row["trade_t_stat"] == pytest.approx(kept.mean() / (kept.std(ddof=1) / np.sqrt(39)), rel=1e-12)
    hac = sm.OLS(kept, np.ones(39)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    assert row["trade_t_stat_nw"] == pytest.approx(float(hac.tvalues[0]), rel=1e-10)


def test_primary_keys_match_sleeve_builder_keys():
    from src.lib import sleeves
    planned = [k for k, _, _ in sleeves._PLANNED_SPECS]
    assert set(s4.ALL_SLEEVE_KEYS) == set(planned)
    assert s4.PRIMARY_SLEEVE_KEYS == ("A", "B_live", "C20")
    assert list(s4.NOTIONALS) == [1e5, 2.5e5, 5e5, 1e6, 2e6, 5e6, 1e7, 2e7]


# =================================================================================================
# 2. Combination: equal average, 0-fill, vol target lagged one day
# =================================================================================================
def _three_sleeves(n=200, seed=11):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2019-01-02", periods=n)
    a = pd.Series(rng.normal(0.0005, 0.01, n), index=idx)
    b = pd.Series(rng.normal(0.0002, 0.006, n - 50), index=idx[50:])      # starts later
    c = pd.Series(rng.normal(0.0001, 0.008, n - 30), index=idx[:n - 30])   # ends earlier
    return {"A": a, "B_live": b, "C20": c}, idx


def test_equal_average_divides_by_all_sleeves_including_flat_ones():
    sl, idx = _three_sleeves()
    out = s4.combined_portfolio(sl)
    aligned = pd.DataFrame(sl).reindex(idx).fillna(0.0)
    expected = aligned.sum(axis=1) / 3.0  # a flat sleeve still holds 1/3 of capital
    pd.testing.assert_series_equal(out["daily_equal_avg"], expected, check_names=False, rtol=1e-12)


def test_vol_target_uses_only_returns_up_to_t_minus_1():
    sl, idx = _three_sleeves()
    base = s4.combined_portfolio(sl)
    t = 120
    shocked = {k: v.copy() for k, v in sl.items()}
    shocked["A"].iloc[t] += 0.30  # huge shock on day t
    out = s4.combined_portfolio(shocked)
    scale_base = base["daily_vol_targeted"] / base["daily_equal_avg"]
    scale_new = out["daily_vol_targeted"] / out["daily_equal_avg"]
    # Scale through day t is identical (no look-ahead), scaled return on day t uses the shock.
    pd.testing.assert_series_equal(scale_base.iloc[60:t + 1], scale_new.iloc[60:t + 1], rtol=1e-12)
    # From t+1 on the scale reacts (the shock enters the trailing window).
    assert scale_new.iloc[t + 1] < scale_base.iloc[t + 1]
    # First 60 sessions have no 60-day lagged vol -> NaN, and are excluded from stats.
    assert out["daily_vol_targeted"].iloc[:60].isna().all()
    assert out["daily_vol_targeted"].iloc[60:].notna().all()


def test_vol_target_reaches_about_10pct_and_stats_use_vol_targeted_series():
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2016-01-04", periods=1500)
    sl = {k: pd.Series(rng.normal(0.0003, 0.02, 1500), index=idx) for k in ("A", "B_live", "C20")}
    out = s4.combined_portfolio(sl)
    vt = out["daily_vol_targeted"].dropna()
    assert vt.std(ddof=1) * np.sqrt(252) == pytest.approx(0.10, abs=0.015)
    assert out["ann_vol"] == pytest.approx(vt.std(ddof=1) * np.sqrt(252), rel=1e-12)
    assert out["sharpe"] == pytest.approx(vt.mean() / vt.std(ddof=1) * np.sqrt(252), rel=1e-12)
    assert set(out["correlation"].columns) == {"A", "B_live", "C20"}


# =================================================================================================
# 3. main() live wiring with a recording fake engine: capacity reruns with costs, MGM filter,
#    LegSpec/universe filter, results-summary completeness, logging, plots
# =================================================================================================
@dataclass
class FTrade:
    sleeve: str
    signal_month: str
    weight: float
    meta: dict = field(default_factory=dict)


@dataclass
class FLegSpec:
    long_basket: list
    hedge: list
    hedge_mode: str
    universe_filter: object = None


class FCostModel:
    def __init__(self, **kw):
        self.kw = kw
        self.is_zero = False

    @classmethod
    def zero(cls):
        c = cls()
        c.is_zero = True
        return c


def _install_fakes(monkeypatch, tmp_path, runs_rows=None, runlog_module=None):
    calls = []

    def run_trades(trades, legs, prices, costs, base_notional=1_000_000.0, sample="dev"):
        calls.append({"trades": list(trades), "legs": legs, "costs": costs,
                      "notional": base_notional, "sample": sample})
        n = len(trades)
        rng = np.random.default_rng(len(calls))
        # deterministic: per-trade net falls with notional (impact); 300 sessions of daily P&L
        drag = 1e-9 * base_notional
        net = [0.01 - drag + 0.002 * ((i % 3) - 1) for i in range(n)]
        daily = list(rng.normal(0.0004 - drag / 50, 0.01, 300))
        return fake_result(net, daily_net=daily)

    eng = type("E", (), {"Trade": FTrade, "LegSpec": FLegSpec, "run_trades": staticmethod(run_trades)})
    prc = type("P", (), {"PriceStore": lambda *a, **k: object()})
    cst = type("C", (), {"CostModel": FCostModel, "load_half_spreads": staticmethod(lambda: {"MGM": 2.0})})

    trades_by_key = {}
    for key in s4.ALL_SLEEVE_KEYS:
        trades_by_key[key] = [
            FTrade(key[0], f"2023-{m:02d}", 1.0,
                   meta={"flags": {"mgm_bid_overlap": m in (4, 5)}, "tag": f"{key}-{m}"})
            for m in range(1, 9)
        ]
    slv = type("S", (), {"load_model_data": staticmethod(lambda: pd.DataFrame()),
                         "build_all_sleeves": staticmethod(lambda md: (trades_by_key, []))})
    logged = []
    rl = runlog_module or type("R", (), {"log_run": staticmethod(lambda **kw: logged.append(kw) or "id")})

    if runs_rows is not None:
        pd.DataFrame(runs_rows).to_csv(tmp_path / "runs.csv", index=False)
    for name, val in [("engine_mod", eng), ("prices_mod", prc), ("costs_mod", cst), ("sleeves_mod", slv),
                      ("runlog_mod", rl), ("TABLES", tmp_path / "tables"), ("PLOTS", tmp_path / "plots"),
                      ("RESULTS", tmp_path)]:
        monkeypatch.setattr(s4, name, val)
    monkeypatch.setattr(s4, "find_liquidity_limit", lambda *a, **k: None)
    return calls, logged, trades_by_key


RUNS_ROWS = [
    {"run_id": "r1", "step": "step1", "sleeve": "X", "variant": "v1", "primary": True, "sample": "dev", "sharpe": 0.1},
    {"run_id": "r2", "step": "step2", "sleeve": "A", "variant": "v2", "primary": False, "sample": "dev", "sharpe": 0.2},
    {"run_id": "r3", "step": "step3", "sleeve": "B", "variant": "v3", "primary": False, "sample": "dev", "sharpe": 0.3},
]


def test_main_capacity_reruns_engine_with_costs_at_every_notional(tmp_path, monkeypatch):
    calls, _, trades_by_key = _install_fakes(monkeypatch, tmp_path, RUNS_ROWS)
    s4.main()
    for c in calls:
        assert c["sample"] == "dev"
        assert isinstance(c["costs"], FCostModel) and not c["costs"].is_zero  # net, with costs
        assert c["costs"].kw.get("half_spread_bps") == {"MGM": 2.0}
        assert c["legs"].long_basket == ["MGM", "WYNN"]
        assert c["legs"].hedge == ["RRR", "BYD"]
        assert c["legs"].hedge_mode == "dollar"
        uf = c["legs"].universe_filter
        assert uf("LVS", "2016-01-04") is False
        assert uf("CZR", "2026-02-25") is True and uf("CZR", "2026-02-26") is False
        assert uf("MGM", "2024-06-03") is True
    for key in s4.PRIMARY_SLEEVE_KEYS:
        full = [c for c in calls if len(c["trades"]) == 8 and c["trades"][0].meta["tag"].startswith(key + "-")]
        notionals = sorted(c["notional"] for c in full)
        # one primary run at $1M + one per capacity notional
        assert sorted(set(notionals)) == sorted(set(s4.NOTIONALS))
        cap = pd.read_csv(tmp_path / "tables" / f"capacity_curve_{key}.csv")
        assert list(cap["notional"]) == list(s4.NOTIONALS)
        assert cap["sharpe"].notna().all()
        assert cap["mean_trade"].is_monotonic_decreasing  # impact drag grows with notional


def test_main_without_mgm_bid_run_receives_only_non_overlapping_trades(tmp_path, monkeypatch):
    calls, _, _ = _install_fakes(monkeypatch, tmp_path, RUNS_ROWS)
    s4.main()
    short = [c for c in calls if len(c["trades"]) != 8]
    assert len(short) == len(s4.PRIMARY_SLEEVE_KEYS)
    for c in short:
        assert len(c["trades"]) == 6
        assert not any(t.meta["flags"]["mgm_bid_overlap"] for t in c["trades"])
        assert c["notional"] == 1_000_000.0
    mgm = pd.read_csv(tmp_path / "tables" / "mgm_bid_comparison.csv")
    w = mgm[mgm["variant"] == "with_mgm_bid"].set_index("sleeve")["n_trades"]
    wo = mgm[mgm["variant"] == "without_mgm_bid"].set_index("sleeve")["n_trades"]
    for key in s4.PRIMARY_SLEEVE_KEYS:
        assert w[key] == 8 and wo[key] == 6


def test_results_summary_is_complete_and_primary_flags_correct(tmp_path, monkeypatch):
    _install_fakes(monkeypatch, tmp_path, RUNS_ROWS)
    s4.main()
    summ = pd.read_csv(tmp_path / "tables" / "results_summary.csv")
    own = summ[summ["source"] == "step4_metrics"]
    carried = summ[summ["source"] == "runs.csv"]
    # Every runs.csv row carried exactly once, primary flags untouched.
    assert sorted(carried["run_id"]) == ["r1", "r2", "r3"]
    assert dict(zip(carried["run_id"], carried["primary"].astype(bool))) == {"r1": True, "r2": False, "r3": False}
    # Every sleeve/variant this step computed is listed (incl. the with/without-MGM-bid rows,
    # fixed in review round 2 -- see test_r2_results_summary_lists_mgm_bid_variants_on_first_run);
    # primary only on the HANDOFF spec, never on the MGM-bid robustness check.
    assert set(own["variant"]) == set(s4.ALL_SLEEVE_KEYS) | {"with_mgm_bid", "without_mgm_bid"}
    assert set(own.loc[own["primary"].astype(bool), "variant"]) == set(s4.PRIMARY_SLEEVE_KEYS)
    # Combined output written and readable by the blend script's reader.
    comb = pd.read_csv(tmp_path / "tables" / "combined_daily_returns.csv", index_col=0, parse_dates=True)
    assert {"daily_equal_avg", "daily_vol_targeted"} <= set(comb.columns)
    assert isinstance(comb.index, pd.DatetimeIndex)


def test_main_logs_all_sleeve_variants_primary_flagged(tmp_path, monkeypatch):
    _, logged, _ = _install_fakes(monkeypatch, tmp_path, RUNS_ROWS)
    s4.main()
    by_variant = {kw["variant"]: kw for kw in logged}
    for key in s4.ALL_SLEEVE_KEYS:
        assert key in by_variant
        assert by_variant[key]["primary"] is (key in s4.PRIMARY_SLEEVE_KEYS)
        assert by_variant[key]["sample"] == "dev"


def test_main_logs_mgm_bid_variants_to_runlog(tmp_path, monkeypatch):
    _, logged, _ = _install_fakes(monkeypatch, tmp_path, RUNS_ROWS)
    s4.main()
    assert any("mgm" in str(kw["variant"]).lower() for kw in logged)


def test_main_writes_plots(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    _install_fakes(monkeypatch, tmp_path, RUNS_ROWS)
    s4.main()
    for key in s4.PRIMARY_SLEEVE_KEYS:
        assert (tmp_path / "plots" / f"capacity_curve_{key}.png").exists()
    assert (tmp_path / "plots" / "combined_equity_drawdown.png").exists()
    assert (tmp_path / "checkpoint_step4.md").read_text(encoding="utf-8").count("```") >= 6


def test_rerun_duplicates_step4_rows_in_summary_note(tmp_path, monkeypatch):
    """Not a hard failure, documents behaviour: results_summary is built BEFORE this run's rows are
    logged, so on a SECOND run the previous step4 rows reappear from runs.csv (sleeve letter only,
    e.g. 'B' instead of 'B_live'). Readers must filter by source/step/timestamp."""
    import src.lib.runlog as real_runlog
    monkeypatch.setattr(real_runlog, "RUNS_CSV", tmp_path / "runs.csv")
    rows = [{c: r.get(c, "") for c in real_runlog.COLUMNS} for r in RUNS_ROWS]  # full runs.csv schema
    _install_fakes(monkeypatch, tmp_path, rows, runlog_module=real_runlog)
    s4.main()
    s4.main()
    summ = pd.read_csv(tmp_path / "tables" / "results_summary.csv")
    carried_step4 = summ[(summ["source"] == "runs.csv") & (summ["step"] == "step4")]
    # One row per sleeve/variant key, plus a with/without-MGM-bid row per primary sleeve (fixed in
    # review round 2: those variants are now logged too -- see test_main_logs_mgm_bid_variants_to_runlog).
    assert len(carried_step4) == len(s4.ALL_SLEEVE_KEYS) + 2 * len(s4.PRIMARY_SLEEVE_KEYS)
    assert set(carried_step4["sleeve"]) == {"A", "B", "C"}


# =================================================================================================
# 4. Liquidity limit marking
# =================================================================================================
def test_liquidity_limit_marks_binding_point(tmp_path):
    pd.DataFrame({"sym": ["MGM", "WYNN"], "max_notional_usd": [7e6, 3e6]}).to_csv(
        tmp_path / "liquidity_deployable_x.csv", index=False)
    lim = s4.find_liquidity_limit(tables_dir=tmp_path)
    assert lim["limit_usd"] == 3e6  # binding = the tightest name
    tab = s4.capacity_table_for_sleeve(lambda n: fake_result([0.01, 0.02, -0.01]), liquidity_limit=lim)
    assert list(tab.loc[tab["within_liquidity_limit"], "notional"]) == [1e5, 2.5e5, 5e5, 1e6, 2e6]


# =================================================================================================
# 5. Blend framework: real owner strategies via backtrader on CSV data, no Webull, blend math
# =================================================================================================
def _ohlcv(symbols, n=160, start="2024-06-03", seed=0, drift=0.002, split=None, dip=0):
    """Long data/ohlcv_daily.csv-shaped frame. split=(symbol, day_index, ratio) puts a stock split
    into the UNADJUSTED close (as in the real file, e.g. CHDN 2023-05-22) with adj_close continuous."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    rows = []
    for i, sym in enumerate(symbols):
        px = 50.0 + 5 * i
        for j, d in enumerate(dates):
            px *= 1 + (-abs(drift) if j < dip else drift) + rng.normal(0, 0.004)
            raw = px
            if split and split[0] == sym and j >= split[1]:
                raw = px / split[2]
            rows.append({"date": d, "ticker": sym, "open": raw, "high": raw * 1.002, "low": raw * 0.998,
                         "close": raw, "adj_close": px, "volume": 1e6, "dollar_volume": raw * 1e6})
    return pd.DataFrame(rows)


def test_framework_strategies_run_without_webull_sdk():
    df = _ohlcv(["SPY"], n=120, dip=30)  # down 30 days, then up -> one golden cross
    ret = bf.run_dual_ma(df, symbol="SPY")
    assert "webull" not in sys.modules  # real SDK never imported
    stub = sys.modules["webull_bt"]
    assert getattr(stub, "__file__", None) is None  # it is the in-memory stub, not the package
    # Owner's strategy really ran: steady uptrend -> golden cross -> invested -> positive P&L.
    assert (ret != 0).sum() > 50
    assert (1 + ret).prod() - 1 > 0.05
    # Flat prices -> no crossover -> no position -> zero returns. Flatten adj_close too: _wide_ohlcv
    # now scales OHLC by adj_close/close (review round-2 split-adjustment fix), so a flat close with
    # a still-varying adj_close would no longer be a flat *adjusted* price series.
    flat = df.copy()
    for c in ["open", "high", "low", "close", "adj_close"]:
        flat[c] = 100.0
    assert (bf.run_dual_ma(flat, symbol="SPY") == 0).all()


def test_dual_ma_returns_track_the_price_when_invested():
    df = _ohlcv(["SPY"], n=120, seed=3, dip=30)
    ret = bf.run_dual_ma(df, symbol="SPY", percents=95.0)
    px = df.set_index("date")["close"]
    pret = px.pct_change().reindex(ret.index)
    invested = ret.index[70:]  # well after the post-dip golden cross
    ratio = (ret.loc[invested] / pret.loc[invested]).median()
    assert 0.85 < ratio < 1.0  # ~95% of book in SPY


def test_momentum_proxy_has_no_fake_split_loss():
    syms = ["AAA", "BBB", "CCC"]
    df = _ohlcv(syms, n=160, seed=4, split=("AAA", 100, 2.0))
    ret = bf.run_portfolio_momentum(df, symbols=syms)
    assert ret.min() > -0.05  # smooth uptrends; a -50% split would book ~ -17% at a 35% weight


def test_blend_main_is_dev_only_and_reads_combined(tmp_path, monkeypatch):
    syms = list(bf.DEFAULT_PORTFOLIO_BASKET)
    df = _ohlcv(syms, n=160, start="2024-06-03", seed=6, drift=0.0005)  # runs into 2025
    assert df["date"].max() > pd.Timestamp("2024-12-31")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    df.to_csv(data_dir / "ohlcv_daily.csv", index=False)
    tables = tmp_path / "tables"
    tables.mkdir()
    idx = pd.bdate_range("2024-09-02", periods=120)  # also spills into 2025
    rng = np.random.default_rng(9)
    ours = pd.Series(rng.normal(0.0004, 0.006, 120), index=idx)
    pd.DataFrame({"daily_equal_avg": ours, "daily_vol_targeted": ours}).to_csv(
        tables / "combined_daily_returns.csv", index_label="date")
    monkeypatch.setattr(bf, "DATA", data_dir)
    monkeypatch.setattr(bf, "TABLES", tables)
    bf.main()
    out = pd.read_csv(tables / "blend_framework_returns.csv", index_col=0, parse_dates=True)
    assert out.index.max() <= pd.Timestamp("2024-12-31")
    rep = pd.read_csv(tables / "blend_framework_report.csv").iloc[0]
    # Independent recomputation of the blend on dev-period intersection.
    existing = out["existing_portfolio"]
    o = ours.loc[ours.index <= pd.Timestamp("2024-12-31")]
    al = pd.concat({"o": o, "e": existing}, axis=1).dropna()
    assert rep["n_days"] == len(al)
    assert rep["correlation"] == pytest.approx(al["o"].corr(al["e"]), rel=1e-9)
    bl = 0.5 * al["o"] + 0.5 * al["e"]
    assert rep["sharpe"] == pytest.approx(bl.mean() / bl.std(ddof=1) * np.sqrt(252), rel=1e-9)
    # existing = equal average of the two owner strategies (0-filled)
    ex = out[["dual_ma_spy", "portfolio_momentum"]].fillna(0).mean(axis=1)
    pd.testing.assert_series_equal(existing, ex, check_names=False, rtol=1e-12)


# =================================================================================================
# ROUND 2 (independent re-review after the builder's round-2 fixes). Same rules: fake engine /
# synthetic data for everything touching src.lib.engine; the one "real data" test below only runs
# the owner's backtrader example strategies on data/ohlcv_daily.csv (no engine, nothing written).
# =================================================================================================
from pathlib import Path

from src.config import DEV_END, ROOT


def _result_with_gross_net(gross_daily, net_daily, trade_net, start="2020-01-02"):
    """BacktestResult-shaped fake whose daily GROSS and NET returns differ (costs)."""
    r = fake_result(trade_net, daily_net=net_daily, start=start)
    r.daily["gross_ret"] = list(gross_daily)
    return r


def test_r2_sleeve_sharpe_and_capacity_use_net_not_gross():
    rng = np.random.default_rng(21)
    gross = rng.normal(0.002, 0.01, 250)

    def run_fn(notional):
        cost = 2e-10 * notional  # daily cost drag grows with size (impact)
        net = gross - cost
        return _result_with_gross_net(gross, net, list(rng.normal(0.01, 0.02, 30) - cost * 10))

    tab = s4.capacity_table_for_sleeve(run_fn)
    assert list(tab["notional"]) == list(s4.NOTIONALS)
    for _, row in tab.iterrows():
        net = gross - 2e-10 * row["notional"]
        assert row["sharpe"] == pytest.approx(net.mean() / net.std(ddof=1) * np.sqrt(252), rel=1e-10)
    assert tab["sharpe"].is_monotonic_decreasing  # costs bite harder as notional grows
    row = s4.sleeve_metrics_row(_result_with_gross_net(gross, gross - 0.001, [0.01, 0.02]), "A")
    net = gross - 0.001
    assert row["sharpe"] == pytest.approx(net.mean() / net.std(ddof=1) * np.sqrt(252), rel=1e-10)


def test_r2_vol_target_scale_is_exact_trailing_60d_formula_lagged_one_day():
    sl, idx = _three_sleeves(n=260, seed=3)
    out = s4.combined_portfolio(sl)
    ea = out["daily_equal_avg"]
    for t in (60, 61, 150, 259):
        window = ea.iloc[t - 60:t]  # the 60 sessions BEFORE t, never t itself
        expected_scale = min(0.10 / (window.std(ddof=1) * np.sqrt(252)), 5.0)
        assert out["daily_vol_targeted"].iloc[t] == pytest.approx(ea.iloc[t] * expected_scale, rel=1e-10)
    # Reported stats are exactly summarize() of the post-warm-up vol-targeted series.
    vt = out["daily_vol_targeted"].iloc[60:]
    eq = np.concatenate([[1.0], np.cumprod(1 + vt.values)])
    mdd = (eq / np.maximum.accumulate(eq) - 1).min()
    assert out["max_drawdown"] == pytest.approx(mdd, rel=1e-10)
    assert out["calmar"] == pytest.approx(vt.mean() * 252 / abs(mdd), rel=1e-10)


def test_r2_sleeve_correlation_is_on_zero_filled_union_documented():
    """Documents (not a defect): correlation is computed on the 0-filled union of sleeve dates, so
    flat days pull it toward 0. Matches the combination's own 0-fill convention."""
    sl, idx = _three_sleeves()
    out = s4.combined_portfolio(sl)
    expected = pd.DataFrame(sl).reindex(idx).fillna(0.0).corr()
    pd.testing.assert_frame_equal(out["correlation"], expected, rtol=1e-12)


def test_r2_main_combines_exactly_the_primary_sleeves_daily_net(tmp_path, monkeypatch):
    _install_fakes(monkeypatch, tmp_path, RUNS_ROWS)
    seen = {}
    real_table, real_comb = s4.sleeve_metrics_table, s4.combined_portfolio

    def spy_table(results, **kw):
        seen.setdefault("results", results)  # first call = the full $1M run of every key
        return real_table(results, **kw)

    def spy_comb(daily, **kw):
        seen["daily"] = daily
        seen["kw"] = kw
        return real_comb(daily, **kw)

    monkeypatch.setattr(s4, "sleeve_metrics_table", spy_table)
    monkeypatch.setattr(s4, "combined_portfolio", spy_comb)
    s4.main()
    assert set(seen["daily"]) == set(s4.PRIMARY_SLEEVE_KEYS)  # variants never enter the combination
    assert seen["kw"] in ({}, {"target": 0.10, "lookback": 60})  # defaults = 10% target, 60-day
    for k in s4.PRIMARY_SLEEVE_KEYS:
        pd.testing.assert_series_equal(seen["daily"][k], seen["results"][k].daily["net_ret"])
    comb = pd.read_csv(tmp_path / "tables" / "combined_daily_returns.csv", index_col=0, parse_dates=True)
    expected = pd.DataFrame(seen["daily"]).fillna(0.0).mean(axis=1)
    np.testing.assert_allclose(comb["daily_equal_avg"].values, expected.values, rtol=1e-12)


def test_r2_results_summary_lists_mgm_bid_variants_on_first_run(tmp_path, monkeypatch):
    """REVIEW R2 DEFECT (fixed): results_summary.csv used to be built from `sleeve_table` alone, so
    the with/without-MGM-bid rows (never part of `sleeve_table`) were missing from the step's own
    rows on the very first run -- they only showed up a run later, carried in from runs.csv. Fix:
    main() now builds the summary from `pd.concat([sleeve_table, mgm_table])` instead."""
    _install_fakes(monkeypatch, tmp_path, RUNS_ROWS)
    s4.main()
    summ = pd.read_csv(tmp_path / "tables" / "results_summary.csv")
    variants = set(summ["variant"].astype(str))
    assert {"with_mgm_bid", "without_mgm_bid"} <= variants
    mgm_rows = summ[summ["variant"].astype(str).str.contains("mgm_bid")]
    assert not mgm_rows["primary"].astype(bool).any()


def test_r2_blend_report_math_with_custom_weight_and_partial_overlap():
    rng = np.random.default_rng(13)
    ours = pd.Series(rng.normal(0.0005, 0.006, 300), index=pd.bdate_range("2020-01-01", periods=300))
    ex = pd.Series(rng.normal(0.0003, 0.01, 300), index=pd.bdate_range("2020-03-02", periods=300))
    rep = bf.blend_report(ours, ex, weight_ours=0.3)
    al = pd.concat({"o": ours, "e": ex}, axis=1, sort=True).dropna()
    assert rep["n_days"] == len(al) and 0 < len(al) < 300
    bl = 0.3 * al["o"] + 0.7 * al["e"]
    eq = np.concatenate([[1.0], np.cumprod(1 + bl.values)])
    mdd = (eq / np.maximum.accumulate(eq) - 1).min()
    assert rep["correlation"] == pytest.approx(np.corrcoef(al["o"], al["e"])[0, 1], rel=1e-10)
    assert rep["sharpe"] == pytest.approx(bl.mean() / bl.std(ddof=1) * np.sqrt(252), rel=1e-10)
    assert rep["max_drawdown"] == pytest.approx(mdd, rel=1e-10)
    assert rep["calmar"] == pytest.approx(bl.mean() * 252 / abs(mdd), rel=1e-10)
    # weight 1.0 -> blend is just ours (on the overlap)
    rep1 = bf.blend_report(ours, ex, weight_ours=1.0)
    o = al["o"]
    assert rep1["sharpe"] == pytest.approx(o.mean() / o.std(ddof=1) * np.sqrt(252), rel=1e-10)


OHLCV_CSV = ROOT / "data" / "ohlcv_daily.csv"


@pytest.mark.skipif(not OHLCV_CSV.exists(), reason="data/ohlcv_daily.csv not present")
def test_r2_owner_strategies_really_run_on_yfinance_csv_dev_period():
    """The owner's UNMODIFIED example strategy files, run by backtrader on the repo's yfinance daily
    CSV (dev period only). No engine involved; nothing is written to results/."""
    df = pd.read_csv(OHLCV_CSV, parse_dates=["date"])
    df = df.loc[df["date"] <= pd.Timestamp(DEV_END)]
    d = bf.run_dual_ma(df, symbol="SPY")
    p = bf.run_portfolio_momentum(df)
    assert "webull" not in sys.modules
    for mod in ("owner_dual_ma", "owner_portfolio"):
        f = Path(sys.modules[mod].__file__).resolve()
        assert f.parent == bf.FRAMEWORK_STRATEGIES_DIR.resolve()  # the owner's own files
    for s in (d, p):
        assert s.index.max() <= pd.Timestamp(DEV_END)
        assert s.index.is_monotonic_increasing and not s.index.duplicated().any()
        assert (s != 0).mean() > 0.5  # strategies actually trade over the decade
        assert s.abs().max() < 0.2  # no fake split/data-error days
    assert d.index.equals(p.index)
    # dual_ma on SPY: when invested, return ~ 95% of SPY's total (adj_close) return
    spy = df[df["ticker"] == "SPY"].set_index("date")["adj_close"].pct_change().reindex(d.index)
    ratio = (d[d != 0] / spy[d != 0]).median()
    assert 0.9 < ratio < 1.0
    ex = bf.existing_portfolio_returns(d, p)
    pd.testing.assert_series_equal(ex, (d + p) / 2, check_names=False, rtol=1e-12)


# =================================================================================================
# ROUND 3 (independent re-review after the builder's round-3 fix: summary built from
# sleeve_table + mgm_table). Fake engine / synthetic data only; no real backtest is run.
# =================================================================================================
METRIC_COLS = ["n_trades", "sharpe", "max_drawdown", "calmar", "hit_rate",
               "mean_trade_gross", "mean_trade_net", "trade_t_stat", "ann_return", "ann_vol"]

# The module's own (un-monkeypatched) liquidity finder, captured at import time.
_REAL_FIND = s4.find_liquidity_limit


def test_r3_first_run_with_no_runs_csv_summary_is_exactly_own_rows(tmp_path, monkeypatch):
    """Very first run (no results/runs.csv at all): summary = 6 sleeve rows + 2x3 MGM-bid rows,
    with_mgm_bid metrics identical to the primary rows (same run), without_mgm_bid fewer trades."""
    _install_fakes(monkeypatch, tmp_path, runs_rows=None)
    assert not (tmp_path / "runs.csv").exists()
    s4.main()
    summ = pd.read_csv(tmp_path / "tables" / "results_summary.csv")
    assert set(summ["source"]) == {"step4_metrics"}
    assert len(summ) == len(s4.ALL_SLEEVE_KEYS) + 2 * len(s4.PRIMARY_SLEEVE_KEYS)
    assert not summ.duplicated(["sleeve", "variant"]).any()
    assert set(METRIC_COLS) <= set(summ.columns)  # same metric names runs.csv uses
    assert summ["primary"].astype(bool).sum() == len(s4.PRIMARY_SLEEVE_KEYS)
    base = summ[summ["variant"].isin(s4.ALL_SLEEVE_KEYS)].set_index("sleeve")
    w = summ[summ["variant"] == "with_mgm_bid"].set_index("sleeve")
    wo = summ[summ["variant"] == "without_mgm_bid"].set_index("sleeve")
    assert set(w.index) == set(wo.index) == set(s4.PRIMARY_SLEEVE_KEYS)
    for k in s4.PRIMARY_SLEEVE_KEYS:
        for c in METRIC_COLS:
            assert w.loc[k, c] == pytest.approx(base.loc[k, c], rel=1e-12, nan_ok=True)
        assert w.loc[k, "n_trades"] == 8 and wo.loc[k, "n_trades"] == 6


def test_r3_second_run_carried_step4_rows_match_first_run_and_keep_flags(tmp_path, monkeypatch):
    """runs.csv round-trip: the step4 rows logged on run 1 come back on run 2 with the same metric
    values and primary flags (primary only on A/B_live/C20, never on an MGM-bid row)."""
    import src.lib.runlog as real_runlog
    monkeypatch.setattr(real_runlog, "RUNS_CSV", tmp_path / "runs.csv")
    _install_fakes(monkeypatch, tmp_path, runs_rows=None, runlog_module=real_runlog)
    s4.main()
    first = pd.read_csv(tmp_path / "tables" / "results_summary.csv")
    s4.main()
    summ = pd.read_csv(tmp_path / "tables" / "results_summary.csv")
    carried = summ[(summ["source"] == "runs.csv") & (summ["step"] == "step4")]
    assert len(carried) == len(first)
    for _, row in first.iterrows():
        letter = row["sleeve"][0]
        m = carried[(carried["sleeve"] == letter) & (carried["variant"] == row["variant"])]
        assert len(m) == 1, (row["sleeve"], row["variant"])
        assert bool(m["primary"].iloc[0]) is bool(row["primary"])
        assert m["sample"].iloc[0] == "dev"
        for c in METRIC_COLS:
            assert m[c].iloc[0] == pytest.approx(row[c], rel=1e-9, nan_ok=True), (row["variant"], c)


def test_r3_main_survives_a_primary_sleeve_with_no_trades_and_documents_divisor(tmp_path, monkeypatch):
    """If a primary sleeve has zero included trades (empty daily table), main() must still run.
    DOCUMENTS (non-blocking): that sleeve is then dropped from the equal average (divisor 2, not 3)."""
    _install_fakes(monkeypatch, tmp_path, RUNS_ROWS)
    orig = s4.engine_mod.run_trades

    def rt(trades, legs, prices, costs, base_notional=1_000_000.0, sample="dev"):
        r = orig(trades, legs, prices, costs, base_notional=base_notional, sample=sample)
        if trades and trades[0].meta["tag"].startswith("C20-"):
            r.trades["skipped_reason"] = "no_price"
            return FakeResult(r.trades, pd.DataFrame(columns=DAILY_COLUMNS))
        return r

    monkeypatch.setattr(s4.engine_mod, "run_trades", staticmethod(rt))
    s4.main()
    summ = pd.read_csv(tmp_path / "tables" / "results_summary.csv")
    c20 = summ[(summ["source"] == "step4_metrics") & (summ["sleeve"] == "C20") & (summ["variant"] == "C20")]
    assert c20["n_trades"].iloc[0] == 0 and pd.isna(c20["sharpe"].iloc[0])
    corr = pd.read_csv(tmp_path / "tables" / "sleeve_correlation.csv", index_col=0)
    assert "C20" not in corr.columns  # dropped from the combination entirely (documented note)


def test_r3_vol_target_after_all_flat_window_is_capped_not_inf():
    """A 60+ day window where every sleeve is flat gives realized vol 0; the scale must be the 5x
    cap (finite), never inf/NaN that would poison Sharpe/MDD."""
    idx = pd.bdate_range("2019-01-02", periods=300)
    rng = np.random.default_rng(5)
    a = pd.Series(np.r_[np.zeros(100), rng.normal(0.001, 0.01, 200)], index=idx)
    out = s4.combined_portfolio({"A": a, "B_live": a * 0.5, "C20": a * 0.0})
    vt = out["daily_vol_targeted"].iloc[60:]
    assert np.isfinite(vt).all()
    ea = out["daily_equal_avg"]
    assert vt.loc[idx[100]] == pytest.approx(5.0 * ea.loc[idx[100]], rel=1e-12)  # capped leverage
    assert np.isfinite([out["sharpe"], out["max_drawdown"], out["calmar"]]).all()


def test_r3_skipped_trades_never_enter_trade_stats():
    r = fake_result([0.02, -0.01, 0.5, 0.03], trade_gross=[0.025, -0.005, 0.6, 0.035],
                    skipped=["", "", "no_price", ""], daily_net=[0.01] * 3 + [-0.002] * 20)
    row = s4.sleeve_metrics_row(r, "A")
    kept = pd.Series([0.02, -0.01, 0.03])
    assert row["n_trades"] == 3
    assert row["hit_rate"] == pytest.approx(2 / 3)
    assert row["mean_trade_net"] == pytest.approx(kept.mean())
    assert row["mean_trade_gross"] == pytest.approx(np.mean([0.025, -0.005, 0.035]))
    assert row["trade_t_stat"] == pytest.approx(kept.mean() / (kept.std(ddof=1) / np.sqrt(3)))


def test_r3_main_marks_liquidity_limit_in_capacity_outputs(tmp_path, monkeypatch):
    _install_fakes(monkeypatch, tmp_path, RUNS_ROWS)
    liq_dir = tmp_path / "liq"
    liq_dir.mkdir()
    pd.DataFrame({"ticker": ["MGM", "WYNN"], "deployable_usd": [4e6, 2.5e6]}).to_csv(
        liq_dir / "liquidity_deployable_book.csv", index=False)
    monkeypatch.setattr(s4, "find_liquidity_limit", lambda *a, **k: _REAL_FIND(tables_dir=liq_dir))
    s4.main()
    for key in s4.PRIMARY_SLEEVE_KEYS:
        cap = pd.read_csv(tmp_path / "tables" / f"capacity_curve_{key}.csv")
        assert list(cap.loc[cap["within_liquidity_limit"], "notional"]) == [1e5, 2.5e5, 5e5, 1e6, 2e6]
        assert (cap["liquidity_limit_usd"] == 2.5e6).all()
    assert "within_liquidity_limit" in (tmp_path / "checkpoint_step4.md").read_text(encoding="utf-8")


@pytest.mark.xfail(strict=True, reason="REVIEW R3 (non-blocking): a boolean 'deployable' flag column "
                   "is numeric to pandas, so find_liquidity_limit reads min(True/False)=0.0 as a $0 limit")
def test_r3_liquidity_limit_ignores_boolean_flag_column(tmp_path):
    pd.DataFrame({"ticker": ["MGM", "MGM"], "notional_usd": [1e6, 5e6], "deployable": [True, False],
                  "max_notional_usd": [3e6, 3e6]}).to_csv(tmp_path / "liquidity_deployable_x.csv", index=False)
    lim = s4.find_liquidity_limit(tables_dir=tmp_path)
    assert lim is not None and lim["limit_usd"] >= 1e5  # never a $0/$1 "limit" from a bool flag


def test_r3_blend_report_identity_and_independence_sanity():
    rng = np.random.default_rng(31)
    idx = pd.bdate_range("2018-01-02", periods=1500)
    ours = pd.Series(rng.normal(0.0004, 0.0063, 1500), index=idx)
    same = bf.blend_report(ours, ours.copy(), weight_ours=0.5)
    assert same["correlation"] == pytest.approx(1.0)
    assert same["sharpe"] == pytest.approx(ours.mean() / ours.std(ddof=1) * np.sqrt(252), rel=1e-10)
    indep = bf.blend_report(ours, pd.Series(rng.normal(0.0004, 0.0063, 1500), index=idx))
    assert abs(indep["correlation"]) < 0.1
    assert indep["ann_vol"] < same["ann_vol"] * 0.8  # diversification shows up in blended vol
    assert bf.blend_report(ours, pd.Series(dtype=float))["n_days"] == 0


def test_r3_checkpoint_has_every_section_and_primary_rows():
    sl, _ = _three_sleeves(n=260)
    comb = s4.combined_portfolio(sl)
    res = {k: fake_result([0.01, -0.005, 0.02], daily_net=v.values) for k, v in sl.items()}
    table = s4.sleeve_metrics_table(res)
    mgm = s4.mgm_bid_comparison_table(res, res)
    caps = {k: s4.capacity_table_for_sleeve(lambda n: fake_result([0.01, 0.02, -0.01])) for k in sl}
    md = s4.render_checkpoint(table, mgm, comb, caps)
    for needle in ("Per-sleeve metrics", "MGM People Inc. bid", "Combined portfolio",
                   "Sleeve correlation", "Capacity curves", "with_mgm_bid", "without_mgm_bid"):
        assert needle in md
    for k in s4.PRIMARY_SLEEVE_KEYS:
        assert f"### {k}" in md
    assert f"{comb['sharpe']:.3f}" in md



# =================================================================================================
# ROUND 4 (fresh independent pass). Fake engine / synthetic data only -- no real backtest is run.
# The only real file read is results/runs.csv (copied to tmp, never written); half-spread files
# are synthetic temp files.
# =================================================================================================
import dataclasses
import shutil


def test_r4_capacity_reruns_use_exact_primary_trade_list_once_per_notional(tmp_path, monkeypatch):
    """Each primary sleeve: one $1M run + exactly one rerun per capacity notional, every one with
    the SAME (unfiltered) Trade objects and a costed (non-zero) model; variants run once at $1M."""
    calls, _, trades_by_key = _install_fakes(monkeypatch, tmp_path, RUNS_ROWS)
    s4.main()
    for key in s4.ALL_SLEEVE_KEYS:
        mine = [c for c in calls if c["trades"] and c["trades"][0].meta["tag"].startswith(key + "-")]
        full = [c for c in mine if len(c["trades"]) == len(trades_by_key[key])]
        for c in full:
            assert all(a is b for a, b in zip(c["trades"], trades_by_key[key]))
            assert not c["costs"].is_zero
        if key in s4.PRIMARY_SLEEVE_KEYS:
            assert sorted(c["notional"] for c in full) == sorted([1e6] + list(s4.NOTIONALS))
        else:
            assert [c["notional"] for c in full] == [1e6]  # no capacity curve for variants


def test_r4_capacity_csv_sharpe_matches_daily_net_at_each_notional(tmp_path, monkeypatch):
    """Capacity table sharpe = annualized NET daily Sharpe of the rerun at THAT notional."""
    _install_fakes(monkeypatch, tmp_path, RUNS_ROWS)
    base = np.random.default_rng(42).normal(0.001, 0.01, 300)

    def daily_for(notional):
        return base - 1e-10 * notional  # cost drag grows with size

    def rt(trades, legs, prices, costs, base_notional=1_000_000.0, sample="dev"):
        r = fake_result([0.01, -0.005, 0.02], daily_net=daily_for(base_notional))
        r.daily["gross_ret"] = base  # gross never depends on size
        return r

    monkeypatch.setattr(s4.engine_mod, "run_trades", staticmethod(rt))
    s4.main()
    for key in s4.PRIMARY_SLEEVE_KEYS:
        cap = pd.read_csv(tmp_path / "tables" / f"capacity_curve_{key}.csv")
        for _, row in cap.iterrows():
            x = daily_for(row["notional"])
            assert row["sharpe"] == pytest.approx(x.mean() / x.std(ddof=1) * np.sqrt(252), rel=1e-10)
        assert cap["sharpe"].is_monotonic_decreasing


def test_r4_negative_return_gives_negative_calmar_and_mdd_le_zero():
    x = [-0.01, 0.002, -0.004, 0.001, -0.003] * 10
    row = s4.sleeve_metrics_row(fake_result([-0.01, 0.002], daily_net=x), "A")
    assert row["ann_return"] < 0 and row["max_drawdown"] < 0 and row["calmar"] < 0
    eq = np.concatenate([[1.0], np.cumprod(1 + np.array(x))])
    assert row["max_drawdown"] == pytest.approx((eq / np.maximum.accumulate(eq) - 1).min(), rel=1e-12)


def test_r4_untagged_mgm_flag_none_is_kept_in_without_run(tmp_path, monkeypatch):
    """sleeves.py initialises the flag to None before tagging; None must mean 'keep'."""
    calls, _, trades_by_key = _install_fakes(monkeypatch, tmp_path, RUNS_ROWS)
    for key in s4.PRIMARY_SLEEVE_KEYS:
        trades_by_key[key][0].meta["flags"]["mgm_bid_overlap"] = None
    s4.main()
    short = [c for c in calls if len(c["trades"]) != 8]
    assert sorted(len(c["trades"]) for c in short) == [6, 6, 6]
    assert all(any(t.meta["flags"]["mgm_bid_overlap"] is None for t in c["trades"]) for c in short)


def _real_runs_copy(tmp_path):
    real = ROOT / "results" / "runs.csv"
    if not real.exists():
        pytest.skip("results/runs.csv not present")
    copy = tmp_path / "runs.csv"
    shutil.copy(real, copy)
    return copy


def test_r4_results_summary_carries_every_real_runs_csv_row(tmp_path):
    """Completeness against the REAL results/runs.csv (copied to tmp; the original is never written)."""
    copy = _real_runs_copy(tmp_path)
    runs = pd.read_csv(copy)
    res = {k: fake_result([0.01, -0.005, 0.02], daily_net=[0.001, -0.002, 0.003] * 30)
           for k in s4.ALL_SLEEVE_KEYS}
    own = s4.sleeve_metrics_table(res)
    summ = s4.build_results_summary(own, runs_csv_path=copy)
    carried = summ[summ["source"] == "runs.csv"]
    assert len(summ) == len(own) + len(runs)
    assert list(carried["run_id"]) == list(runs["run_id"])
    assert (carried["primary"].astype(bool).values == runs["primary"].astype(bool).values).all()
    assert list(summ["source"].iloc[:len(own)]) == ["step4_metrics"] * len(own)  # own rows first
    own_primary = summ[(summ["source"] == "step4_metrics") & summ["primary"].astype(bool)]
    assert set(own_primary["variant"]) == set(s4.PRIMARY_SLEEVE_KEYS)


@pytest.mark.xfail(strict=True, reason="REVIEW R4 (non-blocking): results/runs.csv already holds dozens "
                   "of primary=True rows from other steps (event study, confidence pack, ...), so the "
                   "`primary` flag alone does not single out the Step-4 trading spec; a reader must also "
                   "filter source=='step4_metrics'. A dedicated highlight column would make this explicit.")
def test_r4_primary_trading_spec_is_uniquely_highlighted(tmp_path):
    copy = _real_runs_copy(tmp_path)
    res = {k: fake_result([0.01, -0.005], daily_net=[0.001, -0.002] * 30) for k in s4.ALL_SLEEVE_KEYS}
    summ = s4.build_results_summary(s4.sleeve_metrics_table(res), runs_csv_path=copy)
    flag = next((c for c in ("highlight", "primary_spec", "is_primary_spec") if c in summ.columns), "primary")
    assert summ[flag].astype(bool).sum() == len(s4.PRIMARY_SLEEVE_KEYS)


def test_r4_vol_target_hits_cap_right_after_a_long_flat_stretch_documented():
    """DOCUMENTS (non-blocking): spec-compliant 60d/lag-1 vol targeting of sleeves that go flat for
    months (e.g. the COVID signal-month skip 2020-03..2022-06) runs at the 5x leverage cap on the
    first active days afterwards, because the trailing window is all zeros."""
    idx = pd.bdate_range("2019-01-02", periods=500)
    rng = np.random.default_rng(8)
    a = pd.Series(rng.normal(0.0005, 0.01, 500), index=idx)
    a.iloc[150:350] = 0.0  # long flat stretch in every sleeve
    out = s4.combined_portfolio({"A": a, "B_live": a * 0.8, "C20": a * 0.6})
    scale = out["daily_vol_targeted"] / out["daily_equal_avg"]
    assert scale.iloc[350] == pytest.approx(5.0)  # first active day after the gap: capped leverage
    assert (scale.iloc[350:360] > 2.0).all()      # stays far above the steady-state level for days


def test_r4_blend_main_uses_vol_targeted_column_and_drops_warmup(tmp_path, monkeypatch):
    """bf.main must blend the VOL-TARGETED combined series (not the equal average), drop its NaN
    warm-up rows and stay <= DEV_END; strategies faked here so the test is fast."""
    idx = pd.bdate_range("2023-06-01", periods=400)  # spills past DEV_END
    rng = np.random.default_rng(17)
    d = pd.Series(rng.normal(0.0004, 0.01, 400), index=idx)
    p = pd.Series(rng.normal(0.0003, 0.012, 400), index=idx)
    seen = {}

    def fake_dual(df, symbol="SPY", **k):
        seen["max_date"] = df["date"].max()
        return d.loc[d.index <= df["date"].max()]

    monkeypatch.setattr(bf, "run_dual_ma", fake_dual)
    monkeypatch.setattr(bf, "run_portfolio_momentum",
                        lambda df, symbols=None, **k: p.loc[p.index <= df["date"].max()])
    data_dir, tables = tmp_path / "data", tmp_path / "tables"
    data_dir.mkdir()
    tables.mkdir()
    pd.DataFrame({"date": idx, "ticker": "SPY", "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
                  "adj_close": 1.0, "volume": 1.0, "dollar_volume": 1.0}).to_csv(
        data_dir / "ohlcv_daily.csv", index=False)
    vt = pd.Series(rng.normal(0.0005, 0.0063, 400), index=idx)
    vt.iloc[:60] = np.nan
    ea = pd.Series(rng.normal(0.0, 0.03, 400), index=idx)  # deliberately different
    pd.DataFrame({"daily_equal_avg": ea, "daily_vol_targeted": vt}).to_csv(
        tables / "combined_daily_returns.csv", index_label="date")
    monkeypatch.setattr(bf, "DATA", data_dir)
    monkeypatch.setattr(bf, "TABLES", tables)
    bf.main()
    assert seen["max_date"] <= pd.Timestamp(DEV_END)  # strategies only ever see dev data
    rep = pd.read_csv(tables / "blend_framework_report.csv").iloc[0]
    dev = idx[idx <= pd.Timestamp(DEV_END)]
    ex = ((d + p) / 2).loc[dev]
    ours = vt.loc[dev].dropna()
    al = pd.concat({"o": ours, "e": ex}, axis=1, sort=True).dropna()
    assert rep["n_days"] == len(al) and al.index.max() <= pd.Timestamp(DEV_END)
    assert rep["correlation"] == pytest.approx(al["o"].corr(al["e"]), rel=1e-9)
    bl = 0.5 * al["o"] + 0.5 * al["e"]
    assert rep["sharpe"] == pytest.approx(bl.mean() / bl.std(ddof=1) * np.sqrt(252), rel=1e-9)


@pytest.mark.xfail(strict=True, reason="REVIEW R4 (non-blocking): blend_report gives only the BLENDED "
                   "stats + correlation; without the existing book's standalone Sharpe/MDD on the same "
                   "dates a reader cannot tell whether adding our strategy improved it.")
def test_r4_blend_report_includes_standalone_baseline():
    idx = pd.bdate_range("2020-01-02", periods=300)
    rng = np.random.default_rng(3)
    rep = bf.blend_report(pd.Series(rng.normal(0, 0.006, 300), index=idx),
                          pd.Series(rng.normal(0, 0.01, 300), index=idx))
    assert any(k.startswith("existing_") and "sharpe" in k for k in rep)
    assert any(k.startswith("existing_") and "drawdown" in k for k in rep)


@pytest.mark.xfail(strict=True, reason="REVIEW R4 (non-blocking): find_liquidity_limit takes the FIRST "
                   "numeric column whose name contains 'deployable', so a share/percent column (e.g. "
                   "deployable_pct_adv=0.1) is read as a $0.10 limit and every notional is marked unbound.")
def test_r4_liquidity_limit_ignores_fraction_columns(tmp_path):
    pd.DataFrame({"ticker": ["MGM", "RRR"], "deployable_pct_adv": [0.10, 0.10],
                  "deployable_usd": [4e6, 1.5e6]}).to_csv(tmp_path / "liquidity_deployable_y.csv", index=False)
    lim = s4.find_liquidity_limit(tables_dir=tmp_path)
    assert lim is not None and lim["limit_usd"] == 1.5e6


def _step4_costmodels_vs_step3(tmp_path, monkeypatch, frame):
    """Run s4.main() with the fake engine but the REAL src.lib.costs module (a dataclass + CSV
    loader; no backtest) reading a synthetic half_spread.csv; compare every CostModel step4 built
    to step3_costs.default_cost_model() on the same file."""
    from src.lib import costs as real_costs
    import src.step3_costs as s3
    hs_dir = tmp_path / "hs"
    hs_dir.mkdir()
    csv = hs_dir / "half_spread.csv"
    frame.to_csv(csv, index=False)
    calls, _, _ = _install_fakes(monkeypatch, tmp_path, RUNS_ROWS)
    monkeypatch.setattr(real_costs, "DATA", hs_dir)
    monkeypatch.setattr(s3, "MEASURED_HALF_SPREAD_CSV", csv)
    monkeypatch.setattr(s4, "costs_mod", real_costs)
    s4.main()
    ref = dataclasses.asdict(s3.default_cost_model())
    return [dataclasses.asdict(c["costs"]) for c in calls], ref


def test_r4_step4_cost_model_equals_step3_default_on_current_schema(tmp_path, monkeypatch):
    frame = pd.DataFrame({"symbol": ["MGM", "WYNN"], "half_spread_bps": [1.26, 1.59], "n_days": [20, 20],
                          "median_eff_half_spread_bps": [1.26, 1.59]})
    used, ref = _step4_costmodels_vs_step3(tmp_path, monkeypatch, frame)
    assert used and all(u == ref for u in used)
    assert ref["fee_bps"] == 1.0 and ref["impact_k"] == 0.7 and ref["borrow_annual"] == 0.005


@pytest.mark.xfail(strict=True, reason="REVIEW R4 (non-blocking): step4 builds its CostModel from "
                   "src.lib.costs.load_half_spreads(), which falls back to column POSITION 1 when there is "
                   "no 'half_spread_bps' column (step3_costs documents and guards this). On such a file "
                   "step4 would charge n_days (20 bps) as the half-spread while Step 3 charges ~1.3 bps. "
                   "Reusing step3_costs.default_cost_model() would keep Step 3/4 net numbers identical.")
def test_r4_step4_cost_model_matches_step3_when_schema_lacks_half_spread_bps(tmp_path, monkeypatch):
    frame = pd.DataFrame({"symbol": ["MGM", "WYNN"], "n_days": [20, 20],
                          "median_eff_half_spread_bps": [1.26, 1.59]})
    used, ref = _step4_costmodels_vs_step3(tmp_path, monkeypatch, frame)
    assert used and all(u == ref for u in used)


def test_r4_framework_basket_composition_documented():
    """DOCUMENTS (non-blocking): the momentum 'existing portfolio' proxy basket is 5/8 gaming names
    (incl. LVS/CZR from our own HANDOFF universe), not the owner's framework default
    (AAPL,MSFT,GOOG,AMZN -- not in data/ohlcv_daily.csv). This tilts the proxy toward our sector."""
    gaming = {"CHDN", "PENN", "LVS", "CZR", "MLCO"}
    assert len(gaming & set(bf.DEFAULT_PORTFOLIO_BASKET)) == 5
    assert not ({"MGM", "WYNN", "RRR", "BYD"} & set(bf.DEFAULT_PORTFOLIO_BASKET))
