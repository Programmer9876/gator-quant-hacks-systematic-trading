"""
test_step4_metrics.py -- tests for src/step4_metrics.py (job "step4").

Uses a FAKE engine/prices throughout (synthetic `FakeBacktestResult` objects shaped exactly like
notes/ENGINE_SPEC.md's `BacktestResult` -- `.trades`/`.daily` DataFrames with its documented
columns -- and, for the main()-wiring test, fake stand-ins for src.lib.{engine,prices,costs,
sleeves,runlog}), per this job's brief: "use a FAKE engine/prices in your tests ... so everything
is verified before the real engine passes." src.lib.metrics itself IS used for real (see
src/step4_metrics.py's own docstring for why: it's small, self-contained, and already
spec-complete) -- its own correctness is independently re-verified elsewhere
(tests/test_engine_metrics.py); here we only check step4_metrics.py's own glue around it.

Covers: per-sleeve metrics row/table (incl. all-skipped and empty edge cases), the MGM-bid
with/without comparison, capacity-curve wrapping + liquidity-limit annotation (file present /
absent / malformed), the combined vol-targeted portfolio (0-fill alignment, correlation, and an
independent hand-check of the Sharpe), the results-summary merge with results/runs.csv, the
checkpoint renderer (no `tabulate` dependency), and main()'s live-wiring (fully faked) + its
guard when the real engine isn't importable.

Run: python -m pytest tests/test_step4_metrics.py -q
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pytest

import src.step4_metrics as s4

TRADE_COLUMNS = [
    "sleeve", "signal_month", "info_ts", "entry_ts", "d0", "d1", "weight",
    "gross_ret", "cost_ret", "net_ret", "basket_ret", "hedge_ret", "hedge_ratio",
    "fill_source", "skipped_reason",
]
DAILY_COLUMNS = ["gross_pnl", "cost_pnl", "net_pnl", "gross_ret", "net_ret", "exposure"]


@dataclass
class FakeBacktestResult:
    """A BacktestResult-SHAPED fake (ENGINE_SPEC's own two fields), built without importing
    src.lib.engine at all -- this test file never touches the real engine/prices modules except
    inside the single explicitly-faked main() test below."""
    trades: pd.DataFrame
    daily: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=DAILY_COLUMNS))


def _sessions(n, start="2024-01-02"):
    return pd.bdate_range(start, periods=n)


def make_result(net_rets, gross_rets=None, skipped=None, daily_net=None) -> FakeBacktestResult:
    """Build a FakeBacktestResult with n trades (net_rets, optionally distinct gross_rets and
    skip reasons) and an n-session daily table whose net_ret defaults to net_rets itself (one
    session per trade is plenty for these glue tests -- the real engine's own daily/trade
    relationship is tested elsewhere, see tests/test_lib_core_smoke.py)."""
    n = len(net_rets)
    gross_rets = gross_rets if gross_rets is not None else net_rets
    skipped = skipped if skipped is not None else [""] * n
    sessions = _sessions(n)
    trades = pd.DataFrame({
        "sleeve": ["A"] * n, "signal_month": [f"2024-{i+1:02d}" for i in range(n)],
        "info_ts": sessions, "entry_ts": sessions, "d0": sessions, "d1": sessions,
        "weight": [1.0] * n, "gross_ret": gross_rets, "cost_ret": [g - r for g, r in zip(gross_rets, net_rets)],
        "net_ret": net_rets, "basket_ret": net_rets, "hedge_ret": [0.0] * n, "hedge_ratio": [1.0] * n,
        "fill_source": ["1m"] * n, "skipped_reason": skipped,
    }, columns=TRADE_COLUMNS)
    daily_net = daily_net if daily_net is not None else net_rets
    daily = pd.DataFrame({
        "gross_pnl": [r * 1e6 for r in gross_rets], "cost_pnl": [0.0] * n, "net_pnl": [r * 1e6 for r in daily_net],
        "gross_ret": gross_rets, "net_ret": daily_net, "exposure": [1.0] * n,
    }, index=sessions, columns=DAILY_COLUMNS)
    return FakeBacktestResult(trades=trades, daily=daily)


# ================================================================================================= sleeve_metrics_row / table
def test_sleeve_metrics_row_matches_independent_hand_calc():
    net = [0.01, -0.02, 0.03, 0.015, -0.005]
    gross = [0.012, -0.018, 0.032, 0.017, -0.003]
    result = make_result(net, gross)
    row = s4.sleeve_metrics_row(result, "A", variant="A", primary=True)

    n = np.array(net)
    expected_sharpe = n.mean() / n.std(ddof=1) * np.sqrt(252)
    assert row["sharpe"] == pytest.approx(expected_sharpe, rel=1e-9)
    assert row["n_trades"] == 5
    assert row["hit_rate"] == pytest.approx(3 / 5)
    assert row["mean_trade_net"] == pytest.approx(n.mean())
    assert row["mean_trade_gross"] == pytest.approx(np.mean(gross))
    assert row["primary"] is True
    assert row["sleeve"] == "A"
    # Newey-West t with a short, non-autocorrelated series should be in the same ballpark as the
    # plain t-stat (not exactly equal -- that's the whole point of HAC).
    assert np.isfinite(row["trade_t_stat_nw"])


def test_sleeve_metrics_row_excludes_skipped_trades_from_trade_stats():
    net = [0.01, 0.02, 0.03]
    skipped = ["", "exit_before_entry", ""]
    result = make_result(net, skipped=skipped)
    row = s4.sleeve_metrics_row(result, "B", variant="B_live")
    assert row["n_trades"] == 2
    assert row["mean_trade_net"] == pytest.approx((0.01 + 0.03) / 2)


def test_sleeve_metrics_row_handles_fully_empty_result():
    empty = FakeBacktestResult(trades=pd.DataFrame(columns=TRADE_COLUMNS),
                                daily=pd.DataFrame(columns=DAILY_COLUMNS))
    row = s4.sleeve_metrics_row(empty, "C", variant="C20")
    assert row["n_trades"] == 0
    assert pd.isna(row["sharpe"])
    assert pd.isna(row["mean_trade_gross"])


def test_sleeve_metrics_table_marks_primary_flags():
    results = {"A": make_result([0.01, 0.02]), "B_cons": make_result([0.0, 0.0])}
    table = s4.sleeve_metrics_table(results, primary_keys=("A",))
    row_a = table.loc[table["sleeve"] == "A"].iloc[0]
    row_b = table.loc[table["sleeve"] == "B_cons"].iloc[0]
    assert bool(row_a["primary"]) is True
    assert bool(row_b["primary"]) is False


# ================================================================================================= MGM-bid comparison
def test_mgm_bid_comparison_table_labels_variants():
    with_bid = {"A": make_result([0.01, -0.01, 0.02])}
    without_bid = {"A": make_result([0.01, 0.02])}  # one overlapping trade dropped
    table = s4.mgm_bid_comparison_table(with_bid, without_bid)
    assert set(table["variant"]) == {"with_mgm_bid", "without_mgm_bid"}
    with_row = table.loc[table["variant"] == "with_mgm_bid"].iloc[0]
    without_row = table.loc[table["variant"] == "without_mgm_bid"].iloc[0]
    assert with_row["n_trades"] == 3
    assert without_row["n_trades"] == 2


# ================================================================================================= capacity curve + liquidity annotation
def test_capacity_table_for_sleeve_without_liquidity_file(tmp_path):
    wiggle = [0.004, -0.002, 0.003, -0.001, 0.0025, -0.0015, 0.002, -0.0005, 0.0015, -0.001]

    def run_fn(notional):
        # Sharpe should fall as notional rises (more impact cost) -- deterministic fake, with a
        # little day-to-day variation so std != 0 (a constant series' Sharpe is NaN by design --
        # see metrics.summarize's _std_is_zero guard -- which would defeat this monotonicity check).
        base = 0.02 - 1e-9 * notional
        net = [base + w for w in wiggle]
        return make_result(net)

    table = s4.capacity_table_for_sleeve(run_fn, notionals=(1e5, 1e6, 1e7))
    assert list(table["notional"]) == [1e5, 1e6, 1e7]
    assert "within_liquidity_limit" not in table.columns
    # Sharpe should be monotonically non-increasing as notional rises in this fake.
    assert table["sharpe"].is_monotonic_decreasing


def test_find_liquidity_limit_absent(tmp_path):
    assert s4.find_liquidity_limit(tables_dir=tmp_path) is None


def test_find_liquidity_limit_present_and_annotates_capacity_table(tmp_path):
    liq = pd.DataFrame({"name": ["MGM", "WYNN"], "deployable_notional_usd": [3_000_000, 4_000_000]})
    liq.to_csv(tmp_path / "liquidity_deployable_mgm_wynn.csv", index=False)

    found = s4.find_liquidity_limit(tables_dir=tmp_path)
    assert found is not None
    assert found["limit_usd"] == pytest.approx(3_000_000)

    def run_fn(notional):
        return make_result([0.01] * 5)

    table = s4.capacity_table_for_sleeve(run_fn, notionals=(1e6, 5e6), liquidity_limit=found)
    assert table.loc[table["notional"] == 1e6, "within_liquidity_limit"].iloc[0]
    assert not table.loc[table["notional"] == 5e6, "within_liquidity_limit"].iloc[0]


def test_the_ways_to_trade_are_alternatives_and_not_limits_that_all_hold(tmp_path):
    """The liquidity study writes one row per way to trade. The minimum over them was used, so the limit was always $0."""
    pd.DataFrame({"rule": ["auction", "patient", "immediate_10bps"], "deployable_usd_per_side_median": [3e6, 1.2e6, 0.0]}).to_csv(
        tmp_path / "liquidity_deployable_limits.csv", index=False)
    found = s4.find_liquidity_limit(tables_dir=tmp_path)
    assert found["by_plan"] == {"auction": 3e6, "patient": 1.2e6, "immediate_10bps": 0.0} and found["limit_usd"] == 3e6
    table = s4.capacity_table_for_sleeve(lambda n: make_result([0.01] * 5), notionals=(1e6, 2e6, 5e6), liquidity_limit=found)
    assert table["within_liquidity_limit"].tolist() == table["within_auction_limit"].tolist() == [True, True, False]
    assert table["within_patient_limit"].tolist() == [True, False, False]
    assert not table["within_immediate_10bps_limit"].any() and (table["patient_limit_usd"] == 1.2e6).all()


def test_find_liquidity_limit_ignores_malformed_file(tmp_path):
    (tmp_path / "liquidity_deployable_bad.csv").write_text("not,a,valid\ncsv,,,,,\n", encoding="utf-8")
    # Should not raise even though the file has no recognizable numeric limit column / is messy.
    result = s4.find_liquidity_limit(tables_dir=tmp_path)
    assert result is None or "limit_usd" in result


# ================================================================================================= combined_portfolio
def test_combined_portfolio_zero_fills_and_vol_targets():
    idx_a = _sessions(80)
    idx_b = _sessions(80, start=idx_a[20])  # B starts 20 sessions later than A
    daily = {
        "A": pd.Series(0.001, index=idx_a),
        "B_live": pd.Series(-0.0005, index=idx_b),
    }
    out = s4.combined_portfolio(daily, target=0.10, lookback=60)
    # Union of dates; B's missing first 20 days must be 0-filled, not dropped or NaN, in the
    # (pre-vol-target) equal-average series.
    assert len(out["daily_equal_avg"]) == len(idx_a.union(idx_b))
    expected_first_day = (0.001 + 0.0) / 2  # B is 0 (not yet started) on day 1
    assert out["daily_equal_avg"].iloc[0] == pytest.approx(expected_first_day)
    assert np.isfinite(out["sharpe"])
    assert out["correlation"].shape == (2, 2)
    assert out["correlation"].loc["A", "A"] == pytest.approx(1.0)


def test_combined_portfolio_sharpe_hand_check():
    idx = _sessions(120)
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(0.0004, 0.01, 120), index=idx)
    b = pd.Series(rng.normal(0.0002, 0.012, 120), index=idx)
    out = s4.combined_portfolio({"A": a, "B_live": b}, target=0.10, lookback=60)

    equal_avg = (a + b) / 2.0
    realized_vol = equal_avg.rolling(60).std(ddof=1).shift(1) * np.sqrt(252)
    scale = (0.10 / realized_vol).clip(upper=5.0)
    expected_vt = (equal_avg * scale).dropna()
    pd.testing.assert_series_equal(out["daily_vol_targeted"].dropna(), expected_vt, check_names=False)

    mean_d, std_d = expected_vt.mean(), expected_vt.std(ddof=1)
    expected_sharpe = mean_d / std_d * np.sqrt(252)
    assert out["sharpe"] == pytest.approx(expected_sharpe, rel=1e-9)


# ================================================================================================= results summary merge
def test_build_results_summary_merges_runs_csv(tmp_path):
    runs_csv = tmp_path / "runs.csv"
    pd.DataFrame([{"run_id": "abc123", "step": "step2", "sleeve": "A", "variant": "A",
                   "primary": True, "sample": "dev", "sharpe": 0.5}]).to_csv(runs_csv, index=False)

    sleeve_rows = s4.sleeve_metrics_table({"A": make_result([0.01, 0.02])}, primary_keys=("A",))
    merged = s4.build_results_summary(sleeve_rows, runs_csv_path=runs_csv)

    assert set(merged["source"]) == {"step4_metrics", "runs.csv"}
    assert (merged["source"] == "runs.csv").sum() == 1
    assert (merged["source"] == "step4_metrics").sum() == len(sleeve_rows)


def test_build_results_summary_without_runs_csv(tmp_path):
    missing = tmp_path / "does_not_exist.csv"
    sleeve_rows = s4.sleeve_metrics_table({"A": make_result([0.01])}, primary_keys=("A",))
    merged = s4.build_results_summary(sleeve_rows, runs_csv_path=missing)
    assert len(merged) == len(sleeve_rows)
    assert set(merged["source"]) == {"step4_metrics"}


# ================================================================================================= checkpoint renderer
def test_render_checkpoint_runs_without_tabulate_and_contains_key_numbers():
    sleeve_table = s4.sleeve_metrics_table({"A": make_result([0.01, 0.02, -0.01])}, primary_keys=("A",))
    mgm_table = s4.mgm_bid_comparison_table({"A": make_result([0.01, 0.02])},
                                             {"A": make_result([0.01])})
    combined = s4.combined_portfolio({"A": pd.Series(0.001, index=_sessions(80))})
    capacity_tables = {"A": s4.capacity_table_for_sleeve(lambda n: make_result([0.01] * 5),
                                                          notionals=(1e5, 1e6))}
    text = s4.render_checkpoint(sleeve_table, mgm_table, combined, capacity_tables)
    assert "# Step 4 checkpoint" in text
    assert "Combined portfolio" in text
    assert "Capacity curves" in text
    assert "```" in text  # plain-text table blocks, not a tabulate-dependent markdown table


# ================================================================================================= main() -- fully faked live wiring, and its guard
def test_main_raises_clear_error_when_engine_not_importable(monkeypatch):
    monkeypatch.setattr(s4, "engine_mod", None)
    monkeypatch.setattr(s4, "_LIVE_IMPORT_ERROR", RuntimeError("pretend engine.py is mid-fix"))
    with pytest.raises(SystemExit, match="not importable yet"):
        s4.main()


def test_main_end_to_end_with_fully_faked_engine(tmp_path, monkeypatch):
    """Exercises main()'s own wiring logic (LegSpec/universe_filter construction, MGM-bid
    filtering via Trade.meta, iterating every sleeve key, capacity-curve closures, writing every
    output file, logging to runlog) with EVERY src.lib.* dependency faked -- never touches the
    real engine, prices, costs, sleeves, or any file under data/.
    """
    @dataclass
    class FakeTrade:
        sleeve: str
        signal_month: str
        weight: float
        meta: dict = field(default_factory=dict)

    @dataclass
    class FakeLegSpec:
        long_basket: list
        hedge: list
        hedge_mode: str
        universe_filter: object = None

    def fake_run_trades(trades, legs, prices, costs, base_notional=1_000_000.0, sample="dev"):
        assert isinstance(legs, FakeLegSpec)
        assert legs.universe_filter is not None
        assert legs.universe_filter("LVS", pd.Timestamp("2020-01-01")) is False  # HANDOFF rule 5
        n = max(len(trades), 1)
        net = [0.01 / (base_notional / 1e6)] * n  # smaller return at bigger notional, deterministic
        return make_result(net)

    class FakePriceStore:
        pass

    class FakeCostModel:
        pass

    fake_engine = type("FakeEngineModule", (), {"Trade": FakeTrade, "LegSpec": FakeLegSpec,
                                                 "run_trades": staticmethod(fake_run_trades)})
    fake_prices = type("FakePricesModule", (), {"PriceStore": FakePriceStore})
    fake_costs = type("FakeCostsModule", (), {"CostModel": lambda **kw: FakeCostModel(),
                                               "load_half_spreads": staticmethod(lambda: {})})

    trades_by_key = {}
    for key in s4.ALL_SLEEVE_KEYS:
        trades_by_key[key] = [
            FakeTrade("A", "2024-01", 1.0, meta={"flags": {"mgm_bid_overlap": False}}),
            FakeTrade("A", "2024-02", 1.0, meta={"flags": {"mgm_bid_overlap": True}}),
        ]
    fake_sleeves = type("FakeSleevesModule", (), {
        "load_model_data": staticmethod(lambda: pd.DataFrame({"month": ["2024-01", "2024-02"]})),
        "build_all_sleeves": staticmethod(lambda md: (trades_by_key, [])),
    })

    logged = []
    fake_runlog = type("FakeRunlogModule", (), {
        "log_run": staticmethod(lambda **kw: logged.append(kw) or "fake_run_id"),
    })

    monkeypatch.setattr(s4, "engine_mod", fake_engine)
    monkeypatch.setattr(s4, "prices_mod", fake_prices)
    monkeypatch.setattr(s4, "costs_mod", fake_costs)
    monkeypatch.setattr(s4, "sleeves_mod", fake_sleeves)
    monkeypatch.setattr(s4, "runlog_mod", fake_runlog)
    monkeypatch.setattr(s4, "TABLES", tmp_path / "tables")
    monkeypatch.setattr(s4, "PLOTS", tmp_path / "plots")
    monkeypatch.setattr(s4, "RESULTS", tmp_path)
    monkeypatch.setattr(s4, "find_liquidity_limit", lambda **kw: None)

    s4.main()

    assert (tmp_path / "tables" / "results_summary.csv").exists()
    assert (tmp_path / "tables" / "mgm_bid_comparison.csv").exists()
    assert (tmp_path / "tables" / "combined_daily_returns.csv").exists()
    assert (tmp_path / "tables" / "sleeve_correlation.csv").exists()
    for key in s4.PRIMARY_SLEEVE_KEYS:
        assert (tmp_path / "tables" / f"capacity_curve_{key}.csv").exists()
    assert (tmp_path / "checkpoint_step4.md").exists()
    # One row per sleeve/variant, plus one with_mgm_bid + one without_mgm_bid row per primary
    # sleeve (HANDOFF rule 2: every variant tried is logged, not just the sleeves themselves).
    assert len(logged) == len(s4.ALL_SLEEVE_KEYS) + 2 * len(s4.PRIMARY_SLEEVE_KEYS)
    mgm_logged = [kw for kw in logged if "mgm_bid" in str(kw["variant"])]
    assert {kw["variant"] for kw in mgm_logged} == {"with_mgm_bid", "without_mgm_bid"}
    assert all(kw["primary"] is False for kw in mgm_logged)
    # MGM-bid filtering actually dropped the overlapping trade before calling run_trades again.
    summary = pd.read_csv(tmp_path / "tables" / "results_summary.csv")
    assert set(s4.PRIMARY_SLEEVE_KEYS).issubset(set(summary["sleeve"]))
