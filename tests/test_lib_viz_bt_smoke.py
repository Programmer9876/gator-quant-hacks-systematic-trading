"""
Smoke tests for src/lib/plots.py, report_html.py and bt_crosscheck.py.

Everything here uses synthetic, in-memory data (no real files under data/,
no dependency on get_market_data.py having run) per ENGINE_SPEC: "all loaders
must work with injected data." The bt_crosscheck integration test
(test_crosscheck_trades_full_integration) additionally needs src.lib.engine/
prices/costs, which are being written in parallel by another agent; it
pytest.importorskip()s src.lib.engine so it SKIPS (not fails, not errors)
until that module exists, while every other test here is fully standalone
and should pass regardless.

Run with: python -m pytest tests/test_lib_viz_bt_smoke.py -q
"""
import numpy as np
import pandas as pd
import pytest

from src.lib import plots, report_html, bt_crosscheck as btc


# ---------------------------------------------------------------- plots.py

def test_equity_and_drawdown_writes_png(tmp_path):
    idx = pd.bdate_range("2024-01-02", periods=40)
    rng = np.random.default_rng(0)
    rets = {
        "Sleeve A": pd.Series(rng.normal(0.0005, 0.01, len(idx)), index=idx),
        "Sleeve B": pd.Series(rng.normal(0.0002, 0.015, len(idx)), index=idx),
    }
    path = tmp_path / "equity.png"
    out = plots.equity_and_drawdown(rets, "Test equity", path)
    assert out == path
    assert path.exists() and path.stat().st_size > 0


def test_equity_and_drawdown_single_series(tmp_path):
    # Single series: no legend required, but must still render cleanly.
    idx = pd.bdate_range("2024-01-02", periods=20)
    rets = {"Combined": pd.Series(0.001, index=idx)}
    path = tmp_path / "equity_single.png"
    out = plots.equity_and_drawdown(rets, "Single series", path)
    assert out.exists() and out.stat().st_size > 0


def test_event_study_writes_png(tmp_path):
    offsets = list(range(-3, 6))
    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.normal(0, 0.01, (len(offsets), 15)), index=offsets)
    path = tmp_path / "event.png"
    out = plots.event_study(df, path, title="Release-day reaction")
    assert out.exists() and out.stat().st_size > 0


def test_capacity_writes_png(tmp_path):
    df = pd.DataFrame({
        "notional": [1e5, 2.5e5, 5e5, 1e6, 2e6, 5e6, 1e7, 2e7],
        "sharpe": [1.8, 1.75, 1.7, 1.6, 1.4, 1.0, 0.4, 0.1],
    })
    path = tmp_path / "capacity.png"
    out = plots.capacity(df, path)
    assert out.exists() and out.stat().st_size > 0


def test_capacity_missing_column_raises(tmp_path):
    df = pd.DataFrame({"notional": [1e5, 1e6]})
    with pytest.raises(ValueError):
        plots.capacity(df, tmp_path / "bad.png")


def test_corr_heatmap_from_returns(tmp_path):
    idx = pd.bdate_range("2024-01-02", periods=30)
    rng = np.random.default_rng(2)
    df = pd.DataFrame(rng.normal(0, 0.01, (30, 3)), index=idx, columns=["A", "B", "C"])
    path = tmp_path / "corr_returns.png"
    out = plots.corr_heatmap(df, path)
    assert out.exists() and out.stat().st_size > 0


def test_corr_heatmap_from_matrix(tmp_path):
    mat = pd.DataFrame([[1.0, 0.3], [0.3, 1.0]], index=["A", "B"], columns=["A", "B"])
    path = tmp_path / "corr_matrix.png"
    out = plots.corr_heatmap(mat, path)
    assert out.exists() and out.stat().st_size > 0


# ---------------------------------------------------------------- report_html.py

def test_write_report_self_contained(tmp_path):
    import plotly.graph_objects as go

    png_path = tmp_path / "mini.png"
    plots.equity_and_drawdown(
        {"X": pd.Series([0.001] * 10, index=pd.bdate_range("2024-01-02", periods=10))},
        "mini", png_path,
    )
    fig = go.Figure(go.Scatter(x=[1, 2, 3], y=[1, 4, 9]))

    sections = [{
        "title": "Section 1",
        "kpis": {"Sharpe": 1.234, "Max DD": "-12.3%", "Trades": 42},
        "plots": [fig, png_path],
    }]
    out_path = tmp_path / "report.html"
    out = report_html.write_report(sections, out_path, title="Smoke report")
    html = out.read_text(encoding="utf-8")

    assert out == out_path
    assert "Smoke report" in html
    assert "Section 1" in html
    assert "Sharpe" in html and "1.234" in html
    assert "cdn.plot.ly" in html          # plotly.js pulled from CDN, once
    assert html.count("cdn.plot.ly") == 1  # not repeated for the 2nd+ figure
    assert "base64" in html               # PNG embedded inline, no sibling file


def test_write_report_multiple_sections_no_kpis(tmp_path):
    # A section with no kpis/plots should still render without raising.
    sections = [
        {"title": "Empty section"},
        {"title": "Numbers only", "kpis": {"Hit rate": 0.55, "Loss": -0.02}},
    ]
    out = report_html.write_report(sections, tmp_path / "report2.html")
    html = out.read_text(encoding="utf-8")
    assert "Empty section" in html and "Numbers only" in html
    assert 'class="kpi-value pos"' in html  # Hit rate (0.55) colored positive
    assert 'class="kpi-value neg"' in html  # Loss (-0.02) colored negative


# ---------------------------------------------------------------- bt_crosscheck.py

def _toy_bars(n=12, start_price=100.0, start="2024-01-02", step=1.0):
    """Deterministic daily OHLC: open rises by `step`/day, close = open + 0.5."""
    dates = pd.bdate_range(start, periods=n)
    opens = start_price + step * np.arange(n)
    closes = opens + 0.5
    return pd.DataFrame(
        {"open": opens, "high": closes + 0.3, "low": opens - 0.3, "close": closes, "volume": 1000.0},
        index=dates,
    )


def test_bt_round_trip_matches_hand_calc():
    bars = _toy_bars()
    entry_date = bars.index[3]
    exit_date = bars.index[7]
    result = btc.bt_round_trip("TST", bars, entry_date, exit_date, size=10)

    expected_entry = bars.loc[entry_date, "open"]
    expected_exit = bars.loc[exit_date, "close"]
    expected_ret = expected_exit / expected_entry - 1.0

    assert result["bt_entry_fill"] == pytest.approx(expected_entry)
    assert result["bt_exit_fill"] == pytest.approx(expected_exit)
    assert result["expected_entry_fill"] == pytest.approx(expected_entry)
    assert result["expected_exit_fill"] == pytest.approx(expected_exit)
    assert result["bt_gross_ret"] == pytest.approx(expected_ret, abs=1e-9)


def test_bt_round_trip_no_prior_history_raises():
    bars = _toy_bars()
    with pytest.raises(ValueError):
        # entry_date is the very first bar -> no session to place the early order on
        btc.bt_round_trip("TST", bars, bars.index[0], bars.index[5])


def test_bt_round_trip_no_trailing_history_raises():
    bars = _toy_bars()
    with pytest.raises(ValueError):
        # exit_date is the very last bar -> backtrader never gets to MATCH
        # the cheat-on-close exit order (only submit it) without a trailing bar
        btc.bt_round_trip("TST", bars, bars.index[3], bars.index[-1])


def test_bt_round_trip_bad_date_order_raises():
    bars = _toy_bars()
    with pytest.raises(ValueError):
        btc.bt_round_trip("TST", bars, bars.index[7], bars.index[3])


def test_combine_trade_legs_matches_hand_calc():
    leg_rets = {"MGM": 0.02, "WYNN": 0.04, "RRR": -0.01, "BYD": 0.03}
    basket_ret = (0.02 + 0.04) / 2
    hedge_ret = -1.0 * 1.0 * ((-0.01 + 0.03) / 2)

    got_long = btc.combine_trade_legs(leg_rets, basket=["MGM", "WYNN"], hedge=["RRR", "BYD"],
                                       hedge_ratio=1.0, side=1.0)
    assert got_long == pytest.approx(basket_ret + hedge_ret)

    # A short trade (side=-1) flips both the basket's and the hedge's sign
    # relative to the long case -- the combination is odd in `side`.
    got_short = btc.combine_trade_legs(leg_rets, basket=["MGM", "WYNN"], hedge=["RRR", "BYD"],
                                        hedge_ratio=1.0, side=-1.0)
    assert got_short == pytest.approx(-(basket_ret + hedge_ret))


def test_combine_trade_legs_no_hedge():
    leg_rets = {"MGM": 0.02, "WYNN": 0.04}
    got = btc.combine_trade_legs(leg_rets, basket=["MGM", "WYNN"], hedge=[], hedge_ratio=0.0, side=1.0)
    assert got == pytest.approx((0.02 + 0.04) / 2)


def test_crosscheck_trades_full_integration():
    """End-to-end: engine.run_trades vs backtrader, on a tiny synthetic
    2-symbol-basket + 1-symbol-hedge dataset. Skips cleanly (not a failure)
    if src.lib.engine (built in parallel by another agent) doesn't exist yet.
    """
    pytest.importorskip("src.lib.engine", reason="engine.py not built yet (parallel workstream)")
    pytest.importorskip("src.lib.prices", reason="prices.py not built yet (parallel workstream)")
    pytest.importorskip("src.lib.costs", reason="costs.py not built yet (parallel workstream)")
    from src.lib.engine import Trade, LegSpec

    dates = pd.bdate_range("2024-01-02", periods=15)
    rng = np.random.default_rng(42)
    rows = []
    for sym, start_px in {"MGM": 40.0, "WYNN": 90.0, "RRR": 50.0}.items():
        px = start_px + np.cumsum(rng.normal(0, 0.3, len(dates)))
        for d, p in zip(dates, px):
            rows.append({"date": d, "ticker": sym, "open": p, "high": p + 0.4,
                         "low": p - 0.4, "close": p + 0.1, "adj_close": p + 0.1,
                         "volume": 10_000.0, "dollar_volume": 10_000.0 * p})
    daily_ohlc = pd.DataFrame(rows)

    legs = LegSpec(long_basket=["MGM", "WYNN"], hedge=["RRR"], hedge_mode="dollar", universe_filter=None)
    trades = [
        Trade(sleeve="A", signal_month="2024-01", info_ts=dates[2].tz_localize("America/New_York"),
              exit_rule=("close_on", dates[8]), weight=1.0),
    ]

    out = btc.crosscheck_trades(trades, legs, daily_ohlc, base_notional=1_000_000.0, sample="dev")
    assert out["n_trades"] >= 1
    assert out["max_abs_diff"] < 1e-6, out["per_trade"]
