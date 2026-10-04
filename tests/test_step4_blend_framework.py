"""
test_step4_blend_framework.py -- tests for src/step4_blend_framework.py (job "step4").

Runs the owner's REAL, UNMODIFIED strategy files (_framework/.../examples/strategies/dual_ma.py,
portfolio.py) through backtrader on a small SYNTHETIC OHLCV panel (never data/ohlcv_daily.csv, and
never the real Webull SDK/feed -- see the module docstring's two integration-point notes), so this
suite is fast, deterministic, and independent of any real data file. Covers: the webull_bt stub
imports cleanly and decodes sessions correctly, both strategies run end-to-end and produce a
sane daily-return series, the "existing portfolio" 0-fill alignment, and `blend_report`'s
correlation/blended-Sharpe math (independently hand-checked).

Run: python -m pytest tests/test_step4_blend_framework.py -q
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import src.step4_blend_framework as bf


# ================================================================================================= synthetic OHLCV fixture
def _make_long_ohlcv(symbols, n_days=120, seed=0, start="2022-01-03") -> pd.DataFrame:
    """A data/ohlcv_daily.csv-SHAPED long DataFrame (date, ticker, open/high/low/close, volume)
    for `symbols`, each a random-walk price series with enough history for both strategies'
    indicators (dual_ma's 20-day SMA, portfolio's 20-day lookback) to warm up well within n_days.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    rows = []
    for i, sym in enumerate(symbols):
        px = 50.0 + 10.0 * i
        for d in dates:
            px = max(1.0, px * (1.0 + rng.normal(0.0003, 0.015)))
            rows.append({"date": d, "ticker": sym, "open": px, "high": px * 1.001,
                         "low": px * 0.999, "close": px, "adj_close": px,
                         "volume": 1_000_000.0, "dollar_volume": px * 1_000_000.0})
    return pd.DataFrame(rows)


# ================================================================================================= webull_bt stub
def test_webull_bt_stub_installs_and_decodes_sessions():
    bf._install_webull_bt_stub()
    import sys
    timeutils = sys.modules["webull_bt.timeutils"]
    assert timeutils.decode_trading_session(0) == ""
    assert timeutils.decode_trading_session(2) == "RTH"
    assert timeutils.decode_trading_session(999) == "UNKNOWN"
    assert timeutils.decode_trading_session(float("nan")) == "UNKNOWN"  # int(nan) raises -> caught


def test_load_strategy_class_returns_the_owners_real_classes():
    dual_ma_cls = bf._load_strategy_class("dual_ma.py", "owner_dual_ma")
    portfolio_cls = bf._load_strategy_class("portfolio.py", "owner_portfolio")
    assert dual_ma_cls.__name__ == "DualMovingAverageStrategy"
    assert portfolio_cls.__name__ == "PortfolioMomentumStrategy"
    # Cached on a second call (no re-exec) -- same class object.
    assert bf._load_strategy_class("dual_ma.py", "owner_dual_ma") is dual_ma_cls


# ================================================================================================= run_dual_ma / run_portfolio_momentum
def test_run_dual_ma_produces_a_sane_daily_return_series():
    df = _make_long_ohlcv(["ZZZ"], n_days=150, seed=1)
    ret = bf.run_dual_ma(df, symbol="ZZZ", cash=1_000_000.0)
    assert isinstance(ret.index, pd.DatetimeIndex)
    assert len(ret) == 150
    assert ret.index.is_monotonic_increasing
    assert ret.abs().max() < 1.0  # no absurd single-day blowups on a smooth random walk
    # Some days should be genuinely non-zero once the strategy has entered a position.
    assert (ret != 0.0).any()


def test_run_portfolio_momentum_produces_a_sane_daily_return_series():
    symbols = ["AAA", "BBB", "CCC", "DDD"]
    df = _make_long_ohlcv(symbols, n_days=150, seed=2)
    ret = bf.run_portfolio_momentum(df, symbols=symbols, cash=1_000_000.0)
    assert len(ret) == 150
    assert ret.abs().max() < 1.0
    assert (ret != 0.0).any()


def test_run_dual_ma_raises_a_clear_error_for_a_missing_symbol():
    df = _make_long_ohlcv(["ZZZ"], n_days=40)
    with pytest.raises(ValueError, match="No rows for ticker"):
        bf.run_dual_ma(df, symbol="NOT_PRESENT")


# ================================================================================================= existing_portfolio_returns
def test_existing_portfolio_returns_zero_fills_unequal_ranges():
    idx_a = pd.bdate_range("2024-01-01", periods=10)
    idx_b = pd.bdate_range("2024-01-08", periods=10)  # starts later, extends further
    a = pd.Series(0.01, index=idx_a)
    b = pd.Series(-0.02, index=idx_b)
    out = bf.existing_portfolio_returns(a, b)
    assert len(out) == len(idx_a.union(idx_b))
    first_day = idx_a[0]
    assert out.loc[first_day] == pytest.approx((0.01 + 0.0) / 2.0)  # b not started yet -> 0
    last_day = idx_b[-1]
    assert out.loc[last_day] == pytest.approx((0.0 + -0.02) / 2.0)  # a already ended -> 0


# ================================================================================================= blend_report
def test_blend_report_hand_checked():
    idx = pd.bdate_range("2024-01-01", periods=100)
    rng = np.random.default_rng(3)
    ours = pd.Series(rng.normal(0.0006, 0.009, 100), index=idx)
    existing = pd.Series(rng.normal(0.0003, 0.011, 100), index=idx)

    report = bf.blend_report(ours, existing, weight_ours=0.4)

    expected_corr = np.corrcoef(ours.values, existing.values)[0, 1]
    assert report["correlation"] == pytest.approx(expected_corr, rel=1e-9)

    blended = 0.4 * ours + 0.6 * existing
    expected_sharpe = blended.mean() / blended.std(ddof=1) * np.sqrt(252)
    assert report["sharpe"] == pytest.approx(expected_sharpe, rel=1e-9)
    assert report["n_days"] == 100

    eq = (1.0 + blended).cumprod()
    expected_mdd = (eq / eq.cummax().clip(lower=1.0) - 1.0).min()
    assert report["max_drawdown"] == pytest.approx(expected_mdd, rel=1e-9)


def test_blend_report_aligns_on_intersection_only():
    idx_a = pd.bdate_range("2024-01-01", periods=10)
    idx_b = pd.bdate_range("2024-01-08", periods=10)
    # Tiny deterministic variation (not a constant series) so the correlation isn't a 0/0 NaN.
    ours = pd.Series([0.001 + 0.0001 * i for i in range(10)], index=idx_a)
    existing = pd.Series([0.002 - 0.0001 * i for i in range(10)], index=idx_b)
    report = bf.blend_report(ours, existing)
    overlap = idx_a.intersection(idx_b)
    assert report["n_days"] == len(overlap)
    assert len(overlap) > 0


def test_blend_report_empty_overlap_returns_nan_not_a_crash():
    ours = pd.Series(0.001, index=pd.bdate_range("2020-01-01", periods=5))
    existing = pd.Series(0.001, index=pd.bdate_range("2023-01-01", periods=5))
    report = bf.blend_report(ours, existing)
    assert report["n_days"] == 0
    assert pd.isna(report["sharpe"])
    assert pd.isna(report["correlation"])


# ================================================================================================= _dev_slice
def test_dev_slice_trims_to_dev_end():
    idx = pd.bdate_range("2024-12-01", periods=40)
    s = pd.Series(0.001, index=idx)
    trimmed = bf._dev_slice(s, dev_end="2024-12-20")
    assert trimmed.index.max() <= pd.Timestamp("2024-12-20")
    assert len(trimmed) < len(s)
