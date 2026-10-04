"""Tests for src/mft/backtest.py and src/mft/walkforward.py.   Run from the project root:
    python -m pytest -q sandbox/mft/backtest/test_backtest.py
(the maintained suite in tests/ is not touched; pytest.ini only collects tests/, so name this file explicitly)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import src  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.mft import backtest as bt  # noqa: E402
from src.mft import walkforward as wf  # noqa: E402


def test_selftest_has_no_failures():
    """Accounting identity, cost formula, look-ahead and fill-price checks of backtest.selftest()."""
    assert bt.selftest() == 0


def test_grid_has_144_distinct_configs():
    cs = wf.configs()
    assert len(cs) == 144
    assert len({wf.label(c) for c in cs}) == 144
    assert [c["id"] for c in cs][:2] == ["c000", "c001"]


def test_walk_forward_selects_on_the_past_only():
    """Config 0 is best before 2021 and terrible in 2021; config 1 is the opposite. The 2021 fold must still pick config 0
    (it only sees the past), and the out-of-fold series for 2021 must be config 0's 2021 P&L."""
    dates = pd.bdate_range("2018-05-01", "2024-12-31")
    rng = np.random.default_rng(0)
    n = len(dates)
    a = rng.normal(0, 1, n) + np.where(dates.year < 2021, 0.3, -0.5)
    b = rng.normal(0, 1, n) + np.where(dates.year < 2021, -0.3, 0.5)
    M = np.column_stack([a, b])
    cs = [{"id": "x0", "variant": "hedged", "theta": 0, "k_stop": 2, "tier": .05, "part_cap": .05},
          {"id": "x1", "variant": "hedged", "theta": 0, "k_stop": 2, "tier": .05, "part_cap": .05}]
    folds, oof = wf.walk_forward(dates, M, cs)
    f21 = folds[folds["test_year"] == 2021].iloc[0]
    assert f21["chosen"] == "x0"
    assert f21["test_sharpe"] < 0
    m = (oof["date"].dt.year == 2021).to_numpy()
    assert np.allclose(oof.loc[m, "pnl"].to_numpy(), a[np.asarray(dates.year == 2021)])
    assert len(oof) == int(((dates.year >= wf.FIRST_TEST_YEAR) & (dates.year <= wf.LAST_TEST_YEAR)).sum())


def test_sharpe_and_drawdown_helpers():
    x = np.array([1.0, -1.0, 1.0, -1.0, 1.0, 1.0])
    assert abs(bt.sharpe(x) - x.mean() / x.std(ddof=1) * np.sqrt(252)) < 1e-12
    assert bt.max_drawdown([1, -2, 1, 1, -3]) == -3.0
    assert np.isnan(bt.sharpe([0.0, 0.0, 0.0]))


def test_placebo_events_keep_counts_and_unlink_dates():
    from src.bot import inventory as inv
    p0 = bt.load_prepared("hedged")
    p1 = wf.placebo_events("hedged", seed=1)
    assert isinstance(p1, inv.PreparedEvents)
    assert {k: len(v[0]) for k, v in p0.groups.items()} == {k: len(v[0]) for k, v in p1.groups.items()}
    # the same dates are used (sorted list per key unchanged) but the payloads (signed strengths) now sit on other dates
    assert all(np.array_equal(p0.groups[k][0], p1.groups[k][0]) for k in p0.groups)
    assert not all(np.array_equal(p0.groups[k][2], p1.groups[k][2]) for k in p0.groups)
