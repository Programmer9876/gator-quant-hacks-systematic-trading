"""The account with borrowed money, by hand."""
import numpy as np
import pandas as pd
import pytest

from src.cme import engine, margin_account as A
from src.cme.data import load_panel, save_panel
from src.cme.synthetic import make_panel


def series(x):
    return pd.Series(x, pd.bdate_range("2008-01-01", periods=len(x)), dtype=float)


def test_without_leverage_it_is_the_market():
    g = series([0.0, 0.01, -0.02, 0.03])
    a = A.account(g, g * 0 + 0.25, 1.0)
    assert np.allclose(a["equity"], (1 + g).cumprod()) and a["calls"] == 0


def test_the_loan_costs_only_what_is_borrowed():
    g = series([0.0] * 253)
    assert np.isclose(A.account(g, g + 0.25, 2.0, loan=0.0252)["equity"].iloc[-1], (1 - 0.0001) ** 252, rtol=1e-3)
    assert A.account(g, g + 0.25, 1.0, loan=0.0252)["equity"].iloc[-1] == 1


def test_margin_call_is_met_one_day_later():
    g = series([0.0, -0.25, -0.10, 0.0, 0.10])                 # three times: 3 x 0.75 = 2.25 of stock on 0.25 of equity needs 0.56
    a = A.account(g, g * 0 + 0.25, 3.0)
    assert a["calls"] == 1 and a["days"] == [g.index[2]]
    e = 0.25 - 0.225                                           # the call comes at the close of day 1, the sale after the loss of day 2
    assert np.isclose(a["equity"].iloc[2], e)
    assert np.isclose(a["equity"].iloc[4], e * (1 + 0.6 / 0.25 * 0.10))


def test_ruin_ends_it():
    a = A.account(series([0.0, -0.4, 0.5]), series([0.25] * 3), 3.0)
    assert a["ruined"] and a["equity"].iloc[-1] <= 1e-3


def test_fixed_unit_keeps_its_need():
    g = series([0.0, -0.10, 0.0])
    a = A.account(g, g * 0 + 0.45, 2.0, drift=False)           # 2 units on 0.8 of equity: 2.5 x 0.45 > 1
    assert a["calls"] == 1


def test_the_brake_knows_only_the_past():
    share = A.careful(0.10)
    assert share(0, np.array([])) == 1 and share(3, np.array([1.0, 1.2, 1.0])) == 0.5 and share(2, np.array([1.0, 0.95])) == 1


def test_black_parity():
    c, p = (A.black(100.0, 95.0, 0.1, 0.99, x) for x in (False, True))
    assert np.isclose(c - p, 0.99 * 5)


def test_a_hole_in_the_margin_is_no_free_leverage():
    g = series([0.0, -0.25, -0.05, 0.0])
    for gain, need, size in ((g, g * np.nan, 3.0), (g.where(g != -0.25), g * 0 + 0.25, 1.0), (g, g * 0, 1.0), (g, g * 0 + 0.25, -2.0)):
        with pytest.raises(ValueError):                        # each of them went on without a margin call, or with an equity of NaN
            A.account(gain, need, size)
    assert (A.account(g, g * 0 + 0.25, 0.0)["equity"] == 1).all()


@pytest.fixture
def panel(tmp_path, monkeypatch):
    if engine.binary() is None:
        pytest.skip("cme_engine is not built and there is no bash or g++ here to build it")
    save_panel(make_panel(1700, 3, 4, seed=3, trend=1.0, start="2001-01-02"), tmp_path / "panel_dev")
    monkeypatch.setattr(A, "CME_DATA", tmp_path)
    return load_panel(tmp_path / "panel_dev")


def test_two_halves_of_a_contract_are_one_contract(panel):
    """Trend and carry stand in one account: their wishes are added and rounded once. Rounded apart, two wishes of 0.4 were nothing, and a contract could be
    held long and short at once and paid for twice."""
    kw = dict(capital=1e6, start=20020101)
    want, (_, _, held) = A.classic(**kw)[2], A.classic(whole=True, **kw)
    ok = panel["ok"] == 1
    assert (held == held.round()).all().all() and held.abs().sum().sum() > 0
    assert (np.abs(held - want).to_numpy()[ok] <= 0.6 + 1e-9).all()
    assert (held.diff().iloc[1:].to_numpy()[~ok[1:]] == 0).all()


def test_the_profit_of_given_contracts_is_that_of_the_simulator(panel):
    """The same contracts, the same money: checked where the simulator held them itself, with trades, rolls and the dear years before 2005."""
    stem = A.CME_DATA / "panel_dev"
    engine.run("dump", "whole", panel=stem, what="combo_trend", out=stem.with_name("x"), capital=1e6, **{"from": 20020101})
    net = engine.read_series(f"{stem.with_name('x')}.csv")["net"]
    mine = pd.Series(A.profit(panel, engine.read_table(f"{stem.with_name('x')}.held"), 1e6), panel["dates"]).loc[net.index]
    assert net.abs().sum() > 0.1 and np.allclose(mine, net, atol=1e-12)


def test_whole_contracts_wait_for_a_clear_wish_and_a_quote():
    want = np.array([[0.4], [0.55], [0.65], [0.45], [0.35], [-0.7], [-0.7]])
    ok = np.array([[1], [1], [1], [1], [1], [0], [1]])
    assert A.whole_contracts(want, ok)[:, 0].tolist() == [0, 0, 1, 1, 0, 0, -1]
