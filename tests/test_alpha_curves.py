"""Curves (src/cme/alpha/curves.py) on made-up quotes: the profit of a spread is that of the same two contracts, and old quotes earn nothing."""
import numpy as np
import pandas as pd
import pytest

from src.cme import alpha_lab as lab
from src.cme.alpha import curves
from src.cme.universe import Contract

A, B, C = 20100300, 20100600, 20100900


def rows(*r) -> pd.DataFrame:
    """Each row: price, contract, carry, contract, forward, contract."""
    cols = ["PRICE", "PRICE_CONTRACT", "CARRY", "CARRY_CONTRACT", "FORWARD", "FORWARD_CONTRACT"]
    return pd.DataFrame(r, columns=cols, index=pd.bdate_range("2010-01-04", periods=len(r))).astype(float)


def test_profit_is_that_of_the_same_contracts_through_a_roll():
    x = rows((100, A, 103, B, 103, B), (101, A, 103.5, B, 103.5, B), (105, B, 102, A, 107, C), (106, B, np.nan, A, 107.5, C))
    s = curves.spread_market(x, 0.1)
    assert s["level"].tolist() == [-3, -2.5, -3, -1.5]
    assert s["chg"].tolist() == pytest.approx([0, 0.5, -0.5, 0])           # the last night: A has no quote, B - C is a new pair
    assert s["roll"].tolist() == [0, 0, 1, 0] and s["lost"].tolist() == [0, 0, 1, 0]
    assert s["slope"].iloc[0] == pytest.approx(-12)


def test_an_old_leg_is_no_quote_and_its_move_is_booked_later():
    x = rows((100, A, 103, B, 103, B), (104, A, 103, B, 103, B), (104.5, A, 107.5, B, 107.5, B))
    s = curves.spread_market(x, 0.1)
    assert len(s) == 2 and s["chg"].tolist() == [0, 0]                     # not +4 and then -4
    quiet = rows((100, A, 103, B, 103, B), (100.1, A, 103, B, 103, B))
    assert len(curves.spread_market(quiet, 0.1)) == 2                      # one tick is no contradiction


def test_butterfly_weights_and_profit():
    x = rows((100, B, 98, A, 103, C), (101, B, 98.5, A, 103.5, C))
    s = curves.spread_market(x, 0.1, legs=3)
    assert s["level"].iloc[0] == pytest.approx(98 - 200 + 103) and s["chg"].iloc[1] == pytest.approx(0.5 - 2 + 0.5)
    assert s["slope"].iloc[0] == pytest.approx(-8) and s["slope2"].iloc[0] == pytest.approx(-12)


def made_up(n: int = 1500, k: int = 6, seed: int = 3) -> dict:
    rng, days = np.random.default_rng(seed), pd.bdate_range("2006-01-02", periods=n)
    per = []
    for _ in range(k):
        chg = rng.normal(0, 0.2, n)
        level = np.cumsum(chg)
        roll = np.zeros(n)
        roll[40::60] = 1
        per.append(pd.DataFrame({"level": level, "chg": chg, "slope": 4 * level, "slope2": 2 * level + rng.normal(0, 1, n), "near": 50 + np.cumsum(rng.normal(0, 1, n)), "roll": roll, "lost": 0.0}, days))
    cls = ["ENERGY", "GRAINS", "METALS", "MEATS", "RATES", "VOL"]
    return curves.assemble(per, [Contract(f"S{i}", "", "", cls[i % 6], 1000, 0.01, 2.5, "") for i in range(k)], [0.01] * k)


def test_simulator_by_hand():
    p = made_up(k=1)
    want = pd.DataFrame(1.0, p["chg"].index, p["chg"].columns)
    r, dear = curves.simulate(want, p), curves.simulate(want, p, cost=2, slack=0.25)
    assert r["gross"].equals(dear["gross"]) and np.allclose(dear["cost"], 2 * r["cost"]) and r["cost"].sum() > 0
    assert r["gross"].std() * 252**0.5 == pytest.approx(0.10, rel=0.15)
    first = np.flatnonzero(r["cost"])[0]
    assert r["gross"].iloc[:first + 1].eq(0).all()                         # nothing is earned before the first order is filled
    with lab.stressed(cost=2, delay=1):
        s = curves.simulate(want, p)
    assert np.flatnonzero(s["cost"])[0] == first + 1


def test_perfect_foresight_of_the_same_day_earns_nothing_and_of_the_day_after_a_lot():
    p = made_up()
    same = curves.simulate(np.sign(p["chg"]), p, cost=0, slack=0)["net"]
    ahead = curves.simulate(np.sign(p["chg"].shift(-2)), p, cost=0, slack=0)["net"]
    assert abs(lab.regression(same.to_numpy(), np.empty((len(same), 0)))[0][0] / same.std() * 252**0.5) < 1.5
    assert ahead.mean() / ahead.std() * 252**0.5 > 10


def test_no_signal_reads_the_future():
    p, f = made_up(), made_up(seed=4)
    cut = 1000
    a = curves.futures_wants(p, f)
    q, g = ({k: v.copy() for k, v in x.items()} for x in (p, f))
    for x in (q, g):
        for k in ("level", "chg", "slope", "slope2", "near"):
            x[k].iloc[cut:] = x[k].iloc[cut:] * -7 + 3
    b = curves.futures_wants(q, g)
    assert len(a) > 30
    for k in a:
        pd.testing.assert_frame_equal(a[k][0].iloc[:cut], b[k][0].iloc[:cut], obj=k)
        x, y = curves.simulate(*a[k][:2])["net"], curves.simulate(*b[k][:2])["net"]
        assert np.allclose(x.iloc[:cut], y.iloc[:cut], atol=1e-15), k


def test_bouncing_quotes_are_not_trusted():
    p = made_up(k=2)
    noise = np.random.default_rng(1).normal(0, 1, len(p["chg"]))
    p["chg"]["S0"] += np.diff(noise, prepend=0.0)                          # quotes of unequal moments: the error comes back the next day
    t = curves.trusted(p["chg"], p["ok"]).iloc[600:]
    assert not t["S0"].any() and t["S1"].all()


def test_calendar():
    d = pd.DatetimeIndex(["2010-03-01", "2010-03-05", "2010-03-08", "2010-03-31"])
    assert curves.working_day(d).tolist() == [1, 5, 6, 23] and curves.left_in_month(d).tolist() == [23, 19, 18, 1]


def test_hedge_finds_the_weights():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(0, 1, (400, 2)), columns=["a", "b"])
    h = curves.hedge(0.5 * X["a"] - 2 * X["b"], X)
    assert np.allclose(h.iloc[100:], [0.5, -2])


def test_the_locked_years_stay_locked(monkeypatch):
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    with pytest.raises(PermissionError):
        curves.run("2019-01-31")
