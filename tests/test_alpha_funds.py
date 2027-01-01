"""The fund module on made-up prices whose truth is known."""
import numpy as np
import pandas as pd
import pytest

from src.cme import alpha_lab as lab
from src.cme.alpha import funds as F


def world(names, n=800, seed=0, vol=0.01, start="2004-01-05", night=0.0, day=0.0):
    """The tables of `tables()` for made-up funds at 50 dollars; night and day are the average returns of each part."""
    days = pd.bdate_range(start, periods=n)
    rng = np.random.default_rng(seed)
    make = lambda mean: pd.DataFrame(rng.normal(mean, vol, (n, len(names))), days, names)                                    # noqa: E731
    a, b = make(night), make(day)
    total = (1 + a) * (1 + b) - 1
    ones = pd.DataFrame(1.0, days, names)
    return {"close": 50 * (1 + total).cumprod(), "seen": ones > 0, "good_open": ones > 0, "night": a, "day": b, "total": total, "div": ones * 0, "side": ones * 0.001,
            "money": ones * 1e6, "bill": pd.Series(0.0, days)}


def test_slow_trades_start_one_close_later():
    p = world(["AAA"], 10)
    d = p["seen"].index
    w = pd.DataFrame({"AAA": [np.nan, 1, np.nan, np.nan, 0, np.nan, np.nan, np.nan, np.nan, np.nan]}, d)
    r = F.account(p, w)
    assert list(np.flatnonzero(r["gross"])) == [3, 4, 5]                                 # decided on row 1, bought at the close of 2, sold at the close of 5
    assert np.isclose(r["gross"].iloc[3], p["total"]["AAA"].iloc[3]) and np.isclose(r["cost"].iloc[2], 0.001)
    assert list(np.flatnonzero(r["cost"])) == [2, 5]
    with lab.stressed(cost=2, delay=1):
        late = F.account(p, w)
    assert list(np.flatnonzero(late["gross"])) == [4, 5, 6] and np.isclose(late["cost"].iloc[3], 0.002)


def test_nights_and_days_by_hand():
    p = world(["AAA"], 6)
    one, none = pd.DataFrame({"AAA": [0, 1.0, 0, 0, 0, 0]}, p["seen"].index), pd.DataFrame({"AAA": np.zeros(6)}, p["seen"].index)
    day = F.account(p, none, one)
    assert np.isclose(day["gross"].iloc[2], p["day"]["AAA"].iloc[2]) and np.isclose(day["cost"].iloc[2], 0.003)     # twice the cost at the open, once at the close
    assert day["gross"].drop(day.index[2]).eq(0).all()
    night = F.account(p, one, none)
    assert np.isclose(night["gross"].iloc[3], p["night"]["AAA"].iloc[3]) and np.isclose(night["cost"].sum(), 0.003)
    both = F.account(p, one * 0 + 1, one * 0 + 1)
    assert np.allclose(both["cost"].iloc[2:], 0)                                          # the same weight all the time is not traded
    lost = {**p, "good_open": p["good_open"] & False}
    assert F.account(lost, none, one)["gross"].eq(0).all()                                # no order without a price at the open


def test_shorts_pay_to_borrow():
    p = world(["SDS", "SPY"], 300, vol=0.0)
    for name, fee in (("SDS", 0.04), ("SPY", 0.01)):
        r = F.account(p, pd.DataFrame({name: -1.0}, p["seen"].index))
        assert np.isclose(r["gross"].iloc[2:].mean() * 252, -fee)


def test_sized_reaches_its_volatility_and_does_not_look_ahead():
    p = world(["AAA", "BBB"], 1500, seed=2)
    w = pd.DataFrame({"AAA": 0.3, "BBB": -0.3}, p["seen"].index)
    r = F.sized(p, w)
    assert 0.08 < r.iloc[300:].std() * 252**0.5 < 0.12
    q = {k: v.copy() for k, v in p.items()}
    for k in ("total", "night", "day"):
        q[k].iloc[1000:] *= -3
    assert np.allclose(F.sized(q, w).iloc[:1000], r.iloc[:1000])


def test_ranks_and_calendar():
    s = pd.DataFrame([[1, 2, 3, 4, 5, 6.0], [1, np.nan, 3, 4, 5, 6]], columns=list("abcdef"))
    w = F.ranks(s)
    assert list(w.iloc[0]) == [-0.5, -0.5, 0, 0, 0.5, 0.5] and w.iloc[1].eq(0).all()
    x = pd.DataFrame({"a": 1.0}, pd.bdate_range("2010-01-04", periods=60))
    assert all(day.day <= 4 for day in F.ends(x).dropna().index[1:])
    assert F.every(x, 5).dropna().index[3] == F.every(x.iloc[7:], 5).dropna().index[2]     # the count does not depend on where the data begin


def january_world(jump):
    names = F.MUNI[:15]
    p = world(names + ["IEF"], 2600, seed=4, vol=0.002)
    fell = names[:5]
    d = p["seen"].index
    for y in range(2004, 2014):
        year = np.flatnonzero((d.year == y) & (d.month > 1) & (d.month < 12))
        p["total"].loc[d[year], fell] -= 0.001
        p["total"].loc[(d >= f"{y}-12-20") & (d <= f"{y + 1}-01-20"), fell] += jump
    p["close"] = 50 * (1 + p["total"]).cumprod()
    return p, fell


def test_january_buys_the_losers_and_is_out_after_the_season():
    p, fell = january_world(0.003)
    w = F.january(p, F.MUNI, "IEF")
    first = w.loc["2006-12-15"]
    assert set(first.index[first > 0.1]) == set(fell) and np.isclose(first[fell].sum(), 1)
    held = w.ffill().fillna(0).drop(columns="IEF").sum(axis=1)
    assert held[(held.index.month > 1) & (held.index.month < 12)].eq(0).all()
    assert F.account(p, w)["net"].sum() > 0.3
    q, _ = january_world(0.0)
    assert abs(F.account(q, F.january(q, F.MUNI, "IEF"))["net"].sum()) < 0.15
    junk = {k: v.copy() for k, v in p.items()}
    junk["close"].iloc[1500:] *= 7
    junk["total"].iloc[1500:] *= -5
    pd.testing.assert_frame_equal(F.january(junk, F.MUNI, "IEF").iloc[:1500], w.iloc[:1500])


def test_gap_buys_only_the_cheap_fund():
    p = world(["TWN", "EWT"], 900, seed=5)
    p["total"]["TWN"] = p["total"]["EWT"] + np.random.default_rng(6).normal(0, 0.001, 900)
    p["total"].iloc[600:610, p["total"].columns.get_loc("TWN")] -= 0.02
    w = F.gap(p, {"TWN": "EWT"}, 120).ffill()
    assert w["TWN"].iloc[612:630].max() > 0 and w["EWT"].iloc[612:630].min() < 0 and w["TWN"].min() == 0


def test_without_and_lock():
    r = pd.Series(1.0, pd.bdate_range("2007-06-01", "2010-06-01"))
    x = F.without(r, 2009)
    assert x["2008-12-01":"2009-02-28"].eq(0).all() and x[:"2008-11-30"].eq(1).all() and x["2009-03-02":].eq(1).all()
    with pytest.raises(PermissionError):
        F.run("2019-06-28")
    assert "DHY" not in F.ALL
    from src.cme.alpha import discounts
    assert not F.CANDIDATES and "january_all" in discounts.CANDIDATES            # one trade must not enter the book twice


def test_peek_compares_the_wanted_weights(monkeypatch):
    """A choice that knows the next day earns its profit only after the date of the junk: the weights must show it."""
    days = pd.bdate_range("2004-01-05", periods=1500)
    r = pd.DataFrame(np.random.default_rng(8).normal(0, 0.01, (1500, 9)), days, list("abcdefghi"))

    def run(end, ahead):
        total = lab._spoil(1 + r, 0.05, "r") - 1
        ones = pd.DataFrame(1.0, days, r.columns)
        p = {"total": total, "seen": ones > 0, "side": ones * 0.001, "bill": pd.Series(0.0, days)}
        return F.sized(p, F.every(F.ranks(-total.rolling(5).sum().shift(-ahead)), 5)).to_frame("x")
    cuts = [str(d.date()) for d in F.every(r, 5).dropna(how="all").index[[150, 200]]]
    assert lab.peek(lambda end: run(end, 0), cuts=cuts) == {c: [] for c in cuts}
    assert all(any(b.startswith("positions") for b in bad) for bad in lab.peek(lambda end: run(end, 1), cuts=cuts).values())
