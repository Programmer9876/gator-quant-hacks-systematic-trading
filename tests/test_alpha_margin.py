"""The margin module on made-up markets whose truth is known."""
import numpy as np
import pandas as pd

from src.cme import alpha_lab as lab
from src.cme.alpha import margin as M


def days(n=900):
    return pd.bdate_range("2004-01-01", periods=n)


def test_financing_finds_the_rate_inside_the_quotes(monkeypatch):
    d = days()
    price = pd.DataFrame(1000.0, d, [*M.INDEX, *M.METAL, "_IRX"])
    price["_IRX"] = 2.0
    carry = -0.03 * price                                        # the later contract is 3% a year dearer
    ok = pd.DataFrame(1.0, d, price.columns)
    ok.iloc[5] = 0.0
    fund = pd.DataFrame({"close": 100.0, "dividend": np.where(np.arange(len(d)) % 63 == 0, 0.5, 0.0)}, d)      # 2% a year
    monkeypatch.setattr(lab, "yahoo", lambda t, end: fund)
    f = M.financing({"price": price, "carry": carry, "ok": ok}, "2010-01-01")
    assert np.isclose(f["GC"].iloc[300], 0.01)
    assert np.isclose(f["ES"].iloc[-1], 0.03, atol=0.006)        # 3% + 2% dividends - 2% bills
    assert f["GC"].isna().iloc[5] and f["ES"].iloc[:200].isna().all()


def test_richness_is_against_its_own_past_and_knows_no_future():
    d = days()
    x = pd.DataFrame({"ES": np.random.default_rng(1).normal(0, 0.001, len(d))}, d)
    x.iloc[600:] += 0.01
    z = M.richness(x)
    assert z["ES"].iloc[620:640].min() > 1.5
    y = x.copy()
    y.iloc[700:] = 9.0
    pd.testing.assert_frame_equal(M.richness(y).iloc[:700], z.iloc[:700])


def test_cheapest_is_neutral_and_long_the_cheap():
    d = days(100)
    f = pd.DataFrame({"ES": 0.00, "NQ": 0.01, "YM": -0.01, "RTY": np.nan}, d)
    w = M.cheapest(f)
    assert w["YM"].iloc[-1] == 1 and w["NQ"].iloc[-1] == -1 and np.allclose(w.sum(axis=1), 0)
    assert M.cheapest(f[["ES", "NQ"]]).isna().all().all()


def test_flat_beta_has_no_exposure_to_the_common_move():
    d = days(2000)
    rng = np.random.default_rng(3)
    common = rng.normal(size=len(d))
    size = np.array([0.001, 0.002, 0.01, 0.02])
    z = pd.DataFrame({s: 0.9 * common + 0.436 * rng.normal(size=len(d)) for s in "abcd"}, d)
    pct = pd.DataFrame(np.tile(size, (len(d), 1)), d, list("abcd"))
    w = M.flat_beta(z, pct, list("abcd"), 250)
    assert (w[["a", "b"]].iloc[-1] > 0).all() and (w[["c", "d"]].iloc[-1] < 0).all()
    r = (w.shift() * z).sum(axis=1).iloc[300:]
    assert abs(np.corrcoef(r, common[300:])[0, 1]) < 0.1


def test_twins_earn_the_fees_whatever_the_market_does(monkeypatch):
    d = days(700)
    m = np.random.default_rng(2).normal(0, 1e-4, len(d))                    # a market that hardly moves: only the fee is left
    fee = 0.10 / 252
    def fund(t, end):
        r = (3 if t == "up" else -3) * m - fee
        return pd.DataFrame({"close": 50 * np.cumprod(1 + r), "dividend": 0.0, "quoted": 1.0}, d)
    monkeypatch.setattr(lab, "yahoo", fund)
    monkeypatch.setattr(lab, "target_volatility", lambda r: r)
    assert np.isclose(M.twins("up", "down", borrow=0.0).mean() * 252, 0.10, atol=0.01)
    assert np.isclose(M.twins("up", "down", borrow=0.03).mean() * 252, 0.07, atol=0.01)


def test_season_free_removes_what_repeats_every_year():
    d = pd.bdate_range("2004-01-01", periods=1600)
    wave = 0.03 * np.sin(2 * np.pi * d.day_of_year / 365.25)
    x = pd.DataFrame({"A": 0.02 + wave, "B": 0.05 + wave}, d)
    x.iloc[1500:, 1] += 0.01
    y = M.season_free(x, 5)
    assert y["A"].iloc[600:].abs().max() < 0.002 and abs(y["B"].iloc[-1] - 0.01) < 0.002


def test_hold_pays_costs_and_waits_a_day(monkeypatch):
    monkeypatch.setattr(lab, "target_volatility", lambda r: r)
    d = days(300)
    chg = pd.DataFrame({"A": np.where(np.arange(300) % 2, 1.0, -1.0)}, d)
    q = {"price": pd.DataFrame({"A": 100.0}, d), "chg": chg, "roll": chg * 0, "side": chg * 0 + 0.001}
    u = pd.DataFrame({"A": np.where(np.arange(300) >= 200, 1.0, np.nan)}, d)
    x = M.hold(u, q)
    assert x.index[0] == d[201] and x.iloc[0] < 0                                 # decided on day 200, bought (and paid for) on day 201
    assert abs(x.iloc[1]) > 0 and np.isclose(abs(x.iloc[0]) / abs(x.iloc[1]), 0.1, atol=0.01)     # a cost of 0.1% against a move of 1%
    with lab.stressed(cost=2, delay=1):
        y = M.hold(u, q)
    assert y.index[0] == d[202] and np.isclose(y.iloc[0], 2 * x.iloc[0], rtol=0.01)
