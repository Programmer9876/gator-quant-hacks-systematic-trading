"""Tests of src/cme/alpha/relative_value.py on made-up data."""
import numpy as np
import pandas as pd
import pytest

from src.cme import alpha_lab as lab
from src.cme.alpha import relative_value as rv


def test_best_beats_a_fine_grid():
    rng, grid = np.random.default_rng(1), np.linspace(-6, 6, 24001)
    for _ in range(300):
        top, old = rng.normal(0, 1, 2)
        k, pay, keep = rng.uniform(0.3, 2), rng.uniform(0, 1), rng.uniform(0, 0.5)
        value = top * grid - k / 2 * grid**2 - pay * np.abs(grid - old) - keep * np.abs(grid)
        assert abs(float(rv._best(np.array(top), k, np.array(old), pay, keep)) - grid[value.argmax()]) < 2e-3


def _one_day(gain, risk, cost, m, days=30):
    n = len(gain)
    g = np.repeat(gain[None, None], days, 1)
    full = lambda x: np.full((days, n), x)
    return rv.trade(g, lambda t: risk if t == 0 else None, full(cost), full(0.0), np.ones((days, n), bool), np.array([m]), 0)[0]


def test_without_costs_the_optimiser_solves_the_equations():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(200, 6))
    risk = 0.5 * np.corrcoef(a.T) + 0.5 * np.eye(6)
    gain = rng.normal(size=6)
    assert np.allclose(_one_day(gain, risk, 0.01, 0.0)[-1], np.linalg.solve(rv.LIFE * risk, gain), atol=1e-2)


def test_dear_trades_are_not_made_and_a_dead_market_is_left():
    risk = np.eye(3)
    gain = np.array([0.1, -0.1, 0.02])
    y = _one_day(gain, risk, 0.005, 1.0)                    # one trade costs 0.05 in units of the signal
    assert np.allclose(y[-1], [0.2, -0.2, 0.0], atol=1e-6)
    live = np.ones((5, 3), bool)
    live[3:, 0] = False
    y = rv.trade(np.repeat(gain[None, None], 5, 1), lambda t: risk if t == 0 else None, np.zeros((5, 3)), np.zeros((5, 3)), live, np.array([1.0]), 0)[0]
    assert y[2, 0] != 0 and (y[3:, 0] == 0).all()


def test_proper_repairs_an_impossible_matrix_and_leaves_a_good_one():
    bad = np.array([[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1]])
    assert np.linalg.eigvalsh(bad)[0] < 0
    good = rv.proper(bad)
    assert np.linalg.eigvalsh(good)[0] > 0 and np.allclose(np.diag(good), 1) and np.allclose(good, good.T)
    assert np.array_equal(rv.proper(np.eye(4)), np.eye(4))


def test_in_out():
    assert rv.in_out(np.array([0, 2.5, 1, -0.1, -3, -1, 0.5, np.nan, 3])).tolist() == [0, -1, -1, 0, 1, 1, 0, 0, -1]


def test_same_month_knows_earlier_years_only():
    days = pd.bdate_range("1990-01-01", "1999-12-31")
    rest = np.where(days.month == 3, 1.0, -0.1)[:, None] * np.ones((1, 2))
    a = rv.same_month(rest, days)
    late = days > "1997-06-30"
    changed = np.where(late[:, None], 99.0, rest)
    assert np.array_equal(a[~late], rv.same_month(changed, days)[~late], equal_nan=True)
    assert np.isnan(a[days < "1994-12-20"]).all()          # five Januaries are complete, and ten days ahead lies January
    assert (a[(days >= "1996-03-01") & (days <= "1996-03-15"), 0] > 0).all() and (a[(days >= "1996-07-01") & (days <= "1996-07-15"), 0] < 0).all()


# ------------------------------------------------------------------------------------------------ a made-up world of 24 futures
SYMS = "ES NQ YM RTY ZT ZF ZN ZB 6A 6N 6E 6S GC SI HG PL CL RB HO ZC ZW ZS LE HE".split()
CLS = ["EQUITY"] * 4 + ["RATES"] * 4 + ["FX"] * 4 + ["METALS"] * 4 + ["ENERGY"] * 3 + ["GRAINS"] * 3 + ["MEATS"] * 2


@pytest.fixture
def world(monkeypatch):
    rng, T, N = np.random.default_rng(5), 1600, len(SYMS)
    days = pd.bdate_range("1990-01-01", periods=T)
    chg = 0.7 * rng.normal(size=(T, 1)) + rng.normal(size=(T, N))
    chg[0] = 0
    frame = lambda x: pd.DataFrame(x, days, SYMS)
    base = {"price": frame(300 + np.cumsum(chg, 0)), "chg": frame(chg), "carry": frame(np.full((T, N), 2.0) * np.linspace(-1, 1, N)), "ok": frame(np.ones((T, N))), "roll": frame(np.zeros((T, N)))}
    info = {"sym": SYMS, "cls": CLS, "mult": np.full(N, 100.0), "fee": np.full(N, 2.5), "hs": np.full(N, 0.02), "dates": days}
    monkeypatch.setattr(lab, "prices", lambda end: {k: (v if k in ("ok", "roll") else lab._spoil(v)) for k, v in base.items()})
    monkeypatch.setattr(rv, "load_panel", lambda stem: info)
    return days


def test_rests_are_free_of_the_factors_and_books_do_not_see_the_future(world, monkeypatch):
    m = rv.markets("2018-12-31")
    assert m["live"][400].all() and not m["live"][200].any()
    fac = rv.factors(m, rv.correlations(m["z"]), "pc3")
    rest = rv.rests(m, fac)
    t = 1000
    w = fac[995] if 1000 % 5 == 0 else fac[t // 5 * 5]
    assert np.allclose(w.T @ rest[t], 0, atol=1e-9)
    books = {"a": (("mom", "season", "carry"), "pc3", 1.0), "b": (("smooth",), "pc3", 1.0), "c": (("smooth_mix",), "pc3", 1.0)}
    true = rv.residual_books("2018-12-31", "pc3", list(books), books)
    cut = world[1200]
    monkeypatch.setattr(lab, "_junk_after", cut)
    junk = rv.residual_books("2018-12-31", "pc3", list(books), books)
    for k in books:
        assert np.allclose(true[k].loc[:cut], junk[k].loc[:cut], equal_nan=True) and not np.allclose(true[k].loc[cut:], junk[k].loc[cut:], equal_nan=True)
        assert true[k].iloc[1000].abs().sum() > 0


def test_spreads_do_not_see_the_future_and_stay_small(world, monkeypatch):
    monkeypatch.setattr(rv, "SPREADS", [s for s in rv.SPREADS if set(s[2]) <= set(SYMS)])
    true = rv.spread_books("2018-12-31")
    cut = world[1200]
    monkeypatch.setattr(lab, "_junk_after", cut)
    junk = rv.spread_books("2018-12-31")
    for k in true:
        assert np.allclose(true[k].loc[:cut], junk[k].loc[:cut], equal_nan=True)
        assert true[k].abs().max().max() < 200


def test_fund_books_are_neutral_and_do_not_see_the_future(monkeypatch):
    rng, names = np.random.default_rng(3), [f"F{i}" for i in range(9)]
    days = pd.bdate_range("2000-01-03", periods=1800)
    r = pd.DataFrame(0.01 * rng.normal(size=(1800, 9)) + 0.008 * rng.normal(size=(1800, 1)), days, names)
    monkeypatch.setattr(rv, "fund_returns", lambda t, end: r)
    true, both = rv.fund_books(names, "x"), rv.pairs(names, "x")
    for w in true.values():
        assert np.allclose(w.sum(axis=1), 0, atol=1e-9) and (w.abs().sum(axis=1) <= 4 + 1e-9).all()
        assert not w.index.to_period("M").duplicated().any()
    assert np.allclose(both.sum(axis=1), 0, atol=1e-9) and both.abs().sum().sum() > 0
    cut = days[1500]
    r2 = r.copy()
    r2.loc[r2.index > cut] = 0.05
    monkeypatch.setattr(rv, "fund_returns", lambda t, end: r2)
    for k, w in rv.fund_books(names, "x").items():
        assert np.allclose(w.loc[:cut], true[k].loc[:cut])
    assert np.allclose(rv.pairs(names, "x").loc[:cut], both.loc[:cut])


def test_locked_years_and_names():
    for f in (rv.run, rv.tables):
        with pytest.raises(PermissionError):
            f("2020-12-31")
    assert set(rv.CANDIDATES) <= set(rv.BOOKS)
    assert all(s in rv.LIVES for b in rv.BOOKS.values() for s in b[0])
