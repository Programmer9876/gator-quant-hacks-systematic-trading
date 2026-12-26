"""The tools of the research lab (src/cme/alpha_lab.py) where a module may use them in an unusual way: hours instead of days, tables without a name,
lists of days that depend on the data, decisions on a Saturday, results that run on after the yardstick."""
import math

import numpy as np
import pandas as pd
import pytest

from src.cme import alpha_lab as lab, engine, option_data as od
from src.cme.data import DEV_END, save_panel
from src.cme.synthetic import make_panel

DAYS = pd.bdate_range("2000-01-03", periods=3000)


@pytest.fixture
def quotes(monkeypatch):
    """Two funds that wander and a bill rate of 3.6%."""
    def fund(seed: int) -> pd.DataFrame:
        close = 10 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0.0003, 0.01, len(DAYS))))
        return pd.DataFrame({k: close for k in ("open", "high", "low", "close")}, index=DAYS).assign(dividend=0.0, split=1.0)
    table = {"A": fund(1), "B": fund(2), "^IRX": fund(3).assign(close=3.6)}
    monkeypatch.setattr(od, "daily", lambda t: table[t].copy())
    return table


def test_tables_without_a_name_get_different_junk(monkeypatch):
    """With equal junk the ratio of two tables stayed true, so a rule with tomorrow's ratio passed as clean."""
    monkeypatch.setattr(lab, "_junk_after", DAYS[1500])
    a = pd.DataFrame({"chg": np.linspace(1, 2, len(DAYS)), "price": 5.0}, index=DAYS)
    x, y = lab._spoil(a), lab._spoil(3 * a)
    assert x.iloc[:1501].equals(a.iloc[:1501]) and x.equals(lab._spoil(a))
    assert not np.isclose(y / x, 3).any(where=np.r_[np.zeros(1501, bool), np.ones(1499, bool)][:, None])
    # A move may turn around, a price may not.
    assert 0.4 < (x["chg"].iloc[1501:] < 0).mean() < 0.6 and (x["price"] > 0).all()
    assert (lab._spoil(a, signs=False) > 0).all().all()


@pytest.mark.parametrize("zone", [None, "UTC"])
def test_the_hours_of_the_last_true_day_are_true(monkeypatch, zone):
    monkeypatch.setattr(lab, "_junk_after", pd.Timestamp("2005-06-15"))
    hours = pd.date_range("2005-06-14", "2005-06-17", freq="h", tz=zone)
    x = lab._spoil(pd.DataFrame({"price": 1.0}, index=hours))["price"]
    assert x[x != 1].index[0] == pd.Timestamp("2005-06-16", tz=zone)


def test_peek_compares_lists_of_days_as_well(quotes):
    """A module may leave out quiet days. That stopped the test with an error, honest or not."""
    move = lambda end: lab.yahoo("A", end)["close"].pct_change().fillna(0).to_frame("x")               # noqa: E731
    honest = lambda end: move(end)[move(end)["x"].abs() > 0.002]                                      # noqa: E731
    cheat = lambda end: move(end)[~(move(end)["x"].shift(-1) < 0)]                                    # noqa: E731
    cuts = [str(DAYS[i].date()) for i in range(1500, 1512)]
    assert not any(lab.peek(honest, cuts).values())
    assert any(lab.peek(cheat, cuts).values())


def test_shorter_misses_no_missing_days(quotes):
    whole = lambda end: lab.yahoo("A", end)["close"].pct_change().fillna(0).to_frame("x")              # noqa: E731
    cut = lambda end: whole(end).iloc[:None if end == DEV_END else -300]                              # noqa: E731
    end = str(DAYS[2000].date())
    assert lab.shorter(whole, end) == [] and lab.shorter(cut, end) == ["x"]


def test_peek_reaches_the_option_simulator(tmp_path, monkeypatch):
    """The engine read the true chain from its file, so peek() could only say that the junk did not reach it."""
    if engine.binary() is None:
        pytest.skip("cme_engine is not built")
    days = pd.bdate_range("2016-01-04", periods=120, name="date")
    close = 200 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, len(days))))
    rows = []
    for i, (day, s) in enumerate(zip(days, close)):
        for end in pd.date_range(day + pd.Timedelta(days=1), day + pd.Timedelta(days=40), freq="W-FRI"):
            v = 0.16 * math.sqrt((end - day).days / 365)
            for put in (0, 1):
                for k in range(int(s * 0.94), int(s * 1.06), 4):
                    up = lambda x: 0.5 * math.erfc(-x / 2**0.5)                                      # noqa: E731
                    z = (math.log(s / k) + v * v / 2) / v
                    value = s * up(z) - k * up(z - v) + (k - s if put else 0.0)
                    rows.append((i, int(end.strftime("%Y%m%d")), put, 1000 * k, int(1e4 * max(value - 0.02, 0)), int(1e4 * (value + 0.03)), 9, 9))
    q = np.array(rows)
    table = pd.DataFrame({k: close for k in od.DAY_COLUMNS}, index=days).assign(dividend=0.0, rate=0.01, vix=16.0)
    monkeypatch.setattr(od, "CME_DATA", tmp_path)
    od.save({"sym": "SPY", "days": table, "first": np.r_[0, np.cumsum(np.bincount(q[:, 0], minlength=len(days)))],
             **{k: q[:, i + 1] for i, k in enumerate(("expiry", "put", "strike", "bid", "ask", "oi", "volume"))}}, od.stem("SPY"))
    cut = str(days[70].date())
    assert lab.peek(lambda end: lab.options("put: legs=-1P:d30 dte=30 exit=5", "SPY", end), [cut]) == {cut: []}


def test_build_makes_every_file_the_topics_read(tmp_path, monkeypatch):
    """The panel with the 36 other markets was left out: the book's one test would have stopped after it was entered as started."""
    from src.cme import cross_data, world
    from src.cme.alpha import countries
    made = make_panel(300, 2, 2, seed=1)
    monkeypatch.setattr(world, "CME_DATA", tmp_path)
    monkeypatch.setattr(world, "build", lambda which, end: made)
    monkeypatch.setattr(cross_data, "main", lambda argv: 0)
    monkeypatch.setattr(od, "SYMS", ())
    monkeypatch.setattr(od, "daily", lambda t: pd.DataFrame({k: 2.0 for k in ("open", "high", "low", "close")}, index=made["dates"]).assign(dividend=0.0, split=1.0))
    lab.build("2016-12-30")
    assert len(countries.World("2016-12-30").days) == 300


def test_a_decision_on_a_day_without_prices_is_not_lost(quotes):
    """Sold on a Saturday: that counts as Monday's decision. It was forgotten, and the fund stayed in the book for good."""
    saturday = DAYS[14] + pd.Timedelta(days=1)
    assert DAYS[14].dayofweek == 4
    late = lab.funds(pd.DataFrame({"A": [1.0, 0.0]}, index=[DAYS[2], saturday]))
    monday = lab.funds(pd.DataFrame({"A": [1.0, 0.0]}, index=[DAYS[2], DAYS[15]]))
    pd.testing.assert_frame_equal(late, monday)
    assert late["gross"].iloc[16] != 0 and (late["gross"].iloc[17:] == 0).all()


def test_judge_refuses_days_that_the_yardstick_does_not_have():
    """Returns to 2022 with a disaster after 2018 looked as good as without it: the later days were dropped without a word."""
    base = pd.DataFrame(np.random.default_rng(1).normal(0, 0.006, (len(DAYS), len(lab.KNOWN))), index=DAYS, columns=lab.KNOWN)
    days = pd.bdate_range(DAYS[0], periods=3500)
    x = pd.DataFrame({"x": np.random.default_rng(2).normal(0.0005, 0.006, len(days))}, index=days)
    x.iloc[3000:] -= 0.003
    with pytest.raises(ValueError, match="pass base"):
        lab.judge(x, base=base)
    assert len(lab.judge(x.iloc[:3002], base=base)) == 1                   # a weekend at the end is no reason


def test_a_spread_with_one_leg_is_reported(tmp_path, monkeypatch):
    """Long one market, short another that starts a year later: until it is live only the first leg is traded."""
    if engine.binary() is None:
        pytest.skip("cme_engine is not built")
    p = make_panel(900, 3, 2, seed=3, missing=0.0)
    p["hs"] = p["hs"] * 0.01
    p["ok"][:300, 1] = 0
    p["chg"][:301, 1] = p["roll"][:300, 1] = 0
    p["price"][:300, 1] = p["carry"][:300, 1] = np.nan
    save_panel(p, tmp_path / "p")
    monkeypatch.setattr(lab, "_stem", lambda end: tmp_path / "p")
    two = pd.DataFrame({p["sym"][0]: 10.0, p["sym"][1]: -10.0}, index=p["dates"])
    with pytest.warns(UserWarning, match=rf"without the others.*{p['sym'][1]} \(300\)"):
        lab.futures(two)
