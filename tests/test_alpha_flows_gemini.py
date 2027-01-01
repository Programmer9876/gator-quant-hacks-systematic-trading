"""The three ideas of src/cme/alpha/flows_gemini.py on made-up markets: right days, right signs, no look ahead. No real price is read."""
import numpy as np
import pandas as pd
import pytest

from src.cme import alpha_lab as lab
from src.cme import engine
from src.cme.alpha import flows_gemini as F
from src.cme.data import load_panel, save_panel
from src.cme.synthetic import make_panel

T = 2400
CLOCK = {"cash_cycle", "cash_early", "cash_late", "cash_before", "cash_turn", "cash_after", "cash_friday"}


def made_up(change=lambda p: None) -> dict:
    p = make_panel(T, per_group=5, groups=2, seed=4, start="2003-01-02")
    p["sym"], p["cls"] = [*F.STOCKS, "CL", "GC", "HG", "NG", "SI"], ["EQUITY"] * 5 + ["ENERGY", "METALS", "METALS", "ENERGY", "METALS"]
    p["hs"] = p["hs"] * 0.05
    change(p)
    return p


@pytest.fixture
def panel(tmp_path, monkeypatch):
    save_panel(made_up(), tmp_path / "p")
    monkeypatch.setattr(lab, "_stem", lambda end: lab.guard(end) or tmp_path / "p")
    return lab.prices()


def test_the_exchange_calendar():
    s = pd.date_range("1997-01-01", "2023-12-31", freq=pd.offsets.CustomBusinessDay(calendar=F.Exchange()))
    closed = "1997-07-04 1998-01-19 2008-03-21 2010-12-24 2012-01-02 2015-07-03 2018-12-25 2021-07-05 2021-12-24 2022-06-20 2023-11-23"
    opened = "1997-01-20 2010-12-31 2021-06-18 2021-12-31 2018-10-08 2018-11-12"          # before King's day was kept; New Year on a Saturday; Columbus, Veterans
    assert not s.isin(pd.to_datetime(closed.split())).any() and pd.to_datetime(opened.split()).isin(s).all()


def test_windows_around_the_end_of_the_month(panel):
    """November 2005 has 21 sessions and ends on Wednesday the 30th; Thanksgiving is the 24th. The day that EARNS counts, two sessions after the decision."""
    c = F.month_place(panel["price"].index)
    x = F.cash(panel)
    earns = pd.Series(x["ES"].to_numpy(), c["earns"].to_numpy())
    side = np.sign(earns.groupby(level=0).last())
    short = "2005-11-17 2005-11-18 2005-11-21 2005-11-22 2005-11-23 2005-12-06 2005-12-07 2005-12-08 2005-12-09 2005-12-12"
    long = "2005-11-25 2005-11-28 2005-11-29 2005-11-30 2005-12-01 2005-12-02 2005-12-05"
    out = "2005-11-14 2005-11-15 2005-11-16 2005-12-13 2005-12-14 2005-12-15"
    assert (side[pd.to_datetime(short.split())] == -1).all() and (side[pd.to_datetime(long.split())] == 1).all() and side[pd.to_datetime(out.split())].isna().all()
    assert np.isnan(x.loc["2005-11-11", "ES"]) and x.loc["2005-11-15", "ES"] < 0          # decided on the 15th, bought on the 16th, earns on the 17th
    parts = [F.cash(panel, (k,)).fillna(0) for k in ("before", "turn", "after")]
    pd.testing.assert_frame_equal(sum(parts), x.fillna(0))
    late = pd.Series(np.sign(F.cash(panel, move=1)["ES"].to_numpy()), c["earns"].to_numpy()).groupby(level=0).last()
    assert late["2005-11-17"] != late["2005-11-17"] and late["2005-11-25"] == -1 and late["2005-12-06"] == 1 and late["2005-12-13"] == -1
    assert late["2005-02-07":"2005-02-11"].eq(-1).all() and late["2005-02-14":"2005-02-15"].isna().all()       # a month of 19 sessions: its ninth one still belongs to January's end
    f = pd.Series(F.cash(panel, friday=True)["ES"].to_numpy(), c["earns"].to_numpy()).groupby(level=0).last()
    assert f["2005-11-10":"2005-12-15"].isna().all() and f["2005-12-20":"2006-01-11"].notna().all()       # 30 December 2005 was a Friday
    assert np.allclose(x.abs().sum(axis=1)[x["ES"].notna()], 10)


def test_the_variance_rule_holds_a_fixed_worth_within_a_month_and_less_after_storms(panel):
    x = F.variance(panel)["ES"]
    r = F.daily_return(panel, "ES")
    sig = 0.7 * (r**2).ewm(span=32, min_periods=40).mean() ** 0.5 + 0.3 * (r**2).ewm(span=2520, min_periods=40).mean() ** 0.5
    worth = (x / 10 / sig).dropna()
    for _, w in worth.groupby(worth.index.to_period("M")):
        assert np.allclose(w.iloc[1:], w.iloc[1])                                      # what was decided on the first day of the month
    v = (r**2).rolling(22, min_periods=17).mean()
    first = worth.groupby(worth.index.to_period("M")).nth(1).index
    share = worth[first] * F.monthly(v.expanding(252).median() ** 0.5)[first]
    wild = (F.monthly(v) > F.monthly(v.expanding(252).median()))[first]
    assert (share[wild] < 1).all() and np.allclose(share[~wild], 1) and wild.any() and (~wild).any()
    more = F.variance(panel, most=1.5)["ES"].dropna()
    assert (more >= x.reindex(more.index) - 1e-12).all() and (more > x.reindex(more.index) + 1e-9).any()


def test_oil_and_stocks_have_to_disagree(panel):
    p = {k: v.copy() for k, v in panel.items()}
    days = p["price"].index
    calm = np.arange(T) % 126 < 63                                                      # oil: three wild months, three calm ones; stocks rise all the time
    for s in F.STOCKS:
        p["chg"][s], p["price"][s], p["ok"][s] = 1.0, 1000.0 + np.arange(T), 1.0
    p["chg"]["CL"], p["price"]["CL"], p["ok"]["CL"] = np.where(calm, 0.1, 2.0) * np.where(np.arange(T) % 2, 1, -1), 50.0, 1.0
    x = F.oil_fear(p, daily=True)["ES"]
    assert (x.dropna() > 0).all()
    falling = np.arange(T) % 126 == 21                                                  # 21 calm days after 21 wild ones
    rising = np.arange(T) % 126 == 84
    assert x[falling][1:].notna().all() and x[rising][1:].isna().all()
    for s in F.STOCKS:
        p["chg"][s] = -1.0
    y = F.oil_fear(p, daily=True)["ES"]
    assert (y.dropna() < 0).all() and y[rising][1:].notna().all() and y[falling][1:].isna().all()
    m = F.oil_fear(p)["ES"].fillna(0)
    assert (m.groupby(days.to_period("M")).nunique() == 1).all()                        # looked at on the first day of a month


def test_list_and_lock(monkeypatch):
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    with pytest.raises(PermissionError):
        F.run("2020-12-31")
    assert set(F.MAIN) <= set(F.tables({k: pd.DataFrame(1.0, pd.bdate_range("2003-01-02", periods=400), [*F.STOCKS, "CL"]) for k in ("price", "chg", "ok")}))
    assert all(k in F.__doc__ for k in F.MAIN)


def test_no_look_ahead(panel):
    if engine.binary() is None:
        pytest.skip("cme_engine is not built")
    cuts = ("2006-06-30", "2008-03-14", "2010-09-28")
    bad = lab.peek(F.run, cuts)
    assert set(bad) == set(cuts)
    for found in bad.values():                           # the calendar rules read no price: junk cannot reach them, the next test is theirs
        assert {x.split(":")[0] for x in found} == CLOCK and all("did not reach" in x for x in found)


def test_the_calendar_rules_do_not_know_where_the_file_ends(panel, tmp_path, monkeypatch):
    long, p = F.tables(panel), load_panel(tmp_path / "p")
    for n in (1500, 1507, 1513, 1522):
        cut = {k: v[:n] if k in ("dates", "price", "chg", "carry", "ok", "roll") else v for k, v in p.items()}
        save_panel(cut, tmp_path / "short")
        monkeypatch.setattr(lab, "_stem", lambda end: tmp_path / "short")
        for k, x in F.tables(lab.prices()).items():
            pd.testing.assert_frame_equal(x, long[k].iloc[:n])


def test_a_cycle_that_is_there_is_found_and_costs_are_paid(tmp_path, monkeypatch):
    """Stocks that really fall before the end of the month and rise around it: the rule earns, and less at double cost and a day later."""
    if engine.binary() is None:
        pytest.skip("cme_engine is not built")

    def plant(p):
        c = F.month_place(p["dates"])
        k = pd.Series(np.where(c["left"] <= 10, -c["left"], c["number"]), c["earns"].to_numpy()).groupby(level=0).last().reindex(p["dates"])
        push = np.where(k.between(-3, 3), 0.25, np.where(k.between(-8, 8), -0.25, 0.0))
        j = slice(0, 5)
        p["chg"][:, j] += push[:, None] * p["chg"][:, j].std(axis=0) * (p["ok"][:, j] == 1)
    save_panel(made_up(plant), tmp_path / "p")
    monkeypatch.setattr(lab, "_stem", lambda end: tmp_path / "p")
    table = F.cash(lab.prices())
    sharpe = lambda **s: (lambda x: x.mean() / x.std() * 252**0.5)(lab.futures(table, **s)["net"].iloc[300:])            # noqa: E731
    plain, dear, late = sharpe(start="2003-01-02"), sharpe(start="2003-01-02", cost=3), sharpe(start="2003-01-02", lag=2)
    assert plain > 1.5 and dear < plain and late < plain
