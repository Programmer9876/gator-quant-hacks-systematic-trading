"""The formula writer (src/cme/alpha/formulas.py) on made-up markets: it finds what was planted, nothing in noise, and never looks ahead."""
import numpy as np
import pandas as pd
import pytest

from src.cme import alpha_lab as lab, engine, yahoo_panel
from src.cme.alpha import formulas
from src.cme.data import save_panel
from src.cme.synthetic import make_panel

pytestmark = pytest.mark.skipif(engine.binary() is None, reason="needs g++")
SMALL = {"pool": 800, "people": 60, "rounds": 1, "keep": 15}


def planted(edge: float, seed: int) -> dict:
    """Markets without costs. With an edge, a market rises after its own fall of the last month and falls after a rise."""
    p = make_panel(n_days=2600, per_group=4, groups=3, seed=seed, missing=0.0)
    r, chg = np.random.default_rng(seed), np.zeros_like(p["chg"])
    size = np.nanmedian(p["price"], axis=0) * 0.01
    for t in range(1, len(chg)):
        past = chg[max(0, t - 22):max(0, t - 1)].sum(axis=0) / size / 21**0.5
        chg[t] = size * (r.standard_normal(chg.shape[1]) - edge * np.clip(past, -2, 2)) * (p["ok"][t - 1] > 0)
    p["chg"], p["price"] = chg, 200 * size + chg.cumsum(axis=0)
    p["ok"][:] = 1.0
    p["fee"], p["hs"] = p["fee"] * 1e-6, p["hs"] * 1e-6
    return p


def sharpe(d: pd.DataFrame) -> pd.Series:
    return d.mean() / d.std() * lab.YEAR**0.5


def test_finds_a_planted_formula_and_nothing_in_noise(tmp_path):
    names = [f"formulas_{v}" for v in formulas.VOTES]
    save_panel(planted(0.10, 3), tmp_path / "good")
    save_panel(planted(0.0, 4), tmp_path / "noise")
    good = sharpe(formulas.trade(tmp_path / "good", "20050101", votes=",".join(formulas.VOTES), **SMALL))
    noise = sharpe(formulas.trade(tmp_path / "noise", "20050101", votes=",".join(formulas.VOTES), **SMALL))
    assert (good[names] > 0.8).all(), good
    assert (noise[names].fillna(0).abs() < 1.2).all(), noise                # six years: standard error 0.4


def test_the_past_does_not_know_the_future(tmp_path, monkeypatch):
    save_panel(make_panel(n_days=2000, per_group=4, groups=3, seed=9), tmp_path / "p")
    monkeypatch.setattr(formulas, "source", lambda end: (tmp_path / "p", "20050101", "made up"))

    def run(end):
        return formulas.trade(tmp_path / "p", "20050101", votes="random,evolved,rest", **SMALL)
    bad = lab.peek(run, cuts=("2006-06-30", "2007-06-29"))
    assert len(bad) == 2 and not any(bad.values()), bad


def test_double_cost_and_delay_reach_the_engine(tmp_path):
    save_panel(make_panel(n_days=1600, per_group=4, groups=3, seed=2), tmp_path / "p")
    a = formulas.trade(tmp_path / "p", "20050101", votes="random", **SMALL)
    with lab.stressed(cost=2):
        b = formulas.trade(tmp_path / "p", "20050101", votes="random", **SMALL)
    with lab.stressed(delay=1):
        c = formulas.trade(tmp_path / "p", "20050101", votes="random", **SMALL)
    assert b["human_mix"].sum() < a["human_mix"].sum() and not np.allclose(a["human_mix"], c["human_mix"])


def test_the_locked_years_stay_locked():
    with pytest.raises(PermissionError):
        formulas.run("2019-12-31")
    with pytest.raises(PermissionError):
        yahoo_panel.build("2019-12-31")


# ------------------------------------------------------------------------------------------------ the substitute panel
def test_a_false_close_is_dropped_and_a_real_jump_is_kept():
    day = pd.bdate_range("2010-01-04", periods=100)
    c = pd.Series(100 + np.tile([0.0, 0.5], 50), index=day)
    false = c.copy()
    false.iloc[80] = 150.0
    assert list(c.index.difference(yahoo_panel.believed(false).index)) == [day[80]]
    real = c.copy()
    real.iloc[80:] += 50.0
    assert list(c.index.difference(yahoo_panel.believed(real).index)) == [day[80]]              # believed one day later


def test_change_of_contract_is_no_profit(monkeypatch):
    """Corn jumps by 5 whenever the front month changes, and moves by nothing else: nobody earns that, the roll yield knows it."""
    bd = yahoo_panel.y.business_days()
    day = bd[(bd >= "2009-01-02") & (bd <= "2011-12-30")]
    old = pd.DatetimeIndex([bd[bd.searchsorted(pd.Timestamp(y, m, 15)) - 1] for y in (2009, 2010, 2011) for m in (3, 5, 7, 9, 12)])
    c = pd.Series(1000.0 + 5.0 * old.searchsorted(day, side="left"), index=day)
    q = pd.DataFrame({"close": c, "open": c, "high": c, "low": c, "dividend": 0.0, "split": 1.0})
    monkeypatch.setattr(yahoo_panel, "daily", lambda t: q if t == "ZC=F" else q.assign(close=2.0))
    m = yahoo_panel.market("ZC", "2011-12-30")
    assert (m["chg"] == 0).all() and m["roll"].sum() == 15 and list(m.index[m["roll"] == 1]) == list(old)
    assert m["carry"].iloc[-1] == pytest.approx(-25.0) and m["carry"].iloc[:200].isna().all()


def test_a_roll_on_a_dropped_day_is_paid_for_at_the_next_close(monkeypatch):
    """Corn changes its contract on 14 May 2010. Most markets are closed that day, so the panel leaves it out, and corn has no close on the next session."""
    bd = yahoo_panel.y.business_days()
    day = bd[(bd >= "2009-01-02") & (bd <= "2010-12-30")]
    roll, after = pd.Timestamp("2010-05-14"), pd.Timestamp("2010-05-17")
    walk = pd.Series(100 + np.random.default_rng(5).normal(0, 1, len(day)).cumsum() * 0.1, index=day)
    full = pd.DataFrame({"close": walk})
    closes = {"ZC=F": full.drop(after)} | {c: full.drop(roll) for c in (yahoo_panel.BY_SYM[s].yahoo for s in yahoo_panel.RULES) if c != "ZC=F"}
    monkeypatch.setattr(yahoo_panel, "daily", lambda t: closes.get(t, full))
    p = yahoo_panel.build("2010-12-30")
    j, alone = p["sym"].index("ZC"), yahoo_panel.market("ZC", "2010-12-30")
    assert roll not in p["dates"] and p["ok"][p["dates"] == after, j] == 0 and alone.loc[roll, "roll"] == 1
    assert p["roll"][:, j].sum() == alone["roll"].sum() and p["roll"][p["dates"] == "2010-05-18", j] == 1
    assert (p["ok"][p["roll"] == 1] == 1).all()


def test_feeder_cattle_ends_a_week_earlier_around_a_holiday():
    """Last days of trading by the exchange's rule; the contract files show those of May and November. The May contract of 2013 stood at 131.6 on the 23rd, and Yahoo's next close was 144.6."""
    months, reference, n = yahoo_panel.RULES["GF"]
    bd = yahoo_panel.y.business_days()
    for last in ("2013-05-23", "2018-05-24", "2008-03-20", "2016-03-24", "2006-11-16", "2010-11-18", "2015-11-19", "2017-01-26", "2014-08-28", "2015-05-21"):
        assert bd[bd.searchsorted(reference(pd.Timestamp(last).replace(day=1))) - n] == pd.Timestamp(last)


def test_closes_under_the_date_of_the_next_session_are_not_used(monkeypatch):
    day = yahoo_panel.y.business_days()
    q = pd.DataFrame({"close": 100.0 + np.arange(len(day)) % 2}, index=day)
    monkeypatch.setattr(yahoo_panel, "daily", lambda t: q)
    begin = {s: yahoo_panel.market(s, "2004-12-30").index[0] for s in yahoo_panel.RULES}
    assert {s for s, d in begin.items() if d > pd.Timestamp("2002-04-10")} == {"ZC", "ZW", "ZS", "ZM", "ZL"}
    assert begin["KE"] == pd.Timestamp("2000-06-01") and begin["ZT"] == pd.Timestamp("2002-04-01")
    assert {s for s, d in begin.items() if d == pd.Timestamp("2001-04-02")} == {"6A", "6B", "6E", "6J", "6S"}
    p = yahoo_panel.build("2001-12-31")                               # a panel that ends before some markets begin: it stopped with an IndexError
    assert "ZC" not in p["sym"] and "ZT" not in p["sym"] and "6B" in p["sym"] and p["price"].shape[1] == len(p["sym"]) == len(p["mult"]) == len(p["hs"])


def test_rules_give_one_last_day_per_contract():
    for sym, (months, reference, n) in yahoo_panel.RULES.items():
        bd = yahoo_panel.y.business_days()
        d = [bd[bd.searchsorted(reference(pd.Timestamp(2015, m, 1))) - n] for m in months]
        assert len(set(d)) == len(months) and all(a < b for a, b in zip(d, d[1:])), sym


def test_the_junk_of_a_peek_test_is_a_panel_that_the_engine_accepts(tmp_path, monkeypatch):
    """Junk flags named quotes in years in which a market did not exist, and the engine refused the whole panel."""
    p = planted(0.0, 3)
    p["price"][:1500, 2], p["ok"][:1500, 2], p["chg"][:1500, 2] = np.nan, 0, 0
    save_panel(p, tmp_path / "p")
    monkeypatch.setattr(lab, "_junk_after", pd.Timestamp(p["dates"][700]))
    with formulas._spoiled(tmp_path / "p") as s:
        q = formulas.load_panel(s)
        engine.run("dump", panel=s, what="sig", out=tmp_path / "a")
    assert (q["ok"][:1500, 2] == 0).all() and 0.7 < q["ok"][1500:, 2].mean() < 0.9 and not (q["ok"][701:, 0] == p["ok"][701:, 0]).all()
