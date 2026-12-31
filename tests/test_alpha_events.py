"""Rules for known days (src/cme/alpha/events.py): the calendars against dates from other sources, everything else on made-up prices up to the end of 2026."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.cme import alpha_lab as lab
from src.cme.alpha import events as e

ROOT = Path(__file__).resolve().parents[1]
GAUGES = ["_VIX", "_IRX", "_SPX"]
MARKETS = ["ES", "ZT", "ZF", "ZN", "ZB", "VX", *e.FX, *e.COMMODITIES]


def stamp(text: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(text.split())


# ------------------------------------------------------------------------------------------------ calendars
def test_fed_meetings_are_those_of_the_engine():
    text = (ROOT / "cpp/cme_engine/src/rules_cross_flow.cpp").read_text()
    engine = stamp(" ".join(re.findall(r"\b(?:19|20)\d{6}\b", text[text.index("kFed = {"):text.index("};", text.index("kFed = {"))])))
    assert list(e.FED) == list(engine)
    n = pd.Series(1, e.FED).groupby(e.FED.year).sum()
    assert set(n.drop(2020)) == {8} and n[2020] == 7 and n.index[-1] == 2026                       # one meeting of 2020 was not held as planned
    assert e.FED.isin(e.sessions()).all() and e.PRESS.isin(e.FED).all()


def test_employment_report():
    """A sample of the Bureau's schedules: usual years, 4 July, the first days of January, two shutdowns."""
    days = e.payroll()
    year = lambda y: [f"{d:%m%d}" for d in days[days.year == y]]                                     # noqa: E731
    assert year(1997) == "0110 0207 0307 0404 0502 0606 0703 0801 0905 1003 1107 1205".split()
    assert year(2004) == "0109 0206 0305 0402 0507 0604 0702 0806 0903 1008 1105 1203".split()
    assert year(2008) == "0104 0201 0307 0404 0502 0606 0703 0801 0905 1003 1107 1205".split()
    assert year(2023) == "0106 0203 0310 0407 0505 0602 0707 0804 0901 1006 1103 1208".split()
    assert year(2013)[9:11] == ["1022", "1108"] and year(2025)[9:] == ["1120", "1216"]


def test_auctions_of_the_ten_year_note():
    """Dates read in statements of the Treasury. The rule is not perfect and says so: 17 of 20."""
    true = stamp("1991-11-06 1998-05-13 1999-02-10 2003-05-07 2003-08-06 2004-02-11 2004-05-12 2005-02-09 2006-02-08 2010-02-10 2022-08-10 2024-08-07 2025-02-12 2025-05-06 "
                 "2025-08-06 2025-11-12 2026-02-11 2026-05-12 2026-08-12 2026-11-10")
    assert list(true[~true.isin(e.refunding())]) == list(stamp("1998-05-13 2025-05-06 2026-05-12"))


def test_expiries_and_russell():
    x = e.expiries()
    assert stamp("2008-03-20 2018-03-16 2019-04-18 2026-12-18").isin(x).all()                       # Good Friday 2008 and 2019: a day earlier
    assert stamp("2007-06-22 2012-06-22 2015-06-26 2017-06-23 2018-06-22 2023-06-23 2024-06-28").isin(e.russell()).all()


def test_every_calendar_reaches_the_end_of_2026():
    for days, last in ((e.FED, "2026-12-01"), (e.CPI, "2026-12-01"), (e.payroll(), "2026-12-01"), (e.expiries(), "2026-12-01"), (e.refunding(), "2026-11-01"), (e.russell(), "2026-06-01"),
                       (e.CHINA, "2026-01-01"), (e.reports()[0], "2026-12-28"), (e.closed(), "2026-12-25"), (e.sessions(), "2026-12-31")):
        assert days[days <= "2026-12-31"][-1] >= pd.Timestamp(last) and days.is_monotonic_increasing and days.is_unique


def test_place_in_the_month():
    c = e.place()
    assert c.loc["2018-12-31", ["left", "q_left", "y_left"]].eq(0).all() and c.loc["2018-01-02", ["no", "q_no"]].eq(1).all()
    assert c.loc["2018-12-24", "left"] == 4 and c.loc["2018-03-29", "left"] == 0                    # Christmas and Good Friday are no sessions
    assert "1997-01-20" in c.index and "1998-01-19" not in c.index                                 # Martin Luther King Day: a holiday since 1998
    assert list(e.near(stamp("2018-07-04"), -1, 1).loc["2018-07-02":"2018-07-09"].astype(int)) == [0, 1, 1, 1, 0]      # a holiday counts as the next session


def test_window_of_cash_follows_the_rules_of_settlement():
    sell, back = e.cash_window()
    c = e.place()
    for month, days in (("1994-08", 5), ("2010-08", 3), ("2018-08", 2), ("2025-08", 1)):
        assert list(c.left[month][sell[month]]) == [days + k for k in (5, 4, 3, 2, 1)] and (c.left[month][back[month] & (c.no[month] > 3)] <= days).all()


def test_a_row_is_matched_with_the_session_it_earns():
    s = e.sessions()
    plain = s[(s >= "2010-01-04") & (s <= "2010-02-26")]
    first = pd.Series(e.earns(plain), plain)
    assert first["2010-01-14"] == pd.Timestamp("2010-01-19") and first["2010-01-15"] == pd.Timestamp("2010-01-20")     # the 18th is a holiday without a row
    short = s.union(stamp("2015-01-19 2015-02-16"))                                                 # rows of short sessions on holidays; the next one is then expected
    rows = short[(short >= "2015-01-05") & (short <= "2015-02-27")]
    first = pd.Series(e.earns(rows), rows)
    assert first["2015-02-12"] == first["2015-02-13"] == pd.Timestamp("2015-02-17") and first["2015-02-16"] == pd.Timestamp("2015-02-18")


# ------------------------------------------------------------------------------------------------ made-up prices
ROWS = e.sessions()[(e.sessions() >= "2016-01-04") & (e.sessions() <= "2026-12-31")]


def panel(seed: int = 0, late: str | None = None) -> dict[str, pd.DataFrame]:
    rng, cols = np.random.default_rng(seed), MARKETS + GAUGES
    chg = pd.DataFrame(rng.normal(0, 1, (len(ROWS), len(cols))), ROWS, cols)
    if late:
        chg.loc[late:] *= -3
    ok = pd.DataFrame(1.0, ROWS, cols)
    price = 500 + 30 * np.tanh(chg.cumsum() / 60)
    return {"chg": chg, "price": price, "ok": ok, "carry": 0 * chg, "roll": 0 * chg}


@pytest.fixture
def world(monkeypatch):
    """Prices for every ticker, a simulator of one line and no lock: nothing here is a true price. A few funds of each kind are enough."""
    made = {}
    for name, n in (("MUNIS", 12), ("BOND_FUNDS", 2), ("STOCK_FUNDS", 2)):
        monkeypatch.setattr(e, name, getattr(e, name)[:n])

    def yahoo(t, end=None):
        if t not in made:
            r = np.random.default_rng(sum(map(ord, t))).normal(0, 0.005, len(ROWS))
            close = pd.Series(3.0 if t == "^IRX" else 20 * np.exp(np.cumsum(r)), ROWS)
            made[t] = pd.DataFrame({k: close for k in ("open", "high", "low", "close")}).assign(dividend=0.0, split=1.0, quoted=1.0)
        return made[t]
    monkeypatch.setattr(lab, "yahoo", yahoo)
    monkeypatch.setattr(lab, "guard", lambda end: None)
    monkeypatch.setattr(e, "guard", lambda end: None)
    monkeypatch.setattr(lab, "prices", lambda end=None: panel())
    monkeypatch.setattr(lab, "futures", lambda t, end, cost=1, lag=1, **k: pd.DataFrame({"net": (t.shift(1 + lag) / 1000 * panel()["chg"][t.columns] / 16).sum(axis=1)}))
    monkeypatch.setattr(lab, "options", lambda specs, sym, end, extra, **k: extra.shift(2).fillna(0.0).set_axis(["options_news", "options_fed_ahead"], axis=1) * 0.001)
    return made


def test_every_rule_runs_to_the_end_of_2026(world):
    r = e.run("2026-12-31")
    assert list(r) == [*e.FIRST, *e.SECOND, *e.THIRD, *e.NEIGHBOURS] and set(e.CANDIDATES) <= set(r)
    assert r.index[-1] == pd.Timestamp("2026-12-31") and r.notna().all().all()
    quiet = [k for k in r if not (r[k]["2026"] != 0).any()]
    assert not quiet, f"no trade in 2026: {quiet}"


def test_the_locked_years_stay_locked(monkeypatch):
    """Refused before a single price is read."""
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    monkeypatch.setattr(lab, "prices", lambda end: pytest.fail("prices were read"))
    with pytest.raises(PermissionError):
        e.run("2019-01-31")


def test_positions_know_no_later_price(world):
    """Tables from two worlds that are the same until a day in 2021, in the last week of a month, when most signals are used: the same positions until then.
    A pure calendar gives the same table all the time."""
    cut = "2021-06-25"
    a, b = e.futures_rules(panel(), "2026-12-31"), e.futures_rules(panel(late="2021-06-28"), "2026-12-31")
    signals = {"bonds_extension_race", "bonds_fed_drift", "bonds_news_drift", "stocks_fed_fear", "dollar_fed_ahead", "dollar_month_end", "dollar_month_end_relative", "dollar_month_end_turn",
               "dollar_month_end_1", "dollar_month_end_6", "commodity_reweight"}
    for name in a:
        pd.testing.assert_frame_equal(a[name][0].loc[:cut], b[name][0].loc[:cut], obj=name)
        assert a[name][0].equals(b[name][0]) == (name not in signals), name


def test_bonds_are_held_in_the_last_five_sessions(world):
    t = e.futures_rules(panel(), "2026-12-31")["bonds_extension"][0]
    held = pd.Series(t["ZN"].to_numpy(), e.earns(ROWS))
    c = e.place().reindex(held.index)
    assert (held.notna() == (c.left <= 4)).all() and set(held[c.month.isin([2, 5, 8, 11])].dropna()) == {20.0} and set(held[~c.month.isin([2, 5, 8, 11])].dropna()) == {10.0}


def test_the_january_basket_by_hand(world):
    """One fund gains 1% on the 7th last session of December, on the last of January and on the days next to them: only the days inside count."""
    c = e.place().loc[ROWS]
    in_, out_ = ROWS[(c.year == 2019) & (c.month == 12) & (c.y_left == 6)][0], ROWS[(c.year == 2020) & (c.month == 1) & (c.left == 0)][0]
    e_, i = lab.yahoo("NUV"), ROWS.get_indexer([in_, out_])
    for t in e.MUNIS:
        flat = pd.Series(100.0, ROWS)
        for k in (i[0] - 1, i[0], i[1], i[1] + 1):
            flat.iloc[k:] *= 1.01
        world[t] = e_.assign(open=flat, high=flat, low=flat, close=flat)
    world["^IRX"] = world.get("^IRX", lab.yahoo("^IRX")) * 0
    with lab.stressed(cost=0):
        r = e.funds_rules("2026-12-31")["muni_january"]
    x = r[r.abs() > 1e-9]
    assert list(x.index) == [in_, out_] and x.iloc[0] > 0
    with lab.stressed(cost=0, delay=1):
        late = e.funds_rules("2026-12-31")["muni_january"]
    assert list(late.index[late.abs() > 1e-9]) == [out_, ROWS[i[1] + 1]]                            # a day of delay moves both ends


def test_a_pair_waits_for_both_funds(world):
    late = lab.yahoo("IWM").loc["2020-01-02":]
    world["IWM"] = late
    r = e.funds_rules("2026-12-31")["small_russell"]
    assert (r[:"2020-05-31"] == 0).all() and (r["2020-06"] != 0).any()


def test_scale_and_choice_use_the_past_only():
    rng = np.random.default_rng(3)
    r = pd.Series(rng.normal(0, 0.01, len(ROWS)), ROWS).where(e.place().left.reindex(ROWS) <= 4, 0.0)
    a, b = e.level(r, 60, 0.01), e.level(pd.concat([r[:"2021"], 9 * r["2022":]]), 60, 0.01)
    assert a[:"2021"].equals(b[:"2021"]) and 0.06 < a["2018":].std() * 252**0.5 < 0.14
    x = pd.DataFrame(rng.normal(0, 0.01, (len(ROWS), 30)), ROWS)
    y = x.copy()
    y["2019-12-23":] *= -8                                       # from the day after the choice on
    on = (e.place().reindex(ROWS).month == 1).to_numpy() | (e.place().reindex(ROWS).y_left < 7).to_numpy()
    w, v = e.choose(e.so_far(x), on, 3, 3), e.choose(e.so_far(y), on, 3, 3)
    assert (w.loc["2019-12-20"] != 0).sum() == 6 and w[:"2020-11"].equals(v[:"2020-11"]) and not w.equals(v)
    day = w["2019-12-31":].iloc[0]
    past = np.log1p(x["2019-01-01":"2019-12-20"]).sum()
    assert set(day[day > 0].index) == set(past.nsmallest(3).index) and abs(day.sum()) < 1e-12 and day.abs().sum() == pytest.approx(2)


def test_learning_looks_back_only():
    """The better half of the columns turns round in the middle of 2022: the choice follows in July 2023, not before."""
    good = pd.DataFrame(0.001 * np.where(np.arange(len(ROWS))[:, None] % 2, 1.5, -0.5) * np.ones(2), ROWS, ["a", "b"])
    r = good.assign(b=-good["b"])
    r.loc["2022-07-01":] *= -20
    x = e.learned(r, 0.0)
    assert (x[:"2021-06-30"] == 0).all() and x["2021-07-01":"2023-06-30"].equals(r["a"]["2021-07-01":"2023-06-30"]) and x["2023-07-03":].equals(r["b"]["2023-07-03":])
