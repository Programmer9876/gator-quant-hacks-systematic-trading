"""Gauges from option chains (src/cme/alpha/option_flow.py) on a made-up chain whose answers are known."""
import re

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr

from src.cme import alpha_lab as lab, engine, option_data as od, synthetic
from src.cme.alpha import option_flow as of
from src.cme.data import save_panel

DAYS = pd.bdate_range("2014-01-02", periods=85).drop(["2014-01-20", "2014-02-17", "2014-04-18"])
RATE, EXTRA, VOL = 0.02, 0.01, 0.20                   # bills, what longs pay on top, volatility of every option
EXPIRIES = pd.to_datetime(["2014-01-10", "2014-01-18", "2014-02-22", "2014-03-22", "2014-04-17", "2014-06-21", "2014-09-20"])       # monthly ones were dated Saturday


def black(F, K, sd, put):
    d = np.log(F / K) / sd + sd / 2
    return np.where(put, K * ndtr(sd - d) - F * ndtr(-d), F * ndtr(d) - K * ndtr(d - sd))


def make_chain(calls: int = 100, puts: int = 300) -> dict:
    """Black's prices to a tenth of a cent, one volatility for all, `calls` and `puts` contracts open and traded at every strike, no dividends."""
    close = np.round(100 + np.cumsum(np.random.default_rng(3).normal(0, 0.6, len(DAYS))), 2)
    parts, first = [], [0]
    for t, day in enumerate(DAYS):
        for e in EXPIRIES[EXPIRIES >= day]:
            last = min(e, DAYS[DAYS <= e][-1]) if e <= DAYS[-1] else e
            years = (last - day).days / 365
            K, put = np.tile(np.arange(70, 131.0), 2), np.repeat([0, 1], 61)
            value = np.exp(-RATE * years) * black(close[t] * np.exp((RATE + EXTRA) * years), K, VOL * max(years, 1e-6) ** 0.5, put == 1)
            parts.append(pd.DataFrame({"expiry": int(e.strftime("%Y%m%d")), "strike": (K * 1000).astype(int), "put": put, "bid": np.maximum(value * 10000 - 5, 0).round().astype(int),
                                       "ask": (value * 10000 + 5).round().astype(int), "oi": np.where(put, puts, calls), "volume": np.where(put, puts, calls)}))
        first.append(first[-1] + sum(len(p) for p in parts[-len(EXPIRIES[EXPIRIES >= day]):]))
    days = pd.DataFrame({"open": close, "close": close, "dividend": 0.0, "rate": RATE, "vix": 20.0, "vix3m": 22.0}, index=DAYS)
    return {"days": days, "first": np.array(first)} | {k: v.to_numpy() for k, v in pd.concat(parts, ignore_index=True).items()}


@pytest.fixture
def market(monkeypatch):
    chain = make_chain()
    monkeypatch.setattr(lab, "chain", lambda sym, end=of.DEV_END: chain)
    monkeypatch.setattr(lab, "yahoo", lambda t, end=of.DEV_END: chain["days"][["open", "close", "dividend"]].assign(split=1.0, quoted=1.0))
    return chain


def test_volatility_from_prices():
    F, K, sd = np.full(6, 100.0), np.array([60, 80, 99, 100, 120, 170.0]), np.array([0.3, 0.1, 0.02, 0.05, 0.2, 0.6])
    assert np.allclose(of.implied_sd(black(F, K, sd, K < F), F, K), sd, rtol=2e-3)


def test_strikes_and_greeks(market):
    x = of.strikes(market, 5, 7)
    assert (x["oc"] == 100).all() and (x["op"] == 300).all() and x["t"].isin([5, 6]).all()
    y = x[(x["left"] > 20) & (x["K"].between(85, 115))]
    years = y["left"] / 365
    assert np.allclose(y["F"], y["S"] * np.exp((RATE + EXTRA) * years), rtol=2e-4) and np.allclose(y["vol"], VOL, atol=0.004)
    delta = lambda S, days, vol: ndtr(np.log(S * np.exp((RATE + EXTRA) * days / 365) / y["K"]) / (vol * (days / 365) ** 0.5) + vol * (days / 365) ** 0.5 / 2)      # noqa: E731
    usd, S, n = 100 * y["S"], y["S"], y["left"].astype(float)
    # Stock to trade per contract, by moving one thing at a time: the price by 1%, a day, a point of volatility.
    assert np.allclose(y["gam"], usd * (delta(S * 1.005, n, VOL) - delta(S * 0.995, n, VOL)), atol=40, rtol=0.03)
    assert np.allclose(y["chm"], usd * (delta(S, n - 0.5, VOL) - delta(S, n + 0.5, VOL)), atol=0.15 * usd.max() / 100)
    assert np.allclose(y["van"], usd * (delta(S, n, VOL + 0.005) - delta(S, n, VOL - 0.005)), atol=40, rtol=0.03)


def test_gauges_say_what_was_put_in(market):
    g = of.gauges("SPY")
    assert np.allclose(g["gamma"], (100 - 300) / 400) and np.allclose(g["interest"], np.log(3), atol=0.02)       # three puts for every call: dealers are short of gamma
    late = g.iloc[5:]
    assert np.allclose(late[["iv", "put25", "call25"]], 100 * VOL, atol=0.4) and np.allclose(late["funding"], 100 * EXTRA, atol=0.15)
    assert (late["charm"] != 0).all() and np.allclose(g["contango"], np.log(1.1)) and g["pin"].abs().max() < 0.031
    left = g["pain_left"].dropna()                                                                                # sessions to the third Friday, never fewer than two
    assert left.min() == 2 and left.max() == 10 and g.loc["2014-04-15", "pain_left"] == 2                         # Good Friday: the Thursday before it


def test_bad_counts_are_not_believed(market):
    good = of.gauges("SPY")
    a, b = market["first"][30], market["first"][31]
    market["oi"] = market["oi"].copy()
    market["oi"][a:b] //= 2                                                                                       # a day on which all counts are halved
    market["oi"][a:b][market["put"][a:b] == 1] //= 2
    market["volume"] = market["volume"].copy()
    market["volume"][market["first"][40]:market["first"][41]] *= 50                                               # and one of impossible volume
    g = of.gauges("SPY")
    assert g["interest"].iloc[30] == good["interest"].iloc[29] and g["gamma"].iloc[30] == good["gamma"].iloc[29]
    assert g["volume"].iloc[40] == good["volume"].iloc[39]
    late = [k for k in g if k.startswith("late_")]                                                                # the second group's rules have no such care: they see
    assert g.drop(index=DAYS[[30, 40]], columns=late).equals(good.drop(index=DAYS[[30, 40]], columns=late))       # the halved counts on the next day
    assert g[late].drop(index=DAYS[[31, 32, 40]]).equals(good[late].drop(index=DAYS[[31, 32, 40]]))


def test_calendars_reach_2026():
    dates = [20141220, 20150320, 20140417, 20181221, 20260618, 20261218, 20181228, 20261211]
    assert of.monthly(np.array(dates)).tolist() == [True] * 6 + [False] * 2
    days = pd.bdate_range("2008-01-02", "2026-12-31").drop(pd.to_datetime(["2014-04-18", "2026-06-19"]))
    e = days[of.expiries(days)]
    assert len(e) == 19 * 12 and {pd.Timestamp("2014-04-17"), pd.Timestamp("2026-06-18"), pd.Timestamp("2026-12-18")} <= set(e)
    assert days[of.expiries(days, 2, 4)][-1] == pd.Timestamp("2026-12-11") and days[of.expiries(days, 3, 3)][-1] == pd.Timestamp("2026-12-17")
    # Decided at a close, traded at the next: the first session earned is the second one after the decision.
    x = of.earning(days, 1, 5)
    k = days.get_loc(pd.Timestamp("2026-06-18"))
    assert (np.flatnonzero(x.iloc[k - 10:k + 10]) + k - 10 + 2 == np.arange(k + 1, k + 6)).all()
    # The last days of a file know the expiry that comes after them.
    whole, k = of.earning(days, -7, 0), days.get_loc(pd.Timestamp("2026-10-16"))
    assert all(of.earning(days[:n], -7, 0).equals(whole.iloc[:n]) for n in range(k - 12, k + 12))


def test_signals_do_not_know_the_future():
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2010-01-04", periods=900)
    names = """gamma charm vanna week_puts week_gamma interest crash volume ratio moneyness short lottery walls pin pin_share pain pain_left iv put25 call25
               open_c open_p buy_c buy_p book funding contango gross late_gamma late_vanna late_charm late_put_volume late_put_open late_crash_oi late_new_delta
               late_short_share late_expired late_wall late_wall_share""".split()
    g = pd.DataFrame(rng.normal(0, 1, (900, len(names))), index=days, columns=names)
    g = g.assign(iv=20 + g["iv"], pain_left=5.0, week_gamma=g["week_gamma"].abs(), gross=g["gross"].abs(), late_crash_oi=100 + g["late_crash_oi"], close=100 * np.exp(rng.normal(0, 0.01, 900).cumsum()), pin_share=0.2, ret=rng.normal(0, 0.01, 900))
    other = g.copy()
    other.iloc[600:] = other.iloc[600:] * 3 + 0.5
    a, b = of.signals(g), of.signals(other.assign(iv=other["iv"].clip(lower=5)))
    assert a.iloc[:600].equals(b.iloc[:600]) and not a.iloc[600:].equals(b.iloc[600:])
    assert a["gz"].iloc[300:].std() > 0.2 and a.iloc[300:][["gamma_calm", "pc_volume", "funding"]].abs().max().max() <= 2


def test_regression_learns_what_is_there_and_only_from_the_past():
    rng = np.random.default_rng(2)
    days = pd.bdate_range("2010-01-04", periods=1300)
    x = {f: pd.DataFrame(rng.normal(0, 1, (1300, 4)), index=days, columns=list("abcd")) for f in ("P", "Q")}
    y = {f: 0.5 * x[f]["b"] + pd.Series(rng.normal(0, 1, 1300), index=days) for f in x}
    p = of.learned(x, y)
    assert p["P"].loc[:"2010"].isna().all() and np.corrcoef(p["P"].loc["2012":], x["P"]["b"].loc["2012":])[0, 1] > 0.95
    y2 = {f: v.where(v.index < "2012-06-01", 100.0) for f, v in y.items()}
    q = of.learned(x, y2)
    assert q["P"].loc[:"2012"].equals(p["P"].loc[:"2012"]) and not q["P"].loc["2013":].equals(p["P"].loc["2013":])


def test_parts_of_a_day_by_hand(monkeypatch):
    days = pd.bdate_range("2015-03-02", periods=6)
    d = pd.DataFrame({"open": [100, 101, 103, 100, 99, 98.0], "close": [100, 102, 101, 100, 98, 99.0], "dividend": [0, 0, 1.0, 0, 0, 0], "quoted": 1.0}, index=days)
    bill = d.assign(close=3.6)
    monkeypatch.setattr(lab, "yahoo", lambda t, end=None: bill if t == "^IRX" else d)
    one = pd.DataFrame({"A": [0, 0, 1.0, 0, 0, 0]}, index=days)
    side = 0.0002
    # Bought at 102, sold and sold short at 103 (a dividend of 1 on the way), bought back at 101.
    r = of.sessions(one, -one, "2018-12-31")
    cost = max(0.01 / 102, side) + 2 * max(0.01 / 103, side) + 0
    assert r.iloc[2] == pytest.approx(104 / 102 - 1 - 0.036 / 360 - (101 / 103 - 1) - cost)
    assert r.iloc[3] == pytest.approx(-max(0.01 / 101, side)) and r.iloc[[0, 1, 4, 5]].abs().sum() == 0
    with lab.stressed(cost=0):
        night = of.sessions(one, 0 * one, "2018-12-31")
    assert night.iloc[2] == pytest.approx(104 / 102 - 1 - 0.036 / 360) and night.iloc[3] == 0
    # Held through: no trade at the opening.
    hold = pd.DataFrame({"A": [0, 0, 1.0, 1.0, 0, 0]}, index=days)
    assert of.sessions(hold, hold, "2018-12-31").iloc[2] == pytest.approx(104 / 102 - 1 - 0.036 / 360 + 101 / 103 - 1 - side)
    # The dials of the lab: twice the cost, and everything one session later.
    with lab.stressed(cost=2):
        assert of.sessions(one, -one, "2018-12-31").iloc[2] == pytest.approx(r.iloc[2] - cost)
    with lab.stressed(delay=1):
        assert np.flatnonzero(of.sessions(0 * one, one, "2018-12-31")).tolist() == [3, 4]                     # the cost of a trade at the close is paid on the next day
    # A later split (also one after the end of the file) made the price per share ten times as large: a cent was less.
    monkeypatch.setattr(lab, "yahoo", lambda t, end=None: bill if t == "^IRX" else d.assign(quoted=0.1))
    assert of.sessions(0 * one, one, "2018-12-31").iloc[2:4].tolist() == pytest.approx([101 / 103 - 1 - 0.01 / 10.3, -0.01 / 10.1])


def test_a_day_without_a_true_opening_price_is_ordered_but_not_filled(monkeypatch):
    """The size for a session must not depend on the prices of that session: what cannot be traded drops out of the result, not out of the plan."""
    days = pd.bdate_range("2015-01-01", periods=120)
    p = pd.Series(100 * np.exp(np.random.default_rng(8).normal(0, 0.01, 120).cumsum()), days)
    d = pd.DataFrame({"open": p * 1.001, "high": p * 1.01, "low": p * 0.99, "close": p, "dividend": 0.0, "quoted": 1.0}, index=days)
    e = days[of.expiries(days)][-1]
    bad = d.copy()
    bad.loc[e, "open"] = 2 * p[e]
    world = {"A": d, "B": bad, "^IRX": d.assign(close=0.0)}
    monkeypatch.setattr(lab, "yahoo", lambda t, end=None: world[t])
    a, b = of.settling("A", "2018-12-31"), of.settling("B", "2018-12-31")
    assert a.loc[e, "A"] > 0 and np.array_equal(a, b)
    assert of.sessions(0 * a, a, "2018-12-31", careful=True)[e] < 0 and of.sessions(0 * b, b, "2018-12-31", careful=True)[e] == 0


def test_orders_within_the_day_by_hand(monkeypatch):
    days = pd.bdate_range("2015-03-02", periods=3)
    d = pd.DataFrame({"open": [200, 200, 200.0], "high": [202, 201, 200.5], "low": [199.5, 197, 199.6], "close": [201.5, 198, 200], "dividend": 0.0, "quoted": 1.0}, index=days)
    monkeypatch.setattr(lab, "yahoo", lambda t, end=None: d)
    one, reach = pd.DataFrame({"A": 1.0}, index=days), pd.DataFrame({"A": 0.005}, index=days)                      # orders at 201 and 199
    r = of.touching(one, reach, "2018-12-31")
    # Sold at 201, closed at 201.5; bought at 199 and closed at 198 (201 was reached, but not passed); nothing on the last day.
    assert r.tolist() == pytest.approx([-0.5 / 200 - 0.0004, -1 / 200 - 0.0004, 0])
    # Stop orders with the move: bought at 201 and sold at 199 as soon as the price is there.
    with lab.stressed(cost=0):
        assert of.touching(-one, reach, "2018-12-31").tolist() == pytest.approx([0.5 / 200, ((198 - 201) + (199 - 198)) / 200, 0])
    with lab.stressed(delay=1):
        assert of.touching(one, reach, "2018-12-31").tolist() == pytest.approx([0, -1 / 200 - 0.0004, 0])


def test_lazy_positions_and_levels():
    x = pd.DataFrame({"A": [0.5, 0.6, 0.9, 0.8, np.nan, 0.1]})
    assert of.lazy(x)["A"].tolist() == [0.5, 0.5, 0.9, 0.9, 0.0, 0.0]
    days = pd.bdate_range("2008-01-02", periods=2000)
    r = pd.Series(np.random.default_rng(4).normal(0, 0.004, 2000), index=days)
    a, b = of.level(r), of.level(r.where(np.arange(2000) < 1500, r * 20))
    assert a.iloc[:1500].equals(b.iloc[:1500]) and abs(a.std() * 252**0.5 - 0.10) < 0.01
    assert of.level(r, 2.5).equals(r * 2.5)                                                                       # nothing hidden, not even the first day
    dust = of.level(r.where(np.arange(2000) >= 300, 1e-17))                                                        # rounding rests of an account that waits are no results
    assert (dust.iloc[:300] == 0).all() and dust.abs().max() < 0.05
    late = r.where(days >= "2012-01-02", 0.0)
    assert np.allclose(of.sized([r, late], 1).loc["2012":], r.loc["2012":]) and np.allclose(of.sized([r, late], 0.5).loc["2012":], r.loc["2012":] * 2**0.5)
    assert of.blend([r, late], 1.0).loc[:"2011"].equals(r.loc[:"2011"]) and np.allclose(of.blend([r, late], 1.0).loc["2012":], r.loc["2012":])


def test_option_rules_know_their_signals():
    assert of.steps("gz").count("size=0.25") == 4 and of.steps("gz").endswith("if=gz>1.5")
    used = {name for rule in (of.OPTION_RULES | of.OTHER_RULES).values() for name in re.findall(r"([a-z]+)[<>]", rule)}
    assert used <= set(of.ENGINE)


def test_foreign_funds_may_be_missing(monkeypatch):
    def offline(*_):
        raise OSError("no network")
    monkeypatch.setattr(lab, "yahoo", offline)
    with pytest.warns(UserWarning, match="left out"):
        assert of.abroad(of.OPENING, "2018-12-31") == []
    assert of.sized([], 0.5).empty


def test_every_variant_is_explained_and_the_locked_years_stay_locked(monkeypatch):
    assert len(of.NAMES) == len(set(of.NAMES)) == sum(map(len, (of.FIRST_LIST, of.SECOND_LIST, of.THIRD_LIST, of.FOURTH_LIST, of.OTHER_LIST, of.OTHER_SECOND_LIST))) and set(of.CANDIDATES) <= set(of.NAMES)
    assert {*of.TIMES, *of.OPTION_RULES, *of.OTHER_RULES, *of.BETWEEN, *of.DEALERS, *of.BUYERS} <= set(of.NAMES)
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    for f in (of.run, of.calendar):
        with pytest.raises(PermissionError):
            f("2019-01-31")


def test_the_hedge_pays_what_the_lab_asks_and_double_costs_double_everything(monkeypatch):
    seen, days = [], pd.bdate_range("2015-01-05", periods=5)
    traded = 0.004                                                                                                # shares per dollar of capital each day

    def engine(text, f, end, extra, **fees):                                                                      # the simulator doubles each cost, as lab.options does
        seen.append(fees)
        return pd.DataFrame({"calm_sized.0": 0.001 - traded * fees["stock_half"] * lab._stress["cost"]}, index=days)
    monkeypatch.setattr(lab, "options", engine)
    d = of.Desk.__new__(of.Desk)
    d.end, d.s = "2018-12-31", {f: pd.DataFrame(0.0, index=days, columns=of.ENGINE) for f in of.FUNDS}
    d.g = {f: pd.DataFrame({"close": [40, 50, 100, 200, 300.0]}, index=days) for f in of.FUNDS}
    for cost in (1, 2):
        side = np.array([0.01, 0.01, 0.02, 0.04, 0.06]) * cost                                                    # a cent, or 0.02% of the price
        with lab.stressed(cost=cost):
            assert np.allclose(d.options({"calm_sized": of.OPTION_RULES["calm_sized"]})["calm_sized"], 5 * (0.001 - traded * side))
    assert all(set(x) == {"stock_half", "borrow"} for x in seen)                                                  # the other costs are the lab's own
    assert [x["borrow"] for x in seen] == [of.BORROW] * 12                                                           # doubled by the lab


def test_the_calendar_does_not_know_of_a_storm(market):
    """29 and 30 October 2012 had no session and nobody knew it on the 26th: the options of 2 November had five sessions left."""
    days = market["days"].iloc[:12].set_axis(pd.bdate_range("2012-10-16", periods=16).drop(pd.to_datetime(["2012-10-29", "2012-10-30", "2012-11-05", "2012-11-06"])))
    c = market | {"days": days, "first": market["first"][:13], "expiry": np.where(market["expiry"] == 20140118, 20121102, market["expiry"])}
    x = of.strikes(c, 8, 9).query("expiry == 20121102")
    assert days.index[8] == pd.Timestamp("2012-10-26") and set(x["sess"]) == {5} and set(x["left"]) == {7}


# ------------------------------------------------------------------------------------------------ the rules of the second group, on a larger made-up world
WORLD, CUT = pd.bdate_range("2016-06-01", periods=420).drop("2017-07-04"), "2017-10-31"


def made_up(sym="SPY", days=WORLD, seed=1, vol=0.2, hole=50):
    """Monthly and weekly expiries, no interest, one volatility for all strikes; open interest and volume at random. Day `hole` has no quotes."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, vol / 252**0.5, len(days))))
    d = pd.DataFrame(20.0 + rng.normal(0, 1, (len(days), len(od.DAY_COLUMNS))), days, od.DAY_COLUMNS)
    d["close"], d["open"], d["high"], d["low"], d["dividend"], d["rate"] = close, close * np.exp(rng.normal(0, 0.003, len(days))), close * 1.02, close * 0.98, 0.0, 0.0
    d.index.name = "date"
    fridays = pd.date_range(days[0], days[-1] + pd.Timedelta(days=70), freq="W-FRI")
    parts = []
    for t, (day, S) in enumerate(zip(days, close)):
        left = np.array([(e - day).days for e in fridays])
        for e, n in zip(fridays, left):
            if t == hole or not (0 <= n <= 63) or (n > 14 and not 15 <= e.day <= 21):
                continue
            K = np.arange(np.ceil(S * 0.8 / 2) * 2, S * 1.2, 2.0)
            for put in (0, 1):
                v = black(S, K, vol * (n / 365) ** 0.5, put == 1) if n else (K - S) * (2 * put - 1)
                v = np.maximum(v, 0)
                parts.append(pd.DataFrame({"row": t, "expiry": int(e.strftime("%Y%m%d")), "put": put, "strike": np.rint(K * 1000), "bid": np.floor(v * 10000), "ask": np.ceil(v * 10000) + 10,
                                           "oi": rng.integers(1, 5000, len(K)), "volume": rng.integers(0, 900, len(K))}))
    q = pd.concat(parts, ignore_index=True).astype("int32")
    first = np.r_[0, np.cumsum(np.bincount(q["row"], minlength=len(days)))].astype("<i8")
    return {"sym": sym, "days": d, "first": first, **{c: q[c].to_numpy("<i4") for c in ("expiry", "strike", "put", "bid", "ask", "oi", "volume")}}


@pytest.fixture(scope="module")
def c():
    return made_up()


def late(c, monkeypatch):
    monkeypatch.setattr(lab, "chain", lambda sym, end=of.DEV_END: c)
    monkeypatch.setattr(lab, "yahoo", lambda t, end=of.DEV_END: c["days"][["open", "close", "dividend"]])
    g = of.gauges("SPY")
    return g[[k for k in g if k.startswith("late_")]].rename(columns=lambda k: k[5:])


def test_open_interest_of_the_rows_before(c):
    day = np.repeat(np.arange(len(WORLD)), np.diff(c["first"]))
    names = list(zip(c["expiry"], c["put"], c["strike"]))
    oi = {(t, *n): v for t, n, v in zip(day, names, c["oi"])}
    one, two = of.earlier(c, 1), of.earlier(c, 2)
    assert (one[day == 0] == 0).all() and (two[day == 1] == one[day == 1]).all()                                  # nothing before the first day, no change on the second
    for t, before, more in ((20, 19, 18), (51, 49, 48)):                                                          # day 50 has no chain: the row before it counts
        for i in np.flatnonzero(day == t)[::7]:
            np.testing.assert_equal([one[i], two[i]], [oi.get((before, *names[i]), np.nan), oi.get((more, *names[i]), np.nan)])


def test_an_option_without_a_quote_for_a_day_was_not_opened_anew(c, monkeypatch):
    """Cleaning leaves out single quotes (2018-03-28: hundreds). The days after, their contracts must not count as opened."""
    keep = np.ones(len(c["oi"]), bool)
    keep[c["first"][200]:c["first"][201]] = np.arange(c["first"][201] - c["first"][200]) % 2 == 0
    z = c | {"first": np.r_[0, np.cumsum(keep)][c["first"]]} | {k: c[k][keep] for k in ("expiry", "strike", "put", "bid", "ask", "volume")}
    g = late(z | {"oi": np.full(keep.sum(), 1000, "<i4")}, monkeypatch)
    assert g["new_delta"].iloc[199:205].abs().max() < 1e-12


def test_options_whose_strikes_were_lowered_were_not_opened_anew(c):
    """QQQ on 2014-02-27: all strikes fell by 0.37, and for two days no option had any open interest the day before."""
    z = c | {"strike": c["strike"] - np.where(np.arange(len(c["oi"])) >= c["first"][200], 370, 0).astype("<i4"), "days": c["days"].assign(strike_cut=np.where(np.arange(len(WORLD)) == 200, 0.37, 0.0))}
    for n in (1, 2):
        np.testing.assert_array_equal(of.earlier(z, n), of.earlier(c, n))
    assert (of.lowered(z)[[199, 200, -1]] == [0, 370, 370]).all()


def test_a_change_of_todays_open_interest_changes_nothing_today(c, monkeypatch):
    g, a, b = late(c, monkeypatch), c["first"][200], c["first"][201]
    z = c | {"oi": c["oi"].copy()}
    z["oi"][a:b] *= 3
    z["oi"][a] += 100_000
    h = late(z, monkeypatch)
    pd.testing.assert_frame_equal(g.iloc[:201], h.iloc[:201])
    assert not np.allclose(g.iloc[201].dropna(), h.iloc[201].dropna())
    assert g.iloc[50].isna().all()                                                                                # no chain, no opinion


def test_signs_of_the_dealers_position(c, monkeypatch):
    only = lambda oi: late(c | {"oi": oi}, monkeypatch).iloc[60:]                                                 # noqa: E731
    calls, puts = only(np.where(c["put"] == 0, c["oi"], 0)), only(np.where(c["put"] == 1, c["oi"], 0))
    assert np.allclose(calls["gamma"], 1) and np.allclose(puts["gamma"], -1)                                       # they own the calls and are short the puts
    K, S = c["strike"] / 1000, np.repeat(c["days"]["close"].to_numpy(), np.diff(c["first"]))
    g = only(np.where((c["put"] == 1) & (K < S * 0.96) | (c["put"] == 0) & (K > S * 1.04), 1000, 0))
    assert (g["charm"].dropna() > 0).mean() > 0.95 and (g["vanna"] > 0).all()                                      # options far away decay: dealers buy; volatility falls: dealers buy


def test_wall_is_the_strike_with_the_largest_open_interest(c, monkeypatch):
    day, monday = (WORLD.get_loc(pd.Timestamp(d)) for d in ("2017-03-16", "2017-03-20"))
    S, z = c["days"]["close"].iloc[day], c | {"oi": c["oi"].copy()}
    K, rows = np.round(S * 1.02 / 2) * 2, slice(c["first"][day - 1], c["first"][day])
    z["oi"][rows] = np.where((c["strike"] == K * 1000) & (c["expiry"] == 20170317), 10**6, 1)[rows]
    g = late(z, monkeypatch)
    assert g["wall"].iloc[day] == pytest.approx(K / S - 1) and g["wall_share"].iloc[day] > 0.99
    assert g["wall"].iloc[monday - 1:monday + 1].isna().any()                                                      # the expiry day itself no longer pulls


def test_days_of_settlement():
    f = of.third_fridays(pd.DatetimeIndex(["2008-01-02", "2014-12-31"]))
    assert pd.Timestamp("2008-03-20") in f and pd.Timestamp("2014-04-17") in f                                    # Good Friday: the Thursday before it
    assert pd.Timestamp("2012-06-15") in f and len(f) == 8 * 12
    v = of.vix_settlements(pd.DatetimeIndex(["2016-01-04", "2018-12-31"]))
    assert set(pd.to_datetime(["2017-06-21", "2018-01-17", "2018-02-14", "2018-11-21", "2018-12-19"])) <= set(v)


@pytest.fixture
def world(monkeypatch, tmp_path, c):
    """Everything run() reads, made up: three chains, Yahoo prices, a panel."""
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    chain, rng = {"SPY": c, "QQQ": made_up("QQQ", seed=2), "IWM": made_up("IWM", seed=3)}, np.random.default_rng(9)
    quotes = {s: x["days"][["open", "high", "low", "close", "dividend"]].assign(split=1.0) for s, x in chain.items()}
    for t in ("^VIX", "^SKEW", "^VVIX", "^IRX", "VIXY", "DIA", *(f for f, *_ in of.OPENING + of.LATER)):
        p = 20 * np.exp(np.cumsum(rng.normal(0, 0.01, len(WORLD))))
        quotes[t] = pd.DataFrame({"open": p * 1.001, "high": p * 1.01, "low": p * 0.99, "close": p, "dividend": 0.0, "split": 1.0}, WORLD)
    quotes["^IRX"][["open", "high", "low", "close"]] = 1.0
    monkeypatch.setattr("src.cme.option_data.daily", lambda t: quotes[t].copy())
    for s, x in chain.items():
        od.save(x, tmp_path / s)
    monkeypatch.setattr(lab, "_chain_stem", lambda sym, end: lab.guard(end) or tmp_path / sym)
    p = synthetic.make_panel(len(WORLD), 1, 5, missing=0.0, start=str(WORLD[0].date()))
    p["dates"], p["sym"] = WORLD, ["ES", "VX", "ZN", "GC", "6J"]
    save_panel(p, tmp_path / "panel")
    monkeypatch.setattr(lab, "_stem", lambda end: lab.guard(end) or tmp_path / "panel")


@pytest.mark.skipif(engine.binary() is None, reason="the C++ engine is not built")
def test_run_works_and_knows_nothing_of_tomorrow(world):
    r = of.run()
    assert list(r) == of.NAMES and (r.abs().sum() > 0).mean() > 0.9, r.abs().sum()
    bad = lab.peek(of.run, cuts=(CUT,))
    assert [n for n in bad[CUT] if "did not reach" not in n] == []
    with lab.stressed(cost=2):
        dear = of.run()
    x = r.std() > 0
    assert (dear.sum() < r.sum())[x & ~r.columns.isin(["mix_all"])].mean() > 0.9
    with lab.stressed(delay=1):
        late = of.run()
    assert [k for k in r if x[k] and np.allclose(late[k].fillna(0), r[k].fillna(0))] == []                        # every rule obeys the second dial


def test_attack_puts_every_number_in_its_own_row(monkeypatch):
    days, rng = pd.bdate_range("2008-01-01", periods=1500), np.random.default_rng(5)
    r = pd.DataFrame(rng.normal(0.0003, 0.006, (1500, 3)), days, ["a", "b", "c"])
    monkeypatch.setattr(of, "run", lambda end=of.DEV_END, speed=1.0: r * speed - 0.0001 * (lab._stress["cost"] - 1))
    monkeypatch.setattr(of, "TRIED", 3)
    monkeypatch.setattr(lab, "judge", lambda x, tried: pd.DataFrame({"t": [3.0, 2, 1], "p_luck": 0.1}, x.columns))
    monkeypatch.setattr(lab, "peek", lambda run, cuts: {"2017-01-02": ["b"]})
    a = of.attack()
    assert list(a.index) == ["a", "b", "c"] and of._kept is None and a["peeks"].tolist() == ["", "2017-01-02", ""]
    sharpe = lambda x: x.mean() / x.std() * 252**0.5                                                              # noqa: E731
    assert a["sharpe"].tolist() == pytest.approx(sharpe(r).tolist()) and a["cost2"].tolist() == pytest.approx(sharpe(r - 0.0001).tolist())
    y = r["b"][r.index.year != r["b"].groupby(r.index.year).sum().idxmax()]
    assert a.loc["b", "no_best_year"] == pytest.approx(sharpe(y))


def test_signs_of_the_second_groups_signals():
    """The last day is unusual in one gauge at a time: which way does each variant point?"""
    rng, days = np.random.default_rng(4), pd.bdate_range("2010-01-04", periods=400)
    names = [f"late_{k}" for k in ("gamma", "vanna", "charm", "put_volume", "put_open", "crash_oi", "new_delta", "short_share", "expired", "wall", "wall_share")] + ["iv", "put25", "call25"]
    g = pd.DataFrame(1 + 0.01 * rng.normal(size=(400, len(names))), days, names)
    g["close"] = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 400)))
    g.iloc[-1, -1] = g["close"].iloc[-2] * 1.02                                                                    # a rise on the last day
    for gauge, name, want in (("late_gamma", "gamma_low", -1), ("late_gamma", "gamma_turn", -1), ("iv", "vanna_calm", 1), ("late_charm", "charm", 1), ("late_put_volume", "put_volume", 1),
                              ("late_put_open", "put_open", 1), ("late_crash_oi", "crash_oi", -1), ("late_new_delta", "new_delta", 1), ("put25", "skew_up", -1), ("late_wall_share", "wall", 1)):
        z = g.copy()
        z.iloc[-20:, z.columns.get_loc(gauge)] += np.linspace(0.01, 0.5, 20)
        assert np.sign(of.late_signals(z)[name].iloc[-1]) == want, name
