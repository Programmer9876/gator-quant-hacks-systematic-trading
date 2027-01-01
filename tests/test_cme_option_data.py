"""
test_cme_option_data.py -- option chains (src/cme/option_data.py) and the cross-market panel (src/cme/cross_data.py) on small made-up files.
No real data, no network: the raw files stand in a temporary folder.
"""
import json
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")

from src.cme import cross_data as cd, engine, option_check as oc, option_data as od
from src.cme.data import DEV_END, on_calendar

DAYS = pd.bdate_range("2018-01-02", "2018-02-28").drop(["2018-01-15", "2018-02-19"])


def stamp(day, hour=14, minute=30) -> int:
    return int((pd.Timestamp(day) + pd.Timedelta(hours=hour, minutes=minute)).tz_localize("America/New_York").timestamp())


def yahoo_file(folder, ticker, close, dividends=None, splits=None, days=DAYS):
    ev = {}
    if dividends:
        ev["dividends"] = {str(i): {"date": stamp(d, 9), "amount": a} for i, (d, a) in enumerate(dividends.items())}
    if splits:
        ev["splits"] = {str(i): {"date": stamp(d, 9), "numerator": a, "denominator": b} for i, (d, (a, b)) in enumerate(splits.items())}
    x = [None if np.isnan(v) else float(v) for v in close]
    r = {"meta": {"exchangeTimezoneName": "America/New_York"}, "timestamp": [stamp(d, 9) for d in days], "indicators": {"quote": [{k: x for k in ("open", "high", "low", "close", "volume")}]}, "events": ev}
    f = folder / (ticker.replace("^", "_") + ".json")
    f.write_text(json.dumps({"chart": {"result": [r]}}))
    return f


def chain_rows(day, close=100.0):
    """Two expiries, three strikes, calls and puts, every quote one cent wide around a simple value."""
    rows = []
    for e in ("2018-02-16", "2018-03-16"):
        for k in (95.0, 100.0, 105.0):
            for kind in ("call", "put"):
                v = round(max((close - k) * (1 if kind == "call" else -1), 0) + 2.0, 2)
                rows.append((day, pd.Timestamp(e), k, kind, v - 0.01, v + 0.01, 10, 100))
    return rows


COLS = ["date", "expiration", "strike", "type", "bid", "ask", "volume", "open_interest"]


@pytest.fixture
def raw(tmp_path, monkeypatch):
    """A tiny data set of one fund; returns write(rows) for its chain."""
    chains, series = tmp_path / "chains", tmp_path / "yahoo"
    for s in ("spy", "qqq", "iwm"):
        (chains / s).mkdir(parents=True)
    series.mkdir()
    monkeypatch.setenv("CME_OPTIONS_DIR", str(chains))
    monkeypatch.setenv("CME_YAHOO_RAW", str(series))
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    pd.DataFrame({"date": DAYS, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0}).to_parquet(chains / "spy" / "underlying_prices.parquet")
    yahoo_file(series, "SPY", np.full(len(DAYS), 100.0), dividends={DAYS[5]: 0.5})
    for t in od.INDEXES.values():
        yahoo_file(series, t, np.where(np.arange(len(DAYS)) == 3, np.nan, 12.0 + np.arange(len(DAYS))))
    monkeypatch.setattr("src.cme.yahoo._get", lambda url: pytest.fail("no test may use the network"))

    def write(rows, unpriced=()):
        """unpriced: numbers of the rows for which the publisher has no price of his own."""
        d = pd.DataFrame(rows, columns=COLS)
        d.assign(mark=((d["bid"] + d["ask"]) / 2).mask(d.index.isin(unpriced), 0.01)).to_parquet(chains / "spy" / "options_2018.parquet")
    return write


def test_build_sorts_and_leaves_out_bad_quotes(raw):
    good = [r for d in DAYS[:3] for r in chain_rows(d)]
    bad = [(DAYS[0], pd.Timestamp("2018-02-16"), 101.0, "call", 1.0, 0.0, 0, 0),               # no ask
           (DAYS[0], pd.Timestamp("2018-02-16"), 102.0, "call", 1.2, 1.1, 0, 0),               # bid above ask
           (DAYS[0], pd.Timestamp("2018-02-16"), 151.0, "call", 0.0, 0.1, 0, 0),               # more than half away
           (DAYS[0], pd.Timestamp("2019-06-21"), 100.0, "call", 1.0, 1.1, 0, 0),               # more than 400 days
           (DAYS[1], pd.Timestamp("2018-01-02"), 100.0, "call", 1.0, 1.1, 0, 0)]               # expired yesterday
    no_bid = [(DAYS[0], pd.Timestamp("2018-02-16"), 60.0, "put", 0.0, 0.02, 0, 5)]
    raw((good + bad + no_bid)[::-1])
    c = od.build("SPY")
    assert len(c["days"]) == len(DAYS) and list(c["first"][:5]) == [0, 13, 25, 37, 37]           # days without a chain stay, without quotes
    day0 = pd.DataFrame({k: c[k][:13] for k in ("expiry", "put", "strike", "bid", "ask", "oi", "volume")})
    assert day0.equals(day0.sort_values(["expiry", "put", "strike"], ignore_index=True))
    assert tuple(day0.iloc[3]) == (20180216, 1, 60000, 0, 200, 5, 0)                             # a bid of zero stays; prices in 1/100 cents
    assert (c["bid"] <= c["ask"]).all() and c["strike"].max() == 105000


def test_an_expiry_with_a_placeholder_is_not_quoted_that_day(raw):
    rows = [list(r) for d in DAYS[:3] for r in chain_rows(d)]
    odd = next(r for r in rows if r[:4] == [DAYS[1], pd.Timestamp("2018-02-16"), 95.0, "put"])
    odd[4:6] = 0.0, 4999.5
    raw(rows)
    c = od.build("SPY")
    assert list(c["first"][:4]) == [0, 12, 18, 30] and set(c["expiry"][12:18]) == {20180316} and c["ask"].max() == 70100
    odd[4:6] = 0.0, 95.0                                                                        # as dear as the strike: silly, but possible
    raw(rows)
    assert list(od.build("SPY")["first"][:4]) == [0, 12, 24, 36]


def test_half_a_price_is_no_price(raw):
    """2018-03-28 and the first days of new strikes: bid and ask are half of the true ones, and the publisher's own price is an empty 0.01."""
    rows = [list(r) for d in DAYS[:3] for r in chain_rows(d)]
    n = next(i for i, r in enumerate(rows) if r[:4] == [DAYS[1], pd.Timestamp("2018-02-16"), 95.0, "call"])
    rows[n][4:6] = 3.49, 3.51                                                                   # worth 7.00
    far = [DAYS[1], pd.Timestamp("2018-02-16"), 60.0, "put", 0.0, 0.12, 0, 5]                    # nobody buys it: 0.01 is a price like any other
    raw([*rows, far], [n, len(rows)])
    c = od.build("SPY")
    day1 = set(zip(c["expiry"][12:24], c["strike"][12:24], c["put"][12:24]))
    assert list(c["first"][:4]) == [0, 12, 24, 36] and (20180216, 95000, 0) not in day1 and (20180216, 60000, 1) in day1
    raw(rows, range(len(rows)))                                                                 # 2008: no option has a price of his, so that says nothing
    assert list(od.build("SPY")["first"][:4]) == [0, 12, 24, 36]


def test_true_quotes_for_which_the_publisher_has_no_price_stay(raw):
    """2018-02-05: the wildest day of the year has hundreds of very wide quotes without his price; without them, sold options are valued as if it had been calm.
    And SPY on 2012-04-30: five whole expiries without his price, but call less put says that they are true."""
    day, e = DAYS[1], pd.Timestamp("2018-06-15")
    near = pd.Timestamp("2018-02-16")
    wide = [(day, near, 97.5, "put", 0.3, 4.4, 31, 9), (day, near, 90.0, "put", 0.3, 4.4, 31, 9)]           # between 2 and 2; no neighbour on one side
    half = [(day, near, 102.5, "put", 0.3, 2.8, 31, 9)]                                       # wide as well, but between 2 and 7: 2015-11-13
    priced = [(day, pd.Timestamp("2018-03-16"), 60.0 + n / 2, "put", 0.1, 0.12, 0, 9) for n in range(40)]
    for part, left in ((1.0, 12 + 40 + 2 + 22), (0.5, 12 + 40 + 2)):
        whole = [(day, e, k, t, part * v, part * v + 0.02, 0, 9) for k in np.arange(80.0, 121, 4) for t, v in (("call", max(100 - k, 0) + 3), ("put", max(k - 100, 0) + 3))]
        rows = [*(r for d in DAYS[:3] for r in chain_rows(d)), *priced, *wide, *half, *whole]
        raw(rows, range(36 + 40, len(rows)))
        assert np.diff(od.build("SPY")["first"])[1] == left


def test_an_ask_far_below_the_value_at_once_is_no_quote(raw):
    """November 2010: options deep in the money at half their price. A little below it is possible, because the quotes are younger than the close."""
    e = pd.Timestamp("2018-02-16")
    cheap = [(DAYS[1], e, 80.0, "call", 10.0, 10.1, 5, 9), (DAYS[1], e, 120.0, "put", 9.9, 10.0, 5, 9)]
    late = [(DAYS[1], e, 81.0, "call", 17.0, 17.4, 5, 9), (DAYS[1], pd.Timestamp("2018-01-19"), 101.0, "put", 0.2, 0.3, 5, 9)]
    raw([r for d in DAYS[:3] for r in chain_rows(d)] + cheap + late)
    c = od.build("SPY")
    assert list(c["first"][:4]) == [0, 12, 26, 38] and {81000, 101000} < set(c["strike"][12:26]) and not {80000, 120000} & set(c["strike"][12:26])


def test_quotes_that_contradict_the_others_of_their_expiry(raw):
    """SPY on 2008-01-28: three strikes at half their price, call and put, and that year the publisher gives no price of his own. The options with other strikes
    stay, although near the money they are fewer than the false ones."""
    e, false = pd.Timestamp("2018-02-16"), (99.0, 101.0, 102.0)
    call = {96: 6.3, 97: 5.6, 98: 4.95, 99: 4.35, 100: 3.8, 101: 3.3, 102: 2.85, 103: 2.45, 104: 2.1, 105: 1.8}
    rows = []
    for d in DAYS[:3]:
        for k, v in call.items():
            for kind, x in (("call", v), ("put", v + k - 100)):
                x = x / 2 if d == DAYS[1] and k in false else x
                rows.append((d, e, float(k), kind, round(x - 0.02, 2), round(x + 0.02, 2), 100, 5))
    raw(rows, range(len(rows)))
    c = od.build("SPY")
    assert list(c["first"][:4]) == [0, 20, 34, 54]
    assert not {1000 * k for k in false} & set(c["strike"][20:34])
    wide = [(DAYS[1], e, 96.0, "call", 5.0, 5.3, 1, 5), (DAYS[1], e, 97.0, "call", 5.34, 5.6, 1, 5)]      # by four cents: no contradiction worth the name
    raw([r for r in rows if r[0] != DAYS[1]] + wide)
    assert list(od.build("SPY")["first"][:4]) == [0, 20, 22, 42]


def test_half_the_open_interest_is_doubled(raw):
    """2012-07-19: half of the open interest of every option for one day, or for several as in December 2018."""
    rows = [list(r) for d in DAYS[:5] for r in chain_rows(d)]
    for i, r in enumerate(rows):
        r[7] = (1000 + i % 12) // (2 if DAYS[1] <= r[0] <= DAYS[2] else 1)
    rows[13][7] = 990                                                                           # this one is whole that day
    rows[-12:] = [r[:7] + [100 * (r[2] == 95.0)] for r in rows[-12:]]                           # fewer, but not half: people closed their positions
    raw(rows)
    c = od.build("SPY")
    day = [np.sort(c["oi"][a:b]) for a, b in zip(c["first"][:5], c["first"][1:6])]
    assert (np.abs(day[1][1:] - day[0][1:]) <= 1).all() and day[1][0] == 990 and (np.abs(day[2] - day[0]) <= 1).all() and (day[3] == day[0]).all()
    assert list(day[4]) == [0] * 8 + [100] * 4


def test_only_the_placeholder_goes_when_the_other_quotes_fit_together(raw):
    """8 August 2011, the fund 6.5% down: the calls and puts on SPY of that week were traded a million times, and a strike nobody wanted had the ask 4999.50. The whole week was
    left out, so that nobody could sell or close an option of it in the worst week of the year."""
    def rows(skew):
        out = [(DAYS[0], pd.Timestamp("2018-02-16"), float(k), kind, v - 0.01, v + 0.01, 10, 100) for k in range(94, 107, 2)
               for kind, v in (("call", max(100.0 - k, 0) + 2 + skew * (k - 94)), ("put", max(k - 100.0, 0) + 2))]
        late = [(pd.Timestamp("2019-01-02"), *r[1:]) for r in out[:3]]         # rows after the last day are left out first
        return late + out + [(DAYS[0], pd.Timestamp("2018-02-16"), 120.0, kind, 0.0, 4999.5, 0, 0) for kind in ("call", "put")] + chain_rows(DAYS[1])
    raw(rows(0.0))
    c = od.build("SPY")
    assert list(c["first"][:3]) == [0, 14, 26] and c["strike"][:14].max() == 106000 and c["ask"].max() < 100000
    raw(rows(0.3))                                               # the strikes disagree about the fund by 3.60: nothing of that expiry is believed
    c = od.build("SPY")
    assert c["days"].index[0] == DAYS[1] and len(c["bid"]) == 12


def test_day_table(raw):
    raw([r for d in DAYS[:3] for r in chain_rows(d)])
    d = od.build("SPY")["days"]
    assert d["dividend"].iloc[5] == 0.5 and d["dividend"].sum() == 0.5
    assert d["rate"].iloc[4] == pytest.approx(0.16) and d["vix"].iloc[4] == 16.0
    assert d["vix"].iloc[3] == d["vix"].iloc[2] == 14.0                                          # no value that day: the last one


def test_the_same_contract_twice_is_an_error(raw):
    raw([*chain_rows(DAYS[0]), chain_rows(DAYS[0])[0]])
    with pytest.raises(ValueError, match="twice"):
        od.build("SPY")


def test_a_missing_year_between_others_is_an_error(raw, tmp_path):
    """A download that broke off: the days of 2017 would count as days on which nothing was quoted, and nobody would notice."""
    days, spy = pd.bdate_range("2016-01-04", DAYS[-1]), tmp_path / "chains" / "spy"
    pd.DataFrame({"date": days, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0}).to_parquet(spy / "underlying_prices.parquet")
    for t in ("SPY", *od.INDEXES.values()):
        yahoo_file(tmp_path / "yahoo", t, np.full(len(days), 12.0), days=days)
    raw([r for d in DAYS[:3] for r in chain_rows(d)])
    assert od.build("SPY")["days"].index[0] == DAYS[0]                                           # no file before the first chain: the fund starts later
    pd.DataFrame([(days[0], pd.Timestamp("2016-02-19"), 100.0, "call", 1.0, 1.1, 0, 0)], columns=COLS).assign(mark=1.05).to_parquet(spy / "options_2016.parquet")
    with pytest.raises(ValueError, match="2017 are missing"):
        od.build("SPY")


def test_a_contract_somebody_may_hold_stays_after_a_crash(raw, tmp_path):
    """The call at 140 is within 50% of the price while the fund stands at 100, and further away when it has fallen to 60. It stays, also in the next year: who holds it
    must be able to close it (condors on IWM of September 2008 could not and were held to the last day). A contract that was never near is left out as before."""
    spy, days = tmp_path / "chains" / "spy", pd.DatetimeIndex(["2017-12-28", "2017-12-29", "2018-01-02", "2018-01-03"])
    price = np.array([100.0, 60.0, 60.0, 100.0])
    pd.DataFrame({"date": days, **{k: price for k in ("open", "high", "low", "close")}}).to_parquet(spy / "underlying_prices.parquet")
    yahoo_file(tmp_path / "yahoo", "SPY", price, days=days)
    for t in od.INDEXES.values():
        yahoo_file(tmp_path / "yahoo", t, np.full(4, 12.0), days=days)
    e = pd.Timestamp("2018-02-16")
    held, never = (e, 140.0, "call", 0.0, 0.04, 0, 0), (e, 155.0, "call", 0.0, 0.03, 0, 0)
    for year in (2017, 2018):
        pd.DataFrame([(d, *q) for d in days if d.year == year for q in (held, never)], columns=COLS).assign(mark=0.02).to_parquet(spy / f"options_{year}.parquet")
    c = od.build("SPY")
    assert list(np.diff(c["first"])) == [1, 1, 1, 1] and set(c["strike"]) == {140000}
    price[0] = 60.0                                              # never near before the last day: a later day must not decide what is kept today
    pd.DataFrame({"date": days, **{k: price for k in ("open", "high", "low", "close")}}).to_parquet(spy / "underlying_prices.parquet")
    assert list(np.diff(od.build("SPY")["first"])) == [1]


def test_split_or_lost_dividend_is_an_error(raw, tmp_path):
    raw(chain_rows(DAYS[0]))
    yahoo_file(tmp_path / "yahoo", "SPY", np.full(len(DAYS), 100.0), splits={DAYS[9]: (2, 1)})
    with pytest.raises(ValueError, match="split"):
        od.build("SPY")
    yahoo_file(tmp_path / "yahoo", "SPY", np.full(len(DAYS) + 1, 100.0), dividends={"2018-02-19": 1.0}, days=DAYS.union([pd.Timestamp("2018-02-19")]))
    with pytest.raises(ValueError, match="ex-days"):
        od.build("SPY")


def test_save_and_load(raw, tmp_path):
    raw([r for d in DAYS[:3] for r in chain_rows(d)])
    c = od.build("SPY")
    od.save(c, tmp_path / "x" / "SPY_dev")
    z = od.load(tmp_path / "x" / "SPY_dev")
    assert z["sym"] == "SPY" and all(np.array_equal(c[k], z[k]) for k in ("first", "expiry", "strike", "put", "bid", "ask", "oi", "volume"))
    pd.testing.assert_frame_equal(c["days"], z["days"], check_freq=False, check_names=False)


def test_locked_years(raw):
    raw(chain_rows(DAYS[0]))
    for f in (od.build, od.day_table):
        with pytest.raises(PermissionError):
            f("SPY", "2019-01-02")
    with pytest.raises(PermissionError):
        cd.build("2019-01-02")
    assert od.stem("SPY").name == "SPY_dev" and od.stem("SPY", "2016-12-30").name == "SPY_2016-12-30" and cd.stem(DEV_END).name == "cross_dev"


def test_today_is_left_out(raw, tmp_path):
    """The file was written on DAYS[7] during trading: that day may still be running."""
    f = tmp_path / "yahoo" / "SPY.json"
    os.utime(f, (stamp(DAYS[7], 12), stamp(DAYS[7], 12)))
    assert od.daily("SPY").index[-1] == DAYS[6]


def test_a_false_close_is_left_out(raw, tmp_path, monkeypatch):
    close = np.linspace(100, 110, len(DAYS))
    close[7] = 140.0                                            # one wild close; the next one is right again
    yahoo_file(tmp_path / "yahoo", "^PUT", close)
    monkeypatch.setitem(od.FALSE_CLOSES, "^PUT", [str(DAYS[7].date())])
    d = od.daily("^PUT")["close"]
    assert list(DAYS.difference(d.index)) == [DAYS[7]]
    assert d.pct_change().abs().max() < 0.01 and d.loc[DAYS[8]] / d.loc[DAYS[6]] == pytest.approx(close[8] / close[6])


def test_the_engine_reads_what_python_writes(raw, tmp_path):
    """One sold call by hand: fund at 100, call 105 sold at 1.99, settled on 16 February."""
    if engine.binary(build=False) is None:
        pytest.skip("engine not built")
    raw([r for d in DAYS[DAYS <= "2018-02-16"] for r in chain_rows(d)])
    od.save(od.build("SPY"), tmp_path / "SPY_dev")
    engine.run("options", chain=tmp_path / "SPY_dev", specs="s: legs=-1C:m105 dte=45", out=tmp_path / "r", fee=0)
    t = pd.read_csv(tmp_path / "r_trades.csv")
    s = t.iloc[0]
    # Without a condition the first day already trades: at the bid, among the strikes quoted at that moment. Worthless at expiry.
    assert s["from"] == int(DAYS[0].strftime("%Y%m%d")) and s["to"] == 20180216 and s["premium"] == pytest.approx(1.99) and s["pnl"] == pytest.approx(1.99 * s["shares"])


def test_quotes_check_finds_copies_and_parity(raw, monkeypatch):
    raw([r for d in DAYS[:4] for r in chain_rows(d)])
    c = od.build("SPY")
    monkeypatch.setattr(oc, "load", lambda stem: c)
    q = oc.quotes("SPY")
    assert q["days"] == len(DAYS) and len(q["days without chain"]) == len(DAYS) - 4 and q["parity off (worst 1%)"] < 0.02


# ------------------------------------------------------------------------------------------------ the cross-market panel
def frame(days, price, roll=None, carry=1.0):
    p = pd.Series(price, index=pd.DatetimeIndex(days), dtype=float)
    return pd.DataFrame({"price": p, "chg": p.diff().fillna(0.0), "carry": carry, "roll": 0.0 if roll is None else np.array(roll, float)})


def test_an_extra_series_never_loses_a_move():
    main = DAYS[[0, 1, 3, 4, 5]]                                       # the main panel has no DAYS[2]
    x = on_calendar(main, [frame(DAYS[:6], [10, 11, 15, 16, 16, 20], [0, 0, 1, 0, 0, 0]), frame(DAYS[[1, 3, 5]], [5, 6, 8])])
    assert list(x["price"][:, 0]) == [10, 11, 16, 16, 20] and list(x["chg"][:, 0]) == [0, 1, 5, 0, 4]
    assert list(x["roll"][:, 0]) == [0, 0, 1, 0, 0] and list(x["ok"][:, 0]) == [1, 1, 1, 1, 1]
    # The second one starts later and has no quote on DAYS[4]: the price stays, nothing is tradable, the move comes with the next quote.
    assert np.isnan(x["price"][0, 1]) and list(x["price"][1:, 1]) == [5, 6, 6, 8] and list(x["ok"][:, 1]) == [0, 1, 1, 0, 1] and x["chg"][:, 1].sum() == 3


def test_a_quote_of_a_dropped_day_shows_with_the_next_quote_and_not_before():
    """DAYS[2] is not in the main panel and DAYS[3] has no quote: on DAYS[3] nothing is known, nothing moves and no roll is paid. The table for extra series
    showed the new price on DAYS[3] without its change, and left a roll there when the price had not moved."""
    main = DAYS[[0, 1, 3, 4, 5]]
    x = on_calendar(main, [frame(DAYS[[0, 1, 2, 4, 5]], [10, 11, 15, 16, 17]), frame(DAYS[[0, 1, 2, 4, 5]], [10, 11, 11, 11, 17], [0, 0, 1, 0, 0]),
                           frame(DAYS[[2, 4, 5]], [15, 16, 17])])
    assert x["price"][:, 0].tolist() == [10, 11, 11, 16, 17] and x["chg"][:, 0].tolist() == [0, 1, 0, 5, 1]
    assert x["roll"][:, 1].tolist() == [0, 0, 0, 1, 0] and (x["ok"][2] == 0).all()
    assert np.isnan(x["price"][:3, 2]).all() and x["chg"][:, 2].tolist() == [0, 0, 0, 0, 1]                    # nothing was held before the first quote


def test_fund_gauges_include_dividends(raw, tmp_path):
    yahoo_file(tmp_path / "yahoo", "HYG", np.r_[np.full(6, 80.0), np.full(len(DAYS) - 6, 79.6)], dividends={DAYS[6]: 0.4})
    g = cd.gauge("_HYG", DEV_END)
    assert np.allclose(g["price"], 100.0) and np.allclose(g["chg"], 0)


def test_old_strikes_of_qqq_that_nobody_trades_are_left_out():
    day = "2014-03-05"
    rows = [(day, 90.0, 0), (day, 89.63, 5), (day, 91.0, 7), (day, 90.63, 0), (day, 92.0, 0), (day, 93.0, 0), (day, 92.63, 0)]
    d = pd.DataFrame(rows + [("2014-03-12", 90.0, 0), ("2014-03-12", 89.63, 5)], columns=["date", "strike", "volume"]).assign(expiration=pd.Timestamp("2014-04-19"), type="put", mark=0.01)
    d["date"] = pd.to_datetime(d["date"])
    d.loc[5, "mark"] = 3.5
    assert od._ghosts("QQQ", d).tolist() == [True, *[False] * 8]                                 # traded, without a twin, a new option with its own price, or later: kept
    assert not od._ghosts("SPY", d).any()


def test_open_interest_moves_with_the_strikes(raw, monkeypatch):
    """QQQ on 2014-02-27: the lowered strikes have none in the raw file, all of it is still at the old ones, which are left out. Two days later a new option
    with an old strike shows half of what the old one had; nobody held it."""
    lower = lambda rows, oi: [(r[0], r[1], r[2] - 0.37, *r[3:7], oi) for r in rows]           # noqa: E731
    old = [(*r[:6], 0, 501 + 2 * i) for i, r in enumerate(chain_rows(DAYS[2]))]
    new = [(*r[:7], x) for r, x in zip(chain_rows(DAYS[3])[:2], (251, 40))]                   # 95 call: half of 501, rounded up; 95 put: real
    raw([*chain_rows(DAYS[0]), *chain_rows(DAYS[1]), *old, *lower(old, 0), *lower(chain_rows(DAYS[3]), 700), *new], unpriced=range(24, 36))
    monkeypatch.setattr(od, "TWICE", {"SPY": (str(DAYS[2])[:10], str(DAYS[3])[:10], 370)})
    c = od.build("SPY")
    day = lambda t: c["oi"][c["first"][t]:c["first"][t + 1]]                                 # noqa: E731
    assert sorted(day(1)) == [100] * 12 and sorted(day(2)) == [501 + 2 * i for i in range(12)] and sorted(day(3)) == [0, 40, *[700] * 12]


def test_the_day_on_which_all_strikes_were_lowered_is_in_the_file(raw, tmp_path, monkeypatch):
    """QQQ on 2014-02-27: the engine must know it, or options it holds keep a strike that no longer exists."""
    raw([r for d in DAYS[:5] for r in chain_rows(d)])
    assert "strike_cut" not in od.build("SPY")["days"]
    monkeypatch.setattr(od, "TWICE", {"SPY": (str(DAYS[2])[:10], str(DAYS[3])[:10], 370)})
    c = od.build("SPY")
    od.save(c, tmp_path / "x")
    for d in (c["days"], od.load(tmp_path / "x")["days"]):
        assert list(d.columns) == [*od.DAY_COLUMNS, "strike_cut"] and d["strike_cut"].tolist()[:5] == [0, 0, 0.37, 0, 0]


def test_quotes_of_the_locked_years_are_not_simulated_by_accident(tmp_path, monkeypatch):
    """`options zoo --chain FILE`: a file that goes beyond 2018 needs the open lock, like a panel."""
    from src.cme import __main__ as program
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    monkeypatch.setattr(program.subprocess, "run", lambda *a, **k: pytest.fail("the engine was started"))
    (tmp_path / "SPY_x.txt").write_text("CMECHAIN 1\nSPY\n2 0 1\nclose\n20181231 20190102\n")
    with pytest.raises(PermissionError, match="locked"):
        program.call("options", "--chain", tmp_path / "SPY_x")
