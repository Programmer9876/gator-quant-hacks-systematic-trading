"""
test_cme_data.py -- the futures data layer (src/cme/data.py) on small made-up raw files: every expected number can be worked
out by hand, no real data is read.

The files have the layout of the public data sets: one row per time stamp with the contract held (PRICE), the next one
(FORWARD) and a neighbour (CARRY), each with its contract month. They stand in a temporary folder.
Run:  python -m pytest tests/test_cme_data.py -q
"""
import numpy as np
import pandas as pd
import pytest

from src.cme import data as da
from src.cme.cross_data import VX
from src.cme.synthetic import make_panel
from src.cme.universe import BY_SYM, CLASSES, UNIVERSE

ES, GC, ZN = (BY_SYM[s] for s in ("ES", "GC", "ZN"))
MAR, JUN, SEP, DEC = 20180300, 20180600, 20180900, 20181200
NONE = (np.nan, np.nan)
HEAD = ["DATETIME", "CARRY", "CARRY_CONTRACT", "PRICE", "PRICE_CONTRACT", "FORWARD", "FORWARD_CONTRACT"]


# ---------------------------------------------------------------------------------------------- made-up raw files
@pytest.fixture
def raw(tmp_path, monkeypatch):
    """Two empty data sets. Returns write(rows, contract, newer, adjusted); `newer` = tail of the file name in the newer data
    set, `adjusted` = one back-adjusted price per row."""
    main, new = tmp_path / "main" / "data" / "futures", tmp_path / "new" / "data"
    for d in (main / "multiple_prices_csv", main / "csvconfig", new / "multiple_prices_csv"):
        d.mkdir(parents=True)
    (main / "csvconfig" / "spreadcosts.csv").write_text("Instrument,SpreadCost\nSP500,0.4\nGOLD,0.01\n")
    monkeypatch.setenv("CME_PST_DIR", str(tmp_path / "main"))
    monkeypatch.setenv("CME_NEW_DIR", str(tmp_path / "new"))
    monkeypatch.delenv("CME_HOLDOUT", raising=False)

    def write(rows, c=ES, newer=None, adjusted=None):
        folder, name = main if newer is None else new, f"{c.pst}{newer or ''}.csv"
        pd.DataFrame(rows, columns=HEAD).to_csv(folder / "multiple_prices_csv" / name, index=False)
        if adjusted is not None:
            (folder / "adjusted_prices_csv").mkdir(exist_ok=True)
            pd.DataFrame({"DATETIME": [r[0] for r in rows], "price": adjusted}).to_csv(folder / "adjusted_prices_csv" / name, index=False)
        return c
    return write


def row(day, hour, price, held, fwd=NONE, carry=NONE):
    """One raw row; fwd and carry are (price, contract)."""
    return [pd.Timestamp(day) + pd.Timedelta(hours=hour), *carry, price, held, *fwd]


def hourly(days, close, stamp, held, nxt, hours=range(14, 22)):
    """Intraday rows that walk to the close of each day and a 23:00 row with the price `stamp`. The next contract costs 5 more.
    The usual 8 intraday rows are fewer than a full record, so the 23:00 row is used as long as it can be trusted."""
    rows, last = [], close[0] - 1
    for d, c, s, h, n in zip(days, close, stamp, held, nxt):
        path = [last + (c - last) * k / len(hours) for k in range(1, len(hours) + 1)]
        rows += [row(d, hour, p, h, fwd=(p + 5, n)) for hour, p in zip([*hours, 23], [*path, s])]
        last = c
    return rows


def walk(n, seed=1, start="2012-01-02"):
    """Business days and closes that move by 3 or 4 points every day (never zero, so every day counts in the stale test)."""
    return pd.bdate_range(start, periods=n), 1000.0 + np.cumsum(np.random.default_rng(seed).choice([-4.0, -3.0, 3.0, 4.0], n))


def closes(c, days, prices, held=DEC):
    return [row(d, 23, p, held) for d, p in zip(days, prices) if np.isfinite(p)]


# ---------------------------------------------------------------------------------------------- which row is the close
def test_stale_2300_rows_are_noticed_and_the_intraday_row_is_used(raw):
    """120 days with a right 23:00 row, then 80 days on which it holds yesterday's close."""
    days, close = walk(200)
    stamp = np.where(np.arange(200) < 120, close + 0.5, np.r_[close[0], close[:-1]])
    x = da.clean_market(raw(hourly(days, close, stamp, [DEC] * 200, [MAR + 10000] * 200)), "2012-12-31")
    assert x.index.equals(days)
    # trustworthy rows are kept as they are
    assert (x["src"][:120] == "D").all() and np.array_equal(x["price"][:120], close[:120] + 0.5)
    # the switch comes as soon as the share of stale days within the window passes the limit, not later
    switch = 120 + int(da.STALE_LIMIT * da.STALE_WINDOW)
    assert (x["src"][120:switch] == "D").all() and (x["src"][switch:] == "L").all()
    assert np.allclose(x["price"][switch:], close[switch:], rtol=0, atol=1e-9)


def test_a_stale_2300_row_alone_is_no_quote(raw):
    days, close = walk(120)
    rows = hourly(days, close, np.r_[close[0], close[:-1]], [DEC] * 120, [MAR + 10000] * 120)
    lonely = days[100]
    rows = [r for r in rows if r[0].normalize() != lonely or r[0].hour == 23]
    x = da.clean_market(raw(rows), "2012-12-31")
    assert lonely not in x.index and len(x) == 119
    # the move of the missing day is part of the next one
    assert x["chg"][days[101]] == pytest.approx(close[101] - close[99])


def test_a_full_hourly_record_beats_the_2300_row(raw):
    days, close = walk(30)
    x = da.clean_market(raw(hourly(days, close, close + 0.5, [DEC] * 30, [MAR + 10000] * 30, hours=range(12, 22))), "2012-12-31")
    assert (x["src"] == "L").all() and np.allclose(x["price"], close, rtol=0, atol=1e-9)


def test_weekend_rows_are_left_out(raw):
    rows = [row("2018-03-02", 23, 100.0, JUN), row("2018-03-04", 23, 90.0, JUN), row("2018-03-05", 23, 101.0, JUN)]
    x = da.clean_market(raw(rows), "2018-12-31")
    assert list(x["price"]) == [100.0, 101.0]


def test_a_price_that_only_repeats_the_day_before_is_no_close(raw):
    """Rows are also written when only the next contract trades. They repeat the held contract's old price (102): the 23:00 row
    has the close (109)."""
    days = pd.bdate_range("2018-05-01", periods=2)
    rows = [row(days[0], h, 100 + h / 10, JUN, fwd=(105, SEP)) for h in range(8, 21)] + [row(days[0], 23, 102.0, JUN, fwd=(105, SEP))]
    rows += [row(days[1], h, 102.0, JUN, fwd=(105 + h, SEP)) for h in range(8, 21)] + [row(days[1], 23, 109.0, JUN, fwd=(126, SEP))]
    x = da.clean_market(raw(rows), "2018-12-31")
    assert list(x["price"]) == [102.0, 109.0] and list(x["src"]) == ["L", "D"]


def test_the_last_of_several_rows_of_one_moment_counts(raw):
    """The file says every close twice, first a wrong one, and is not sorted by time. The usual sort mixed the two at random."""
    days = pd.bdate_range("2018-01-02", periods=60)
    x = da.clean_market(raw(closes(ES, days, np.full(60, 90.0)) + closes(ES, days, 100.0 + np.arange(60))), "2018-12-31")
    assert x["price"].tolist() == (100.0 + np.arange(60)).tolist()


def test_early_years_without_real_trading_are_left_out(raw):
    c = BY_SYM["ZQ"]
    assert c.since == "1999-01-01"
    days = pd.bdate_range("1998-12-28", periods=6)
    assert list(da.clean_market(raw(closes(c, days, np.arange(95.0, 101)), c), "2018-12-31").index) == list(days[4:])


def test_later_rows_never_change_earlier_output(raw):
    """Cut the file, or fill its future with nonsense: everything up to that day stays the same to the last bit."""
    n, r = 260, np.random.default_rng(3)
    days, close = walk(n, seed=2)
    yesterday = np.r_[close[0], close[:-1]]
    stamp = np.where(r.random(n) < np.linspace(0, 0.9, n), yesterday, close + 0.25)        # the 23:00 rows get worse and worse
    con = np.array([20120300, 20120600, 20120900, 20121200, 20130300, 20130600])
    k = np.arange(n) // 60
    close, stamp = close + 5 * k, stamp + 5 * k                                             # every later contract costs 5 more
    rows = hourly(days, close, stamp, con[k], con[k + 1])
    whole = da.clean_market(raw(rows), "2013-12-31")
    assert set(whole["src"]) == {"L", "D"} and whole["roll"].sum() == 4

    def same(early, cut):
        late = whole[whole.index <= cut]
        # whether the last close was a farewell to the old contract is only known the next day
        exact = dict(check_exact=True, check_freq=False)
        pd.testing.assert_frame_equal(early.iloc[:-1], late.iloc[:-1], **exact)
        pd.testing.assert_frame_equal(early.iloc[-1:].drop(columns="roll"), late.iloc[-1:].drop(columns="roll"), **exact)

    for cut in days[[59, 119, 170]]:                                                        # the first two are nights of a roll
        same(da.clean_market(ES, str(cut.date())), cut)
        junk = [r0 if r0[0] < cut + pd.Timedelta(days=1) else
                [r0[0], np.nan, np.nan, 5000 * r.random(), int(r.choice(con)), 5000 * r.random(), int(r.choice(con))]
                for i, r0 in enumerate(rows) if r0[0] < cut + pd.Timedelta(days=1) or i % 4 == 0]
        mixed = da.clean_market(raw(junk), "2013-12-31")
        same(mixed[mixed.index <= cut], cut)
        raw(rows)


# ---------------------------------------------------------------------------------------------- rolls
@pytest.mark.parametrize("column", ["fwd", "carry"])
def test_roll_profit_is_the_new_contract_against_itself(raw, column):
    """On 9 March we hold June for the first time. It stood at 106.5 the evening before: we made 0.5, not 107 - 101 = 6."""
    x = da.clean_market(raw([row("2018-03-07", 23, 100.0, MAR, **{column: (105.0, JUN)}),
                             row("2018-03-08", 23, 101.0, MAR, **{column: (106.5, JUN)}),
                             row("2018-03-09", 23, 107.0, JUN, fwd=(112.0, SEP)),
                             row("2018-03-12", 23, 104.0, JUN, fwd=(109.0, SEP))]), "2018-12-31")
    assert list(x["chg"]) == [0.0, 1.0, 0.5, -3.0]
    assert list(x["roll"]) == [0.0, 1.0, 0.0, 0.0]          # paid at the last close in the old contract


def test_the_spread_comes_from_the_row_of_the_close(raw):
    """The next contract always costs 5 more; only the 23:00 row, which is not the close here, says 60."""
    days, close = walk(32, start="2018-02-01")
    rows = hourly(days[:31], close, close, [MAR] * 31, [JUN] * 31, hours=range(12, 22))
    rows[-1] = row(days[30], 23, close[30], MAR, fwd=(close[30] + 60, JUN))
    rows += hourly(days[31:], [close[30] + 5 + 2], [close[30] + 5 + 2], [JUN], [SEP], hours=range(12, 22))
    x = da.clean_market(raw(rows), "2018-12-31")
    assert x["contract"].iloc[-1] == JUN and x["roll"].iloc[-2] == 1.0
    assert x["chg"].iloc[-1] == pytest.approx(2.0)


def test_a_spread_that_really_moved_is_believed(raw):
    """The next contract costs 10 more for weeks and 30 more at the last close (a squeeze before expiry): 30 counts."""
    days = pd.bdate_range("2018-01-02", periods=42)
    rows = [row(d, 23, 100 + 0.1 * (i % 2), JUN, fwd=(110 + 0.1 * (i % 2), SEP)) for i, d in enumerate(days[:40])]
    rows += [row(days[40], 23, 100.0, JUN, fwd=(130.0, SEP)), row(days[41], 23, 131.0, SEP, fwd=(135.0, DEC))]
    assert da.clean_market(raw(rows), "2018-12-31")["chg"].iloc[-1] == pytest.approx(1.0)


def test_the_night_of_a_roll_does_not_depend_on_later_days(raw):
    """The last quote is 5 points off the usual spread: a lot for the calm weeks before the roll, normal for the days after."""
    days = pd.bdate_range("2018-02-01", periods=31)
    size = np.array([3.0, 4.0] * 10 + [3.0] + [4.0] * 9)            # typical move 3 until the roll, 4 with the days after it
    close = 1000.0 + np.r_[0.0, np.cumsum(size * np.resize([1, -1], 30))]
    rows = [row(d, 23, p, MAR, fwd=(p + 5, JUN)) for d, p in zip(days[:21], close)]
    rows += [row(days[21], 23, close[21], MAR, fwd=(close[21] + 10, JUN))]
    rows += [row(d, 23, p + 5, JUN, fwd=(p + 10, SEP)) for d, p in zip(days[22:], close[22:])]
    soon, later = (da.clean_market(raw(rows), str(days[k].date())) for k in (22, 30))
    assert soon["roll"].sum() == 1 and list(soon["chg"]) == list(later["chg"][:23])


def test_a_roll_without_a_quote_takes_the_back_adjusted_change(raw):
    """Nobody quoted September at the close before the roll, but the adjusted file knows that it fell by 10 that night."""
    rows = [row(d, 23, p, c) for d, p, c in zip(pd.bdate_range("2018-05-01", periods=4), (100.0, 101, 95, 96), (JUN, JUN, SEP, SEP))]
    x = da.clean_market(raw(rows, adjusted=[90, 91, 81, 82]), "2018-12-31")
    assert list(x["chg"]) == [0, 1, -10, 1] and list(x["roll"]) == [0, 1, 0, 0]


def test_the_jump_out_of_a_placeholder_is_no_profit(raw):
    """The price stands at 104 for six closes, then the first real quote says 180. The move INTO the standstill counts."""
    days = pd.bdate_range("2018-01-02", periods=40)
    p = [100.0 + i % 3 for i in range(30)] + [104.0] * 6 + [180.0, 181, 180, 182]
    chg = da.clean_market(raw([row(d, 23, v, DEC) for d, v in zip(days, p)]), "2018-12-31")["chg"].to_numpy()
    assert chg[30] == 104 - 102 and chg[36] == 0 and list(chg[37:]) == [1, -1, 2]


def test_a_roll_without_any_quote_books_nothing(raw):
    """June was last quoted five weeks before the roll. Better no profit than one made of an old spread."""
    x = da.clean_market(raw([row("2018-02-01", 23, 99.0, MAR, fwd=(103.0, JUN)), row("2018-03-08", 23, 100.0, MAR),
                             row("2018-03-09", 23, 107.0, JUN), row("2018-03-12", 23, 108.0, JUN)]), "2018-12-31")
    assert list(x["chg"]) == [0.0, 1.0, 0.0, 1.0]
    assert list(x["roll"]) == [0.0, 1.0, 0.0, 0.0]          # the trade itself is still paid for


def test_within_a_contract_the_change_is_the_difference_of_prices(raw):
    days, close = walk(100, seed=5)
    k = np.arange(100) // 40
    con = np.array([20120300, 20120600, 20120900, 20121200])
    close = close + 5 * k
    x = da.clean_market(raw(hourly(days, close, close, con[k], con[k + 1])), "2012-12-31")
    stay = np.r_[False, x["contract"].to_numpy()[1:] == x["contract"].to_numpy()[:-1]]
    assert (~stay[1:]).sum() == 2 and np.array_equal(x["chg"][stay], x["price"].diff()[stay])
    # without the two spreads of 5 points the sum of all changes is the way of the price
    assert x["chg"].sum() == pytest.approx(close[-1] - close[0] - 2 * 5)


# ---------------------------------------------------------------------------------------------- carry
@pytest.mark.parametrize("held, neighbour, months", [(20181200, 20190300, 3), (20190300, 20181200, -3),
                                                     (20181200, 20191200, 12), (20190100, 20181100, -2)])
@pytest.mark.parametrize("slope", [2.0, -2.0])
def test_carry_is_a_yearly_yield_with_the_sign_of_a_long_position(raw, held, neighbour, months, slope):
    """Contracts cost `slope` more per quarter: as time passes a long position slides down that curve, 4 x slope a year,
    whether the neighbour comes before or after the held contract and across the turn of the year."""
    x = da.clean_market(raw([row("2018-09-14", 23, 100.0, held, carry=(100.0 + slope * months / 3, neighbour))]), "2018-12-31")
    assert x["carry"].iloc[0] == pytest.approx(-4 * slope)


def test_carry_needs_another_contract(raw):
    rows = [row("2018-09-13", 23, 100.0, DEC, carry=(100.0, DEC)), row("2018-09-14", 23, 100.0, DEC)]
    x = da.clean_market(raw(rows), "2018-12-31")
    assert x["carry"].isna().all()


# ---------------------------------------------------------------------------------------------- the panel
def test_missing_days_and_dropped_dates_lose_no_move(raw):
    """GC has no price on 7 March: its move is booked on the 8th. On the 9th only ES has one (1 market of 3): the date is not
    in the panel, and the move of ES is added to the next date."""
    days = pd.bdate_range("2018-03-05", periods=6)
    table = {ES: [100.0, 101, 103, 106, 110, 108], GC: [50.0, 51, np.nan, 55, np.nan, 57], ZN: [10.0, 11, 12, 13, np.nan, 9]}
    p = da.assemble([da.clean_market(raw(closes(c, days, v), c), "2018-12-31") for c, v in table.items()], da.START)
    assert list(p["dates"]) == list(days[[0, 1, 2, 3, 5]])
    assert p["ok"].T.tolist() == [[1, 1, 1, 1, 1], [1, 1, 0, 1, 1], [1, 1, 1, 1, 1]]
    assert p["price"].T.tolist() == [[100, 101, 103, 106, 108], [50, 51, 51, 55, 57], [10, 11, 12, 13, 9]]
    assert p["chg"].T.tolist() == [[0, 1, 2, 3, 2], [0, 1, 0, 4, 2], [0, 1, 1, 1, -4]]


def test_a_quote_of_a_dropped_date_waits_for_the_next_quote_of_its_own_market():
    """Only the fourth market has a price on 3 January (the date is dropped) and none on the 4th: its move belongs to the 5th."""
    days = pd.bdate_range("2018-01-02", periods=4)

    def table(price, idx):
        return pd.DataFrame({"price": price, "chg": np.r_[0.0, np.diff(price)], "carry": np.nan, "roll": 0.0}, index=idx)
    others = [table(np.array([10.0, 12, 13]), days[[0, 2, 3]]) for _ in range(3)]
    p = da.assemble([*others, table(np.array([1.0, 3, 7]), days[[0, 1, 3]])], "2018-01-01")
    assert list(p["dates"]) == list(days[[0, 2, 3]]) and p["ok"][:, 3].tolist() == [1, 0, 1]
    assert p["chg"][:, 3].tolist() == [0, 0, 6] and p["price"][:, 3].tolist() == [1, 1, 7]


def test_a_market_starts_with_its_first_quote(raw):
    days = pd.bdate_range("2018-03-05", periods=4)
    table = {ES: [100.0, 101, 103, 106], GC: [np.nan, np.nan, 51, 55], ZN: [10.0, 11, 12, 13]}
    p = da.assemble([da.clean_market(raw(closes(c, days, v), c), "2018-12-31") for c, v in table.items()], "2018-03-06")
    assert list(p["dates"]) == list(days[1:]) and np.isnan(p["price"][0, 1])
    assert p["ok"][:, 1].tolist() == [0, 1, 1] and p["chg"][:, 1].tolist() == [0, 0, 4]
    assert p["chg"][0].tolist() == [0, 0, 0]                # nothing was held before the first day of the panel


def test_old_carry_quotes_expire(raw):
    """A carry quote is carried forward for CARRY_MAX_AGE sessions, not for ever."""
    days = pd.bdate_range("2018-03-05", periods=da.CARRY_MAX_AGE + 5)
    rows = [row(d, 23, 100.0, SEP, carry=(99.0, JUN) if i == 1 else NONE) for i, d in enumerate(days)]
    p = da.assemble([da.clean_market(raw(rows), "2018-12-31")], da.START)
    assert np.flatnonzero(np.isfinite(p["carry"][:, 0])).tolist() == list(range(1, da.CARRY_MAX_AGE + 2))
    assert p["carry"][1, 0] == pytest.approx(-4.0)          # September 1 point above June


def test_a_market_that_stops_is_named(raw, monkeypatch):
    """Without the newer data set 3-month SOFR ends in 2016. The panel was built without a word, with two years of it missing."""
    days = pd.bdate_range("2016-10-03", "2017-03-31")
    for c in (ES, GC, BY_SYM["SR3"]):
        raw(closes(c, days, np.arange(len(days)) % 7 + 90.0), c)
    assert da.ended(da.build_panel("2017-01-10", workers=1, contracts=[ES, GC, BY_SYM["SR3"]]), "2017-01-10") == ""
    p = da.build_panel("2017-03-31", workers=1, contracts=[ES, GC, BY_SYM["SR3"]])
    assert da.ended(p, "2017-03-31") == "without prices up to the end: SR3 (2016-12-30)"
    monkeypatch.setenv("CME_NEW_DIR", "no such folder")
    assert "newer data set is missing" in da.ended(p, "2017-03-31")
    # All markets stop: the calendar ends with them, and measured from its own last day nothing was missing.
    p = da.build_panel("2018-12-31", workers=1, contracts=[ES, GC])
    assert p["dates"][-1] == pd.Timestamp("2017-03-31") and da.ended(p, "2018-12-31").startswith("without prices up to the end: ES (2017-03-31), GC (2017-03-31)")


def test_the_holdout_is_locked(raw, monkeypatch):
    days = pd.bdate_range("2018-12-20", "2019-01-10")
    for c in (ES, GC, ZN):
        raw(closes(c, days, np.arange(100.0, 100 + len(days))), c)
    kw = dict(workers=1, contracts=[ES, GC, ZN])
    for value in (None, "0", "yes"):
        if value is not None:
            monkeypatch.setenv("CME_HOLDOUT", value)
        with pytest.raises(PermissionError):
            da.build_panel("2019-01-01", **kw)
    monkeypatch.delenv("CME_HOLDOUT", raising=False)
    for nothing in (None, "", float("nan")):                # not later than DEV_END, and .loc[:None] would show every year there is
        with pytest.raises(ValueError, match="last day"):
            da._guard(nothing)
    p = da.build_panel(da.DEV_END, **kw)                    # the development years are always open
    assert p["dates"][-1] == pd.Timestamp(da.DEV_END) and p["sym"] == ["ES", "GC", "ZN"]
    assert p["hs"].tolist() == [0.4, 0.05, 0.5 * ZN.tick]   # from the table, never below half a tick, half a tick if absent
    assert da.half_spread(BY_SYM["ZT"]) == 1 / 256          # the smallest step was 1/128 for most of the years
    monkeypatch.setenv("CME_HOLDOUT", "1")
    q = da.build_panel("2019-01-10", **kw)
    assert q["dates"][-1] == pd.Timestamp("2019-01-10")
    assert all(np.array_equal(p[k], q[k][:len(p["dates"])], equal_nan=True) for k in da.FIELDS)


# ---------------------------------------------------------------------------------------------- the newer data set
OLD = pd.to_datetime(["2024-03-26", "2024-03-27", da.HOLDOUT_END])
NEW = OLD.append(pd.to_datetime(["2024-04-01", "2024-04-02"]))


@pytest.mark.parametrize("tail", ["", "_micro", "-micro", "_mini", "-mini"])
@pytest.mark.parametrize("newer_held, roll", [(20240600, 0.0), (20240900, 1.0)])
def test_the_newer_file_goes_on_from_its_own_close(raw, tail, newer_held, roll):
    """The newer file stands 10 points higher. Its first day after the main file counts from its own 112, not from 102, and
    if it held another contract we pay for a roll."""
    raw(closes(ES, OLD, [100.0, 101, 102], 20240600))
    raw(closes(ES, NEW, [110.0, 111, 112, 115, 114], newer_held), newer=tail)
    x = da.clean_market(ES, "2024-04-02")
    assert list(x.index) == list(NEW) and list(x["price"]) == [100, 101, 102, 115, 114]
    assert list(x["chg"]) == [0, 1, 1, 3, -1] and list(x["roll"]) == [0, 0, roll, 0, 0]
    # up to the last day of the main file the newer one plays no part
    assert list(da.clean_market(ES, da.HOLDOUT_END)["roll"]) == [0, 0, 0]


def test_a_day_that_the_newer_file_does_not_have_counts_once(raw):
    """The newer file goes from 27 March to 1 April: its first change holds the 10 points of the 28th, which the main file has booked."""
    raw(closes(ES, OLD, [100.0, 101, 111], 20240600))
    raw(closes(ES, NEW.delete(2), [100.0, 101, 112, 113], 20240600), newer="")
    x = da.clean_market(ES, "2024-04-02")
    assert list(x["price"]) == [100, 101, 111, 112, 113] and list(x["chg"]) == [0, 1, 10, 1, 1]


def test_a_roll_of_the_newer_file_in_the_night_of_the_change(raw):
    """Both files hold June on the last common day; the newer one holds September the next day."""
    raw([row(d, 23, p, 20240600, fwd=(p + 10, 20240900)) for d, p in zip(OLD, (100.0, 101, 102))])
    raw([row(d, 23, p, 20240600, fwd=(p + 10, 20240900)) for d, p in zip(OLD, (100.0, 101, 102))]
        + [row(NEW[3], 23, 113.0, 20240900, fwd=(124.0, 20241200))], newer="")
    x = da.clean_market(ES, "2024-04-01")
    assert list(x["chg"]) == [0, 1, 1, 1] and list(x["roll"]) == [0, 0, 1, 0]


@pytest.mark.parametrize("c, first, last", [(BY_SYM["SR3"], "2016-12-28", "2016-12-30"), (VX, "2018-10-26", "2018-10-30")])
def test_a_market_leaves_the_main_file_before_its_bad_years(raw, c, first, last):
    """From 2017-10 to 2019 the main file shows SOFR one day late; from 2018-10-31 on it has no hourly prices of the VIX future that is held."""
    days = pd.bdate_range(first, periods=6)
    n = int((days <= last).sum())
    raw(closes(c, days, [98.0] * 6, 20190300), c)
    assert da.clean_market(c, "2018-12-31").index[-1] == pd.Timestamp(last)              # better no quotes than wrong ones
    raw(closes(c, days, 98 + np.arange(6) / 100, 20190300), c, newer="")
    assert list(da.clean_market(c, "2018-12-31")["chg"].round(6)) == [0] * n + [0.01] * (6 - n)


def test_a_market_without_a_newer_file_ends_with_the_main_one(raw):
    raw(closes(ES, OLD, [100.0, 101, 102], 20240600))
    assert da.newer_file(ES) is None and da.clean_market(ES, "2024-04-02").index[-1] == OLD[-1]


# ---------------------------------------------------------------------------------------------- files and contract terms
def test_a_saved_panel_comes_back_unchanged(tmp_path):
    p = make_panel(n_days=80, per_group=2, groups=3, seed=4)
    da.save_panel(p, tmp_path / "deep" / "p")
    q = da.load_panel(tmp_path / "deep" / "p")
    T, N = p["price"].shape
    assert (tmp_path / "deep" / "p.bin").stat().st_size == 8 * T * N * len(da.FIELDS)
    assert all(np.array_equal(p[k], q[k], equal_nan=True) for k in da.FIELDS)
    assert list(p["dates"]) == list(q["dates"]) and list(p["sym"]) == q["sym"] and list(p["cls"]) == q["cls"]
    assert all(np.array_equal(p[k], q[k]) for k in ("mult", "tick", "fee", "hs"))
    two = da.pick(q, [q["sym"][3], q["sym"][0]])
    assert two["sym"] == [q["sym"][3], q["sym"][0]] and two["mult"][0] == q["mult"][3]
    assert np.array_equal(two["chg"], q["chg"][:, [3, 0]])


def test_the_two_files_of_a_panel_belong_together(tmp_path):
    """A .bin of another build with as many days and markets put other prices behind the names; nobody noticed."""
    from src.cme import engine
    for name, seed in (("a", 4), ("b", 5)):
        da.save_panel(make_panel(n_days=80, per_group=2, groups=3, seed=seed), tmp_path / name)
    text = (tmp_path / "a.txt").read_text()
    readers = [da.load_panel] + ([lambda stem: engine.run("info", panel=stem)] if engine.binary() else [])
    for read in readers:
        (tmp_path / "a.txt").write_text(text)
        read(tmp_path / "a")
    (tmp_path / "a.bin").write_bytes((tmp_path / "b.bin").read_bytes())
    for read in readers:
        with pytest.raises((ValueError, RuntimeError), match="not of the same build"):
            read(tmp_path / "a")
    size = text.splitlines()[1]
    (tmp_path / "a.txt").write_text(text.replace(size, " ".join(size.split()[:3])))           # made before the checksum was written down
    for read in readers:
        read(tmp_path / "a")


# Dollars per tick as published by the exchange, typed in a second time: a wrong multiplier or tick would change every cost.
TICK_VALUE = {4.2: "RB HO", 5: "NQ YM RTY 6A 6C 6N 6M 6L PL", 6: "ZL", 6.25: "6B 6E 6J 6S", 7.8125: "ZT ZF",
              10: "EMD GC CL NG ZM ZR HE LE", 12.5: "ES SR3 HG ZC ZW KE ZS ZO GF", 15.625: "ZN TN", 20: "DC", 20.835: "ZQ",
              25: "SI BTC ETH", 31.25: "ZB UB", 50: "PA"}


def test_contract_terms():
    want = {s: v for v, syms in TICK_VALUE.items() for s in syms.split()}
    assert set(want) == {c.sym for c in UNIVERSE} == set(BY_SYM) and len(UNIVERSE) == len(want)
    for c in UNIVERSE:
        assert c.mult * c.tick == pytest.approx(want[c.sym]), c.sym
        assert 1.0 <= c.fee <= 15.0 and c.cls in CLASSES and c.yahoo in ("", f"{c.sym}=F"), c.sym
    assert len({c.pst for c in UNIVERSE}) == len(UNIVERSE)


def test_a_named_folder_that_is_missing_switches_the_newer_data_off(tmp_path, monkeypatch):
    (tmp_path / "pst-csv-data" / "data" / "multiple_prices_csv").mkdir(parents=True)
    monkeypatch.setattr(da, "CME_DATA", tmp_path)
    monkeypatch.delenv("CME_NEW_DIR", raising=False)
    assert da.newer_dir() == tmp_path / "pst-csv-data" / "data"
    monkeypatch.setenv("CME_NEW_DIR", str(tmp_path / "none"))
    assert da.newer_dir() is None
    monkeypatch.setenv("CME_NEW_DIR", str(tmp_path / "pst-csv-data"))
    assert da.newer_dir() == tmp_path / "pst-csv-data" / "data"
