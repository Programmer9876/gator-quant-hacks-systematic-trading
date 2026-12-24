"""
test_engine_calendar.py -- adversarial CALENDAR / TIME tests for src/lib (calendar.py, prices.py, engine.py).

Round-1 + round-2 independent testers (round-2 section at the bottom). Pure synthetic data: no project data files are read (every PriceStore
gets injected `daily=` and `minute=` so lazy disk loading never kicks in).

What's covered:
  - NYSE holidays (2019-07-04, Good Friday 2024-03-29, Juneteenth, Carter day of mourning 2025-01-09)
  - early closes (2023-11-24, 2024-12-24, 2019-07-03 at 13:00 ET)
  - DST transitions (2024-03-10, 2024-11-03): 09:30 ET == 13:30 UTC in summer, 14:30 UTC in winter
  - "20th of month t+1, next trading day if weekend/holiday" roll rule
  - shift_trading_days with negative n (incl. across holidays and from a non-session date)
  - entry_price: 17:00 ET info_ts, pre-market info_ts, intraday info_ts, early-close afternoon,
    minute data stored in UTC across DST, daily_open fallback when minute data is missing
  - engine: d0/d1 on holidays, hold_days across holidays, holdout boundary at 2024-12-31 17:00 ET

Run:  python -m pytest tests/test_engine_calendar.py -q
"""
import numpy as np
import pandas as pd
import pytest

from src.config import TZ
from src.lib import calendar as cal
from src.lib.costs import CostModel
from src.lib.engine import LegSpec, Trade, run_trades
from src.lib.prices import PriceStore

UTC = "UTC"


# ====================================================================== synthetic fixtures

def make_daily(syms, start="2018-01-01", end="2026-01-31"):
    """
    Long-format daily OHLCV on every NYSE session in [start, end].
    open = 50 + i*0.01 (so the daily open is easily distinguishable from the 1m bars, which sit near 100).
    """
    days = cal.trading_days(start, end)
    rows = []
    for k, sym in enumerate(syms):
        n = len(days)
        i = np.arange(n)
        close = 50.0 + i * 0.01 + 0.005 + k
        df = pd.DataFrame({
            "date": days,
            "ticker": sym,
            "open": 50.0 + i * 0.01 + k,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "adj_close": close,
            "volume": 1_000_000.0,
            "dollar_volume": 5e7,
        })
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def minute_bars_for_session(d, n_minutes=None, tz_out=TZ, start_offset_min=0):
    """
    RTH 1-minute bars for session d built from the REAL session open/close (so early closes and
    DST are honored). Bar open price encodes the minute: open = 100 + minutes_since_0930/100.
    tz_out: tz to store `ts` in (TZ or "UTC") -- prices.py must handle both.
    """
    open_t, close_t = cal.session_open_close(d)
    ts = pd.date_range(open_t, close_t - pd.Timedelta(minutes=1), freq="1min")
    ts = ts[start_offset_min:]
    if n_minutes is not None:
        ts = ts[:n_minutes]
    mins = (ts - open_t).total_seconds() / 60.0
    opens = 100.0 + np.asarray(mins) / 100.0
    return pd.DataFrame({
        "ts": ts.tz_convert(tz_out),
        "open": opens, "high": opens + 0.01, "low": opens - 0.01, "close": opens,
        "volume": 100.0, "rth": True,
    })


def make_minute(sessions, tz_out=TZ, **kw):
    return pd.concat([minute_bars_for_session(d, tz_out=tz_out, **kw) for d in sessions], ignore_index=True)


def et(s):
    return pd.Timestamp(s, tz=TZ)


@pytest.fixture(scope="module")
def daily():
    return make_daily(["AAA", "BBB"])


# ====================================================================== calendar.py: holidays

@pytest.mark.parametrize("d", [
    "2019-07-04",   # Independence Day (Thursday)
    "2024-03-29",   # Good Friday
    "2022-06-20",   # Juneteenth observed (first year)
    "2024-06-19",   # Juneteenth
    "2025-01-09",   # National Day of Mourning, President Carter (special closure)
    "2018-12-05",   # National Day of Mourning, President G.H.W. Bush
    "2024-11-28",   # Thanksgiving
    "2024-12-25",   # Christmas
    "2023-01-02",   # New Year's observed (Jan 1 = Sunday)
])
def test_holidays_are_not_sessions(d):
    assert cal.is_trading_day(d) is False
    assert pd.Timestamp(d) not in cal.trading_days(pd.Timestamp(d) - pd.Timedelta(days=5),
                                                   pd.Timestamp(d) + pd.Timedelta(days=5))
    with pytest.raises(ValueError):
        cal.session_open_close(d)


def test_good_friday_rolls():
    assert cal.next_trading_day("2024-03-28") == pd.Timestamp("2024-04-01")
    assert cal.prev_trading_day("2024-04-01") == pd.Timestamp("2024-03-28")
    assert cal.next_trading_day("2024-03-29", include_self=True) == pd.Timestamp("2024-04-01")
    assert cal.prev_trading_day("2024-03-29", include_self=True) == pd.Timestamp("2024-03-28")


def test_july4_2019_rolls():
    assert cal.next_trading_day("2019-07-03") == pd.Timestamp("2019-07-05")
    assert cal.next_trading_day("2019-07-04", include_self=True) == pd.Timestamp("2019-07-05")
    assert cal.prev_trading_day("2019-07-05") == pd.Timestamp("2019-07-03")


def test_trading_days_returns_naive_sorted_dates():
    days = cal.trading_days("2024-03-25", "2024-04-05")
    assert days.tz is None
    assert all(d == d.normalize() for d in days)
    assert list(days) == sorted(days)
    assert len(days) == 9   # 10 weekdays minus Good Friday


def test_trading_days_accepts_intraday_timestamps():
    # A time-of-day on the start should not drop that session (inputs are normalized).
    days = cal.trading_days(pd.Timestamp("2024-04-01 15:00"), pd.Timestamp("2024-04-02 09:00"))
    assert list(days) == [pd.Timestamp("2024-04-01"), pd.Timestamp("2024-04-02")]


# ====================================================================== calendar.py: early closes

@pytest.mark.parametrize("d", ["2023-11-24", "2024-12-24", "2019-07-03", "2024-07-03", "2024-11-29"])
def test_early_close_at_13_et(d):
    o, c = cal.session_open_close(d)
    assert str(o.tz) == TZ and str(c.tz) == TZ
    assert (o.hour, o.minute) == (9, 30)
    assert (c.hour, c.minute) == (13, 0)
    assert o.date() == pd.Timestamp(d).date() and c.date() == pd.Timestamp(d).date()


def test_normal_day_close_16():
    o, c = cal.session_open_close("2023-11-22")
    assert (c.hour, c.minute) == (16, 0)


# ====================================================================== OWNER DECISION #2: hard-coded EARLY_CLOSES
# notes/ENGINE_SPEC.md "OWNER DECISIONS" #2: EARLY_CLOSES is hard-coded (not computed from
# pandas_market_calendars at runtime) for 2015-01-01..2026-12-31, and this test cross-checks every
# entry against pandas_market_calendars so the two can never silently drift apart.
def test_early_closes_hardcoded_table_matches_pandas_market_calendars_exactly():
    import pandas_market_calendars as mcal

    start, end = cal.EARLY_CLOSES_RANGE
    sched = mcal.get_calendar("NYSE").schedule(start_date=start, end_date=end)
    close_et = sched["market_close"].dt.tz_convert(TZ)
    lib_early = {d.strftime("%Y-%m-%d"): c.strftime("%H:%M")
                 for d, c in zip(sched.index, close_et) if (c.hour, c.minute) != (16, 0)}
    assert cal.EARLY_CLOSES == lib_early, (
        f"EARLY_CLOSES has drifted from pandas_market_calendars: "
        f"only in EARLY_CLOSES={set(cal.EARLY_CLOSES) - set(lib_early)}, "
        f"only in mcal={set(lib_early) - set(cal.EARLY_CLOSES)}"
    )


def test_early_closes_range_covers_2015_through_2026():
    assert cal.EARLY_CLOSES_RANGE == (pd.Timestamp("2015-01-01"), pd.Timestamp("2026-12-31"))
    years = {k[:4] for k in cal.EARLY_CLOSES}
    assert years == {str(y) for y in range(2015, 2027)}


def test_session_open_close_uses_hardcoded_table_not_just_mcal(monkeypatch):
    """If pandas_market_calendars disagreed with our own table, session_open_close must still use
    OUR hard-coded close time (that's the point of hard-coding it) for any date in EARLY_CLOSES_RANGE."""
    assert "2024-11-29" in cal.EARLY_CLOSES  # sanity: this date really is in the hard-coded table
    monkeypatch.setitem(cal.EARLY_CLOSES, "2024-11-29", "14:00")  # pretend our table says 14:00
    _, c = cal.session_open_close("2024-11-29")
    assert (c.hour, c.minute) == (14, 0)


# ====================================================================== calendar.py: DST

@pytest.mark.parametrize("d, utc_open, utc_close", [
    ("2024-03-08", (14, 30), (21, 0)),   # Friday before spring-forward (EST)
    ("2024-03-11", (13, 30), (20, 0)),   # Monday after spring-forward (EDT)
    ("2024-11-01", (13, 30), (20, 0)),   # Friday before fall-back (EDT)
    ("2024-11-04", (14, 30), (21, 0)),   # Monday after fall-back (EST)
    ("2024-07-15", (13, 30), (20, 0)),   # mid-summer
    ("2024-01-16", (14, 30), (21, 0)),   # mid-winter
])
def test_session_open_dst_utc(d, utc_open, utc_close):
    o, c = cal.session_open_close(d)
    assert (o.hour, o.minute) == (9, 30)
    assert (c.hour, c.minute) == (16, 0)
    ou, cu = o.tz_convert(UTC), c.tz_convert(UTC)
    assert (ou.hour, ou.minute) == utc_open
    assert (cu.hour, cu.minute) == utc_close


def test_dst_sundays_not_sessions():
    assert not cal.is_trading_day("2024-03-10")
    assert not cal.is_trading_day("2024-11-03")
    assert cal.next_trading_day("2024-03-10") == pd.Timestamp("2024-03-11")
    assert cal.next_trading_day("2024-11-03") == pd.Timestamp("2024-11-04")


# ====================================================================== roll rule: 20th of month t+1

@pytest.mark.parametrize("twentieth, expected", [
    ("2024-01-20", "2024-01-22"),   # Saturday -> Monday
    ("2024-04-20", "2024-04-22"),   # Saturday -> Monday
    ("2024-10-20", "2024-10-21"),   # Sunday -> Monday
    ("2023-02-20", "2023-02-21"),   # Presidents' Day (Monday holiday) -> Tuesday
    ("2022-06-20", "2022-06-21"),   # Juneteenth observed (Monday) -> Tuesday
    ("2024-03-20", "2024-03-20"),   # Wednesday session -> itself
    ("2019-01-20", "2019-01-22"),   # Sunday, then MLK Monday 2019-01-21 -> Tuesday
])
def test_twentieth_roll_rule(twentieth, expected):
    assert cal.next_trading_day(twentieth, include_self=True) == pd.Timestamp(expected)
    # shift by 0 must give the same answer (spec: non-session rolled forward first)
    assert cal.shift_trading_days(twentieth, 0) == pd.Timestamp(expected)


# ====================================================================== shift_trading_days

def test_shift_negative_across_good_friday():
    # Monday 2024-04-01, back 1 -> Thursday 2024-03-28 (Good Friday + weekend skipped)
    assert cal.shift_trading_days("2024-04-01", -1) == pd.Timestamp("2024-03-28")
    assert cal.shift_trading_days("2024-04-01", -2) == pd.Timestamp("2024-03-27")


def test_shift_negative_from_non_session_rolls_forward_first():
    # Saturday 2024-03-30 -> rolled forward to Mon 2024-04-01, then -1 -> Thu 2024-03-28
    assert cal.shift_trading_days("2024-03-30", -1) == pd.Timestamp("2024-03-28")
    # Good Friday itself -> rolled to Mon 04-01, then -1 -> 03-28
    assert cal.shift_trading_days("2024-03-29", -1) == pd.Timestamp("2024-03-28")
    # July 4 2019 -> rolled to 07-05, -1 -> 07-03
    assert cal.shift_trading_days("2019-07-04", -1) == pd.Timestamp("2019-07-03")


def test_shift_round_trip_and_large_n():
    d = pd.Timestamp("2024-06-03")
    for n in (1, 5, 21, 63, 252):
        fwd = cal.shift_trading_days(d, n)
        assert cal.shift_trading_days(fwd, -n) == d
        # exactly n sessions strictly after d up to fwd
        assert len(cal.trading_days(d, fwd)) == n + 1


def test_shift_negative_large_matches_trading_days():
    d = pd.Timestamp("2020-01-02")
    back = cal.shift_trading_days(d, -252)
    assert len(cal.trading_days(back, d)) == 253


def test_shift_accepts_tz_aware_input():
    # Engine helpers may pass ET timestamps; should behave like the ET wall-clock date.
    ts = pd.Timestamp("2024-03-29 17:00", tz=TZ)  # Good Friday evening
    assert cal.shift_trading_days(ts.tz_localize(None), 0) == pd.Timestamp("2024-04-01")


# ====================================================================== entry_price: 17:00 ET info_ts

def test_entry_17et_rolls_to_next_session_0930_1m(daily):
    minute = {"AAA": make_minute(["2024-03-28", "2024-04-01"])}
    ps = PriceStore(daily=daily, minute=minute)
    # Thursday before Good Friday, 17:00 ET -> next session is Monday 04-01
    px, fill_ts, src = ps.entry_price("AAA", et("2024-03-28 17:00"))
    assert src == "1m"
    assert fill_ts == et("2024-04-01 09:30")
    assert str(fill_ts.tz) == TZ
    assert px == pytest.approx(100.0)   # the 09:30 bar's open


def test_entry_17et_on_friday_before_july4_weekend(daily):
    # 2019-07-03 is an early close (13:00); 17:00 that day -> 07-05 (07-04 holiday)
    minute = {"AAA": make_minute(["2019-07-03", "2019-07-05"])}
    ps = PriceStore(daily=daily, minute=minute)
    px, fill_ts, src = ps.entry_price("AAA", et("2019-07-03 17:00"))
    assert (src, fill_ts) == ("1m", et("2019-07-05 09:30"))


def test_entry_info_on_holiday_and_weekend(daily):
    minute = {"AAA": make_minute(["2024-04-01"])}
    ps = PriceStore(daily=daily, minute=minute)
    for ts in ["2024-03-29 10:00", "2024-03-29 17:00", "2024-03-30 12:00", "2024-03-31 23:59"]:
        px, fill_ts, src = ps.entry_price("AAA", et(ts))
        assert (src, fill_ts, px) == ("1m", et("2024-04-01 09:30"), pytest.approx(100.0)), ts


def test_entry_exactly_at_close_rolls(daily):
    minute = {"AAA": make_minute(["2024-04-01", "2024-04-02"])}
    ps = PriceStore(daily=daily, minute=minute)
    _, fill_ts, src = ps.entry_price("AAA", et("2024-04-01 16:00"))
    assert (src, fill_ts) == ("1m", et("2024-04-02 09:30"))


def test_entry_after_early_close_rolls(daily):
    # 2023-11-24 closes 13:00; 14:00 ET is after the close -> next session 11-27 09:30
    minute = {"AAA": make_minute(["2023-11-24", "2023-11-27"])}
    ps = PriceStore(daily=daily, minute=minute)
    _, fill_ts, src = ps.entry_price("AAA", et("2023-11-24 14:00"))
    assert (src, fill_ts) == ("1m", et("2023-11-27 09:30"))
    _, fill_ts, src = ps.entry_price("AAA", et("2024-12-24 13:00"))  # exactly at early close, no 12-24 bars
    assert fill_ts.date() == pd.Timestamp("2024-12-26").date()


# ====================================================================== entry_price: intraday info_ts

def test_entry_intraday_fills_next_bar_open_ge_ts(daily):
    minute = {"AAA": make_minute(["2024-04-02"])}
    ps = PriceStore(daily=daily, minute=minute)
    # exactly on a bar open -> that bar
    px, fill_ts, src = ps.entry_price("AAA", et("2024-04-02 10:15"))
    assert (src, fill_ts) == ("1m", et("2024-04-02 10:15"))
    assert px == pytest.approx(100.0 + 45 / 100)
    # 10:15:01 -> next bar 10:16
    px, fill_ts, src = ps.entry_price("AAA", et("2024-04-02 10:15:01"))
    assert (src, fill_ts) == ("1m", et("2024-04-02 10:16"))
    assert px == pytest.approx(100.0 + 46 / 100)


def test_entry_intraday_ts_given_in_utc(daily):
    # info_ts handed in as UTC: 2024-07-15 14:00 UTC == 10:00 EDT
    minute = {"AAA": make_minute(["2024-07-15"])}
    ps = PriceStore(daily=daily, minute=minute)
    px, fill_ts, src = ps.entry_price("AAA", pd.Timestamp("2024-07-15 14:00", tz=UTC))
    assert (src, fill_ts) == ("1m", et("2024-07-15 10:00"))
    assert px == pytest.approx(100.30)


def test_entry_fill_never_before_info_ts_late_in_session(daily):
    # 15:59:30 ET: no bar left today with open >= ts. Must NOT fill at today's daily open (09:30, before
    # the info was public); the fill must be at/after info_ts (next session's open).
    minute = {"AAA": make_minute(["2024-04-02", "2024-04-03"])}
    ps = PriceStore(daily=daily, minute=minute)
    info = et("2024-04-02 15:59:30")
    px, fill_ts, src = ps.entry_price("AAA", info)
    assert fill_ts >= info, f"look-ahead: fill_ts {fill_ts} is before info_ts {info} (source={src}, px={px})"
    assert fill_ts == et("2024-04-03 09:30")


def test_entry_fill_never_before_info_ts_end_of_early_close(daily):
    # 2023-11-24 12:59:30 ET (early close 13:00): no bar >= ts today -> next session, never 11-24 09:30.
    minute = {"AAA": make_minute(["2023-11-24", "2023-11-27"])}
    ps = PriceStore(daily=daily, minute=minute)
    info = et("2023-11-24 12:59:30")
    px, fill_ts, src = ps.entry_price("AAA", info)
    assert fill_ts >= info, f"look-ahead: fill_ts {fill_ts} is before info_ts {info} (source={src})"


def test_entry_fill_never_before_info_ts_when_no_minute_data(daily):
    # Intraday info_ts but NO minute data for the symbol: spec says fall back to daily open "on/after ts
    # date". Today's open (09:30) is BEFORE 11:00 -> that would be look-ahead; the only causal daily open
    # is the NEXT session's.
    ps = PriceStore(daily=daily, minute={})
    info = et("2024-04-02 11:00")
    px, fill_ts, src = ps.entry_price("AAA", info)
    assert src == "daily_open"
    assert fill_ts >= info, f"look-ahead: daily_open fill_ts {fill_ts} is before info_ts {info}"


def test_entry_fill_never_before_info_ts_intraday_halt_gap(daily):
    # Bars missing 10:00-10:59 (e.g. trading halt). ts 10:05 -> first bar 11:00 (55 min gap > 30) ->
    # spec fallback is a daily open, but it must not be TODAY's 09:30 open (before the info).
    full = minute_bars_for_session("2024-04-02")
    keep = ~((full["ts"] >= et("2024-04-02 10:00")) & (full["ts"] < et("2024-04-02 11:00")))
    ps = PriceStore(daily=daily, minute={"AAA": full.loc[keep]})
    info = et("2024-04-02 10:05")
    px, fill_ts, src = ps.entry_price("AAA", info)
    assert fill_ts >= info, f"look-ahead: fill_ts {fill_ts} is before info_ts {info} (source={src})"


# ====================================================================== entry_price: pre-market

def test_entry_premarket_0800_fills_today_0930_bar(daily):
    # Pre-market ts is outside RTH -> roll to the session's 09:30 and fill on the 1m bar.
    minute = {"AAA": make_minute(["2024-04-02"])}
    ps = PriceStore(daily=daily, minute=minute)
    px, fill_ts, src = ps.entry_price("AAA", et("2024-04-02 08:00"))
    assert fill_ts == et("2024-04-02 09:30")
    assert src == "1m", f"pre-market ts should roll to 09:30 and use the 1m bar, got source={src} px={px}"
    assert px == pytest.approx(100.0)


def test_entry_premarket_0915_fills_today_0930_bar(daily):
    minute = {"AAA": make_minute(["2024-04-02"])}
    ps = PriceStore(daily=daily, minute=minute)
    px, fill_ts, src = ps.entry_price("AAA", et("2024-04-02 09:15"))
    assert (src, fill_ts) == ("1m", et("2024-04-02 09:30"))


def test_entry_midnight_et_on_session(daily):
    # 00:00 ET on a session date (a common "date only" info_ts) -> that session's 09:30 bar
    minute = {"AAA": make_minute(["2024-04-02"])}
    ps = PriceStore(daily=daily, minute=minute)
    px, fill_ts, src = ps.entry_price("AAA", et("2024-04-02 00:00"))
    assert fill_ts == et("2024-04-02 09:30")
    assert src == "1m", f"midnight ts should use the 09:30 1m bar, got source={src}"


# ====================================================================== entry_price: DST + UTC-stored bars

# FIXED (round 4): prices._minute_rth now replaces the ts column with assign() (ET-aware) instead of
# `raw.loc[:, "ts"] = ts`, which under pandas 3 cast back into the column's existing dtype, so
# UTC-stored bars kept a UTC index and fill_ts came back in UTC instead of ET.
@pytest.mark.parametrize("prev_day, session, utc_hour", [
    ("2024-03-08", "2024-03-11", 13),   # spring forward over the weekend: 09:30 EDT = 13:30 UTC
    ("2024-11-01", "2024-11-04", 14),   # fall back over the weekend:     09:30 EST = 14:30 UTC
])
def test_entry_dst_with_utc_minute_bars(daily, prev_day, session, utc_hour):
    minute = {"AAA": make_minute([prev_day, session], tz_out=UTC)}
    # sanity on the fixture itself
    first = minute["AAA"]["ts"][minute["AAA"]["ts"].dt.date == pd.Timestamp(session).date()].iloc[0]
    assert (first.hour, first.minute) == (utc_hour, 30)
    ps = PriceStore(daily=daily, minute=minute)
    px, fill_ts, src = ps.entry_price("AAA", et(f"{prev_day} 17:00"))
    assert src == "1m"
    assert fill_ts == et(f"{session} 09:30")
    assert fill_ts.tz_convert(UTC).hour == utc_hour
    assert str(fill_ts.tz) == TZ, f"fill_ts should be ET, got tz={fill_ts.tz}"
    assert px == pytest.approx(100.0)


# FIXED (round 4): same assign() fix -- naive minute timestamps are read as ET wall time instead of
# crashing with TypeError (tz-aware values written into a naive column under pandas 3).
def test_entry_dst_naive_et_minute_bars(daily):
    # Naive ts in minute data is interpreted as ET wall time.
    m = make_minute(["2024-03-11"])
    m = m.assign(ts=m["ts"].dt.tz_localize(None))
    ps = PriceStore(daily=daily, minute={"AAA": m})
    px, fill_ts, src = ps.entry_price("AAA", et("2024-03-08 17:00"))
    assert (src, fill_ts) == ("1m", et("2024-03-11 09:30"))


def test_entry_intraday_on_dst_monday_utc_bars(daily):
    # 10:00 EDT on 2024-03-11 == 14:00 UTC; with UTC-stored bars must hit the 10:00 ET bar (minute 30).
    ps = PriceStore(daily=daily, minute={"AAA": make_minute(["2024-03-11"], tz_out=UTC)})
    px, fill_ts, src = ps.entry_price("AAA", et("2024-03-11 10:00"))
    assert (src, fill_ts) == ("1m", et("2024-03-11 10:00"))
    assert px == pytest.approx(100.30)


# ====================================================================== entry_price: daily_open fallback

def test_daily_open_fallback_when_symbol_has_no_minute_data(daily):
    ps = PriceStore(daily=daily, minute={"BBB": make_minute(["2024-04-01"])})   # nothing for AAA
    px, fill_ts, src = ps.entry_price("AAA", et("2024-03-28 17:00"))
    assert src == "daily_open"
    assert fill_ts == et("2024-04-01 09:30")
    d = daily.loc[(daily["ticker"] == "AAA") & (daily["date"] == pd.Timestamp("2024-04-01"))]
    assert px == pytest.approx(float(d["open"].iloc[0]))


def test_daily_open_fallback_when_minute_data_missing_that_session(daily):
    # minute data exists only for an earlier session -> nothing >= target -> daily open of the target session
    ps = PriceStore(daily=daily, minute={"AAA": make_minute(["2024-03-27"])})
    px, fill_ts, src = ps.entry_price("AAA", et("2024-03-28 17:00"))
    assert (src, fill_ts) == ("daily_open", et("2024-04-01 09:30"))


def test_daily_open_fallback_when_gap_over_30min(daily):
    # 09:30 bars missing, first bar 10:01 (31 min late) -> fallback; 10:00 (30 min) -> still 1m.
    late = minute_bars_for_session("2024-04-02", start_offset_min=31)
    ps = PriceStore(daily=daily, minute={"AAA": late})
    px, fill_ts, src = ps.entry_price("AAA", et("2024-04-01 17:00"))
    assert (src, fill_ts) == ("daily_open", et("2024-04-02 09:30"))
    ok = minute_bars_for_session("2024-04-02", start_offset_min=30)
    ps2 = PriceStore(daily=daily, minute={"AAA": ok})
    px, fill_ts, src = ps2.entry_price("AAA", et("2024-04-01 17:00"))
    assert (src, fill_ts) == ("1m", et("2024-04-02 10:00"))


def test_daily_open_fallback_pre_2018_dates(daily):
    # Pre-Databento era: no minute bars at all; 2019 data only exists in the fixture -> fallback on 2018 date
    ps = PriceStore(daily=daily, minute={"AAA": make_minute(["2019-07-05"])})
    px, fill_ts, src = ps.entry_price("AAA", et("2018-03-29 17:00"))   # Good Friday 2018 = 03-30
    assert (src, fill_ts) == ("daily_open", et("2018-04-02 09:30"))


def test_daily_open_fallback_dst_fill_ts(daily):
    ps = PriceStore(daily=daily, minute={})
    _, fill_ts, src = ps.entry_price("AAA", et("2024-11-01 17:00"))
    assert (src, fill_ts) == ("daily_open", et("2024-11-04 09:30"))
    assert fill_ts.tz_convert(UTC).hour == 14


def test_daily_open_fallback_rolls_over_daily_gap(daily):
    # daily bar missing for 2024-04-01 (data gap) -> next available (04-02), fill_ts must match that date
    d = daily.loc[~((daily["ticker"] == "AAA") & (daily["date"] == pd.Timestamp("2024-04-01")))]
    ps = PriceStore(daily=d, minute={})
    px, fill_ts, src = ps.entry_price("AAA", et("2024-03-28 17:00"))
    assert (src, fill_ts) == ("daily_open", et("2024-04-02 09:30"))


# ====================================================================== engine: calendar behaviour

def _engine_trade(info_ts, exit_rule, month="2024-02"):
    return Trade(sleeve="A", signal_month=month, info_ts=info_ts, exit_rule=exit_rule, weight=1.0)


def test_engine_d0_d1_holiday_rolls(daily):
    # info on Good Friday evening -> d0 = 04-01; close_on a Saturday -> rolled to Monday 04-08
    ps = PriceStore(daily=daily, minute={})
    legs = LegSpec(long_basket=["AAA"], hedge=["BBB"], hedge_mode="dollar")
    res = run_trades([_engine_trade(et("2024-03-29 17:00"), ("close_on", pd.Timestamp("2024-04-06")))],
                     legs, ps, CostModel.zero())
    r = res.trades.iloc[0]
    assert r["skipped_reason"] == ""
    assert r["d0"] == pd.Timestamp("2024-04-01")
    assert r["d1"] == pd.Timestamp("2024-04-08")
    assert r["entry_ts"] == et("2024-04-01 09:30")
    assert list(res.daily.index) == list(cal.trading_days("2024-04-01", "2024-04-08"))


def test_engine_hold_days_across_holiday(daily):
    # d0 = 2024-03-28 (info pre-open that day, daily fallback), hold 1 session -> 04-01 (skip Good Friday)
    ps = PriceStore(daily=daily, minute={})
    legs = LegSpec(long_basket=["AAA"], hedge=[], hedge_mode="none")
    res = run_trades([_engine_trade(et("2024-03-27 17:00"), ("hold_days", 1))], legs, ps, CostModel.zero())
    r = res.trades.iloc[0]
    assert r["d0"] == pd.Timestamp("2024-03-28")
    assert r["d1"] == pd.Timestamp("2024-04-01")
    assert pd.Timestamp("2024-03-29") not in res.daily.index


def test_engine_close_on_holiday_equal_to_next_session_entry_is_skipped(daily):
    # info 03-28 17:00 -> d0 = 04-01; close_on Good Friday -> rolls to 04-01 == d0 -> exit_before_entry
    ps = PriceStore(daily=daily, minute={})
    legs = LegSpec(long_basket=["AAA"], hedge=[], hedge_mode="none")
    res = run_trades([_engine_trade(et("2024-03-28 17:00"), ("close_on", pd.Timestamp("2024-03-29")))],
                     legs, ps, CostModel.zero())
    assert res.trades.iloc[0]["skipped_reason"] == "exit_before_entry"


def test_engine_twentieth_rule_sleeve_a_style(daily):
    # 20th of Jan 2024 = Saturday -> info rolled to Mon 01-22 17:00 -> d0 = Tue 01-23 09:30
    info_day = cal.next_trading_day("2024-01-20", include_self=True)
    info = pd.Timestamp(info_day.strftime("%Y-%m-%d") + " 17:00", tz=TZ)
    ps = PriceStore(daily=daily, minute={"AAA": make_minute(["2024-01-23"])})
    legs = LegSpec(long_basket=["AAA"], hedge=[], hedge_mode="none")
    res = run_trades([_engine_trade(info, ("hold_days", 3), month="2023-12")], legs, ps, CostModel.zero())
    r = res.trades.iloc[0]
    assert r["d0"] == pd.Timestamp("2024-01-23")
    assert r["entry_ts"] == et("2024-01-23 09:30")
    assert r["fill_source"] == "1m"
    assert r["d1"] == pd.Timestamp("2024-01-26")


def test_engine_entry_ts_and_d0_are_et_dates_with_utc_bars(daily):
    # UTC-stored minute bars must not shift d0 or make entry_ts non-ET
    ps = PriceStore(daily=daily, minute={"AAA": make_minute(["2024-11-04"], tz_out=UTC)})
    legs = LegSpec(long_basket=["AAA"], hedge=[], hedge_mode="none")
    res = run_trades([_engine_trade(et("2024-11-01 17:00"), ("hold_days", 2))], legs, ps, CostModel.zero())
    r = res.trades.iloc[0]
    assert r["d0"] == pd.Timestamp("2024-11-04")
    assert r["entry_ts"] == et("2024-11-04 09:30")
    assert r["d1"] == pd.Timestamp("2024-11-06")


# ====================================================================== holdout boundary (calendar side)

def test_holdout_boundary_dec31_17et_is_holdout(daily, monkeypatch):
    # info 2024-12-31 17:00 ET -> entry 2025-01-02 (Jan 1 holiday) -> pure holdout entry, no row at
    # all in a dev result. info 2024-12-30 17:00 -> entry 2024-12-31, hold_days=3 -> exit spills
    # into Jan 2025: UPDATED (OWNER DECISIONS item 6, supersedes the old "allowed to complete"
    # expectation this test used to assert) -- a dev run now drops it instead of completing it on
    # 2025 prices, counted with skipped_reason="straddles_holdout" and no P&L.
    monkeypatch.setenv("RUN_HOLDOUT", "0")
    ps = PriceStore(daily=daily, minute={})
    legs = LegSpec(long_basket=["AAA"], hedge=[], hedge_mode="none")
    t_hold = _engine_trade(et("2024-12-31 17:00"), ("hold_days", 2), month="2024-11")
    t_dev = _engine_trade(et("2024-12-30 17:00"), ("hold_days", 3), month="2024-11")   # d0 = 12-31, exit spills to 2025
    res = run_trades([t_hold, t_dev], legs, ps, CostModel.zero(), sample="dev")
    ok = res.trades.loc[res.trades["skipped_reason"] == ""]
    assert len(ok) == 0
    straddle = res.trades.loc[res.trades["skipped_reason"] == "straddles_holdout"]
    assert list(straddle["d0"]) == [pd.Timestamp("2024-12-31")]
    assert straddle["d1"].iloc[0] == pd.Timestamp("2025-01-06")   # 01-02, 01-03, 01-06 (01-01 holiday)
    assert pd.isna(straddle["gross_ret"].iloc[0])
    assert (res.trades["d0"] > pd.Timestamp("2024-12-31")).sum() == 0
    with pytest.raises(PermissionError):
        run_trades([t_hold], legs, ps, CostModel.zero(), sample="holdout")
    with pytest.raises(PermissionError):
        run_trades([t_hold], legs, ps, CostModel.zero(), sample="all")


def test_holdout_utc_info_ts_new_years_eve(daily, monkeypatch):
    # 2025-01-01 03:00 UTC == 2024-12-31 22:00 ET -> still rolls to 2025-01-02 -> excluded from dev
    monkeypatch.setenv("RUN_HOLDOUT", "0")
    ps = PriceStore(daily=daily, minute={})
    legs = LegSpec(long_basket=["AAA"], hedge=[], hedge_mode="none")
    t = _engine_trade(pd.Timestamp("2025-01-01 03:00", tz=UTC), ("hold_days", 1), month="2024-11")
    res = run_trades([t], legs, ps, CostModel.zero(), sample="dev")
    assert (res.trades["d0"] > pd.Timestamp("2024-12-31")).sum() == 0
    assert res.daily.empty or res.daily.index.max() <= pd.Timestamp("2024-12-31")


# ######################################################################################
# ROUND 2 (independent adversarial tester, lens: calendar / time)
#
# New angles not covered by round 1:
#   - bars flagged rth=True AFTER an early close (src/step0g_databento.add_rth_flag flags by the
#     clock [09:30,16:00) and ignores early closes; the real MGM parquet has rth=True bars up to
#     15:34 ET on 2023-11-24) -- a fill must never land at/after the session's real close
#   - extended-hours bars (rth=False) must be ignored for 17:00 / pre-market info_ts
#   - UTC-given info_ts whose ET wall-clock is on the other side of the close depending on DST
#   - DST-Sunday info_ts at non-existent / ambiguous wall times
#   - 30-minute gap tolerance measured from an INTRADAY info_ts (not just from 09:30)
#   - daily_open fallback at exactly 09:30:00 vs a microsecond later; early-close-day fallbacks
#   - a hedge leg that fills a session later than the anchor, across Good Friday
#   - borrow on calendar days across a holiday weekend
#   - hold_days 0 (spec only skips d1 <= d0 for close_on rules)
#   - universe_filter date when info_ts is given in UTC
#   - property sweeps: every 20th 2015-2026, shift_trading_days(+/-n) vs trading_days
#   - holdout boundary with an INTRADAY info_ts on 2024-12-31
# ######################################################################################
import datetime as _dt


def clock_rth_flagged_bars(d, start="04:00", end="19:59"):
    """
    1-minute bars for calendar day d from `start` to `end` ET, with `rth` flagged EXACTLY like
    src/step0g_databento.add_rth_flag does: bar open time in [09:30, 16:00) -- i.e. by the clock,
    ignoring early closes. Bar open price = 100 + minutes_since_0930/100 (below 100 pre-market).
    """
    day = pd.Timestamp(d).strftime("%Y-%m-%d")
    ts = pd.date_range(et(f"{day} {start}"), et(f"{day} {end}"), freq="1min")
    open_t = et(f"{day} 09:30")
    mins = np.asarray((ts - open_t).total_seconds() / 60.0)
    opens = 100.0 + mins / 100.0
    rth = np.array([(x >= _dt.time(9, 30)) and (x < _dt.time(16, 0)) for x in ts.time])
    return pd.DataFrame({"ts": ts, "open": opens, "high": opens + 0.01, "low": opens - 0.01,
                         "close": opens, "volume": 100.0, "rth": rth})


def _daily_row(daily, sym, d):
    r = daily.loc[(daily["ticker"] == sym) & (daily["date"] == pd.Timestamp(d))]
    assert len(r) == 1
    return r.iloc[0]


# ---------------------------------------------------------------- early close + clock-flagged rth bars

def test_r2_early_close_post_close_rth_flagged_bar_not_used(daily):
    # 2023-11-24 closes 13:00. Data flagged by the clock has rth=True bars 13:00..15:59.
    # info 12:59:30 -> no in-session bar >= ts -> must roll to the next session (11-27 09:30),
    # NOT fill on the 13:00 post-close bar.
    minute = {"AAA": pd.concat([clock_rth_flagged_bars("2023-11-24"),
                                clock_rth_flagged_bars("2023-11-27")], ignore_index=True)}
    ps = PriceStore(daily=daily, minute=minute)
    info = et("2023-11-24 12:59:30")
    px, fill_ts, src = ps.entry_price("AAA", info)
    _, close_t = cal.session_open_close("2023-11-24")
    assert not (close_t <= fill_ts < et("2023-11-27 09:30")), (
        f"filled on a post-early-close bar at {fill_ts} (src={src}, px={px}); session closed {close_t}")
    assert fill_ts == et("2023-11-27 09:30")


def test_r2_early_close_thin_tape_gap_lands_after_close(daily):
    # Same day, bars 12:31..12:59 missing (thin tape before the early close). info 12:45 ->
    # the next rth-flagged bar is 13:00 (15 min away, inside the 30-min tolerance) but it is AFTER
    # the real close. Expected: no same-day fill; roll to the next session.
    b = clock_rth_flagged_bars("2023-11-24")
    b = b.loc[~((b["ts"] > et("2023-11-24 12:30")) & (b["ts"] < et("2023-11-24 13:00")))]
    minute = {"AAA": pd.concat([b, clock_rth_flagged_bars("2023-11-27")], ignore_index=True)}
    ps = PriceStore(daily=daily, minute=minute)
    px, fill_ts, src = ps.entry_price("AAA", et("2023-11-24 12:45"))
    _, close_t = cal.session_open_close("2023-11-24")
    assert fill_ts < close_t or fill_ts >= et("2023-11-27 09:30"), (
        f"post-close fill at {fill_ts} (src={src}, px={px})")


def test_r2_early_close_in_session_bar_still_used(daily):
    # Sanity: 12:30 on the early-close day fills on the 12:30 bar.
    minute = {"AAA": clock_rth_flagged_bars("2024-12-24")}
    ps = PriceStore(daily=daily, minute=minute)
    px, fill_ts, src = ps.entry_price("AAA", et("2024-12-24 12:30"))
    assert (src, fill_ts) == ("1m", et("2024-12-24 12:30"))
    assert px == pytest.approx(101.80)   # 180 min after 09:30


def test_r2_at_early_close_2024_12_24_rolls_over_christmas(daily):
    minute = {"AAA": pd.concat([clock_rth_flagged_bars("2024-12-24"),
                                clock_rth_flagged_bars("2024-12-26")], ignore_index=True)}
    ps = PriceStore(daily=daily, minute=minute)
    for info in ["2024-12-24 13:00", "2024-12-24 14:30", "2024-12-24 17:00", "2024-12-25 10:00"]:
        px, fill_ts, src = ps.entry_price("AAA", et(info))
        assert (src, fill_ts) == ("1m", et("2024-12-26 09:30")), info
        assert px == pytest.approx(100.0)


# ---------------------------------------------------------------- extended-hours bars are ignored

def test_r2_extended_hours_bars_ignored_17et_and_premarket(daily):
    minute = {"AAA": pd.concat([clock_rth_flagged_bars("2024-04-01"),
                                clock_rth_flagged_bars("2024-04-02")], ignore_index=True)}
    ps = PriceStore(daily=daily, minute=minute)
    # 17:00 ET: post-market bars exist at 17:00.. (rth=False) -> must skip to next day's 09:30 bar
    px, fill_ts, src = ps.entry_price("AAA", et("2024-04-01 17:00"))
    assert (src, fill_ts) == ("1m", et("2024-04-02 09:30"))
    assert px == pytest.approx(100.0)
    # 04:00 / 08:00 ET pre-market bars exist (rth=False) -> same day 09:30 bar, not the 08:00 one
    for info in ["2024-04-02 04:00", "2024-04-02 08:00", "2024-04-02 09:29:59"]:
        px, fill_ts, src = ps.entry_price("AAA", et(info))
        assert (src, fill_ts) == ("1m", et("2024-04-02 09:30")), info
        assert px == pytest.approx(100.0)


# ---------------------------------------------------------------- DST: ET-stored bars, UTC info_ts

@pytest.mark.parametrize("info_day, session, utc_open_hour", [
    ("2024-03-08", "2024-03-11", 13),   # spring forward over the weekend
    ("2024-11-01", "2024-11-04", 14),   # fall back over the weekend
    ("2023-03-10", "2023-03-13", 13),
    ("2023-11-03", "2023-11-06", 14),
])
def test_r2_dst_weekend_17et_et_bars(daily, info_day, session, utc_open_hour):
    minute = {"AAA": make_minute([info_day, session])}
    ps = PriceStore(daily=daily, minute=minute)
    px, fill_ts, src = ps.entry_price("AAA", et(f"{info_day} 17:00"))
    assert (src, fill_ts) == ("1m", et(f"{session} 09:30"))
    u = fill_ts.tz_convert(UTC)
    assert (u.hour, u.minute) == (utc_open_hour, 30)
    assert str(fill_ts.tz) == TZ


@pytest.mark.parametrize("utc_ts, expected_fill", [
    # 20:30 UTC in WINTER = 15:30 EST -> intraday, fills the 15:30 bar the same day
    ("2024-01-16 20:30", "2024-01-16 15:30"),
    # 20:30 UTC in SUMMER = 16:30 EDT -> after the close -> next session 09:30
    ("2024-07-16 20:30", "2024-07-17 09:30"),
    # 13:45 UTC in WINTER = 08:45 EST -> pre-market -> same day 09:30
    ("2024-01-16 13:45", "2024-01-16 09:30"),
    # 13:45 UTC in SUMMER = 09:45 EDT -> intraday -> 09:45 bar
    ("2024-07-16 13:45", "2024-07-16 09:45"),
])
def test_r2_utc_info_ts_dst_dependent(daily, utc_ts, expected_fill):
    d = pd.Timestamp(utc_ts).normalize()
    minute = {"AAA": make_minute([d, cal.next_trading_day(d)])}
    ps = PriceStore(daily=daily, minute=minute)
    px, fill_ts, src = ps.entry_price("AAA", pd.Timestamp(utc_ts, tz=UTC))
    assert (src, fill_ts) == ("1m", et(expected_fill))
    assert fill_ts >= pd.Timestamp(utc_ts, tz=UTC)


def test_r2_dst_sunday_nonexistent_and_ambiguous_wall_times(daily):
    # tz-aware instants that fall in/next to the DST gap/overlap on the transition Sundays
    minute = {"AAA": make_minute(["2024-03-11", "2024-11-04"])}
    ps = PriceStore(daily=daily, minute=minute)
    spring = pd.Timestamp("2024-03-10 07:30", tz=UTC).tz_convert(TZ)      # 03:30 EDT, just after the gap
    fall_a = pd.Timestamp("2024-11-03 05:30", tz=UTC).tz_convert(TZ)      # 01:30 EDT (first pass)
    fall_b = pd.Timestamp("2024-11-03 06:30", tz=UTC).tz_convert(TZ)      # 01:30 EST (second pass)
    assert ps.entry_price("AAA", spring)[1:] == (et("2024-03-11 09:30"), "1m")
    assert ps.entry_price("AAA", fall_a)[1:] == (et("2024-11-04 09:30"), "1m")
    assert ps.entry_price("AAA", fall_b)[1:] == (et("2024-11-04 09:30"), "1m")


# ---------------------------------------------------------------- 30-min gap tolerance from an intraday ts

def test_r2_gap_tolerance_measured_from_intraday_ts(daily):
    full = minute_bars_for_session("2024-04-02")
    nxt = minute_bars_for_session("2024-04-03")
    # bars missing [10:00, 10:30) -> info 10:00:00 sees next bar 10:30 = exactly 30 min -> 1m
    hole30 = full.loc[~((full["ts"] >= et("2024-04-02 10:00")) & (full["ts"] < et("2024-04-02 10:30")))]
    ps = PriceStore(daily=daily, minute={"AAA": pd.concat([hole30, nxt], ignore_index=True)})
    px, fill_ts, src = ps.entry_price("AAA", et("2024-04-02 10:00"))
    assert (src, fill_ts) == ("1m", et("2024-04-02 10:30"))
    assert px == pytest.approx(100.60)
    # missing [10:00, 10:31) -> next bar 31 min away -> fallback, which must be NEXT session's open
    hole31 = full.loc[~((full["ts"] >= et("2024-04-02 10:00")) & (full["ts"] < et("2024-04-02 10:31")))]
    ps2 = PriceStore(daily=daily, minute={"AAA": pd.concat([hole31, nxt], ignore_index=True)})
    px, fill_ts, src = ps2.entry_price("AAA", et("2024-04-02 10:00"))
    assert (src, fill_ts) == ("daily_open", et("2024-04-03 09:30"))
    assert px == pytest.approx(float(_daily_row(daily, "AAA", "2024-04-03")["open"]))


# ---------------------------------------------------------------- daily_open fallback boundaries

def test_r2_fallback_exactly_at_open_uses_same_session(daily):
    ps = PriceStore(daily=daily, minute={})
    px, fill_ts, src = ps.entry_price("AAA", et("2024-04-02 09:30"))
    assert (src, fill_ts) == ("daily_open", et("2024-04-02 09:30"))
    assert px == pytest.approx(float(_daily_row(daily, "AAA", "2024-04-02")["open"]))
    # one microsecond after the open is already "intraday" -> next session's open
    px, fill_ts, src = ps.entry_price("AAA", et("2024-04-02 09:30:00.000001"))
    assert (src, fill_ts) == ("daily_open", et("2024-04-03 09:30"))


@pytest.mark.parametrize("info, expected", [
    ("2023-11-24 08:00", "2023-11-24 09:30"),   # pre-market on early-close day -> that day's open
    ("2023-11-24 11:00", "2023-11-27 09:30"),   # intraday on early-close day -> next session
    ("2023-11-24 13:00", "2023-11-27 09:30"),   # at the early close
    ("2023-11-23 12:00", "2023-11-24 09:30"),   # Thanksgiving (holiday) -> early-close day's open
    ("2024-03-28 12:00", "2024-04-01 09:30"),   # intraday before Good Friday -> skip holiday
])
def test_r2_fallback_early_close_and_holidays(daily, info, expected):
    ps = PriceStore(daily=daily, minute={})
    px, fill_ts, src = ps.entry_price("AAA", et(info))
    assert (src, fill_ts) == ("daily_open", et(expected))
    assert fill_ts >= et(info)
    assert px == pytest.approx(float(_daily_row(daily, "AAA", pd.Timestamp(expected).normalize())["open"]))


def test_r2_fill_ts_never_before_info_sweep(daily):
    # Sweep info_ts every 7 minutes across Thanksgiving week (holiday + early close), with and without 1m.
    sessions = cal.trading_days("2023-11-21", "2023-11-28")
    minute = {"AAA": make_minute(sessions)}
    for mstore in (minute, {}):
        ps = PriceStore(daily=daily, minute=mstore)
        for info in pd.date_range(et("2023-11-21 00:00"), et("2023-11-27 23:59"), freq="7min"):
            px, fill_ts, src = ps.entry_price("AAA", info)
            assert fill_ts >= info, (info, fill_ts, src)
            o, c = cal.session_open_close(fill_ts.tz_localize(None).normalize())
            assert o <= fill_ts < c, (info, fill_ts, src)


# ---------------------------------------------------------------- roll rule: every 20th, 2015-2026

def test_r2_twentieth_roll_rule_sweep():
    sessions = cal.trading_days("2015-01-01", "2027-01-31")
    session_set = set(sessions)
    for m in pd.period_range("2015-01", "2026-12", freq="M"):
        t = pd.Timestamp(year=m.year, month=m.month, day=20)
        r = cal.next_trading_day(t, include_self=True)
        assert r in session_set
        assert r >= t and (r - t).days <= 4, (t, r)
        # no session in [t, r)
        assert not ((sessions >= t) & (sessions < r)).any(), (t, r)
        assert cal.shift_trading_days(t, 0) == r


@pytest.mark.parametrize("twentieth, expected", [
    ("2025-01-20", "2025-01-21"),   # MLK Day (Monday) -> Tuesday
    ("2020-01-20", "2020-01-21"),   # MLK Day
    ("2017-02-20", "2017-02-21"),   # Presidents' Day
    ("2021-06-20", "2021-06-21"),   # Sunday (Juneteenth not yet an NYSE holiday in 2021)
    ("2025-12-20", "2025-12-22"),   # Saturday
    ("2026-06-20", "2026-06-22"),   # Saturday after Juneteenth Friday
])
def test_r2_twentieth_extra_cases(twentieth, expected):
    assert cal.next_trading_day(twentieth, include_self=True) == pd.Timestamp(expected)


# ---------------------------------------------------------------- shift_trading_days property sweep

def test_r2_shift_matches_trading_days_index():
    days = cal.trading_days("2015-01-01", "2026-12-31")
    rng = np.random.default_rng(7)
    picks = rng.integers(300, len(days) - 300, size=60)
    for p in picks:
        d = days[p]
        for n in (-260, -21, -5, -2, -1, 0, 1, 2, 5, 21, 260):
            assert cal.shift_trading_days(d, n) == days[p + n], (d, n)
        # non-session start (the calendar day before a session, if not itself a session)
        prev_cal = d - pd.Timedelta(days=1)
        if not cal.is_trading_day(prev_cal):
            # rolled forward to d first, then shifted back one
            assert cal.shift_trading_days(prev_cal, -1) == days[p - 1]


def test_r2_shift_negative_one_equals_prev_trading_day():
    for d in pd.date_range("2018-11-28", "2019-01-10"):     # Bush mourning day, Christmas, New Year
        rolled = cal.next_trading_day(d, include_self=True)
        assert cal.shift_trading_days(d, -1) == cal.prev_trading_day(rolled), d


@pytest.mark.parametrize("d, n, expected", [
    ("2025-01-10", -1, "2025-01-08"),   # skips Carter mourning day 01-09
    ("2025-01-02", -1, "2024-12-31"),   # across New Year's Day
    ("2023-11-27", -1, "2023-11-24"),   # back onto an early-close day
    ("2023-11-27", -2, "2023-11-22"),   # skipping Thanksgiving
    ("2024-06-20", -1, "2024-06-18"),   # skips Juneteenth
    ("2025-01-01", -1, "2024-12-31"),   # holiday start: rolled fwd to 01-02, back 1 -> 12-31
    ("2018-12-05", 1, "2018-12-07"),    # Bush mourning day: rolled to 12-06, +1 -> 12-07
])
def test_r2_shift_specific_holidays(d, n, expected):
    assert cal.shift_trading_days(d, n) == pd.Timestamp(expected)


def test_r2_shift_far_outside_cached_range():
    # cache is 1990..2035 -- extend both ways transparently
    back = cal.shift_trading_days("1990-01-10", -30)
    assert back < pd.Timestamp("1990-01-01")
    assert len(cal.trading_days(back, "1990-01-10")) == 31
    fwd = cal.shift_trading_days("2035-12-20", 30)
    assert len(cal.trading_days("2035-12-20", fwd)) == 31


# ---------------------------------------------------------------- engine: leg fill mismatch, across Good Friday

def test_r2_engine_late_hedge_leg_across_good_friday_is_a_fill_mismatch(daily):
    # OWNER DECISION #1 (notes/ENGINE_SPEC.md "OWNER DECISIONS") supersedes the old round-2
    # expectation here: info 2024-03-28 11:00 ET (intraday, Thursday before Good Friday). AAA has
    # 1m bars -> would fill 11:00 on 03-28. BBB has NO 1m data -> its no-look-ahead fallback would
    # be the NEXT session's open, 04-01 -- a DIFFERENT day from AAA. That used to be allowed (BBB
    # marked from its own later fill day); now it voids the whole trade instead
    # (skipped_reason="leg_fill_mismatch"), so there is no hedge P&L, on any day, to get right.
    minute = {"AAA": make_minute(["2024-03-28"])}
    ps = PriceStore(daily=daily, minute=minute)
    tr = [_engine_trade(et("2024-03-28 11:00"), ("hold_days", 2))]
    both = run_trades(tr, LegSpec(["AAA"], ["BBB"], "dollar"), ps, CostModel.zero())
    only = run_trades(tr, LegSpec(["AAA"], [], "none"), ps, CostModel.zero())
    r = both.trades.iloc[0]
    assert r["skipped_reason"] == "leg_fill_mismatch"
    assert r["d0"] == pd.Timestamp("2024-03-28") and r["entry_ts"] == et("2024-03-28 11:00")
    assert len(both.daily) == 0
    # the single-leg (no hedge) version of the SAME trade is unaffected -- it never had a hedge leg
    # to disagree with the anchor, so it still executes normally.
    assert only.trades.iloc[0]["skipped_reason"] == ""


# ---------------------------------------------------------------- engine: borrow on calendar days across a holiday

def test_r2_engine_borrow_calendar_days_over_good_friday_weekend(daily):
    # d0 = Thu 2024-03-28 (info 03-27 17:00), hold 1 session -> d1 = Mon 04-01 -> 4 CALENDAR days.
    cm = CostModel(fee_bps=0.0, half_spread_bps={}, default_half_spread_bps=0.0, spread_mult=1.0,
                   impact_k=0.0, borrow_annual=0.365)
    ps = PriceStore(daily=daily, minute={})
    res = run_trades([_engine_trade(et("2024-03-27 17:00"), ("hold_days", 1))],
                     LegSpec(["AAA"], ["BBB"], "dollar"), ps, cm)
    r = res.trades.iloc[0]
    assert (r["d0"], r["d1"]) == (pd.Timestamp("2024-03-28"), pd.Timestamp("2024-04-01"))
    expected_borrow = 1_000_000 * 0.365 * 4 / 365          # = 4000 dollars on the short BBB leg
    assert r["cost_ret"] == pytest.approx(-expected_borrow / 1e6, rel=1e-12)
    assert res.daily.loc[pd.Timestamp("2024-04-01"), "cost_pnl"] == pytest.approx(-expected_borrow, rel=1e-12)
    assert res.daily.loc[pd.Timestamp("2024-03-28"), "cost_pnl"] == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------- engine: hold_days 0 (exit at the close of d0)

# Spec ambiguity (non-blocking note): ENGINE_SPEC only says "If d1 <= d0 for a close_on rule -> skip";
# engine._resolve_exit_date/run_trades also skips hold_days=0 (d1 == d0) as "exit_before_entry".
# This test asserts the literal spec reading; strict xfail flips to XPASS if the engine adopts it.
@pytest.mark.xfail(strict=True, reason="engine skips hold_days=0 as exit_before_entry (spec only skips close_on)")
def test_r2_engine_hold_days_zero_exits_same_session_close(daily):
    # Spec: "hold_days n -> shift_trading_days(d0, n)"; "If d1 <= d0 for a CLOSE_ON rule -> skip".
    # hold_days 0 => d1 = d0: enter at the 09:30 fill, exit at that session's close -- NOT skipped.
    ps = PriceStore(daily=daily, minute={"AAA": make_minute(["2024-04-02"])})
    res = run_trades([_engine_trade(et("2024-04-01 17:00"), ("hold_days", 0))],
                     LegSpec(["AAA"], [], "none"), ps, CostModel.zero())
    r = res.trades.iloc[0]
    assert r["skipped_reason"] == "", f"hold_days=0 skipped as {r['skipped_reason']!r}"
    assert r["d0"] == r["d1"] == pd.Timestamp("2024-04-02")
    c = float(_daily_row(daily, "AAA", "2024-04-02")["close"])
    assert r["gross_ret"] == pytest.approx(c / 100.0 - 1, rel=1e-9)


# ---------------------------------------------------------------- engine: early-close day inside the hold window

def test_r2_engine_thanksgiving_week_daily_index(daily):
    # info Wed 2023-11-22 17:00 -> d0 = Fri 11-24 (early close, still a session), hold 1 -> 11-27
    ps = PriceStore(daily=daily, minute={"AAA": make_minute(["2023-11-24"])})
    res = run_trades([_engine_trade(et("2023-11-22 17:00"), ("hold_days", 1))],
                     LegSpec(["AAA"], [], "none"), ps, CostModel.zero())
    r = res.trades.iloc[0]
    assert (r["d0"], r["d1"]) == (pd.Timestamp("2023-11-24"), pd.Timestamp("2023-11-27"))
    assert r["entry_ts"] == et("2023-11-24 09:30") and r["fill_source"] == "1m"
    assert list(res.daily.index) == [pd.Timestamp("2023-11-24"), pd.Timestamp("2023-11-27")]


def test_r2_engine_daily_covers_flat_gap_sessions_only(daily):
    # Two non-overlapping trades separated by Good Friday + a flat week; daily index == NYSE sessions.
    ps = PriceStore(daily=daily, minute={})
    t1 = _engine_trade(et("2024-03-26 17:00"), ("hold_days", 1))     # 03-27 -> 03-28
    t2 = _engine_trade(et("2024-04-05 17:00"), ("hold_days", 1))     # 04-08 -> 04-09
    res = run_trades([t1, t2], LegSpec(["AAA"], [], "none"), ps, CostModel.zero())
    assert list(res.daily.index) == list(cal.trading_days("2024-03-27", "2024-04-09"))
    flat = res.daily.loc[pd.Timestamp("2024-04-01"):pd.Timestamp("2024-04-05")]
    assert (flat["exposure"] == 0).all() and (flat["gross_pnl"] == 0).all()


# ---------------------------------------------------------------- engine: universe_filter date for UTC info_ts

# FIXED (round 4): engine._to_naive_date now converts a tz-aware timestamp to ET BEFORE dropping the
# tz, so a UTC-aware info_ts hands universe_filter its ET calendar date, not the UTC wall-clock date.
def test_r2_engine_universe_filter_gets_et_date_for_utc_info_ts(daily, monkeypatch):
    # 2026-02-25 20:00 EST given as 2026-02-26 01:00 UTC. The ET date of the information is 02-25
    # (== config.CZR_LAST_DAY, still allowed); a UTC-wall-clock date would be 02-26 (dropped).
    seen = []

    def uf(sym, d):
        seen.append(pd.Timestamp(d))
        return True

    monkeypatch.setenv("RUN_HOLDOUT", "1")
    ps = PriceStore(daily=make_daily(["AAA"], "2025-06-01", "2026-03-31"), minute={})
    t = _engine_trade(pd.Timestamp("2026-02-26 01:00", tz=UTC), ("hold_days", 1), month="2026-01")
    run_trades([t], LegSpec(["AAA"], [], "none", universe_filter=uf), ps, CostModel.zero(), sample="all")
    assert seen and set(seen) == {pd.Timestamp("2026-02-25")}, f"universe_filter saw dates {set(seen)}"


# ---------------------------------------------------------------- holdout boundary with an intraday info_ts

def test_r2_holdout_intraday_dec31_rolls_into_2025(daily, monkeypatch):
    monkeypatch.setenv("RUN_HOLDOUT", "0")
    legs = LegSpec(["AAA"], [], "none")
    # (a) 1m bars on 12-31 end at 15:59 -> info 15:59:30 has no bar left -> fallback rolls to 2025-01-02
    ps = PriceStore(daily=daily, minute={"AAA": make_minute(["2024-12-31", "2025-01-02"])})
    late = _engine_trade(et("2024-12-31 15:59:30"), ("hold_days", 1), month="2024-11")
    res = run_trades([late], legs, ps, CostModel.zero(), sample="dev")
    assert len(res.trades) == 0, res.trades
    assert res.daily.empty
    # (b) info 15:00 with a 15:00 bar -> d0 = 12-31 -> dev trade, exit spills into 2025 (allowed)
    early = _engine_trade(et("2024-12-31 15:00"), ("hold_days", 1), month="2024-11")
    res = run_trades([early], legs, ps, CostModel.zero(), sample="dev")
    r = res.trades.iloc[0]
    assert (r["d0"], r["d1"], r["fill_source"]) == (pd.Timestamp("2024-12-31"), pd.Timestamp("2025-01-02"), "1m")
    assert r["entry_ts"] == et("2024-12-31 15:00")
    # (c) same info as (b) but no minute data at all -> next session open (2025-01-02) -> excluded
    ps0 = PriceStore(daily=daily, minute={})
    res = run_trades([early], legs, ps0, CostModel.zero(), sample="dev")
    assert len(res.trades) == 0



# ######################################################################################
# ROUND 3 (independent adversarial tester, lens: calendar / time) -- after the OWNER DECISIONS
# in notes/ENGINE_SPEC.md (#1 same-moment fills or no trade, #2 hard-coded EARLY_CLOSES).
#
# New angles:
#   - a THIRD, hand-written reference list of NYSE early closes (the table and
#     pandas_market_calendars already check each other; this guards against both being wrong)
#   - every one of the 25 early-close days: no fill at/after 13:00 on the 1m path (UTC-stored,
#     clock-flagged rth bars) AND on the daily_open path, swept across the whole day
#   - PriceStore really reads EARLY_CLOSES (a table entry it did not know about changes its fills)
#   - engine-level early-close trades with two legs: same-moment fill vs leg_fill_mismatch
#   - pre-2018 (daily-only) early-close trades still fill (all legs on the daily-open rule)
#   - DST-crossing negative shifts; tz-aware inputs to calendar.py fail loudly (never silently)
# ######################################################################################

# Hand-written from the NYSE published holiday/early-close schedules (1:00 p.m. ET closes).
# Reasoning per year, so a reader can check it without any library:
#   July 3 is an early close only when it is a weekday AND not itself the observed July 4 holiday
#   (2015, 2020, 2026: July 3 is a Friday holiday; 2016, 2021, 2022: weekend).
#   Christmas Eve is an early close only when it is a weekday AND not the observed Christmas
#   holiday (2016, 2017, 2022, 2023: weekend; 2021: Friday = Christmas observed).
#   The day after Thanksgiving is always an early close.
INDEPENDENT_EARLY_CLOSES = sorted([
    "2015-11-27", "2015-12-24",
    "2016-11-25",
    "2017-07-03", "2017-11-24",
    "2018-07-03", "2018-11-23", "2018-12-24",
    "2019-07-03", "2019-11-29", "2019-12-24",
    "2020-11-27", "2020-12-24",
    "2021-11-26",
    "2022-11-25",
    "2023-07-03", "2023-11-24",
    "2024-07-03", "2024-11-29", "2024-12-24",
    "2025-07-03", "2025-11-28", "2025-12-24",
    "2026-11-27", "2026-12-24",
])


def test_r3_early_closes_match_independent_hand_list():
    assert sorted(cal.EARLY_CLOSES) == INDEPENDENT_EARLY_CLOSES
    assert set(cal.EARLY_CLOSES.values()) == {"13:00"}


def test_r3_every_early_close_is_a_session_at_13_and_neighbours_close_16():
    for key in INDEPENDENT_EARLY_CLOSES:
        d = pd.Timestamp(key)
        assert cal.is_trading_day(d), key
        o, c = cal.session_open_close(d)
        assert (o.hour, o.minute, c.hour, c.minute) == (9, 30, 13, 0), key
        assert str(c.tz) == TZ and c.date() == d.date()
        # the sessions either side are normal 16:00 closes (no early close is adjacent to another)
        for nb in (cal.prev_trading_day(d), cal.next_trading_day(d)):
            assert cal.session_open_close(nb)[1].hour == 16, (key, nb)


def test_r3_no_other_short_sessions_in_range():
    # Every other session in 2015..2026 opens 09:30 and closes 16:00 ET (no surprise special closes).
    early = set(INDEPENDENT_EARLY_CLOSES)
    for d in cal.trading_days("2015-01-01", "2026-12-31"):
        o, c = cal.session_open_close(d)
        assert (o.hour, o.minute) == (9, 30), d
        if d.strftime("%Y-%m-%d") not in early:
            assert (c.hour, c.minute) == (16, 0), d


def test_r3_session_open_close_outside_table_range_still_handles_early_closes():
    # Outside 2015..2026 the code falls back to pandas_market_calendars, which knows these too.
    for key in ["2014-11-28", "2014-12-24", "2013-07-03", "2027-11-26", "2028-07-03"]:
        _, c = cal.session_open_close(key)
        assert (c.hour, c.minute) == (13, 0), key


def _early_close_minute_store(day, tz_out):
    """Clock-flagged (step0g-style) bars for `day` and the next session, stored in tz_out."""
    nxt = cal.next_trading_day(day)
    b = pd.concat([clock_rth_flagged_bars(day), clock_rth_flagged_bars(nxt)], ignore_index=True)
    b = b.assign(ts=b["ts"].dt.tz_convert(tz_out))
    return b, nxt


@pytest.fixture(scope="module")
def daily_2015():
    return make_daily(["AAA", "BBB"], start="2015-01-01", end="2027-01-31")


@pytest.mark.parametrize("tz_out", [TZ, UTC])
@pytest.mark.parametrize("day", INDEPENDENT_EARLY_CLOSES)
def test_r3_no_fill_at_or_after_1300_on_any_early_close_day(daily_2015, day, tz_out):
    # 1m path with ET- or UTC-stored, clock-flagged bars (rth=True up to 15:59 ET even on early-close
    # days), and the daily_open path (no minute data). Sweep info times across the whole calendar day.
    # Comparisons are on instants; the tz LABEL of fill_ts for UTC-stored bars is a separate, known
    # latent bug tracked by the strict xfail test_entry_dst_with_utc_minute_bars above.
    open_t, close_t = cal.session_open_close(day)
    bars, nxt = _early_close_minute_store(day, tz_out)
    next_open = cal.session_open_close(nxt)[0]
    for mstore in ({"AAA": bars}, {}):
        ps = PriceStore(daily=daily_2015, minute=mstore)
        for info in pd.date_range(et(f"{day} 00:00"), et(f"{day} 23:59"), freq="11min"):
            px, fill_ts, src = ps.entry_price("AAA", info)
            if tz_out == TZ or not mstore:
                assert str(fill_ts.tz) == TZ
            assert fill_ts >= info, (day, info, fill_ts, src)
            # either a real in-session fill on the early-close day (before 13:00), or the next session
            on_day = open_t <= fill_ts < close_t
            assert on_day or fill_ts >= next_open, (day, info, fill_ts, src)
            if info >= close_t:
                assert fill_ts == next_open, (day, info, fill_ts, src)
            if not mstore:
                assert src == "daily_open"
                # daily path: only the early-close day's own open (pre-market info) or the next open
                assert fill_ts in (open_t, next_open), (day, info, fill_ts)
                if info > open_t:
                    assert fill_ts == next_open, (day, info, fill_ts)


def test_r3_pricestore_reads_the_hardcoded_table(daily, monkeypatch):
    # Pretend the table also lists 2024-04-02 as a 13:00 early close: PriceStore must then refuse the
    # (clock-flagged rth=True) 13:10 bar and roll to the next session. Proves the table is wired in.
    minute = {"AAA": pd.concat([clock_rth_flagged_bars("2024-04-02"),
                                clock_rth_flagged_bars("2024-04-03")], ignore_index=True)}
    ps = PriceStore(daily=daily, minute=minute)
    assert ps.entry_price("AAA", et("2024-04-02 13:10"))[1:] == (et("2024-04-02 13:10"), "1m")
    monkeypatch.setitem(cal.EARLY_CLOSES, "2024-04-02", "13:00")
    ps2 = PriceStore(daily=daily, minute=minute)
    assert ps2.entry_price("AAA", et("2024-04-02 13:10"))[1:] == (et("2024-04-03 09:30"), "1m")
    assert ps2.entry_price("AAA", et("2024-04-02 12:59"))[1:] == (et("2024-04-02 12:59"), "1m")


def test_r3_last_minute_bar_before_early_close_is_usable(daily):
    # The 12:59 bar opens before 13:00 -> a valid fill. At 12:59:00.000001 there is no in-session bar
    # left (the rth=True 13:00.. bars are post-close and skipped), so the 30-min 1m search finds
    # nothing and the no-look-ahead daily_open fallback takes the NEXT session's open.
    minute = {"AAA": pd.concat([clock_rth_flagged_bars("2025-07-03"),
                                clock_rth_flagged_bars("2025-07-07")], ignore_index=True)}
    ps = PriceStore(daily=daily, minute=minute)
    assert ps.entry_price("AAA", et("2025-07-03 12:59"))[1:] == (et("2025-07-03 12:59"), "1m")
    # July 4 2025 is a Friday holiday -> next session is Monday 07-07
    assert ps.entry_price("AAA", et("2025-07-03 12:59:00.000001"))[1:] == (et("2025-07-07 09:30"), "daily_open")


# ---------------------------------------------------------------- engine: early-close days, two legs (owner decision #1)

def _two_leg(ps, info, hold=1):
    legs = LegSpec(long_basket=["AAA"], hedge=["BBB"], hedge_mode="dollar")
    return run_trades([_engine_trade(info, ("hold_days", hold))], legs, ps, CostModel.zero()).trades.iloc[0]


def test_r3_engine_early_close_both_legs_fill_same_minute(daily):
    bars = pd.concat([clock_rth_flagged_bars("2023-11-24"), clock_rth_flagged_bars("2023-11-27")],
                     ignore_index=True)
    ps = PriceStore(daily=daily, minute={"AAA": bars, "BBB": bars})
    r = _two_leg(ps, et("2023-11-24 12:45"))
    assert r["skipped_reason"] == ""
    assert (r["entry_ts"], r["d0"], r["fill_source"]) == (et("2023-11-24 12:45"), pd.Timestamp("2023-11-24"), "1m")
    # 12:59:30 -> no in-session bar left for either leg -> BOTH roll to 11-27 09:30 together -> fills
    # (both legs take the same daily_open rule: no in-session bar within 30 min for either)
    r = _two_leg(ps, et("2023-11-24 12:59:30"))
    assert r["skipped_reason"] == ""
    assert (r["entry_ts"], r["d0"], r["fill_source"]) == (et("2023-11-27 09:30"), pd.Timestamp("2023-11-27"), "daily_open")
    # 14:00 (after the early close, but rth=True by the clock) -> next session, never a 14:00 fill
    r = _two_leg(ps, et("2023-11-24 14:00"))
    assert r["skipped_reason"] == "" and r["entry_ts"] == et("2023-11-27 09:30")


def test_r3_engine_early_close_thin_tape_on_one_leg_voids_trade(daily):
    # AAA (anchor) is missing 12:31..12:59 on the early-close day: its only nearby bars are post-close,
    # so it cannot fill on 11-24 and falls back to the next session's open. BBB fills at 12:45.
    # Different moments -> the WHOLE trade is skipped (owner decision #1), with no P&L rows.
    full = pd.concat([clock_rth_flagged_bars("2023-11-24"), clock_rth_flagged_bars("2023-11-27")],
                     ignore_index=True)
    thin = full.loc[~((full["ts"] > et("2023-11-24 12:30")) & (full["ts"] < et("2023-11-24 13:00")))]
    ps = PriceStore(daily=daily, minute={"AAA": thin, "BBB": full})
    legs = LegSpec(long_basket=["AAA"], hedge=["BBB"], hedge_mode="dollar")
    res = run_trades([_engine_trade(et("2023-11-24 12:45"), ("hold_days", 1))], legs, ps, CostModel.zero())
    r = res.trades.iloc[0]
    assert r["skipped_reason"] == "leg_fill_mismatch"
    assert r["entry_ts"] >= et("2023-11-27 09:30")     # the anchor's fill is never a post-close 11-24 bar
    assert len(res.daily) == 0
    assert np.isnan(r["gross_ret"]) and np.isnan(r["cost_ret"])


def test_r3_engine_early_close_daily_only_both_legs_roll_together(daily):
    # No minute data for either leg: intraday info on the early-close day -> both legs use the next
    # session's daily open (same rule, same moment) -> the trade fills on 11-27.
    ps = PriceStore(daily=daily, minute={})
    r = _two_leg(ps, et("2023-11-24 11:00"))
    assert r["skipped_reason"] == ""
    assert (r["entry_ts"], r["d0"], r["fill_source"]) == (et("2023-11-27 09:30"), pd.Timestamp("2023-11-27"), "daily_open")
    # pre-market on the early-close day -> that day's own open, exit next session
    r = _two_leg(ps, et("2023-11-24 08:00"))
    assert r["skipped_reason"] == ""
    assert (r["entry_ts"], r["d0"], r["d1"]) == (et("2023-11-24 09:30"), pd.Timestamp("2023-11-24"), pd.Timestamp("2023-11-27"))


def test_r3_engine_pre2018_early_close_daily_only_fills(daily_2015):
    # Pre-2018-05 (no minute data anywhere): 17:00 the day before Thanksgiving 2017 -> both legs on
    # the daily-open rule at Fri 2017-11-24 09:30 (an early-close session) -> a normal trade.
    ps = PriceStore(daily=daily_2015, minute={})
    r = _two_leg(ps, et("2017-11-22 17:00"), hold=1)
    assert r["skipped_reason"] == ""
    assert (r["entry_ts"], r["d0"], r["d1"]) == (et("2017-11-24 09:30"), pd.Timestamp("2017-11-24"), pd.Timestamp("2017-11-27"))
    assert r["fill_source"] == "daily_open"


def test_r3_engine_mixed_source_same_instant_is_mismatch(daily):
    # Documented modelling choice (ENGINE_SPEC "Implementation notes" 1): AAA fills via its 09:30 1m
    # bar, BBB has no minute data and falls back to the same session's daily open (also 09:30).
    # Same instant, different rule -> leg_fill_mismatch.
    ps = PriceStore(daily=daily, minute={"AAA": make_minute(["2024-07-05"])})
    r = _two_leg(ps, et("2024-07-03 17:00"))      # 07-03 is an early close; 07-04 holiday -> 07-05
    assert r["skipped_reason"] == "leg_fill_mismatch"
    assert r["entry_ts"] == et("2024-07-05 09:30")


# ---------------------------------------------------------------- shift_trading_days: negatives across DST / early closes

@pytest.mark.parametrize("d, n, expected", [
    ("2024-03-11", -1, "2024-03-08"),   # back over the spring-forward weekend
    ("2024-11-04", -1, "2024-11-01"),   # back over the fall-back weekend
    ("2024-12-26", -1, "2024-12-24"),   # back onto an early-close day over Christmas
    ("2025-07-07", -2, "2025-07-02"),   # back over weekend + July 4 (Fri holiday): 07-03 (early close), 07-02
    ("2024-12-25", -1, "2024-12-24"),   # holiday start: rolled fwd to 12-26 first, then back 1
    ("2024-03-10", -1, "2024-03-08"),   # DST Sunday start: rolled to 03-11 first, then back 1
])
def test_r3_shift_negative_dst_and_early_close(d, n, expected):
    assert cal.shift_trading_days(d, n) == pd.Timestamp(expected)


def test_r3_calendar_tz_aware_inputs_fail_loudly_not_silently():
    # calendar.py is tz-naive by convention. A tz-aware input must raise, never return a wrong
    # answer (e.g. is_trading_day(Good Friday 10:00 ET) silently True/False on the wrong date).
    aware = pd.Timestamp("2024-03-29 10:00", tz=TZ)
    for f in (cal.is_trading_day, cal.next_trading_day, cal.prev_trading_day, cal.session_open_close):
        with pytest.raises((TypeError, ValueError)):
            f(aware)
    with pytest.raises((TypeError, ValueError)):
        cal.shift_trading_days(aware, -1)


# ====================================================================== ROUND 6: EARLY_CLOSES is authoritative in range
def test_round6_in_range_date_not_in_table_is_a_regular_close_regardless_of_mcal(monkeypatch):
    """Inside EARLY_CLOSES_RANGE the table decides in BOTH directions. Remove a real early close
    from the table: session_open_close must report the regular 16:00 -- a date in range that is
    not in the table IS a regular close by explicit rule -- and must NOT fall back to the 13:00
    pandas_market_calendars knows about. (The cross-check test keeps the table complete, so this
    only ever matters if the library and the table disagree -- and then the table wins.)"""
    assert "2024-11-29" in cal.EARLY_CLOSES
    # a copy without the day: delitem would put it back at the END of the shared table (audit ST-15)
    monkeypatch.setattr(cal, "EARLY_CLOSES", {k: v for k, v in cal.EARLY_CLOSES.items() if k != "2024-11-29"})
    o, c = cal.session_open_close("2024-11-29")
    assert (o.hour, o.minute) == (9, 30) and (c.hour, c.minute) == (16, 0)
    assert str(c.tz) == TZ


def test_round6_outside_the_range_the_library_close_is_used():
    start, end = cal.EARLY_CLOSES_RANGE
    assert pd.Timestamp("2014-11-28") < start                       # day after Thanksgiving 2014
    _, c = cal.session_open_close("2014-11-28")
    assert (c.hour, c.minute) == (13, 0)                            # nothing hard-coded to override
    _, c2 = cal.session_open_close("2014-11-26")
    assert (c2.hour, c2.minute) == (16, 0)
