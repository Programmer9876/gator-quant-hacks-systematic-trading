"""
test_engine_final_calendar_crosscheck.py -- final-round adversarial tester, lens "calendar_crosscheck".

Independent regression tests for the round-6 engine (src/lib). Everything is synthetic and injected
(every PriceStore gets `daily=` and `minute=`), so no project data file is read.

What is checked, in plain words:
  A. DST + minute bars (`prices._minute_rth` / `PriceStore.entry_price`): bars stored in UTC, in
     another time zone (London / Tokyo, whose DST dates differ from New York's), in ET, or as naive
     ET wall time must all give the SAME fill (an ET-aware 09:30 bar) on both sides of the March and
     November clock changes, in 2019 and 2024. A sweep over many info times across those weeks
     checks fill_ts >= info_ts, fill_ts is in ET, inside the session, and that the engine's
     calendar-only `_earliest_fill_session` is a true lower bound for the real fill session.
  B. EARLY_CLOSES (`calendar.py`): the hard-coded table equals pandas_market_calendars' early closes
     inside EARLY_CLOSES_RANGE (both directions, exact times), equals an independent rule-based list
     (day after Thanksgiving; July 3 and Dec 24 when they are sessions), every in-range session's
     close is the table/16:00 and agrees with the library, opens are never altered, and the table is
     AUTHORITATIVE: adding a fake early close / removing a real one changes session_open_close,
     PriceStore fills and the engine's earliest-fill rule the same way. Outside the range the
     library's close is used.
  C. metrics scale invariance: summarize(c*r) Sharpe / trade t-stat / trade Sharpe / Newey-West t are
     the same for every c in 1e-11 .. 1e6 (bit-identical for powers of two), sign flips for c<0, and
     a constant series is NaN at every scale. The engine's gross Sharpe does not depend on
     base_notional.
  D. backtrader cross-check (`bt_crosscheck.crosscheck_trades`) on 30+ synthetic trades incl. shorts,
     early-close / DST / holiday / UTC-stamped info times and close_on + hold_days exits, for all three
     hedge modes: max_abs_diff < 1e-6, no trade silently skipped, and a third, plain-python reference
     (open(d0) -> close(d1) per leg) agrees with the engine to 1e-12.
  E. Round-6 diff review probes (missing-data skip reasons; string timestamps across DST).

Run:  python -m pytest tests/test_engine_final_calendar_crosscheck.py -q
"""
import src  # noqa: F401  -- installs the per-process memory guard before anything heavy is imported

import re

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import pytest

from src.config import TZ
from src.lib import calendar as cal
from src.lib import engine as engine_mod
from src.lib import metrics
from src.lib.bt_crosscheck import crosscheck_trades
from src.lib.costs import CostModel
from src.lib.engine import LegSpec, Trade, run_trades
from src.lib.prices import PriceStore

UTC = "UTC"


def et(s):
    """An ET-aware timestamp from a wall-clock string."""
    return pd.Timestamp(s, tz=TZ)


# ====================================================================================== fixtures

def make_daily(syms, start="2018-06-01", end="2025-01-31"):
    """Flat-ish daily bars on every NYSE session; the daily OPEN is 50 (+k per symbol) so a
    daily-open fallback fill is easy to tell apart from a 1-minute fill (those sit near 100)."""
    days = cal.trading_days(start, end)
    frames = []
    for k, sym in enumerate(syms):
        i = np.arange(len(days))
        close = 50.0 + i * 0.01 + 0.005 + k
        frames.append(pd.DataFrame({
            "date": days, "ticker": sym, "open": 50.0 + i * 0.01 + k,
            "high": close + 1, "low": close - 1, "close": close, "adj_close": close,
            "volume": 1e6, "dollar_volume": 5e7,
        }))
    return pd.concat(frames, ignore_index=True)


def rth_bars(day, tz_out=TZ, extra_post_close_minutes=0):
    """RTH 1-minute bars for one session built from the REAL session open/close (so DST and early
    closes are honoured). open = 100 + minutes_since_open/100 encodes the minute. Optionally adds
    some bars AT/AFTER the real close still flagged rth=True (a clock-based rth flag, the
    documented step0g limitation) -- PriceStore must never fill on those."""
    o, c = cal.session_open_close(day)
    ts = pd.date_range(o, c - pd.Timedelta(minutes=1) + pd.Timedelta(minutes=extra_post_close_minutes),
                       freq="1min")
    mins = np.asarray((ts - o).total_seconds() / 60.0)
    opens = 100.0 + mins / 100.0
    ts_out = ts.tz_convert(tz_out) if tz_out is not None else ts.tz_localize(None)
    return pd.DataFrame({"ts": ts_out, "open": opens, "high": opens + 0.01, "low": opens - 0.01,
                         "close": opens, "volume": 100.0, "rth": True})


def bars_for(days, tz_out=TZ, **kw):
    return pd.concat([rth_bars(d, tz_out=tz_out, **kw) for d in days], ignore_index=True)


@pytest.fixture(scope="module")
def daily():
    return make_daily(["AAA", "BBB"])


@pytest.fixture(scope="module")
def daily_2015():
    """Daily bars over the WHOLE early-close table range (2015-2026)."""
    return make_daily(["AAA"], start="2014-12-01", end="2027-01-29")


# The four DST weekends tested: (Friday before, Monday after). 2019 and 2024, spring and fall.
DST_WEEKENDS = [
    ("2019-03-08", "2019-03-11"),   # US spring forward 2019-03-10 (London still on GMT until 03-31)
    ("2019-11-01", "2019-11-04"),   # US fall back 2019-11-03 (London already changed 10-27)
    ("2024-03-08", "2024-03-11"),   # US spring forward 2024-03-10
    ("2024-11-01", "2024-11-04"),   # US fall back 2024-11-03
]
# How minute data may be stored: tz-aware in several zones, or naive ET wall time (None).
STORAGE_TZS = [TZ, UTC, "Europe/London", "Asia/Tokyo", None]


# ====================================================================================== A. DST

@pytest.mark.parametrize("storage_tz", STORAGE_TZS, ids=lambda z: str(z))
@pytest.mark.parametrize("fri, mon", DST_WEEKENDS)
def test_A_dst_weekend_fill_identical_for_every_storage_tz(daily, storage_tz, fri, mon):
    """Friday 17:00 ET info -> Monday 09:30 ET bar, whatever zone the bars are stored in. Also an
    intraday Friday and an intraday Monday info time must hit the matching ET minute bar."""
    ps = PriceStore(daily=daily, minute={"AAA": bars_for([fri, mon], tz_out=storage_tz)})

    px, fill_ts, src_ = ps.entry_price("AAA", et(f"{fri} 17:00"))
    assert (src_, fill_ts, px) == ("1m", et(f"{mon} 09:30"), pytest.approx(100.0))
    assert str(fill_ts.tz) == TZ, f"fill_ts must come back in ET, got {fill_ts.tz}"

    # Intraday Friday 15:45 ET (EST in March, EDT/EST in Nov depending on the side) -> minute 375.
    px, fill_ts, src_ = ps.entry_price("AAA", et(f"{fri} 15:45"))
    assert (src_, fill_ts, px) == ("1m", et(f"{fri} 15:45"), pytest.approx(100.0 + 375 / 100))

    # Intraday Monday 10:07:30 ET -> the 10:08 bar (first bar whose OPEN time is >= ts), minute 38.
    px, fill_ts, src_ = ps.entry_price("AAA", et(f"{mon} 10:07:30"))
    assert (src_, fill_ts, px) == ("1m", et(f"{mon} 10:08"), pytest.approx(100.38))


@pytest.mark.parametrize("storage_tz", [UTC, "Europe/London", None], ids=str)
@pytest.mark.parametrize("fri, mon", DST_WEEKENDS)
def test_A_dst_utc_offsets_of_the_fill_are_correct(daily, storage_tz, fri, mon):
    """The Monday 09:30 ET fill must be 13:30 UTC after spring-forward and 14:30 UTC after
    fall-back; the Friday 09:30 ET bar the other way round. A UTC-stored column that stayed UTC, or
    naive bars read as UTC, would put these an hour or five off."""
    ps = PriceStore(daily=daily, minute={"AAA": bars_for([fri, mon], tz_out=storage_tz)})
    spring = pd.Timestamp(mon).month == 3
    _, fill_mon, _ = ps.entry_price("AAA", et(f"{fri} 17:00"))
    _, fill_fri, _ = ps.entry_price("AAA", et(f"{fri} 08:00"))       # pre-market -> Friday's own 09:30
    assert fill_fri == et(f"{fri} 09:30")
    assert fill_mon.tz_convert(UTC).hour == (13 if spring else 14)
    assert fill_fri.tz_convert(UTC).hour == (14 if spring else 13)


@pytest.mark.parametrize("storage_tz", [UTC, None], ids=str)
def test_A_post_close_bar_flagged_rth_on_dst_monday_is_never_used(daily, storage_tz):
    """2024-11-04 (first EST Monday): a 16:00-16:09 ET bar flagged rth=True (clock-based flag) is a
    post-close print. Info at 15:59:30 has no qualifying bar before the close -> the daily-open
    fallback on the NEXT session (never 16:00, never today's elapsed open)."""
    m = bars_for(["2024-11-04", "2024-11-05"], tz_out=storage_tz, extra_post_close_minutes=10)
    ps = PriceStore(daily=daily, minute={"AAA": m})
    px, fill_ts, src_ = ps.entry_price("AAA", et("2024-11-04 15:59:30"))
    assert fill_ts >= et("2024-11-04 15:59:30")
    # The 2024-11-05 09:30 bar is > 30 min away, so the documented rule is the daily-open fallback.
    assert (src_, fill_ts) == ("daily_open", et("2024-11-05 09:30"))


def _sweep_infos(start, end, step_min=37):
    """Info timestamps every `step_min` minutes over [start, end] ET, built from UTC so DST-gap and
    DST-overlap wall times on the transition Sundays are included as real instants."""
    a = et(start).tz_convert(UTC)
    b = et(end).tz_convert(UTC)
    return [t.tz_convert(TZ) for t in pd.date_range(a, b, freq=f"{step_min}min")]


SWEEP_WINDOWS = [
    ("2024-03-07 00:00", "2024-03-12 23:59"),   # spring forward
    ("2024-10-31 00:00", "2024-11-05 23:59"),   # fall back
    ("2024-11-27 00:00", "2024-12-03 23:59"),   # Thanksgiving + 11-29 early close
    ("2024-12-23 00:00", "2024-12-27 23:59"),   # Christmas Eve early close + holiday
    ("2019-07-02 00:00", "2019-07-08 23:59"),   # July 3 early close + July 4
]


@pytest.mark.parametrize("storage_tz", [UTC, None], ids=str)
@pytest.mark.parametrize("w_start, w_end", SWEEP_WINDOWS)
def test_A_sweep_fill_invariants_and_earliest_fill_lower_bound(daily, storage_tz, w_start, w_end):
    """For every info time in the window: fill_ts >= info_ts, fill_ts in ET, the fill bar's open is
    inside its session [open, close) (so never at/after an early close), and the engine's
    calendar-only `_earliest_fill_session` (used by the dev short-circuit) is <= the real fill
    session. When a qualifying bar exists (full RTH tape), the two agree exactly unless the info
    falls in the last minute before the close."""
    sessions = cal.trading_days(pd.Timestamp(w_start).normalize() - pd.Timedelta(days=1),
                                pd.Timestamp(w_end).normalize() + pd.Timedelta(days=6))
    ps = PriceStore(daily=daily, minute={"AAA": bars_for(sessions, tz_out=storage_tz)})
    for info in _sweep_infos(w_start, w_end):
        px, fill_ts, src_ = ps.entry_price("AAA", info)
        assert fill_ts >= info, (info, fill_ts)
        assert str(fill_ts.tz) == TZ
        d = pd.Timestamp(fill_ts.date())
        o, c = cal.session_open_close(d)
        assert o <= fill_ts < c, (info, fill_ts, c)
        earliest = engine_mod._earliest_fill_session(info)
        assert earliest <= d, (info, earliest, d)
        if src_ == "1m":
            assert earliest == d, (info, earliest, d)


def test_A_engine_end_to_end_utc_bars_across_fall_back(daily):
    """Full engine run with UTC-stored bars for BOTH legs over the 2024 fall-back weekend: the trade
    enters Monday 09:30 ET (14:30 UTC), d0/entry_ts are ET dates, and the gross return is the hand
    value close(d1)/fill - 1 per leg (adj_close == close in the fixture)."""
    days = ["2024-11-01", "2024-11-04", "2024-11-05"]
    minute = {"AAA": bars_for(days, tz_out=UTC), "BBB": bars_for(days, tz_out=UTC)}
    ps = PriceStore(daily=daily, minute=minute)
    legs = LegSpec(long_basket=["AAA"], hedge=["BBB"], hedge_mode="dollar")
    t = Trade("A", "2024-09", et("2024-11-01 17:00"), ("hold_days", 1), weight=-1.5)
    res = run_trades([t], legs, ps, CostModel.zero(), sample="dev")
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == ""
    assert row["entry_ts"] == et("2024-11-04 09:30") and str(row["entry_ts"].tz) == TZ
    assert row["d0"] == pd.Timestamp("2024-11-04") and row["d1"] == pd.Timestamp("2024-11-05")
    dd = daily.set_index(["ticker", "date"])
    ra = dd.loc[("AAA", pd.Timestamp("2024-11-05")), "close"] / 100.0 - 1.0
    rb = dd.loc[("BBB", pd.Timestamp("2024-11-05")), "close"] / 100.0 - 1.0
    assert row["gross_ret"] == pytest.approx(-1.0 * (ra - rb), abs=1e-12)


# ====================================================================================== B. EARLY_CLOSES

def _mcal_in_range():
    """pandas_market_calendars' own NYSE schedule over EARLY_CLOSES_RANGE, opens/closes in ET."""
    start, end = cal.EARLY_CLOSES_RANGE
    s = mcal.get_calendar("NYSE").schedule(start_date=start, end_date=end)
    return s["market_open"].dt.tz_convert(TZ), s["market_close"].dt.tz_convert(TZ)


def test_B_table_well_formed_and_inside_range():
    start, end = cal.EARLY_CLOSES_RANGE
    assert (start, end) == (pd.Timestamp("2015-01-01"), pd.Timestamp("2026-12-31"))
    keys = list(cal.EARLY_CLOSES)
    assert keys == sorted(keys) and len(set(keys)) == len(keys)
    for k, v in cal.EARLY_CLOSES.items():
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", k), k
        assert re.fullmatch(r"\d{2}:\d{2}", v), v
        d = pd.Timestamp(k)
        assert start <= d <= end, k
        assert cal.is_trading_day(d), f"{k} is in EARLY_CLOSES but is not an NYSE session"


def test_B_table_equals_pandas_market_calendars_both_directions_with_times():
    """Every in-range session whose library close is not 16:00 is in the table with that exact
    HH:MM, and every table entry is such a session -- no missing and no extra dates."""
    _, closes = _mcal_in_range()
    lib = {d.strftime("%Y-%m-%d"): c.strftime("%H:%M") for d, c in closes.items()
           if (c.hour, c.minute) != (16, 0)}
    assert lib == dict(cal.EARLY_CLOSES)
    assert len(lib) == 25


def test_B_table_equals_independent_rule_based_list():
    """NYSE rule (2015-2026): 13:00 close on the day after Thanksgiving (always a Friday session),
    and on July 3 / December 24 whenever that day is itself a session (when it is a Friday it is
    the observed holiday instead). Built from the calendar's own sessions, not from the table."""
    expected = {}
    for y in range(2015, 2027):
        nov = pd.date_range(f"{y}-11-01", f"{y}-11-30")
        thanksgiving = nov[nov.dayofweek == 3][3]                      # 4th Thursday
        expected[(thanksgiving + pd.Timedelta(days=1)).strftime("%Y-%m-%d")] = "13:00"
        for md in ("07-03", "12-24"):
            d = pd.Timestamp(f"{y}-{md}")
            if cal.is_trading_day(d):
                expected[d.strftime("%Y-%m-%d")] = "13:00"
    assert expected == dict(cal.EARLY_CLOSES)


def test_B_every_in_range_session_close_matches_table_and_library_and_open_untouched():
    """Full sweep of ~3000 sessions: session_open_close == (library open, table close or 16:00), and
    that equals the library's close too (they cannot have drifted apart anywhere in range)."""
    opens, closes = _mcal_in_range()
    for d in opens.index:
        o, c = cal.session_open_close(d)
        key = d.strftime("%Y-%m-%d")
        hh, mm = map(int, cal.EARLY_CLOSES.get(key, "16:00").split(":"))
        assert (c.hour, c.minute) == (hh, mm), key
        assert c == closes.loc[d], key
        assert o == opens.loc[d] and (o.hour, o.minute) == (9, 30), key
        assert str(o.tz) == TZ and str(c.tz) == TZ


@pytest.mark.parametrize("d, hhmm", [
    ("2014-07-03", (13, 0)), ("2014-11-28", (13, 0)), ("2014-12-24", (13, 0)),   # before the range
    ("2014-12-31", (16, 0)), ("2015-01-02", (16, 0)),                            # around range start
    ("2026-12-31", (16, 0)), ("2027-11-26", (13, 0)), ("2027-11-24", (16, 0)),   # range end / after
])
def test_B_outside_and_at_range_edges(d, hhmm):
    _, c = cal.session_open_close(d)
    assert (c.hour, c.minute) == hhmm


def test_B_table_is_authoritative_fake_early_close_drives_prices_and_engine(daily, monkeypatch):
    """Add a FAKE 12:00 early close on an ordinary session (2024-06-14) the library knows nothing
    about: session_open_close must report 12:00, PriceStore must refuse a 12:00 bar flagged rth, and
    the engine's earliest-fill rule must move an info time of 12:30 to the next session -- all three
    read the one table."""
    monkeypatch.setitem(cal.EARLY_CLOSES, "2024-06-14", "12:00")
    _, c = cal.session_open_close("2024-06-14")
    assert (c.hour, c.minute) == (12, 0)

    m = pd.concat([rth_bars("2024-06-14", tz_out=UTC, extra_post_close_minutes=240),   # bars to 15:59 flagged rth
                   rth_bars("2024-06-17", tz_out=UTC)], ignore_index=True)
    assert (m["ts"].dt.tz_convert(TZ).dt.strftime("%H:%M") == "12:00").any()
    ps = PriceStore(daily=daily, minute={"AAA": m})
    _, fill_ts, src_ = ps.entry_price("AAA", et("2024-06-14 11:59:30"))
    assert fill_ts < et("2024-06-14 12:00") or fill_ts.date() > pd.Timestamp("2024-06-14").date()
    assert (src_, fill_ts) == ("daily_open", et("2024-06-17 09:30"))
    assert engine_mod._earliest_fill_session(et("2024-06-14 12:30")) == pd.Timestamp("2024-06-17")
    assert engine_mod._earliest_fill_session(et("2024-06-14 11:30")) == pd.Timestamp("2024-06-14")


def test_B_table_is_authoritative_removed_early_close_allows_afternoon_fill(daily, monkeypatch):
    """Remove the real 2023-11-24 early close: the table now says 16:00, so a 14:00 bar is a valid
    fill and the earliest-fill rule keeps the same session for a 14:00 info time."""
    monkeypatch.delitem(cal.EARLY_CLOSES, "2023-11-24")
    _, c = cal.session_open_close("2023-11-24")
    assert (c.hour, c.minute) == (16, 0)
    ps = PriceStore(daily=daily, minute={"AAA": bars_for(["2023-11-24"], tz_out=UTC)})
    _, fill_ts, src_ = ps.entry_price("AAA", et("2023-11-24 14:00"))
    assert (src_, fill_ts) == ("1m", et("2023-11-24 14:00"))
    assert engine_mod._earliest_fill_session(et("2023-11-24 14:00")) == pd.Timestamp("2023-11-24")


@pytest.mark.parametrize("day", sorted(cal.EARLY_CLOSES))
def test_B_every_early_close_fill_and_earliest_rule_agree(daily_2015, day):
    """On every table date, with London-stored bars carrying a clock-based rth flag to 15:59: info
    at 12:59 fills the 12:59 bar; info at 12:59:30 or 13:00 never fills that session (daily-open
    fallback on the next session), and _earliest_fill_session says the same session split."""
    nxt = cal.next_trading_day(day)
    m = pd.concat([rth_bars(day, tz_out="Europe/London", extra_post_close_minutes=180),
                   rth_bars(nxt, tz_out="Europe/London")], ignore_index=True)
    ps = PriceStore(daily=daily_2015, minute={"AAA": m})
    _, f1, s1 = ps.entry_price("AAA", et(f"{day} 12:59"))
    assert (s1, f1) == ("1m", et(f"{day} 12:59"))
    for info in (et(f"{day} 12:59:30"), et(f"{day} 13:00")):
        _, f2, s2 = ps.entry_price("AAA", info)
        assert pd.Timestamp(f2.date()) == nxt and f2 == cal.session_open_close(nxt)[0], (info, f2)
    assert engine_mod._earliest_fill_session(et(f"{day} 12:59:59")) == pd.Timestamp(day)
    assert engine_mod._earliest_fill_session(et(f"{day} 13:00")) == nxt


# ====================================================================================== C. metrics

@pytest.fixture(scope="module")
def return_series():
    rng = np.random.default_rng(11)
    idx = pd.bdate_range("2019-01-01", periods=750)
    r = pd.Series(rng.normal(4e-4, 1e-2, len(idx)), index=idx)
    r[rng.random(len(idx)) < 0.4] = 0.0                     # flat days, like an engine daily table
    tr = pd.Series(rng.normal(3e-3, 2e-2, 40), index=pd.bdate_range("2019-02-01", periods=40, freq="15B"))
    return r, tr


SCALE_KEYS = ("sharpe", "trade_t_stat", "trade_sharpe_ann", "hit_rate", "exposure_share", "n_trades")


@pytest.mark.parametrize("c", list(np.logspace(-11, 6, 18)) + [3.0, 1 / 3, 7.77e-9])
def test_C_summarize_scale_invariant(return_series, c):
    r, tr = return_series
    base = metrics.summarize(r, tr)
    s = metrics.summarize(c * r, c * tr)
    for k in SCALE_KEYS:
        assert np.isfinite(s[k]), (c, k, s[k])
        assert s[k] == pytest.approx(base[k], rel=1e-12, abs=0), (c, k)
    assert metrics.newey_west_t(c * r) == pytest.approx(metrics.newey_west_t(r), rel=1e-12)
    # ann_return / ann_vol scale linearly with c.
    assert s["ann_return"] == pytest.approx(c * base["ann_return"], rel=1e-12)
    assert s["ann_vol"] == pytest.approx(c * base["ann_vol"], rel=1e-12)


@pytest.mark.parametrize("k", [-36, -20, -1, 1, 10, 19])
def test_C_summarize_power_of_two_scale_is_bit_identical(return_series, k):
    """Multiplying by 2**k is exact in floating point, so every scale-free statistic must be the
    SAME float, not merely close."""
    r, tr = return_series
    c = 2.0 ** k
    base, s = metrics.summarize(r, tr), metrics.summarize(c * r, c * tr)
    for key in ("sharpe", "trade_t_stat", "trade_sharpe_ann"):
        assert s[key] == base[key], (k, key)
    assert metrics.newey_west_t(c * r) == metrics.newey_west_t(r)


def test_C_negative_scale_flips_sign(return_series):
    r, tr = return_series
    base, s = metrics.summarize(r, tr), metrics.summarize(-r, -tr)
    assert s["sharpe"] == -base["sharpe"] and s["trade_t_stat"] == -base["trade_t_stat"]
    assert metrics.newey_west_t(-r) == pytest.approx(-metrics.newey_west_t(r), rel=1e-12)


@pytest.mark.parametrize("c", [1e-11, 1e-6, 1e-3, 1.0, 1e3, 1e6])
@pytest.mark.parametrize("v", [0.001, 0.1, 1 / 3, 7e-5])
def test_C_constant_series_is_degenerate_at_every_scale(c, v):
    k = pd.Series(np.full(300, v * c), index=pd.bdate_range("2020-01-01", periods=300))
    t = pd.Series(np.full(25, v * c))
    s = metrics.summarize(k, t)
    assert np.isnan(s["sharpe"]) and np.isnan(s["trade_t_stat"]) and np.isnan(s["trade_sharpe_ann"])
    assert np.isnan(metrics.newey_west_t(k))


def test_C_engine_gross_sharpe_independent_of_base_notional(xc_data):
    """With zero costs the engine's per-trade and daily RETURNS (P&L / base_notional) must not
    depend on base_notional, so neither does the Sharpe."""
    daily_df, trades = xc_data
    legs = LegSpec(["MGM", "WYNN"], ["RRR", "BYD"], "dollar")
    ps = PriceStore(daily=daily_df, minute={})
    ref = run_trades(trades, legs, ps, CostModel.zero(), base_notional=1e6)
    ref_s = metrics.summarize(ref.daily["gross_ret"], ref.trades["gross_ret"])
    for bn in (1.0, 123.45, 1e3, 1e9, 1e12):
        res = run_trades(trades, legs, ps, CostModel.zero(), base_notional=bn)
        np.testing.assert_allclose(res.trades["gross_ret"], ref.trades["gross_ret"], rtol=1e-12, atol=1e-15)
        s = metrics.summarize(res.daily["gross_ret"], res.trades["gross_ret"])
        assert s["sharpe"] == pytest.approx(ref_s["sharpe"], rel=1e-12)
        assert s["trade_t_stat"] == pytest.approx(ref_s["trade_t_stat"], rel=1e-12)


# ====================================================================================== D. backtrader

XC_SYMS = ["MGM", "WYNN", "RRR", "BYD", "SPY"]


def _xc_daily():
    """Correlated random walks (so a beta hedge is a real number, not ~0), opens that GAP away from
    the previous close (so open(d0) vs close(d0-1) mistakes show), adj_close == close (the
    cross-check's documented requirement: backtrader only sees unadjusted bars)."""
    days = cal.trading_days("2018-06-01", "2024-06-28")
    rng = np.random.default_rng(2026)
    mkt = rng.normal(3e-4, 0.011, len(days))
    start = {"MGM": 40.0, "WYNN": 95.0, "RRR": 45.0, "BYD": 60.0, "SPY": 280.0}
    beta = {"MGM": 1.4, "WYNN": 1.6, "RRR": 1.2, "BYD": 1.1, "SPY": 1.0}
    frames = []
    for sym in XC_SYMS:
        rets = beta[sym] * mkt + rng.normal(0, 0.012, len(days))
        close = start[sym] * np.cumprod(1 + rets)
        gap = rng.normal(0, 0.006, len(days))
        open_ = np.r_[start[sym], close[:-1]] * (1 + gap)
        vol = rng.integers(1_000_000, 4_000_000, len(days)).astype(float)
        frames.append(pd.DataFrame({
            "date": days, "ticker": sym, "open": open_,
            "high": np.maximum(open_, close) * 1.003, "low": np.minimum(open_, close) * 0.997,
            "close": close, "adj_close": close, "volume": vol, "dollar_volume": vol * close,
        }))
    return pd.concat(frames, ignore_index=True)


def _xc_trades():
    """30 monthly trades 2019-2023 with alternating signs/sizes and a rotating mix of info-time
    shapes, plus 9 hand-picked calendar edge cases (early closes, DST Fridays, a Monday holiday,
    a UTC-stamped info time, a close_on that lands on a holiday)."""
    rng = np.random.default_rng(5)
    trades = []
    sizes = [0.5, -1.25, 2.0, -0.3, 1.0, -2.0, 0.75, -0.9]
    months = pd.period_range("2019-01", "2023-12", freq="2M")
    shapes = ["17:00", "08:00", "11:15", "utc_23:30"]
    for i, p in enumerate(months):
        d = cal.next_trading_day(pd.Timestamp(year=p.year, month=p.month, day=20), include_self=True)
        shape = shapes[i % len(shapes)]
        if shape.startswith("utc_"):
            info = pd.Timestamp(f"{d.date()} {shape[4:]}", tz=UTC)        # = 18:30/19:30 ET, after the close
        else:
            info = et(f"{d.date()} {shape}")
        exit_rule = ("hold_days", int(rng.integers(1, 8))) if i % 2 else \
            ("close_on", d + pd.Timedelta(days=int(rng.integers(6, 15))))
        trades.append(Trade("X", str(p)[:7], info, exit_rule, weight=sizes[i % len(sizes)]))
    edge = [
        (et("2019-11-29 13:30"), ("hold_days", 3), -1.0),    # after the early close -> 12-02
        (et("2019-12-24 12:59"), ("close_on", "2019-12-28"), 1.0),   # intraday, fallback -> 12-26; Saturday exit rolls to 12-30
        (et("2020-03-06 17:00"), ("hold_days", 2), 1.5),     # Friday before spring-forward
        (et("2020-10-30 17:00"), ("hold_days", 4), -0.5),    # Friday before fall-back
        (et("2021-07-02 17:00"), ("hold_days", 1), 1.0),     # July 5 observed holiday -> 07-06
        (et("2023-07-03 13:05"), ("hold_days", 2), -1.0),    # after the early close -> 07-05
        (et("2022-11-25 12:00"), ("close_on", "2022-12-02"), 0.8),   # intraday on early close -> 11-28
        (pd.Timestamp("2021-03-15 03:30", tz=UTC), ("hold_days", 3), -1.2),   # 23:30 ET Sunday -> Monday 3-15
        (et("2024-01-15 10:00"), ("hold_days", 2), 1.0),     # MLK holiday -> 01-16
    ]
    for j, (info, ex, w) in enumerate(edge):
        trades.append(Trade("E", f"edge{j}", info, ex, weight=w))
    return trades


EDGE_D0 = {"edge0": "2019-12-02", "edge1": "2019-12-26", "edge2": "2020-03-09", "edge3": "2020-11-02",
           "edge4": "2021-07-06", "edge5": "2023-07-05", "edge6": "2022-11-28", "edge7": "2021-03-15",
           "edge8": "2024-01-16"}


@pytest.fixture(scope="module")
def xc_data():
    return _xc_daily(), _xc_trades()


@pytest.mark.parametrize("hedge_mode", ["dollar", "beta", "none"])
def test_D_backtrader_crosscheck_30plus_trades_incl_shorts(xc_data, hedge_mode):
    daily_df, trades = xc_data
    legs = LegSpec(["MGM", "WYNN"], ["RRR", "BYD", "SPY"] if hedge_mode == "beta" else ["RRR", "BYD"], hedge_mode)
    assert len(trades) >= 24 and sum(t.weight < 0 for t in trades) >= 12

    # Engine run exactly as crosscheck_trades runs it -- nothing may be skipped, or the
    # cross-check would silently compare fewer trades.
    res = run_trades(trades, legs, PriceStore(daily=daily_df, minute={}), CostModel.zero(), sample="dev")
    assert res.skip_counts == {}, res.skip_counts
    assert (res.trades["fill_source"] == "daily_open").all()
    by_month = res.trades.set_index("signal_month")
    for m, d0 in EDGE_D0.items():
        assert by_month.loc[m, "d0"] == pd.Timestamp(d0), (m, by_month.loc[m, "d0"])
        assert by_month.loc[m, "entry_ts"] >= by_month.loc[m, "info_ts"]
    assert by_month.loc["edge1", "d1"] == pd.Timestamp("2019-12-30")      # close_on a Saturday rolls forward
    if hedge_mode == "beta":
        hr = res.trades["hedge_ratio"]
        assert (hr > 0.3).all() and (hr < 3).all(), hr.describe()   # a real beta, not the 0.0 "no history" fallback

    xc = crosscheck_trades(trades, legs, daily_df, sample="dev")
    assert xc["n_trades"] == len(trades)
    n_hedge = 0 if hedge_mode == "none" else len(legs.hedge)
    assert xc["n_legs"] == len(trades) * (2 + n_hedge)
    assert (xc["per_trade"]["weight"] < 0).sum() >= 12
    assert xc["max_abs_diff"] < 1e-6, xc["per_trade"].sort_values("abs_diff").tail()

    # Third, plain-python reference with no backtrader and no engine code: per leg
    # close(d1)/open(d0) - 1, basket equal-weight, hedge opposite side * hedge_ratio.
    px = daily_df.set_index(["ticker", "date"])
    hedge_syms = [] if hedge_mode == "none" else legs.hedge
    for _, row in res.trades.iterrows():
        side = 1.0 if row["weight"] > 0 else -1.0
        leg = {s: px.loc[(s, row["d1"]), "close"] / px.loc[(s, row["d0"]), "open"] - 1 for s in legs.long_basket + hedge_syms}
        ref = side * np.mean([leg[s] for s in legs.long_basket])
        if hedge_syms:
            ref -= side * row["hedge_ratio"] * np.mean([leg[s] for s in hedge_syms])
        assert row["gross_ret"] == pytest.approx(ref, abs=1e-12), row["signal_month"]


def test_D_crosscheck_flags_a_planted_engine_disagreement(xc_data, monkeypatch):
    """Sanity: the cross-check is not vacuous -- perturb the engine's adj_close path (which the
    engine uses for days after d0 but backtrader never sees) and it must report > 1e-6."""
    daily_df, trades = xc_data
    bad = daily_df.copy()
    bad.loc[bad["ticker"] == "WYNN", "adj_close"] *= np.linspace(1.0, 1.05, int((bad["ticker"] == "WYNN").sum()))
    legs = LegSpec(["MGM", "WYNN"], ["RRR", "BYD"], "dollar")
    xc = crosscheck_trades(trades, legs, bad, sample="dev")
    assert xc["max_abs_diff"] > 1e-6


# ====================================================================================== E. round-6 diff probes

def test_E_missing_data_inside_window_skips_whole_trade_with_no_partial_pnl(daily):
    """Round-6 rule: a hole in one leg's daily bars inside d0..d1 skips the trade
    ('missing_price_data') and leaves NOTHING in the daily table (no partial leg P&L), while
    an unaffected trade in the same run still books normally."""
    d = daily.copy()
    d = d.loc[~((d["ticker"] == "BBB") & (d["date"] == pd.Timestamp("2024-03-13")))]   # hole mid-window
    ps = PriceStore(daily=d, minute={})
    legs = LegSpec(["AAA"], ["BBB"], "dollar")
    bad = Trade("A", "2024-01", et("2024-03-08 17:00"), ("hold_days", 4), 1.0)       # 03-11 .. 03-15
    good = Trade("A", "2024-02", et("2024-04-05 17:00"), ("hold_days", 2), -1.0)
    res = run_trades([bad, good], legs, ps, CostModel(), sample="dev")
    assert list(res.trades["skipped_reason"]) == ["missing_price_data", ""]
    assert res.skip_counts == {"missing_price_data": 1}
    assert res.daily.index.min() == pd.Timestamp("2024-04-08")         # only the good trade's window
    assert not (res.daily.index <= pd.Timestamp("2024-03-15")).any()


def test_E_exit_beyond_data_on_early_close_exit(daily):
    """A leg whose data ends on the early close 2024-11-29 while the trade exits 2024-12-02 ->
    'exit_beyond_data' (it has a bar on d0, last bar in [d0, d1))."""
    d = daily.loc[~((daily["ticker"] == "BBB") & (daily["date"] > pd.Timestamp("2024-11-29")))]
    ps = PriceStore(daily=d, minute={})
    legs = LegSpec(["AAA"], ["BBB"], "dollar")
    t = Trade("A", "2024-10", et("2024-11-26 17:00"), ("close_on", "2024-12-02"), 1.0)
    res = run_trades([t], legs, ps, CostModel.zero(), sample="dev")
    assert res.trades["skipped_reason"].tolist() == ["exit_beyond_data"]
    assert len(res.daily) == 0


@pytest.mark.xfail(strict=True, reason=(
    "Non-blocking label nit (round-6 diff): engine._missing_data_reason labels a leg 'exit_beyond_data' "
    "whenever its LAST bar is in [d0, d1), without checking it has a bar ON d0 as the docstring / "
    "ENGINE_SPEC note 10(c) say. A leg with no bar on d0 whose data ends before d1 is reported as "
    "'exit_beyond_data' instead of 'missing_price_data'. The trade is still skipped (no P&L), so only "
    "the reason text is wrong."))
def test_E_hole_on_d0_with_data_ending_before_d1_is_missing_price_data(daily):
    d = daily.copy()
    drop = (d["ticker"] == "BBB") & ((d["date"] == pd.Timestamp("2024-03-11")) | (d["date"] > pd.Timestamp("2024-03-12")))
    d = d.loc[~drop]
    # Both legs fill on 03-11 via 1-minute bars (so BBB's missing DAILY bar on d0 is only hit when marking).
    minute = {"AAA": bars_for(["2024-03-11"]), "BBB": bars_for(["2024-03-11"])}
    ps = PriceStore(daily=d, minute=minute)
    legs = LegSpec(["AAA"], ["BBB"], "dollar")
    t = Trade("A", "2024-01", et("2024-03-08 17:00"), ("hold_days", 3), 1.0)        # d1 = 03-14
    res = run_trades([t], legs, ps, CostModel.zero(), sample="dev")
    assert res.trades["skipped_reason"].tolist() == ["missing_price_data"]


@pytest.mark.xfail(strict=True, raises=ValueError, reason=(
    "Non-blocking (DST input robustness): prices._minute_rth calls pd.to_datetime(raw['ts']) without "
    "utc=True, so a ts column of ISO STRINGS carrying their own UTC offsets that span a DST change "
    "(e.g. a CSV round-trip of ET bars: '...-05:00' and '...-04:00') raises 'Mixed timezones "
    "detected' under pandas 3 instead of loading. Loud, not silent; the real parquet files are "
    "tz-aware datetimes so production is unaffected."))
def test_E_string_ts_with_mixed_dst_offsets_loads(daily):
    m = bars_for(["2024-03-08", "2024-03-11"], tz_out=TZ)
    m = m.assign(ts=m["ts"].astype(str))          # '2024-03-08 09:30:00-05:00', '2024-03-11 09:30:00-04:00'
    ps = PriceStore(daily=daily, minute={"AAA": m})
    assert ps.entry_price("AAA", et("2024-03-08 17:00"))[1:] == (et("2024-03-11 09:30"), "1m")


def test_E_string_ts_single_offset_utc_loads(daily):
    """The same string input all in UTC (one offset) does load, and lands on the ET 09:30 bar."""
    m = bars_for(["2024-03-08", "2024-03-11"], tz_out=UTC)
    m = m.assign(ts=m["ts"].astype(str))
    ps = PriceStore(daily=daily, minute={"AAA": m})
    assert ps.entry_price("AAA", et("2024-03-08 17:00"))[1:] == (et("2024-03-11 09:30"), "1m")


@pytest.mark.xfail(strict=True, reason=(
    "Non-blocking (pre-existing, interacts with the round-6 'missing data -> skip' rule): "
    "PriceStore._daily_open_fallback rolls forward over data gaps with NO limit, so when every leg's "
    "daily data starts after the info date, every leg 'fills' at the first bar years later (same "
    "session, same source -> not a leg_fill_mismatch) and a hold_days trade completes "
    "years late instead of being skipped as missing_price_data."))
def test_E_daily_open_fallback_does_not_fill_years_after_the_info_time(daily):
    # `daily` starts 2018-06-01; the information is from 2015-11-27.
    ps = PriceStore(daily=daily, minute={})
    legs = LegSpec(["AAA"], ["BBB"], "dollar")
    t = Trade("A", "2015-10", et("2015-11-27 17:00"), ("hold_days", 3), 1.0)
    res = run_trades([t], legs, ps, CostModel.zero(), sample="dev")
    row = res.trades.iloc[0]
    assert row["skipped_reason"] == "missing_price_data", (row["skipped_reason"], row["d0"])
