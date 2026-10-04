"""
calendar.py — NYSE trading-calendar helpers shared across the engine.

Everything here is a thin, cached wrapper around `pandas_market_calendars` so that
looking up sessions, rolling dates forward/back, and getting session open/close
times (including early closes like the day after Thanksgiving) is fast and
consistent everywhere in the codebase.

Dates in this module are plain (tz-naive) `pd.Timestamp`s normalized to midnight.
Session open/close times are tz-aware, in `config.TZ` (America/New_York).
"""
import pandas as pd
import pandas_market_calendars as mcal

from src.config import *  # noqa: F403 -- project convention; gives us TZ

_NYSE = mcal.get_calendar("NYSE")

# ---------------------------------------------------------------------------------------------
# OWNER DECISION #2 (notes/ENGINE_SPEC.md "OWNER DECISIONS"): hard-code NYSE early closes (1:00pm
# ET) instead of trusting only the pandas_market_calendars library at runtime -- this is the
# project's own documented record of "which days close early," with a citation, that a library
# upgrade/bug can't silently change out from under the engine. A test
# (tests/test_engine_calendar.py) cross-checks every entry here against pandas_market_calendars.
#
# Source (citation, per owner decision #2): NYSE Holidays & Trading Hours,
#   https://www.nyse.com/markets/hours-calendars
# and the NYSE Rule 7.2 / early-closing schedule it links to. Early closes in the 2015-2026 NYSE
# calendar are: the day after Thanksgiving, Christmas Eve (when it's a trading day, i.e. not a
# weekend), and July 3rd (when it is itself a trading day -- some years July 4th's observed
# holiday falls on July 3rd instead, in which case there is no early close that year). All of
# them close at 1:00 PM (13:00) ET; the regular session open (9:30 ET) is unchanged.
#
# Dict: "YYYY-MM-DD" (the session date) -> "HH:MM" (ET close time). Looked up in
# session_open_close() below; PriceStore then refuses to fill on any bar at/after that close.
EARLY_CLOSES = {
    "2015-11-27": "13:00",  # day after Thanksgiving
    "2015-12-24": "13:00",  # Christmas Eve
    "2016-11-25": "13:00",
    "2017-07-03": "13:00",
    "2017-11-24": "13:00",
    "2018-07-03": "13:00",
    "2018-11-23": "13:00",
    "2018-12-24": "13:00",
    "2019-07-03": "13:00",
    "2019-11-29": "13:00",
    "2019-12-24": "13:00",
    "2020-11-27": "13:00",
    "2020-12-24": "13:00",
    "2021-11-26": "13:00",
    "2022-11-25": "13:00",
    "2023-07-03": "13:00",
    "2023-11-24": "13:00",
    "2024-07-03": "13:00",
    "2024-11-29": "13:00",
    "2024-12-24": "13:00",
    "2025-07-03": "13:00",
    "2025-11-28": "13:00",
    "2025-12-24": "13:00",
    "2026-11-27": "13:00",
    "2026-12-24": "13:00",
}
# Range this hard-coded table is meant to cover (owner decision #2: "2015-01-01..2026-12-31").
# INSIDE this range the table is authoritative, in both directions: a session listed above closes
# at the listed time, and a session NOT listed closes at the regular 16:00 ET -- by this explicit
# rule, not by asking pandas_market_calendars (see session_open_close below). Outside this range
# we simply trust pandas_market_calendars' own close time -- there is nothing to override because
# we have no hard-coded record for those years.
EARLY_CLOSES_RANGE = (pd.Timestamp("2015-01-01"), pd.Timestamp("2026-12-31"))
_REGULAR_CLOSE = "16:00"   # NYSE regular-session close (ET), used for every in-range date not in the table

# Cached schedule covering a wide span so normal lookups never have to rebuild it.
# Extended automatically (see _ensure_range) if a query ever falls outside it.
_CACHE_START = pd.Timestamp("1990-01-01")
_CACHE_END = pd.Timestamp("2035-12-31")
_schedule = None  # DataFrame indexed by session date, columns market_open/market_close (tz-aware UTC)


def _get_schedule() -> pd.DataFrame:
    """Build (once) and return the cached NYSE schedule."""
    global _schedule
    if _schedule is None:
        _schedule = _NYSE.schedule(start_date=_CACHE_START, end_date=_CACHE_END)
    return _schedule


def _ensure_range(start, end) -> None:
    """Rebuild the cache if [start, end] falls outside what's cached (keeps normal use fast)."""
    global _schedule, _CACHE_START, _CACHE_END
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    if start < _CACHE_START or end > _CACHE_END:
        _CACHE_START = min(_CACHE_START, start - pd.Timedelta(days=10))
        _CACHE_END = max(_CACHE_END, end + pd.Timedelta(days=10))
        _schedule = _NYSE.schedule(start_date=_CACHE_START, end_date=_CACHE_END)


def trading_days(start, end) -> pd.DatetimeIndex:
    """NYSE sessions between start and end (inclusive), as naive (tz-less) dates."""
    start = pd.Timestamp(start).normalize()
    end = pd.Timestamp(end).normalize()
    _ensure_range(start, end)
    idx = _get_schedule().index
    return pd.DatetimeIndex(idx[(idx >= start) & (idx <= end)])


def is_trading_day(d) -> bool:
    """True if d (any date-like) is an NYSE session."""
    d = pd.Timestamp(d).normalize()
    _ensure_range(d, d)
    return d in _get_schedule().index


def next_trading_day(d, include_self: bool = False) -> pd.Timestamp:
    """Roll d forward to the next NYSE session (or d itself if include_self and d is a session)."""
    d = pd.Timestamp(d).normalize()
    window = pd.Timedelta(days=30)
    _ensure_range(d, d + window)
    idx = _get_schedule().index
    pos = idx.searchsorted(d, side="left" if include_self else "right")
    while pos >= len(idx):
        window *= 2
        _ensure_range(_CACHE_START, d + window)
        idx = _get_schedule().index
        pos = idx.searchsorted(d, side="left" if include_self else "right")
    return pd.Timestamp(idx[pos])


def prev_trading_day(d, include_self: bool = False) -> pd.Timestamp:
    """Roll d back to the previous NYSE session (or d itself if include_self and d is a session)."""
    d = pd.Timestamp(d).normalize()
    window = pd.Timedelta(days=30)
    _ensure_range(d - window, d)
    idx = _get_schedule().index
    pos = idx.searchsorted(d, side="right" if include_self else "left") - 1
    while pos < 0:
        window *= 2
        _ensure_range(d - window, _CACHE_END)
        idx = _get_schedule().index
        pos = idx.searchsorted(d, side="right" if include_self else "left") - 1
    return pd.Timestamp(idx[pos])


def shift_trading_days(d, n: int) -> pd.Timestamp:
    """
    Move n NYSE sessions forward (n>0) or back (n<0) from d.
    d itself must be a session; if it isn't, it is first rolled forward to one (n=0 -> that session).
    """
    d0 = next_trading_day(d, include_self=True)
    window = pd.Timedelta(days=30) * (abs(n) + 1)
    if n >= 0:
        _ensure_range(d0, d0 + window)
    else:
        _ensure_range(d0 - window, d0)
    idx = _get_schedule().index
    pos = idx.get_loc(d0)
    target = pos + n
    while target < 0 or target >= len(idx):
        window *= 2
        if n >= 0:
            _ensure_range(_CACHE_START, d0 + window)
        else:
            _ensure_range(d0 - window, _CACHE_END)
        idx = _get_schedule().index
        pos = idx.get_loc(d0)
        target = pos + n
    return pd.Timestamp(idx[target])


def session_open_close(d) -> tuple[pd.Timestamp, pd.Timestamp]:
    """
    Tz-aware (America/New_York) (open, close) for session d.
    For any d inside EARLY_CLOSES_RANGE the close comes from this module's own hard-coded
    EARLY_CLOSES table (owner decision #2) and from nothing else: a listed date closes at the
    listed time (13:00 for the day after Thanksgiving, Christmas Eve, July 3rd), and a date that is
    NOT listed closes at the regular 16:00 by explicit rule -- pandas_market_calendars is not
    consulted for the close at all inside the range (the cross-check test in
    tests/test_engine_calendar.py keeps the table and the library in agreement). Outside that range
    we fall back to whatever pandas_market_calendars itself says.
    Raises ValueError if d is not an NYSE session.
    """
    d = pd.Timestamp(d).normalize()
    _ensure_range(d, d)
    sched = _get_schedule()
    if d not in sched.index:
        raise ValueError(f"{d.date()} is not an NYSE trading session")
    row = sched.loc[d]
    open_ts = row["market_open"].tz_convert(TZ)
    range_start, range_end = EARLY_CLOSES_RANGE
    if range_start <= d <= range_end:
        # Authoritative table (owner decision #2): listed -> that close; not listed -> regular close.
        hh, mm = EARLY_CLOSES.get(d.strftime("%Y-%m-%d"), _REGULAR_CLOSE).split(":")
        close_ts = pd.Timestamp(year=d.year, month=d.month, day=d.day, hour=int(hh), minute=int(mm), tz=TZ)
    else:
        close_ts = row["market_close"].tz_convert(TZ)
    return open_ts, close_ts
