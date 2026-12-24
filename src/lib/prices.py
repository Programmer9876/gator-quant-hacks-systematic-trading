"""
prices.py — PriceStore: one place to look up daily and 1-minute prices.

Accepts injected DataFrames (for tests / synthetic data) or, when not given, lazily
loads the project's standard files the first time they're actually needed:
  - daily:  data/ohlcv_daily.csv   (long format: date, ticker, open, high, low, close,
            adj_close, volume, dollar_volume)
  - minute: data/raw/databento/ohlcv-1m/<SYM>.parquet  (ts tz-aware ET, open, high, low,
            close, volume, rth)

Lookups are indexed by ticker/date (daily) and by a sorted ts index per symbol (minute,
searched with searchsorted) so repeated calls are fast.

pandas 3.0 note: copy-on-write is default here, so we always use .loc for in-place-looking
assignments instead of chained assignment.
"""
import numpy as np
import pandas as pd

from src.config import *  # noqa: F403 -- project convention; gives us DATA, RAW_DB, TZ
from src.lib.calendar import is_trading_day, next_trading_day, session_open_close, shift_trading_days, trading_days
from src.lib.rolling import _RollingCov, _RollingPrefix

_ENTRY_GAP_TOLERANCE = pd.Timedelta(minutes=30)
_FALLBACK_SESSIONS = 5      # the daily-open fallback steps over a hole in the data of at most this many sessions


class MissingPriceData(KeyError, ValueError):
    """The store has NO daily bar for the (symbol, session) it was asked about -- the symbol is
    unknown, its data ends too early, or that one session is a hole in its history.

    Raised by entry_price's daily-open fallback, close() and adj_close(). It is a LookupError
    (KeyError), which is what engine.run_trades catches to skip just that trade (owner decision #1's
    default, "trade doesn't go thru": skipped_reason "missing_price_data" / "exit_beyond_data"), or to
    close it at the last bar of a leg that stopped trading (exit_at "last_bar"),
    instead of killing the whole run; it also still IS a ValueError / KeyError for any caller that
    was catching those before. A bar that is PRESENT but blank (NaN price) is a different, louder
    problem and is not this error (the engine raises ValueError for it, round-4 fix)."""

    def __str__(self) -> str:            # KeyError.__str__ would wrap the message in quotes
        return str(self.args[0]) if self.args else ""


class PriceStore:
    def __init__(self, daily: pd.DataFrame | None = None, minute: dict[str, pd.DataFrame] | None = None,
                 actions: pd.DataFrame | None = None):
        # Raw inputs. None means "lazily load the standard file(s) the first time they're needed".
        self._daily_raw = daily
        self._daily_loaded = daily is not None
        self._minute_raw = minute          # dict given -> use only what's in it, no disk fallback
        self._minute_from_disk = minute is None  # nothing injected -> load per symbol from parquet
        self.actions = actions             # not used by the methods below; kept for future use

        self._daily_cache: dict[str, pd.DataFrame] = {}   # ticker -> df indexed by date
        self._minute_cache: dict[str, pd.DataFrame | None] = {}  # symbol -> RTH-only df indexed by ts, or None

        # OWNER DECISION #4a (notes/ENGINE_SPEC.md "OWNER DECISIONS"): O(1)-per-query rolling
        # windows for sigma/ADV/beta. Each symbol's (or symbol-pair's) prefix-sum structure is
        # built once, the first time it's actually needed, and cached here -- see
        # src/lib/rolling.py for what makes these O(1). Keyed by symbol (_prefix_cache) or by the
        # ordered (sym, bench) pair (_cov_cache).
        self._prefix_cache: dict[tuple[str, str], _RollingPrefix] = {}   # (symbol, column) -> _RollingPrefix
        self._cov_cache: dict[tuple[str, str], _RollingCov] = {}          # (symbol, bench) -> _RollingCov
        # (basket symbols tuple, hedge symbols tuple) -> _RollingCov of their equal-weight returns.
        # Used by engine._basket_hedge_beta for a MULTI-symbol basket and/or hedge (e.g. MGM+WYNN vs
        # SPY, or vs RRR+BYD) -- see _basket_cov_for below.
        self._basket_cov_cache: dict[tuple[tuple[str, ...], tuple[str, ...]], _RollingCov] = {}

    # ------------------------------------------------------------------ loading / indexing

    def _ensure_daily_loaded(self) -> None:
        if self._daily_loaded:
            return
        path = DATA / "ohlcv_daily.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"No daily prices injected and standard file not found: {path}"
            )
        self._daily_raw = pd.read_csv(path, parse_dates=["date"])
        self._daily_loaded = True

    def _daily_df(self, sym: str) -> pd.DataFrame:
        """Daily OHLCV for one ticker, indexed by normalized date, sorted ascending."""
        if sym not in self._daily_cache:
            self._ensure_daily_loaded()
            sub = self._daily_raw.loc[self._daily_raw["ticker"] == sym]
            # assign() builds a fresh 'date' column, so this works whether the injected column
            # holds real datetimes or "YYYY-MM-DD" strings. (`sub.loc[:, "date"] = ...` would try
            # to write datetimes INTO a string column, which pandas 3 refuses with a TypeError.)
            sub = sub.assign(date=pd.to_datetime(sub["date"]).dt.normalize())
            sub = sub.sort_values("date").set_index("date")
            # One row per (ticker, date), or fail loudly. A duplicated day would silently count as
            # TWO rows in every sigma/ADV/beta lookback window (plus a fake 0% return between the
            # copies), and the rolling structures' date->row dict (src/lib/rolling.py) can only
            # point at one of the copies. Real data/ohlcv_daily.csv has no duplicates; a build bug
            # that introduces one should stop the run, not quietly move every number.
            if sub.index.has_duplicates:
                dup_days = [str(d.date()) for d in sub.index[sub.index.duplicated()].unique()[:5]]
                raise ValueError(f"PriceStore: duplicate daily rows for {sym} on {dup_days} "
                                 f"(one row per ticker and date is required)")
            self._daily_cache[sym] = sub
        return self._daily_cache[sym]

    def _minute_rth(self, sym: str) -> pd.DataFrame | None:
        """RTH-only 1-minute bars for sym, indexed by ts (sorted), or None if none available."""
        if sym not in self._minute_cache:
            raw = None
            if self._minute_raw is not None:
                raw = self._minute_raw.get(sym)
            elif self._minute_from_disk:
                path = RAW_DB / "ohlcv-1m" / f"{sym}.parquet"
                if path.exists():
                    raw = pd.read_parquet(path)

            df = None
            if raw is not None and len(raw):
                ts = raw["ts"]
                if not pd.api.types.is_datetime64_any_dtype(ts):
                    # Texts of New York bars carry -05:00 and -04:00, which pandas reads only via UTC.
                    offset = ts.astype(str).str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$")
                    if offset.any() and not offset.all():
                        raise ValueError(f"PriceStore: some minute bars of {sym} have a UTC offset in ts and some have none")
                    ts = pd.to_datetime(ts, utc=bool(offset.any()))
                if ts.dt.tz is None:
                    ts = ts.dt.tz_localize(TZ)   # naive minute timestamps are ET wall time
                else:
                    ts = ts.dt.tz_convert(TZ)
                # assign() replaces the column outright with the ET-aware timestamps. (The old
                # `raw.loc[:, "ts"] = ts` cast the new values back into the column's EXISTING dtype
                # under pandas 3: a UTC-stored column stayed UTC, so fill_ts came back in UTC, and a
                # tz-naive column raised a TypeError.)
                raw = raw.assign(ts=ts)
                rth = raw.loc[raw["rth"].astype(bool)].sort_values("ts")
                if len(rth):
                    df = rth.set_index("ts", drop=False)
            self._minute_cache[sym] = df
        return self._minute_cache[sym]

    # ------------------------------------------------------------------ public API

    def _entry_target(self, ts) -> tuple:
        """(moment from which a 1-minute bar may fill, session of the daily-open fallback) for information
        that arrives at `ts` -- see entry_price."""
        ts = pd.Timestamp(ts)
        ts = ts.tz_localize(TZ) if ts.tz is None else ts.tz_convert(TZ)
        d = pd.Timestamp(ts.date())  # naive date, for calendar.py (which is tz-naive by convention)

        if is_trading_day(d):
            open_d, close_d = session_open_close(d)
            if ts < close_d:
                # Pre-market or during RTH. Pre-market ts is rolled up to this session's open (spec:
                # "if ts is outside RTH roll to next session 09:30" -- pre-market is outside RTH too),
                # so the 1m search can land on today's 09:30 bar. If ts is already past the open (a
                # genuine intraday info time), the search still starts from ts itself, but the
                # DAILY-OPEN FALLBACK must not resolve to today's already-elapsed open -- that would
                # be a look-ahead fill -- so the fallback-only session rolls to the next one.
                return max(ts, open_d), (d if ts <= open_d else next_trading_day(d, include_self=False))
        # After the close, or not a session: everything (search target AND fallback) is the next session.
        session = next_trading_day(d, include_self=False)
        return session_open_close(session)[0], session

    def _entry_bar(self, sym: str, target: pd.Timestamp):
        """Row number (in _minute_rth) of the 1-minute bar that fills an order waiting since `target`, or None."""
        rth = self._minute_rth(sym)
        if rth is None:
            return None
        idx = rth.index
        pos = idx.searchsorted(target, side="left")
        # Walk forward from the first bar >= target, within the gap tolerance, skipping any
        # bar that is mislabeled rth=True but actually falls AT OR AFTER its own session's
        # real close (e.g. an early-close day whose rth flag was set by clock time [09:30,
        # 16:00) instead of the NYSE calendar -- see src/step0g_databento.add_rth_flag). Such a
        # bar is a post-close print, never a valid fill, no matter how close it is to `target`.
        while pos < len(idx) and idx[pos] - target <= _ENTRY_GAP_TOLERANCE:
            bar_date = pd.Timestamp(idx[pos].date())
            if is_trading_day(bar_date) and idx[pos] >= session_open_close(bar_date)[1]:
                pos += 1
                continue
            return pos
        return None

    def _fallback_window(self, session_date: pd.Timestamp) -> pd.DatetimeIndex:
        """The sessions on whose daily open the fallback may fill."""
        return trading_days(session_date, shift_trading_days(session_date, _FALLBACK_SESSIONS))

    def entry_session(self, sym: str, ts: pd.Timestamp, last_day: pd.Timestamp):
        """The session on which entry_price(sym, ts) fills, or None if it finds no price. It reads no price, and it
        does not look at the data after `last_day`: a fill that is not possible up to that day gives the next session.
        So a development run can leave out a 2025 fill without having read it, and does not depend on whether the
        prices of 2025 are on the disk."""
        target, fallback = self._entry_target(ts)
        pos = self._entry_bar(sym, target)
        if pos is not None:
            return pd.Timestamp(self._minute_rth(sym).index[pos].date())
        days = self._daily_df(sym).index
        for session in self._fallback_window(fallback):
            if session > last_day or session in days:
                return session
        return None

    def entry_price(self, sym: str, ts: pd.Timestamp) -> tuple[float, pd.Timestamp, str]:
        """
        First RTH 1-minute bar with bar-open time >= ts -> that bar's OPEN.
        If ts falls outside RTH (pre-market, after the session close, or on a non-session day),
        the target is rolled up to a session's 09:30 ET open first (today's, if ts is pre-market
        on a trading day; otherwise the next session's).
        Falls back to a daily OPEN (source="daily_open") when there's no minute data at all for
        that symbol, or the nearest bar found is >30 minutes after the (possibly rolled) target
        time -- NEVER the current session's open once `target` itself is already past that
        session's open (that would be a fill stamped before the information was public): in that
        case the fallback rolls forward to the NEXT session's open instead. If the daily bar of that
        session is missing it takes the next one within _FALLBACK_SESSIONS sessions.
        Returns (price, fill_ts, source) with source in {"1m", "daily_open"}.
        """
        target, fallback_session = self._entry_target(ts)
        pos = self._entry_bar(sym, target)
        if pos is not None:
            rth = self._minute_rth(sym)
            return float(rth["open"].iloc[pos]), rth.index[pos], "1m"
        return self._daily_open_fallback(sym, fallback_session)

    def _daily_open_fallback(self, sym: str, session_date: pd.Timestamp) -> tuple[float, pd.Timestamp, str]:
        """Next available daily OPEN on/after session_date. It steps over a hole of a few sessions, not over years:
        a stock whose prices start in 2018 does not fill information of 2015."""
        df = self._daily_df(sym)
        last = self._fallback_window(session_date)[-1]
        sub = df.loc[(df.index >= session_date) & (df.index <= last)]
        if sub.empty:
            raise MissingPriceData(f"No daily price data for {sym} from {session_date.date()} to {last.date()}")
        resolved_date = sub.index[0]
        fill_ts = session_open_close(resolved_date)[0]
        return float(sub.iloc[0]["open"]), fill_ts, "daily_open"

    def close(self, sym: str, d: pd.Timestamp) -> float:
        """Unadjusted consolidated close on session d."""
        d = pd.Timestamp(d).normalize()
        df = self._daily_df(sym)
        if d not in df.index:
            raise MissingPriceData(f"No daily bar for {sym} on {d.date()}")
        return float(df.loc[d, "close"])

    def adj_close(self, sym: str, d: pd.Timestamp) -> float:
        """Split/dividend-adjusted close on session d."""
        d = pd.Timestamp(d).normalize()
        df = self._daily_df(sym)
        if d not in df.index:
            raise MissingPriceData(f"No daily bar for {sym} on {d.date()}")
        return float(df.loc[d, "adj_close"])

    def adj_open(self, sym: str, d: pd.Timestamp) -> float:
        """Split/dividend-adjusted OPEN on session d, on the SAME scale as adj_close (D48 forced exits at an
        open). The day's adjustment factor is adj_close/close, so adj_open = open * adj_close / close.
        A position closed at the open of d is marked with adj_open(d) / adj_close(d-1) - 1: the overnight
        gap, including an ex-dividend drop (a long collects the dividend, a short pays it)."""
        d = pd.Timestamp(d).normalize()
        df = self._daily_df(sym)
        if d not in df.index:
            raise MissingPriceData(f"No daily bar for {sym} on {d.date()}")
        row = df.loc[d]
        return float(row["open"] * row["adj_close"] / row["close"])

    def daily_returns(self, sym: str) -> pd.Series:
        """adj_close pct_change, indexed by date."""
        df = self._daily_df(sym)
        return df["adj_close"].pct_change()

    def _prefix_for(self, sym: str, column: str) -> _RollingPrefix:
        """O(1)-query prefix-sum helper for one (symbol, column) pair, built once and cached
        (owner decision #4a -- see src/lib/rolling.py for why this is O(1) per query)."""
        key = (sym, column)
        cached = self._prefix_cache.get(key)
        if cached is None:
            df = self._daily_df(sym)
            if column == "return":
                values = df["adj_close"].pct_change().to_numpy()
            else:
                values = df[column].to_numpy(dtype=float)
            cached = _RollingPrefix(df.index, values)
            self._prefix_cache[key] = cached
        return cached

    def _cov_for(self, sym: str, bench: str) -> _RollingCov:
        """O(1)-query OLS-sum helper for one (symbol, bench) return pair, built once and cached."""
        key = (sym, bench)
        cached = self._cov_cache.get(key)
        if cached is None:
            cached = _RollingCov(self.daily_returns(sym), self.daily_returns(bench))
            self._cov_cache[key] = cached
        return cached

    def _ew_returns(self, syms: tuple[str, ...]) -> pd.Series:
        """Equal-weight daily-return series for a basket of symbols (one row per date any member
        has a return; a date missing from some members is simply averaged over the ones present,
        same as a single symbol's own daily_returns with NaNs on a data gap)."""
        return pd.concat([self.daily_returns(s) for s in syms], axis=1).mean(axis=1)

    def _basket_cov_for(self, basket_syms: tuple[str, ...], hedge_syms: tuple[str, ...]) -> _RollingCov:
        """O(1)-query OLS-sum helper for a MULTI-symbol basket vs a MULTI-symbol hedge (owner
        decision #4a extended to engine._basket_hedge_beta, see its docstring): each side's
        equal-weight return series is built ONCE and cached as a _RollingCov, keyed by the exact
        (basket, hedge) symbol tuples asked for -- every later query for that same pair of baskets
        reuses it instead of re-averaging/re-slicing the price history again."""
        key = (basket_syms, hedge_syms)
        cached = self._basket_cov_cache.get(key)
        if cached is None:
            cached = _RollingCov(self._ew_returns(basket_syms), self._ew_returns(hedge_syms))
            self._basket_cov_cache[key] = cached
        return cached

    def sigma_adv(self, sym: str, d: pd.Timestamp, lookback: int = 60) -> tuple[float, float]:
        """(sigma_daily, adv_dollars) from the `lookback` sessions STRICTLY BEFORE d.

        O(1) per call (owner decision #4a): both windows come from a prefix-sum structure built
        once per symbol (see _prefix_for / src/lib/rolling.py) instead of re-slicing and
        re-summing the whole daily-returns / dollar-volume series on every query.
        """
        d = pd.Timestamp(d).normalize()
        _mean, sigma, _n = self._prefix_for(sym, "return").window(d, lookback)
        adv, _std, _n = self._prefix_for(sym, "dollar_volume").window(d, lookback)
        return sigma, adv

    def beta(self, sym: str, bench: str, d: pd.Timestamp, lookback: int = 252) -> float:
        """OLS beta of sym's daily returns on bench's, sessions strictly before d.

        O(1) per call (owner decision #4a): the aligned (dropna'd) running sums are built once per
        (sym, bench) pair (see _cov_for / src/lib/rolling.py) instead of re-aligning and
        re-slicing the two return series on every query.
        """
        d = pd.Timestamp(d).normalize()
        return self._cov_for(sym, bench).beta(d, lookback)
