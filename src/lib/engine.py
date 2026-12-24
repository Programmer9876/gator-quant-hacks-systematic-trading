"""
engine.py -- the event-trade backtest engine.

Given a list of Trade objects (one per sleeve signal) and a LegSpec (which symbols make up the
traded basket and which make up the hedge), run_trades() works out, leg by leg:
  - the entry fill (PriceStore.entry_price) and the resulting entry session d0
  - the exit session d1 (from the trade's exit_rule)
  - daily mark-to-market P&L from d0 to d1 (positions drift with prices, no rebalancing)
  - entry/exit transaction costs and short borrow
and rolls everything up into a BacktestResult: one row per trade, and one row per session.

See notes/ENGINE_SPEC.md ("Module: src/lib/engine.py") for the full accounting spec -- this file
follows it literally; tests/test_lib_core_smoke.py hand-checks the numbers on a small example.

Sign conventions (so other modules reading our output don't have to guess):
  - `weight` on a Trade is signed: +1 = long basket / short hedge at base_notional, -1 flips it.
  - cost_ret (per trade) and cost_pnl (per day) are NEGATIVE numbers (a drag), so
    net_ret = gross_ret + cost_ret and net_pnl = gross_pnl + cost_pnl everywhere.
  - A trade's whole economics (sizing, exit date, cost lookback) are anchored on ONE d0: the fill
    date of the FIRST symbol in the (possibly universe-filtered) long basket.

OWNER DECISION #1 (notes/ENGINE_SPEC.md "OWNER DECISIONS", binding; owner verbatim: "default to
trade doesn't go thru"): ALL legs of a trade (every basket name and every hedge name) must fill on
the SAME session, via the SAME source ("1m" or "daily_open"), or the WHOLE trade is voided -- no
partial fills, no "mark this leg from its own later/earlier fill day" bookkeeping. The default,
whenever a leg's own fill can't be shown to agree with the others, is that the trade does not go
through.
ROUND-3 FIX: an earlier pass over-read "same moment" as the exact same MINUTE (fill_ts), not just
the same SESSION. On real Databento files, Nasdaq-only bars for a thin name (e.g. BYD) often start
a few minutes after the open while the other legs print right at 09:30; that leg can still fill
intraday (it has a qualifying 1m bar, within the spec's 30-minute tolerance, before the session's
close -- see `prices.PriceStore.entry_price`'s own `_ENTRY_GAP_TOLERANCE`), so it is NOT a reason
to void the trade -- only a leg that truly CANNOT fill intraday is. Comparing exact timestamps
instead of (session, source) voided 30-45% of real primary-spec trades on exactly this shape, which
is a sample-selection bias (which trades survive depends on a thin name's opening liquidity), not
the cross-day problem the rule exists to stop. See the `skipped_reason="leg_fill_mismatch"` branch
in `run_trades`: it now compares each leg's (fill SESSION, source) to the anchor's.
Consequences, worked out so later readers don't have to re-derive them:
  - d0 is identical for every leg, by construction -- there is no separate "anchor d0" vs. "this
    leg's own d0" any more, so `_leg_daily_pnl` always marks every leg from the SAME d0 (each leg
    still fills at its OWN price on that shared day -- only the day and the source have to agree).
  - The beta-hedge sizing window (`_basket_hedge_beta`) and the cost lookback (`sigma_adv`) both
    cut off strictly before this one shared d0, with no separate "earliest leg fill" to track.
  - Pre-2018-05 data (no 1-minute bars for ANY symbol) still works exactly as before: every leg
    independently falls back to the daily open, and -- since they all share the same NYSE calendar
    and (in the normal case, no symbol-specific data gaps) the same resolved session -- they agree,
    so the trade fills normally. That is a "same moment" fill, just via the daily-open rule instead
    of a 1-minute bar; it is not a special case in the code below, just a consequence of the rule.
  - ROUND-6: the same default applies when a leg simply has NO price to fill or mark on. A symbol
    whose daily data ends before its fill session (or is absent altogether), a hole in a leg's
    daily history inside the holding window, or an exit session past the end of a leg's data used
    to raise (`MissingPriceData` / `KeyError` from PriceStore) and kill the whole run. Now that one
    trade is skipped -- `skipped_reason="missing_price_data"` (no fill possible, data ends before
    d0, or a hole inside the window) or `"exit_beyond_data"` (the legs have a bar on d0 but their
    data ends before d1) -- with no P&L and no cost, and the run carries on. `BacktestResult.skip_counts`
    tallies every skipped reason. A bar that is PRESENT but blank (NaN price) is still a loud
    `ValueError` (round-4 fix): that is broken data to fix, not a gap to step around.
  - A BETA HEDGE WITHOUT A BETA (fewer than two common returns before d0, or a hedge whose price never
    moved) is skipped too, as "no_hedge_ratio": it used to run without any hedge. Only a missing bar
    (`MissingPriceData`) skips a trade; a missing or renamed COLUMN raises, or every trade of a run would
    be "missing_price_data".
  - ONE LEG STOPS TRADING while the trade is open (audit EA-3: a completed take-over, a delisting):
    its data ends on a session in [d0, d1) while another leg's data goes on. That is not a skip:
    dropping the trade afterwards would erase a gain or loss the holder really had. The WHOLE trade
    is closed at the CLOSE of that leg's last bar: d1 becomes that session, the exit cost and the
    borrow run to it, the row is flagged `exit_at="last_bar"` and a warning names the leg (a price
    file that is cut short for one stock looks the same). When all legs' data ends on the
    same session (a trade still open at the end of the price file) nothing says how it ended, so it
    stays skipped ("exit_beyond_data"). Dev/holdout membership is always decided on the PLANNED d1.
"""
from __future__ import annotations

import math
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

from src.config import DEV_END, TZ, allow_holdout
from src.lib import calendar as calendar_lib
from src.lib.prices import MissingPriceData

TRADE_COLUMNS = [
    "sleeve", "signal_month", "info_ts", "entry_ts", "d0", "d1", "weight",
    "gross_ret", "cost_ret", "net_ret", "basket_ret", "hedge_ret", "hedge_ratio",
    "fill_source", "skipped_reason",
    "exit_at",      # how an executed trade was closed: "close" | "open" (D48) | "last_bar" (a leg stopped trading)
]
DAILY_COLUMNS = ["gross_pnl", "cost_pnl", "net_pnl", "gross_ret", "net_ret", "exposure"]


@dataclass
class Trade:
    sleeve: str                 # "A", "B", "C", or a variant name
    signal_month: str           # "YYYY-MM"
    info_ts: pd.Timestamp       # moment the information is assumed public (ET, tz-aware)
    exit_rule: tuple            # ("close_on", date) | ("hold_days", n) -> exit at the CLOSE of that session;
                                # ("open_on", date) -> exit at the OPEN of that session (D48 forced exit
                                # at the next open after the closure announcement)
    weight: float               # signed size; +1 = long basket / short hedge at base notional
    meta: dict = field(default_factory=dict)


@dataclass
class LegSpec:
    long_basket: list           # e.g. ["MGM", "WYNN"] (equal weight)
    hedge: list                 # e.g. ["RRR", "BYD"] (equal weight) or ["SPY"]
    hedge_mode: str              # "dollar" | "beta" | "none"
    universe_filter: Optional[Callable] = None   # (sym, date) -> bool; False drops sym for that trade


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    daily: pd.DataFrame

    @property
    def skip_counts(self) -> dict:
        """{skipped_reason: number of trades} over the skipped rows of `trades` (empty dict when
        nothing was skipped). Computed from the table itself so it can never go stale. Reasons:
        zero_weight, no_active_basket, straddles_holdout, leg_fill_mismatch, exit_before_entry,
        missing_price_data, exit_beyond_data, no_hedge_ratio."""
        if len(self.trades) == 0 or "skipped_reason" not in self.trades.columns:
            return {}
        reasons = self.trades["skipped_reason"].fillna("").astype(str)
        return {str(k): int(v) for k, v in reasons[reasons != ""].value_counts().items()}


def _to_naive_date(ts) -> pd.Timestamp:
    """Any timestamp -> its calendar DATE in New York, as a normalized (midnight), tz-naive
    pd.Timestamp. A tz-aware input is converted to America/New_York FIRST (round-4 fix: dropping
    the tz without converting handed a UTC-stamped info_ts its UTC wall date, i.e. the NEXT
    calendar day for anything after 19:00/20:00 ET). A naive input is taken as ET wall time, the
    same convention PriceStore.entry_price uses."""
    ts = pd.Timestamp(ts)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(TZ).tz_localize(None)
    return ts.normalize()


def _earliest_fill_session(info_ts) -> pd.Timestamp:
    """The earliest NYSE session a trade with this info time could POSSIBLY fill on, from calendar
    arithmetic alone (no price data): the info day itself if it is a session and the information
    arrives before that session's close, otherwise the next session. This mirrors
    PriceStore.entry_price's own session rule, whose no-look-ahead invariant (fill_ts >= info_ts)
    guarantees the real fill lands on this session or later -- never earlier."""
    ts = pd.Timestamp(info_ts)
    ts = ts.tz_localize(TZ) if ts.tzinfo is None else ts.tz_convert(TZ)
    d = _to_naive_date(ts)
    if calendar_lib.is_trading_day(d) and ts < calendar_lib.session_open_close(d)[1]:
        return d
    return calendar_lib.next_trading_day(d, include_self=False)


def _active_symbols(symbols, universe_filter, date) -> list:
    """Apply LegSpec.universe_filter(sym, date); keep sym if there's no filter or it returns True."""
    if universe_filter is None:
        return list(symbols)
    return [s for s in symbols if universe_filter(s, date)]


def _resolve_exit_date(d0, exit_rule) -> pd.Timestamp:
    """("close_on", date) -> that date rolled forward to a session; ("hold_days", n) -> n sessions after d0;
    ("open_on", date) -> same session arithmetic as close_on, but the position is closed at that session's
    OPEN (see _leg_daily_pnl(exit_at_open=True))."""
    kind, val = exit_rule
    if kind in ("close_on", "open_on"):
        # _to_naive_date: a tz-aware close_on timestamp is reduced to its ET calendar date first
        # (the calendar is tz-naive and would otherwise raise a TypeError comparing the two).
        d1 = calendar_lib.next_trading_day(_to_naive_date(val), include_self=True)
    elif kind == "hold_days":
        # A hold is a WHOLE number of sessions. int() used to silently truncate ("hold_days", 2.9)
        # to 2 sessions -- a caller bug that quietly shortened the trade -- so refuse anything that
        # is not a whole number (2.9, NaN, inf, True/False) instead.
        if isinstance(val, bool) or not float(val).is_integer():
            raise ValueError(f"Trade.exit_rule: hold_days must be a whole number of sessions, got {val!r}")
        d1 = calendar_lib.shift_trading_days(d0, int(val))
    else:
        raise ValueError(f"Trade.exit_rule: unknown kind {kind!r} (expected 'close_on', 'open_on' or 'hold_days')")
    return _to_naive_date(d1)


def _basket_hedge_beta(prices, basket_syms, hedge_syms, d0, lookback=252) -> float:
    """
    Beta of the equal-weight basket vs the equal-weight hedge, sessions strictly before d0.
    Single-symbol-vs-single-symbol is just PriceStore.beta directly, exactly per spec.

    OWNER DECISION #4a (notes/ENGINE_SPEC.md "OWNER DECISIONS"): O(1) per query, via the same
    prefix-sum machinery PriceStore.beta itself uses (src/lib/rolling._RollingCov) -- ROUND-3 FIX:
    this used to rebuild the two equal-weight return series and re-slice/re-sum them with pandas
    (.concat/.cov/.var) on every single call, which is O(n) in the whole price history and does NOT
    meet decision #4a for any multi-name basket or hedge (every real beta-hedged config: MGM+WYNN
    vs SPY, or vs RRR+BYD). Now we ask PriceStore to build (once) and cache a _RollingCov on the two
    baskets' equal-weight return series, keyed by the exact (basket, hedge) symbol tuples -- same
    O(1)-per-query answer as PriceStore.beta's single-symbol path, just for a basket of names
    instead of one name. `_basket_cov_for` is an EXTRA method beyond the documented minimal
    PriceStore interface (entry_price/close/adj_close/daily_returns/beta/sigma_adv), so a
    lightweight duck-typed stand-in (e.g. a test's synthetic price source) might not have it --
    fall back to the plain pandas computation in that case rather than requiring every caller to
    implement the new caching method too.
    """
    if len(basket_syms) == 1 and len(hedge_syms) == 1:
        return prices.beta(basket_syms[0], hedge_syms[0], d0, lookback=lookback)

    basket_cov_for = getattr(prices, "_basket_cov_for", None)
    if basket_cov_for is not None:
        return basket_cov_for(tuple(basket_syms), tuple(hedge_syms)).beta(
            pd.Timestamp(d0).normalize(), lookback
        )

    # Fallback for a `prices` object without the O(1) cache (only needs daily_returns, which IS
    # part of the documented minimal interface): same math as _RollingCov.beta, just recomputed
    # with pandas every call.
    def ew_returns(syms):
        return pd.concat([prices.daily_returns(s) for s in syms], axis=1).mean(axis=1)

    both = pd.concat(
        [ew_returns(basket_syms), ew_returns(hedge_syms)], axis=1, keys=["basket", "hedge"]
    ).dropna()
    hist = both.loc[both.index < pd.Timestamp(d0).normalize()].tail(lookback)
    if len(hist) < 2 or hist["hedge"].var(ddof=1) in (0, None) or pd.isna(hist["hedge"].var(ddof=1)):
        return float("nan")
    return float(hist["basket"].cov(hist["hedge"]) / hist["hedge"].var(ddof=1))


def _leg_daily_pnl(prices, sym, fill_px, directional_notional, session_days, exit_at_open=False) -> dict:
    """
    Per-day signed dollar P&L for one leg, over `session_days` (the trade's full d0..d1 session
    list -- under owner decision #1 every leg shares the same d0, so this is simply the whole
    trade's session list, the same for every leg). No daily rebalancing: the dollar notional
    itself drifts with the day's return, so the next day's P&L is computed on the PREVIOUS day's
    drifted value.
      first day in session_days: notional * (close_unadj(day) / fill_px - 1)
      later days:                 notional_prev_value * (adj_close(d) / adj_close(d-1) - 1)
    `directional_notional` is already signed (+long / -short); returned pnl dict values keep that
    sign.
    exit_at_open (D48 forced exit): the LAST session of `session_days` is only the overnight gap from the
    previous close to that session's open -- adj_open(d) / adj_close(prev) - 1 -- because the position is
    closed at the open. (A one-session list cannot be an open exit: the engine skips d1 <= d0 first.)
    """
    pnl = {}
    notional_prev = directional_notional
    prev_date = None
    last_day = session_days[-1] if len(session_days) else None
    for d in session_days:
        if prev_date is None:
            ret = prices.close(sym, d) / fill_px - 1.0
        elif exit_at_open and d == last_day:
            ret = prices.adj_open(sym, d) / prices.adj_close(sym, prev_date) - 1.0
        else:
            ret = prices.adj_close(sym, d) / prices.adj_close(sym, prev_date) - 1.0
        if not math.isfinite(ret):
            # A NaN (or 0 / inf) close, adj_close or fill price would turn this leg's P&L -- and
            # the whole daily table -- into NaN, which metrics.summarize then silently drops, so the
            # trade would quietly vanish from the statistics. Never book a NaN P&L: stop loudly and
            # make the caller fix the price data (round-4 fix; a missing bar already raises KeyError
            # from PriceStore, a bar that is present but blank is treated the same way).
            raise ValueError(
                f"{sym}: cannot mark the position on {pd.Timestamp(d).date()} -- the day's price "
                f"ratio is {ret!r} (a NaN/0/inf close, adj_close or fill price in the daily data). "
                f"Fix the price data; the engine never books a NaN P&L."
            )
        pnl[d] = notional_prev * ret
        notional_prev = notional_prev * (1.0 + ret)
        prev_date = d
    return pnl


def _mark_legs(prices, fills, leg_notional, session_days, exit_at_open) -> tuple:
    """Daily P&L of every leg over `session_days`: ({sym: {date: pnl}}, None), or (_, sym) for the first
    leg with no bar on one of those sessions."""
    leg_pnl = {}
    for sym, notional in leg_notional.items():
        try:
            # exit_at_open is passed only for the D48 open exit, so the usual call keeps its old signature
            open_exit = {"exit_at_open": True} if exit_at_open else {}
            leg_pnl[sym] = _leg_daily_pnl(prices, sym, fills[sym][0], notional, session_days, **open_exit)
        except MissingPriceData:     # no bar that day
            return leg_pnl, sym
    return leg_pnl, None


def _last_bar_date(prices, sym):
    """The last session `prices` has a daily bar for `sym`, or NaT if it has none (or the store
    cannot say). Uses the documented `daily_returns(sym)` (a Series indexed by date), so any
    PriceStore-like object works; only called on the skip path, so its cost does not matter."""
    try:
        idx = prices.daily_returns(sym).index
    except (LookupError, AttributeError, TypeError):
        return pd.NaT
    return pd.Timestamp(idx[-1]) if len(idx) else pd.NaT


def _early_exit_date(prices, syms, d0, d1):
    """The session on which a trade planned for d0..d1 has to be closed because one of its legs stops
    trading: the earliest last bar of its legs, if that is in [d0, d1) and another leg's data goes on.
    None if there is no such leg (all data ends together, or the store cannot say)."""
    last_bars = [_last_bar_date(prices, sym) for sym in syms]
    if any(pd.isna(d) for d in last_bars):
        return None
    stop = min(last_bars)
    return stop if d0 <= stop < d1 and stop < max(last_bars) else None


def _entry_fills(prices, syms, info_ts, last_day=None) -> tuple:
    """({sym: (price, fill_ts, source)}, [legs that can only fill after `last_day`], leg without a price or None).
    With `last_day` (a development run: DEV_END) the SESSION of a fill is asked for first and a later one is not looked
    up. What happens to the trade then does not depend on whether later prices are on the disk."""
    fills, late = {}, []
    fill_session = getattr(prices, "entry_session", None) if last_day is not None else None
    for sym in syms:
        session = fill_session(sym, info_ts, last_day) if fill_session else None
        if session is not None and session > last_day:
            late.append(sym)
            continue
        try:
            fills[sym] = prices.entry_price(sym, info_ts)
        except MissingPriceData:
            return fills, late, sym
    return fills, late, None


def _missing_data_reason(prices, sym, d0, d1) -> str:
    """Which skip reason a leg with no bar on some session of d0..d1 gets (module docstring,
    ROUND-6): "exit_beyond_data" if the leg's data covers its entry but ends before the exit
    session (last bar in [d0, d1)), otherwise "missing_price_data" (no data at all, data that ends
    before d0, or a hole inside the window)."""
    last = _last_bar_date(prices, sym)
    if pd.notna(last) and d0 <= last < d1:
        return "exit_beyond_data"
    return "missing_price_data"


def _empty_result() -> BacktestResult:
    return BacktestResult(
        trades=pd.DataFrame(columns=TRADE_COLUMNS),
        daily=pd.DataFrame(columns=DAILY_COLUMNS),
    )


def run_trades(trades: list, legs: LegSpec, prices, costs, base_notional: float = 1_000_000.0,
                sample: str = "dev") -> BacktestResult:
    """
    Run every Trade through the accounting described at the top of this file / in
    notes/ENGINE_SPEC.md and return a BacktestResult (trades table + daily table).

    `sample` is the holdout guard: "dev" keeps trades whose WHOLE window (entry fill d0 THROUGH
    exit close d1) is <= config.DEV_END; "holdout" keeps everything that is NOT fully inside dev
    (entry and/or exit after DEV_END); "all" keeps everything. "holdout"/"all" raise PermissionError
    unless config.allow_holdout() is True (env RUN_HOLDOUT=1).
    Trades outside the requested sample are left out of the result entirely (not just flagged). A
    trade whose ENTRY is already past DEV_END leaves no row at all in a dev result (OWNER DECISIONS
    item 6, notes/ENGINE_SPEC.md) -- a skipped row would still leak its d0/entry_ts. A trade whose
    entry is dev but whose EXIT spills past DEV_END is not fully dev either: it is dropped from dev
    (recorded with skipped_reason="straddles_holdout", no P&L) and belongs to the holdout sample
    instead -- this supersedes the older "a dev trade whose exit spills into Jan 2025 may complete"
    behavior, which let holdout-period prices (even if not holdout-period signals) reach a dev
    result. The same goes for a trade any of whose LEGS fills after DEV_END (round 6): "fully dev"
    means entry, every fill and exit are all <= DEV_END.

    A trade that cannot be priced -- a leg with no data on its fill session, a hole in a leg's
    daily bars inside the window, or an exit past the end of the data -- is skipped
    (skipped_reason "missing_price_data" / "exit_beyond_data", see the module docstring) rather
    than raising; `BacktestResult.skip_counts` tallies every reason. If only ONE leg stops trading
    before the exit, the trade is closed at that leg's last bar instead (exit_at "last_bar").
    """
    if sample not in ("dev", "holdout", "all"):
        raise ValueError(f"sample must be 'dev', 'holdout' or 'all', got {sample!r}")
    if sample in ("holdout", "all") and not allow_holdout():
        raise PermissionError(
            f"sample={sample!r} is locked until src.config.allow_holdout() is True "
            f"(set env RUN_HOLDOUT=1) -- see notes/ENGINE_SPEC.md holdout guard."
        )

    # --- Caller-configuration checks (round-4 fixes): fail loudly up front instead of producing
    # rows that look like real trades but aren't.
    base_notional = float(base_notional)
    if not (math.isfinite(base_notional) and base_notional > 0):
        # $0 (or NaN/inf) of capital is not a backtest: every leg would be "sized" at $0 and each
        # trade would come back as a COMPLETED trade with gross_ret 0.0 -- the same question as
        # owner decision #5 ("if its 0 weight why is it a trade"), one level up.
        raise ValueError(f"base_notional must be a positive, finite dollar amount, got {base_notional!r}")
    hedge_list = [] if legs.hedge_mode == "none" else list(legs.hedge)
    for name, syms in (("long_basket", list(legs.long_basket)), ("hedge", hedge_list)):
        if len(set(syms)) != len(syms):
            raise ValueError(f"LegSpec.{name} lists a symbol more than once: {syms!r}")
    overlap = sorted(set(legs.long_basket) & set(hedge_list))
    if overlap:
        # The engine books ONE position per symbol per trade (leg_notional is keyed by symbol), so
        # a symbol on both sides would silently overwrite its basket leg with its hedge leg.
        raise ValueError(
            f"LegSpec: {overlap} appear in BOTH long_basket and hedge -- a symbol can only be one "
            f"leg of a trade."
        )

    dev_end = pd.Timestamp(DEV_END)
    trade_rows = []
    # date -> [gross_pnl, cost_pnl, exposure], accumulated across every included, non-skipped trade.
    daily_acc = defaultdict(lambda: [0.0, 0.0, 0.0])

    for trade in trades:
        row = {
            "sleeve": trade.sleeve, "signal_month": trade.signal_month, "info_ts": trade.info_ts,
            "entry_ts": pd.NaT, "d0": pd.NaT, "d1": pd.NaT, "weight": trade.weight,
            "gross_ret": np.nan, "cost_ret": np.nan, "net_ret": np.nan,
            "basket_ret": np.nan, "hedge_ret": np.nan, "hedge_ratio": np.nan,
            "fill_source": "", "skipped_reason": "", "exit_at": "",
        }

        # --- OWNER DECISION #5: a weight-0 signal is not a trade (owner, verbatim: "if its 0
        # weight why is it a trade"). Same question applies to a weight that isn't a real number at
        # all (NaN, +-inf): a non-finite size isn't a trade either, it's a sizing bug further
        # upstream, so treat it exactly like weight 0 rather than let a NaN silently flow through
        # into gross_ret/cost_ret and poison the daily table. Skip it up front -- before touching
        # PriceStore at all, before universe_filter, before any fill -- so it costs nothing and
        # leaves no P&L. Same dev/holdout gating as "no_active_basket" below (there is no real d0
        # to gate on, so we use the info_ts date as the closest proxy, per the HOLDOUT RULE in
        # notes/ENGINE_SPEC.md).
        if trade.weight == 0 or not np.isfinite(trade.weight):
            filter_date = _to_naive_date(trade.info_ts)
            if sample == "dev" and filter_date > dev_end:
                continue
            if sample == "holdout" and filter_date <= dev_end:
                continue
            row["skipped_reason"] = "zero_weight"
            trade_rows.append(row)
            continue

        filter_date = _to_naive_date(trade.info_ts)

        # --- OWNER DECISIONS item 6 short-circuit: PriceStore.entry_price's no-look-ahead
        # invariant guarantees every leg's fill_ts >= info_ts, so if even the EARLIEST session this
        # trade could possibly fill on is already past DEV_END, the real entry (and exit) can only
        # land later still -- this trade can NEVER end up in a 'dev' result. Skip it here, before
        # calling PriceStore at all, so a dev run never needs holdout-period price data (and never
        # crashes just because some future trade's data hasn't been loaded yet). Round-4 fix: this
        # used to look only at info_ts's calendar date, so a trade whose information arrived AFTER
        # the close of the last dev session (e.g. 2024-12-31 17:00 ET) still asked PriceStore for
        # its 2025 fill before being dropped.
        if sample == "dev" and _earliest_fill_session(trade.info_ts) > dev_end:
            continue

        active_basket = _active_symbols(legs.long_basket, legs.universe_filter, filter_date)
        active_hedge = [] if legs.hedge_mode == "none" else _active_symbols(
            legs.hedge, legs.universe_filter, filter_date
        )

        if not active_basket:
            # No leg can ever fill, so there's no real entry date (d0) to test against DEV_END --
            # use the info_ts date itself as the entry-date proxy (ENGINE_SPEC's holdout rule is
            # keyed on the entry date; this is the closest thing to one when there is no entry at
            # all). The sample=="dev" direction was already handled by the item-6 short-circuit
            # above (filter_date is info_ts's date, same proxy); only the holdout direction needs
            # its own check here.
            if sample == "holdout" and filter_date <= dev_end:
                continue
            row["skipped_reason"] = "no_active_basket"
            trade_rows.append(row)
            continue

        # --- entry fills: one per active leg symbol. The trade's canonical d0/entry_ts/fill_source
        # are the FIRST long_basket symbol's fill (see module docstring). A leg the store simply
        # has no price for (its daily data ends before the fill session, or the symbol is unknown
        # to the store -- PriceStore raises MissingPriceData, a LookupError) voids the trade
        # (module docstring, ROUND-6: "missing_price_data") instead of killing the run. Nothing
        # from any leg's fill is kept on that row (NaT d0/entry_ts), so it leaks no fill dates.
        fills, late, unpriceable = _entry_fills(prices, active_basket + active_hedge, trade.info_ts,
                                                dev_end if sample == "dev" else None)
        if active_basket[0] in late:
            continue                           # the entry itself is after DEV_END: no trace in a development result
        if unpriceable is not None:
            # Same dev/holdout gating as "no_active_basket": there is no real d0, so the info date
            # is the proxy (the dev direction was handled by the earliest-fill short-circuit).
            if sample == "holdout" and filter_date <= dev_end:
                continue
            row["skipped_reason"] = "missing_price_data"
            trade_rows.append(row)
            continue
        anchor_price, anchor_fill_ts, anchor_source = fills[active_basket[0]]
        d0 = _to_naive_date(anchor_fill_ts)
        row["entry_ts"] = anchor_fill_ts
        row["d0"] = d0
        row["fill_source"] = anchor_source

        # d1 is pure calendar arithmetic (no PriceStore call), so it's safe -- and, per OWNER
        # DECISIONS item 6 below, necessary -- to resolve it now, before the sample/mismatch checks.
        d1 = _resolve_exit_date(d0, trade.exit_rule)
        row["d1"] = d1

        # --- Holdout guard (OWNER DECISIONS item 6, binding): a trade is DEV only if its WHOLE
        # window -- entry fill THROUGH exit close -- is <= DEV_END, not just its entry. Apply this
        # as soon as both d0 and d1 are known, and BEFORE appending any row for this trade --
        # including a skipped one -- so a holdout-period trade leaves the dev result with no trace
        # at all (not even its d0/entry_ts/fill_source via a skipped_reason row). "Whole window"
        # includes EVERY leg's fill session (round 6): a hedge leg that could only fill after
        # DEV_END (a data gap on the anchor's day) makes the trade a straddler too, even when the
        # anchor's own d0..d1 sits inside dev -- only the anchor's (dev) dates are on the row.
        last_fill = max(_to_naive_date(fts) for _px, fts, _src in fills.values())
        fully_dev = d0 <= dev_end and d1 <= dev_end and last_fill <= dev_end and not late
        if sample == "dev":
            if d0 > dev_end:
                continue  # entry itself is already holdout-period information -- no trace at all
            if not fully_dev:
                # d0 is dev, but the exit spills past DEV_END: drop it from dev (count it instead of
                # silently completing it -- a straddling trade's P&L would otherwise mix in
                # holdout-period prices), and it belongs to the holdout sample instead.
                row["skipped_reason"] = "straddles_holdout"
                trade_rows.append(row)
                continue
        elif sample == "holdout":
            if fully_dev:
                continue  # entirely inside dev -- leave no trace in the holdout result either
            # else: not fully dev (entry and/or exit after DEV_END) -> belongs to the holdout,
            # proceed exactly like any other trade (holdout is allowed to see all the data).
        # sample == "all": no boundary filtering at all.

        # --- OWNER DECISION #1 (see module docstring for the round-3 fix): same SESSION + same
        # source, or the trade doesn't go through. Every active leg (basket + hedge) must land on
        # the anchor's (d0, source) -- a trade is one simultaneous position, not a bundle of legs
        # bought on whatever day each one happened to be able to fill -- but a leg that fills a few
        # minutes later via the SAME rule, on the SAME session, has still filled intraday and is not
        # a reason to void the trade (each leg still books its OWN fill price, see the P&L loop
        # below). If even one leg disagrees -- a different day, or a different source (e.g. one leg
        # on a real 1-minute bar, another only reachable via the daily-open fallback) -- the WHOLE
        # trade is voided, never partially filled. Pre-2018-05 data (no 1-minute bars anywhere)
        # still works normally: every leg independently falls back to the same daily open and they
        # agree on both the day and the source.
        mismatched = any(
            (_to_naive_date(fts), src) != (d0, anchor_source) for _px, fts, src in fills.values()
        )
        if mismatched:
            row["skipped_reason"] = "leg_fill_mismatch"
            trade_rows.append(row)
            continue

        if d1 <= d0:
            row["skipped_reason"] = "exit_before_entry"
            trade_rows.append(row)
            continue

        # Never 0 here: weight 0 was rejected at the top of the loop (owner decision #5) and a
        # non-positive base_notional was rejected before the loop.
        base_total = abs(trade.weight) * base_notional

        # Every leg shares this one d0 (owner decision #1), so there is a single session list for
        # the whole trade -- no more per-leg slicing.
        session_days = calendar_lib.trading_days(d0, d1)

        # --- leg directional (signed) dollar notionals, established at the fill ---
        leg_notional = {sym: trade.weight * base_notional / len(active_basket) for sym in active_basket}

        hedge_ratio = 0.0
        if active_hedge:
            if legs.hedge_mode == "dollar":
                hedge_ratio = 1.0
            elif legs.hedge_mode == "beta":
                # Strictly before d0 (every leg's shared fill day, owner decision #1): sizing the
                # hedge off a price printed on/after d0 would be look-ahead on an already-executed
                # trade. There is no separate "earliest leg fill" to worry about any more -- every
                # leg fills at exactly d0, by construction (see the leg_fill_mismatch check above).
                hedge_ratio = _basket_hedge_beta(prices, active_basket, active_hedge, d0)
                if pd.isna(hedge_ratio):       # not known is not the same as no hedge
                    row["skipped_reason"] = "no_hedge_ratio"
                    trade_rows.append(row)
                    continue
            else:
                raise ValueError(f"LegSpec.hedge_mode must be 'dollar', 'beta' or 'none', got {legs.hedge_mode!r}")
            hedge_total = -trade.weight * hedge_ratio * base_notional   # opposite side from the basket
            for sym in active_hedge:
                leg_notional[sym] = hedge_total / len(active_hedge)

        # --- daily MTM P&L, leg by leg. Every leg is marked FIRST, into this local dict, and only
        # once every leg has priced cleanly is anything added to the shared daily table: a leg with
        # no bar on some session of d0..d1 voids the WHOLE trade (owner decision #1's default,
        # module docstring ROUND-6) and must not leave the other legs' P&L behind in `daily_acc`.
        # Every leg fills at the same d0 (owner decision #1), so every leg is marked over the same
        # session_days list -- no per-leg date slicing.
        exit_at = "open" if trade.exit_rule[0] == "open_on" else "close"
        leg_pnl, unmarkable = _mark_legs(prices, fills, leg_notional, session_days, exit_at == "open")
        if unmarkable is not None:
            stop = _early_exit_date(prices, list(leg_notional), d0, d1)
            if stop is not None:         # one leg stops trading: close every leg at its last bar (module docstring)
                session_days = session_days[session_days <= stop]
                d1, exit_at = session_days[-1], "last_bar"
                leg_pnl, unmarkable = _mark_legs(prices, fills, leg_notional, session_days, False)
        if unmarkable is not None:
            row["skipped_reason"] = _missing_data_reason(prices, unmarkable, d0, d1)
            trade_rows.append(row)
            continue
        if exit_at == "last_bar":        # skip_counts does not show it, and a price file cut short looks the same
            first = min(leg_notional, key=lambda sym: _last_bar_date(prices, sym))
            warnings.warn(f"run_trades: {trade.sleeve} {trade.signal_month} is closed on {d1.date()} instead of "
                          f"{row['d1'].date()}, because {first} has no prices after that day. Right if the stock stopped "
                          f"trading, wrong if its price file is cut short.")
        row["d1"], row["exit_at"] = d1, exit_at

        # --- roll the legs' P&L into the daily table; entry/exit/borrow costs, leg by leg ---
        basket_pnl_total = 0.0
        hedge_pnl_total = 0.0
        total_cost = 0.0
        for sym in active_basket + active_hedge:
            directional = leg_notional[sym]
            leg_pnl_by_date = leg_pnl[sym]
            leg_total = sum(leg_pnl_by_date.values())
            if sym in active_basket:
                basket_pnl_total += leg_total
            else:
                hedge_pnl_total += leg_total
            for d, pnl in leg_pnl_by_date.items():
                daily_acc[d][0] += pnl

            # Costs: sigma/ADV strictly before d0, used for BOTH the entry-day and exit-day cost.
            sigma_daily, adv_dollars = prices.sigma_adv(sym, d0)
            notional_mag = abs(directional)
            side_frac = costs.side_cost(sym, notional_mag, sigma_daily, adv_dollars)
            entry_cost = side_frac * notional_mag
            exit_cost = side_frac * notional_mag
            total_cost += entry_cost + exit_cost
            daily_acc[d0][1] -= entry_cost
            daily_acc[d1][1] -= exit_cost

            if directional < 0:
                days_held = (d1 - d0).days
                borrow = costs.borrow_cost(notional_mag, days_held)
                total_cost += borrow
                daily_acc[d1][1] -= borrow

        for d in session_days:
            daily_acc[d][2] += abs(trade.weight)

        gross_pnl_total = basket_pnl_total + hedge_pnl_total
        row["gross_ret"] = gross_pnl_total / base_total
        row["cost_ret"] = -total_cost / base_total
        row["net_ret"] = row["gross_ret"] + row["cost_ret"]
        row["basket_ret"] = basket_pnl_total / base_total
        row["hedge_ret"] = hedge_pnl_total / base_total
        row["hedge_ratio"] = hedge_ratio
        trade_rows.append(row)

    trades_df = pd.DataFrame(trade_rows, columns=TRADE_COLUMNS)

    included = [r for r in trade_rows if r["skipped_reason"] == "" and pd.notna(r["d0"])]
    if not included:
        return BacktestResult(trades=trades_df, daily=pd.DataFrame(columns=DAILY_COLUMNS))

    overall_start = min(r["d0"] for r in included)
    overall_end = max(r["d1"] for r in included)
    full_sessions = calendar_lib.trading_days(overall_start, overall_end)

    daily_df = pd.DataFrame(index=full_sessions, columns=["gross_pnl", "cost_pnl", "exposure"], dtype=float).fillna(0.0)
    for d, (gross_pnl, cost_pnl, exposure) in daily_acc.items():
        if d in daily_df.index:
            daily_df.loc[d, "gross_pnl"] = gross_pnl
            daily_df.loc[d, "cost_pnl"] = cost_pnl
            daily_df.loc[d, "exposure"] = exposure
    daily_df["net_pnl"] = daily_df["gross_pnl"] + daily_df["cost_pnl"]
    daily_df["gross_ret"] = daily_df["gross_pnl"] / base_notional
    daily_df["net_ret"] = daily_df["net_pnl"] / base_notional
    daily_df = daily_df[DAILY_COLUMNS]

    return BacktestResult(trades=trades_df, daily=daily_df)
