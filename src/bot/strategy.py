"""
strategy.py -- ENGINE v2 ADDENDUM trading bot, signal side.

`target_positions(as_of_ts, data_snapshot, model=None)` is a PURE function: no I/O, no state,
same inputs -> same output. It is the single source of truth the backtest and the bot share: it
calls the exact same `src.lib.sleeves.build_sleeve_A/B/C` functions the backtest's Step 2 script
calls (notes/ANALYSIS_PLAN.md "Step 2"), on the SAME `model_data` DataFrame, with the SAME
default params (the pre-registered primary spec) -- so a trade this function decides is
"currently open" as of `as_of_ts` is, by construction, a trade the backtest would also have
opened on the same info_ts with the same weight. `src/bot/run_bot.py --mode replay` relies on
exactly this property for its backtest/live parity test.

No-look-ahead: `model_data`'s own release-calendar columns (opsnet_public, ngcb_public,
tfmsc_*_public -- see notes/ENGINE_SPEC.md / docs/DECISIONS.md D3) already make
`sleeves.build_sleeve_*` point-in-time safe for the RULE-BASED sleeves without any extra cut here
-- a signal month's trade is only ever even constructed with its own real public dates, and this
file never looks at a later row than "the trade's own info_ts <= as_of_ts" when deciding whether
a trade is live (see `_is_live`). The OPTIONAL `model` path (Step 7's trained-model variant) is
the one place this function reads anything beyond the sleeve trade list, and it is required to go
through `src.lib.factors.as_of(...)` -- the ONLY sanctioned point-in-time factor reader
(src/lib/factors.py's own docstring) -- so a trained model can never see a factor before its
`__public` date either (see `_factor_decision_ts` for the exact moment a factor counts as known).

-------------------------------------------------------------------------------------------
The rules this file applies on top of the raw sleeve trade list
-------------------------------------------------------------------------------------------
1. LIVE WINDOW (`_is_live`): a trade is on from its entry fill until the CLOSE of its exit
   session -- at or after that close it is already flat (the backtest exits AT the close), so a
   17:00 paper run no longer holds it a session too long. EXCEPTION (D48 forced exit): a trade whose
   exit rule is ("open_on", day) -- the position open when Nevada's casino-closure order was announced
   -- is closed at the OPEN of `day`, so it is flat from that open on.
2. OWNER DECISION #1 (notes/ENGINE_SPEC.md "OWNER DECISIONS"): the engine voids a whole trade
   (`skipped_reason="leg_fill_mismatch"`) when its legs would fill on different sessions or via
   different sources. `trade_executable` applies the SAME test (and the engine's
   `exit_before_entry` skip), so the bot never takes a trade the backtest did not. `live_trades`
   still returns every live CANDIDATE; the filter runs in `plan_targets` / `shares_held_through`.
   A leg whose fill cannot be looked up yet (live, today's bar not printed) cannot be judged and
   is NOT voided -- a live market order simply fills. The replay also skips, like the engine, a
   trade with a hole in a leg's daily bars while it is open.
3. SIZING (`sizing=`): the share count of a trade is fixed once, from its own info_ts, so a daily
   call is idempotent (an open trade is never re-sized, hence never re-traded, because the stock
   moved):
     "quote" (default; live / paper): int(leg notional / the last daily CLOSE published before
              the trade's info_ts). Uses nothing printed after the decision, so it cannot see a
              minute bar that does not exist yet (review finding R4) and never needs today's bar.
     "fill"  (replay parity): int(leg notional / the backtest's own entry fill price). The
              backtest and `src.lib.ledger.build_ledger` size at that fill, so `--mode replay`
              uses this to reproduce their share counts exactly; it models a "buy $N at market"
              order converted to whole shares at the executed price.
   A model-sized trade (Step 7's optional trained model) is no exception: its WEIGHT is decided
   once, from the factors public at the trade's own info_ts (`_apply_model`), so a factor that
   publishes while the trade is held never re-sizes it.
4. PAPER FILLS NEVER USE A PRICE PRINTED BEFORE THE SIGNAL (`plan_targets`): the paper broker fills
   at daily closes, and a trade whose information arrived at 17:00 ET has no close at/after it
   until the next session's. Until that close is on file for EVERY leg the whole trade is held back
   from the orders (it stays in `targets`, the book the strategy wants, but not in
   `fillable_targets`): filling only some legs would leave a one-sided position.
5. RISK LIMITS REFUSE A TRADE FOR GOOD (`plan_targets(limits=)`, paper / live only): trades are
   taken in entry order, and one that does not fit next to the trades already taken is never
   entered -- not even after an older trade has left, when its signal is old (`_refused_by_limits`).

-------------------------------------------------------------------------------------------
v2 (inventory + intraday) -- the section at the END of this file
-------------------------------------------------------------------------------------------
`replay_inventory` replays src/bot/inventory.py (contract C1) on 1-minute bars: every 30 minutes in
10:00-15:30 ET it asks `inventory.step` what to hold, fills the orders at the open of the decision
minute, charges src/mft/costs.py (contract C4) and the kill switch (C5) is applied. Nothing in the v1
functions above uses it; run_bot.py reaches it only through `--inventory` (default OFF), and every
v2 import is done inside the functions, so the v1 replay and its engine parity are untouched.
"""
from __future__ import annotations

import dataclasses
import math
from collections import defaultdict
from contextlib import contextmanager
from datetime import date as ddate, time as dtime
from typing import Optional

import numpy as np
import pandas as pd

from src.config import CORE, CZR_LAST_DAY, HEDGE_PRIMARY, TZ
from src.lib import calendar as calendar_lib
from src.lib import sleeves
from src.lib.engine import LegSpec
from src.lib.factors import as_of as factors_as_of
from src.lib.ledger import (
    as_et, check_risk, first_close_at_or_after, last_completed_session, leg_notionals, quote_as_of, quote_with_ts,
)
from src.lib.prices import _ENTRY_GAP_TOLERANCE      # the 30-minute window PriceStore.entry_price searches (read-only)

BASE_NOTIONAL_DEFAULT = 1_000_000.0  # docs/DECISIONS.md D6: $1M per side at weight 1
SIZING_MODES = ("quote", "fill")


def default_universe_filter(sym: str, date) -> bool:
    """
    The LegSpec.universe_filter ENGINE_SPEC's "Integration notes" flagged as not-yet-wired
    anywhere: drop CZR after its cash-takeover date, drop LVS always (HANDOFF rule 5 / D10 --
    "LVS has had no Vegas properties since Feb 2022, so don't use it for Vegas signals"). Neither
    CZR nor LVS is in the primary CORE/HEDGE_PRIMARY universe, so this only matters for a
    robustness basket that adds them.
    """
    d = pd.Timestamp(date).normalize()
    if sym == "LVS":
        return False
    if sym == "CZR":
        return d <= pd.Timestamp(CZR_LAST_DAY)
    return True


DEFAULT_LEGS = LegSpec(long_basket=list(CORE), hedge=list(HEDGE_PRIMARY), hedge_mode="dollar",
                        universe_filter=default_universe_filter)


# =================================================================================================
# Small helpers
# =================================================================================================
def _as_naive_date(ts) -> pd.Timestamp:
    """Any timestamp -> its New York calendar DATE (naive, midnight). A tz-aware input is converted
    to ET first (the engine's rule); a naive input is taken as ET wall time."""
    ts = pd.Timestamp(ts)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(TZ).tz_localize(None)
    return ts.normalize()


def _factor_decision_ts(as_of_ts) -> pd.Timestamp:
    """
    The (naive) timestamp handed to `factors.as_of` for the optional model. `factors.as_of`
    compares tz-NAIVE `__public` DATES with its argument, so a tz-aware as_of_ts raises TypeError
    (review finding R3). It is also reduced to a DATE following docs/DECISIONS.md D3 ("when a
    release's time of day is unknown, it is public from 17:00 ET on its public date"): before
    17:00 ET only factors made public on an EARLIER date count as known, from 17:00 on the
    same-day ones do too.
    """
    ts = as_et(as_of_ts)
    day = ts.tz_localize(None).normalize()
    return day if ts.time() >= dtime(17, 0) else day - pd.Timedelta(days=1)


def _ew_beta(prices, basket_syms, hedge_syms, before_date, lookback=252) -> float:
    """
    Equal-weight-basket-vs-equal-weight-hedge beta, sessions strictly before `before_date`.
    Mirrors engine.py's PRIVATE `_basket_hedge_beta` (not imported: private to that module) using
    only PriceStore's public `beta`/`daily_returns` plus, like the engine, its O(1)
    `_basket_cov_for` cache when the store has one -- so the two give the same number.
    """
    before_date = pd.Timestamp(before_date).normalize()
    if len(basket_syms) == 1 and len(hedge_syms) == 1:
        return prices.beta(basket_syms[0], hedge_syms[0], before_date, lookback=lookback)

    basket_cov_for = getattr(prices, "_basket_cov_for", None)
    if basket_cov_for is not None:
        return basket_cov_for(tuple(basket_syms), tuple(hedge_syms)).beta(before_date, lookback)

    def ew_returns(syms):
        return pd.concat([prices.daily_returns(s) for s in syms], axis=1).mean(axis=1)

    both = pd.concat([ew_returns(basket_syms), ew_returns(hedge_syms)], axis=1,
                      keys=["basket", "hedge"]).dropna()
    hist = both.loc[both.index < before_date].tail(lookback)
    if len(hist) < 2 or pd.isna(hist["hedge"].var(ddof=1)) or hist["hedge"].var(ddof=1) == 0:
        return float("nan")
    return float(hist["basket"].cov(hist["hedge"]) / hist["hedge"].var(ddof=1))


def _resolve_exit_date(d0, exit_rule) -> pd.Timestamp:
    """The exit session of a trade that entered on session d0 (same rule as engine.py's private
    `_resolve_exit_date`): ("close_on", date) -> that date rolled forward to a session;
    ("open_on", date) -> the same session arithmetic (the D48 forced exit, closed at that session's
    OPEN); ("hold_days", n) -> n sessions after d0."""
    kind, val = exit_rule
    if kind in ("close_on", "open_on"):
        return _as_naive_date(calendar_lib.next_trading_day(_as_naive_date(val), include_self=True))
    if kind == "hold_days":
        return _as_naive_date(calendar_lib.shift_trading_days(d0, int(val)))
    raise ValueError(f"Trade.exit_rule: unknown kind {kind!r} (expected 'close_on', 'open_on' or 'hold_days')")


def is_open_exit(trade) -> bool:
    """True for a D48 forced exit: the position is closed at the OPEN of its exit session."""
    return trade.exit_rule[0] == "open_on"


def _earliest_possible_fill(info_ts) -> pd.Timestamp:
    """
    The earliest timestamp `PriceStore.entry_price(sym, info_ts)` could EVER resolve to, for ANY
    symbol -- independent of actual price data, so this never touches `prices` and can never raise
    on missing data. Replicates only the SESSION-ROLLING half of `PriceStore.entry_price`'s own
    rule (not its minute-bar search or its data-gap fallback, both of which can only push the real
    fill LATER than this, never earlier): pre-market or during RTH on a trading day rolls up to
    max(info_ts, that session's own 09:30 open); at/after that session's close, or on a non-session
    day, rolls to the NEXT session's 09:30 open. Used by `_is_live` to decide whether a trade could
    possibly have filled yet WITHOUT needing price data the caller may not have yet (ROUND-2 REVIEW
    FINDING, blocking: the old `_is_live` compared DATES only, so a trade info_ts'd at 17:00 the day
    before its entry session counted as "live" from midnight of that session -- hours before the
    09:30 open its size is actually fixed at -- see docs/DECISIONS.md).
    """
    ts = pd.Timestamp(info_ts)
    ts = ts.tz_localize(TZ) if ts.tz is None else ts.tz_convert(TZ)
    d = pd.Timestamp(ts.date())
    if calendar_lib.is_trading_day(d):
        open_d, close_d = calendar_lib.session_open_close(d)
        if ts >= close_d:
            target_session = calendar_lib.next_trading_day(d, include_self=False)
            return calendar_lib.session_open_close(target_session)[0]
        return max(ts, open_d)
    target_session = calendar_lib.next_trading_day(d, include_self=False)
    return calendar_lib.session_open_close(target_session)[0]


# =================================================================================================
# Which trades are on?
# =================================================================================================
def build_trades(model_data: pd.DataFrame, sleeve_params: Optional[dict] = None) -> list:
    """The primary-spec trade list (sleeve A, sleeve B "live", sleeve C 20-day): the SAME three
    builders, in the same order, that the backtest's Step 2 script and `run_bot.run_replay` use.
    It is a pure function of `model_data`, so a replay builds it once and reuses it."""
    trades = []
    trades += sleeves.build_sleeve_A(model_data, params=sleeve_params)
    trades += sleeves.build_sleeve_B(model_data, version="live", signal="longrange_excess_natl",
                                      params=sleeve_params)
    trades += sleeves.build_sleeve_C(model_data, hold_days=20, params=sleeve_params)
    return trades


@contextmanager
def extended_wall(end):
    """Move the sleeve builders' development wall (config.DEV_END, "2024-12-31") out to `end` for the
    duration of the `with` block, inside this process only (no file is edited) -- the same trick the
    one-time holdout stage used (src.step8_holdout.extended_sample). Needed to build v1 trades for a
    2025-26 replay; `src.config.allow_holdout()` (env RUN_HOLDOUT=1) must already be on. `None` = no change."""
    if end is None:
        yield
        return
    old = (sleeves.DEV_END_MONTH, sleeves.DEV_END_TS)
    sleeves.DEV_END_MONTH = pd.Timestamp(end).strftime("%Y-%m")
    sleeves.DEV_END_TS = pd.Timestamp(end)
    try:
        yield
    finally:
        sleeves.DEV_END_MONTH, sleeves.DEV_END_TS = old


def _is_live(trade, as_of_date: pd.Timestamp, as_of_ts=None) -> bool:
    """
    True if `trade` (a src.lib.engine.Trade built by sleeves.py) has already triggered and hasn't
    exited yet, as of `as_of_date`. Uses the trade's own `meta["entry_session"]`/`["exit_session"]`
    -- the same PROXY sleeves.py computes for its planned-trades table (see sleeves.py module
    docstring: "a PROXY for what PriceStore.entry_price will actually resolve to"). Good enough to
    decide "is this position currently open" for sizing; `run_bot.py --mode replay` separately
    re-derives the REAL fill from PriceStore for the parity check against the backtest.

    When `as_of_ts` (the full timestamp, not just its date) is given, both ends are tightened to
    the clock:
      - entry: a trade whose entry fill could not possibly have happened yet (e.g. pre-market on
        its own entry_session day) is not live, even though its entry_session DATE has already
        "started" (`_earliest_possible_fill`);
      - exit: a trade is flat from the CLOSE of its exit session onward. The backtest exits AT that
        close, so a call at/after it (e.g. a 17:00 paper run) must not still target the position
        (review finding R3: the old date-only rule kept it live a whole session too long).
    Without `as_of_ts` the coarser date-only check is used as a documented fallback ("through the
    exit session's date").
    """
    entry_session = trade.meta.get("entry_session")
    exit_session = trade.meta.get("exit_session")
    if entry_session is None or exit_session is None:
        return False
    entry_d, exit_d = _as_naive_date(entry_session), _as_naive_date(exit_session)
    if not (entry_d <= as_of_date <= exit_d):
        return False
    if as_of_ts is None:
        return True
    ts = as_et(as_of_ts)
    flat_from = calendar_lib.session_open_close(exit_d)[0 if is_open_exit(trade) else 1]    # D48: the open; else the close
    if ts >= flat_from:
        return False
    if ts < _earliest_possible_fill(trade.info_ts):
        return False
    return True


def live_trades(as_of_ts, model_data: pd.DataFrame, sleeve_params: Optional[dict] = None,
                trades: Optional[list] = None) -> list:
    """
    Every sleeve A/B(live)/C trade (the primary spec; `sleeve_params` can override to compute a
    variant) that is currently open as of `as_of_ts` -- a CANDIDATE list: owner decision #1's
    leg-fill filter is applied later (`plan_targets`). Pure function of (as_of_ts, model_data);
    `trades` (the output of `build_trades(model_data, sleeve_params)`) can be passed in so a day-
    by-day replay does not rebuild the same list on every call.
    """
    as_of_ts = as_et(as_of_ts)
    as_of_date = _as_naive_date(as_of_ts)
    if trades is None:
        trades = build_trades(model_data, sleeve_params)
    return [tr for tr in trades if tr.info_ts <= as_of_ts and _is_live(tr, as_of_date, as_of_ts=as_of_ts)]


# =================================================================================================
# Owner decision #1 -- would the engine take this trade?
# =================================================================================================
def _active_legs(trade, legs: LegSpec) -> tuple:
    """(active basket, active hedge) after LegSpec.universe_filter, on the trade's info date."""
    filter_date = _as_naive_date(trade.info_ts)
    uf = legs.universe_filter
    basket = [s for s in legs.long_basket if uf is None or uf(s, filter_date)]
    hedge = [] if legs.hedge_mode == "none" else [s for s in legs.hedge if uf is None or uf(s, filter_date)]
    return basket, hedge


def _fill_is_knowable(prices, sym: str, fill: tuple, info_ts, as_of_ts) -> bool:
    """
    Can a live caller at `as_of_ts` already know this leg's entry fill? (ROUND-5 review finding: owner
    decision #1 was judged with bars printed AFTER the decision moment.)
      - a "1m" fill is known once its bar has printed (fill_ts <= as_of_ts);
      - a "daily_open" fill means the 1-minute search found nothing within 30 minutes of the target.
        That is a fact only once the whole 30-minute window has gone by -- before that, a bar might
        still print -- UNLESS the store holds no minute bars for the symbol at all (then there never
        will be one and the daily-open fallback is certain).
    """
    _px, fill_ts, source = fill
    if source == "1m":
        return pd.Timestamp(fill_ts) <= as_of_ts
    has_minute_bars = getattr(prices, "_minute_rth", None)
    if callable(has_minute_bars) and has_minute_bars(sym) is None:
        return True
    return as_of_ts >= _earliest_possible_fill(info_ts) + _ENTRY_GAP_TOLERANCE


def _entry_fills(trade, legs: LegSpec, prices, as_of_ts=None) -> tuple:
    """(basket, hedge, fills) with fills = {sym: (price, fill_ts, source)} from the SAME
    `prices.entry_price(sym, info_ts)` call the engine makes. fills is None when a leg's fill can't
    be looked up (no bar at/after the target yet): unknowable now, so callers must not read it as a
    mismatch.

    With `as_of_ts` (the live/paper "quote" path) fills is ALSO None while any leg's fill is not yet
    knowable at that moment (`_fill_is_knowable`): the void-or-keep decision of owner decision #1 must
    not depend on bars that print after the decision, so two stores identical up to `as_of_ts` give
    the same answer. The replay passes no `as_of_ts` on purpose: it must reproduce the backtest's
    decisions bar for bar, future bars included."""
    basket, hedge = _active_legs(trade, legs)
    if not basket:
        return basket, hedge, {}
    try:
        fills = {sym: prices.entry_price(sym, trade.info_ts) for sym in basket + hedge}
    except (ValueError, KeyError):
        fills = None
    if (fills is not None and as_of_ts is not None
            and not all(_fill_is_knowable(prices, sym, f, trade.info_ts, as_of_ts) for sym, f in fills.items())):
        fills = None
    return basket, hedge, fills


def _fills_agree(trade, basket: list, hedge: list, fills: dict) -> bool:
    """engine.run_trades' two post-fill skips: every leg must land on the anchor's (first basket
    name's) SESSION and SOURCE ("leg_fill_mismatch" -- owner decision #1, session not exact
    minute), and the exit session must come after that entry session ("exit_before_entry")."""
    anchor_px, anchor_ts, anchor_src = fills[basket[0]]
    key = (_as_naive_date(anchor_ts), anchor_src)
    for sym in basket + hedge:
        _px, fts, src = fills[sym]
        if (_as_naive_date(fts), src) != key:
            return False
    return _resolve_exit_date(key[0], trade.exit_rule) > key[0]


def _bars_complete(trade, prices, fills: dict, d0: pd.Timestamp) -> bool:
    """engine.run_trades' data skip ("missing_price_data" / "exit_beyond_data"): every leg needs a daily
    bar on every session from the entry fill's session `d0` to the exit session. (A leg that stops
    trading for good while another goes on is the one case the engine handles differently: it closes
    the trade at that leg's last bar. The replay skips it, so parity then fails and says so.)"""
    days = calendar_lib.trading_days(d0, _resolve_exit_date(d0, trade.exit_rule))
    return all(days.isin(prices.daily_returns(sym).index).all() for sym in fills)


def trade_executable(trade, legs: LegSpec, prices, as_of_ts=None) -> bool:
    """
    True if the ENGINE would take this trade (owner decision #1: all legs fill on one session via
    one source, or the whole trade is voided; plus its skips `exit_before_entry` and `no_hedge_ratio`
    and, without `as_of_ts`, its skip for a missing daily bar). False for a trade
    the backtest records as skipped -- the bot must not take it either, or replay parity breaks on
    real minute data. A trade whose fills cannot be looked up yet (live, the entry bar has not
    printed) cannot be judged and counts as executable; with `as_of_ts` that also holds for a fill
    that is not yet knowable at that moment (see `_entry_fills`).
    """
    basket, hedge, fills = _entry_fills(trade, legs, prices, as_of_ts)
    if not basket:
        return False                       # the engine's "no_active_basket"
    if fills is None:
        return True
    d0 = _as_naive_date(fills[basket[0]][1])
    return (_fills_agree(trade, basket, hedge, fills)
            and (as_of_ts is not None or _bars_complete(trade, prices, fills, d0))
            and not (hedge and legs.hedge_mode == "beta" and pd.isna(_ew_beta(prices, basket, hedge, d0))))


def executable_trades(trades: list, legs: LegSpec, prices, as_of_ts=None) -> list:
    """`trades` without the ones owner decision #1 voids (see `trade_executable`)."""
    return [tr for tr in trades if trade_executable(tr, legs, prices, as_of_ts)]


# =================================================================================================
# How big is each trade? (integer shares, rounded toward zero)
# =================================================================================================
def _hedge_ratio(trade, legs: LegSpec, prices, basket: list, hedge: list, sizing: str) -> float:
    if not hedge:
        return 0.0
    if legs.hedge_mode == "dollar":
        return 1.0
    if legs.hedge_mode == "beta":
        if sizing == "fill":
            # exactly the engine's rule: sessions strictly before d0, the anchor's fill session
            before = _as_naive_date(prices.entry_price(basket[0], trade.info_ts)[1])
        else:
            before = _as_naive_date(trade.info_ts)        # live: only history known at decision time
        return float(_ew_beta(prices, basket, hedge, before))       # NaN: not known, so no trade (_plan_trade)
    raise ValueError(f"LegSpec.hedge_mode must be 'dollar','beta' or 'none', got {legs.hedge_mode!r}")


def _plan_trade(trade, legs: LegSpec, prices, base_notional: float, sizing: str, enforce_rule1: bool,
                as_of_ts=None):
    """
    One trade -> (shares {sym: signed int}, price {sym: sizing price}), or None if owner decision
    #1 voids it or, in a replay, the engine skips it for a missing daily bar (only when
    `enforce_rule1`). The share count depends ONLY on the trade itself and
    the prices known at its info_ts (sizing="quote") / its own fill (sizing="fill") -- never on the
    day it is asked about -- which is what makes a daily call idempotent. `as_of_ts` (quote path
    only) keeps the void-or-keep decision from using bars printed after that moment.
    """
    if sizing not in SIZING_MODES:
        raise ValueError(f"sizing must be one of {SIZING_MODES}, got {sizing!r}")
    weight = trade.weight
    if weight is None or not math.isfinite(weight) or weight == 0:
        return {}, {}                       # owner decision #5: a zero / non-numeric weight is not a trade
    basket, hedge, fills = _entry_fills(trade, legs, prices, as_of_ts)
    if not basket:
        return {}, {}
    if enforce_rule1 and fills is not None and not _fills_agree(trade, basket, hedge, fills):
        return None
    if sizing == "fill" and fills is None:
        # "fill" sizing needs the real entry fills; the lookup that failed above raises again here,
        # loudly, instead of silently sizing off something else.
        fills = {sym: prices.entry_price(sym, trade.info_ts) for sym in basket + hedge}
    if (sizing == "fill" and enforce_rule1
            and not _bars_complete(trade, prices, fills, _as_naive_date(fills[basket[0]][1]))):
        return None                         # replay only: live, nobody knows that a bar will be missing

    ratio = _hedge_ratio(trade, legs, prices, basket, hedge, sizing)
    if math.isnan(ratio):
        return None                         # the engine's "no_hedge_ratio": never a trade without its hedge
    notionals = leg_notionals(weight, ratio, legs.hedge_mode, basket, hedge, base_notional)
    shares, px_used = {}, {}
    for sym, dollars in notionals.items():
        if sizing == "fill":
            px = fills[sym][0]
        else:
            try:
                px = quote_as_of(prices, sym, trade.info_ts)
            except ValueError:
                if fills is None:
                    raise
                px = fills[sym][0]          # no earlier history at all -> the trade's own fill
        n = int(dollars / px)               # int() truncates toward zero (negative = short)
        if n != 0:
            shares[sym] = n
            px_used[sym] = px
    return shares, px_used


def _trade_leg_shares(trade, legs: LegSpec, prices, base_notional: float, sizing: str = "quote") -> dict:
    """{symbol: signed integer shares} for ONE trade (no owner-decision-#1 filter -- see
    `_plan_trade` for what the share count depends on)."""
    plan = _plan_trade(trade, legs, prices, base_notional, sizing, enforce_rule1=False)
    return plan[0] if plan is not None else {}


def shares_for_trades(trades: list, legs: LegSpec, prices, base_notional: float = BASE_NOTIONAL_DEFAULT,
                      sizing: str = "quote") -> dict:
    """{symbol: total integer shares}, summed across `trades` (overlapping trades simply add, per
    ENGINE_SPEC). Each trade's own contribution is rounded at its OWN sizing price before summing
    -- NOT summed in dollars and rounded once at the end. No leg-fill filter here (the caller
    decides which trades to pass; `plan_targets` / `shares_held_through` apply owner decision #1)."""
    out: dict = defaultdict(int)
    for tr in trades:
        for sym, shares in _trade_leg_shares(tr, legs, prices, base_notional, sizing).items():
            out[sym] += shares
    return {sym: sh for sym, sh in out.items() if sh != 0}


def _plans_for(trades: list, legs: LegSpec, prices, base_notional: float, sizing: str, as_of_ts=None) -> list:
    """[(trade, plan)] for every trade, with plan = (shares, px) or None when the trade is voided by
    owner decision #1."""
    return [(tr, _plan_trade(tr, legs, prices, base_notional, sizing, enforce_rule1=True, as_of_ts=as_of_ts))
            for tr in trades]


def _sum_plans(plans: list) -> tuple:
    """([(trade, plan)]) -> ({sym: total shares}, {sym: total signed planned dollars at the
    sizing prices}). A voided trade (plan None) contributes nothing."""
    shares: dict = defaultdict(int)
    dollars: dict = defaultdict(float)
    for _tr, plan in plans:
        if plan is None:
            continue
        for sym, n in plan[0].items():
            shares[sym] += n
            dollars[sym] += n * plan[1][sym]
    keep = sorted(sym for sym, n in shares.items() if n != 0)       # sorted: the same dict order in every run
    return ({sym: shares[sym] for sym in keep}, {sym: dollars[sym] for sym in keep})


# =================================================================================================
# The pure functions the bot calls
# =================================================================================================
def _apply_model(trades: list, as_of_ts, model) -> tuple:
    """Step 7's optional trained-model hook. Returns (trades, {(sleeve, signal_month): model_weight}).
    Works on COPIES (a cached trade list is shared across calls and must never be mutated). Its
    prediction REPLACES sleeve A's raw z-score weight; a non-finite or zero prediction means
    "no trade" (owner decision #5).

    THE WEIGHT IS DECIDED ONCE, AT THE TRADE'S OWN `info_ts` (ROUND-5 review finding): the model
    sees only the factors public at the moment the trade's information arrived (`_factor_decision_ts`
    of `tr.info_ts`), never the ones that publish while the trade is held. Reading the factors at
    `as_of_ts` instead re-predicted every open trade each time a new factor value published, so the
    bot re-sized (re-traded) a position mid-hold -- breaking this file's rule 3 ("the share count of
    a trade is fixed once, from its own info_ts") and differing from any backtest of the model
    variant, whose weight is also decided at info_ts. `as_of_ts` therefore only decides which trades
    are live (that happened before this call); it no longer reaches the model.

    THE MODEL MUST NOT KNOW THE FUTURE (audit finding ST-02): besides `.predict_weight(factors)` it must have
    `.trained_through`, the end date of its last training TARGET -- not the date of its last training decision,
    whose target ends weeks later. A model without that date, or with one that is not before the day of `tr.info_ts`,
    is refused: it may have been fitted on the very move it is asked to predict."""
    trained_through = getattr(model, "trained_through", None)
    if not isinstance(trained_through, ddate) or pd.isna(trained_through):       # a text or a number is not guessed at
        raise ValueError(f"the model needs `trained_through`, the end date of its last training target; got {trained_through!r}")
    trained_through = _as_naive_date(trained_through)
    out, model_weight = [], {}
    factors_at: dict = {}                      # decision date -> factors known then (shared by trades with the same one)
    for tr in trades:
        tr = dataclasses.replace(tr)
        if tr.sleeve == "A":
            if trained_through >= _as_naive_date(tr.info_ts):
                raise ValueError(f"the model's trained_through ({trained_through.date()}) is not before the decision of the "
                                 f"{tr.signal_month} trade ({tr.info_ts}): it may have been trained on that trade")
            decision = _factor_decision_ts(tr.info_ts)             # point-in-time, fixed at entry
            if decision not in factors_at:
                factors_at[decision] = factors_as_of(decision)
            pred = model.predict_weight(factors_at[decision])
            if pred is not None:
                pred = float(pred)
                model_weight[(tr.sleeve, tr.signal_month)] = pred
                if not math.isfinite(pred) or pred == 0.0:
                    continue
                tr.weight = pred
        out.append(tr)
    return out, model_weight


def _legs_without_quote(trade, plan, prices, as_of_ts) -> list:
    """The legs of `trade` for which no daily close printed at/after its `info_ts` is on file, although the
    first one has printed by `as_of_ts`: that ticker's bar is late."""
    first_day = _as_naive_date(first_close_at_or_after(trade.info_ts))
    n_closes = len(calendar_lib.trading_days(first_day, last_completed_session(as_of_ts)))
    late = []
    for sym in plan[0]:
        try:
            quote_with_ts(prices, sym, as_of_ts, max_back=n_closes)      # looks no further back than first_day
        except ValueError:
            late.append(sym)
    return late


def _refused_by_limits(live: list, trades: list, legs: LegSpec, prices, base_notional: float, sizing: str,
                       limits, as_of_ts, model=None) -> dict:
    """
    {(sleeve, signal_month): why} for the `live` trades that the risk limits refuse FOR GOOD.

    The trades are taken in entry order (same session: the order of the list, A, B, C). One is refused if
    it breaks a limit (`check_risk` on the planned dollars, the paper broker's own measure) next to the
    trades taken before it that are still open -- on its entry session, or later when one of those leaves
    (an exit can raise the net exposure when two trades offset each other). The answer is recomputed on
    every call from the trade list alone: nothing is stored, and it stays the same while a trade is live.
    """
    def entry(tr):
        return _as_naive_date(tr.meta["entry_session"])

    def exit_(tr):
        return _as_naive_date(tr.meta["exit_session"])

    # What matters: the live trades and, going back in time, every trade still open when one that matters entered.
    known = [tr for tr in trades if tr.info_ts <= as_of_ts
             and tr.meta.get("entry_session") is not None and tr.meta.get("exit_session") is not None]
    live_ids, chain, first = {id(tr) for tr in live}, [], None
    for tr in reversed(sorted(known, key=entry)):
        if id(tr) in live_ids or (first is not None and exit_(tr) > first):
            chain.insert(0, tr)
            first = entry(tr)
    if model is not None:
        chain, _weights = _apply_model(chain, as_of_ts, model)

    taken, refused = [], {}
    for tr in chain:
        try:
            plan = _plan_trade(tr, legs, prices, base_notional, sizing, enforce_rule1=True,
                               as_of_ts=as_of_ts if sizing == "quote" else None)
        except ValueError:
            continue                                # older than the price history: it was never traded
        if plan is None:
            continue
        taken = [(t, p) for t, p in taken if exit_(t) > entry(tr)]
        for day in [entry(tr)] + [exit_(t) for t, _p in taken if exit_(t) < exit_(tr)]:
            book = [(t, p) for t, p in taken if exit_(t) > day] + [(tr, plan)]
            why = check_risk(_sum_plans(book)[1], base_notional, limits)
            if why:
                refused[(tr.sleeve, tr.signal_month)] = "; ".join(why)
                break
        else:
            taken.append((tr, plan))
    return refused


def plan_targets(as_of_ts, data_snapshot: dict, model=None, base_notional: float = BASE_NOTIONAL_DEFAULT,
                 sizing: str = "quote", limits=None) -> dict:
    """
    Everything `target_positions` computes, plus what a daily report and the paper broker need:
      {"targets":   {symbol: target_shares},
       "notionals": {symbol: signed planned dollars = shares * the price each trade was sized at},
       "trades":    [one dict per live CANDIDATE trade: sleeve, signal_month, z, raw_signal,
                     rule_weight, model_weight, weight, info_ts, entry_session, exit_session,
                     executable, shares, first_print, priced, late_legs, refused],
       "fillable_targets" / "fillable_notionals": the same two books restricted to the trades a
                     paper bot that prices off daily closes may fill NOW (see below),
       "floors":    {symbol: the latest info_ts among the executable live trades that trade it}}
    `limits` (a RiskLimits; paper / live only, None = no limits): a trade they refuse for good
    (`_refused_by_limits`) is in none of these books; `refused` in its row of "trades" says why ("" = not
    refused).
    `notionals` is the PLAN's own exposure (what the strategy asked for), not a mark-to-market of
    today's quote -- the broker's risk limits are checked against it so routine overnight price
    drift cannot push a plan that sits exactly on a limit (a lone weight-2 trade is exactly 4x
    base notional gross) over it.

    PAPER FILLS NEVER USE A PRICE PRINTED BEFORE THE SIGNAL (ROUND-5 review finding). A paper order
    fills at a daily close (the "quote"), and the first close at/after a trade's `info_ts` is
    `first_print` (`ledger.first_close_at_or_after`: a 17:00 signal is followed by the NEXT session's
    close, a 09:30 signal by that day's). Until that close has printed (`priced` is False) the only
    price on file predates the information the trade is built on -- filling at it would book the
    overnight reaction to the very release being traded -- so the trade is HELD BACK: it stays in
    `targets` (it is what the strategy wants) but not in `fillable_targets`, and the order goes out on
    the first run after `first_print`. The same while that close is missing in the data for some of its
    legs (`late_legs`): the trade waits as a whole, or the other legs would be held alone, unhedged.
    Exits are never held back (a rule-based exit needs no signal).
    """
    md = data_snapshot["model_data"]
    prices = data_snapshot["prices"]
    legs = data_snapshot.get("legs", DEFAULT_LEGS)
    as_of_ts = as_et(as_of_ts)

    trades = data_snapshot.get("trades")
    if trades is None:
        trades = build_trades(md, data_snapshot.get("sleeve_params"))
    cands = live_trades(as_of_ts, md, trades=trades)
    refused = {} if limits is None else _refused_by_limits(cands, trades, legs, prices, base_notional, sizing,
                                                           limits, as_of_ts, model)
    rule_weight = {(tr.sleeve, tr.signal_month): tr.weight for tr in cands}
    model_weight: dict = {}
    if model is not None:
        cands, model_weight = _apply_model(cands, as_of_ts, model)

    # Only the live "quote" path judges owner decision #1 as of the clock; the replay's "fill" path must
    # reproduce the backtest's void-or-keep decisions bar for bar, bars after as_of_ts included.
    plans = _plans_for(cands, legs, prices, base_notional, sizing, as_of_ts=as_of_ts if sizing == "quote" else None)
    taken = [(tr, plan) for tr, plan in plans if plan is not None and (tr.sleeve, tr.signal_month) not in refused]
    targets, notionals = _sum_plans(taken)

    # Which trades may a paper bot fill now? Those whose first post-signal close has printed and is on file
    # for every leg (the replay does not fill at closes on file, so there only the clock counts).
    printed = {id(tr): first_close_at_or_after(tr.info_ts) <= as_of_ts for tr, _plan in plans}
    late_legs = {id(tr): _legs_without_quote(tr, plan, prices, as_of_ts) for tr, plan in taken
                 if sizing == "quote" and printed[id(tr)]}
    priced = {id(tr): printed[id(tr)] and not late_legs.get(id(tr)) for tr, _plan in plans}
    fillable_targets, fillable_notionals = _sum_plans([(tr, plan) for tr, plan in taken if priced[id(tr)]])
    # The newest signal on each symbol (priced or not): the paper broker will not trade a symbol at a
    # close older than this, so a trade that is still waiting also holds back the older trades' share
    # of that symbol's order -- one net order per symbol never mixes a stale price into a fresh signal.
    # Not a trade that waits for a late bar: holding back only that ticker would split the older trades.
    floors: dict = {}
    for tr, plan in taken:
        if not late_legs.get(id(tr)):
            for sym in plan[0]:
                floors[sym] = max(floors.get(sym, tr.info_ts), tr.info_ts)

    info = []
    for tr, plan in plans:
        info.append({
            "sleeve": tr.sleeve, "signal_month": tr.signal_month,
            "z": tr.meta.get("z"), "raw_signal": tr.meta.get("raw_signal"),
            "rule_weight": rule_weight.get((tr.sleeve, tr.signal_month)),
            "model_weight": model_weight.get((tr.sleeve, tr.signal_month)), "weight": tr.weight,
            "info_ts": tr.info_ts, "entry_session": tr.meta.get("entry_session"),
            "exit_session": tr.meta.get("exit_session"),
            "executable": plan is not None, "shares": {} if plan is None else dict(plan[0]),
            "first_print": first_close_at_or_after(tr.info_ts), "priced": priced[id(tr)],
            "late_legs": late_legs.get(id(tr), []), "refused": refused.get((tr.sleeve, tr.signal_month), ""),
        })
    return {"targets": targets, "notionals": notionals, "trades": info,
            "fillable_targets": fillable_targets, "fillable_notionals": fillable_notionals, "floors": floors}


def target_positions(as_of_ts, data_snapshot: dict, model=None,
                      base_notional: float = BASE_NOTIONAL_DEFAULT, sizing: str = "quote") -> dict:
    """
    data_snapshot keys:
      - "model_data": model_data.csv-shaped DataFrame (sleeves.py reads this; see module
        docstring for why this is already point-in-time safe for the rule-based sleeves).
      - "prices": a PriceStore. Each live trade is sized at its OWN info_ts (see the module
        docstring, rule 3), never at "today" -- `as_of_ts` only decides WHICH trades are currently
        open, not what price they get sized at.
      - "legs" (optional): a LegSpec; defaults to DEFAULT_LEGS (CORE/HEDGE_PRIMARY, dollar-neutral,
        the primary spec's universe).
      - "sleeve_params" (optional): forwarded to build_sleeve_A/B/C for a non-primary variant.
      - "trades" (optional): a precomputed `build_trades(model_data, sleeve_params)` list, so a
        replay does not rebuild it on every call.
    `model`: optional -- Step 7's trained-model variant. When given, must implement
      `.predict_weight(factors: pd.Series) -> float`; its prediction REPLACES sleeve A's raw
      z-score weight (a documented variant, not the primary spec). The factors are read through
      `src.lib.factors.as_of` only (public by as_of_ts).
    `sizing`: "quote" (default, live/paper) or "fill" (replay parity) -- module docstring, rule 3.

    Returns {symbol: target_shares} (integer, rounded toward zero -- see src.lib.ledger for why),
    for the trades the ENGINE would take (owner decision #1 applied).
    """
    return plan_targets(as_of_ts, data_snapshot, model=model, base_notional=base_notional,
                        sizing=sizing)["targets"]


def shares_held_through(end_date, model_data: pd.DataFrame, legs: LegSpec, prices,
                         base_notional: float = BASE_NOTIONAL_DEFAULT,
                         sleeve_params: Optional[dict] = None, trades: Optional[list] = None,
                         sizing: str = "quote") -> dict:
    """
    {symbol: target_shares} that should be held AT THE CLOSE of `end_date` -- i.e. every sleeve
    trade with `entry_session <= end_date` that has NOT YET EXITED by then (`exit_session >
    end_date`, strict: a trade whose exit_session == end_date closes AT that session's close, so
    by the end of end_date it is already flat), minus the trades owner decision #1 voids. Used by
    `run_bot.py --mode replay` to true up the replay against a fixed calendar boundary without
    re-querying "what's live" at some later wall-clock timestamp, which could pick up a brand new
    trade the bounded backtest comparison deliberately excludes.
    """
    end_date = _as_naive_date(end_date)
    if trades is None:
        trades = build_trades(model_data, sleeve_params)
    open_trades = [
        tr for tr in trades
        if tr.meta.get("entry_session") is not None and tr.meta.get("exit_session") is not None
        and _as_naive_date(tr.meta["entry_session"]) <= end_date
        and _as_naive_date(tr.meta["exit_session"]) > end_date
    ]
    return _sum_plans(_plans_for(open_trades, legs, prices, base_notional, sizing))[0]


# =================================================================================================
# v2: INVENTORY + INTRADAY REPLAY (contracts C1-C5).  Used only by `run_bot.py --inventory`.
# =================================================================================================
# One replay step (every price, volume and signal below is PAST ONLY):
#   decision time t = 10:00, 10:30 ... 15:30 ET (12:30 is the last step on a 13:00-close day)
#   1. mark each stock at the close of the last minute bar that STARTED before t
#   2. current dollars = shares held x that mark
#   3. inventory.step(...) -> dollar orders (events with info_ts < t, volumes of past sessions, kill flags at t)
#   4. each order becomes whole shares at the mark and is filled at the OPEN of the first minute bar at or
#      after t (within 5 minutes; else no fill this step), then src/mft/costs.py is charged on the dollars:
#      fee 1 bp + half-spread of that half hour + 0.7 x sigma_daily x sqrt(dollars / day volume); the orders of one
#      day in one stock and one direction are one parent order, as in the backtest (costs.impact_bps)
# Equity = cash + shares x close. Borrow (0.5%/yr on shorts, the v1 rate) and dividends are booked per
# session. Capital is not a constraint (margin account): the book is limited by the gross cap alone.
INV_STOCKS = ("MGM", "WYNN", "RRR", "BYD")
INV_SOURCES = ("A", "B_live", "C20", "weekly")        # the sources inventory.DEFAULTS has a half-life for
INV_FIRST_STEP, INV_LAST_STEP, INV_STEP_EVERY = 10 * 60, 15 * 60 + 30, 30     # minutes after midnight ET
INV_EARLY_CLOSE_LAST_STEP = 12 * 60 + 30              # 13:00-close days stop at 12:30 (same rule as src/live/loop.py)
INV_MAX_FILL_WAIT_MIN = 5                             # no bar within 5 minutes of the decision: no fill this step
INV_BORROW_ANNUAL = 0.005                             # = src.lib.costs.CostModel().borrow_annual, the v1 rate
_NS_PER_MIN = 60_000_000_000


def inventory_step_minutes(close_min: int = 960, first: int = INV_FIRST_STEP) -> list:
    """Decision minutes (after midnight, ET) of one session: 600, 630 ... 930; a 13:00 close stops at 750.
    `first` moves the first decision later (e.g. 660 = 11:00); the last one does not move."""
    last = INV_EARLY_CLOSE_LAST_STEP if close_min < 960 else INV_LAST_STEP
    return list(range(first, last + 1, INV_STEP_EVERY))


class MinuteBars:
    """One stock's minute bars as numpy arrays. A bar is stamped with the START of its minute."""

    def __init__(self, frame: pd.DataFrame):
        self.t = pd.DatetimeIndex(frame["ts"]).tz_convert("UTC").as_unit("ns").asi8      # UTC nanoseconds
        self.open = frame["open"].to_numpy(dtype=float)
        self.close = frame["close"].to_numpy(dtype=float)

    def last_close_before(self, t_ns: int) -> float:
        """Close of the last bar that started BEFORE t_ns (its minute is over, so the price is known at t_ns)."""
        i = int(np.searchsorted(self.t, t_ns, side="left")) - 1
        return float(self.close[i]) if i >= 0 else float("nan")

    def first_open_at_or_after(self, t_ns: int, max_wait_min: int = INV_MAX_FILL_WAIT_MIN):
        """(open, bar start ns) of the first bar starting at or after t_ns if it is within max_wait_min, else None."""
        i = int(np.searchsorted(self.t, t_ns, side="left"))
        if i < len(self.t) and self.t[i] - t_ns <= max_wait_min * _NS_PER_MIN:
            return float(self.open[i]), int(self.t[i])
        return None


def real_inventory_deps(stocks=INV_STOCKS):
    """The real data behind a replay: src.mft.data (minute bars, sessions, volumes, sigma), src.mft.costs,
    src.mft.kill_switch and the dividends of data/corporate_actions.csv. Tests pass a fake with the same fields."""
    from types import SimpleNamespace
    from src.config import ROOT
    from src.mft import costs as mft_costs, data as mft_data, kill_switch
    div = pd.read_csv(ROOT / "data" / "corporate_actions.csv", parse_dates=["date"])
    div = div[div["ticker"].isin(stocks) & (div["dividend"] > 0)][["date", "ticker", "dividend"]]

    def cost_parts(stock, ts, usd, done_usd):     # done_usd: already traded that day in this stock and direction
        return mft_costs.cost_parts(stock, ts, usd, mft_data.day_usd_volume_5d(stock, ts), done_usd)

    return SimpleNamespace(
        sessions=mft_data.sessions(), bars={s: MinuteBars(mft_data.load_minutes(s)) for s in stocks},
        volume=mft_data.hour_usd_volume_now,      # $ of this clock hour, mean of the 5 previous sessions (limits and order cap)
        cost_parts=cost_parts, sigma=mft_data.sigma_daily_20, kill=kill_switch.kill_flags, dividends=div)


def load_inventory_events(variant: str = "hedged", sources=INV_SOURCES):
    """Contract C3 events of one variant, cut per (source, stock) for fast repeated decayed_signal calls."""
    from src.bot import inventory as inv
    from src.mft import events as mft_events
    return inv.prepare_events(mft_events.load_events(variant=variant, sources=list(sources)))


def _clean_limit(x) -> float:
    """The number allocate() uses for a limit: a missing / NaN / negative value is 0."""
    return float(x) if (x is not None and x == x and x >= 0) else 0.0


def _step_flags(log: dict, step_orders: list) -> dict:
    """What the rules did in one step, read from inventory.step's log (see inventory.allocate for the stages).
      limit      stocks whose net target was cut down to their liquidity limit
      room_short True if the gross cap left less room than the increases asked for (someone got less than asked)
      tie        True if serving the MOST allocated stock first instead would have split the room differently
                 (so the least-allocated-first rule decided who got cut); needs two or more stocks asking to grow
      neutral    which side the neutrality rule scaled down ('long' / 'short' / None)
      capped     stocks whose order was cut by the participation cap (part_cap x hour volume)
    """
    alloc, net, tgt = log["alloc"], log["net"], log["targets"]
    cur = log["alloc_inputs"]["current"]
    requests, grants = alloc["requests"], alloc["grants"]
    short_of = [s for s in requests if grants.get(s, 0.0) < requests[s]]
    tie = False
    if short_of and len(requests) >= 2:
        room, alt = max(alloc["room_start"], 0.0), {}
        for s in reversed(alloc["increase_order"]):          # most allocated first
            alt[s] = min(requests[s], room)
            room -= alt[s]
        tie = any(abs(alt[s] - grants[s]) > 1e-9 for s in requests)
    done = {o["stock"]: o["usd"] for o in step_orders}
    return {"limit": [s for s in net if net[s] == net[s] and alloc["clipped"][s] != net[s]],
            "room_short": bool(short_of), "tie": tie, "n_requests": len(requests),
            "neutral": alloc["neutral_side_scaled"],
            "capped": [s for s, usd in done.items() if abs(usd) < abs(tgt[s] - cur[s]) - 1e-9]}


def _stop_flags(prepared, sig: dict, now_ns: int, marks: dict, sigma_today: dict, k_stop: float, state: dict,
                paid: dict | None = None) -> dict:
    """Optional stops. stop_hit[(source, stock)] is True once the stock has moved AGAINST that source's signal by more
    than k_stop daily sigmas (sigma_daily_20, known before the day) since the source's newest public event was first
    seen; it stays on until that source publishes a newer event for the stock. Reference price = the mark of the
    first step that sees the event. paid = {stock: dividends per share gone ex so far}: what went ex since the reference
    is added back to the mark, because the ex-dividend drop is cash received (paid by a short), not a price move."""
    hit = {}
    for key, (ns, _pos, _signed) in prepared.groups.items():
        k = int(np.searchsorted(ns, now_ns, side="left"))
        if k == 0:
            continue
        stock = key[1]
        st, div = state.get(key), (paid or {}).get(stock, 0.0)
        if st is None or st["event_ns"] != int(ns[k - 1]):          # newer event: new reference, stop re-armed
            st = state[key] = {"event_ns": int(ns[k - 1]), "ref": marks.get(stock, float("nan")), "div": div, "hit": False}
        side = float(np.sign(sig.get(key, 0.0)))
        mark, sg = marks.get(stock, float("nan")) + (div - st["div"]), sigma_today.get(stock, float("nan"))
        if not st["hit"] and side != 0 and np.isfinite(mark) and np.isfinite(st["ref"]) and np.isfinite(sg):
            st["hit"] = bool(side * (mark / st["ref"] - 1.0) < -k_stop * sg)
        hit[key] = st["hit"]
    return hit


def replay_inventory(start, end, params=None, variant: str = "hedged", sources=INV_SOURCES, events=None,
                     use_kill: bool = True, use_stops: bool = False, min_order_usd: float = 0.0,
                     first_step: int = INV_FIRST_STEP, deps=None, progress=None, with_alloc_inputs: bool = False) -> dict:
    """
    Replay the v2 inventory strategy over the sessions in [start, end] (dates). Starts flat.

    params        overrides of inventory.DEFAULTS (tier, unwind_hours, gross_cap_usd, part_cap, neutral_tol, base_usd,
                  theta, tau_sessions, k_stop). 'unhedged' (MGM + WYNN only, long only) turns the neutrality rule off.
    events        C3 rows (DataFrame / PreparedEvents) or None = sandbox/mft/events/signal_events.parquet.
    use_kill      apply the C5 kill switch (False only for the "what did it save" comparison).
    use_stops     apply the optional stop (see _stop_flags); default OFF, like the live loop.
    min_order_usd skip orders smaller than this (drift trades); a flatten order is never skipped.
    first_step    minute of the day (ET) of the first decision, default 600 = 10:00 (see inventory_step_minutes).
    deps          data bundle, see real_inventory_deps.
    Returns {'params', 'steps', 'orders', 'daily', 'summary', 'alloc_inputs', ...} (DataFrames, a dict, a list).
    """
    from src.bot import inventory as inv
    p = inv.with_defaults(params)
    stocks = INV_STOCKS if variant == "hedged" else ("MGM", "WYNN")
    if variant == "unhedged":
        p["neutral_tol"] = max(p["neutral_tol"], 1.0)           # long-only book: the long/short balance rule must be off
    deps = deps if deps is not None else real_inventory_deps()
    if isinstance(events, inv.PreparedEvents):
        prepared = events
    elif events is None:
        prepared = load_inventory_events(variant, sources)
    else:
        prepared = inv.prepare_events(events, variant if "variant" in getattr(events, "columns", []) else None)
    sess = deps.sessions
    sess = sess[(sess["date"] >= pd.Timestamp(start)) & (sess["date"] <= pd.Timestamp(end))]
    div = deps.dividends if deps.dividends is not None else pd.DataFrame(columns=["date", "ticker", "dividend"])

    shares = dict.fromkeys(stocks, 0)                           # whole shares, signed
    cash = 0.0                                                  # cash flows only: P&L = cash + shares x price
    stock_cash = dict.fromkeys(stocks, 0.0)
    costs = {"fee": 0.0, "half_spread": 0.0, "impact": 0.0, "borrow": 0.0, "dividends": 0.0}
    paid = dict.fromkeys(stocks, 0.0)                           # dividends per share gone ex so far (for the stops)
    order_rows, step_rows, daily_rows, cpp_rows, stop_state = [], [], [], [], {}
    unfilled, skipped_small, step_no = 0, 0, 0
    prev_day, prev_marks, prev_pnl = None, {}, 0.0

    for day, close_min in zip(sess["date"], sess["close_min"]):
        if progress is not None:
            progress(day)
        # ---- carry for the calendar days since the last session, on what was held overnight
        if prev_day is not None:
            gap = (day - prev_day).days
            for s in stocks:
                if shares[s] < 0 and np.isfinite(prev_marks.get(s, float("nan"))):
                    b = -shares[s] * prev_marks[s] * INV_BORROW_ANNUAL * gap / 365.0
                    cash -= b
                    stock_cash[s] -= b
                    costs["borrow"] += b
            for _, d in div[(div["date"] > prev_day) & (div["date"] <= day)].iterrows():
                if d["ticker"] in paid:
                    paid[d["ticker"]] += float(d["dividend"])
                if d["ticker"] in shares and shares[d["ticker"]] != 0:
                    amt = shares[d["ticker"]] * float(d["dividend"])      # long receives, short pays
                    cash += amt
                    stock_cash[d["ticker"]] += amt
                    costs["dividends"] += amt
        sigma_today = {s: deps.sigma(s, day) for s in stocks} if use_stops else {}
        traded_today = {}                                         # {(stock, bought?): dollars}, for the market impact
        midnight = pd.Timestamp(day).tz_localize("America/New_York")
        for minute in inventory_step_minutes(int(close_min), first_step):
            ts = midnight + pd.Timedelta(minutes=minute)
            t_ns = int(ts.tz_convert("UTC").value)
            marks = {s: deps.bars[s].last_close_before(t_ns) for s in stocks}
            if not all(np.isfinite(m) and m > 0 for m in marks.values()):
                continue                                          # no price yet for some stock (start of the data)
            current = {s: shares[s] * marks[s] for s in stocks}
            vol = {s: deps.volume(s, ts) for s in stocks}
            kill = deps.kill(ts) if use_kill else {}
            kill = {s: bool(kill.get(s, False)) for s in stocks}
            stop_hit = {}
            if use_stops:
                stop_hit = _stop_flags(prepared, inv.decayed_signal(prepared, ts, p), t_ns, marks, sigma_today,
                                       p["k_stop"], stop_state, paid)
            _, planned, log = inv.step({"current": current}, {
                "events": prepared, "now_ts": ts, "hour_usd_volume_5d": vol, "hour_usd_volume_now": vol,
                "stop_hit": stop_hit, "kill_active": kill}, p)
            step_no += 1
            flags = _step_flags(log, planned)
            if with_alloc_inputs:                                 # the exact C++ inputs (a NaN volume means 0 there too)
                ai = log["alloc_inputs"]
                for s in ai["net"]:
                    v = ai["hour_usd_volume_now"].get(s)
                    cpp_rows.append((step_no, s, ai["net"][s], ai["current"][s], _clean_limit(ai["limits"].get(s)),
                                     v if (v is not None and v == v and v >= 0) else 0.0,
                                     log["targets"][s], next((o["usd"] for o in planned if o["stock"] == s), 0.0)))
            # ---- execute: whole shares at the mark, filled at the open of the decision minute, costs charged
            n_filled = 0
            for o in planned:
                s, usd = o["stock"], o["usd"]
                flatten = log["targets"][s] == 0 and shares[s] != 0 and usd == -current[s]
                if abs(usd) < min_order_usd and not flatten:
                    skipped_small += 1
                    continue
                n = -shares[s] if flatten else int(usd / marks[s])      # whole shares, toward zero
                if n == 0:
                    continue
                fill = deps.bars[s].first_open_at_or_after(t_ns)
                if fill is None:
                    unfilled += 1
                    continue
                px = fill[0]
                notional = abs(n) * px
                done = traded_today.get((s, n > 0), 0.0)
                fee, half, impact = deps.cost_parts(s, ts, notional, done)
                cost = notional * (fee + half + impact) / 1e4
                if not np.isfinite(cost):
                    unfilled += 1
                    continue
                traded_today[s, n > 0] = done + notional
                shares[s] += n
                cash -= n * px + cost
                stock_cash[s] -= n * px + cost
                costs["fee"] += notional * fee / 1e4
                costs["half_spread"] += notional * half / 1e4
                costs["impact"] += notional * impact / 1e4
                n_filled += 1
                order_rows.append({
                    "ts": ts, "stock": s, "side": "buy" if n > 0 else "sell", "shares": n, "mark": marks[s],
                    "fill_ref": px, "planned_usd": usd, "notional": notional, "fee_bps": fee, "half_spread_bps": half,
                    "impact_bps": impact, "cost_usd": cost, "hour_volume_usd": vol[s],
                    "part_cap_hit": s in flags["capped"], "kill_flatten": bool(kill[s] and log["targets"][s] == 0),
                    "flatten": bool(flatten)})
            after = {s: shares[s] * marks[s] for s in stocks}
            longs, shorts = sum(v for v in after.values() if v > 0), -sum(v for v in after.values() if v < 0)
            row = {"ts": ts, "date": day, "minute": minute, "n_planned": len(planned), "n_filled": n_filled,
                   "gross": longs + shorts, "long": longs, "short": shorts, "room_short": flags["room_short"],
                   "tie": flags["tie"], "n_requests": flags["n_requests"], "neutral": flags["neutral"] or ""}
            for s in stocks:
                row.update({f"{s}_net": log["net"][s], f"{s}_limit": _clean_limit(log["limits"].get(s)),
                            f"{s}_before": current[s], f"{s}_target": log["targets"][s], f"{s}_after": after[s],
                            f"{s}_kill": kill[s], f"{s}_limit_cut": s in flags["limit"], f"{s}_capped": s in flags["capped"]})
            step_rows.append(row)
        # ---- end of session: mark at the close (last bar before 16:00 / 13:00)
        close_ns = int((midnight + pd.Timedelta(minutes=int(close_min))).tz_convert("UTC").value)
        marks = {s: deps.bars[s].last_close_before(close_ns) for s in stocks}
        marks = {s: (m if np.isfinite(m) else prev_marks.get(s, float("nan"))) for s, m in marks.items()}
        value = {s: (shares[s] * marks[s] if shares[s] else 0.0) for s in stocks}
        pnl = cash + sum(value.values())
        longs, shorts = sum(v for v in value.values() if v > 0), -sum(v for v in value.values() if v < 0)
        daily_rows.append({"date": day, "net_pnl": pnl, "pnl": pnl - prev_pnl, "gross": longs + shorts, "long": longs,
                           "short": shorts, **{f"{s}_usd": value[s] for s in stocks},
                           **{f"{s}_shares": shares[s] for s in stocks}})
        prev_day, prev_marks, prev_pnl = day, marks, pnl

    stock_pnl = {s: stock_cash[s] + (shares[s] * prev_marks[s] if shares[s] else 0.0) for s in stocks}
    res = {"params": p, "variant": variant, "stocks": list(stocks), "steps": pd.DataFrame(step_rows),
           "orders": pd.DataFrame(order_rows), "daily": pd.DataFrame(daily_rows), "costs": costs,
           "stock_pnl": stock_pnl, "unfilled_orders": unfilled, "skipped_small_orders": skipped_small,
           "use_kill": use_kill, "use_stops": use_stops, "min_order_usd": min_order_usd, "first_step": first_step,
           "start": str(pd.Timestamp(start).date()), "end": str(pd.Timestamp(end).date()), "alloc_inputs": cpp_rows}
    res["summary"] = summarize_inventory(res)
    return res


def summarize_inventory(res: dict) -> dict:
    """Headline numbers of a replay: P&L before / after costs, Sharpe, drawdown, turnover, exposure, order counts,
    how often each rule bound, and how much of each stock's liquidity limit the book used."""
    steps, orders, daily, c = res["steps"], res["orders"], res["daily"], res["costs"]
    stocks, p = res["stocks"], res["params"]
    out = {"sessions": int(len(daily)), "steps": int(len(steps)), "orders": int(len(orders)),
           "unfilled_orders": res["unfilled_orders"], "skipped_small_orders": res["skipped_small_orders"]}
    if len(daily) == 0 or len(steps) == 0:
        return out
    net = float(daily["net_pnl"].iloc[-1])
    carry = c["borrow"] - c["dividends"]
    trade_costs = c["fee"] + c["half_spread"] + c["impact"]
    daily_pnl = daily["pnl"].to_numpy(dtype=float)
    sd = float(daily_pnl.std(ddof=1)) if len(daily_pnl) > 1 else float("nan")
    curve = np.concatenate([[0.0], daily["net_pnl"].to_numpy(dtype=float)])
    dd = curve - np.maximum.accumulate(curve)
    years = max(len(daily) / 252.0, 1e-9)
    traded = float(orders["notional"].sum()) if len(orders) else 0.0
    avg_gross = float(daily["gross"].mean())
    out.update({
        "net_pnl": net, "pnl_before_costs": net + trade_costs + carry, "trade_costs": trade_costs,
        "fee": c["fee"], "half_spread": c["half_spread"], "impact": c["impact"], "borrow": c["borrow"],
        "dividends": c["dividends"], "gross_cap_usd": p["gross_cap_usd"],
        "return_on_gross_cap": net / p["gross_cap_usd"], "annual_return_on_gross_cap": net / p["gross_cap_usd"] / years,
        "sharpe": float(daily_pnl.mean() / sd * np.sqrt(252)) if sd and np.isfinite(sd) and sd > 0 else float("nan"),
        "max_drawdown_usd": float(dd.min()), "max_drawdown_pct_of_cap": float(dd.min()) / p["gross_cap_usd"],
        "traded_usd": traded, "turnover_x_gross_per_year": traded / avg_gross / years if avg_gross > 0 else float("nan"),
        "avg_order_usd": traded / len(orders) if len(orders) else 0.0,
        "cost_bps_of_traded": trade_costs / traded * 1e4 if traded else float("nan"),
        "avg_gross": avg_gross, "peak_gross": float(daily["gross"].max()), "avg_long": float(daily["long"].mean()),
        "avg_short": float(daily["short"].mean()), "days_invested": int((daily["gross"] > 0).sum()),
        "stock_pnl": {s: float(v) for s, v in res["stock_pnl"].items()},
    })
    out["bind"] = {
        "steps": int(len(steps)),
        "steps_with_limit_cut": int(steps[[f"{s}_limit_cut" for s in stocks]].any(axis=1).sum()),
        "steps_room_short": int(steps["room_short"].sum()),
        "steps_tiebreak_decided": int(steps["tie"].sum()),
        "steps_neutrality_scaled": int((steps["neutral"] != "").sum()),
        "steps_part_cap_cut": int(steps[[f"{s}_capped" for s in stocks]].any(axis=1).sum()),
        "steps_kill_active": int(steps[[f"{s}_kill" for s in stocks]].any(axis=1).sum()),
        "limit_cut_by_stock": {s: int(steps[f"{s}_limit_cut"].sum()) for s in stocks},
        "kill_by_stock": {s: int(steps[f"{s}_kill"].sum()) for s in stocks},
        "kill_flatten_orders": int(orders["kill_flatten"].sum()) if len(orders) else 0}
    util = {}                                  # |position after the step| / limit, over steps where the limit is positive
    for s in stocks:
        lim = steps[f"{s}_limit"].to_numpy(dtype=float)
        pos = np.abs(steps[f"{s}_after"].to_numpy(dtype=float))
        ok = lim > 0
        u = pos[ok] / lim[ok]
        util[s] = {"mean": float(u.mean()) if len(u) else float("nan"),
                   "p95": float(np.quantile(u, 0.95)) if len(u) else float("nan"),
                   "share_at_limit": float((u >= 0.99).mean()) if len(u) else float("nan"),
                   "mean_limit_usd": float(lim[ok].mean()) if ok.any() else float("nan"),
                   "mean_abs_position_usd": float(pos.mean())}
    out["limit_use"] = util
    return out


def check_inventory_cpp(rows: list, exe=None, work_dir=None, params=None) -> dict:
    """Run the same allocate()+orders() inputs through `ml_trainer inventory` (contract C2) and compare with the Python
    answers digit for digit. rows = res['alloc_inputs'] of a replay_inventory(with_alloc_inputs=True) call."""
    import subprocess
    import tempfile
    from pathlib import Path
    from src.config import ROOT
    from src.bot import inventory as inv
    p = inv.with_defaults(params)
    if not exe:
        # build.sh calls the program ml_trainer.exe on every system; a CMake build on Linux / macOS may be called ml_trainer
        build = ROOT / "cpp" / "ml_trainer" / "build"
        exe = max((f for f in (build / "ml_trainer.exe", build / "ml_trainer") if f.is_file()),
                  key=lambda f: f.stat().st_mtime, default=build / "ml_trainer.exe")
    exe = Path(exe)
    if not exe.exists():
        return {"ran": False, "reason": f"{exe} not built (cpp/ml_trainer/build.sh)"}
    work = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="inv_cpp_"))
    work.mkdir(parents=True, exist_ok=True)
    with open(work / "steps.csv", "w", newline="") as f:
        f.write("step_id,stock,net_usd,current_usd,limit_usd,hour_usd_volume_now\n")
        for r in rows:                                            # repr() = shortest text that reads back exactly
            f.write("%d,%s,%r,%r,%r,%r\n" % (r[0], r[1], float(r[2]), float(r[3]), float(r[4]), float(r[5])))
    with open(work / "params.csv", "w", newline="") as f:
        f.write("key,value\n")
        for k in ("gross_cap_usd", "part_cap", "neutral_tol"):
            f.write("%s,%r\n" % (k, float(p[k])))
    try:
        proc = subprocess.run([str(exe), "inventory", "--steps", str(work / "steps.csv"), "--params", str(work / "params.csv"),
                               "--out", str(work / "out.csv")], capture_output=True, text=True, timeout=600)
    except OSError as e:                                          # e.g. a Windows build in a copied folder
        return {"ran": False, "reason": f"{exe} does not start here: {e}"}
    if proc.returncode != 0:
        return {"ran": False, "reason": f"ml_trainer exited {proc.returncode}: {proc.stderr.strip()[:300]}"}
    out = pd.read_csv(work / "out.csv", dtype={"stock": str}, float_precision="round_trip")
    if len(out) != len(rows):
        return {"ran": True, "steps": len({r[0] for r in rows}), "rows": len(rows), "mismatches": len(rows),
                "reason": "row count differs"}
    tgt_py = np.array([r[6] for r in rows], dtype=float)         # python's allocate() answer
    ord_py = np.array([r[7] for r in rows], dtype=float)         # python's orders() answer (0.0 = no order)
    bad = (out["target_usd"].to_numpy() != tgt_py) | (out["order_usd"].to_numpy() != ord_py)
    first = None
    if bad.any():
        i = int(np.argmax(bad))
        first = {"row": i, "python": [float(tgt_py[i]), float(ord_py[i])],
                 "cpp": [float(out["target_usd"].iloc[i]), float(out["order_usd"].iloc[i])]}
    return {"ran": True, "steps": len({r[0] for r in rows}), "rows": len(rows), "mismatches": int(bad.sum()),
            "first_mismatch": first, "work_dir": str(work)}
