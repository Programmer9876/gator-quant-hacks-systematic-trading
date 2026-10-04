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
   17:00 paper run no longer holds it a session too long.
2. OWNER DECISION #1 (notes/ENGINE_SPEC.md "OWNER DECISIONS"): the engine voids a whole trade
   (`skipped_reason="leg_fill_mismatch"`) when its legs would fill on different sessions or via
   different sources. `trade_executable` applies the SAME test (and the engine's
   `exit_before_entry` skip), so the bot never takes a trade the backtest did not. `live_trades`
   still returns every live CANDIDATE; the filter runs in `plan_targets` / `shares_held_through`.
   A leg whose fill cannot be looked up yet (live, today's bar not printed) cannot be judged and
   is NOT voided -- a live market order simply fills.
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
   until the next session's. Until that close has printed the trade is held back from the orders
   (it stays in `targets`, the book the strategy wants, but not in `fillable_targets`).
"""
from __future__ import annotations

import dataclasses
import math
from collections import defaultdict
from datetime import time as dtime
from typing import Optional

import pandas as pd

from src.config import CORE, CZR_LAST_DAY, HEDGE_PRIMARY, TZ
from src.lib import calendar as calendar_lib
from src.lib import sleeves
from src.lib.engine import LegSpec
from src.lib.factors import as_of as factors_as_of
from src.lib.ledger import as_et, first_close_at_or_after, leg_notionals, quote_as_of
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
    ("hold_days", n) -> n sessions after d0."""
    kind, val = exit_rule
    if kind == "close_on":
        return _as_naive_date(calendar_lib.next_trading_day(_as_naive_date(val), include_self=True))
    if kind == "hold_days":
        return _as_naive_date(calendar_lib.shift_trading_days(d0, int(val)))
    raise ValueError(f"Trade.exit_rule: unknown kind {kind!r} (expected 'close_on' or 'hold_days')")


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
    if ts >= calendar_lib.session_open_close(exit_d)[1]:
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


def trade_executable(trade, legs: LegSpec, prices, as_of_ts=None) -> bool:
    """
    True if the ENGINE would take this trade (owner decision #1: all legs fill on one session via
    one source, or the whole trade is voided; plus its `exit_before_entry` skip). False for a trade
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
    return _fills_agree(trade, basket, hedge, fills)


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
        beta = _ew_beta(prices, basket, hedge, before)
        return 0.0 if pd.isna(beta) else float(beta)
    raise ValueError(f"LegSpec.hedge_mode must be 'dollar','beta' or 'none', got {legs.hedge_mode!r}")


def _plan_trade(trade, legs: LegSpec, prices, base_notional: float, sizing: str, enforce_rule1: bool,
                as_of_ts=None):
    """
    One trade -> (shares {sym: signed int}, price {sym: sizing price}), or None if owner decision
    #1 voids it (only when `enforce_rule1`). The share count depends ONLY on the trade itself and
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

    notionals = leg_notionals(weight, _hedge_ratio(trade, legs, prices, basket, hedge, sizing),
                               legs.hedge_mode, basket, hedge, base_notional)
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
    return _plan_trade(trade, legs, prices, base_notional, sizing, enforce_rule1=False)[0]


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
    are live (that happened before this call); it no longer reaches the model."""
    out, model_weight = [], {}
    factors_at: dict = {}                      # decision date -> factors known then (shared by trades with the same one)
    for tr in trades:
        tr = dataclasses.replace(tr)
        if tr.sleeve == "A":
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


def plan_targets(as_of_ts, data_snapshot: dict, model=None, base_notional: float = BASE_NOTIONAL_DEFAULT,
                 sizing: str = "quote") -> dict:
    """
    Everything `target_positions` computes, plus what a daily report and the paper broker need:
      {"targets":   {symbol: target_shares},
       "notionals": {symbol: signed planned dollars = shares * the price each trade was sized at},
       "trades":    [one dict per live CANDIDATE trade: sleeve, signal_month, z, raw_signal,
                     rule_weight, model_weight, weight, info_ts, entry_session, exit_session,
                     executable, shares, first_print, priced],
       "fillable_targets" / "fillable_notionals": the same two books restricted to the trades a
                     paper bot that prices off daily closes may fill NOW (see below),
       "floors":    {symbol: the latest info_ts among ALL executable live trades that trade it}}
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
    the first run after `first_print`. Exits are never held back (a rule-based exit needs no signal).
    """
    md = data_snapshot["model_data"]
    prices = data_snapshot["prices"]
    legs = data_snapshot.get("legs", DEFAULT_LEGS)
    as_of_ts = as_et(as_of_ts)

    cands = live_trades(as_of_ts, md, sleeve_params=data_snapshot.get("sleeve_params"),
                        trades=data_snapshot.get("trades"))
    rule_weight = {(tr.sleeve, tr.signal_month): tr.weight for tr in cands}
    model_weight: dict = {}
    if model is not None:
        cands, model_weight = _apply_model(cands, as_of_ts, model)

    # Only the live "quote" path judges owner decision #1 as of the clock; the replay's "fill" path must
    # reproduce the backtest's void-or-keep decisions bar for bar, bars after as_of_ts included.
    plans = _plans_for(cands, legs, prices, base_notional, sizing, as_of_ts=as_of_ts if sizing == "quote" else None)
    targets, notionals = _sum_plans(plans)

    # Which trades may a paper bot fill now? Those whose first post-signal close has printed.
    priced = {id(tr): first_close_at_or_after(tr.info_ts) <= as_of_ts for tr, _plan in plans}
    fillable_targets, fillable_notionals = _sum_plans([(tr, plan) for tr, plan in plans if priced[id(tr)]])
    # The newest signal on each symbol (priced or not): the paper broker will not trade a symbol at a
    # close older than this, so a trade that is still waiting also holds back the older trades' share
    # of that symbol's order -- one net order per symbol never mixes a stale price into a fresh signal.
    floors: dict = {}
    for tr, plan in plans:
        if plan is not None:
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
