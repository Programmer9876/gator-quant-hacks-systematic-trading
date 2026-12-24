"""
bt_crosscheck.py - independent backtrader cross-check of engine.run_trades.

Per ENGINE_SPEC: re-run the same trades through backtrader (daily bars, one
bt.feeds.PandasData per symbol, entry filled at the entry session's OPEN,
exit filled at the exit session's CLOSE, zero commission) and compare the
resulting per-trade gross returns to engine.run_trades(..., PriceStore(daily=
daily_ohlc, minute={}), CostModel.zero()) -- the engine's own "daily open
fill, no intraday" mode, so both sides price off the same bars and the same
fill rule. The point is to catch accounting bugs in engine.py's hand-rolled
day-by-day P&L math, not to re-litigate fill realism.

WHAT IT CANNOT SEE: the entry day, the exit day, whether the exit is at the open
or the close, and the hedge ratio are all read from the engine's own result, so
an engine that exits on the wrong day or sizes the hedge wrongly still agrees
with itself here. Those are checked by tests/test_lib_core_smoke.py,
tests/test_engine_final_owner_rules.py and tests/test_engine_owner_rules.py.

Note the empty dict, not None: per ENGINE_SPEC, PriceStore(minute=None) means
"lazily load data/raw/databento/ohlcv-1m/<SYM>.parquet from disk", which would
silently pull in real minute bars (if that file happens to exist) that have
nothing to do with the synthetic/caller-supplied `daily_ohlc` this function was
given -- breaking the "both sides price off the exact same bars" guarantee this
whole module exists to provide. `minute={}` is PriceStore's documented way to
say "no minute data for any symbol, use the daily_open fallback for every fill."

Two layers, so this module is useful (and testable) even before engine.py
exists, since it is being written in parallel by another agent:

  1. bt_round_trip() / combine_trade_legs() -- pure, engine-independent. Given
     one symbol's OHLC and an entry/exit date, bt_round_trip() runs an
     isolated one-position backtrader Cerebro to confirm the FILL MECHANICS
     (does a plain Market order really land on the entry day's open and the
     exit day's close, with no commission). combine_trade_legs() then does
     the (plain-arithmetic, not backtrader) basket+hedge weighting that turns
     a set of per-symbol long round-trip returns into one trade-level gross
     return, mirroring ENGINE_SPEC's leg-sizing convention.
  2. crosscheck_trades() -- the full integration: decomposes a real list of
     engine.Trade objects (+ engine.LegSpec) into legs, calls engine.run_trades
     for the "expected" answer, runs every leg through bt_round_trip(), combines
     them with combine_trade_legs(), and reports the per-trade max abs diff.
     This needs src.lib.engine/prices/costs; if they aren't importable yet
     this layer raises a clear RuntimeError (see the import block below) and
     the smoke test skips just that piece, rather than refusing to import the
     whole module (and so being untestable at all) just because a sibling
     module being built in parallel isn't ready yet.

Design note on overlapping trades: each (trade, leg) pair gets its OWN
isolated Cerebro/position (see bt_round_trip), rather than one shared book
with one position per symbol across all trades. ENGINE_SPEC explicitly allows
overlapping trades on the same symbol to "simply add" -- backtrader's
position accounting does not cleanly separate two overlapping round trips on
one data feed back into independent per-trade fills, so sharing a book would
risk silently wrong numbers for exactly the inputs this module exists to
check. Isolating each leg trades a bit of realism (no shared book) for an
unambiguous per-trade fill check, which is the job here.
"""
from __future__ import annotations

import math

import pandas as pd
import backtrader as bt

# engine.py / prices.py / costs.py are being built in parallel; import by the
# exact ENGINE_SPEC names, but don't let a missing sibling module make THIS
# module unimportable -- bt_round_trip()/combine_trade_legs() don't need them.
try:
    from src.lib.engine import Trade, LegSpec, run_trades, _to_naive_date  # noqa: F401
except ImportError:
    Trade = LegSpec = run_trades = _to_naive_date = None
try:
    from src.lib.prices import PriceStore
except ImportError:
    PriceStore = None
try:
    from src.lib.costs import CostModel
except ImportError:
    CostModel = None


def _coerce_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize one symbol's OHLC frame to a sorted, deduped, normalized
    DatetimeIndex with lowercase open/high/low/close/volume columns (volume
    defaults to 0 if absent). Accepts either a DatetimeIndex already or a
    'date'/'Date' column."""
    df = df.copy()
    df.columns = [str(c).lower() for c in df.columns]
    if not isinstance(df.index, pd.DatetimeIndex):
        if "date" not in df.columns:
            raise ValueError("OHLC frame needs a DatetimeIndex or a 'date' column")
        df = df.set_index("date")
    df.index = pd.to_datetime(df.index).normalize()
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    for col in ("open", "high", "low", "close"):
        if col not in df.columns:
            raise ValueError(f"OHLC frame is missing required column {col!r}")
    if "volume" not in df.columns:
        df.loc[:, "volume"] = 0.0
    return df[["open", "high", "low", "close", "volume"]]


def _split_by_symbol(daily_ohlc: pd.DataFrame) -> dict:
    """Split PriceStore's long daily shape (columns date, ticker, open, high,
    low, close, ...) into one coerced per-symbol OHLC frame, keyed by ticker."""
    df = daily_ohlc.copy()
    df.columns = [str(c).lower() for c in df.columns]
    if "ticker" not in df.columns:
        raise ValueError("daily_ohlc needs a 'ticker' column (PriceStore's long daily format)")
    return {str(ticker): _coerce_ohlc(g) for ticker, g in df.groupby("ticker")}


def bt_round_trip(symbol: str, bars: pd.DataFrame, entry_date, exit_date, size: float = 100.0,
                  exit_at_open: bool = False) -> dict:
    """Run ONE isolated backtrader Cerebro for a long round trip on `symbol`:
    buy filled at entry_date's OPEN, close filled at exit_date's CLOSE, zero
    commission. Always goes LONG regardless of the real trade's side -- this
    function exists to verify fill mechanics, not sign/weighting, which
    combine_trade_legs() applies afterwards in plain python, away from
    backtrader's own (margin-dependent) short-selling machinery.

    How the fill timing is guaranteed (verified empirically against
    backtrader 1.9.78.123 -- see the long comment below, this is the one part
    of the module where "be careful and verify" earns its keep):
      - Entry: the broker is cheat-on-open (`coo`, via `Cerebro(cheat_on_open=
        True)`) so a Market order submitted from the special `next_open()`
        hook on the entry_date bar fills using THAT bar's own open. Crucially
        the order is created with `coc=False`: with BOTH coo and coc enabled
        on the broker (needed below for the exit), backtrader's own
        `BackBroker._try_exec_market` checks `order.info.get('coc', True)`
        FIRST and defaults every order to the coc path -- so without this
        override the "entry" order would silently fill at the creation bar's
        CLOSE instead of the open. `next_open()` is never called for the very
        first bar backtrader loads (there must be a prior bar for it to use
        "yesterday's" signal with "today's" open), so the feed fed to Cerebro
        starts one session before entry_date purely so next_open fires on it.
      - Exit: the broker is cheat-on-close (`coc=True`), so a plain Market
        order submitted in the regular `next()` when the bar IS exit_date
        fills at that same bar's close (no early-hook trick needed here: the
        close is already fully known by the time `next()` runs for that bar).
        Empirically, backtrader only MATCHES a cheat-on-close order as part of
        processing the FOLLOWING bar (the order sits "Submitted" forever if
        exit_date is the last bar fed in), so one trailing session after
        exit_date is also required -- see the explicit check below.
      - Exit with `exit_at_open=True` (the D48 forced exit, exit_rule
        "open_on"): submitted from `next_open()` with `coc=False`, exactly
        like the entry, so it fills at exit_date's OPEN.

    Requires `bars` to contain at least one session strictly before
    entry_date (so next_open actually fires on the entry_date bar) AND at
    least one session strictly after exit_date (so the cheat-on-close exit
    order actually gets matched, not just submitted) -- both are checked
    explicitly below with a clear error naming which side is missing.

    Returns {"symbol", "entry_date", "exit_date", "bt_entry_fill",
    "bt_exit_fill", "bt_gross_ret", "expected_entry_fill",
    "expected_exit_fill"} -- the "expected_*" fields are read straight off
    `bars` (its open/close on those two sessions) so a caller/test can assert
    the backtrader fill matches; that assertion IS the cross-check.
    """
    bars = _coerce_ohlc(bars)
    entry_date = pd.Timestamp(entry_date).normalize()
    exit_date = pd.Timestamp(exit_date).normalize()
    if entry_date > exit_date:
        raise ValueError(f"{symbol}: entry_date {entry_date.date()} must not be after exit_date {exit_date.date()}")
    if exit_at_open and entry_date == exit_date:
        raise ValueError(f"{symbol}: cannot buy and sell at the same open ({exit_date.date()})")
    if entry_date not in bars.index:
        raise ValueError(f"{symbol}: entry_date {entry_date.date()} not in bars")
    if exit_date not in bars.index:
        raise ValueError(f"{symbol}: exit_date {exit_date.date()} not in bars")

    pos = bars.index.get_loc(entry_date)
    if pos == 0:
        raise ValueError(
            f"{symbol}: need at least one session of history before entry_date="
            f"{entry_date.date()} to place the previous-bar entry order (see docstring)"
        )
    pos_exit = bars.index.get_loc(exit_date)
    if pos_exit == len(bars.index) - 1:
        raise ValueError(
            f"{symbol}: need at least one session of history after exit_date="
            f"{exit_date.date()} -- backtrader only matches a cheat-on-close order "
            f"against the FOLLOWING bar's processing step, so without a trailing "
            f"session the exit order is submitted but never actually executed"
        )
    prev_entry_date = bars.index[pos - 1]
    next_after_exit = bars.index[pos_exit + 1]
    feed_df = bars.loc[prev_entry_date:next_after_exit].copy()
    feed_df["openinterest"] = 0.0

    class _RoundTripStrategy(bt.Strategy):
        params = dict(entry_date=entry_date.date(), exit_date=exit_date.date(), size=size)

        def __init__(self):
            self.entry_fill = None
            self.exit_fill = None
            self._entry_order = None
            self._exit_order = None

        def next_open(self):
            # Cheat-on-open hook: fires once per bar, before `next()`, with
            # only that bar's OPEN known. coc=False overrides the broker-wide
            # cheat-on-close default so THIS order still fills at the open
            # (see the docstring above for why that override is necessary).
            dt = self.datas[0].datetime.date(0)
            if dt == self.p.entry_date and self._entry_order is None:
                self._entry_order = self.buy(size=self.p.size, coc=False)
            elif exit_at_open and dt == self.p.exit_date and self.position and self._exit_order is None:
                self._exit_order = self.close(coc=False)

        def next(self):
            dt = self.datas[0].datetime.date(0)
            if dt == self.p.exit_date and self.position and self._exit_order is None:
                self._exit_order = self.close()  # broker coc=True -> fills at this bar's close

        def notify_order(self, order):
            # backtrader delivers a CLONE of the order to notify_order (see
            # BackBroker.notify: `self.notifs.append(order.clone())`), so
            # identity checks against self._entry_order/_exit_order never
            # match; isbuy()/issell() survives the clone and is unambiguous
            # here since each round trip submits exactly one buy, one sell.
            if order.status != order.Completed:
                return
            if order.isbuy():
                self.entry_fill = float(order.executed.price)
            else:
                self.exit_fill = float(order.executed.price)

    cerebro = bt.Cerebro(stdstats=False, cheat_on_open=True)  # enables the next_open() hook
    cerebro.broker.set_coc(True)                   # same-bar close fill for the exit order
    cerebro.broker.setcommission(commission=0.0)   # no costs, per ENGINE_SPEC
    # This function only checks FILL MECHANICS (does a Market order land on the right bar's
    # open/close), not capital adequacy -- backtrader's default starting cash ($10,000) is an
    # unrelated artifact that can silently margin-reject the entry order for a higher-priced
    # symbol (e.g. size=100 @ ~$140/share = $14,000 > $10,000), leaving entry_fill/exit_fill as
    # None with no obvious error. Set cash far above anything size*price could realistically hit.
    cerebro.broker.setcash(1e12)
    cerebro.adddata(bt.feeds.PandasData(dataname=feed_df, name=symbol))
    cerebro.addstrategy(_RoundTripStrategy)
    strat = cerebro.run()[0]

    if strat.entry_fill is None or strat.exit_fill is None:
        raise RuntimeError(
            f"{symbol}: backtrader did not complete both fills for the round trip "
            f"{entry_date.date()} -> {exit_date.date()} "
            f"(entry={strat.entry_fill}, exit={strat.exit_fill})"
        )
    return {
        "symbol": symbol,
        "entry_date": entry_date,
        "exit_date": exit_date,
        "bt_entry_fill": strat.entry_fill,
        "bt_exit_fill": strat.exit_fill,
        "bt_gross_ret": strat.exit_fill / strat.entry_fill - 1.0,
        "expected_entry_fill": float(bars.loc[entry_date, "open"]),
        "expected_exit_fill": float(bars.loc[exit_date, "open" if exit_at_open else "close"]),
    }


def combine_trade_legs(leg_rets: dict, basket: list, hedge: list, hedge_ratio: float, side: float) -> float:
    """Combine per-symbol LONG round-trip returns (from bt_round_trip -- each
    the return of simply being long that symbol over [d0, d1]) into one
    trade-level gross return, mirroring ENGINE_SPEC's leg sizing:
      - basket legs: equal weight, direction = `side` (+1 for weight>=0 /
        a "long the basket" trade, -1 for weight<0), fraction 1/len(basket) each.
      - hedge legs: equal weight, ALWAYS the opposite direction of the
        basket, total fraction = hedge_ratio (1.0 for hedge_mode="dollar",
        beta for hedge_mode="beta"), split 1/len(hedge) each.
    Returns gross_ret as a fraction of |weight|*base_notional -- the same
    per-unit convention as engine.run_trades' `trades.gross_ret` column.
    """
    if not basket:
        raise ValueError("combine_trade_legs: basket is empty")
    basket_ret = side * sum(leg_rets[s] for s in basket) / len(basket)
    hedge_ret = 0.0
    if hedge and hedge_ratio:
        hedge_ret = -side * hedge_ratio * sum(leg_rets[s] for s in hedge) / len(hedge)
    return basket_ret + hedge_ret


def crosscheck_trades(trades, legs, daily_ohlc: pd.DataFrame, base_notional: float = 1_000_000.0,
                       sample: str = "dev", size: float = 100.0) -> dict:
    """Independently re-derive every (non-skipped) trade's gross return via
    backtrader fills and compare it to engine.run_trades' own gross_ret.

    trades, legs : the same objects you'd pass to engine.run_trades
        (list[engine.Trade], engine.LegSpec).
    daily_ohlc   : long-format DataFrame [date, ticker, open, high, low,
        close, ...] -- PriceStore's `daily` shape. Used BOTH to build
        PriceStore(daily=daily_ohlc, minute={}) for the engine run (per
        ENGINE_SPEC: "same daily-open fill rule" -- minute={}, NOT None, so
        PriceStore never lazy-loads real parquet files from disk underneath
        this synthetic/caller-supplied daily_ohlc; see the module docstring)
        and to build the backtrader feeds, so both sides price off the
        exact same bars.
    sample : forwarded to engine.run_trades (default "dev" so this never
        touches the holdout unless the caller explicitly overrides AND
        config.allow_holdout() is True -- run_trades itself enforces that).
    size   : shares used for every backtrader order; cancels out of the
        return (a pure ratio), so any positive number works.

    Returns {"per_trade": DataFrame, "max_abs_diff": float, "n_trades": int,
    "n_legs": int}. per_trade columns: sleeve, signal_month, d0, d1, weight,
    engine_gross_ret, bt_gross_ret, abs_diff. A NaN/inf return on either side is
    reported as abs_diff = inf (never silently skipped -- see below).

    Expected residual on REAL data: the engine marks days after d0 on adj_close
    (total return: dividends count), backtrader only ever uses unadjusted
    close(d1)/open(d0), so with real adj_close != close the two legitimately
    differ by the adjustment drift (~1e-2 on the real MGM/WYNN/RRR/BYD/SPY file),
    and max_abs_diff will NOT be < 1e-6. To check the ACCOUNTING on real data,
    pass a copy of daily_ohlc with adj_close set equal to close (then both sides
    agree to ~1e-15, confirmed on every real sleeve A / B_live / C20 trade list);
    tests/test_engine_crosscheck.py::test_crosscheck_detects_adjustment_residual
    pins the residual's exact size on synthetic data.
    """
    if any(x is None for x in (Trade, LegSpec, run_trades, PriceStore, CostModel)):
        raise RuntimeError(
            "bt_crosscheck.crosscheck_trades needs src.lib.engine/prices/costs, which "
            "are not importable yet (built in parallel) -- bt_round_trip() and "
            "combine_trade_legs() work standalone and are covered by the smoke test "
            "regardless; re-run once the sibling modules land."
        )

    prices = PriceStore(daily=daily_ohlc, minute={})
    result = run_trades(trades, legs, prices, CostModel.zero(), base_notional=base_notional, sample=sample)
    engine_trades = result.trades
    symbol_frames = _split_by_symbol(daily_ohlc)

    rows = []
    n_legs = 0
    for i, trow in engine_trades.iterrows():
        reason = trow.get("skipped_reason")
        if pd.notna(reason) and str(reason) != "":
            # Engine itself skipped this trade -- nothing to check. Per OWNER DECISION #5
            # (notes/ENGINE_SPEC.md), this now includes weight==0 trades
            # (skipped_reason="zero_weight"): a zero-weight signal has no real side to cross-check,
            # and comparing engine's 0.0 against a nonzero backtrader per-unit basket return would
            # be a false mismatch, not a bug -- run_trades skipping it up front avoids that here for
            # free. It also now includes "leg_fill_mismatch" trades (owner decision #1), which never
            # had a single shared (d0, d1) to even build a backtrader book from.
            continue

        d0, d1 = pd.Timestamp(trow["d0"]), pd.Timestamp(trow["d1"])
        weight = float(trow["weight"])
        side = 1.0 if weight >= 0 else -1.0
        hedge_ratio = trow.get("hedge_ratio", 0.0)
        hedge_ratio = float(hedge_ratio) if pd.notna(hedge_ratio) else 0.0

        # Apply universe_filter on the SAME date the engine does (the info_ts calendar date, in
        # New York time) -- not on d0. The engine has to filter before it knows d0 (d0 IS the
        # first surviving basket symbol's fill date), so the info date is the only consistent
        # choice; using d0 here made the two sides disagree whenever the filter flipped between
        # the info date and the fill date (round-4 fix).
        uf = legs.universe_filter
        filter_date = _to_naive_date(trow["info_ts"])
        basket = [s for s in legs.long_basket if uf is None or uf(s, filter_date)]
        hedge_syms = [] if legs.hedge_mode == "none" else [s for s in legs.hedge if uf is None or uf(s, filter_date)]
        if not basket:
            continue  # nothing left to cross-check for this trade

        leg_rets = {}
        for s in set(basket) | set(hedge_syms):
            frame = symbol_frames.get(s)
            if frame is None:
                raise KeyError(f"daily_ohlc has no rows for symbol {s!r} (trade row {i})")
            if d1 == frame.index[-1]:
                # backtrader fills a close order while it processes the next bar: repeat the last one
                # (a trade closed at the last bar of a stock that stopped trading ends exactly here)
                frame = pd.concat([frame, frame.iloc[[-1]].set_axis([d1 + pd.Timedelta(days=1)])])
            leg_rets[s] = bt_round_trip(s, frame, d0, d1, size=size,
                                        exit_at_open=trow.get("exit_at") == "open")["bt_gross_ret"]
        n_legs += len(leg_rets)

        bt_gross = combine_trade_legs(leg_rets, basket, hedge_syms, hedge_ratio, side)
        engine_gross = float(trow["gross_ret"])
        if math.isfinite(engine_gross) and math.isfinite(bt_gross):
            abs_diff = abs(engine_gross - bt_gross)
        else:
            # A NaN or inf on EITHER side is not agreement -- it is an unbounded disagreement, so
            # record an infinite difference. (Round-4 fix: `abs(nan - x)` is nan, and pandas'
            # .max() silently skips nan, so such a trade used to vanish from max_abs_diff and the
            # cross-check reported PASS on a trade it never actually compared.)
            abs_diff = float("inf")
        rows.append({
            "sleeve": trow.get("sleeve"),
            "signal_month": trow.get("signal_month"),
            "d0": d0, "d1": d1, "weight": weight,
            "engine_gross_ret": engine_gross,
            "bt_gross_ret": bt_gross,
            "abs_diff": abs_diff,
        })

    per_trade = pd.DataFrame(rows)
    # skipna=False: belt and braces -- a nan in abs_diff (there should be none now) must surface
    # as a nan max, never be skipped over.
    max_abs_diff = float(per_trade["abs_diff"].max(skipna=False)) if len(per_trade) else float("nan")
    return {
        "per_trade": per_trade,
        "max_abs_diff": max_abs_diff,
        "n_trades": len(per_trade),
        "n_legs": n_legs,
    }
