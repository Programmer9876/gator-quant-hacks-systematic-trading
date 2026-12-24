"""
ledger.py -- ENGINE v2 ADDENDUM: a share-level accounting ledger built on top of
engine.run_trades()'s output. See notes/ENGINE_SPEC.md "ENGINE v2 ADDENDUM" for the owner's
request ("the trading bot must have the usual P&L, positions, fees, the model etc.").

This file is OWNED by the ledger_bot job. It does not edit src/lib/engine.py, prices.py or
costs.py -- it only reads their documented public contracts (Trade/LegSpec/BacktestResult,
PriceStore.entry_price/close/adj_close/sigma_adv, CostModel.side_cost/borrow_cost, and the
plain dataclass fields CostModel exposes) and re-derives a parallel, SHARE-LEVEL accounting of
the exact same trades.

-------------------------------------------------------------------------------------------
SIGNATURE NOTE (deliberate, documented deviation from the addendum's literal text)
-------------------------------------------------------------------------------------------
The addendum's pseudocode reads: `build_ledger(result: BacktestResult, prices, costs,
start_capital=10e6)`. That alone is not enough information to reconstruct PER-SYMBOL fills:
`BacktestResult.trades` (notes/ENGINE_SPEC.md "Module: src/lib/engine.py") only carries
aggregate `basket_ret`/`hedge_ret`/`hedge_ratio` per trade -- it never says which tickers made
up the basket/hedge, or what `base_notional` the run used. Both of those live in objects the
caller already has (the `LegSpec` it built, and the `base_notional` it passed to
`run_trades`), so `build_ledger` takes them as two extra parameters:

    build_ledger(result, legs, prices, costs, base_notional=1_000_000.0,
                 start_capital=10_000_000.0, corporate_actions=None)

Everything else needed per trade (sleeve, signal_month, info_ts, d0, d1, weight, hedge_ratio,
fill_source) is already a column on `result.trades`. `prices.entry_price(sym, info_ts)` is a
pure function of (symbol, timestamp) -- independent of the aggregate return math -- so calling
it again here reproduces EXACTLY the same per-leg fill engine.run_trades used internally, just
decomposed to one row per symbol instead of rolled into one basket_ret/hedge_ret number, and
then rounded to whole shares.

-------------------------------------------------------------------------------------------
Design
-------------------------------------------------------------------------------------------
- Share rounding: shares = int(notional / fill_price) -- Python's int() truncates TOWARD ZERO
  for floats, matching "integer shares rounded toward zero". The leftover
  (|notional| - |shares*fill_price|) is the "share-rounding residual": it is noted per fill in the
  `residual_cash` column of the opening fill (0.0 on the closing fill, which sells everything),
  and its effect on P&L is what `reconcile()` reports in total. A leg whose notional rounds to
  exactly 0 shares simply does not trade (no fill row) -- realistic for a tiny leg notional
  relative to price.
- No intra-trade rebalancing (same as engine.py): a leg's share count is constant from its
  entry fill to its exit fill, so there are exactly two fills per leg per trade (open at
  `info_ts` via PriceStore.entry_price, close at the unadjusted close of `d1`; a trade the engine
  closed at the OPEN of `d1` -- `exit_at` "open", the D48 forced exit -- is sold at that open, the
  same price the bot gets).
- Fees are split into commission / spread / impact by reading CostModel's own public fields
  directly (fee_bps; half_spread_bps/default_half_spread_bps * spread_mult; impact_k * sigma *
  sqrt(notional/adv)) -- the same formula CostModel.side_cost() computes as one number (see
  notes/ENGINE_SPEC.md "Module: src/lib/costs.py"). `leg_fee_breakdown` asserts its three parts
  sum to CostModel.side_cost()'s own number, so this file can never silently drift out of sync
  with costs.py's formula.
- Dividends: credited (long) / debited (short) on a leg's held shares at the ex-date, from
  data/corporate_actions.csv (date, ticker, dividend, split_ratio), for any ex-date with
  d0 < ex_date <= d1 (the standard "must hold through the ex-date" rule, approximated here as
  "already entered strictly before the ex-date, not yet exited"). Splits are NOT applied (none
  of MGM/WYNN/RRR/BYD/SPY/CZR/LVS split during the dev sample at the time of writing); a nonzero
  split_ratio on a traded symbol is flagged via a warning, not silently ignored.
- Mark-to-market uses the UNADJUSTED close (PriceStore.close), not adj_close, because dividends
  are booked explicitly as their own cash flow here (see account.dividends) -- booking them AGAIN
  via adj_close's implicit back-adjustment would double count them. This is the one place this
  module's economics differ from engine.py's own day-to-day drift (engine marks with adj_close
  ratios, the standard shortcut for a dividend-inclusive total return WITHOUT a separate cash
  ledger). `reconcile()` reports the resulting gap (on top of the share-rounding residual) as a
  single combined dollar residual against engine's own daily net P&L; tests/test_ledger_bot.py
  exercises both a no-dividend case (residual should be pure, tiny share-rounding noise) and a
  with-dividend case (residual explained by the methodology difference, bounded and reported).
- Positions are tracked with the standard moving-average-cost method, once for the whole
  portfolio ("ALL") and once per sleeve, so overlapping trades on the same symbol (allowed per
  ENGINE_SPEC: "Overlapping trades are allowed and simply add") blend correctly. The "ALL" book
  is the one true economic position (and the only one the `account` table's identity is built
  from); the per-sleeve books are an attribution view for the daily report, not a second set of
  real cash flows.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import DATA, TZ
from src.lib import calendar as calendar_lib

# `residual_cash` (ENGINE_SPEC addendum: "integer shares rounded toward zero ... residual cash
# noted") = |intended leg notional| - |shares * price| on an OPENING fill, i.e. the dollars of the
# target the whole-share rounding left undeployed; 0.0 on a closing fill (the whole position is
# sold), NaN where the intended notional is unknown (the paper broker only ever sees share counts).
FILLS_COLUMNS = [
    "fill_id", "trade_id", "sleeve", "ts", "symbol", "side", "shares", "price", "notional",
    "fee_commission", "fee_spread", "fee_impact", "fee_total", "liquidity_source", "residual_cash",
]
POSITIONS_COLUMNS = [
    "date", "symbol", "sleeve", "shares", "avg_cost", "close_px", "market_value",
    "unrealized_pnl", "realized_pnl_cum",
]
ACCOUNT_COLUMNS = [
    "date", "cash", "long_mv", "short_mv", "gross_exposure", "net_exposure", "leverage",
    "equity", "realized_pnl", "unrealized_pnl", "fees_total", "borrow_cost", "dividends",
    "net_pnl", "drawdown",
]

_CORP_ACTIONS_CSV = DATA / "corporate_actions.csv"
# SPY and most traded names pay quarterly, so a complete file always has a row in the last 100 days.
MAX_ACTIONS_AGE_DAYS = 100


@dataclass
class RiskLimits:
    """
    Shared risk-limit constants (ENGINE_SPEC addendum: "risk limits: max gross exposure (default
    4x base notional), per-name cap, daily loss kill-switch (variant), no new entries when data
    stale"). Defined here (the ledger owns the accounting these limits are measured against) and
    imported by src/bot/paper_broker.py, which is where they are actually ENFORCED at order time
    -- a historical ledger reconstruction never needs to reject a trade that already happened.

    Enforced today: the gross cap and the per-name cap (both on the PLAN's notionals when the caller
    supplies them -- see PaperBroker._risk_check) and the stale-data entry block. NOT enforced:
    `daily_loss_kill_mult`, the addendum's "(variant)" kill-switch -- a placeholder for that
    variant, so it does nothing until it is wired in.
    """
    max_gross_exposure_mult: float = 4.0   # x base_notional
    per_name_cap_mult: float = 2.0         # x base_notional, per symbol
    daily_loss_kill_mult: float = -0.05    # variant, NOT enforced yet: flatten if daily net_pnl < this x base_notional
    max_data_staleness_days: int = 3       # "no new entries when data stale"


def check_risk(proposed_notional_by_symbol: dict, base_notional: float,
                limits: RiskLimits = RiskLimits()) -> list:
    """
    Pure function: given the notional the bot is about to put on PER SYMBOL (signed dollars) and
    the base notional used for sizing, return a list of human-readable violation strings (empty
    if none). Used by src/bot/paper_broker.py before sending orders; also usable by tests/ad-hoc
    checks on a finished backtest. Does not touch cash/positions -- just arithmetic on the
    proposed notionals.
    """
    violations = []
    gross = sum(abs(n) for n in proposed_notional_by_symbol.values())
    if gross > limits.max_gross_exposure_mult * base_notional:
        violations.append(
            f"gross exposure {gross:,.0f} exceeds {limits.max_gross_exposure_mult}x base notional "
            f"({limits.max_gross_exposure_mult * base_notional:,.0f})"
        )
    for sym, n in proposed_notional_by_symbol.items():
        cap = limits.per_name_cap_mult * base_notional
        if abs(n) > cap:
            violations.append(f"{sym}: notional {n:,.0f} exceeds per-name cap {cap:,.0f}")
    return violations


# =================================================================================================
# Quotes -- "what price is KNOWN at time ts" (shared by src/bot/strategy.py and paper_broker.py)
# =================================================================================================
# A live or paper caller can never see a bar that has not printed yet, so anything the bot does
# "as of" a moment (size an order, check a risk limit, mark the book) must use a price that was
# already public then. PriceStore.entry_price is deliberately NOT that: it is the backtest's
# FORWARD-looking "first bar at or after ts" search. These helpers only ever look backwards.
def as_et(ts) -> pd.Timestamp:
    """Any timestamp -> tz-aware America/New_York (a naive input is read as ET wall time, the same
    convention PriceStore.entry_price uses)."""
    ts = pd.Timestamp(ts)
    return ts.tz_localize(TZ) if ts.tzinfo is None else ts.tz_convert(TZ)


def last_completed_session(ts) -> pd.Timestamp:
    """The most recent NYSE session (naive date) whose CLOSE has already happened at `ts`.
    ts at/after its own session's close -> that session; before the close, or on a weekend/holiday
    -> the session before. (Early closes use calendar.session_open_close, so 13:00 counts.)"""
    ts = as_et(ts)
    d = pd.Timestamp(ts.date())
    if calendar_lib.is_trading_day(d) and ts >= calendar_lib.session_open_close(d)[1]:
        return d
    return calendar_lib.prev_trading_day(d, include_self=False)


def quote_with_ts(prices, sym: str, ts, max_back: int = 10) -> tuple:
    """
    (price, printed_at): the latest daily CLOSE of `sym` already published at `ts` AND the moment
    that close printed (the close of its session, tz-aware ET; 13:00 on an early-close day). Same
    search as `quote_as_of` (the close of `last_completed_session(ts)`, stepping back one session
    at a time over a data gap, at most `max_back` sessions); raises ValueError if none is found.

    `printed_at` is what lets a caller refuse a quote that is older than the information it is
    about to trade on (the paper broker's "never fill at a price printed before the signal" rule,
    ROUND-5 review finding): compare it with the trade's `info_ts`.
    """
    d = last_completed_session(ts)
    for _ in range(max_back):
        try:
            return float(prices.close(sym, d)), calendar_lib.session_open_close(d)[1]
        except KeyError:
            d = calendar_lib.prev_trading_day(d, include_self=False)
    raise ValueError(f"No daily close for {sym} within {max_back} sessions before {as_et(ts)}")


def quote_as_of(prices, sym: str, ts, max_back: int = 10) -> float:
    """
    The latest daily CLOSE of `sym` already published at `ts` (the "last quote" when there is no
    live feed): the close of `last_completed_session(ts)`, stepping back one session at a time
    over a data gap (at most `max_back` sessions). Raises ValueError if none is found -- it never
    peeks at a bar that has not printed yet, so it cannot fail just because today's bar is missing.
    """
    return quote_with_ts(prices, sym, ts, max_back=max_back)[0]


def first_close_at_or_after(ts) -> pd.Timestamp:
    """
    When the FIRST daily close at/after `ts` prints: the close time (tz-aware ET) of the first NYSE
    session whose close is >= ts. A signal that becomes public at 17:00 ET on a session day is
    followed by the NEXT session's close (the same-day close printed an hour before it existed); a
    09:30 signal is followed by that day's own close. Calendar arithmetic only -- no price data.
    This is the earliest a paper bot that prices off daily closes can fill a trade whose
    information arrived at `ts` (`strategy.plan_targets` uses it to hold an order back until then).
    """
    ts = as_et(ts)
    d = calendar_lib.next_trading_day(pd.Timestamp(ts.date()), include_self=True)
    close = calendar_lib.session_open_close(d)[1]
    while close < ts:
        d = calendar_lib.next_trading_day(d, include_self=False)
        close = calendar_lib.session_open_close(d)[1]
    return close


def reference_price(prices, sym: str, ts) -> float:
    """
    `quote_as_of`, with ONE fallback for a book that has no earlier history at all (the very first
    day of a data set): the close of ts's own calendar date. Used for risk sizing and marking the
    book to market -- never as a fill price. Raises ValueError if neither exists.
    """
    try:
        return quote_as_of(prices, sym, ts)
    except ValueError:
        d = pd.Timestamp(as_et(ts).date())
        try:
            return float(prices.close(sym, d))
        except KeyError as exc:
            raise ValueError(f"No reference price for {sym} at/before {as_et(ts)}") from exc


# =================================================================================================
# Small internal helpers
# =================================================================================================
def _to_date(ts) -> pd.Timestamp:
    """tz-aware or naive timestamp -> normalized (midnight), tz-naive pd.Timestamp (a 'date').
    A tz-aware input is converted to New York time FIRST, so a UTC stamp of an evening fill does not
    hand back the next UTC calendar day."""
    ts = pd.Timestamp(ts)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(TZ).tz_localize(None)
    return ts.normalize()


def _active_symbols(symbols, universe_filter, date) -> list:
    """Same contract as engine.py's private helper of the same name (not imported -- it's a
    private name in another job's module): keep sym if there's no filter or it returns True."""
    if universe_filter is None:
        return list(symbols)
    return [s for s in symbols if universe_filter(s, date)]


def leg_notionals(weight: float, hedge_ratio: float, hedge_mode: str,
                    active_basket: list, active_hedge: list, base_notional: float) -> dict:
    """Signed dollar notional per symbol at entry -- identical formula to engine.run_trades."""
    leg_notional = {sym: weight * base_notional / len(active_basket) for sym in active_basket}
    if active_hedge and hedge_mode != "none":
        hedge_total = -weight * hedge_ratio * base_notional
        for sym in active_hedge:
            leg_notional[sym] = hedge_total / len(active_hedge)
    return leg_notional


def leg_fee_breakdown(costs, sym: str, notional_mag: float, sigma_daily, adv_dollars) -> tuple:
    """
    (commission, spread, impact, total) dollar fees for ONE side of one leg, decomposing
    CostModel.side_cost()'s formula (notes/ENGINE_SPEC.md "Module: src/lib/costs.py") into its
    three named parts. Asserts the parts sum to CostModel.side_cost()'s own number so this file
    can't silently drift out of sync with costs.py.
    """
    import math

    notional_mag = abs(notional_mag)
    commission = costs.fee_bps * 1e-4 * notional_mag
    half_spread_bps = costs.half_spread_bps.get(sym.upper(), costs.default_half_spread_bps)
    spread = costs.spread_mult * half_spread_bps * 1e-4 * notional_mag
    if (adv_dollars is None or sigma_daily is None or pd.isna(adv_dollars) or pd.isna(sigma_daily)
            or adv_dollars <= 0):
        impact = 0.0
    else:
        impact = costs.impact_k * sigma_daily * math.sqrt(notional_mag / adv_dollars) * notional_mag
    total = commission + spread + impact

    expected_frac = costs.side_cost(sym, notional_mag, sigma_daily, adv_dollars)
    expected_total = expected_frac * notional_mag
    tol = 1e-6 * max(1.0, notional_mag)
    assert abs(total - expected_total) < tol, (
        f"leg_fee_breakdown drifted from CostModel.side_cost for {sym}: "
        f"{total} vs {expected_total}"
    )
    return commission, spread, impact, total


def load_corporate_actions(path=None) -> pd.DataFrame:
    """Read data/corporate_actions.csv (date, ticker, dividend, split_ratio). If the file isn't
    there (or has no rows) but the daily prices next to it are, raises FileNotFoundError: the account
    would book no dividends at all and nobody would notice. Rows that stop long before those prices
    are reported (`warn_if_actions_are_old`). With neither file (synthetic prices) it returns an empty
    frame with the right columns. To leave dividends out on purpose, pass an explicit empty table
    instead of relying on this default. Public (not just build_ledger's own default) because
    src/bot/paper_broker.py reuses it too, for the SAME dividend accounting rule on the live/replay
    side -- see ENGINE_SPEC addendum: "applies the SAME CostModel"."""
    path = Path(path) if path is not None else _CORP_ACTIONS_CSV
    if path.exists():
        df = pd.read_csv(path, parse_dates=["date"])
    else:
        df = pd.DataFrame(columns=["date", "ticker", "dividend", "split_ratio"])
    prices_csv = path.with_name("ohlcv_daily.csv")
    if prices_csv.exists():
        if df.empty:
            raise FileNotFoundError(
                f"{path} is missing or has no rows although the daily prices next to it are there, so no dividend "
                f"would be booked. Build both files with `python -m src.step0f_market_data`, or pass "
                f"corporate_actions explicitly (an empty table = no dividends)."
            )
        warn_if_actions_are_old(df, pd.read_csv(prices_csv, usecols=["date"], parse_dates=["date"])["date"].max())
    return df


_load_corporate_actions = load_corporate_actions  # back-compat alias (old private name)


def warn_if_actions_are_old(corp_actions: pd.DataFrame, last_day) -> bool:
    """Warn (and return True) when the newest row of the dividend file lies more than MAX_ACTIONS_AGE_DAYS
    before `last_day`, the last session it is used for: the dividends paid since then would be missing."""
    if corp_actions.empty or pd.isna(last_day):          # NaT: a price file without rows
        return False
    newest = _to_date(corp_actions["date"].max())
    if (_to_date(last_day) - newest).days > MAX_ACTIONS_AGE_DAYS:
        warnings.warn(
            f"ledger.py: the newest row of corporate_actions.csv is from {newest.date()}, more than "
            f"{MAX_ACTIONS_AGE_DAYS} days before {_to_date(last_day).date()} -- dividends paid since then are "
            f"NOT booked. Rebuild the file with `python -m src.step0f_market_data`."
        )
        return True
    return False


def _dividend_events_for_leg(corp_actions: pd.DataFrame, sym: str, d0, d1, shares_entry: int) -> list:
    """[(ex_date, dollar_amount)] for a leg holding `shares_entry` shares of `sym` from d0 to d1,
    for every ex-date strictly after d0 and on/before d1 ("held through the ex-date")."""
    if shares_entry == 0 or corp_actions.empty:
        return []
    sub = corp_actions.loc[
        (corp_actions["ticker"] == sym) & (corp_actions["date"] > d0) & (corp_actions["date"] <= d1)
    ]
    out = []
    for _, r in sub.iterrows():
        if pd.notna(r.get("split_ratio")) and r["split_ratio"] not in (0, 0.0):
            warnings.warn(
                f"ledger.py: {sym} has a nonzero split_ratio on {r['date'].date()} inside a held "
                f"window -- splits are NOT applied by this ledger (none expected for the traded "
                f"universe in the dev sample); dividend/share accounting after this date may be off."
            )
        div = r.get("dividend", 0.0)
        if pd.notna(div) and div != 0.0:
            out.append((_to_date(r["date"]), shares_entry * float(div)))
    return out


class PositionBook:
    """Per-key (symbol or (symbol, sleeve)) running (shares, cost_basis_dollars) state, updated
    one fill at a time with the standard moving-average-cost method. `apply` returns the realized
    P&L dollar amount booked by that one fill (0.0 if the fill only adds to/opens a position)."""

    def __init__(self):
        self.shares: dict = {}
        self.cost_basis: dict = {}
        self.realized_cum: dict = {}

    def _state(self, key):
        return self.shares.get(key, 0), self.cost_basis.get(key, 0.0)

    def avg_cost(self, key):
        shares, cost_basis = self._state(key)
        return cost_basis / shares if shares != 0 else float("nan")

    def apply(self, key, delta_shares: int, price: float) -> float:
        prev_shares, prev_cost_basis = self._state(key)
        if prev_shares == 0 or (delta_shares > 0) == (prev_shares > 0):
            # Opening, or adding to an existing position in the same direction: no realization.
            new_shares = prev_shares + delta_shares
            new_cost_basis = prev_cost_basis + delta_shares * price
            realized = 0.0
        else:
            avg_cost = prev_cost_basis / prev_shares
            sign_prev = 1 if prev_shares > 0 else -1
            closing_qty = min(abs(delta_shares), abs(prev_shares))
            realized = sign_prev * closing_qty * (price - avg_cost)
            new_shares = prev_shares + delta_shares
            if abs(delta_shares) <= abs(prev_shares):
                # Partial or exact close: remaining shares keep the SAME average cost.
                new_cost_basis = avg_cost * new_shares
            else:
                # Flip: the leftover beyond fully closing the old position opens a brand-new lot
                # at this fill's price.
                new_cost_basis = new_shares * price
        self.shares[key] = new_shares
        self.cost_basis[key] = new_cost_basis
        self.realized_cum[key] = self.realized_cum.get(key, 0.0) + realized
        return realized


# =================================================================================================
# build_ledger
# =================================================================================================
def build_ledger(result, legs, prices, costs, base_notional: float = 1_000_000.0,
                  start_capital: float = 10_000_000.0, corporate_actions: pd.DataFrame | None = None):
    """
    See module docstring for the signature note. Returns (fills, positions, account) DataFrames
    with the columns in FILLS_COLUMNS / POSITIONS_COLUMNS / ACCOUNT_COLUMNS.

    `result` is anything with a `.trades` DataFrame shaped like notes/ENGINE_SPEC.md's
    BacktestResult.trades (duck-typed on purpose -- engine.py is "still being fixed" by another
    workflow; this file never does `isinstance(result, engine.BacktestResult)`).
    """
    corp_actions = corporate_actions if corporate_actions is not None else load_corporate_actions()

    trades_df = result.trades
    if trades_df is None or len(trades_df) == 0:
        empty = (pd.DataFrame(columns=FILLS_COLUMNS), pd.DataFrame(columns=POSITIONS_COLUMNS),
                  pd.DataFrame(columns=ACCOUNT_COLUMNS))
        return empty

    executed = trades_df[
        (trades_df["skipped_reason"] == "") & trades_df["d0"].notna() & (trades_df["weight"] != 0)
    ]

    fills_rows = []
    borrow_events = []     # (date, dollars)
    dividend_events = []   # (date, dollars)

    for trade_id, (_, row) in enumerate(executed.iterrows(), start=1):
        sleeve = row["sleeve"]
        weight, hedge_ratio = float(row["weight"]), row["hedge_ratio"]
        d0, d1 = _to_date(row["d0"]), _to_date(row["d1"])
        filter_date = _to_date(row["info_ts"])

        active_basket = _active_symbols(legs.long_basket, legs.universe_filter, filter_date)
        active_hedge = [] if legs.hedge_mode == "none" else _active_symbols(
            legs.hedge, legs.universe_filter, filter_date
        )
        if not active_basket:
            continue  # mirrors engine's "no_active_basket" case -- nothing was ever filled

        leg_notional = leg_notionals(weight, hedge_ratio, legs.hedge_mode, active_basket,
                                       active_hedge, base_notional)

        for sym in active_basket + active_hedge:
            intended_notional = leg_notional[sym]
            price_entry, ts_entry, src_entry = prices.entry_price(sym, row["info_ts"])
            shares_entry = int(intended_notional / price_entry)  # truncates toward zero
            if shares_entry == 0:
                continue  # leg notional too small relative to price to buy/sell a whole share

            entry_notional = shares_entry * price_entry
            sigma_daily, adv_dollars = prices.sigma_adv(sym, d0)

            side_entry = "BUY" if shares_entry > 0 else "SHORT"
            fc_e, fs_e, fi_e, ft_e = leg_fee_breakdown(costs, sym, abs(entry_notional), sigma_daily, adv_dollars)
            fills_rows.append({
                "fill_id": f"{trade_id}-{sym}-open", "trade_id": trade_id, "sleeve": sleeve,
                "ts": ts_entry, "symbol": sym, "side": side_entry, "shares": shares_entry,
                "price": price_entry, "notional": entry_notional,
                "fee_commission": fc_e, "fee_spread": fs_e, "fee_impact": fi_e, "fee_total": ft_e,
                "liquidity_source": src_entry,
                # dollars of the target the whole-share rounding left undeployed (>= 0)
                "residual_cash": abs(intended_notional) - abs(entry_notional),
            })

            open_d1, close_d1 = calendar_lib.session_open_close(d1)
            if row.get("exit_at") == "open":     # D48 forced exit: the engine (and the bot) sells at the open
                price_exit, ts_exit, src_exit = prices.entry_price(sym, open_d1)
            else:
                price_exit, ts_exit, src_exit = prices.close(sym, d1), close_d1, "close"
            shares_exit = -shares_entry
            exit_notional = shares_exit * price_exit
            side_exit = "SELL" if shares_entry > 0 else "COVER"
            fc_x, fs_x, fi_x, ft_x = leg_fee_breakdown(costs, sym, abs(exit_notional), sigma_daily, adv_dollars)
            fills_rows.append({
                "fill_id": f"{trade_id}-{sym}-close", "trade_id": trade_id, "sleeve": sleeve,
                "ts": ts_exit, "symbol": sym, "side": side_exit, "shares": shares_exit,
                "price": price_exit, "notional": exit_notional,
                "fee_commission": fc_x, "fee_spread": fs_x, "fee_impact": fi_x, "fee_total": ft_x,
                "liquidity_source": src_exit,
                "residual_cash": 0.0,    # the whole position is sold -- nothing left over
            })

            if shares_entry < 0:
                days_held = (d1 - d0).days
                borrow_amt = costs.borrow_cost(abs(entry_notional), days_held)
                if borrow_amt:
                    borrow_events.append((d1, borrow_amt))

            for ex_date, amt in _dividend_events_for_leg(corp_actions, sym, d0, d1, shares_entry):
                dividend_events.append((ex_date, amt))

    fills_df = pd.DataFrame(fills_rows, columns=FILLS_COLUMNS)
    if fills_df.empty:
        empty_positions = pd.DataFrame(columns=POSITIONS_COLUMNS)
        empty_account = pd.DataFrame(columns=ACCOUNT_COLUMNS)
        return fills_df, empty_positions, empty_account
    fills_df = fills_df.sort_values("ts", kind="stable").reset_index(drop=True)

    overall_start = _to_date(fills_df["ts"].min())
    overall_end = max(_to_date(t) for t in executed["d1"])
    sessions = calendar_lib.trading_days(overall_start, overall_end)
    if corporate_actions is None:
        warn_if_actions_are_old(corp_actions, overall_end)

    fills_df["_date"] = fills_df["ts"].apply(_to_date)
    fills_by_date = {d: g for d, g in fills_df.groupby("_date")}
    borrow_by_date: dict = {}
    for d, amt in borrow_events:
        borrow_by_date[d] = borrow_by_date.get(d, 0.0) + amt
    div_by_date: dict = {}
    for d, amt in dividend_events:
        div_by_date[d] = div_by_date.get(d, 0.0) + amt

    keys_all = sorted({sym for sym in fills_df["symbol"].unique()})
    keys_by_sleeve = sorted({(sym, slv) for sym, slv in
                              fills_df[["symbol", "sleeve"]].drop_duplicates().itertuples(index=False)})
    first_seen_all = fills_df.groupby("symbol")["_date"].min().to_dict()
    first_seen_slv = fills_df.groupby(["symbol", "sleeve"])["_date"].min().to_dict()

    book = PositionBook()
    cash = start_capital
    fees_cum = 0.0
    borrow_cum = 0.0
    div_cum = 0.0

    positions_rows = []
    account_rows = []

    for d in sessions:
        todays = fills_by_date.get(d)
        if todays is not None:
            for _, f in todays.sort_values("ts", kind="stable").iterrows():
                sym, slv = f["symbol"], f["sleeve"]
                book.apply(sym, int(f["shares"]), float(f["price"]))
                book.apply((sym, slv), int(f["shares"]), float(f["price"]))
                cash -= f["notional"]
                cash -= f["fee_total"]
                fees_cum += f["fee_total"]

        if d in borrow_by_date:
            cash -= borrow_by_date[d]
            borrow_cum += borrow_by_date[d]
        if d in div_by_date:
            cash += div_by_date[d]
            div_cum += div_by_date[d]

        # --- ALL-sleeve (the one true economic position) rows, one per symbol ever traded ---
        total_mv = 0.0
        unreal_total = 0.0
        realized_total = 0.0
        long_mv = 0.0
        short_mv = 0.0
        for sym in keys_all:
            if d < first_seen_all[sym]:
                continue
            shares = book.shares.get(sym, 0)
            # a flat symbol needs no price: it may have no bar that day, or have stopped trading
            close_px = prices.close(sym, d) if shares != 0 else float("nan")
            avg_cost = book.avg_cost(sym)
            mv = shares * close_px if shares != 0 else 0.0
            unreal = shares * (close_px - avg_cost) if shares != 0 else 0.0
            realized_cum = book.realized_cum.get(sym, 0.0)
            total_mv += mv
            unreal_total += unreal
            realized_total += realized_cum
            if mv > 0:
                long_mv += mv
            elif mv < 0:
                short_mv += -mv
            positions_rows.append({
                "date": d, "symbol": sym, "sleeve": "ALL", "shares": shares,
                "avg_cost": avg_cost if shares != 0 else float("nan"), "close_px": close_px,
                "market_value": mv, "unrealized_pnl": unreal, "realized_pnl_cum": realized_cum,
            })

        # --- per-sleeve attribution rows (informational view; not summed into account totals,
        # which come only from the ALL book above -- see module docstring) ---
        for sym, slv in keys_by_sleeve:
            if d < first_seen_slv[(sym, slv)]:
                continue
            shares = book.shares.get((sym, slv), 0)
            close_px = prices.close(sym, d) if shares != 0 else float("nan")
            avg_cost = book.avg_cost((sym, slv))
            mv = shares * close_px if shares != 0 else 0.0
            unreal = shares * (close_px - avg_cost) if shares != 0 else 0.0
            positions_rows.append({
                "date": d, "symbol": sym, "sleeve": slv, "shares": shares,
                "avg_cost": avg_cost if shares != 0 else float("nan"), "close_px": close_px,
                "market_value": mv, "unrealized_pnl": unreal,
                "realized_pnl_cum": book.realized_cum.get((sym, slv), 0.0),
            })

        equity = cash + total_mv
        gross_exposure = long_mv + short_mv
        net_exposure = long_mv - short_mv
        leverage = gross_exposure / equity if equity else float("nan")
        net_pnl = equity - start_capital

        account_rows.append({
            "date": d, "cash": cash, "long_mv": long_mv, "short_mv": short_mv,
            "gross_exposure": gross_exposure, "net_exposure": net_exposure, "leverage": leverage,
            "equity": equity, "realized_pnl": realized_total, "unrealized_pnl": unreal_total,
            "fees_total": fees_cum, "borrow_cost": borrow_cum, "dividends": div_cum,
            "net_pnl": net_pnl, "drawdown": float("nan"),
        })

    positions_df = pd.DataFrame(positions_rows, columns=POSITIONS_COLUMNS).reset_index(drop=True)

    account_df = pd.DataFrame(account_rows, columns=ACCOUNT_COLUMNS)
    # the starting capital is itself a peak (as in metrics.drawdown_series), or a first-day loss would not count
    running_max = account_df["equity"].cummax().clip(lower=start_capital)
    account_df["drawdown"] = account_df["equity"] / running_max - 1.0

    # Internal identity (ENGINE_SPEC addendum: "equity_t - equity_0 == cumulative net_pnl == ...
    # Sigma fills-based P&L - fees - borrow + dividends"). Should hold ~exactly by construction;
    # asserted here as a self-test every time a ledger is built.
    check = (account_df["realized_pnl"] + account_df["unrealized_pnl"] - account_df["fees_total"]
             - account_df["borrow_cost"] + account_df["dividends"])
    resid = (account_df["net_pnl"] - check).abs()
    scale = account_df["equity"].abs().clip(lower=1.0)
    assert (resid / scale < 1e-6).all(), (
        f"ledger internal identity broken, max relative residual = {(resid / scale).max()}"
    )

    return fills_df.drop(columns=["_date"]), positions_df, account_df


def reconcile(ledger: tuple, result) -> dict:
    """
    ledger = (fills, positions, account) as returned by build_ledger(). Compares the ledger's
    (integer-share) cumulative net P&L to the engine's own (continuous-notional) daily net P&L,
    and self-checks the ledger's own equity-change == net-P&L identity. Returns a dict a test can
    assert bounds on; never raises just because the residual is nonzero (rounding is EXPECTED).
    """
    fills, positions, account = ledger
    if account.empty:
        return {
            "n_fills": 0, "ledger_net_pnl": 0.0, "engine_net_pnl": 0.0,
            "residual_dollars": 0.0, "residual_bps_of_capital": 0.0,
            "residual_cash_total": 0.0, "equity_change_matches_net_pnl": True,
        }

    start_capital = float(account["equity"].iloc[0] - account["net_pnl"].iloc[0])
    equity_change = float(account["equity"].iloc[-1] - start_capital)
    ledger_net_pnl = float(account["net_pnl"].iloc[-1])

    engine_daily = getattr(result, "daily", None)
    engine_net_pnl = float(engine_daily["net_pnl"].sum()) if engine_daily is not None and len(engine_daily) else 0.0

    residual = ledger_net_pnl - engine_net_pnl
    bps = 1e4 * residual / start_capital if start_capital else float("nan")

    # `equity_change == ledger_net_pnl` is true BY CONSTRUCTION (both are "equity - start_capital"
    # read off the same account row), so on its own it can never catch a fills/account mismatch
    # (REVIEW FINDING r2, non-blocking). Independently recompute the fee total FROM `fills` and
    # cross-check it against the account's own cumulative `fees_total`: these come from two
    # different places in build_ledger (one summed fill-by-fill as the fills are generated, the
    # other handed back separately as `fills_df`), so a fills blotter that's been altered after the
    # fact (or simply disagrees with the account it's paired with) is caught here even though the
    # equity/net_pnl identity alone would not.
    fills_fee_total = float(fills["fee_total"].sum()) if len(fills) else 0.0
    account_fee_total = float(account["fees_total"].iloc[-1])
    fees_consistent = abs(fills_fee_total - account_fee_total) < 1e-6 * max(1.0, abs(account_fee_total))

    # Dollars of target notional the whole-share rounding left undeployed at entry (the per-fill
    # `residual_cash` column summed) -- the CAUSE of most of `residual_dollars`; the rest is the
    # adj_close-vs-explicit-dividend method difference when the book has dividends (module docstring).
    residual_cash_total = float(fills["residual_cash"].sum()) if "residual_cash" in fills.columns and len(fills) else 0.0
    return {
        "n_fills": int(len(fills)),
        "ledger_net_pnl": ledger_net_pnl,
        "engine_net_pnl": engine_net_pnl,
        "residual_dollars": residual,
        "residual_bps_of_capital": bps,
        "residual_cash_total": residual_cash_total,
        "equity_change_matches_net_pnl": (
            abs(equity_change - ledger_net_pnl) < 1e-6 * max(1.0, abs(ledger_net_pnl))
            and fees_consistent
        ),
    }
