"""
run_bot.py -- ENGINE v2 ADDENDUM trading bot CLI.

    python -m src.bot.run_bot --mode replay --start 2024-01-01 --end 2024-12-31   # the demo (docs/DEMO.md)
    python -m src.bot.run_bot --mode replay --start 2024-03-01 --end 2024-03-29 --out-dir some\\folder --all-days
    python -m src.bot.run_bot --mode paper                              # LOCKED on today's date (D37)
    python -m src.bot.run_bot --mode paper --now "2024-03-21 17:00" --out-dir results\\bot\\paper_demo   # a past day
    python -m src.bot.run_bot --mode live --i-understand-real-money     # refuses without creds

--mode replay: day-by-day replay of [start, end] as if live -- an OPEN call (entries, via
    src.bot.strategy.target_positions) and a CLOSE call (exits, via src.bot.strategy.
    shares_held_through + src.bot.paper_broker.PaperBroker's price_mode="close") every session --
    THEN builds the "official" backtest result for the exact same trades via `run_trades_fn`
    (default: the real `src.lib.engine.run_trades`) and checks the replay against a ledger built
    from that official result (`src.lib.ledger.build_ledger`): FILL BY FILL (timestamp, symbol,
    shares, price), END-OF-SESSION HOLDINGS on every session, and net P&L within a tiny tolerance
    -- the backtest/live PARITY test the addendum asks for ("must reproduce the backtest's
    trades/fills exactly"), which is exactly what would catch a look-ahead bug (the live replay
    seeing something the backtest timing wouldn't have let it). A window that starts while the
    backtest already holds a position is handled: see `run_replay`. From the CLI it also writes
    the daily report, the HTML report and the CSV ledger into results/bot/replay/ (see
    src/bot/replay_report.py) and prints the end-of-run summary. Development period only: a window
    that ends after config.DEV_END is refused (D20 / D37).
--mode paper: run TODAY once (meant to be scheduled daily): plan orders, send them to the paper
    broker at the last quote, print the daily report (live signals, risk checks, today's orders,
    positions, fees, P&L, exposure, drawdown). LOCKED on any date after config.DEV_END (D37): no
    signal is computed, no order placed, no ledger written, until the owner is ready for actual
    paper trading -- the sleeves are built from the development sample only, so today the bot
    could not have a signal anyway; the lock says so out loud. A past development date can still
    be run with --now to see a paper day.
--mode live: REFUSES to place any order unless BOTH `--i-understand-real-money` is passed AND
    the `WEBULL_APP_KEY` / `WEBULL_APP_SECRET` env vars are set. This flag/env-var pair is never
    set by this AI session -- see notes/OWNER_DIRECTIVES.md and the ENGINE_SPEC addendum ("exists
    only as a stub adapter ... never enabled by the AI"). Even if both are somehow present, actual
    order routing is a stub (`_place_live_orders` raises `NotImplementedError`) pointing at the
    real adapter in `_framework/gqh-webull-backtrader-starter/webull_bt/broker.py`. A live attempt
    only PLANS the day (no paper broker, no ledger is touched or saved), then hits the stub. The
    parser does not accept abbreviated option names (`--i` is NOT `--i-understand-real-money`).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

from src.config import DEV_END, TZ, allow_holdout
from src.lib import calendar as calendar_lib
from src.lib.costs import CostModel, load_half_spreads
from src.lib.ledger import (
    FILLS_COLUMNS, POSITIONS_COLUMNS, PositionBook, RiskLimits, as_et, build_ledger, check_risk,
    leg_fee_breakdown,
)
from src.lib.prices import PriceStore
from src.lib.sleeves import load_model_data
from src.bot import replay_report
from src.bot.paper_broker import BOT_DIR, PaperBroker
from src.bot.strategy import (
    DEFAULT_LEGS, build_trades, plan_targets, shares_held_through, target_positions,
)


def _to_date(ts) -> pd.Timestamp:
    """The New York calendar date (naive, midnight) of any timestamp; a tz-aware input is converted
    to ET first (a UTC stamp of an evening fill must not hand back the next UTC calendar day)."""
    ts = pd.Timestamp(ts)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(TZ).tz_localize(None)
    return ts.normalize()


def _eod_holdings(fills_df: pd.DataFrame, sessions) -> pd.DataFrame:
    """
    End-of-session signed share holdings per symbol, cumulative over `sessions`, from a fills
    blotter. Used by `run_replay` to compare the replay and the backtest ledger DAY BY DAY, not
    just on their final shares -- final shares alone can agree (both flat) even when every fill
    in between differed, which is exactly the false-positive the round-1 review found. This is
    robust to a harmless difference in raw FILL COUNT: e.g., Sleeve A and Sleeve B(live) share the
    same exit rule for a given signal month (close of the session after ngcb_public(t)), so when
    both are live their shared exit day nets into ONE rebalance delta per symbol in the replay
    (which tracks a net target position) but stays TWO separate per-trade fills in the ledger
    (which books each trade's legs independently) -- same holdings and economics, fewer fills.
    """
    if len(fills_df) == 0 or len(sessions) == 0:
        return pd.DataFrame(0, index=sessions, columns=[], dtype=int)
    f = fills_df.copy()
    f["_d"] = f["ts"].apply(_to_date)
    daily = f.groupby(["_d", "symbol"])["shares"].sum().unstack(fill_value=0)
    return daily.reindex(sessions, fill_value=0).cumsum().fillna(0).astype(int)


def default_costs() -> CostModel:
    """The project's standard cost model (HANDOFF Step 3): fee 1 bp, the half-spreads MEASURED for MGM and
    WYNN in data/half_spread.csv (3 bps for every other name), impact 0.7 x sigma x sqrt(notional/ADV),
    borrow 0.5%/yr -- the same model src.step3_costs / src.step4_metrics cost the backtest with, so the
    bot's fees are the backtest's fees. (A bare `CostModel()` would charge MGM/WYNN 3 bps, about 2x.)"""
    return CostModel(half_spread_bps=load_half_spreads())


def build_reference_trades(model_data: pd.DataFrame, sleeve_params: dict | None = None) -> list:
    """The exact primary-spec trade list the backtest's Step 2 script would build (single source
    of truth, shared with src.bot.strategy -- this IS `strategy.build_trades`)."""
    return build_trades(model_data, sleeve_params)


def is_data_stale(prices, symbols, as_of_ts, limits: RiskLimits = RiskLimits()) -> bool:
    """
    True if NONE of `symbols` has a daily close within `limits.max_data_staleness_days` COMPLETED
    trading sessions on/before as_of_ts (ENGINE_SPEC addendum: "no new entries when data stale").

    "Completed" matters: today's own session only counts once its close has actually happened.
    Before then (e.g. --mode paper run mid-morning) today simply has no close bar yet -- that is
    not staleness, it's just today -- so the latest COMPLETED session is yesterday's, and only
    that (and the `max_data_staleness_days - 1` sessions before it) are checked. The old version
    always treated today as the latest session regardless of the time of day, so a daytime call
    hit a KeyError on today's (not-yet-existing) close and reported every symbol stale, and a
    real `max_data_staleness_days` tolerance never had a chance to apply.
    """
    as_of_ts = as_et(as_of_ts)
    d = _to_date(as_of_ts)

    if calendar_lib.is_trading_day(d):
        _open_ts, close_ts = calendar_lib.session_open_close(d)
        latest_completed = d if as_of_ts >= close_ts else calendar_lib.prev_trading_day(d)
    else:
        latest_completed = calendar_lib.prev_trading_day(d, include_self=False)

    window_start = latest_completed - pd.Timedelta(days=limits.max_data_staleness_days * 3 + 7)
    sessions = calendar_lib.trading_days(window_start, latest_completed)
    recent = sessions[-limits.max_data_staleness_days:]
    if len(recent) == 0:
        return True
    for sym in symbols:
        for session in recent:
            try:
                prices.close(sym, session)
                break
            except KeyError:
                continue
        else:
            return True   # no close for this symbol anywhere in the tolerance window -> stale
    return False


def _netting_aware_backtest_pnl(ledger_fills: pd.DataFrame, prices, costs, end_date,
                                 corporate_actions: pd.DataFrame) -> dict:
    """
    What a NET-POSITION bot (like `PaperBroker`) would have paid, in fees and borrow, for the SAME
    trading `ledger_fills` (a window of `src.lib.ledger.build_ledger`'s per-TRADE fills) records --
    by replaying those fills NETTED per (timestamp, symbol) (exactly what a net-position bot sends,
    see `_eod_holdings`'s docstring) through the SAME accounting `PaperBroker` itself uses:
    `leg_fee_breakdown` on each net fill's own notional (not the per-trade-leg notional the ledger
    used), and borrow accrued per calendar day on the net book's own moving-average cost basis (not
    once per trade on that trade's fixed entry notional). Also marks any position still open at
    `end_date` (the replay's LAST SESSION) at that date's close, so a window that doesn't fully
    round-trip still gets a fair (realized + unrealized) comparison.

    This -- not the raw per-trade ledger's own `account['net_pnl']` -- is the correct reference for
    `run_replay`'s parity check (REVIEW FINDING r2, blocking): the raw ledger double-pays fees/
    borrow that same-timestamp fills and opposite-signed shorts across sleeves legitimately net
    away, and that gap is real economics (it grows with the window and with costs), not noise a
    flat dollar tolerance should be squinting through. Using `ledger_fills` already restricted to
    the replay's own [start, end] window (as `run_replay` does below) also fixes, as a side effect,
    comparing against the FULL backtest's lifetime P&L on a shorter window (REVIEW FINDING r2,
    blocking: "window ending on a flat day") -- this function never looks outside what it's given.
    """
    out = {"realized_pnl": 0.0, "unrealized_pnl": 0.0, "fees_total": 0.0, "borrow_cost": 0.0,
           "dividends": 0.0, "net_pnl": 0.0}
    if len(ledger_fills) == 0:
        return out

    f = ledger_fills.copy()
    f["ts"] = pd.to_datetime(f["ts"], utc=True)
    net = (f.groupby(["ts", "symbol"], as_index=False)
             .agg(shares=("shares", "sum"), price=("price", "first")))
    net = net[net["shares"] != 0].sort_values("ts", kind="stable")

    book = PositionBook()
    last_accrual: pd.Timestamp | None = None

    def accrue_through(d: pd.Timestamp) -> None:
        nonlocal last_accrual
        if last_accrual is None:
            last_accrual = d
            return
        days = (d - last_accrual).days
        if days <= 0:
            return
        for sym, sh in list(book.shares.items()):
            if sh < 0:
                amt = costs.borrow_cost(abs(sh) * book.avg_cost(sym), days)
                if amt:
                    out["borrow_cost"] += amt
        if not corporate_actions.empty:
            window = corporate_actions.loc[
                (corporate_actions["date"] > last_accrual) & (corporate_actions["date"] <= d)
            ]
            for _, cr in window.iterrows():
                sh = book.shares.get(cr["ticker"], 0)
                dv = cr.get("dividend", 0.0)
                if sh != 0 and pd.notna(dv) and dv != 0.0:
                    out["dividends"] += sh * float(dv)
        last_accrual = d

    for _, r in net.iterrows():
        sym, shares, price, ts = r["symbol"], int(r["shares"]), float(r["price"]), r["ts"]
        d = _to_date(ts.tz_convert(TZ))     # the ET calendar date (ts was normalised to UTC above)
        accrue_through(d)
        sigma_daily, adv_dollars = prices.sigma_adv(sym, d)
        _fc, _fs, _fi, ft = leg_fee_breakdown(costs, sym, abs(shares * price), sigma_daily, adv_dollars)
        out["realized_pnl"] += book.apply(sym, shares, price)
        out["fees_total"] += ft

    end_d = _to_date(end_date)
    accrue_through(end_d)
    for sym, shares in book.shares.items():
        if shares == 0:
            continue
        try:
            mark_px = prices.close(sym, end_d)
        except KeyError:
            continue
        out["unrealized_pnl"] += shares * (mark_px - book.avg_cost(sym))

    out["net_pnl"] = (out["realized_pnl"] + out["unrealized_pnl"] - out["fees_total"]
                      - out["borrow_cost"] + out["dividends"])
    return out


def _net_fills(fills_df: pd.DataFrame) -> pd.DataFrame:
    """A fills blotter netted per (UTC timestamp, symbol): total signed shares and the print price,
    zero-net rows dropped. This is the form a NET-position bot's fills take."""
    cols = ["ts", "symbol", "shares", "price"]
    if len(fills_df) == 0:
        # typed, so merging an empty blotter with a full one does not trip on object-vs-datetime keys
        return pd.DataFrame({"ts": pd.Series(dtype="datetime64[ns, UTC]"), "symbol": pd.Series(dtype=object),
                             "shares": pd.Series(dtype="int64"), "price": pd.Series(dtype=float)})
    f = fills_df[cols].copy()
    f["ts"] = pd.to_datetime(f["ts"], utc=True)
    g = (f.groupby(["ts", "symbol"], as_index=False)
           .agg(shares=("shares", "sum"), price=("price", "first")))
    return g[g["shares"] != 0].reset_index(drop=True)


def _compare_fills(replay_fills: pd.DataFrame, reference_fills: pd.DataFrame,
                   price_rel_tol: float = 1e-9) -> tuple:
    """
    Fill-by-fill parity: both blotters netted per (timestamp, symbol), then compared on shares and
    PRICE. (Holdings and total P&L alone are not enough: a price error of the same size on both
    legs of a dollar-neutral book cancels out of the P&L -- review finding R4 -- and a different
    fill price with identical shares leaves the holdings untouched.) Returns (all_match,
    first_mismatches) where each mismatch is a dict naming the (ts, symbol) and both sides.
    """
    a, b = _net_fills(replay_fills), _net_fills(reference_fills)
    m = a.merge(b, on=["ts", "symbol"], how="outer", suffixes=("_replay", "_backtest"), indicator=True)
    scale = m[["price_replay", "price_backtest"]].abs().max(axis=1).clip(lower=1.0)
    bad = m[(m["_merge"] != "both")
            | (m["shares_replay"] != m["shares_backtest"])
            | ((m["price_replay"] - m["price_backtest"]).abs() > price_rel_tol * scale)]
    return len(bad) == 0, bad.head(10).astype({"_merge": str}).to_dict("records")


def _carry_in_fills(fills: pd.DataFrame, first_session, prices) -> pd.DataFrame:
    """
    The fills a bot that STARTS on `first_session` makes at that session's open for positions the
    backtest already holds going into it (entered on earlier sessions, still open).

    A replay window has to start somewhere, and "somewhere" is often mid-position. The bot sees a
    live trade at the window's first open and buys it THEN, at that open's price -- while the
    backtest's own entry fill is earlier, outside the window. Rebuilding the backtest side of the
    comparison from in-window fills alone keeps such a trade's EXIT but drops its ENTRY, so a
    correct replay reports a false failure (review finding R3). This adds the missing entry: the
    backtest's net holding per symbol at the close of the previous session, bought at
    `entry_price(sym, first open)` -- the very call `PaperBroker.rebalance` makes for it.
    """
    empty = pd.DataFrame(columns=FILLS_COLUMNS)
    if len(fills) == 0:
        return empty
    before = fills[fills["ts"].apply(_to_date) < first_session]
    held = before.groupby("symbol")["shares"].sum()
    held = held[held != 0]
    if held.empty:
        return empty
    open_ts = calendar_lib.session_open_close(first_session)[0]
    rows = []
    for sym, shares in sorted(held.items()):
        price, fill_ts, src = prices.entry_price(sym, open_ts)
        shares = int(shares)
        rows.append({
            "fill_id": f"carry-{sym}", "trade_id": None, "sleeve": "carry", "ts": fill_ts,
            "symbol": sym, "side": "BUY" if shares > 0 else "SHORT", "shares": shares,
            "price": price, "notional": shares * price, "fee_commission": 0.0, "fee_spread": 0.0,
            "fee_impact": 0.0, "fee_total": 0.0, "liquidity_source": src, "residual_cash": float("nan"),
        })
    return pd.DataFrame(rows, columns=FILLS_COLUMNS)


# =================================================================================================
# --mode replay
# =================================================================================================
def run_replay(start, end, model_data: pd.DataFrame, prices, costs, legs=None,
                base_notional: float = 1_000_000.0, start_capital: float = 10_000_000.0,
                run_trades_fn=None, sample: str = "dev", out_dir=None,
                corporate_actions: pd.DataFrame | None = None, write_reports: bool = False,
                limits: RiskLimits | None = None, progress=None) -> dict:
    """
    `corporate_actions`: forwarded to BOTH the `PaperBroker` and `build_ledger` below so the replay
    and the reference backtest ledger always price dividends off the exact SAME source (default
    None -> each independently falls back to `src.lib.ledger.load_corporate_actions()`, i.e. the
    real `data/corporate_actions.csv`, same as before this parameter existed). Added so a caller
    (a test, or a sandboxed what-if run) can isolate a replay from the real corporate-actions file
    without monkeypatching the loader (REVIEW FINDING r2, non-blocking: real MGM/RRR dividends used
    to leak into any synthetic replay unless the loader itself was patched).

    `out_dir`: where the replay's own ledger CSVs go (default results/bot/replay/). The replay
    always starts from an EMPTY book and never reads what is already there, so it is reproducible
    and can never inherit (or overwrite) the paper account in results/bot/.

    DEVELOPMENT PERIOD ONLY: a window that ends after config.DEV_END (2024-12-31) raises
    PermissionError unless the owner unlocked the holdout (docs/DECISIONS.md D20 / D37). The sleeves
    are built from the development sample only, so no signal could exist there anyway; the check
    makes the refusal explicit instead of replaying a flat book through the held-out months.

    `write_reports`: also keep a day-by-day log and write the owner-facing files with
    `src.bot.replay_report.write_all` into `out_dir` (daily_report.txt, replay_report.html, the CSV
    ledger incl. the end-of-session positions history, replay_summary.json, reconciliation tables) and
    add "day_log", "files", "kpis", "reconciliation" and "written" to the returned report. Off by
    default (the unit tests replay many windows and need none of it). `limits` is only SHOWN in those
    files (the replay never enforces a risk limit, see below). `progress(session)` is called after each
    session (the CLI prints a dot per month).

    Day-by-day replay of [start, end], TWO calls per session:
      - at the session's OPEN: `target_positions` (which keeps a trade "live" through the open of
        its own exit_session -- src.bot.strategy._is_live) -- this is what puts on a NEW entry,
        filled at that session's open via PriceStore.entry_price, exactly like the backtest.
      - at the session's CLOSE: `shares_held_through(d, ...)` (strict: drops a trade once
        exit_session == d) -- this is what takes OFF an exit, filled at that session's own CLOSE
        (`PaperBroker.rebalance(..., price_mode="close")`), exactly like `src.lib.ledger.
        build_ledger`'s own exit convention. A single once-a-day poll (the old version only called
        at the open) cannot do this: it would flatten an exit a whole session late, at the NEXT
        open instead of THIS session's close (review finding (a)).
    Both calls size with `sizing="fill"` (the backtest's own entry fill price, which is what the
    ledger's share counts are built from -- see src.bot.strategy's docstring, rule 3); the live
    `--mode paper` path sizes off the last quote instead. The trade list is built once and reused
    for the whole window (it only depends on `model_data`).
    Risk limits are NOT enforced during replay (`allow_risk_violations=True`): this call's only
    job is to prove the live mechanism reproduces the backtest's own trades bar-for-bar, and the
    backtest itself never applies a risk limit -- enforcing one here would make a faithful
    reproduction look like a mismatch (review finding (b)).

    Returns a parity report:
      {"ok": bool, "replay_shares": {sym: int}, "backtest_shares": {sym: int},
       "per_symbol_diff": {sym: int}, "n_replay_fills": int, "n_backtest_fills": int,
       "replay_net_pnl": float, "backtest_net_pnl": float, "pnl_gap": float,
       "netting_aware_backtest_net_pnl": float, "netting_aware_pnl_gap": float,
       "fills_match": bool, "holdings_match": bool, "fill_mismatches": [dict], "carried_in": {sym: int}}
    "ok" requires ALL of:
      1. the replay's and the backtest ledger's END-OF-SESSION HOLDINGS match exactly on EVERY
         session in [start, end] (see `_eod_holdings`);
      2. the two FILL BLOTTERS match fill by fill -- same timestamp, symbol, signed shares AND
         price, after netting each per (timestamp, symbol) (`_compare_fills`). Without this a
         symmetric fill-price error nets out of the P&L of a dollar-neutral book and passes
         (REVIEW FINDING R4);
      3. the two net P&Ls agree within a cents-level tolerance of a NETTING-AWARE backtest
         reference (`_netting_aware_backtest_pnl`).
    Not just final shares, which on their own pass trivially whenever both books happen to be flat
    at `end`, however differently they traded to get there (the round-1 false positive); and not
    the raw per-trade ledger's own `account['net_pnl']` either (`backtest_net_pnl`/`pnl_gap`,
    kept in the report for diagnostics): that raw figure legitimately pays more fees/borrow than
    any net-position bot would, growing with the window and with costs, and (read via `.iloc[-1]`)
    reflects the FULL backtest's lifetime, not just this window (REVIEW FINDING r2, blocking).
    Deliberately NOT a requirement: equal raw fill COUNTS -- see `_eod_holdings`.

    A window that starts MID-POSITION (the backtest already holds something at the first open):
    the bot buys that book at the first open, so the reference gets the same synthetic entry
    (`_carry_in_fills`, reported as `carried_in`) in place of the backtest's earlier, out-of-window
    entry. From the first close on, the absolute holdings are still compared with the backtest's.
    """
    if pd.Timestamp(end).normalize() > pd.Timestamp(DEV_END) and not allow_holdout():
        raise PermissionError(
            f"replay window ends {pd.Timestamp(end).date()}, after the development sample ({DEV_END}): "
            f"the holdout is locked until the owner is ready for actual paper trading (docs/DECISIONS.md "
            f"D20 / D37). Use --end {DEV_END} or earlier.")
    if run_trades_fn is None:
        from src.lib.engine import run_trades as run_trades_fn  # real engine -- see module docstring
    legs = legs or DEFAULT_LEGS
    limits = limits if limits is not None else RiskLimits()
    out_dir = Path(out_dir) if out_dir is not None else BOT_DIR / "replay"

    trades = build_reference_trades(model_data)
    broker = PaperBroker(prices, costs, base_notional=base_notional, start_capital=start_capital,
                          out_dir=out_dir, corporate_actions=corporate_actions,
                          autosave=False, load_state=False)
    sessions = calendar_lib.trading_days(start, end)
    snapshot = {"model_data": model_data, "prices": prices, "legs": legs, "trades": trades}
    day_log = [] if write_reports else None
    for d in sessions:
        open_ts, close_ts = calendar_lib.session_open_close(d)
        targets_open = target_positions(open_ts, snapshot, base_notional=base_notional, sizing="fill")
        open_orders = broker.rebalance(open_ts, targets_open, sleeve_tag="replay", allow_risk_violations=True,
                                        price_mode="entry")

        targets_close = shares_held_through(d, model_data, legs, prices, base_notional=base_notional,
                                             trades=trades, sizing="fill")
        close_orders = broker.rebalance(close_ts, targets_close, sleeve_tag="replay", allow_risk_violations=True,
                                         price_mode="close")
        if write_reports:
            # for the daily report only: the signals live at the open, the day's orders, the book at the close
            signals = plan_targets(open_ts, snapshot, base_notional=base_notional, sizing="fill")["trades"]
            frames = [f for f in (open_orders, close_orders) if len(f)]
            orders = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=FILLS_COLUMNS)
            day_log.append({"date": d, "signals": signals, "orders": orders,
                            "positions": broker.record_positions(close_ts), "account": dict(broker._account_history[-1])})
        if progress is not None:
            progress(d)
    broker.save()
    if len(sessions):
        broker.positions_snapshot(calendar_lib.session_open_close(sessions[-1])[1])   # final book -> positions csv
    replay_shares = dict(broker.current_shares())
    n_replay_fills = len(broker._fills_history)
    replay_net_pnl = float(broker._account_history[-1]["net_pnl"]) if broker._account_history else 0.0

    if len(sessions) == 0:   # no session in [start, end]: nothing to replay, nothing to disagree about
        return {"ok": True, "replay_shares": {}, "backtest_shares": {}, "per_symbol_diff": {},
                "n_replay_fills": 0, "n_backtest_fills": 0, "replay_net_pnl": 0.0,
                "backtest_net_pnl": 0.0, "pnl_gap": 0.0,
                "netting_aware_backtest_net_pnl": 0.0, "netting_aware_pnl_gap": 0.0,
                "fills_match": True, "holdings_match": True, "fill_mismatches": [], "carried_in": {}}

    result = run_trades_fn(trades, legs, prices, costs, base_notional=base_notional, sample=sample)
    fills, ledger_positions, account = build_ledger(result, legs, prices, costs, base_notional=base_notional,
                                                      start_capital=start_capital,
                                                      corporate_actions=corporate_actions)
    backtest_net_pnl = float(account["net_pnl"].iloc[-1]) if len(account) else 0.0

    # Only fills inside the replayed sessions are ones the replay above could possibly have
    # produced -- plus, for a window that starts mid-position, the bot's own entry at the first
    # open for what the backtest already held (see `_carry_in_fills`).
    first_session, last_session = sessions[0], sessions[-1]
    if len(fills):
        fill_dates = fills["ts"].apply(_to_date)
        fills_in_window = fills[(fill_dates >= first_session) & (fill_dates <= last_session)]
    else:
        fills_in_window = fills
    carry = _carry_in_fills(fills, first_session, prices)
    reference = pd.concat([carry, fills_in_window], ignore_index=True) if len(carry) else fills_in_window

    backtest_shares = reference.groupby("symbol")["shares"].sum().to_dict() if len(reference) else {}
    backtest_shares = {sym: int(sh) for sym, sh in backtest_shares.items() if sh != 0}
    n_backtest_fills = int(len(fills_in_window))

    all_syms = set(replay_shares) | set(backtest_shares)
    per_symbol_diff = {sym: replay_shares.get(sym, 0) - backtest_shares.get(sym, 0) for sym in all_syms}
    pnl_gap = abs(replay_net_pnl - backtest_net_pnl)

    replay_fills_df = pd.DataFrame(broker._fills_history, columns=FILLS_COLUMNS)
    led_eod = _eod_holdings(reference, sessions)
    rep_eod = _eod_holdings(replay_fills_df, sessions)
    cols = sorted(set(led_eod.columns) | set(rep_eod.columns))
    led_eod = led_eod.reindex(columns=cols, fill_value=0)
    rep_eod = rep_eod.reindex(columns=cols, fill_value=0)
    holdings_ok = bool((led_eod.to_numpy() == rep_eod.to_numpy()).all()) if cols else True

    fills_match, fill_mismatches = _compare_fills(replay_fills_df, reference)

    # The P&L check "ok" uses: a NETTING-AWARE backtest reference (see
    # `_netting_aware_backtest_pnl` for why the raw `pnl_gap` is the wrong comparison). Computed
    # purely from the window's own fills, so it is correctly scoped to [start, end] however much of
    # the backtest's life that covers. The residual left is only floating-point noise (fills,
    # prices and the fee/borrow formulas are identical on both sides), so the tolerance is
    # cents-level, not a few bps of capital.
    netting_ref = _netting_aware_backtest_pnl(reference, prices, costs, last_session,
                                               corporate_actions=broker.corp_actions)
    netting_gap = abs(replay_net_pnl - netting_ref["net_pnl"])
    netting_tol = max(1.0, 1e-6 * start_capital)

    ok = holdings_ok and fills_match and netting_gap <= netting_tol
    report = {"ok": ok, "replay_shares": replay_shares, "backtest_shares": backtest_shares,
              "per_symbol_diff": per_symbol_diff, "n_replay_fills": n_replay_fills,
              "n_backtest_fills": n_backtest_fills, "replay_net_pnl": replay_net_pnl,
              "backtest_net_pnl": backtest_net_pnl, "pnl_gap": pnl_gap,
              "netting_aware_backtest_net_pnl": netting_ref["net_pnl"], "netting_aware_pnl_gap": netting_gap,
              "fills_match": fills_match, "holdings_match": holdings_ok, "fill_mismatches": fill_mismatches,
              "carried_in": {r.symbol: int(r.shares) for r in carry.itertuples()}}

    if write_reports:
        art = {"sessions": sessions, "day_log": day_log, "broker": broker, "limits": limits, "result": result,
               "legs": legs, "prices": prices, "costs": costs, "base_notional": base_notional,
               "corp_actions": broker.corp_actions, "ledger_fills": fills, "ledger_account": account}
        written = replay_report.write_all(out_dir, report, art)
        report.update(day_log=day_log, files=written["files"], kpis=written["kpis"],
                      reconciliation=written["reconciliation"], written=written,
                      base_notional=base_notional, start_capital=start_capital)
    return report


# =================================================================================================
# --mode paper
# =================================================================================================
def paper_is_locked(now) -> bool:
    """True when `now` is after the development sample and the owner has not unlocked the holdout.
    docs/DECISIONS.md D37: no live/current signal is computed before the owner is ready for actual
    paper trading (the 2025-01..2026-09 holdout stays untouched). Past development dates are free."""
    return _to_date(now) > pd.Timestamp(DEV_END) and not allow_holdout()


def _lock_note(now) -> str:
    return (f"LOCKED (docs/DECISIONS.md D37): the sleeves only build signals from the development sample "
            f"(<= {DEV_END}); the holdout is locked until the owner is ready for actual paper trading, so no "
            f"signal is computed on {_to_date(now).date()}, no order is placed and nothing is written to the "
            f"paper ledger. For the demo run the development-year replay: python -m src.bot.run_bot --mode "
            f"replay --start 2024-01-01 --end 2024-12-31 (docs/DEMO.md).")


def _empty_report(now, base_notional, limits, model, note: str, **extra) -> dict:
    report = {
        "as_of": now, "data_stale": False, "targets": {}, "orders": pd.DataFrame(columns=FILLS_COLUMNS),
        "positions": pd.DataFrame(columns=POSITIONS_COLUMNS), "account": {}, "signals": [],
        "planned_notionals": {}, "risk_violations": [], "limits": limits, "base_notional": base_notional,
        "model_attached": model is not None, "note": note, "deferred": [], "locked": False, "plan_only": False,
    }
    report.update(extra)
    return report


def run_paper(now=None, model_data: pd.DataFrame | None = None, prices=None, costs=None,
              legs=None, base_notional: float = 1_000_000.0, out_dir=None, model=None,
              corporate_actions: pd.DataFrame | None = None, limits: RiskLimits | None = None,
              plan_only: bool = False) -> dict:
    """Run today once: plan orders, send to the paper broker, return the daily report dict (also
    printed). Meant to be invoked once per trading day (owner: schedule it).

    LOCKED after the development sample (`paper_is_locked`, D37): nothing is computed, sent or
    written; the report says so (`report["locked"]`).

    Orders are sized off the last quote (`sizing="quote"`: nothing printed after the signal is
    used, and no bar for today is needed) and FILL at the last published daily close
    (`price_mode="quote"`) -- there is no live feed here, so a run at 17:00 fills at today's close
    and a run before the close at yesterday's -- BUT NEVER AT A CLOSE THAT PRINTED BEFORE THE SIGNAL
    BEHIND THE ORDER (ROUND-5 review finding): a trade whose information arrived at 17:00 ET is held
    back until the first close at/after it has printed (the next session's), because the previous
    close predates the release the trade is built on. Held-back trades stay in `report["targets"]`
    (what the strategy wants), are listed in `report["deferred"]`, and go out on the first run after
    that close. The backtest's own entry (the next session's open) cannot be reproduced live;
    `--mode replay` is the tool that proves parity. `model` is Step 7's optional trained-model hook
    (see src.bot.strategy.target_positions); `corporate_actions` (default: data/corporate_actions.csv)
    lets a caller isolate the run from the real dividend file; `limits` (default RiskLimits(): 4x
    gross, 2x per name) is the risk-limit set -- NOTE the 4x gross default binds whenever sleeves A
    and B overlap with combined |weight| above 2, and the bot then refuses the later entry (it says
    so in the report); the CLI exposes --max-gross-mult / --per-name-cap-mult.

    `plan_only=True` is what `--mode live` uses (ROUND-5 review finding): plan the day and print it,
    but create NO paper broker and touch NO ledger -- a live attempt that sends nothing must not book
    paper fills or save the paper account."""
    now = as_et(pd.Timestamp.now(tz=TZ) if now is None else now)
    limits = limits if limits is not None else RiskLimits()
    if paper_is_locked(now):
        report = _empty_report(now, base_notional, limits, model, _lock_note(now), locked=True, plan_only=plan_only)
        _print_daily_report(report)
        return report

    model_data = model_data if model_data is not None else load_model_data()
    prices = prices if prices is not None else PriceStore()
    costs = costs if costs is not None else default_costs()
    legs = legs or DEFAULT_LEGS

    snapshot = {"model_data": model_data, "prices": prices, "legs": legs}
    plan = plan_targets(now, snapshot, model=model, base_notional=base_notional)
    targets = plan["targets"]
    deferred = [(f"{s['sleeve']} {s['signal_month']}: signal public {pd.Timestamp(s['info_ts']):%Y-%m-%d %H:%M}; "
                 f"waiting for the first close at/after it ({pd.Timestamp(s['first_print']):%Y-%m-%d %H:%M}) "
                 f"- the last close on file predates the signal, so no order is sent yet")
                for s in plan["trades"] if s["executable"] and not s["priced"]]

    note = ""
    if _to_date(now) > pd.Timestamp(DEV_END):      # only reachable once the owner has unlocked the holdout
        note = (f"the sleeves only build signals from the development sample (<= {DEV_END}); the "
                f"holdout is locked, so no signal can be live on {now.date()} and the target book is flat")

    if plan_only:
        stale = is_data_stale(prices, set(targets), now)
        report = _empty_report(now, base_notional, limits, model, note, data_stale=stale, targets=targets,
                               signals=plan["trades"], planned_notionals=plan["notionals"], deferred=deferred,
                               risk_violations=check_risk(plan["fillable_notionals"], base_notional, limits),
                               plan_only=True)
        _print_daily_report(report)
        return report

    broker = PaperBroker(prices, costs, base_notional=base_notional, out_dir=out_dir,
                          corporate_actions=corporate_actions, limits=limits)
    stale = is_data_stale(prices, set(targets) | set(broker.current_shares()), now)
    fills = broker.rebalance(now, plan["fillable_targets"], sleeve_tag="paper", data_is_stale=stale,
                              price_mode="quote", planned_notionals=plan["fillable_notionals"],
                              not_before=plan["floors"])
    positions = broker.positions_snapshot(now)
    account_row = broker._account_history[-1] if broker._account_history else {}
    report = {
        "as_of": now, "data_stale": stale, "targets": targets, "orders": fills,
        "positions": positions, "account": account_row, "signals": plan["trades"],
        "planned_notionals": plan["notionals"], "risk_violations": list(broker.last_violations),
        "limits": broker.limits, "base_notional": base_notional, "model_attached": model is not None,
        "note": note, "deferred": deferred + list(broker.last_deferred), "locked": False, "plan_only": False,
    }
    _print_daily_report(report)
    return report


def _print_daily_report(report: dict) -> None:
    title = "LOCKED" if report.get("locked") else ("plan only - no orders, no ledger" if report.get("plan_only")
                                                    else f"data_stale={report['data_stale']}")
    print(f"=== Daily report {report['as_of']} ({title}) ===")
    if report.get("locked"):
        print("\n*** PAPER / LIVE MODES ARE LOCKED ***")
    if report.get("note"):
        print(f"NOTE: {report['note']}")
    if report.get("locked"):
        return

    print("\nLive signals (signal z -> sleeve weight; 'model' = the trained model's weight when one "
          "is attached, " + ("attached)" if report.get("model_attached") else "none attached)"))
    signals = report.get("signals") or []
    if signals:
        rows = [{"sleeve": s["sleeve"], "signal_month": s["signal_month"],
                 "z": None if s["z"] is None else round(float(s["z"]), 3),
                 "weight": None if s["weight"] is None else round(float(s["weight"]), 3),
                 "model": None if s["model_weight"] is None else round(float(s["model_weight"]), 3),
                 "entry": str(pd.Timestamp(s["entry_session"]).date()),
                 "exit": str(pd.Timestamp(s["exit_session"]).date()),
                 "taken": "yes" if s["executable"] else "no (legs fill on different sessions/sources)"}
                for s in signals]
        print(pd.DataFrame(rows).to_string(index=False))
    else:
        print("  (no signal is live)")

    print("\nTarget positions:", report["targets"])

    limits, base = report.get("limits"), report.get("base_notional")
    if limits is not None and base:
        gross = sum(abs(v) for v in (report.get("planned_notionals") or {}).values())
        print(f"\nRisk checks: planned gross exposure {gross:,.0f} vs limit "
              f"{limits.max_gross_exposure_mult:g}x base notional = {limits.max_gross_exposure_mult * base:,.0f}; "
              f"per-name cap {limits.per_name_cap_mult:g}x = {limits.per_name_cap_mult * base:,.0f}; "
              f"stale-data block {'ON' if report['data_stale'] else 'off'}")
        violations = report.get("risk_violations") or []
        print("  -> OK, nothing blocked" if not violations else "  -> " + "; ".join(violations))
        if violations:
            print("  (orders that would raise exposure past a limit were NOT sent; the limits can be changed "
                  "with --max-gross-mult / --per-name-cap-mult)")

    if report.get("deferred"):
        print("\nHeld back - no price has printed since the signal yet (an order never fills at a price older "
              "than its signal):")
        for line in report["deferred"]:
            print("  -", line)

    if report.get("plan_only"):
        print("\n(plan only: no paper broker was created and no ledger was read or written)")
        return

    print("\nToday's orders (price = the last close already printed; fee split = commission / half-spread / impact):")
    print(replay_report.orders_text(report["orders"], indent="  "))
    print("\nPositions:")
    print(replay_report.positions_text(report["positions"], indent="  "))
    acct = report["account"]
    if acct:
        print(f"\nEquity {acct.get('equity'):,.2f}  net_pnl {acct.get('net_pnl'):,.2f}  "
              f"realized {acct.get('realized_pnl'):,.2f}  unrealized {acct.get('unrealized_pnl'):,.2f}")
        print(f"Cumulative costs: fees_total {acct.get('fees_total'):,.2f}  "
              f"borrow_cost {acct.get('borrow_cost'):,.2f}  dividends {acct.get('dividends'):,.2f}")
        print(f"Exposure: gross {acct.get('gross_exposure'):,.2f}  net {acct.get('net_exposure'):,.2f}  "
              f"leverage {acct.get('leverage'):.3f}  drawdown {acct.get('drawdown'):.4f}")


# =================================================================================================
# --mode live (stub -- see module docstring)
# =================================================================================================
class LiveTradingRefused(RuntimeError):
    pass


def _place_live_orders(targets: dict) -> None:
    """Stub adapter to `_framework/gqh-webull-backtrader-starter/webull_bt/broker.py`'s
    WebullBroker. Not implemented -- see module docstring. Only reachable if the gate in
    `run_live` is somehow satisfied."""
    raise NotImplementedError(
        "Live order routing is a stub. Wire this to "
        "_framework/gqh-webull-backtrader-starter/webull_bt/broker.WebullBroker if/when the owner "
        "decides to go live -- this AI session will not do so itself."
    )


def run_live(i_understand_real_money: bool, env=None, **kwargs) -> dict:
    """Gate per ENGINE_SPEC addendum: refuses unless BOTH `--i-understand-real-money` AND
    WEBULL_APP_KEY/WEBULL_APP_SECRET are set. Raises LiveTradingRefused otherwise.

    Past the gate it only PLANS the day (`run_paper(plan_only=True)`: no paper broker, no ledger
    read or written) and hands the target book to the order-routing stub. It used to call the full
    paper run, which rebalanced and SAVED the paper account before the stub raised
    NotImplementedError -- so a live attempt that sent nothing booked paper fills, and the next real
    paper run saw no order left to place (ROUND-5 review finding). Also locked after the development
    sample (D37), like paper."""
    env = env if env is not None else os.environ
    has_creds = bool(env.get("WEBULL_APP_KEY")) and bool(env.get("WEBULL_APP_SECRET"))
    if not (i_understand_real_money and has_creds):
        raise LiveTradingRefused(
            "Refusing to place live orders: requires --i-understand-real-money AND "
            "WEBULL_APP_KEY/WEBULL_APP_SECRET env vars. Neither is set by this AI session."
        )
    targets = run_paper(plan_only=True, **kwargs)["targets"]
    _place_live_orders(targets)  # always raises NotImplementedError today -- see docstring
    return {}


# =================================================================================================
# CLI
# =================================================================================================
def _month_progress():
    """A progress callback for run_replay: one line per calendar month, so a long replay shows life."""
    state = {"month": None}

    def tick(session) -> None:
        month = pd.Timestamp(session).strftime("%Y-%m")
        if month != state["month"]:
            state["month"] = month
            print(f"  replaying {month} ...", flush=True)
    return tick


def _run_replay_cli(args, limits: RiskLimits) -> int:
    model_data = load_model_data()
    prices = PriceStore()
    costs = default_costs()
    print(f"Replay {args.start} .. {args.end} on the development sample (real prices, fills, fees); the "
          f"backtest it must reproduce is built afterwards.", flush=True)
    kwargs = {"out_dir": args.out_dir} if args.out_dir else {}
    try:
        report = run_replay(args.start, args.end, model_data, prices, costs, write_reports=True, limits=limits,
                            progress=_month_progress(), **kwargs)
    except PermissionError as e:
        print(f"REFUSED: {e}")
        return 2
    if "written" not in report:                                     # no session inside [start, end]
        print("No trading session between --start and --end: nothing to replay.")
        return 0
    log = report["day_log"]
    first, base = log[0]["date"], report["base_notional"]
    print()
    print(replay_report.header_text(first, log[-1]["date"], len(log), report["start_capital"], base, costs, limits))
    shown = 0
    for day in log:
        busy = len(day["orders"]) > 0
        if busy or args.all_days:
            print(replay_report.day_block(day, base, first, full=busy))
            shown += busy
    print("-" * 118)
    print(f"({shown} of {len(log)} sessions had orders; every session is in {report['files']['daily_report']})")
    summary_text = replay_report.console_summary(report, report["written"])
    print(summary_text)
    (Path(report["files"]["daily_report"]).parent / "replay_summary.txt").write_text(summary_text + "\n", encoding="utf-8")
    if not report["ok"]:
        print("  DIFF     :", report["per_symbol_diff"],
              f"pnl_gap(raw ledger)={report['pnl_gap']:,.2f} "
              f"pnl_gap(netting-aware, this is what 'ok' uses)={report['netting_aware_pnl_gap']:,.2f}",
              f"fills_match={report['fills_match']} holdings_match={report['holdings_match']}")
        for m in report["fill_mismatches"]:
            print("  FILL DIFF:", m)
        return 1
    return 0


def main(argv=None) -> int:
    # allow_abbrev=False: argparse would otherwise accept any unique PREFIX of an option, so
    # `--mode live --i` would count as `--i-understand-real-money`. That flag exists to be an
    # explicit acknowledgement; it must be typed out in full.
    p = argparse.ArgumentParser(description="ENGINE v2 ADDENDUM trading bot", allow_abbrev=False)
    p.add_argument("--mode", required=True, choices=["replay", "paper", "live"])
    p.add_argument("--start", default=None, help="--mode replay: first session (YYYY-MM-DD)")
    p.add_argument("--end", default=None, help="--mode replay: last session (YYYY-MM-DD, development sample only)")
    p.add_argument("--i-understand-real-money", action="store_true", dest="i_understand_real_money")
    p.add_argument("--now", default=None,
                   help="--mode paper: run as of this New York time, e.g. '2024-03-21 17:00' (default: right now)")
    p.add_argument("--max-gross-mult", type=float, default=None,
                   help="--mode paper/live: max gross exposure as a multiple of the base notional (default 4)")
    p.add_argument("--per-name-cap-mult", type=float, default=None,
                   help="--mode paper/live: max exposure in one symbol, multiple of the base notional (default 2)")
    p.add_argument("--out-dir", default=None,
                   help="where the ledger and reports go (replay default: results/bot/replay; paper default: results/bot)")
    p.add_argument("--all-days", action="store_true",
                   help="--mode replay: also print a one-line summary for the sessions without orders")
    args = p.parse_args(argv)
    limit_args = {k: v for k, v in (("max_gross_exposure_mult", args.max_gross_mult),
                                    ("per_name_cap_mult", args.per_name_cap_mult)) if v is not None}
    paper_kwargs = {"limits": RiskLimits(**limit_args)} if limit_args else {}
    if args.now is not None and args.mode != "paper":
        p.error("--now only applies to --mode paper")

    if args.mode == "replay":
        if not args.start or not args.end:
            p.error("--mode replay requires --start and --end")
        return _run_replay_cli(args, paper_kwargs.get("limits", RiskLimits()))

    if args.out_dir and args.mode == "paper":
        paper_kwargs["out_dir"] = args.out_dir

    if args.mode == "paper":
        run_paper(**paper_kwargs, **({"now": args.now} if args.now is not None else {}))
        return 0

    if args.mode == "live":
        try:
            run_live(args.i_understand_real_money, **paper_kwargs)
        except LiveTradingRefused as e:
            print(f"REFUSED: {e}")
            return 2
        except NotImplementedError as e:
            print(f"NOT IMPLEMENTED: {e}")
            return 3
        return 0

    return 1  # unreachable -- argparse choices already restrict --mode


if __name__ == "__main__":
    sys.exit(main())
