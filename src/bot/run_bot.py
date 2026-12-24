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
    the daily report, the HTML report and the CSV ledger into results/bot/replay_<label>_<start>_<end>/ or --out-dir (see
    src/bot/replay_report.py) and prints the end-of-run summary. Development period only: a window
    that ends after config.DEV_END is refused (D20 / D37) unless the owner unlocked the holdout (env
    RUN_HOLDOUT=1): then it may run to 2026-09-30 with the SAME frozen v1 rules (--label v1; nothing is tuned).
--inventory (with --mode replay; default OFF, so everything above is unchanged): replay the v2 inventory + intraday
    strategy of src/bot/inventory.py instead of the v1 sleeves. A decision every 30 minutes in 10:00-15:30 ET on minute
    bars (src/mft/data.py), signals from contract C3, kill switch C5, costs src/mft/costs.py. The replay is
    src.bot.strategy.replay_inventory; files go to results/bot/inventory_replay/<label>_<start>_<end> (label v2).
    A window past 2024-12-31 needs RUN_HOLDOUT=1 exactly like v1. See results/bot/inventory_replay/README.md.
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
    DEFAULT_LEGS, build_trades, extended_wall, plan_targets, shares_held_through, target_positions,
)

HOLDOUT_END = "2026-09-30"          # D44: the holdout is Jan 2025 - Sep 2026; no later price or signal is ever used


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


def load_model_data_for(end) -> pd.DataFrame:
    """data/model_data.csv for a window ending `end`: the development sample (<= 2024-12-31) by default;
    a window that runs into 2025-26 needs the holdout unlocked (env RUN_HOLDOUT=1, D20 / D37 / D44) and ends
    by 2026-09-30. Only the sleeve wall moves (strategy.extended_wall); no file is edited."""
    end = pd.Timestamp(end).normalize()
    if end <= pd.Timestamp(DEV_END):
        return load_model_data()
    if not allow_holdout():
        raise PermissionError(
            f"replay window ends {end.date()}, after the development sample ({DEV_END}): the holdout is locked "
            f"until the owner unlocks it (set RUN_HOLDOUT=1; docs/DECISIONS.md D20 / D37 / D44).")
    if end > pd.Timestamp(HOLDOUT_END):
        raise PermissionError(f"replay window ends {end.date()}, after the holdout ({HOLDOUT_END}, D44): no later data is used.")
    with extended_wall(end):
        return load_model_data()


# =================================================================================================
# --mode replay
# =================================================================================================
def run_replay(start, end, model_data: pd.DataFrame, prices, costs, legs=None,
                base_notional: float = 1_000_000.0, start_capital: float = 10_000_000.0,
                run_trades_fn=None, sample: str = "dev", out_dir=None,
                corporate_actions: pd.DataFrame | None = None, write_reports: bool = False,
                limits: RiskLimits | None = None, progress=None, label: str = "v1") -> dict:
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

    DEVELOPMENT PERIOD ONLY by default: a window that ends after config.DEV_END (2024-12-31) raises
    PermissionError unless the owner unlocked the holdout (env RUN_HOLDOUT=1; docs/DECISIONS.md D20 / D37).
    Unlocked, the window may run to 2026-09-30 (D44): the v1 trades are then built with the sleeve wall moved
    out to 2026-09-30 (strategy.extended_wall -- the same trade list the one-time holdout used, no
    parameter changes; not to the window's own end, or every trade still open then would be missing) and
    the engine reference runs with sample="all" (a `sample="dev"` call is switched
    to "all", or it would drop every 2025-26 trade). The caller must pass `model_data` loaded for that window
    (`load_model_data_for(end)`). `label` ("v1" = the pre-registered strategy) is only printed in the reports.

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
    kept in the report for diagnostics): that raw figure legitimately pays other fees/borrow than a
    net-position bot (more where opposite orders net, less where equal ones add up to a bigger order
    with more impact), growing with the window and with costs, and (read via `.iloc[-1]`)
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
    if pd.Timestamp(end).normalize() > pd.Timestamp(HOLDOUT_END):
        raise PermissionError(f"replay window ends {pd.Timestamp(end).date()}, after the holdout ({HOLDOUT_END}, D44).")
    beyond_dev = pd.Timestamp(end).normalize() > pd.Timestamp(DEV_END)
    if beyond_dev and sample == "dev":
        sample = "all"                    # the engine's "dev" sample would drop every 2025-26 trade
    if run_trades_fn is None:
        from src.lib.engine import run_trades as run_trades_fn  # real engine -- see module docstring
    legs = legs or DEFAULT_LEGS
    limits = limits if limits is not None else RiskLimits()
    out_dir = Path(out_dir) if out_dir is not None else BOT_DIR / "replay"

    with extended_wall(HOLDOUT_END if beyond_dev else None):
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
    report = {"ok": ok, "label": label, "replay_shares": replay_shares, "backtest_shares": backtest_shares,
              "per_symbol_diff": per_symbol_diff, "n_replay_fills": n_replay_fills,
              "n_backtest_fills": n_backtest_fills, "replay_net_pnl": replay_net_pnl,
              "backtest_net_pnl": backtest_net_pnl, "pnl_gap": pnl_gap,
              "netting_aware_backtest_net_pnl": netting_ref["net_pnl"], "netting_aware_pnl_gap": netting_gap,
              "fills_match": fills_match, "holdings_match": holdings_ok, "fill_mismatches": fill_mismatches,
              "carried_in": {r.symbol: int(r.shares) for r in carry.itertuples()}}

    if write_reports:
        art = {"sessions": sessions, "day_log": day_log, "broker": broker, "limits": limits, "result": result,
               "legs": legs, "prices": prices, "costs": costs, "base_notional": base_notional,
               "corp_actions": broker.corp_actions, "ledger_fills": fills, "ledger_account": account,
               "trades": trades, "label": label}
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


class PaperRunRefused(RuntimeError):
    pass


def _check_run_order(broker, now) -> None:
    """Raise PaperRunRefused if the ledger already holds a later run than `now`. Such a run would trade out of the
    LATER book at old prices, and the next one would trade back: a profit or loss that never happened. The account
    file only has dates, so within the last day the time of the last fill decides."""
    last_day = _to_date(broker._account_history[-1]["date"]) if broker._account_history else None
    last_fill = max((f["ts"] for f in broker._fills_history), default=None)
    if (last_day is not None and _to_date(now) < last_day) or (last_fill is not None and now < last_fill):
        last = f"last day {last_day.date()}" if last_day is not None else "no account row"
        last += f", last fill {last_fill:%Y-%m-%d %H:%M}" if last_fill is not None else ", no fill"
        raise PaperRunRefused(f"the paper ledger in {broker.out_dir} is already past {now:%Y-%m-%d %H:%M} ({last}); nothing "
                              f"was changed. Look at an earlier moment in an empty folder: --out-dir <new folder>.")


def _check_late_trades(broker, plan: dict, plan_at) -> None:
    """Raise PaperRunRefused if a trade that waits for a late closing price may be in the paper book already: then the price
    file is shorter than on the evening it was entered, and a plan without the trade would sell it. The book is what the
    last run with fills had planned; `plan_at(ts)` gives that plan on today's file, without the late trades."""
    last_fill = max((f["ts"] for f in broker._fills_history), default=None)
    late = [s for s in plan["trades"] if s["late_legs"] and last_fill is not None and s["first_print"] <= last_fill]
    if late and broker.current_shares() != {s: n for s, n in plan_at(last_fill)["fillable_targets"].items() if n != 0}:
        raise PaperRunRefused("; ".join(
            f"the price file holds no close at/after {s['first_print']:%Y-%m-%d %H:%M} for {', '.join(s['late_legs'])}, but the "
            f"trade {s['sleeve']} {s['signal_month']} may already be open" for s in late)
            + ". The file is probably shorter than at the last run; nothing was changed. Update it and run again.")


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
    and B overlap with combined |weight| above 2, and the bot then refuses the later trade for good
    (`plan_targets(limits=)`; it says so in the report); the CLI exposes --max-gross-mult /
    --per-name-cap-mult.

    The ledger only moves forward: a run dated before the last one saved in `out_dir` raises
    PaperRunRefused and changes nothing (`_check_run_order`). Repeating the last run is fine. The same if the
    price file has lost the closes behind a trade that is already open (`_check_late_trades`).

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

    def plan_at(ts):
        return plan_targets(ts, snapshot, model=model, base_notional=base_notional, limits=limits)
    plan = plan_at(now)
    targets = plan["targets"]
    waiting = [s for s in plan["trades"] if s["executable"] and not s["refused"] and not s["priced"]]
    deferred = [(f"{s['sleeve']} {s['signal_month']}: signal public {pd.Timestamp(s['info_ts']):%Y-%m-%d %H:%M}; "
                 + (f"no close at/after it is on file for {', '.join(s['late_legs'])}, so the whole trade waits"
                    if s["late_legs"] else
                    f"waiting for the first close at/after it ({pd.Timestamp(s['first_print']):%Y-%m-%d %H:%M}) "
                    f"- the last close on file predates the signal, so no order is sent yet"))
                for s in waiting]
    refused = [f"{s['sleeve']} {s['signal_month']}: trade refused for good, {s['refused']}"
               for s in plan["trades"] if s["refused"]]

    note = ""
    if _to_date(now) > pd.Timestamp(DEV_END):      # only reachable once the owner has unlocked the holdout
        note = (f"the sleeves only build signals from the development sample (<= {DEV_END}); the "
                f"holdout is locked, so no signal can be live on {now.date()} and the target book is flat")

    if plan_only:
        stale = is_data_stale(prices, set(targets), now)
        report = _empty_report(now, base_notional, limits, model, note, data_stale=stale, targets=targets,
                               signals=plan["trades"], planned_notionals=plan["notionals"], deferred=deferred,
                               risk_violations=refused + check_risk(plan["fillable_notionals"], base_notional, limits),
                               plan_only=True)
        _print_daily_report(report)
        return report

    broker = PaperBroker(prices, costs, base_notional=base_notional, out_dir=out_dir,
                          corporate_actions=corporate_actions, limits=limits)
    _check_run_order(broker, now)
    _check_late_trades(broker, plan, plan_at)
    stale = is_data_stale(prices, set(targets) | set(broker.current_shares()), now)
    fills = broker.rebalance(now, plan["fillable_targets"], sleeve_tag="paper", data_is_stale=stale,
                              price_mode="quote", planned_notionals=plan["fillable_notionals"],
                              not_before=plan["floors"])
    # a trade whose bars have stopped coming waits in the plan, so the broker's own stale-data check never sees it
    blocked = [f"{s['sleeve']} {s['signal_month']}: new entry blocked, data is stale"
               for s in waiting if stale and s["late_legs"]]
    positions = broker.positions_snapshot(now)
    account_row = broker._account_history[-1] if broker._account_history else {}
    report = {
        "as_of": now, "data_stale": stale, "targets": targets, "orders": fills,
        "positions": positions, "account": account_row, "signals": plan["trades"],
        "planned_notionals": plan["notionals"], "risk_violations": refused + blocked + list(broker.last_violations),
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
                 "taken": ("no (legs fill on different sessions/sources)" if not s["executable"]
                           else "no (risk limits)" if s.get("refused") else "yes")}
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
    prices = PriceStore()
    costs = default_costs()
    sample = "the 2025-26 holdout window (needs RUN_HOLDOUT=1)" if pd.Timestamp(args.end) > pd.Timestamp(DEV_END) else "the development sample"
    print(f"Replay [{args.label}] {args.start} .. {args.end} on {sample} (real prices, fills, fees); the "
          f"backtest it must reproduce is built afterwards.", flush=True)
    # a replay never touches the paper account: its own folder per label and window unless --out-dir says otherwise
    out_dir = args.out_dir or str(BOT_DIR / f"replay_{args.label}_{args.start}_{args.end}")
    try:
        model_data = load_model_data_for(args.end)
        report = run_replay(args.start, args.end, model_data, prices, costs, write_reports=True, limits=limits,
                            progress=_month_progress(), out_dir=out_dir, label=args.label)
    except PermissionError as e:
        print(f"REFUSED: {e}")
        return 2
    if "written" not in report:                                     # no session inside [start, end]
        print("No trading session between --start and --end: nothing to replay.")
        return 0
    log = report["day_log"]
    first, base = log[0]["date"], report["base_notional"]
    print()
    print(replay_report.header_text(first, log[-1]["date"], len(log), report["start_capital"], base, costs, limits,
                                    args.label))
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


# =================================================================================================
# --inventory: the v2 strategy (inventory + intraday). Reached ONLY through the flag; the v1 code above
# is untouched. The replay itself lives in src/bot/strategy.py (replay_inventory); this part is the CLI,
# the files and the HTML report.
# =================================================================================================
INVENTORY_DIR = BOT_DIR / "inventory_replay"
STOCK_SLOT = {"MGM": "s1", "WYNN": "s2", "RRR": "s3", "BYD": "s4"}      # one fixed colour per stock (replay_report._C)
V2_NOTE = ("v2 is a redesign made after the v1 review (v1 bought at the open and had no event-risk control); the design "
           "changes came from that review. Its thresholds are not tuned on 2025-26.")
MINUTE_DATA_FIRST_DAY = "2018-05-01"


def _inventory_overrides(args) -> dict:
    """Inventory parameters on top of inventory.DEFAULTS: --params-json first, then every --set KEY=VALUE
    ('tau_sessions.A=8' sets one half-life). Unknown keys are an error (a typo must not pass silently)."""
    import json
    from src.bot import inventory as inv
    out = {}
    if args.params_json:
        out.update(json.loads(Path(args.params_json).read_text(encoding="utf-8")))
    for item in args.set:
        key, eq, val = item.partition("=")
        if not eq:
            raise ValueError(f"--set expects KEY=VALUE, got {item!r}")
        if key.startswith("tau_sessions."):
            out.setdefault("tau_sessions", {})[key.split(".", 1)[1]] = float(val)
        else:
            out[key] = float(val)
    unknown = sorted(set(out) - set(inv.DEFAULTS))
    if unknown:
        raise ValueError(f"unknown inventory parameter(s) {unknown}; known: {sorted(inv.DEFAULTS)}")
    return out


def _inventory_window_check(start, end) -> None:
    """Same date rules as the v1 replay: dev sample by default, 2025-26 only with RUN_HOLDOUT=1 (D20 / D44), never later."""
    if pd.Timestamp(end).normalize() > pd.Timestamp(HOLDOUT_END):
        raise PermissionError(f"replay window ends {pd.Timestamp(end).date()}, after the holdout ({HOLDOUT_END}, D44).")
    if pd.Timestamp(end).normalize() > pd.Timestamp(DEV_END) and not allow_holdout():
        raise PermissionError(
            f"replay window ends {pd.Timestamp(end).date()}, after the development sample ({DEV_END}): the 2025-26 "
            f"window is locked until the owner unlocks it (set RUN_HOLDOUT=1; docs/DECISIONS.md D20 / D44).")


def _month_table(daily: pd.DataFrame) -> pd.DataFrame:
    """Net P&L of each calendar month (difference of the cumulative curve) and the days traded."""
    d = daily.copy()
    d["month"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m")
    return d.groupby("month").agg(net_pnl=("pnl", "sum"), sessions=("pnl", "size"),
                                  avg_gross=("gross", "mean")).reset_index()


def _bucket_table(orders: pd.DataFrame) -> pd.DataFrame:
    """Cost of the fills by half hour of the day (value-weighted bps of the traded dollars)."""
    if len(orders) == 0:
        return pd.DataFrame(columns=["slot", "orders", "traded", "fee", "half", "impact", "all_in"])
    o = orders.copy()
    mins = o["ts"].dt.hour * 60 + o["ts"].dt.minute
    o["slot"] = [f"{m // 60:02d}:{m % 60:02d}" for m in mins]
    g = o.groupby("slot")
    out = pd.DataFrame({"orders": g.size(), "traded": g["notional"].sum()})
    for col, name in (("fee_bps", "fee"), ("half_spread_bps", "half"), ("impact_bps", "impact")):
        out[name] = (o[col] * o["notional"]).groupby(o["slot"]).sum() / out["traded"]
    out["all_in"] = out["fee"] + out["half"] + out["impact"]
    return out.reset_index()


def inventory_summary_text(res: dict, meta: dict) -> str:
    """The plain-text summary printed at the end of a replay and saved next to the report."""
    s, b, c = res["summary"], res["summary"].get("bind", {}), res["costs"]
    if "net_pnl" not in s:
        return "No trading session in the window: nothing replayed."
    m = replay_report._money
    lines = [
        f"v2 inventory + intraday replay [{meta['label']}]  {res['start']} .. {res['end']}  ({meta['sample']})",
        f"  variant {res['variant']}, sessions {s['sessions']}, decision steps {s['steps']}, fills {s['orders']} "
        f"(unfilled: {s['unfilled_orders']}, skipped as too small: {s['skipped_small_orders']})",
        f"  params   : tier {res['params']['tier']}, unwind_hours {res['params']['unwind_hours']}, gross cap {m(res['params']['gross_cap_usd'])}, "
        f"base {m(res['params']['base_usd'])} per z, part_cap {res['params']['part_cap']}, neutral_tol {res['params']['neutral_tol']}, theta {res['params']['theta']}",
        f"             tau (sessions) {res['params']['tau_sessions']}; kill switch {'ON' if res['use_kill'] else 'OFF'}, stops {'ON' if res['use_stops'] else 'OFF'}, "
        f"min order {m(res['min_order_usd'])}, first decision {res['first_step'] // 60:02d}:{res['first_step'] % 60:02d}",
        f"  NET P&L after all costs : {m(s['net_pnl'], True)}   (before costs {m(s['pnl_before_costs'], True)})",
        f"  costs                   : trading {m(s['trade_costs'])} = fee {m(s['fee'])} + half-spread {m(s['half_spread'])} + impact {m(s['impact'])}"
        f"; borrow {m(s['borrow'])}; dividends {m(s['dividends'], True)}",
        f"  return on gross cap     : {s['return_on_gross_cap'] * 100:+.2f}% ({s['annual_return_on_gross_cap'] * 100:+.2f}% a year) on {m(s['gross_cap_usd'])}",
        f"  Sharpe (daily, ann.)    : {s['sharpe']:.2f}      max drawdown {m(s['max_drawdown_usd'], True)} ({s['max_drawdown_pct_of_cap'] * 100:.2f}% of the gross cap)",
        f"  turnover                : {m(s['traded_usd'])} traded = {s['turnover_x_gross_per_year']:.0f}x average gross a year; average fill {m(s['avg_order_usd'])}; "
        f"all-in cost {s['cost_bps_of_traded']:.1f} bp of dollars traded",
        f"  exposure                : average gross {m(s['avg_gross'])} (long {m(s['avg_long'])}, short {m(s['avg_short'])}), peak {m(s['peak_gross'])}",
        "  P&L by stock            : " + ", ".join(f"{k} {m(v, True)}" for k, v in s["stock_pnl"].items()),
        f"  rules that bound (of {b['steps']} steps): limit cut {b['steps_with_limit_cut']}, gross cap short of room {b['steps_room_short']}, "
        f"least-allocated order decided {b['steps_tiebreak_decided']}, long/short balance scaled {b['steps_neutrality_scaled']}, "
        f"participation cap cut an order {b['steps_part_cap_cut']}, kill switch active {b['steps_kill_active']} "
        f"(flatten fills {b['kill_flatten_orders']})",
        "  use of the liquidity limit (mean |position| / limit): " + ", ".join(
            f"{k} {v['mean'] * 100:.0f}% (limit about {m(v['mean_limit_usd'])})" for k, v in s["limit_use"].items()),
    ]
    if meta.get("cpp"):
        cpp = meta["cpp"]
        lines.append("  C++ check               : " + (f"ml_trainer inventory vs Python on {cpp['rows']} rows ({cpp['steps']} steps): "
                     f"{cpp['mismatches']} differences" if cpp.get("ran") else f"not run ({cpp.get('reason')})"))
    lines.append("  " + V2_NOTE)
    return "\n".join(lines)


def _inventory_html(path, res: dict, meta: dict) -> Path:
    """The HTML report of one replay (same look as the v1 report: replay_report._style / _table_fig)."""
    import numpy as np
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from src.lib.report_html import write_report
    C, style, table, money = replay_report._C, replay_report._style, replay_report._table_fig, replay_report._money
    s, b = res["summary"], res["summary"]["bind"]
    d, o, st, stocks = res["daily"].copy(), res["orders"], res["steps"], res["stocks"]
    d["date"] = pd.to_datetime(d["date"])
    day_of = lambda ts: ts.dt.tz_localize(None).dt.normalize()                    # noqa: E731  (wall-clock date)
    cum_cost = (o.groupby(day_of(o["ts"]))["cost_usd"].sum().reindex(d["date"], fill_value=0.0).cumsum()
                if len(o) else pd.Series(0.0, index=d["date"]))

    kpis = {
        "Net P&L after all costs": money(s["net_pnl"], True), "P&L before costs": money(s["pnl_before_costs"], True),
        "Trading costs": money(s["trade_costs"]), "Sharpe (daily, annualised)": f"{s['sharpe']:.2f}",
        "Max drawdown": f"{money(s['max_drawdown_usd'], True)} ({s['max_drawdown_pct_of_cap'] * 100:.2f}% of cap)",
        "Fills": f"{s['orders']:,}", "Turnover per year": f"{s['turnover_x_gross_per_year']:.0f}x average gross",
        "All-in cost of traded $": f"{s['cost_bps_of_traded']:.1f} bp", "Average gross": money(s["avg_gross"]),
        "Return on gross cap": f"{s['return_on_gross_cap'] * 100:+.2f}%"}

    eq = go.Figure()
    eq.add_trace(go.Scatter(x=d["date"], y=d["net_pnl"], mode="lines", name="Net P&L after all costs",
                            line=dict(color=C["s1"], width=2), hovertemplate="%{y:$,.0f}"))
    eq.add_trace(go.Scatter(x=d["date"], y=d["net_pnl"] + cum_cost.to_numpy(), mode="lines", name="Before trading costs",
                            line=dict(color=C["s2"], width=1.5, dash="dot"), hovertemplate="%{y:$,.0f}"))
    style(eq, "Cumulative P&L ($): after all costs and before trading costs")
    curve = d["net_pnl"].to_numpy(dtype=float)
    dd = go.Figure(go.Scatter(x=d["date"], y=curve - np.maximum.accumulate(np.maximum(curve, 0.0)), mode="lines",
                              line=dict(color=C["s1"], width=2), fill="tozeroy", fillcolor="rgba(57,135,229,0.10)",
                              hovertemplate="%{y:$,.0f}"))
    style(dd, "Drawdown of cumulative P&L ($)", height=260, legend=False)

    lu = s["limit_use"]
    last = st.groupby("date").last()                       # the limit of each day's last step
    titles = [f"{k}: average limit {money(lu[k]['mean_limit_usd'])}, average use {lu[k]['mean'] * 100:.0f}%" for k in stocks]
    pos = make_subplots(rows=2, cols=2, subplot_titles=titles, shared_xaxes=True, vertical_spacing=0.14)
    for i, k in enumerate(stocks):
        pos.add_trace(go.Scatter(x=d["date"], y=d[f"{k}_usd"], mode="lines", name=f"{k} position",
                                 line=dict(color=C[STOCK_SLOT[k]], width=1.5), hovertemplate="%{y:$,.0f}"),
                      row=i // 2 + 1, col=i % 2 + 1)
    style(pos, "Position at each close ($; long above zero, short below)", height=560, legend=False)
    use = go.Figure()
    for k in stocks:
        use.add_trace(go.Scatter(x=pd.to_datetime(last.index), y=100.0 * last[f"{k}_after"].abs() / last[f"{k}_limit"].where(last[f"{k}_limit"] > 0),
                                 mode="lines", name=k, line=dict(color=C[STOCK_SLOT[k]], width=1.5), hovertemplate="%{y:.1f}%"))
    style(use, "Use of each stock's liquidity limit at the day's last step (100% = at the limit)")

    bt = _bucket_table(o)
    cost_fig = go.Figure()
    for col, name, slot in (("fee", "Fee", "s1"), ("half", "Half-spread", "s2"), ("impact", "Impact", "s3")):
        cost_fig.add_trace(go.Bar(x=bt["slot"], y=bt[col], name=name, marker=dict(color=C[slot]), hovertemplate="%{y:.1f} bp"))
    cost_fig.update_layout(barmode="stack")
    style(cost_fig, "All-in cost by half hour of the day (bp of the dollars traded)")
    cost_fig.update_xaxes(type="category", showspikes=False)

    months = _month_table(res["daily"])
    mo = go.Figure(go.Bar(x=months["month"], y=months["net_pnl"], name="Net P&L", hovertemplate="%{y:$,.0f}",
                          marker=dict(color=[C["s1"] if v >= 0 else C["neg"] for v in months["net_pnl"]], cornerradius=4)))
    style(mo, "Net P&L after costs by month ($): blue = gain, red = loss", legend=False)
    mo.update_xaxes(type="category", showspikes=False)
    ps = go.Figure(go.Bar(x=list(s["stock_pnl"]), y=list(s["stock_pnl"].values()), hovertemplate="%{y:$,.0f}",
                          marker=dict(color=[C[STOCK_SLOT[k]] for k in s["stock_pnl"]], cornerradius=4)))
    style(ps, "Net P&L by stock ($, costs of that stock included)", height=300, legend=False)
    ps.update_xaxes(showspikes=False)

    n = max(b["steps"], 1)
    rules = [
        ("Liquidity limit cut a target", b["steps_with_limit_cut"], "|net target| was above tier x hour volume x unwind hours"),
        ("Gross cap left too little room", b["steps_room_short"], "increases asked for more than gross cap minus the book"),
        ("Least-allocated-first decided who got cut", b["steps_tiebreak_decided"], "serving the most allocated stock first would have split the room differently"),
        ("Long/short balance scaled a side", b["steps_neutrality_scaled"], "|long - short| above neutral_tol x gross"),
        ("Participation cap cut an order", b["steps_part_cap_cut"], "order above part_cap x this hour's dollar volume"),
        ("Kill switch active", b["steps_kill_active"], "some stock had its event-risk switch on (target forced to 0)")]
    bind_fig = table(go, ["Rule", "Steps", "Share of steps", "What counts"],
                     [[r[0] for r in rules], [f"{r[1]:,}" for r in rules], [f"{100.0 * r[1] / n:.2f}%" for r in rules],
                      [r[2] for r in rules]], f"How often each rule bound (of {n:,} decision steps)", widths=[2.2, 0.8, 1, 3.4])
    use_fig = table(go, ["Stock", "Average limit", "Average |position|", "Mean use of limit", "95th percentile", "Steps at limit", "Steps cut by limit", "Steps with kill switch"],
                    [stocks, [money(lu[k]["mean_limit_usd"]) for k in stocks], [money(lu[k]["mean_abs_position_usd"]) for k in stocks],
                     [f"{lu[k]['mean'] * 100:.0f}%" for k in stocks], [f"{lu[k]['p95'] * 100:.0f}%" for k in stocks],
                     [f"{lu[k]['share_at_limit'] * 100:.1f}%" for k in stocks], [f"{b['limit_cut_by_stock'][k]:,}" for k in stocks],
                     [f"{b['kill_by_stock'][k]:,}" for k in stocks]], "Positions vs limits, per stock")
    month_fig = table(go, ["Month", "Net P&L after costs", "Sessions", "Average gross"],
                      [months["month"].tolist(), [money(v, True) for v in months["net_pnl"]], months["sessions"].tolist(),
                       [money(v) for v in months["avg_gross"]]], "Month by month")
    big = o.reindex(o["notional"].sort_values(ascending=False).index).head(300).sort_values("ts") if len(o) else o
    fills_fig = table(go, ["Time (ET)", "Stock", "Side", "Shares", "Fill price", "Notional", "Fee bp", "Half-spread bp", "Impact bp", "Cost $", "Flags"],
                      [[] for _ in range(11)] if len(big) == 0 else [
                          big["ts"].dt.strftime("%Y-%m-%d %H:%M").tolist(), big["stock"].tolist(), big["side"].tolist(),
                          [f"{v:+,d}" for v in big["shares"]], [f"{v:,.2f}" for v in big["fill_ref"]],
                          [f"{v:,.0f}" for v in big["notional"]], [f"{v:.1f}" for v in big["fee_bps"]],
                          [f"{v:.1f}" for v in big["half_spread_bps"]], [f"{v:.1f}" for v in big["impact_bps"]],
                          [f"{v:,.2f}" for v in big["cost_usd"]],
                          [("kill " if k else "") + ("cap " if c else "") for k, c in zip(big["kill_flatten"], big["part_cap_hit"])]],
                      f"The 300 largest of {len(o):,} fills (all of them are in inventory_orders.csv)", widths=[1.6, 0.8, 0.8, 1, 1, 1.1, 0.8, 1.1, 1, 0.9, 1], cap=560)
    notes = [
        meta["label_text"],
        V2_NOTE,
        "Decisions: every 30 minutes from 10:00 to 15:30 ET (to 12:30 on 13:00-close days). Signals, volumes, volatility and prices are past only: "
        "the mark is the close of the last minute bar that started before the decision, a signal needs info_ts before the decision.",
        "Fills: whole shares at the mark, priced at the open of the decision minute (the first bar within 5 minutes). Costs: fee 1 bp + half-spread of "
        "that half hour + 0.7 x sigma_daily_20 x sqrt(dollars / day volume) (src/mft/costs.py), charged on every fill; the orders of one day in one "
        "stock and direction count as one order. Borrow 0.5% a year on shorts "
        "and dividends at the ex-date as in v1. Nasdaq-venue minute bars only; hour volumes are scaled to consolidated volume.",
        f"Sizing: {money(res['params']['base_usd'])} per unit of decayed signal strength and source, limit per stock = tier {res['params']['tier']} x "
        f"hour dollar volume (5-session mean) x {res['params']['unwind_hours']} hours, gross cap {money(res['params']['gross_cap_usd'])}. "
        "Return is shown on the gross cap because capital is not a constraint here.",
        f"Kill switch {'ON' if res['use_kill'] else 'OFF (comparison run)'}; stops {'ON' if res['use_stops'] else 'OFF'}; "
        f"orders below {money(res['min_order_usd'])} {'skipped' if res['min_order_usd'] else 'not skipped'}.",
        "The weekly source uses live timing (public the day after the week ends), an assumption that needs a live ADS-B/FAA feed."]
    sections = [
        {"title": "Summary", "kpis": kpis, "plots": [eq, dd]},
        {"title": "Positions and limits", "kpis": {}, "plots": [pos, use, use_fig, bind_fig]},
        {"title": "Costs", "kpis": {}, "plots": [cost_fig]},
        {"title": "Results", "kpis": {}, "plots": [ps, mo, month_fig]},
        {"title": "Fills", "kpis": {}, "plots": [fills_fig, table(go, ["Notes"], [notes], "How to read this report")]},
    ]
    return write_report(sections, path, title=f"v2 inventory + intraday replay [{meta['label']}] {res['start']} to {res['end']}")


def write_inventory_outputs(out_dir, res: dict, meta: dict, summary_only: bool = False) -> dict:
    """Write the CSVs, replay_summary.json / .txt and replay_report.html of one replay; returns {name: path}.
    summary_only: just replay_summary.json / .txt (for parameter sweeps); tables of an earlier replay in the folder are deleted."""
    import json
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    if summary_only:                                          # the tables of an earlier replay would belong to other settings
        for name in ("inventory_orders.csv", "inventory_steps.csv", "inventory_daily.csv", "replay_report.html"):
            (out_dir / name).unlink(missing_ok=True)
    for name, frame in (("inventory_orders.csv", res["orders"]), ("inventory_steps.csv", res["steps"]),
                        ("inventory_daily.csv", res["daily"])):
        if summary_only:
            break
        frame.to_csv(out_dir / name, index=False)
        files[name] = str(out_dir / name)
    text = inventory_summary_text(res, meta)
    (out_dir / "replay_summary.txt").write_text(text + "\n", encoding="utf-8")
    payload = {"label": meta["label"], "start": res["start"], "end": res["end"], "variant": res["variant"],
               "sample": meta["sample"], "params": res["params"], "use_kill": res["use_kill"], "use_stops": res["use_stops"],
               "min_order_usd": res["min_order_usd"], "first_step": res["first_step"], "summary": res["summary"], "cpp_check": meta.get("cpp"),
               "events": meta.get("events")}
    (out_dir / "replay_summary.json").write_text(json.dumps(payload, indent=1, default=float), encoding="utf-8")
    files["replay_summary.txt"], files["replay_summary.json"] = str(out_dir / "replay_summary.txt"), str(out_dir / "replay_summary.json")
    if "net_pnl" in res["summary"] and not summary_only:
        files["replay_report.html"] = str(_inventory_html(out_dir / "replay_report.html", res, meta))
    return files


def _run_inventory_cli(args) -> int:
    """--inventory --mode replay: the v2 replay of [--start, --end], files in --out-dir."""
    from src.bot import strategy
    label = "v2" if args.label == "v1" else args.label          # v1 is the pre-registered strategy; --inventory is never v1
    try:
        params = _inventory_overrides(args)
        _inventory_window_check(args.start, args.end)
        hh, _, mm = args.first_step.partition(":")
        first_step = int(hh) * 60 + int(mm or 0)
        if not (570 <= first_step <= 930):
            raise ValueError(f"--first-step {args.first_step} must be between 09:30 and 15:30")
    except (PermissionError, ValueError) as e:
        print(f"REFUSED: {e}")
        return 2
    start = max(pd.Timestamp(args.start), pd.Timestamp(MINUTE_DATA_FIRST_DAY))
    sample = "2025-26 window" if pd.Timestamp(args.end) > pd.Timestamp(DEV_END) else "development sample"
    print(f"Replay [{label}] inventory + intraday {start.date()} .. {args.end} ({sample}, variant {args.variant}, "
          f"minute bars, a decision every 30 minutes).", flush=True)
    out_dir = args.out_dir or str(INVENTORY_DIR / f"{label}_{args.start}_{args.end}")
    res = strategy.replay_inventory(start, args.end, params=params, variant=args.variant, use_kill=not args.no_kill,
                                    use_stops=args.stops, min_order_usd=args.min_order_usd,
                                    first_step=first_step, progress=_month_progress(), with_alloc_inputs=args.check_cpp)
    from src.mft import events as mft_events
    ev = mft_events.load_events(variant=args.variant, sources=list(strategy.INV_SOURCES))
    meta = {"label": label, "sample": sample, "label_text": f"{label} = the v2 inventory + intraday strategy (events A, B_live, C20, weekly; {args.variant})",
            "events": ev[ev["stock"] == "MGM"].groupby("source").size().to_dict()}
    if args.check_cpp:
        meta["cpp"] = strategy.check_inventory_cpp(res["alloc_inputs"], params=res["params"])
    res["alloc_inputs"] = []                                      # large, only needed for the C++ check
    files = write_inventory_outputs(out_dir, res, meta, summary_only=args.summary_only)
    print()
    print(inventory_summary_text(res, meta))
    print(f"Files in {out_dir}: " + ", ".join(sorted(Path(f).name for f in files.values())))
    if args.check_cpp and (not meta["cpp"]["ran"] or meta["cpp"]["mismatches"]):
        print("FAILED: --check-cpp was asked for, but the C++ check did not run or found differences (see above).")
        return 1
    return 0


def main(argv=None) -> int:
    # allow_abbrev=False: argparse would otherwise accept any unique PREFIX of an option, so
    # `--mode live --i` would count as `--i-understand-real-money`. That flag exists to be an
    # explicit acknowledgement; it must be typed out in full.
    p = argparse.ArgumentParser(description="ENGINE v2 ADDENDUM trading bot", allow_abbrev=False)
    p.add_argument("--mode", required=True, choices=["replay", "paper", "live"])
    p.add_argument("--start", default=None, help="--mode replay: first session (YYYY-MM-DD)")
    p.add_argument("--end", default=None,
                   help="--mode replay: last session (YYYY-MM-DD). Up to 2024-12-31 (development sample); later, up to "
                        "2026-09-30, only with the holdout unlocked (set RUN_HOLDOUT=1)")
    p.add_argument("--label", default="v1",
                   help="--mode replay: the strategy version printed in the reports (v1 = the pre-registered strategy; with "
                        "--inventory the default becomes v2)")
    p.add_argument("--i-understand-real-money", action="store_true", dest="i_understand_real_money")
    p.add_argument("--now", default=None,
                   help="--mode paper: run as of this New York time, e.g. '2024-03-21 17:00' (default: right now)")
    p.add_argument("--max-gross-mult", type=float, default=None,
                   help="--mode paper/live: max gross exposure as a multiple of the base notional (default 4)")
    p.add_argument("--per-name-cap-mult", type=float, default=None,
                   help="--mode paper/live: max exposure in one symbol, multiple of the base notional (default 2)")
    p.add_argument("--out-dir", default=None,
                   help="where the ledger and reports go (replay default: results/bot/replay_<label>_<start>_<end>; "
                        "paper default: results/bot)")
    p.add_argument("--all-days", action="store_true",
                   help="--mode replay: also print a one-line summary for the sessions without orders")
    inv = p.add_argument_group("v2 inventory + intraday strategy (--inventory; default OFF = the v1 bot, unchanged)")
    inv.add_argument("--inventory", action="store_true",
                     help="--mode replay: trade the v2 inventory + intraday strategy instead of v1: a decision every 30 minutes "
                          "10:00-15:30 ET on minute bars, events of contract C3, kill switch C5, costs src/mft/costs.py; "
                          "label defaults to v2, output to results/bot/inventory_replay/<label>_<start>_<end>")
    inv.add_argument("--variant", choices=["hedged", "unhedged"], default="hedged",
                     help="--inventory: hedged = long MGM+WYNN, short RRR+BYD; unhedged = MGM+WYNN only (long only)")
    inv.add_argument("--params-json", default=None,
                     help="--inventory: JSON file with overrides of src/bot/inventory.py DEFAULTS (e.g. thresholds chosen by walk-forward)")
    inv.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                     help="--inventory: one override of DEFAULTS, repeatable, e.g. --set tier=0.03 --set tau_sessions.A=8")
    inv.add_argument("--no-kill", action="store_true", help="--inventory: ignore the kill switch (comparison run only)")
    inv.add_argument("--stops", action="store_true", help="--inventory: turn the k_stop stop on (default OFF; the backtest, the live loop and the paper program have it ON)")
    inv.add_argument("--min-order-usd", type=float, default=0.0,
                     help="--inventory: skip orders smaller than this many dollars (drift trades); flatten orders always go (default 0)")
    inv.add_argument("--first-step", default="10:00", metavar="HH:MM",
                     help="--inventory: time (ET) of the first decision of the day; the last stays 15:30 (default 10:00)")
    inv.add_argument("--summary-only", action="store_true",
                     help="--inventory: write only replay_summary.json / .txt (no CSVs, no HTML): for parameter sweeps")
    inv.add_argument("--check-cpp", action="store_true",
                     help="--inventory: also run every allocate()+orders() input through `ml_trainer inventory` and compare digit for digit")
    args = p.parse_args(argv)
    limit_args = {k: v for k, v in (("max_gross_exposure_mult", args.max_gross_mult),
                                    ("per_name_cap_mult", args.per_name_cap_mult)) if v is not None}
    paper_kwargs = {"limits": RiskLimits(**limit_args)} if limit_args else {}
    if args.now is not None and args.mode != "paper":
        p.error("--now only applies to --mode paper")

    if args.inventory:                                  # v2: everything it needs is in the block above main()
        if args.mode != "replay":
            print("REFUSED: --inventory runs in --mode replay only. The v2 paper account is src/bot/webull_paper.py and "
                  "src/live/loop.py (they call the same src/bot/inventory.py); this bot's paper/live modes stay v1 and locked (D37).")
            return 2
        if not args.start or not args.end:
            p.error("--mode replay requires --start and --end")
        return _run_inventory_cli(args)

    if args.mode == "replay":
        if not args.start or not args.end:
            p.error("--mode replay requires --start and --end")
        return _run_replay_cli(args, paper_kwargs.get("limits", RiskLimits()))

    if args.out_dir and args.mode == "paper":
        paper_kwargs["out_dir"] = args.out_dir

    if args.mode == "paper":
        try:
            run_paper(**paper_kwargs, **({"now": args.now} if args.now is not None else {}))
        except PaperRunRefused as e:
            print(f"REFUSED: {e}")
            return 2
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
