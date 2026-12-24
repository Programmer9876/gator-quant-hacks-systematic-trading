"""
replay_report.py -- everything the owner READS after `python -m src.bot.run_bot --mode replay`.

`run_bot.run_replay` does the trading (day by day, as if live) and the parity proof; this file turns
what it produced into four things a person can look at:

  1. a plain-text DAILY REPORT (`daily_report.txt`; the days with orders are also printed): for every
     session the live signals, the orders (price, shares, fee split), the end-of-day positions and the
     account line (cash, equity, realized / unrealized P&L after all costs, exposure, drawdown);
  2. an HTML REPORT (`replay_report.html`, written with `src.lib.report_html.write_report`): KPI cards,
     equity + drawdown, exposure, cumulative costs, monthly P&L, and the orders / trades / parity tables;
  3. the RECONCILIATION (`reconciliation_by_leg.csv` and the "reconciliation" block of
     `replay_summary.json`) that ties the three ledgers together, so "the bot reproduces the backtest"
     is a set of numbers, not a claim:

         engine P&L        (src.lib.engine.run_trades: continuous dollars per leg)
            -> ledger P&L  (src.lib.ledger.build_ledger: whole shares, explicit dividends)
            -> bot P&L     (PaperBroker: ONE net position per symbol, fees on each net fill)

     `decompose_ledger_vs_engine` splits the engine -> ledger gap, leg by leg, into whole-share
     rounding, the different notional the fees and borrow are charged on, the cash-dividend vs
     adjusted-close bookkeeping difference and, for D48 forced exits, the two opening prices;
     `bridge_ledger_to_bot` splits the ledger -> bot gap by line (trading P&L, fees, borrow, dividends).
     The bot's own total equals the netted accounting of the engine's fills to the cent (that is
     run_replay's `ok`);
  4. `replay_summary.json`: the headline numbers and the parity verdict in one machine-readable file.

Plain pandas, short functions, no hidden state. Dollar amounts are after ALL costs unless a name says
"gross".
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEV_END
from src.lib import calendar as calendar_lib
from src.lib.ledger import (
    FILLS_COLUMNS, _active_symbols, _dividend_events_for_leg, _to_date, leg_fee_breakdown, leg_notionals,
)

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
FILE_NAMES = {
    "daily_report": "daily_report.txt",
    "html": "replay_report.html",
    "summary": "replay_summary.json",
    "reconciliation_legs": "reconciliation_by_leg.csv",
    "trades": "replay_trades.csv",
}


# What a strategy label means in the reports. v1 = the pre-registered strategy (owner, 2026-10-03): its 2016-2024
# development sample and its one-time 2025-26 holdout were fixed before any result was seen.
LABELS = {"v1": "v1 = the pre-registered strategy (sleeves A, B_live, C20; $1M base per side; rules frozen before the holdout)"}


def label_text(label: str) -> str:
    return LABELS.get(label, str(label))


def is_holdout_window(end) -> bool:
    """True when the window runs past the development sample (2024-12-31), i.e. into the 2025-26 holdout."""
    return pd.Timestamp(end).normalize() > pd.Timestamp(DEV_END)


# =================================================================================================
# small formatting helpers
# =================================================================================================
def _money(x, signed: bool = False, decimals: int = 0) -> str:
    """12345.6 -> '$12,346' ; signed=True -> '+$12,346' / '-$12,346'."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    if round(x, decimals) == 0:
        x = 0.0                                   # never print "-$0" for a value like -1e-12
    sign = ("+" if x >= 0 else "-") if signed else ("-" if x < 0 else "")
    return f"{sign}${abs(x):,.{decimals}f}"


def _pct(x, decimals: int = 2) -> str:
    return "n/a" if x is None or not math.isfinite(x) else f"{100.0 * x:.{decimals}f}%"


def _num(x, decimals: int = 2) -> str:
    return "n/a" if x is None or not math.isfinite(x) else f"{x:,.{decimals}f}"


def _date_str(ts) -> str:
    return "" if ts is None or pd.isna(ts) else str(pd.Timestamp(ts).date())


def orders_table(orders: pd.DataFrame) -> pd.DataFrame:
    """The columns of an orders / fills frame worth reading, with the fee split spelled out."""
    if orders is None or len(orders) == 0:
        return pd.DataFrame(columns=["time", "symbol", "side", "shares", "price", "notional", "commission",
                                     "spread", "impact", "fee_total", "priced_by"])
    t = pd.to_datetime(orders["ts"], utc=True).dt.tz_convert("America/New_York")
    return pd.DataFrame({
        "time": t.dt.strftime("%H:%M").to_numpy(), "symbol": orders["symbol"].to_numpy(),
        "side": orders["side"].to_numpy(), "shares": orders["shares"].astype(int).to_numpy(),
        "price": orders["price"].astype(float).to_numpy(), "notional": orders["notional"].astype(float).to_numpy(),
        "commission": orders["fee_commission"].astype(float).to_numpy(),
        "spread": orders["fee_spread"].astype(float).to_numpy(),
        "impact": orders["fee_impact"].astype(float).to_numpy(),
        "fee_total": orders["fee_total"].astype(float).to_numpy(),
        "priced_by": orders["liquidity_source"].to_numpy(),
    })


def orders_text(orders: pd.DataFrame, indent: str = "    ") -> str:
    t = orders_table(orders)
    if t.empty:
        return indent + "(none)"
    shown = t.copy()
    shown["shares"] = shown["shares"].map(lambda v: f"{v:+,d}")
    shown["price"] = shown["price"].map(lambda v: f"{v:,.4f}")
    shown["notional"] = shown["notional"].map(lambda v: f"{v:,.0f}")
    for c in ("commission", "spread", "impact", "fee_total"):
        shown[c] = shown[c].map(lambda v: f"{v:,.2f}")
    return "\n".join(indent + line for line in shown.to_string(index=False).splitlines())


def positions_text(positions: pd.DataFrame, indent: str = "    ") -> str:
    """The positions that are still open (flat symbols are left out) as an aligned text table."""
    if positions is not None and len(positions):
        positions = positions[positions["shares"] != 0]
    if positions is None or len(positions) == 0:
        return indent + "(flat - no position held)"
    p = positions[["symbol", "shares", "avg_cost", "close_px", "market_value", "unrealized_pnl"]].copy()
    p["shares"] = p["shares"].map(lambda v: f"{int(v):+,d}")
    for c, f in (("avg_cost", "{:,.4f}"), ("close_px", "{:,.4f}")):
        p[c] = p[c].map(f.format)
    # whole dollars; int(round()) so a value like -1e-12 prints "0", not "-0"
    p["market_value"] = p["market_value"].map(lambda v: f"{int(round(v)):,d}")
    p["unrealized_pnl"] = p["unrealized_pnl"].map(lambda v: f"{int(round(v)):,d}")
    p = p.rename(columns={"close_px": "close", "market_value": "market_value", "unrealized_pnl": "unrealized"})
    return "\n".join(indent + line for line in p.to_string(index=False).splitlines())


def _signals_text(signals: list, day: pd.Timestamp, first_session, indent: str = "    ") -> str:
    if not signals:
        return indent + "(no signal is live)"
    rows = []
    for s in signals:
        entry, exit_ = pd.Timestamp(s["entry_session"]).normalize(), pd.Timestamp(s["exit_session"]).normalize()
        if not s["executable"]:
            status = "NOT TAKEN (legs fill on different sessions/sources - owner rule 1)"
        elif entry < pd.Timestamp(first_session) and day == pd.Timestamp(first_session):
            status = "carried in: already open before the window, bought at today's open"
        elif entry == day:
            status = "enters today (09:30 open)"
        elif exit_ == day:
            status = "exits today (at the close)"
        else:
            status = "held"
        z = s.get("z")
        rows.append({"sleeve": s["sleeve"], "signal_month": s["signal_month"],
                     "z": "" if z is None else f"{float(z):+.2f}", "weight": f"{float(s['weight']):+.3f}",
                     "enters": _date_str(entry), "exits": _date_str(exit_), "status": status})
    text = pd.DataFrame(rows).to_string(index=False)
    return "\n".join(indent + line for line in text.splitlines())


def _account_line(acct: dict, base_notional: float) -> list:
    if not acct:
        return []
    gross_x = acct["gross_exposure"] / base_notional if base_notional else float("nan")
    return [
        f"    cash {_money(acct['cash'])} | equity {_money(acct['equity'])} | net P&L after costs "
        f"{_money(acct['net_pnl'], signed=True)}",
        f"    realized {_money(acct['realized_pnl'], signed=True)} | unrealized {_money(acct['unrealized_pnl'], signed=True)} | "
        f"fees to date {_money(acct['fees_total'])} | borrow {_money(acct['borrow_cost'])} | "
        f"dividends {_money(acct['dividends'], signed=True)}",
        f"    exposure: gross {_money(acct['gross_exposure'])} ({gross_x:.2f}x base) | long {_money(acct['long_mv'])} | "
        f"short {_money(acct['short_mv'])} | net {_money(acct['net_exposure'], signed=True)} | drawdown {_pct(acct['drawdown'])}",
    ]


def day_block(day: dict, base_notional: float, first_session, full: bool = True) -> str:
    """One session of the daily report. `full=False` is the one-line form for a day with nothing to do."""
    d = pd.Timestamp(day["date"])
    head = f"{d.date()} {WEEKDAYS[d.dayofweek]}"
    orders = day["orders"]
    acct = day["account"]
    if not full and len(orders) == 0:
        pos = ", ".join(f"{r.symbol} {int(r.shares):+,d}" for r in day["positions"].itertuples()) or "flat"
        return (f"{head}  no orders | holding: {pos} | equity {_money(acct['equity'])} | "
                f"net P&L {_money(acct['net_pnl'], signed=True)}")
    lines = ["-" * 118, head, "  Live signals:", _signals_text(day["signals"], d, first_session)]
    lines.append("  Orders (open call = 09:30 entry price, close call = that session's close):")
    lines.append(orders_text(orders))
    lines.append("  Positions at the close:")
    lines.append(positions_text(day["positions"]))
    lines.append("  Account at the close:")
    lines.extend(_account_line(acct, base_notional))
    return "\n".join(lines)


def header_text(start, end, n_sessions: int, start_capital: float, base_notional: float, costs, limits,
                label: str = "v1") -> str:
    spreads = ", ".join(f"{k} {v:.2f} bp" for k, v in sorted(costs.half_spread_bps.items())) or "none measured"
    sample = ("2025-26 holdout window: the frozen rules, nothing tuned on it" if is_holdout_window(end)
              else "development sample only")
    return "\n".join([
        f"BOT REPLAY - DAILY REPORT  ({sample}; real prices, fills, fees, positions and P&L)",
        f"Strategy {label_text(label)}",
        f"Window {_date_str(start)} .. {_date_str(end)} | {n_sessions} sessions | start capital {_money(start_capital)} | "
        f"base notional {_money(base_notional)} per side at weight 1",
        f"Costs per side: commission {costs.fee_bps:g} bp + half-spread (measured: {spreads}; every other name "
        f"{costs.default_half_spread_bps:g} bp) x {costs.spread_mult:g} + impact {costs.impact_k:g} x sigma x "
        f"sqrt(notional / ADV$); borrow {100 * costs.borrow_annual:g}%/yr on shorts, by calendar day",
        f"Risk limits (shown, not enforced in a replay so it can mirror the backtest; enforced in --mode paper): "
        f"gross <= {limits.max_gross_exposure_mult:g}x base notional, one name <= {limits.per_name_cap_mult:g}x, "
        f"no new entries when the data is more than {limits.max_data_staleness_days} sessions old",
        "Orders: an open call (09:30) puts on new entries, a close call (16:00 / 13:00) takes off exits - "
        "the same fills the backtest assumes. Several trades on one symbol at the same moment are ONE net order.",
    ])


def daily_report_text(day_log: list, header: str, base_notional: float, first_session, full_days: bool = True) -> str:
    blocks = [header, ""]
    blocks.extend(day_block(d, base_notional, first_session, full=full_days or len(d["orders"]) > 0) for d in day_log)
    return "\n".join(blocks) + "\n"


# =================================================================================================
# headline numbers
# =================================================================================================
def account_kpis(account: pd.DataFrame, fills: pd.DataFrame, base_notional: float, limits) -> dict:
    """Headline numbers of a replay from its account table (one row per session) and net fills."""
    if len(account) == 0:
        return {"sessions": 0}
    acct = account.copy()
    last = acct.iloc[-1]
    start_capital = float(acct["equity"].iloc[0] - acct["net_pnl"].iloc[0])
    equity = acct["equity"].astype(float)
    daily_ret = equity.pct_change()
    daily_ret.iloc[0] = equity.iloc[0] / start_capital - 1.0
    std = float(daily_ret.std(ddof=1)) if len(daily_ret) > 1 else float("nan")
    sharpe = float(daily_ret.mean() / std * math.sqrt(252)) if std and math.isfinite(std) and std > 0 else float("nan")
    gross = acct["gross_exposure"].astype(float)
    invested = gross > 0
    f = fills if fills is not None else pd.DataFrame(columns=FILLS_COLUMNS)
    commission = float(f["fee_commission"].sum()) if len(f) else 0.0
    spread = float(f["fee_spread"].sum()) if len(f) else 0.0
    impact = float(f["fee_impact"].sum()) if len(f) else 0.0
    out = {
        "sessions": int(len(acct)), "start_capital": start_capital, "final_equity": float(last["equity"]),
        "net_pnl": float(last["net_pnl"]), "return_on_start_capital": float(last["net_pnl"]) / start_capital,
        "realized_pnl": float(last["realized_pnl"]), "unrealized_pnl": float(last["unrealized_pnl"]),
        "trading_pnl_before_costs": float(last["realized_pnl"] + last["unrealized_pnl"]),
        "fees_total": float(last["fees_total"]), "fees_commission": commission, "fees_spread": spread,
        "fees_impact": impact, "borrow_cost": float(last["borrow_cost"]), "dividends": float(last["dividends"]),
        "max_drawdown": float(acct["drawdown"].min()),
        "max_drawdown_dollars": float((equity - equity.cummax().clip(lower=start_capital)).min()),   # the start is a peak too
        "sharpe_daily_annualized": sharpe, "peak_gross_exposure": float(gross.max()),
        "peak_gross_x_base": float(gross.max() / base_notional),
        "avg_gross_x_base_when_invested": float(gross[invested].mean() / base_notional) if invested.any() else 0.0,
        "days_invested": int(invested.sum()), "n_net_fills": int(len(f)),
        "days_over_gross_limit": int((gross > limits.max_gross_exposure_mult * base_notional + 1e-6).sum()),
        "limit_gross_x_base": float(limits.max_gross_exposure_mult),
    }
    return out


def monthly_table(account: pd.DataFrame, fills: pd.DataFrame) -> pd.DataFrame:
    """Net P&L after costs and the fees paid in each calendar month (+ the number of net fills)."""
    if len(account) == 0:
        return pd.DataFrame(columns=["month", "net_pnl", "fees", "fills"])
    a = account.copy()
    a["date"] = pd.to_datetime(a["date"])
    a["month"] = a["date"].dt.strftime("%Y-%m")
    month_end = a.groupby("month").last()
    pnl = month_end["net_pnl"].diff().fillna(month_end["net_pnl"])
    fees = month_end["fees_total"].diff().fillna(month_end["fees_total"])
    n_fills = pd.Series(0, index=month_end.index)
    if fills is not None and len(fills):
        m = pd.to_datetime(fills["ts"], utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m")
        n_fills = m.value_counts().reindex(month_end.index).fillna(0).astype(int)
    return pd.DataFrame({"month": month_end.index, "net_pnl": pnl.to_numpy(), "fees": fees.to_numpy(),
                         "fills": n_fills.to_numpy(), "equity": month_end["equity"].to_numpy()})


# =================================================================================================
# reconciliation: engine -> ledger (per leg) and ledger -> bot (per line)
# =================================================================================================
LEG_COLUMNS = [
    "trade_id", "sleeve", "signal_month", "symbol", "d0", "d1", "shares", "notional_engine", "notional_shares",
    "undeployed", "growth_G", "engine_gross", "ledger_gross", "ledger_dividends", "engine_costs", "ledger_costs",
    "engine_net", "ledger_net", "ledger_minus_engine", "part_rounding_pnl", "part_dividend_method",
    "part_open_price", "part_fees_borrow", "unexplained",
]


def decompose_ledger_vs_engine(result, legs, prices, costs, base_notional: float,
                               corp_actions: pd.DataFrame, open_exit_keys=None) -> pd.DataFrame:
    """
    One row per LEG of every executed trade: what the engine books (continuous dollars) against what
    the share-level ledger books (`int(notional / fill price)` whole shares), and WHY they differ.

    Per leg, with n = the engine's signed notional, s = whole shares, P0 = entry fill, P1 = exit price,
    G = the engine's growth factor close(d0)/P0 x adj_close(d1)/adj_close(d0):
        engine gross P&L = n (G - 1)                       (the engine's daily marks telescope to this)
        ledger gross P&L = s (P1 - P0) + cash dividends
    and  ledger - engine  =
        part_rounding_pnl    (s P0 - n)(G - 1)              the P&L of the cash whole shares left undeployed
      + part_dividend_method s P0 (P1/P0 - G) + dividends   unadjusted price + cash dividends vs the
                                                            engine's adjusted-close total return
      + part_fees_borrow     -(fee/borrow differences)      the ledger charges the entry fee on s P0, the
                                                            exit fee on s P1 (the engine: both on n) and borrow on s P0
    This is an algebraic identity; `unexplained` (should be ~1e-9) proves the parts were computed
    from the same legs. The independent checks are in `reconcile_checks`.

    D48 forced exits (`open_exit_keys` = {(sleeve, signal_month, info_ts)} of the trades whose exit rule is
    ("open_on", day)) are closed at the OPEN of d1, but not at the same one: the engine takes O1, the open of the
    daily file (its growth is close(d0)/P0 x adj_open(d1)/adj_close(d0)), the ledger and the bot take
    `entry_price` = the first minute bar (O1 only without minute data). So for these legs P1 is that price,
    `part_dividend_method` is taken at O1, and the two opens get a part of their own (0 for all other legs):
      + part_open_price      s (P1 - O1)
    """
    open_exit_keys = open_exit_keys or set()
    rows = []
    trades = result.trades
    if trades is None or len(trades) == 0:
        return pd.DataFrame(columns=LEG_COLUMNS)
    executed = trades[(trades["skipped_reason"] == "") & trades["d0"].notna() & (trades["weight"] != 0)]
    for trade_id, (_, row) in enumerate(executed.iterrows(), start=1):      # same numbering as build_ledger
        weight, hedge_ratio = float(row["weight"]), row["hedge_ratio"]
        d0, d1 = _to_date(row["d0"]), _to_date(row["d1"])
        filter_date = _to_date(row["info_ts"])
        active_basket = _active_symbols(legs.long_basket, legs.universe_filter, filter_date)
        active_hedge = [] if legs.hedge_mode == "none" else _active_symbols(legs.hedge, legs.universe_filter, filter_date)
        if not active_basket:
            continue
        notional = leg_notionals(weight, hedge_ratio, legs.hedge_mode, active_basket, active_hedge, base_notional)
        days_held = (d1 - d0).days
        open_exit = (row["sleeve"], row["signal_month"], pd.Timestamp(row["info_ts"])) in open_exit_keys
        for sym in active_basket + active_hedge:
            n = float(notional[sym])
            p0, _ts, _src = prices.entry_price(sym, row["info_ts"])
            s = int(n / p0)                       # 0 shares = a leg too small to trade: no ledger fill at all
            p1 = p1_engine = float(prices.close(sym, d1))
            exit_adj = prices.adj_close(sym, d1)
            if open_exit:                         # D48: the engine sells at the daily file's open, the ledger at the first bar
                exit_adj = prices.adj_open(sym, d1)
                p1_engine = exit_adj * p1 / prices.adj_close(sym, d1)         # unadjusted
                p1 = float(prices.entry_price(sym, calendar_lib.session_open_close(d1)[0])[0])
            growth = (prices.close(sym, d0) / p0) * (exit_adj / prices.adj_close(sym, d0))
            sigma, adv = prices.sigma_adv(sym, d0)
            side_frac = costs.side_cost(sym, abs(n), sigma, adv)
            engine_costs = 2.0 * side_frac * abs(n) + (costs.borrow_cost(abs(n), days_held) if n < 0 else 0.0)
            fee_in = leg_fee_breakdown(costs, sym, abs(s * p0), sigma, adv)[3] if s else 0.0
            fee_out = leg_fee_breakdown(costs, sym, abs(s * p1), sigma, adv)[3] if s else 0.0
            borrow = costs.borrow_cost(abs(s * p0), days_held) if s < 0 else 0.0
            ledger_costs = fee_in + fee_out + borrow
            divs = sum(amt for _d, amt in _dividend_events_for_leg(corp_actions, sym, d0, d1, s))
            engine_gross = n * (growth - 1.0)
            ledger_gross = s * (p1 - p0)
            part_round = (s * p0 - n) * (growth - 1.0)
            part_div = s * p0 * (p1_engine / p0 - growth) + divs
            part_open = s * (p1 - p1_engine)
            part_fees = -(ledger_costs - engine_costs)
            engine_net = engine_gross - engine_costs
            ledger_net = ledger_gross + divs - ledger_costs
            rows.append({
                "trade_id": trade_id, "sleeve": row["sleeve"], "signal_month": row["signal_month"], "symbol": sym,
                "d0": d0, "d1": d1, "shares": s, "notional_engine": n, "notional_shares": s * p0,
                "undeployed": abs(n) - abs(s * p0), "growth_G": growth, "engine_gross": engine_gross,
                "ledger_gross": ledger_gross, "ledger_dividends": divs, "engine_costs": engine_costs,
                "ledger_costs": ledger_costs, "engine_net": engine_net, "ledger_net": ledger_net,
                "ledger_minus_engine": ledger_net - engine_net, "part_rounding_pnl": part_round,
                "part_dividend_method": part_div, "part_open_price": part_open, "part_fees_borrow": part_fees,
                "unexplained": (ledger_net - engine_net) - (part_round + part_div + part_open + part_fees),
            })
    return pd.DataFrame(rows, columns=LEG_COLUMNS)


def reconcile_checks(legs_df: pd.DataFrame, result, ledger_fills: pd.DataFrame, ledger_account: pd.DataFrame,
                     base_notional: float) -> dict:
    """INDEPENDENT checks that `decompose_ledger_vs_engine` rebuilt the two ledgers correctly (without
    them its "unexplained = 0" would only prove an algebraic identity):
      engine_trade_pnl_max_abs_diff  the legs re-add, trade by trade, to the engine's own net P&L
                                     (`net_ret x |weight| x base_notional` in result.trades), in dollars;
      ledger_costs_diff              the legs' fees + borrow re-add to the ledger's fills + borrow;
      ledger_gross_diff              the legs' gross P&L re-adds to the ledger's own fills (-sum of notional).
    All three should be ~0 (floating-point noise)."""
    out = {"legs": int(len(legs_df))}
    if legs_df.empty:
        return {**out, "engine_trade_pnl_max_abs_diff": 0.0, "ledger_costs_diff": 0.0, "ledger_gross_diff": 0.0}
    trades = result.trades
    ex = trades[(trades["skipped_reason"] == "") & trades["d0"].notna() & (trades["weight"] != 0)].reset_index(drop=True)
    engine_trade = (ex["net_ret"] * ex["weight"].abs() * base_notional).to_numpy()
    per_trade = legs_df.groupby("trade_id")["engine_net"].sum().reindex(range(1, len(ex) + 1)).fillna(0.0).to_numpy()
    out["engine_trade_pnl_max_abs_diff"] = float(np.abs(per_trade - engine_trade).max()) if len(ex) else 0.0
    borrow_total = float(ledger_account["borrow_cost"].iloc[-1]) if len(ledger_account) else 0.0
    fills_fee = float(ledger_fills["fee_total"].sum()) if len(ledger_fills) else 0.0
    out["ledger_costs_diff"] = float(abs(fills_fee + borrow_total - legs_df["ledger_costs"].sum()))
    gross_from_fills = float(-ledger_fills["notional"].sum()) if len(ledger_fills) else 0.0
    out["ledger_gross_diff"] = float(abs(gross_from_fills - legs_df["ledger_gross"].sum()))
    return out


def summarize_legs(legs_df: pd.DataFrame, start_capital: float) -> dict:
    """Totals of `decompose_ledger_vs_engine` (optionally already restricted to a window's trades)."""
    if legs_df.empty:
        return {"trades": 0, "legs": 0}
    t = legs_df
    return {
        "trades": int(t["trade_id"].nunique()), "legs": int(len(t)),
        "engine_net_pnl": float(t["engine_net"].sum()), "ledger_net_pnl": float(t["ledger_net"].sum()),
        "ledger_minus_engine": float(t["ledger_minus_engine"].sum()),
        "ledger_minus_engine_bps_of_capital": float(1e4 * t["ledger_minus_engine"].sum() / start_capital),
        "part_rounding_pnl": float(t["part_rounding_pnl"].sum()),
        "part_dividend_method": float(t["part_dividend_method"].sum()),
        "part_open_price": float(t["part_open_price"].sum()),
        "part_fees_borrow": float(t["part_fees_borrow"].sum()),
        "unexplained": float(t["unexplained"].abs().max()),
        "undeployed_cash_total": float(t["undeployed"].sum()),
        "max_abs_leg_residual": float(t["ledger_minus_engine"].abs().max()),
    }


def bridge_ledger_to_bot(ledger_account: pd.DataFrame, bot_account: pd.DataFrame, first_session, last_session) -> pd.DataFrame:
    """Window-level ledger -> bot bridge, line by line. The ledger columns are the CHANGE over the
    replay window (its account table is cumulative over the whole backtest); the bot's are its own
    totals (it starts the window with an empty book). Lines: trading P&L (realized + unrealized),
    fees, borrow, dividends, net P&L after costs; net = trading - fees - borrow + dividends."""
    cols = ["realized_pnl", "unrealized_pnl", "fees_total", "borrow_cost", "dividends", "net_pnl"]
    la = ledger_account.copy()
    if len(la):
        la["date"] = pd.to_datetime(la["date"])
        la = la.set_index("date").sort_index()
        before = la[la.index < pd.Timestamp(first_session)]
        upto = la[la.index <= pd.Timestamp(last_session)]
        start_vals = before.iloc[-1][cols] if len(before) else pd.Series(0.0, index=cols)
        end_vals = upto.iloc[-1][cols] if len(upto) else pd.Series(0.0, index=cols)
        led = (end_vals - start_vals).astype(float)
    else:
        led = pd.Series(0.0, index=cols)
    bot_last = bot_account.iloc[-1] if len(bot_account) else pd.Series(0.0, index=cols)
    bot = bot_last[cols].astype(float)
    lines = [
        ("Trading P&L (realized + unrealized)", led["realized_pnl"] + led["unrealized_pnl"],
         bot["realized_pnl"] + bot["unrealized_pnl"]),
        ("Fees (commission + spread + impact)", led["fees_total"], bot["fees_total"]),
        ("Borrow on shorts", led["borrow_cost"], bot["borrow_cost"]),
        ("Dividends received / paid", led["dividends"], bot["dividends"]),
        ("Net P&L after all costs", led["net_pnl"], bot["net_pnl"]),
    ]
    return pd.DataFrame([{"line": n, "backtest_ledger": a, "bot_replay": b, "bot_minus_ledger": b - a}
                         for n, a, b in lines])


def trade_table(day_log: list, result, first_session) -> pd.DataFrame:
    """One row per signal the bot saw during the window (a sleeve + signal month), with the engine's verdict
    (executed / why skipped), the entry and exit sessions, and whether the bot carried it in."""
    seen = {}
    for day in day_log:
        for s in day["signals"]:
            key = (s["sleeve"], s["signal_month"])
            if key not in seen:
                seen[key] = {"sleeve": s["sleeve"], "signal_month": s["signal_month"], "z": s.get("z"),
                             "weight": s["weight"], "entry_session": pd.Timestamp(s["entry_session"]).normalize(),
                             "exit_session": pd.Timestamp(s["exit_session"]).normalize(),
                             "bot_takes_it": bool(s["executable"]),
                             "carried_in": pd.Timestamp(s["entry_session"]).normalize() < pd.Timestamp(first_session)}
    t = pd.DataFrame(list(seen.values()))
    if t.empty:
        return pd.DataFrame(columns=["sleeve", "signal_month", "z", "weight", "entry_session", "exit_session",
                                     "bot_takes_it", "carried_in", "engine_status", "engine_net_pnl"])
    eng = result.trades[["sleeve", "signal_month", "skipped_reason", "net_ret", "weight"]].copy()
    eng["engine_net_pnl"] = eng["net_ret"] * eng["weight"].abs()      # x base_notional is applied by the caller
    eng["engine_status"] = np.where(eng["skipped_reason"] == "", "executed", "skipped: " + eng["skipped_reason"].astype(str))
    t = t.merge(eng[["sleeve", "signal_month", "engine_status", "engine_net_pnl"]],
                on=["sleeve", "signal_month"], how="left")
    return t.sort_values(["entry_session", "sleeve"]).reset_index(drop=True)


# =================================================================================================
# HTML report
# =================================================================================================
# Dark-mode slots of the validated palette (dataviz skill, references/palette.md), run through
# scripts/validate_palette.js against this report's panel colour #232322: blue / orange / aqua / yellow
# (categorical slots 1-4, fixed order) and blue <-> red for the sign of a monthly result.
_C = {"panel": "#232322", "grid": "#2c2c2a", "axis": "#383835", "ink": "#ffffff", "ink2": "#c3c2b7",
      "muted": "#898781", "s1": "#3987e5", "s2": "#d95926", "s3": "#199e70", "s4": "#c98500", "neg": "#e66767"}


def _style(fig, title: str, height: int = 380, legend: bool = True):
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=_C["ink"]), x=0.01), height=height,
        paper_bgcolor=_C["panel"], plot_bgcolor=_C["panel"], font=dict(color=_C["ink2"], size=12),
        margin=dict(l=60, r=30, t=50, b=70 if legend else 40), hovermode="x unified", showlegend=legend,
        legend=dict(orientation="h", y=-0.16, x=0.01, yanchor="top", font=dict(color=_C["ink2"])),
    )
    fig.update_xaxes(gridcolor=_C["grid"], linecolor=_C["axis"], zerolinecolor=_C["axis"], tickfont=dict(color=_C["muted"]),
                     showspikes=True, spikecolor=_C["muted"], spikethickness=1, spikedash="solid")
    fig.update_yaxes(gridcolor=_C["grid"], linecolor=_C["axis"], zerolinecolor=_C["axis"], tickfont=dict(color=_C["muted"]))
    return fig


def _table_height(columns: list, widths: list | None, page_px: int = 1100) -> int:
    """Pixel height a plotly table needs so no row is cut off: a row is as tall as its most-wrapped cell
    (about 7 px per character at 12 px type) plus padding; header, title and margins on top."""
    n = len(columns[0]) if columns else 0
    shares = widths or [1] * len(columns)
    total = float(sum(shares)) or 1.0
    height = 60 + 34 + 10
    for i in range(n):
        lines = 1
        for col, share in zip(columns, shares):
            chars_per_line = max(int(page_px * share / total / 7.0), 6)
            lines = max(lines, math.ceil(len(str(col[i])) / chars_per_line))
        height += 18 * lines + 10
    return height


def _table_fig(go, header: list, columns: list, title: str, widths: list | None = None, cap: int | None = None):
    """A plotly Table card. `widths` = relative column widths; `cap` = the tallest the card may be (a longer
    table scrolls inside its card instead of stretching the page)."""
    height = _table_height(columns, widths)
    if cap:
        height = min(height, cap)
    fig = go.Figure(go.Table(
        columnwidth=widths,
        header=dict(values=header, fill_color=_C["axis"], font=dict(color=_C["ink"], size=12), align="left",
                    line_color=_C["axis"], height=28),
        cells=dict(values=columns, fill_color=_C["panel"], font=dict(color=_C["ink2"], size=12), align="left",
                   line_color=_C["axis"], height=24)))
    fig.update_layout(title=dict(text=title, font=dict(size=15, color=_C["ink"]), x=0.01),
                      paper_bgcolor=_C["panel"], margin=dict(l=10, r=10, t=50, b=10), height=height)
    return fig


def build_html(path, title: str, kpis: dict, account: pd.DataFrame, fills: pd.DataFrame, monthly: pd.DataFrame,
               bridge: pd.DataFrame, trades: pd.DataFrame, parity_rows: list, recon_rows: list,
               notes: list, base_notional: float, gross_limit_x: float = 4.0) -> Path:
    """Write the replay's HTML report with src.lib.report_html.write_report and return its path."""
    import plotly.graph_objects as go
    from src.lib.report_html import write_report

    a = account.copy()
    a["date"] = pd.to_datetime(a["date"])
    cum_cost = a[["fees_total", "borrow_cost"]].copy()

    eq = go.Figure()
    eq.add_trace(go.Scatter(x=a["date"], y=a["net_pnl"], mode="lines", name="Net P&L after all costs",
                            line=dict(color=_C["s1"], width=2), fill="tozeroy", fillcolor="rgba(57,135,229,0.10)",
                            hovertemplate="%{y:$,.0f}"))
    _style(eq, "Cumulative net P&L after all costs ($)", legend=False)
    dd = go.Figure(go.Scatter(x=a["date"], y=a["drawdown"] * 100.0, mode="lines", name="Drawdown",
                              line=dict(color=_C["s1"], width=2), fill="tozeroy", fillcolor="rgba(57,135,229,0.10)",
                              hovertemplate="%{y:.3f}%"))
    _style(dd, "Drawdown of account equity (%)", height=260, legend=False)

    ex = go.Figure()
    ex.add_trace(go.Scatter(x=a["date"], y=a["gross_exposure"] / base_notional, mode="lines", name="Gross exposure",
                            line=dict(color=_C["s1"], width=2, shape="hv"), hovertemplate="%{y:.2f}x"))
    ex.add_trace(go.Scatter(x=a["date"], y=a["net_exposure"] / base_notional, mode="lines", name="Net exposure",
                            line=dict(color=_C["s2"], width=2, shape="hv"), hovertemplate="%{y:+.2f}x"))
    ex.add_hline(y=gross_limit_x, line=dict(color=_C["muted"], width=1),
                 annotation=dict(text=f"paper-mode gross limit {gross_limit_x:g}x", font=dict(color=_C["ink2"], size=11),
                                 xanchor="left"), annotation_position="top left")
    _style(ex, f"Exposure in multiples of the {base_notional:,.0f} base notional")

    co = go.Figure()
    fees_fills = fills.copy()
    if len(fees_fills):
        fees_fills["date"] = pd.to_datetime(fees_fills["ts"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
        daily_fee = fees_fills.groupby("date")[["fee_commission", "fee_spread", "fee_impact"]].sum()
        daily_fee = daily_fee.reindex(a["date"], fill_value=0.0).cumsum()
    else:
        daily_fee = pd.DataFrame(0.0, index=a["date"], columns=["fee_commission", "fee_spread", "fee_impact"])
    for col, name, color, wash in (("fee_commission", "Commission", _C["s1"], "rgba(57,135,229,0.25)"),
                                   ("fee_spread", "Half-spread", _C["s2"], "rgba(217,89,38,0.25)"),
                                   ("fee_impact", "Market impact", _C["s3"], "rgba(25,158,112,0.25)")):
        co.add_trace(go.Scatter(x=daily_fee.index, y=daily_fee[col], mode="lines", name=name, stackgroup="fees",
                                line=dict(color=color, width=2), fillcolor=wash, hovertemplate="%{y:$,.0f}"))
    co.add_trace(go.Scatter(x=a["date"], y=cum_cost["borrow_cost"], mode="lines", name="Borrow on shorts", stackgroup="fees",
                            line=dict(color=_C["s4"], width=2), fillcolor="rgba(201,133,0,0.25)", hovertemplate="%{y:$,.0f}"))
    _style(co, "Cumulative costs ($, stacked)")

    mo = go.Figure(go.Bar(x=monthly["month"], y=monthly["net_pnl"], name="Net P&L",
                          marker=dict(color=[_C["s1"] if v >= 0 else _C["neg"] for v in monthly["net_pnl"]],
                                      cornerradius=4), hovertemplate="%{y:$,.0f}"))
    mo.update_traces(width=0.32)
    _style(mo, "Net P&L after costs by month ($): blue = gain, red = loss", legend=False)
    mo.update_xaxes(type="category", showspikes=False)

    o = orders_table(fills)
    fills_fig = _table_fig(go, ["Time", "Symbol", "Side", "Shares", "Price", "Notional", "Commission", "Half-spread",
                                "Impact", "Total fee", "Priced by"],
                           [[] for _ in range(11)] if o.empty else [
                               (pd.to_datetime(fills["ts"], utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d %H:%M")).tolist(),
                               o["symbol"].tolist(), o["side"].tolist(), [f"{v:+,d}" for v in o["shares"]],
                               [f"{v:,.4f}" for v in o["price"]], [f"{v:,.0f}" for v in o["notional"]],
                               [f"{v:,.2f}" for v in o["commission"]], [f"{v:,.2f}" for v in o["spread"]],
                               [f"{v:,.2f}" for v in o["impact"]], [f"{v:,.2f}" for v in o["fee_total"]],
                               o["priced_by"].tolist()],
                           "Every fill the bot made (one row per symbol per moment; fees split into their three parts)",
                           widths=[1.6, 1, 1.3, 1, 1, 1.2, 1.1, 1.1, 1, 1.1, 1.1], cap=560)

    t = trades.copy()
    trade_cols = [t["sleeve"].tolist(), t["signal_month"].tolist(),
                  ["" if pd.isna(v) else f"{float(v):+.2f}" for v in t["z"]], [f"{float(v):+.3f}" for v in t["weight"]],
                  [_date_str(v) for v in t["entry_session"]], [_date_str(v) for v in t["exit_session"]],
                  ["yes" if v else "no" for v in t["bot_takes_it"]], ["yes" if v else "" for v in t["carried_in"]],
                  t["engine_status"].fillna("").tolist()] if len(t) else [[] for _ in range(9)]
    trades_fig = _table_fig(go, ["Sleeve", "Signal month", "z", "Weight", "Enters", "Exits", "Bot takes it",
                                 "Carried in", "Backtest engine"], trade_cols,
                            "Every signal that was live in the window (A = crowd, B = whales, C = hold-luck reversal)",
                            widths=[0.8, 1.1, 0.8, 1, 1.2, 1.2, 1, 1, 1.6], cap=560)

    mt = monthly
    monthly_fig = _table_fig(go, ["Month", "Net P&L after costs", "Fees paid", "Net fills", "Equity at month end"],
                             [mt["month"].tolist(), [_money(v, signed=True) for v in mt["net_pnl"]],
                              [_money(v) for v in mt["fees"]], mt["fills"].tolist(), [_money(v) for v in mt["equity"]]],
                             "Month by month (table view of the charts above)")

    is_pnl = [name.startswith(("Trading", "Dividends", "Net")) for name in bridge["line"]]   # fees / borrow are costs: no "+"
    bridge_fig = _table_fig(go, ["Line", "Backtest ledger (same window)", "Bot replay", "Bot minus ledger"],
                            [bridge["line"].tolist(),
                             [_money(v, signed=s) for v, s in zip(bridge["backtest_ledger"], is_pnl)],
                             [_money(v, signed=s) for v, s in zip(bridge["bot_replay"], is_pnl)],
                             [_money(v, signed=True) for v in bridge["bot_minus_ledger"]]],
                            "Ledger -> bot, line by line (the gap is design, not error: see the notes below)",
                            widths=[2.4, 1.4, 1.2, 1.4])
    parity_fig = _table_fig(go, ["Check", "Result"], [[r[0] for r in parity_rows], [r[1] for r in parity_rows]],
                            "Parity with the backtest (src.lib.engine.run_trades -> src.lib.ledger.build_ledger)",
                            widths=[3, 2])
    recon_fig = _table_fig(go, ["Engine -> ledger reconciliation (trades closed in the window)", "Value"],
                           [[r[0] for r in recon_rows], [r[1] for r in recon_rows]],
                           "Engine P&L vs share-level ledger P&L", widths=[3, 2])
    notes_fig = _table_fig(go, ["Notes"], [notes], "How to read this report")

    sections = [
        {"title": "Summary", "kpis": kpis, "plots": [eq, dd]},
        {"title": "Exposure and costs", "kpis": {}, "plots": [ex, co]},
        {"title": "Results by month", "kpis": {}, "plots": [mo, monthly_fig]},
        {"title": "Trades and orders", "kpis": {}, "plots": [trades_fig, fills_fig]},
        {"title": "Does the bot reproduce the backtest?", "kpis": {}, "plots": [parity_fig, bridge_fig, recon_fig, notes_fig]},
    ]
    return write_report(sections, path, title=title)


# =================================================================================================
# put it all together
# =================================================================================================
def write_all(out_dir, report: dict, art: dict) -> dict:
    """Write daily_report.txt, replay_report.html, replay_summary.json, replay_trades.csv and
    reconciliation_by_leg.csv into `out_dir`. `report` is run_replay's parity dict, `art` its artifacts
    (see run_replay). Returns {"files": {name: path}, "kpis": ..., "reconciliation": ..., "bridge": df}."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sessions = art["sessions"]
    first, last = sessions[0], sessions[-1]
    base = art["base_notional"]
    broker = art["broker"]
    account = pd.DataFrame(broker._account_history)
    fills = pd.DataFrame(broker._fills_history, columns=FILLS_COLUMNS)
    kpi = account_kpis(account, fills, base, art["limits"])
    monthly = monthly_table(account, fills)

    # ---- engine -> ledger, for the trades that CLOSE inside the window
    label = art.get("label", "v1")
    rows = art["result"].trades            # how the engine closed each trade, not how it was planned (a leg may stop trading)
    open_keys = {(r.sleeve, r.signal_month, pd.Timestamp(r.info_ts)) for r in rows[rows["exit_at"] == "open"].itertuples()}
    legs_all = decompose_ledger_vs_engine(art["result"], art["legs"], art["prices"], art["costs"], base, art["corp_actions"],
                                          open_exit_keys=open_keys)
    in_window = legs_all[(legs_all["d1"] >= first) & (legs_all["d1"] <= last)] if len(legs_all) else legs_all
    checks = reconcile_checks(legs_all, art["result"], art["ledger_fills"], art["ledger_account"], base)
    legs_sum = summarize_legs(in_window, kpi["start_capital"])
    bridge = bridge_ledger_to_bot(art["ledger_account"], account, first, last)

    # ---- engine's own window P&L (its daily table) vs the ledger's, same sessions
    eng_daily = art["result"].daily
    engine_window = float(eng_daily.loc[(eng_daily.index >= first) & (eng_daily.index <= last), "net_pnl"].sum()) if len(eng_daily) else 0.0
    ledger_window = float(bridge.loc[bridge["line"] == "Net P&L after all costs", "backtest_ledger"].iloc[0])
    recon = {
        "window": [_date_str(first), _date_str(last)],
        "engine_net_pnl_window": engine_window, "ledger_net_pnl_window": ledger_window,
        "ledger_minus_engine_window": ledger_window - engine_window,
        "ledger_minus_engine_window_bps_of_capital": 1e4 * (ledger_window - engine_window) / kpi["start_capital"],
        "trades_closed_in_window": legs_sum,
        "all_dev_trades": summarize_legs(legs_all, kpi["start_capital"]),     # the same split over EVERY executed trade the engine ran (the development sample; sample="all" for a holdout window)
        "checks": checks,
        "bot_net_pnl": float(report["replay_net_pnl"]),
        "bot_minus_netted_backtest_fills": float(report["replay_net_pnl"] - report["netting_aware_backtest_net_pnl"]),
        "bot_minus_ledger_window": float(report["replay_net_pnl"] - ledger_window),
    }

    # ---- text + CSV
    header = header_text(first, last, len(sessions), kpi["start_capital"], base, art["costs"], art["limits"], label)
    text = daily_report_text(art["day_log"], header, base, first)
    (out_dir / FILE_NAMES["daily_report"]).write_text(text, encoding="utf-8")
    trades = trade_table(art["day_log"], art["result"], first)
    if len(trades):
        trades["engine_net_pnl"] = trades["engine_net_pnl"] * base
    trades.to_csv(out_dir / FILE_NAMES["trades"], index=False)
    legs_all.to_csv(out_dir / FILE_NAMES["reconciliation_legs"], index=False)

    # ---- HTML
    k = lambda label, v: (label, v)   # noqa: E731 -- tiny readability helper for the KPI dict below
    kpi_cards = dict([
        k("Strategy", label), k("Window", f"{_date_str(first)} to {_date_str(last)}"),
        k("Sessions replayed", f"{kpi['sessions']} sessions"),
        k("Net P&L after all costs", _money(kpi["net_pnl"], signed=True)),
        k("Return on start capital", _pct(kpi["return_on_start_capital"])),
        k("Trading P&L before costs", _money(kpi["trading_pnl_before_costs"], signed=True)),
        k("Fees (commission + spread + impact)", _money(kpi["fees_total"])), k("Borrow on shorts", _money(kpi["borrow_cost"])),
        k("Dividends", _money(kpi["dividends"], signed=True)), k("Max drawdown", _pct(kpi["max_drawdown"], 3)),
        k("Sharpe (daily, annualized)", f"{_num(kpi['sharpe_daily_annualized'])} (a demonstration, not evidence)"),
        k("Peak gross exposure", f"{kpi['peak_gross_x_base']:.2f}x base"), k("Net fills", f"{kpi['n_net_fills']} fills"),
        k("Parity with the backtest", "PASS" if report["ok"] else "FAIL"),
    ])
    parity_rows = [
        ("Fills match the backtest, fill by fill (time, symbol, shares, price)", "yes" if report["fills_match"] else "NO"),
        ("End-of-session holdings match on every session", "yes" if report["holdings_match"] else "NO"),
        ("Bot P&L vs the netted accounting of the backtest's fills", f"gap {_money(report['netting_aware_pnl_gap'], decimals=4)}"),
        ("Carried in at the window start", ", ".join(f"{s} {n:+,d}" for s, n in report["carried_in"].items()) or "nothing (flat at the start)"),
        ("Net fills: bot / backtest ledger (per-trade fills)", f"{report['n_replay_fills']} / {report['n_backtest_fills']}"),
        ("Overall", "PASS" if report["ok"] else "FAIL"),
    ]
    ls = legs_sum
    recon_rows = [
        ("Trades closed in the window / legs", f"{ls.get('trades', 0)} / {ls.get('legs', 0)}"),
        ("Engine net P&L (continuous dollars)", _money(ls.get("engine_net_pnl", 0.0), signed=True)),
        ("Ledger net P&L (whole shares)", _money(ls.get("ledger_net_pnl", 0.0), signed=True)),
        ("Ledger minus engine", f"{_money(ls.get('ledger_minus_engine', 0.0), signed=True)} "
                                f"({ls.get('ledger_minus_engine_bps_of_capital', 0.0):+.2f} bp of capital)"),
        ("  of which: P&L of the cash whole shares left undeployed", _money(ls.get("part_rounding_pnl", 0.0), signed=True)),
        ("  of which: fees and borrow on slightly different notionals", _money(ls.get("part_fees_borrow", 0.0), signed=True)),
        ("  of which: cash dividends vs adjusted-close bookkeeping", _money(ls.get("part_dividend_method", 0.0), signed=True)),
        ("  unexplained (should be ~0)", f"{ls.get('unexplained', 0.0):.2e}"),
        ("Cash left undeployed by whole-share rounding (sum over legs)", _money(ls.get("undeployed_cash_total", 0.0))),
    ]
    if round(ls.get("part_open_price", 0.0), 2):          # only a window with a D48 forced exit has this line
        recon_rows.insert(-2, ("  of which: forced exits at the first minute bar (ledger, bot) vs the daily file's open (engine)",
                               _money(ls["part_open_price"], signed=True)))
    notes = [
        f"Strategy {label_text(label)}.",
        f"Made by: python -m src.bot.run_bot --mode replay --start {_date_str(first)} --end {_date_str(last)} --label {label} "
        + ("(2025-26 holdout window, RUN_HOLDOUT=1: the same frozen v1 rules, nothing tuned on it; the official v1 holdout "
           "numbers are in results/checkpoint_holdout.md); " if is_holdout_window(last) else "(development sample only); ")
        + "how to read it: docs/DEMO.md.",
        "Net P&L is after commission, half-spread, market impact, borrow and dividends - the same CostModel the backtest uses.",
        "The bot holds ONE net position per symbol. When two sleeves trade the same name at the same moment their orders become one, so "
        "its fees and borrow differ from the backtest ledger, which books every trade separately. Orders in opposite directions partly "
        "cancel, which costs less; orders in the same direction become one bigger order, which costs more (market impact grows faster than "
        "size). The difference is real money for a net-position bot but NOT part of the per-trade backtest: the 'Ledger -> bot' table "
        "shows, line by line, which way it went in this window.",
        "A trade that was already open before the window starts is bought at the window's first open (a bot started that day would do "
        "the same), so its first days differ from the backtest's, which entered earlier.",
        "Risk limits are not enforced in a replay (the backtest has none, and the point is to reproduce it). Peak gross exposure and the "
        "limit are drawn so you can see where paper mode would have said no.",
        "Engine -> ledger: the engine trades continuous dollars and marks with adjusted closes (dividends reinvested); the ledger trades "
        "whole shares and books cash dividends. The 'of which' lines add up to the gap exactly.",
        "A replay demonstrates the machinery (orders, fills, fees, positions, P&L); it is not evidence of an edge "
        "(see docs/THESIS.md and results/checkpoint_holdout.md for the statistics).",
    ]
    build_html(out_dir / FILE_NAMES["html"], f"Casino jets bot - replay report ({label})", kpi_cards, account, fills, monthly, bridge,
               trades, parity_rows, recon_rows, notes, base, art["limits"].max_gross_exposure_mult)

    summary = {"label": label, "window": [_date_str(first), _date_str(last)], "parity_ok": bool(report["ok"]), "kpis": kpi, "reconciliation": recon,
               "bridge": bridge.to_dict("records"), "carried_in": report["carried_in"],
               "fills_match": bool(report["fills_match"]), "n_replay_fills": int(report["n_replay_fills"]),
               "n_backtest_fills": int(report["n_backtest_fills"]),
               "netting_aware_pnl_gap": float(report["netting_aware_pnl_gap"])}
    (out_dir / FILE_NAMES["summary"]).write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    files = {name: str(out_dir / fname) for name, fname in FILE_NAMES.items()}
    return {"files": files, "kpis": kpi, "reconciliation": recon, "bridge": bridge, "monthly": monthly,
            "legs_in_window": in_window, "trades": trades}


def console_summary(report: dict, written: dict) -> str:
    """The end-of-run block the CLI prints (everything is also in replay_summary.json)."""
    k, r = written["kpis"], written["reconciliation"]
    ls = r["trades_closed_in_window"]
    lines = [
        "",
        "=" * 100,
        f"REPLAY RESULT [{report.get('label', 'v1')}]  {r['window'][0]} .. {r['window'][1]}   ({k['sessions']} sessions, {k['n_net_fills']} net fills)",
        "=" * 100,
        f"  Net P&L after all costs : {_money(k['net_pnl'], signed=True, decimals=2)}  "
        f"({_pct(k['return_on_start_capital'])} of the {_money(k['start_capital'])} start capital)",
        f"    trading P&L before costs {_money(k['trading_pnl_before_costs'], signed=True, decimals=2)}"
        f"  = realized {_money(k['realized_pnl'], signed=True, decimals=2)} + unrealized {_money(k['unrealized_pnl'], signed=True, decimals=2)}",
        f"    fees {_money(k['fees_total'], decimals=2)} = commission {_money(k['fees_commission'], decimals=2)} + "
        f"half-spread {_money(k['fees_spread'], decimals=2)} + impact {_money(k['fees_impact'], decimals=2)}",
        f"    borrow {_money(k['borrow_cost'], decimals=2)} | dividends {_money(k['dividends'], signed=True, decimals=2)}",
        f"  Max drawdown {_pct(k['max_drawdown'], 3)} ({_money(k['max_drawdown_dollars'])}) | peak gross exposure "
        f"{k['peak_gross_x_base']:.2f}x base notional (paper-mode limit {k['limit_gross_x_base']:g}x; "
        f"{k['days_over_gross_limit']} sessions above it)",
        f"  Sharpe of daily equity changes, annualized: {_num(k['sharpe_daily_annualized'])} (a demonstration, not evidence)",
        "",
        f"PARITY WITH THE BACKTEST  ->  {'PASS' if report['ok'] else 'FAIL'}",
        f"  fills match fill by fill: {report['fills_match']} | bot P&L vs netted backtest fills: gap "
        f"{_money(report['netting_aware_pnl_gap'], decimals=4)} | carried in at the start: {report['carried_in'] or 'nothing'}",
        f"RECONCILIATION  engine -> ledger ({ls.get('trades', 0)} trades closed in the window): engine "
        f"{_money(ls.get('engine_net_pnl', 0.0), signed=True, decimals=2)}, ledger {_money(ls.get('ledger_net_pnl', 0.0), signed=True, decimals=2)}, "
        f"gap {_money(ls.get('ledger_minus_engine', 0.0), signed=True, decimals=2)} "
        f"({ls.get('ledger_minus_engine_bps_of_capital', 0.0):+.2f} bp of capital)",
        f"    = whole-share rounding {_money(ls.get('part_rounding_pnl', 0.0), signed=True, decimals=2)} + "
        f"fees/borrow on different notionals {_money(ls.get('part_fees_borrow', 0.0), signed=True, decimals=2)} + "
        f"dividend bookkeeping {_money(ls.get('part_dividend_method', 0.0), signed=True, decimals=2)}"
        + (f" + forced exits at another open {_money(ls['part_open_price'], signed=True, decimals=2)}"
           if round(ls.get("part_open_price", 0.0), 2) else "") + "  "
        f"(unexplained {ls.get('unexplained', 0.0):.1e})",
        "",
        "FILES",
    ]
    lines.extend(f"  {name:<20} {path}" for name, path in written["files"].items())
    return "\n".join(lines)
