"""
webull_paper.py -- connects the v2 inventory bot's decisions to the owner's Webull PAPER account.

    python -m src.bot.webull_paper                  # DRY RUN (default): builds today's targets, prints the order list
    python -m src.bot.webull_paper --send           # same, then places the LIMIT orders in the PAPER account
    python -m src.bot.webull_paper --now "2026-10-05 11:00"      # what-if at a past/future ET time (dry run only)
    python -m src.bot.webull_paper --variant unhedged --gross-cap 100000 --base-usd 25000
    python -m src.bot.webull_paper --no-stops       # without the stop at 2 daily sigmas (default: with it)

WHAT IT DOES (in this order)
  1. Refuses unless .env has WEBULL_ACCOUNT_TYPE=paper (nothing is imported or connected before that check).
  2. If the Webull SDK is missing it prints the venv install lines and exits 0.
  3. Reads the signal events (contract C3: sandbox/mft/events/signal_events.parquet), keeps the variant asked for
     (hedged = all four stocks, unhedged = MGM + WYNN only) and only events already public at "now".
  4. Reads the CURRENT positions, cash and the touch (bid / ask) of MGM, WYNN, RRR, BYD from the paper account.
  5. Runs ONE decision step of the inventory core (src/bot/inventory.step, contract C1), which chains:
        decayed_signal -> desired_from_signal -> risk_overrides (stop at 2 sigma, kill switch) -> net_by_stock
        -> liquidity_limits -> allocate -> orders
     with the account's current positions as the state. This script adds no strategy logic of its own.
  6. Turns each order (usd) into whole shares and a marketable LIMIT at the touch: BUY at the ask, SELL at the bid.
  7. Prints the table. DRY RUN stops here. With --send it places the orders, waits a moment, then prints the
     positions, cash and P&L again.

RULES BUILT IN
  * Paper only (check 1). --send also needs: regular session open on the real NYSE calendar (src/lib/calendar.py:
    weekends, holidays and early closes) and inside the quiet window (10:00-15:30 ET, 12:30 end on a 13:00
    early-close day, not the open or the close; --ignore-hours overrides), the kill-switch module present, no open Webull orders in
    these four stocks (they would be double-counted), and no --now (only the real clock may send).
  * An order that would flip a position through zero only CLOSES the position this run; the other side opens on
    the next run (avoids the unknown short-sale rules of one big flipping order).
  * Whole shares only; an order under 1 share is skipped. A missing, crossed or very wide (> 50 bp) quote skips
    that stock and says so. A stock under the kill switch is closed at any bid (or ask): take-over news makes quotes wide.
  * --variant unhedged is long-only (MGM + WYNN), so neutral_tol is set to 1.0 for it (allocate() step 4 would
    otherwise scale a one-sided book to zero and sell what is held). Hedged keeps the C1 default 0.05.
  * A BUY limit is rounded UP to the cent and a SELL limit DOWN, so the limit always stays marketable.
  * The chosen account's full id is scrubbed from every line; if its own type/class says LIVE or REAL it is refused.
  * Stop at 2 daily sigmas: the backtest's own rule and function, see src/live/stops.py. Its start prices are kept in
    <account>.stops.json next to the reports; only --send writes that file, a dry run just reads it. If shares are held and the file
    is lost, or a daily volatility is missing, this run only reduces positions: nothing is added to any stock, because buying the
    other three alone would leave the book one-sided.
  * hour volume: the trailing 5-session volume of the current clock hour (past sessions only) is used both for the
    liquidity limits and for the per-order participation cap (the volume of the hour being worked is not known yet).
  * Keys are never printed (webull_sanity.scrub), only the last 4 characters of the account id.

WEBULL CALLS USED (names verified in webull_sanity.py and in Webull's own SDK sample, read 2026-10-03):
    https://github.com/webull-inc/webull-openapi-python-sdk (samples/trade/trade_client_v3.py)
    account_v2.get_account_list / get_account_balance / get_account_position;
    market_data.get_snapshot(symbols, "US_STOCK");  order_v3.get_order_open / place_order.
    Position field names (symbol, quantity, last_price, market_value, unrealized_profit_loss):
    https://github.com/webull-inc/webull-openapi-skills (webull_skill/formatters.py)
  NOT CONFIRMED in the docs: the sign of `quantity` for a short position (assumed negative; a negative
  market_value with a positive quantity is also read as short) and that SELL with no shares opens a short on the paper
  account (the owner's webull_sanity --test-short is the check for that).

Exit codes: 0 = done (dry run, or SDK / keys missing), 1 = a step failed (or some order was rejected, or a stock under the
kill switch is still held after --send), 2 = refused by a safety rule.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import importlib
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

import src  # noqa: F401  (puts this process under the memory guard, see src/_memguard.py)
from src import webull_sanity as ws          # connection / formatting helpers (read-only reuse)
from src.config import ROOT, RESULTS
from src.live import stops

# ----------------------------------------------------------------------------------------------- settings
STOCKS = ["MGM", "WYNN", "RRR", "BYD"]
BASKET = ["MGM", "WYNN"]                                   # the unhedged variant trades only these
EVENTS_PATH = ROOT / "sandbox" / "mft" / "events" / "signal_events.parquet"      # contract C3
OUT_DIR = ROOT / "sandbox" / "mft" / "webull_paper"                              # run logs (git-ignored)
NY = "America/New_York"
SOURCES = ("A", "B_live", "C20", "weekly")                 # contract C3 source names
SOURCE_ALIAS = {"weekly_live": "weekly"}                   # the first events build used these names
NEEDED_COLUMNS = ["source", "event_id", "info_ts", "stock", "direction", "strength"]

QUIET_START, QUIET_END = dt.time(10, 0), dt.time(15, 30)   # --send window: not the open, not the close
QUIET_END_BEFORE_CLOSE_MIN = 30                           # on an early-close day the window ends this long before the close
MAX_SPREAD_BPS = 50.0                                      # a wider (or crossed) quote is treated as stale
PAUSE_S = ws.PAUSE_S                                       # pause between account calls (rate limit)
AFTER_SEND_WAIT_S = 3.0                                    # let the paper account settle before re-reading it

VENV_LINES = [
    "    python -m venv .venv",
    "    .venv\\Scripts\\python -m pip install webull-openapi-python-sdk",
    "    .venv\\Scripts\\python -m src.bot.webull_paper",
]


# ----------------------------------------------------------------------------------------------- inputs
def load_events(path, variant, now_ts):
    """C3 table -> the rows for `variant` that are public at now_ts (info_ts < now_ts), one row per (source, event, stock)."""
    df = pd.read_parquet(path)
    missing = [c for c in NEEDED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("events file %s lacks column(s): %s" % (path, ", ".join(missing)))
    df = df.copy()
    df["source"] = df["source"].replace(SOURCE_ALIAS)
    df = df[df["source"].isin(SOURCES)]                    # drops sources the inventory has no decay for
    df["info_ts"] = pd.to_datetime(df["info_ts"], utc=True)
    if "variant" in df.columns:                            # rows labelled with the wanted variant win a tie
        df = pd.concat([df[df["variant"] == variant], df[df["variant"] != variant]])
    df = df.drop_duplicates(["source", "event_id", "stock"], keep="first")
    df = df[df["stock"].isin(BASKET if variant == "unhedged" else STOCKS)]
    df = df[df["info_ts"] < now_ts]
    return df.sort_values(["info_ts", "source", "stock"]).reset_index(drop=True)


def _try_import(name, problems):
    """Import a module that another job writes; on any failure record why and return None."""
    try:
        return importlib.import_module(name)
    except Exception as err:                               # missing file, syntax error in a half-written module, ...
        problems.append("%s: %s: %s" % (name, type(err).__name__, err))
        return None


def load_deps():
    """Import contract C1 (inventory), C4 (data), C5 (kill switch) and the backtest's dividends lazily. Returns (deps, problems).
    deps.inventory / hour_volume / kill_active are None when that module is not usable yet."""
    problems = []
    inv = _try_import("src.bot.inventory", problems)
    data = _try_import("src.mft.data", problems)
    kill = _try_import("src.mft.kill_switch", problems)
    backtest = _try_import("src.mft.backtest", problems)
    return SimpleNamespace(inventory=inv,
                           hour_volume=getattr(data, "hour_usd_volume_5d", None),
                           daily_vol=getattr(data, "sigma_daily_20", None),
                           dividends=getattr(backtest, "_dividends", None),
                           kill_active=getattr(kill, "active", None),
                           kill_list_date=getattr(kill, "ACCESSED", None)), problems


# ----------------------------------------------------------------------------------------------- Webull reading
def pause():
    time.sleep(PAUSE_S)


def position_usd(pos, fallback_price=None):
    """One Webull position row -> (signed shares, signed usd, last price). Short = negative (see module docstring)."""
    qty = ws.to_float(pos.get("quantity")) or 0.0
    price = ws.to_float(pos.get("last_price")) or fallback_price or 0.0
    market_value = ws.to_float(pos.get("market_value"))
    negative = qty < 0 or (market_value is not None and market_value < 0)
    shares = -abs(qty) if negative else abs(qty)
    return shares, shares * price, price


def read_positions(trade, account_id, touch):
    """-> ({stock: {'shares','usd','price'}} for the four stocks, [other position rows]). Missing stock = flat; a reply that
    cannot be read raises (ws.share_rows). A stock can come in several rows (lots, cash and margin): they add up."""
    rows, other = ws.share_rows(ws.get_json(trade.account_v2.get_account_position(account_id)))
    held = {s: {"shares": 0.0, "usd": 0.0, "price": None} for s in STOCKS}
    for row in rows:
        symbol = str(row["symbol"])
        if symbol not in held:
            other.append(row)
            continue
        mid = touch.get(symbol, {}).get("mid")
        shares, usd, price = position_usd(row, mid)
        h = held[symbol]
        held[symbol] = {"shares": h["shares"] + shares, "usd": h["usd"] + usd, "price": price}
    return held, other


def read_balance(trade, account_id):
    """-> dict with net_liq, cash, market_value, unrealized, buying_power (None when Webull does not say)."""
    bal = ws.get_json(trade.account_v2.get_account_balance(account_id))
    buying = None
    for ccy in bal.get("account_currency_assets") or []:
        buying = ws.to_float(ccy.get("buying_power"))
        break
    return {"net_liq": ws.to_float(bal.get("total_net_liquidation_value")), "cash": ws.to_float(bal.get("total_cash_balance")),
            "market_value": ws.to_float(bal.get("total_market_value")),
            "unrealized": ws.to_float(bal.get("total_unrealized_profit_loss")), "buying_power": buying}


def read_touch(data, symbols):
    """Snapshot -> {symbol: {'bid','ask','mid','last','problem'}}. 'problem' is '' when the quote is usable."""
    snaps = {}
    for snap in ws.as_list(ws.get_json(data.market_data.get_snapshot(list(symbols), "US_STOCK"))):
        if isinstance(snap, dict):
            snaps[str(snap.get("symbol"))] = snap
    out = {}
    for s in symbols:
        snap = snaps.get(s, {})
        bid, ask, last = ws.to_float(snap.get("bid")), ws.to_float(snap.get("ask")), ws.to_float(snap.get("price"))
        half = ws.half_spread_bps(bid, ask)                 # None if one-sided or crossed
        problem = ""
        if half is None:
            problem = "no valid two-sided quote"
        elif 2 * half > MAX_SPREAD_BPS:
            problem = "spread %.0f bp is wider than %.0f bp (stale or illiquid quote)" % (2 * half, MAX_SPREAD_BPS)
        out[s] = {"bid": bid, "ask": ask, "last": last, "problem": problem,
                  "mid": (bid + ask) / 2 if half is not None else last}
    return out


def read_open_orders(trade, account_id):
    """Open Webull orders in our four stocks (a list of dicts). A reply that cannot be read raises (ws.order_rows)."""
    return [r for r in ws.order_rows(ws.get_json(trade.order_v3.get_order_open(account_id))) if str(r["symbol"]) in STOCKS]


# ----------------------------------------------------------------------------------------------- the plan (contract C1)
def check_stops(events, held, touch, now_ts, deps, params, path, account, save):
    """The backtest's stop at 2 daily sigmas for this run, see src/live/stops.py. path = the file with its start prices, written if
    `save`. Returns (stop_hit for the inventory step, why nothing may be added in this run or '', lines for the report)."""
    marks = {s: q["last"] if q["problem"] else q["mid"] for s, q in touch.items()}
    marks = {s: p for s, p in marks.items() if p and p > 0}
    sources = (getattr(deps, "daily_vol", None), getattr(deps, "dividends", None))
    lines = []
    state, lost = stops.load(path, account, now_ts, events, flat=not any(abs(h["shares"]) >= 1 for h in held.values()))
    if lost:
        lines.append("WARNING: the start prices of the 2-sigma stop are lost: %s." % lost)
    hit, blind = stops.check(state, events, now_ts, marks, *sources, params)
    if save and state:
        try:
            stops.write(path, account, now_ts, state)
        except OSError as err:
            blind = {**blind, "the four stocks": "the start prices of the stops cannot be saved (%s)" % err}
    lines += ["STOP HIT: %s moved too far against the signal %s (start price %.2f). %s holds none of it until its next signal."
              % (stock, source, state[source, stock]["ref"], source) for (source, stock), on in sorted(hit.items()) if on]
    lines += ["WARNING: %s: %s." % item for item in blind.items()]
    return hit, "a stop cannot be checked (%s)" % ", ".join(blind) if blind else "", lines


def plan(events, current, now_ts, deps, params, stop_hit=None):
    """One inventory.step() for `now_ts` (tz-aware, New York). current = {stock: signed usd held}, stop_hit = see check_stops.
    Returns the stages the printout needs."""
    kill = {s: bool(deps.kill_active(s, now_ts)) if deps.kill_active else False for s in STOCKS}
    volume = {}
    for s in STOCKS:
        v = deps.hour_volume(s, now_ts)
        if v is None or not math.isfinite(float(v)) or float(v) <= 0:
            # a zero limit would make the bot SELL the whole position, so unknown volume stops the run instead
            raise ValueError("no usable hour volume for %s at %s (got %r): cannot size orders" % (s, now_ts, v))
        volume[s] = float(v)
    inputs = {"events": events, "now_ts": now_ts, "hour_usd_volume_5d": volume, "hour_usd_volume_now": volume,
              "stop_hit": stop_hit or {}, "kill_active": kill}
    _, order_list, log = deps.inventory.step({"current": dict(current)}, inputs, params)
    return {"signal": log["sig"], "desired": log["desired_after_risk"], "kill": kill, "net": log["net"],
            "volume": volume, "limits": log["limits"], "target": log["targets"], "orders": order_list}


# ----------------------------------------------------------------------------------------------- orders -> Webull
price_str = ws.price_str                                   # both are shared with the live loop (src/live/broker.py)
account_says_real = ws.account_says_real


def build_params(defaults, gross_cap=None, base_usd=None, variant="hedged"):
    """Inventory parameters for this run: the C1 defaults plus the command-line overrides.
    The unhedged variant is long-only (MGM + WYNN), so the long/short balance rule of allocate() step (4) must be
    off (neutral_tol >= 1); with the default 0.05 it would scale the long side to zero and sell what is held."""
    params = copy.deepcopy(defaults)
    if gross_cap is not None:
        params["gross_cap_usd"] = gross_cap
    if base_usd is not None:
        params["base_usd"] = base_usd
    if variant == "unhedged":
        params["neutral_tol"] = 1.0
    return params


def build_webull_orders(plan_orders, held, touch, current, stamp, kill=None, no_adds=""):
    """C1 orders [{'stock','usd'}] -> (rows for the printout, Webull order dicts).
    Each row: stock, side, shares, limit, usd, note ('' = will be sent). BUY at the ask, SELL at the bid.
    A reducing order is capped at the shares held; one that would flip the position only closes it this run.
    kill = {stock: kill switch on}: such a stock is closed at any price on our side of the quote.
    no_adds = why only orders that reduce a position may go out ('' = all may)."""
    rows, wb_orders = [], []
    for o in plan_orders:
        stock, usd = o["stock"], float(o["usd"])
        if usd == 0:
            continue
        q = touch.get(stock, {})
        side = "BUY" if usd > 0 else "SELL"
        px = q.get("ask") if side == "BUY" else q.get("bid")
        row = {"stock": stock, "side": side, "shares": 0, "limit": px, "usd": usd, "note": ""}
        rows.append(row)
        if not px or px <= 0 or (q.get("problem") and not (kill or {}).get(stock)):
            row["note"] = "skipped: " + (q.get("problem") or "no price")
            continue
        h = held[stock]["shares"]
        cur = current.get(stock, 0.0)
        reducing = h != 0 and (usd > 0) == (h < 0)
        if no_adds and not reducing:
            row["note"] = "skipped: " + no_adds
            continue
        if reducing and abs(usd) >= abs(cur) - 1.0:        # the order closes the position (or goes past zero)
            shares = int(abs(h))
            row["note"] = "closes the position" + ("; the other side opens on the next run" if abs(usd) > abs(cur) + px else "")
        else:
            shares = int(abs(usd) // px)
            if reducing:
                shares = min(shares, int(abs(h)))
        if shares < 1:
            row["note"] = "skipped: under 1 share (%s)" % ws.usd(abs(usd))
            continue
        row["shares"] = shares
        wb_orders.append({"combo_type": "NORMAL", "client_order_id": "v2%s%s%s" % (stamp, stock, side[0]),
                          "symbol": stock, "instrument_type": "EQUITY", "market": "US", "order_type": "LIMIT",
                          "limit_price": price_str(px, side), "quantity": str(shares), "support_trading_session": "CORE",
                          "side": side, "time_in_force": "DAY", "entrust_type": "QTY"})
    return rows, wb_orders


# ----------------------------------------------------------------------------------------------- rules and printing
def session_check(now_ny):
    """(inside the --send window, text). Uses the real NYSE calendar (src/lib/calendar.py): weekends and exchange
    holidays are closed, an early-close session (13:00) ends the window 30 minutes before its close (12:30), and a
    normal day is 10:00-15:30 New York time. If the calendar cannot be read the answer is NO (a send gate fails shut)."""
    stamp = now_ny.strftime("%a %H:%M")
    day = pd.Timestamp(now_ny.year, now_ny.month, now_ny.day)
    try:
        from src.lib import calendar as xcal               # lazy: only the send gate needs the exchange calendar
        if not xcal.is_trading_day(day):
            why = "weekend" if now_ny.weekday() >= 5 else "exchange holiday"
            return False, "%s, market closed (%s New York)" % (why, stamp)
        close_ts = xcal.session_open_close(day)[1]
    except Exception as err:                               # fail shut: never send when the calendar is unknown
        return False, "exchange calendar unavailable (%s), treated as closed (%s New York)" % (type(err).__name__, stamp)
    early = close_ts.time() < dt.time(16, 0)
    end = (close_ts - pd.Timedelta(minutes=QUIET_END_BEFORE_CLOSE_MIN)).time() if early else QUIET_END
    kind = "early-close session (closes %s)" % close_ts.strftime("%H:%M") if early else "full session"
    t = now_ny.time()
    if QUIET_START <= t < end:
        return True, "inside the quiet window %s-%s, %s (%s New York)" % (QUIET_START.strftime("%H:%M"), end.strftime("%H:%M"), kind, stamp)
    return False, "outside the quiet window %s-%s, %s (%s New York)" % (QUIET_START.strftime("%H:%M"), end.strftime("%H:%M"), kind, stamp)


def fmt(x):
    return "n/a" if x is None else "%.2f" % x


def show_account(report, trade, account_id, touch, title):
    """Print positions, cash and P&L. Returns (held, balance)."""
    pause()
    balance = read_balance(trade, account_id)
    pause()
    held, other = read_positions(trade, account_id, touch)
    report.add("## %s" % title)
    report.table(["item", "value (USD)"],
                 [["net liquidation", fmt(balance["net_liq"])], ["cash", fmt(balance["cash"])],
                  ["market value", fmt(balance["market_value"])], ["unrealized P&L", fmt(balance["unrealized"])],
                  ["buying power", fmt(balance["buying_power"])]])
    report.table(["stock", "shares", "last", "position $"],
                 [[s, "%.0f" % held[s]["shares"], fmt(held[s]["price"]), "%.0f" % held[s]["usd"]] for s in STOCKS])
    if other:
        report.add("Other positions in the account (ignored by the bot): %s" % ", ".join(str(p.get("symbol")) for p in other))
        report.add()
    return held, balance


def show_plan(report, p, current, rows, params):
    """The signal / allocation / order tables."""
    sig_rows = [[src_, stock, "%.4f" % v] for (src_, stock), v in sorted(p["signal"].items())]
    report.add("## Decayed signals (strength x direction x 0.5^(age / tau))")
    report.table(["source", "stock", "value"], sig_rows or [["(none)", "", ""]])
    report.add("## Allocation (contract C1)")
    report.table(["stock", "current $", "signal net $", "hour vol $ (5d)", "limit $", "kill switch", "target $"],
                 [[s, "%.0f" % current[s], "%.0f" % p["net"][s], "%.0f" % p["volume"][s], "%.0f" % p["limits"].get(s, 0.0),
                   "ACTIVE" if p["kill"][s] else "off", "%.0f" % p["target"].get(s, 0.0)] for s in STOCKS])
    report.add("gross cap $%.0f | part_cap %.0f%% of the hour volume | sum |target| = $%.0f" %
               (params["gross_cap_usd"], 100 * params["part_cap"], sum(abs(p["target"].get(s, 0.0)) for s in STOCKS)))
    report.add()
    report.add("## Orders (LIMIT, DAY; BUY at the ask, SELL at the bid)")
    report.table(["stock", "side", "shares", "limit", "order $", "note"],
                 [[r["stock"], r["side"], r["shares"], price_str(r["limit"], r["side"]) if r["limit"] else "n/a", "%.0f" % r["usd"],
                   r["note"] or "send"] for r in rows] or [["(no orders)", "", "", "", "", ""]])


# ----------------------------------------------------------------------------------------------- main
def main(argv=None, env_path=None, sdk_loader=None, deps_loader=None, events_path=None, results_dir=None,
         out_dir=None, now=None) -> int:
    parser = argparse.ArgumentParser(description="v2 inventory bot -> Webull PAPER account (dry run unless --send).")
    parser.add_argument("--send", action="store_true", help="place the LIMIT orders in the paper account (default: dry run)")
    parser.add_argument("--variant", choices=["hedged", "unhedged"], default="hedged")
    parser.add_argument("--now", help='what-if time, New York, e.g. "2026-10-05 11:00" (dry run only)')
    parser.add_argument("--gross-cap", type=float, help="override gross_cap_usd (e.g. to fit a small paper account)")
    parser.add_argument("--base-usd", type=float, help="override base_usd")
    parser.add_argument("--ignore-hours", action="store_true", help="let --send run outside the 10:00-15:30 ET weekday window")
    parser.add_argument("--no-stops", action="store_true", help="turn off the stop at 2 daily sigmas (default: ON, as in the backtest)")
    args = parser.parse_args(argv)

    env_path = Path(env_path) if env_path else ROOT / ".env"
    results_dir = Path(results_dir) if results_dir else RESULTS
    out_dir = Path(out_dir) if out_dir else OUT_DIR
    events_path = Path(events_path) if events_path else EVENTS_PATH
    env = ws.read_env_file(env_path)
    secrets = [env.get("WEBULL_APP_KEY"), env.get("WEBULL_APP_SECRET"), env.get("WEBULL_ID")]
    report = ws.Report(secrets)

    # 1. paper-only rule, before anything is imported or connected
    if env.get("WEBULL_ACCOUNT_TYPE", "").lower() != "paper":
        report.add("REFUSED: .env must contain WEBULL_ACCOUNT_TYPE=paper (the owner's declaration that these keys belong to "
                   "the PAPER account). Nothing was imported, connected or sent.")
        return 2
    if args.send and args.now:
        report.add("REFUSED: --send cannot be combined with --now (only the real clock may place orders).")
        return 2

    # 2. SDK and keys
    sdk, why_not = (sdk_loader or ws.load_sdk)()
    missing = [n for n in ("WEBULL_APP_KEY", "WEBULL_APP_SECRET") if not env.get(n)]
    if sdk is None:
        report.add("WEBULL SDK NOT AVAILABLE -- nothing was called.  (import said: %s)" % why_not)
        report.add()
        report.add("Install Webull's official OpenAPI SDK in a venv (it pins older protobuf / grpcio versions), then re-run:")
        for line in VENV_LINES:
            report.add(line)
    if missing:
        report.add(ws.missing_keys_text(missing, env_path, env))
    if sdk is None or missing:
        return 0

    # 3. the bot's own modules (contracts C1, C4, C5) and the events
    deps, problems = (deps_loader or load_deps)()
    if deps.inventory is None or deps.hour_volume is None:
        report.add("CANNOT PLAN: a module of the bot is not usable yet -- nothing was connected.")
        for line in problems:
            report.add("  " + line)
        return 1
    if args.send and deps.kill_active is None:
        report.add("REFUSED: --send needs src/mft/kill_switch.py (contract C5) so event risk is controlled; it is not usable yet.")
        for line in problems:
            report.add("  " + line)
        return 2
    if args.now:                                           # what-if time is New York wall-clock time
        now_ny = pd.Timestamp(args.now).tz_localize(NY)
    elif now is not None:                                  # tests pass a tz-aware time
        now_ny = pd.Timestamp(now)
    else:
        now_ny = pd.Timestamp.now(tz="UTC")
    now_ny = now_ny.tz_convert(NY)
    in_window, window_text = session_check(now_ny)
    if args.send and not in_window and not args.ignore_hours:
        report.add("REFUSED: %s. Orders go out only inside the quiet window (use --ignore-hours to override). Nothing was sent." % window_text)
        return 2
    try:
        events = load_events(events_path, args.variant, now_ny)
    except Exception as err:
        report.add("CANNOT READ THE EVENTS (%s): %s" % (events_path, err))
        return 1
    params = build_params(deps.inventory.DEFAULTS, args.gross_cap, args.base_usd, args.variant)

    # 4. connect and read the account
    region = (env.get("WEBULL_REGION") or "us").lower()
    sandbox = env.get("WEBULL_ENV", "prod").lower() in ("sandbox", "uat", "test")
    report.add("# Webull PAPER bot -- %s" % ("SEND" if args.send else "DRY RUN"))
    report.add("Time %s New York | %s | variant %s | %d event rows public, latest %s | SDK %s" %
               (now_ny.strftime("%Y-%m-%d %H:%M"), window_text, args.variant, len(events),
                events["info_ts"].max().strftime("%Y-%m-%d") if len(events) else "n/a", sdk.version))
    report.add("Stop at 2 daily sigmas %s; kill switch %s." % ("OFF (--no-stops)" if args.no_stops else "ON",
                                                               "ON" if deps.kill_active else "NOT AVAILABLE (dry run only)"))
    if getattr(deps, "kill_list_date", None):
        report.add("The take-over list of the kill switch was last reviewed on %s. A newer bid must be added by hand, see "
                   "src/mft/kill_switch.py." % deps.kill_list_date)
    report.add("Connecting. If your Webull app asks you to approve this login (2FA), approve it now.")
    try:
        trade, data = ws.connect(sdk, env["WEBULL_APP_KEY"], env["WEBULL_APP_SECRET"], region, sandbox, results_dir / "webull_token")
        accounts = ws.as_list(ws.get_json(trade.account_v2.get_account_list()))
        account_id, why = ws.pick_account(accounts, env.get("WEBULL_ACCOUNT_ID"))
        if account_id is None:
            report.add("No account chosen: " + why)
            return 1
        report.secrets.append(account_id)                  # the full id can never be printed, even inside an error text
        row = next((a for a in accounts if isinstance(a, dict) and str(a.get("account_id")) == account_id), {})
        report.add("Account %s (type %s, class %s)." % (ws.mask(account_id), row.get("account_type", "n/a"), row.get("account_class", "n/a")))
        if account_says_real(row):
            report.add("REFUSED: this account's own type/class says it is a LIVE / REAL account, not paper. Nothing was sent.")
            return 2
        touch = read_touch(data, STOCKS)
        held, balance = show_account(report, trade, account_id, touch, "Before")
        pause()
        open_orders = read_open_orders(trade, account_id)
    except Exception as err:
        report.add("WEBULL CALL FAILED: %s" % err)
        hint = ws.explain_error(sdk, err)
        if hint:
            report.add(hint)
        return 1

    # 5. plan -> orders
    current = {s: held[s]["usd"] for s in STOCKS}
    try:
        stop_hit, no_adds, lines = {}, "", []
        if not args.no_stops:
            account = "webull:paper:" + hashlib.sha256(account_id.encode("utf-8")).hexdigest()[:8]
            stop_hit, no_adds, lines = check_stops(events, held, touch, now_ny, deps, params, stops.path_for(out_dir, account), account,
                                                   save=args.send)
        p = plan(events, current, now_ny, deps, params, stop_hit)
    except Exception as err:
        report.add("PLANNING FAILED: %s: %s" % (type(err).__name__, err))
        return 1
    stamp = now_ny.strftime("%Y%m%d%H%M")
    rows, wb_orders = build_webull_orders(p["orders"], held, touch, current, stamp, p["kill"], no_adds)
    show_plan(report, p, current, rows, params)
    for line in lines:
        report.add(line)
    room = max(balance["buying_power"] or 0.0, balance["net_liq"] or 0.0)
    if room > 0 and sum(abs(p["target"].get(s, 0.0)) for s in STOCKS) > room:
        report.add("WARNING: the target gross is larger than the account's buying power / equity ($%.0f); use --gross-cap to fit it." % room)
    if open_orders:
        report.add("WARNING: %d open Webull order(s) in these stocks: %s" %
                   (len(open_orders), ", ".join("%s %s" % (o.get("symbol"), o.get("side")) for o in open_orders)))

    # 6. dry run stops here
    stem = "webull_paper_%s_%s" % (now_ny.strftime("%Y%m%d_%H%M"), "send" if args.send else "dry")
    if not args.send:
        report.add()
        report.add("DRY RUN -- nothing was sent. Add --send to place the %d order(s) above in the PAPER account." % len(wb_orders))
        report.save(out_dir / (stem + ".md"))
        return 0
    if open_orders:
        report.add("REFUSED: cancel the open orders above (or wait for them to fill) first; nothing was sent.")
        report.save(out_dir / (stem + ".md"))
        return 2

    # 7. send, then show the account again
    failures = 0
    report.add("## Sending %d order(s) to the PAPER account" % len(wb_orders))
    for order in wb_orders:
        try:
            placed = ws.get_json(trade.order_v3.place_order(account_id, [order]))
            order_id = placed.get("order_id") if isinstance(placed, dict) else None
            report.add("PLACED %s %s %s @ %s  client_order_id %s  order_id %s" %
                       (order["side"], order["quantity"], order["symbol"], order["limit_price"], order["client_order_id"], order_id or "(not in reply)"))
        except Exception as err:                           # one rejected order must not stop the others
            failures += 1
            what = "REJECTED" if ws.refused(err) else "NO CLEAR ANSWER, so this order MAY be open:"
            report.add("%s %s %s %s @ %s: %s" % (what, order["side"], order["quantity"], order["symbol"], order["limit_price"], err))
        pause()
    time.sleep(AFTER_SEND_WAIT_S)
    try:
        held, _ = show_account(report, trade, account_id, touch, "After (orders may still be working: DAY limit orders)")
        pause()
        still_open = read_open_orders(trade, account_id)
        report.add("Open orders now: %d" % len(still_open))
        left = ["%s %.0f" % (s, held[s]["shares"]) for s in STOCKS if p["kill"][s] and held[s]["shares"]]
        if left:
            report.add("WARNING: the kill switch is ON but shares are still held: %s. Cancel open orders and run this again." % ", ".join(left))
            failures += 1
    except Exception as err:
        report.add("Could not re-read the account: %s" % err)
        failures += 1
    report.save(out_dir / (stem + ".md"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
