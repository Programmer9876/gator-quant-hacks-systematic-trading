"""
dashboard.py -- live / paper dashboard: one self-refreshing HTML page built from the live loop's log files.

    python -m src.live.dashboard                  # build results/live/dashboard.html once
    python -m src.live.dashboard --watch 30       # rebuild every 30 s (leave it running next to the live loop)
    python -m src.live.dashboard --demo           # build results/live/dashboard_demo.html from made-up data

Open the .html file in a browser: it reloads itself every 60 s (a <meta refresh>), so run --watch to keep the file fresh.
Plain HTML + inline CSS, no JavaScript, nothing loaded from the internet. An empty (or missing) results/live folder gives a
page that says 'no live data yet'. This script only READS; the only file it writes is the .html.

WHAT IS ON THE PAGE
  * last decision time (ET + minutes ago) and a warning if the loop went quiet during market hours
  * KPI tiles: equity, cash, gross / net exposure (gross against its cap), P&L after fees, realised P&L today
  * positions per stock against its liquidity limit (a bar: |position $| / limit $; over 100% turns red)
  * kill-switch and stop states per stock
  * today's orders (with status) and today's fills with slippage against the decision-time reference price
  * the bot's CSV ledger (results/bot/paper_ledger_*.csv), when it has rows

INPUT: results/live/*.jsonl  (one JSON object per line, files read in name order, bad lines skipped and counted)
  ASSUMED LINE FORMAT -- the live loop (src/live, contract K1) writes these files, so check this against it when integrating.
  Every line needs a type ("type", or "kind" / "event") and a time "ts" (ISO text, or epoch seconds; text without a zone = UTC).
  Field names follow contract K1 on purpose. Unknown types and extra fields are ignored, so the writer can add things freely.

    {"type":"decision", "ts":..., "orders":[{"stock":"MGM","usd":5000}],     # one inventory.step() call (contract K2)
     "limits":{"MGM":120000,...},        # liquidity limit in $ per stock         (inventory log["limits"])
     "targets":{"MGM":30000,...},        # target $ per stock                     (inventory log["targets"])
     "kill_active":{"MGM":false,...},    # kill switch per stock
     "stop_hit":{"A|MGM":true,...},      # stops hit, key "source|stock" (or {"A":{"MGM":true}}, or a list of "A|MGM");
                                         # null = nobody evaluates stops (the loop with --no-stops): shown as 'not reported'
     "alerts":[["crit","text"],...],     # optional: what the loop itself wants the owner to see (crit / warn / info)
     "gross_cap_usd":800000}             # optional; fields may also sit inside a nested "log" or "params" object
    {"type":"skipped", "ts":..., "slot":..}      # a run time the loop missed
    {"type":"quotes", "ts":..., "quotes":{"MGM":{"bid":..,"ask":..,"bid_size":..,"ask_size":..,"last":..}, ...}}   # K1 quotes()
    {"type":"order", "ts":..., "order_id":..., "stock":..., "side":"BUY", "shares":100, "limit":42.1, "tag":..., "ref_price":..}
    {"type":"fill",  "ts":..., "order_id":..., "stock":..., "side":"BUY", "shares":100, "price":42.09, "fee":0.5}   # K1 fills_since()
    {"type":"cancel","ts":..., "order_id":...}
    {"type":"account","ts":..., "cash":..., "positions":{"MGM":120,...}}    # K1 cash() and positions(); optional "equity"
  ref_price (the mid when the order was decided) can sit on the order or the fill; if missing, the last quote at or before
  the order time is used. Slippage is positive when we paid worse than the reference (BUY above it, SELL below it).
  Positions and cash come from the latest "account" line if there is one, else they are rebuilt from the fills.
  P&L is always rebuilt from the fills (average-cost method, fees subtracted) and the latest quote of each stock.

ONE ACCOUNT AT A TIME (src/live/loop.py writes one file per date for every broker and mode)
  The loop starts every run with a {"kind":"begin", "account_key":"<broker account>|<mode>", ...} line; all lines up to the
  next "begin" in the same file belong to that run. The page shows only the lines of the LATEST run's account_key (the
  "begin" with the newest time), so a fake smoke test, a dry run and the Webull paper account never mix in one equity,
  position or P&L number. Lines of other accounts (and lines before the first "begin" of a file, once any "begin" exists)
  are hidden and counted on the page. A log with no "begin" line at all (old files, --demo) is shown whole.
  A "halt" line after the latest "begin" (kill switch, daily loss limit, error streak, STOP file) raises an alert, and so does
  a "skipped" line (a decision the loop missed because the step before it took too long).
"""
import src  # noqa: F401  (always first: puts this process under the memory cap)

import argparse
import bisect
import html
import json
import math
import os
import tempfile
import time
from pathlib import Path

import pandas as pd

from src.config import RESULTS

NY = "America/New_York"
STOCKS = ("MGM", "WYNN", "RRR", "BYD")
LIVE_DIR = RESULTS / "live"
LEDGER_DIR = RESULTS / "bot"          # paper_ledger_*.csv directly in this folder (NOT results/bot/replay)
OUT_HTML = LIVE_DIR / "dashboard.html"
REFRESH_SECONDS = 60
STALE_MINUTES = 35                    # no decision for this long while the market is open = warning (the loop decides every 30)

# line type -> the names a writer may use for it
TYPE_NAMES = {
    "decision": ("decision", "step", "tick"),
    "quotes": ("quotes", "quote", "marks"),
    "order": ("order", "order_placed", "place_limit"),
    "fill": ("fill", "fills", "execution"),
    "cancel": ("cancel", "cancelled", "order_cancel"),
    "account": ("account", "snapshot", "positions"),
}
LEVEL_TEXT = {"crit": "ALERT", "warn": "WARNING", "info": "NOTE"}
TYPE_OF = {name: kind for kind, names in TYPE_NAMES.items() for name in names}


# ---------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------
def to_ts(value):
    """Any time-like value -> tz-aware UTC Timestamp, or None. Text without a zone = UTC; numbers = epoch s (or ms)."""
    if value is None or value == "":
        return None
    try:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return pd.Timestamp(value, unit="ms" if abs(value) > 1e11 else "s", tz="UTC")
        ts = pd.Timestamp(value)
        if pd.isna(ts):
            return None
        return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    except (ValueError, TypeError, OverflowError):
        return None


def num(value, default=None):
    """float(value), or default if it is missing / not a number / infinite."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def pick(rec, *names, default=None):
    """First of the given keys that is present (and not None) in the dict."""
    for name in names:
        if rec.get(name) is not None:
            return rec[name]
    return default


def dget(rec, name):
    """Look a field up in the line itself, then in its nested 'log', then in its nested 'params'."""
    for holder in (rec, rec.get("log"), rec.get("params")):
        if isinstance(holder, dict) and holder.get(name) is not None:
            return holder[name]
    return None


def norm_side(rec):
    """'BUY' or 'SELL' from the side field (a negative share count also means SELL); None if unknown."""
    side = str(rec.get("side", "")).strip().upper()
    if side in ("BUY", "B", "LONG"):
        return "BUY"
    if side in ("SELL", "S", "SHORT"):
        return "SELL"
    shares = num(rec.get("shares"))
    if shares is not None and shares != 0:
        return "BUY" if shares > 0 else "SELL"
    return None


def mark_from_quote(q):
    """Mark price of one quote: the mid when bid and ask are both sane, else the last trade, else None."""
    bid, ask, last = num(q.get("bid")), num(q.get("ask")), num(q.get("last"))
    if bid and ask and bid > 0 and ask >= bid:
        return (bid + ask) / 2.0
    return last if last and last > 0 else None


def et(ts):
    """A UTC Timestamp as New York time."""
    return ts.tz_convert(NY)


def market_open_now(now):
    """'Is the regular session on': an NYSE session day (holidays known, via src/lib/calendar.py) between 09:30 and the close
    (13:00 on early closes). If the calendar cannot be loaded: Mon-Fri 09:30-16:00 ET (holidays then unknown)."""
    t = et(now)
    minutes = t.hour * 60 + t.minute
    close = 16 * 60
    try:
        from src.lib import calendar as nyse                # lazy: pandas_market_calendars is slow to import
        day = pd.Timestamp(t.year, t.month, t.day)
        if not nyse.is_trading_day(day):
            return False
        close_ts = nyse.session_open_close(day)[1]
        close = close_ts.hour * 60 + close_ts.minute
        return 9 * 60 + 30 <= minutes < close
    except Exception:
        return t.weekday() < 5 and 9 * 60 + 30 <= minutes < close


# ---------------------------------------------------------------------------------------------
# Reading the files
# ---------------------------------------------------------------------------------------------
def load_records(live_dir):
    """
    Read every *.jsonl in live_dir. Returns (records, n_bad_lines, file_names). Each record is the parsed dict plus
    '_type' (one of TYPE_NAMES, or None) and '_ts' (UTC Timestamp or None); records are sorted by time (stable).
    """
    live_dir = Path(live_dir)
    files = sorted(live_dir.glob("*.jsonl")) if live_dir.is_dir() else []
    records, bad = [], 0
    for path in files:
        run_account = None                    # account_key of the latest "begin" line above, within this file
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    bad += 1
                    continue
                if not isinstance(rec, dict):
                    bad += 1
                    continue
                kind = str(pick(rec, "type", "kind", "event", default="")).strip().lower()
                if kind == "begin":
                    run_account = rec.get("account_key")
                rec["_type"] = TYPE_OF.get(kind)
                rec["_kind"] = kind
                rec["_account"] = run_account
                rec["_ts"] = to_ts(pick(rec, "ts", "time", "timestamp"))
                records.append(rec)
    floor = pd.Timestamp("1970-01-01", tz="UTC")
    records.sort(key=lambda r: r["_ts"] if r["_ts"] is not None else floor)
    return records, bad, [p.name for p in files]


def latest_account(records):
    """account_key of the newest "begin" line (by its time), or None if no line says which account it is."""
    key = None
    for rec in records:                       # load_records sorts by time, so the last "begin" is the newest
        if rec.get("_kind") == "begin" and rec.get("account_key"):
            key = rec["account_key"]
    return key


def only_account(records, key):
    """(records of the run(s) with account_key `key`, number of lines left out). key None = nothing is filtered."""
    if key is None:
        return records, 0
    kept = [r for r in records if r.get("_account") == key]
    return kept, len(records) - len(kept)


def read_ledger(ledger_dir):
    """
    The bot's CSV ledger (results/bot/paper_ledger_account.csv / _positions.csv / _fills.csv), if it has rows.
    Returns None when there is nothing, else {'account': dict of the last account row, 'positions': list of dicts,
    'n_fills': int}.
    """
    ledger_dir = Path(ledger_dir)

    def read(name):
        path = ledger_dir / name
        try:
            df = pd.read_csv(path)
        except (OSError, ValueError, pd.errors.EmptyDataError):
            return pd.DataFrame()
        return df

    account, positions, fills = (read("paper_ledger_account.csv"), read("paper_ledger_positions.csv"),
                                 read("paper_ledger_fills.csv"))
    if len(account) == 0 and len(positions) == 0 and len(fills) == 0:
        return None
    out = {"account": account.iloc[-1].to_dict() if len(account) else None, "positions": [], "n_fills": len(fills)}
    if len(positions):
        pos = positions
        if "shares" in pos.columns:
            pos = pos[pos["shares"].fillna(0) != 0]
        out["positions"] = pos.to_dict("records")
    return out


# ---------------------------------------------------------------------------------------------
# Turning the records into numbers
# ---------------------------------------------------------------------------------------------
def stops_hit(raw):
    """
    The stops that are hit, as a list of 'source/stock' labels. raw can be {'A|MGM': True}, {'A': {'MGM': True}},
    a list of 'A|MGM' strings or a list of {'source','stock','hit'} dicts. None (not reported) stays None.
    """
    if raw is None:
        return None

    def clean(text):
        text = str(text)
        for ch in "()[]'\"":
            text = text.replace(ch, "")
        for sep in ("|", ",", ":", " "):
            text = text.replace(sep, "/")
        return "/".join(p for p in text.split("/") if p)

    hits = []
    if isinstance(raw, dict):
        for key, val in raw.items():
            if isinstance(val, dict):
                hits += [f"{clean(key)}/{clean(k2)}" for k2, v2 in val.items() if v2]
            elif val:
                hits.append(clean(key))
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                if item.get("hit", True):
                    hits.append(f"{clean(item.get('source', ''))}/{clean(item.get('stock', ''))}".strip("/"))
            elif item:
                hits.append(clean(item))
    return hits


def apply_fill(book, stock, signed_shares, price):
    """
    Average-cost accounting for one fill (shorts allowed). book[stock] = {'shares', 'avg', 'realised'}.
    Returns the realised P&L (before fees) this fill created.
    """
    pos = book.setdefault(stock, {"shares": 0.0, "avg": 0.0, "realised": 0.0})
    held, avg = pos["shares"], pos["avg"]
    realised = 0.0
    if held == 0 or (held > 0) == (signed_shares > 0):          # opening or adding to a position
        total = held + signed_shares
        pos["avg"] = (avg * abs(held) + price * abs(signed_shares)) / abs(total)
        pos["shares"] = total
    else:                                                       # reducing, closing or flipping
        closed = min(abs(signed_shares), abs(held))
        realised = closed * (price - avg) * (1 if held > 0 else -1)
        total = held + signed_shares
        if total == 0:
            pos["avg"] = 0.0
        elif (total > 0) != (held > 0):                         # flipped: the rest opens at this price
            pos["avg"] = price
        pos["shares"] = total
    pos["realised"] += realised
    return realised


def scan_records(records):
    """One pass over the (time-sorted) records. Returns the raw pieces the view is built from."""
    s = {"decision": None, "account": None, "quotes": {}, "quote_hist": {}, "orders": {}, "fills": [],
         "cancelled": set(), "last_ts": None, "counts": {}}
    seen_fills = set()
    for rec in records:
        kind, ts = rec["_type"], rec["_ts"]
        s["counts"][kind] = s["counts"].get(kind, 0) + 1
        if ts is not None and (s["last_ts"] is None or ts > s["last_ts"]):
            s["last_ts"] = ts

        # quotes: a dict of quotes under 'quotes' (any line type), or one quote line {stock, bid, ask}
        quote_dict = rec.get("quotes") if isinstance(rec.get("quotes"), dict) else None
        if quote_dict is None and kind == "quotes" and rec.get("stock"):
            quote_dict = {rec["stock"]: rec}
        for stock, q in (quote_dict or {}).items():
            if not isinstance(q, dict):
                continue
            mark = mark_from_quote(q)
            q_ts = to_ts(q.get("ts")) or ts
            if mark is not None:
                s["quotes"][stock] = {"mark": mark, "bid": num(q.get("bid")), "ask": num(q.get("ask")), "ts": q_ts}
                if ts is not None:
                    times, marks = s["quote_hist"].setdefault(stock, ([], []))
                    times.append(ts.value)
                    marks.append(mark)

        if kind == "decision":
            s["decision"] = rec
        elif kind == "account":
            s["account"] = rec
        elif kind == "cancel":
            s["cancelled"].add(str(rec.get("order_id")))
        elif kind == "order":
            oid = str(rec.get("order_id"))
            old = s["orders"].get(oid) or dict.fromkeys(
                ("order_id", "ts", "stock", "side", "shares", "limit", "tag", "ref", "status"))
            new = {"order_id": oid, "ts": ts, "stock": rec.get("stock"), "side": norm_side(rec),
                   "shares": num(rec.get("shares")), "limit": num(pick(rec, "limit", "limit_price")),
                   "tag": rec.get("tag"), "ref": num(pick(rec, "ref_price", "ref", "mid", "arrival_mid")),
                   "status": rec.get("status")}
            old.update({k: v for k, v in new.items() if v is not None})    # a repeated line updates the order
            s["orders"][oid] = old
        elif kind == "fill":
            price, shares, side = num(rec.get("price")), num(rec.get("shares")), norm_side(rec)
            if price is None or not shares or side is None or not rec.get("stock"):
                continue
            key = rec.get("fill_id") or (str(rec.get("order_id")), ts, rec["stock"], side, abs(shares), price)
            if key in seen_fills:                    # the loop may log the same fill twice (overlapping fills_since)
                continue
            seen_fills.add(key)
            s["fills"].append({"ts": ts, "order_id": str(rec.get("order_id")), "stock": rec["stock"], "side": side,
                               "shares": abs(shares), "price": price, "fee": num(rec.get("fee"), 0.0),
                               "ref": num(pick(rec, "ref_price", "ref", "mid", "arrival_mid"))})
    return s


def reference_for(fill, order, quote_hist):
    """Reference price of a fill: its own ref, else the order's ref, else the last quote at/before the order time."""
    if fill["ref"]:
        return fill["ref"]
    if order and order.get("ref"):
        return order["ref"]
    when = (order or {}).get("ts") or fill["ts"]
    if when is None or fill["stock"] not in quote_hist:
        return None
    times, marks = quote_hist[fill["stock"]]
    i = bisect.bisect_right(times, when.value) - 1
    return marks[i] if i >= 0 else None


def order_status(order, filled, cancelled):
    """FILLED / PARTIAL / CANCELLED / OPEN (a status written by the loop wins)."""
    if order.get("status"):
        return str(order["status"]).upper()
    if order.get("shares") and filled >= order["shares"]:
        return "FILLED"
    if order["order_id"] in cancelled:
        return "CANCELLED"
    return "PARTIAL" if filled else "OPEN"


def default_kill_lookup(ts):
    """Kill flags per stock from the kill-switch module (contract K3), or None if it is missing or broken."""
    try:
        from src.mft.kill_switch import kill_flags
        return dict(kill_flags(ts))
    except Exception:                    # any problem there must not take the dashboard down
        return None


def default_gross_cap():
    """DEFAULTS['gross_cap_usd'] of the inventory module, or None if it is not there."""
    try:
        from src.bot.inventory import DEFAULTS
        return num(DEFAULTS.get("gross_cap_usd"))
    except Exception:
        return None


def build_view(records, now, day=None, kill_lookup=default_kill_lookup, ledger=None, n_bad=0, files=(),
               stale_minutes=STALE_MINUTES, gross_cap_default=None, account=None, hidden=0):
    """
    Everything the page shows, as plain numbers and strings (the HTML step only formats them).
    now: the time of the page; day: the New York date for 'today' (default: the date of now).
    """
    now = to_ts(now)
    day = day or et(now).date()
    s = scan_records(records)
    dec = s["decision"]
    alerts = []                                          # (level, text), level 'crit' or 'warn' or 'info'

    # ---- fills -> book (average cost), fees, realised P&L, today's numbers
    book, fees_total, fees_by_stock = {}, 0.0, {}
    realised_today, fees_today = 0.0, 0.0
    cash_flow = 0.0
    for f in s["fills"]:
        signed = f["shares"] if f["side"] == "BUY" else -f["shares"]
        realised = apply_fill(book, f["stock"], signed, f["price"])
        fees_total += f["fee"]
        fees_by_stock[f["stock"]] = fees_by_stock.get(f["stock"], 0.0) + f["fee"]
        cash_flow += -signed * f["price"] - f["fee"]
        if f["ts"] is not None and et(f["ts"]).date() == day:
            realised_today += realised
            fees_today += f["fee"]

    # ---- positions and cash: the latest account line, else the fills
    acct = s["account"]
    snap_pos = None
    if acct is not None and isinstance(acct.get("positions"), dict):
        snap_pos = {k: num(v.get("shares") if isinstance(v, dict) else v, 0.0) for k, v in acct["positions"].items()}
    shares_of = snap_pos if snap_pos is not None else {k: v["shares"] for k, v in book.items()}
    cash = num(acct.get("cash")) if acct is not None else None
    if cash is None:
        start = None
        for rec in records:
            start = num(pick(rec, "start_cash", "start_capital"), start)
        cash = start + cash_flow if start is not None else None

    # ---- limits, targets, kill / stop states from the latest decision
    limits = dget(dec, "limits") if dec else None
    targets = dget(dec, "targets") if dec else None
    limits = limits if isinstance(limits, dict) else {}
    targets = targets if isinstance(targets, dict) else {}
    kill = dget(dec, "kill_active") if dec else None
    kill_source = "last decision"
    if not isinstance(kill, dict):
        kill = kill_lookup(now) if kill_lookup else None
        kill_source = "kill-switch module, now"
    if not isinstance(kill, dict):
        kill_source = "unavailable"
    stops = stops_hit(dget(dec, "stop_hit")) if dec else None
    cap = num(dget(dec, "gross_cap_usd")) if dec else None
    if cap is None:
        cap = gross_cap_default

    # ---- one row per stock
    names = list(STOCKS) + sorted({k for d in (shares_of, book, limits, targets) for k in d if k not in STOCKS})
    rows, mismatch = [], []
    for stock in names:
        shares = shares_of.get(stock, 0.0)
        quote = s["quotes"].get(stock)
        pos = book.get(stock)
        mark = quote["mark"] if quote else None
        mark_note = ""
        if mark is None and pos and pos["shares"] != 0:           # no quote: fall back to the average cost
            mark, mark_note = pos["avg"], "no quote, at cost"
        value = shares * mark if mark is not None else None
        limit = num(limits.get(stock))
        use = abs(value) / limit if (value is not None and limit) else None
        book_shares = pos["shares"] if pos else 0.0
        if snap_pos is not None and abs(book_shares - shares) > 1e-9:
            mismatch.append(stock)
        unreal = (book_shares * (mark - pos["avg"]) if (pos and mark is not None and book_shares != 0) else 0.0)
        real = pos["realised"] if pos else 0.0
        fee = fees_by_stock.get(stock, 0.0)
        rows.append({"stock": stock, "shares": shares, "mark": mark, "mark_note": mark_note, "value": value,
                     "limit": limit, "use": use, "target": num(targets.get(stock)), "realised": real,
                     "unrealised": unreal, "fees": fee, "pnl": real + unreal - fee,
                     "kill": bool(kill.get(stock)) if isinstance(kill, dict) else None,
                     "stops": [h for h in (stops or []) if h.split("/")[-1] == stock]})

    values = [r["value"] for r in rows if r["value"] is not None]
    long_usd = sum(v for v in values if v > 0)
    short_usd = sum(-v for v in values if v < 0)
    gross, net = long_usd + short_usd, long_usd - short_usd
    equity = cash + sum(values) if cash is not None else None
    realised_total = sum(r["realised"] for r in rows)
    unrealised_total = sum(r["unrealised"] for r in rows)

    # ---- today's orders and fills
    orders_today, fills_today = [], []
    filled_by_order = {}
    for f in s["fills"]:
        filled_by_order[f["order_id"]] = filled_by_order.get(f["order_id"], 0.0) + f["shares"]
    for o in s["orders"].values():
        if o["ts"] is not None and et(o["ts"]).date() == day:
            filled = filled_by_order.get(o["order_id"], 0.0)
            ref = o["ref"] or reference_for({"ref": None, "stock": o["stock"], "ts": o["ts"]}, o, s["quote_hist"])
            orders_today.append({**o, "ref": ref, "filled": filled, "state": order_status(o, filled, s["cancelled"])})
    slip_usd = slip_notional = fills_notional = 0.0
    for f in s["fills"]:
        if f["ts"] is None or et(f["ts"]).date() != day:
            continue
        ref = reference_for(f, s["orders"].get(f["order_id"]), s["quote_hist"])
        sign = 1 if f["side"] == "BUY" else -1
        row = {**f, "ref": ref, "slip_bps": None, "slip_usd": None}
        fills_notional += f["shares"] * f["price"]
        if ref:
            row["slip_bps"] = sign * (f["price"] - ref) / ref * 1e4
            row["slip_usd"] = sign * (f["price"] - ref) * f["shares"]
            slip_usd += row["slip_usd"]
            slip_notional += f["shares"] * ref
        fills_today.append(row)
    slip_avg_bps = slip_usd / slip_notional * 1e4 if slip_notional else None

    # ---- last decision time and the alerts
    dec_ts = dec["_ts"] if dec else None
    dec_orders = dget(dec, "orders") if dec else None
    dec_age_min = max((now - dec_ts).total_seconds() / 60.0, 0.0) if dec_ts is not None else None
    if dec is None and records:
        alerts.append(("info", "No decision line in the log yet."))
    elif dec_age_min is not None and dec_age_min > stale_minutes and market_open_now(now):
        alerts.append(("warn", f"No decision for {dec_age_min:.0f} min while the market is open - is the loop running?"))
    for r in rows:
        if r["use"] is not None and r["use"] > 1.0 + 1e-9:
            alerts.append(("crit", f"{r['stock']} is over its liquidity limit: {r['use'] * 100:.0f}% of the limit."))
        if r["kill"] and r["shares"] != 0:
            alerts.append(("crit", f"Kill switch is ON for {r['stock']} but the account still holds {r['shares']:,.0f} shares."))
        if r["shares"] != 0 and r["mark"] is not None and r["mark_note"]:
            alerts.append(("warn", f"No quote for {r['stock']}: value is shown at cost."))
        if r["shares"] != 0 and r["mark"] is None:
            alerts.append(("crit", f"No price for {r['stock']}: its {r['shares']:,.0f} shares are missing in equity, exposure and the limit check."))
    if cap and gross > cap * (1 + 1e-9):
        alerts.append(("crit", f"Gross exposure ${gross:,.0f} is over the cap ${cap:,.0f}."))
    if mismatch:
        alerts.append(("warn", "Account positions differ from the positions rebuilt from fills (" + ", ".join(mismatch) +
                       "): the P&L uses the fills only."))
    if n_bad > 1:
        alerts.append(("info", f"{n_bad} unreadable lines skipped in the log files."))
    # ---- the loop's own words: a halt after the latest start, errors and a closed market in the last step
    last_begin = max((r["_ts"] for r in records if r.get("_kind") == "begin" and r["_ts"] is not None), default=None)
    own = dec.get("alerts") if dec is not None else None
    alerts[:0] = [(a[0] if a[0] in LEVEL_TEXT else "warn", str(a[1])) for a in own or [] if isinstance(a, list) and len(a) == 2]
    skipped = [r for r in records if r.get("_kind") == "skipped" and r["_ts"] is not None
               and (last_begin is None or r["_ts"] >= last_begin)]
    if skipped:
        alerts.append(("warn", f"{len(skipped)} decision(s) skipped since the loop started, because the step before took too long "
                               f"(last one at {when(skipped[-1]['_ts'])} ET)."))
    halts = [r for r in records if r.get("_kind") == "halt" and r["_ts"] is not None
             and (last_begin is None or r["_ts"] >= last_begin)]
    if halts:
        h = max(halts, key=lambda r: r["_ts"])
        alerts.insert(0, ("crit", f"The live loop HALTED at {when(h['_ts'])} ET: {h.get('reason', '?')}"
                                  + (f" ({h['detail']})" if h.get("detail") else "") + ". It will not trade again until restarted."))
    if dec is not None and dec.get("errors"):
        alerts.append(("warn", "Last step had errors: " + "; ".join(str(e) for e in dec["errors"][:3])))
    if dec is not None and dec.get("market") not in (None, "open") and dec_orders:
        alerts.append(("info", f"Last decision was made while orders cannot be sent ({dec['market']}): planned only."))
    if hidden:
        alerts.append(("info", f"Showing account {account}: {hidden} log line(s) of other accounts / modes were left out."))

    return {"now": now, "day": day, "empty": not records, "files": list(files), "n_records": len(records),
            "counts": s["counts"], "n_bad": n_bad, "last_record_ts": s["last_ts"], "dec_ts": dec_ts,
            "dec_age_min": dec_age_min,
            "dec_n_orders": len(dec_orders) if isinstance(dec_orders, list) else None, "market_open": market_open_now(now), "stale_minutes": stale_minutes,
            "rows": rows, "cash": cash, "equity": equity, "long": long_usd, "short": short_usd, "gross": gross,
            "net": net, "gross_cap": cap, "realised_total": realised_total, "unrealised_total": unrealised_total,
            "fees_total": fees_total, "pnl_total": realised_total + unrealised_total - fees_total,
            "realised_today": realised_today, "fees_today": fees_today,
            "pnl_realised_today": realised_today - fees_today,
            "account_ts": acct["_ts"] if acct is not None else None, "kill_source": kill_source,
            "kill_known": isinstance(kill, dict), "stops": stops, "orders": orders_today, "fills": fills_today,
            "fills_notional": fills_notional, "slip_usd": slip_usd, "slip_avg_bps": slip_avg_bps,
            "alerts": alerts, "ledger": ledger, "account": account, "hidden": hidden}


# ---------------------------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------------------------
CSS = """
:root{--bg:#fcfcfb;--card:#ffffff;--ink:#0b0b0b;--ink2:#52514e;--line:#e3e2de;--track:#eceae6;
--long:#2a78d6;--short:#eb6834;--crit:#d03b3b;--warn:#fab219;--good:#0ca30c;--warnbg:#fff4d6;--critbg:#fbe4e4;--infobg:#eef0f3}
@media (prefers-color-scheme:dark){:root{--bg:#1a1a19;--card:#232321;--ink:#ffffff;--ink2:#c3c2b7;--line:#3a3a37;
--track:#2f2f2c;--long:#3987e5;--short:#d95926;--warnbg:#3a3015;--critbg:#3d1f1f;--infobg:#2a2b2e}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1180px;margin:0 auto;padding:16px}
h1{font-size:20px;margin:0 0 2px}
h2{font-size:15px;margin:26px 0 8px}
.sub{color:var(--ink2);font-size:13px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin-top:14px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.kpi .lab{color:var(--ink2);font-size:12px}
.kpi .val{font-size:22px;font-weight:600;font-variant-numeric:tabular-nums}
.kpi .note{color:var(--ink2);font-size:12px}
.alert{border-left:4px solid var(--ink2);background:var(--infobg);padding:8px 12px;margin:8px 0;border-radius:4px}
.alert.warn{border-color:var(--warn);background:var(--warnbg)}
.alert.crit{border-color:var(--crit);background:var(--critbg)}
.alert b{margin-right:6px}
.wrap{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:8px}
table{border-collapse:collapse;width:100%;min-width:640px}
th,td{padding:7px 10px;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap}
th{color:var(--ink2);font-weight:500;font-size:12px}
tr:last-child td{border-bottom:0}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.barcell{min-width:200px}
.track{background:var(--track);border-radius:4px;height:10px;width:100%}
.fill{height:10px;border-radius:0 4px 4px 0}
.fill.long{background:var(--long)} .fill.short{background:var(--short)} .fill.crit{background:var(--crit)}
.barnote{font-size:12px;color:var(--ink2)}
.chip{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;border:1px solid var(--line)}
.chip.crit{background:var(--critbg);border-color:var(--crit);font-weight:600}
.chip.good{border-color:var(--good)}
.empty{background:var(--card);border:1px dashed var(--line);border-radius:8px;padding:28px;text-align:center;color:var(--ink2)}
.cap{height:8px;margin-top:6px}
footer{margin-top:28px;color:var(--ink2);font-size:12px}
"""


def esc(x):
    return html.escape("" if x is None else str(x))


def usd(x, signed=False, cents=False):
    """$1,234 (or +$1,234 / -$1,234 when signed); 'n/a' for None."""
    if x is None:
        return "n/a"
    digits = 2 if cents else 0
    body = f"${abs(x):,.{digits}f}"
    if x < 0:
        return "-" + body
    return ("+" + body) if (signed and x > 0) else body


def pnl_text(x, cents=True):
    """Signed dollars with an arrow so the direction never rests on colour alone."""
    if x is None:
        return "n/a"
    arrow = "▲ " if x > 0 else ("▼ " if x < 0 else "")
    return arrow + usd(x, signed=True, cents=cents)


def qty(x):
    return "n/a" if x is None else f"{x:,.0f}"


def price(x):
    return "n/a" if x is None else f"{x:,.2f}"


def when(ts, with_date=False):
    """UTC Timestamp -> New York time text."""
    if ts is None:
        return "n/a"
    return et(ts).strftime("%Y-%m-%d %H:%M:%S" if with_date else "%H:%M:%S")


def table(headers, body_rows):
    """headers: list of (text, is_number). body_rows: list of lists of already-escaped cell html."""
    head = "".join(f'<th class="{"n" if n else ""}">{esc(t)}</th>' for t, n in headers)
    body = "".join("<tr>" + "".join(f'<td class="{"n" if headers[i][1] else ""}">{c}</td>'
                                    for i, c in enumerate(row)) + "</tr>" for row in body_rows)
    return f'<div class="wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def kpi(label, value, note=""):
    return (f'<div class="kpi"><div class="lab">{esc(label)}</div><div class="val">{value}</div>'
            f'<div class="note">{note}</div></div>')


def position_bar(row):
    """The limit-use bar of one stock (|position $| / liquidity limit $); red and labelled when over 100%."""
    if row["use"] is None:
        return '<span class="barnote">limit n/a</span>'
    over = row["use"] > 1.0 + 1e-9
    side = "short" if (row["value"] or 0) < 0 else "long"
    width = min(row["use"], 1.0) * 100
    label = f"{row['use'] * 100:.0f}% of {usd(row['limit'])}" + (" ▲ OVER LIMIT" if over else "")
    return (f'<div class="barcell"><div class="track"><div class="fill {"crit" if over else side}" '
            f'style="width:{width:.1f}%"></div></div><div class="barnote">{esc(label)}</div></div>')


def section_positions(v):
    body = []
    for r in v["rows"]:
        side = "FLAT" if r["shares"] == 0 else ("LONG" if r["shares"] > 0 else "SHORT")
        mark = price(r["mark"]) + (f' <span class="barnote">({esc(r["mark_note"])})</span>' if r["mark_note"] else "")
        body.append([f"<b>{esc(r['stock'])}</b>", side, qty(r["shares"]), mark, usd(r["value"]), position_bar(r),
                     usd(r["target"]), pnl_text(r["pnl"])])
    t = table([("Stock", False), ("Side", False), ("Shares", True), ("Mark", True), ("Value", True),
               ("Position vs liquidity limit", False), ("Target", True), ("P&L after fees", True)], body)
    return "<h2>Positions vs liquidity limit</h2>" + t


def section_states(v):
    body = []
    for r in v["rows"]:
        if r["kill"] is None:
            kill = '<span class="chip">unknown</span>'
        elif r["kill"]:
            kill = '<span class="chip crit">▲ KILL ON</span>'
        else:
            kill = '<span class="chip good">✓ off</span>'
        if v["stops"] is None:
            stop = '<span class="chip">not reported</span>'
        elif r["stops"]:
            stop = '<span class="chip crit">▲ HIT: ' + esc(", ".join(r["stops"])) + "</span>"
        else:
            stop = '<span class="chip good">✓ none hit</span>'
        body.append([f"<b>{esc(r['stock'])}</b>", kill, stop])
    note = f'<div class="sub">Kill switch from the {esc(v["kill_source"])}. Stops from the last decision line.</div>'
    return "<h2>Kill switch and stops</h2>" + table([("Stock", False), ("Kill switch", False), ("Stops", False)], body) + note


def section_orders(v):
    if not v["orders"]:
        return f'<h2>Orders today ({esc(v["day"])})</h2><div class="empty">no orders today</div>'
    body = []
    for o in v["orders"]:
        body.append([when(o["ts"]), f"<b>{esc(o['stock'])}</b>", esc(o["side"] or "?"), qty(o["shares"]),
                     price(o["limit"]), price(o["ref"]), esc(o["state"]), qty(o["filled"]), esc(o.get("tag") or ""),
                     esc(o["order_id"])])
    return f'<h2>Orders today ({esc(v["day"])}, ET)</h2>' + table(
        [("Time", False), ("Stock", False), ("Side", False), ("Shares", True), ("Limit", True), ("Ref price", True),
         ("Status", False), ("Filled", True), ("Tag", False), ("Order id", False)], body)


def section_fills(v):
    if not v["fills"]:
        return f'<h2>Fills today ({esc(v["day"])})</h2><div class="empty">no fills today</div>'
    body = []
    for f in v["fills"]:
        slip = "n/a" if f["slip_bps"] is None else f"{f['slip_bps']:+.1f}"
        slip_d = "n/a" if f["slip_usd"] is None else usd(f["slip_usd"], signed=True, cents=True)
        body.append([when(f["ts"]), f"<b>{esc(f['stock'])}</b>", esc(f["side"]), qty(f["shares"]), price(f["price"]),
                     price(f["ref"]), slip, slip_d, usd(f["fee"], cents=True), esc(f["order_id"])])
    avg = "n/a" if v["slip_avg_bps"] is None else f"{v['slip_avg_bps']:+.1f} bp"
    summary = (f'<div class="sub">{len(v["fills"])} fills, notional {usd(v["fills_notional"])}, fees today '
               f'{usd(v["fees_today"], cents=True)}, average slippage {avg} (positive = we paid worse than the reference), '
               f'slippage cost {usd(v["slip_usd"], signed=True, cents=True)}.</div>')
    return f'<h2>Fills today ({esc(v["day"])}, ET)</h2>' + summary + table(
        [("Time", False), ("Stock", False), ("Side", False), ("Shares", True), ("Price", True), ("Ref price", True),
         ("Slippage bp", True), ("Slippage $", True), ("Fee", True), ("Order id", False)], body)


def section_ledger(v):
    led = v["ledger"]
    if not led:
        return ""
    out = "<h2>Bot ledger (results/bot CSV files)</h2>"
    acct = led.get("account")
    if acct:
        def g(key):
            return num(acct.get(key))
        out += ('<div class="kpis">'
                + kpi("Ledger equity", usd(g("equity")), esc(str(acct.get("date", ""))))
                + kpi("Ledger cash", usd(g("cash")))
                + kpi("Ledger gross / net", usd(g("gross_exposure")), "net " + usd(g("net_exposure")))
                + kpi("Ledger net P&L", pnl_text(g("net_pnl")), "after fees " + usd(g("fees_total"), cents=True))
                + "</div>")
    if led["positions"]:
        body = [[f"<b>{esc(p.get('symbol'))}</b>", esc(p.get("sleeve")), qty(num(p.get("shares"))),
                 usd(num(p.get("market_value"))), pnl_text(num(p.get("unrealized_pnl")))] for p in led["positions"]]
        out += table([("Symbol", False), ("Sleeve", False), ("Shares", True), ("Market value", True),
                      ("Unrealised P&L", True)], body)
    out += f'<div class="sub">{led["n_fills"]} fills in the ledger.</div>'
    return out


def render_html(v):
    """The whole page as text."""
    head = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<meta http-equiv="refresh" content="{REFRESH_SECONDS}">'
            f'<title>Live Paper Dashboard</title><style>{CSS}</style></head><body><main>')
    # status line
    if v["dec_ts"] is not None:
        age = f"{v['dec_age_min']:.0f} min ago"
        n = v["dec_n_orders"]
        last = f"last decision {when(v['dec_ts'], True)} ET ({age}" + (f", {n} order{'' if n == 1 else 's'})" if n is not None else ")")
    else:
        last = "last decision: none yet"
    market = "market open" if v["market_open"] else "market closed"
    who = f' &middot; account <b>{esc(v["account"])}</b>' if v.get("account") else ""
    top = (f'<h1>Live / paper dashboard</h1><div class="sub">{esc(last)} &middot; {market}{who} &middot; page built '
           f'{when(v["now"], True)} ET &middot; reloads every {REFRESH_SECONDS} s</div>')

    if v["empty"]:
        body = top + ('<div class="empty" style="margin-top:16px"><b>no live data yet</b><br>'
                      f'Nothing found in results/live/*.jsonl. Start the live loop (or run <code>--demo</code> to see a '
                      f'sample page); this page reloads itself every {REFRESH_SECONDS} s.</div>')
        return head + body + section_ledger(v) + "</main></body></html>"

    alerts = "".join(f'<div class="alert {lvl}"><b>{LEVEL_TEXT[lvl]}</b>'
                     f'{esc(text)}</div>' for lvl, text in v["alerts"])
    cap = v["gross_cap"]
    cap_note = ""
    if cap:
        pct = min(v["gross"] / cap, 1.0) * 100
        over = v["gross"] > cap * (1 + 1e-9)
        cap_note = (f'{v["gross"] / cap * 100:.0f}% of the {usd(cap)} cap' + (" ▲ OVER" if over else "")
                    + f'<div class="track cap"><div class="fill {"crit" if over else "long"}" style="width:{pct:.1f}%"></div></div>')
    acct_note = f"account line {when(v['account_ts'])} ET" if v["account_ts"] else "rebuilt from fills"
    kpis = ('<div class="kpis">'
            + kpi("Equity", usd(v["equity"]), "cash + positions" if v["equity"] is not None else "needs cash")
            + kpi("Cash", usd(v["cash"]), acct_note)
            + kpi("Gross exposure", usd(v["gross"]), cap_note or f'long {usd(v["long"])} / short {usd(v["short"])}')
            + kpi("Net exposure", usd(v["net"], signed=True), f'long {usd(v["long"])} / short {usd(v["short"])}')
            + kpi("P&L after fees", pnl_text(v["pnl_total"]),
                  f'realised {usd(v["realised_total"], signed=True, cents=True)}, unrealised '
                  f'{usd(v["unrealised_total"], signed=True, cents=True)}, fees {usd(v["fees_total"], cents=True)}')
            + kpi("Realised today", pnl_text(v["pnl_realised_today"]), "after today's fees")
            + "</div>")
    foot = (f'<footer>{v["n_records"]} log lines from {len(v["files"])} file(s) ({esc(", ".join(v["files"]))}); '
            f'last line {when(v["last_record_ts"], True)} ET. P&L is rebuilt from fills (average cost) and the latest '
            f'quotes. Times are New York time.</footer>')
    return (head + top + alerts + kpis + section_positions(v) + section_states(v) + section_orders(v)
            + section_fills(v) + section_ledger(v) + foot + "</main></body></html>")


# ---------------------------------------------------------------------------------------------
# Build, demo, command line
# ---------------------------------------------------------------------------------------------
def build(live_dir=LIVE_DIR, out_html=OUT_HTML, ledger_dir=LEDGER_DIR, now=None, day=None, kill_lookup=default_kill_lookup,
          gross_cap_default=None):
    """Read the log files, build the page, write it (via a temp file so a browser never sees half a page). Returns the view."""
    now = to_ts(now) if now is not None else pd.Timestamp.now(tz="UTC")
    records, n_bad, files = load_records(live_dir)
    account = latest_account(records)                      # only the latest run's account is shown
    records, hidden = only_account(records, account)
    view = build_view(records, now, day=day, kill_lookup=kill_lookup, ledger=read_ledger(ledger_dir) if ledger_dir else None,
                      n_bad=n_bad, files=files, gross_cap_default=gross_cap_default, account=account, hidden=hidden)
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    page = render_html(view)
    tmp = out_html.with_name(out_html.name + ".tmp")
    tmp.write_text(page, encoding="utf-8")
    try:
        os.replace(tmp, out_html)
    except OSError:                      # e.g. the browser holds the file on Windows: write in place instead
        out_html.write_text(page, encoding="utf-8")
    return view


def demo_lines(now):
    """Made-up log lines for --demo: 4 stocks, one position near its limit, one over it, one kill switch, a few fills."""
    now = to_ts(now)
    since_midnight = et(now).hour * 60 + et(now).minute + 1          # minutes of today's ET date that have passed
    scale = min(1.0, since_midnight / 420.0)                         # squeeze the demo into today if it is early

    def t(minutes_ago):
        return (now - pd.Timedelta(minutes=minutes_ago * scale)).isoformat()

    quotes = lambda mid: {s: {"bid": m - 0.02, "ask": m + 0.02, "last": m} for s, m in mid.items()}      # noqa: E731
    mids = {"MGM": 42.10, "WYNN": 96.50, "RRR": 61.20, "BYD": 68.30}
    limits = {"MGM": 150000.0, "WYNN": 90000.0, "RRR": 70000.0, "BYD": 60000.0}
    return [
        {"type": "account", "ts": t(400), "cash": 500000.0, "positions": {}, "start_cash": 500000.0},
        {"type": "quotes", "ts": t(300), "quotes": quotes({"MGM": 41.80, "WYNN": 96.00, "RRR": 61.00, "BYD": 68.00})},
        {"type": "order", "ts": t(299), "order_id": "o1", "stock": "MGM", "side": "BUY", "shares": 2000, "limit": 41.85,
         "tag": "A", "ref_price": 41.80},
        {"type": "fill", "ts": t(298), "order_id": "o1", "stock": "MGM", "side": "BUY", "shares": 2000, "price": 41.84, "fee": 1.0},
        {"type": "order", "ts": t(250), "order_id": "o2", "stock": "WYNN", "side": "SELL", "shares": 1000, "limit": 95.95,
         "tag": "C20", "ref_price": 96.00},
        {"type": "fill", "ts": t(249), "order_id": "o2", "stock": "WYNN", "side": "SELL", "shares": 1000, "price": 95.97, "fee": 1.0},
        {"type": "order", "ts": t(120), "order_id": "o3", "stock": "RRR", "side": "BUY", "shares": 1000, "limit": 61.10, "tag": "B_live"},
        {"type": "fill", "ts": t(119), "order_id": "o3", "stock": "RRR", "side": "BUY", "shares": 400, "price": 61.08, "fee": 0.4},
        {"type": "order", "ts": t(30), "order_id": "o4", "stock": "BYD", "side": "SELL", "shares": 500, "limit": 68.20, "tag": "weekly"},
        {"type": "quotes", "ts": t(2), "quotes": quotes(mids)},
        {"type": "account", "ts": t(2), "cash": 500000.0 - 2000 * 41.84 + 1000 * 95.97 - 400 * 61.08 - 2.4,
         "positions": {"MGM": 2000, "WYNN": -1000, "RRR": 400}},
        {"type": "decision", "ts": t(1), "orders": [{"stock": "RRR", "usd": 20000.0}], "limits": limits,
         "targets": {"MGM": 84200.0, "WYNN": -96500.0, "RRR": 24480.0, "BYD": 0.0},
         "kill_active": {"MGM": False, "WYNN": False, "RRR": False, "BYD": True},
         "stop_hit": {"A|WYNN": False, "C20|MGM": False}, "gross_cap_usd": 800000.0},
    ]


def write_demo(directory, now):
    """Write the demo lines as one jsonl file in `directory`."""
    path = Path(directory) / "demo.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in demo_lines(now)) + "\n", encoding="utf-8")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the live/paper dashboard page (results/live/dashboard.html).")
    ap.add_argument("--live-dir", default=str(LIVE_DIR), help="folder with the *.jsonl logs (default results/live)")
    ap.add_argument("--out", default=None, help="html file to write (default results/live/dashboard.html)")
    ap.add_argument("--ledger-dir", default=str(LEDGER_DIR), help="folder with paper_ledger_*.csv (default results/bot)")
    ap.add_argument("--watch", type=float, default=0, help="rebuild every N seconds until Ctrl-C (default: build once)")
    ap.add_argument("--now", default=None, help="pretend this is the time (ISO text, UTC unless it has a zone); for tests")
    ap.add_argument("--demo", action="store_true", help="build from made-up data into dashboard_demo.html")
    args = ap.parse_args(argv)

    live_dir, out = Path(args.live_dir), Path(args.out) if args.out else OUT_HTML
    if args.demo:
        now = to_ts(args.now) if args.now else pd.Timestamp.now(tz="UTC")
        args.now = now.isoformat()
        live_dir = Path(tempfile.mkdtemp(prefix="dashboard_demo_"))
        write_demo(live_dir, now)
        out = Path(args.out) if args.out else LIVE_DIR / "dashboard_demo.html"
    while True:
        view = build(live_dir, out, args.ledger_dir if not args.demo else None, now=args.now,
                     gross_cap_default=default_gross_cap())
        print(f"wrote {out}  ({view['n_records']} log lines, {len(view['alerts'])} alerts)")
        if args.watch <= 0 or args.demo:
            return 0
        try:
            time.sleep(args.watch)
        except KeyboardInterrupt:
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
