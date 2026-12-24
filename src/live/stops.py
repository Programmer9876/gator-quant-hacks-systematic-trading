"""
stops.py -- the stop at k_stop (2) daily sigmas for the two programs that trade: src/live/loop.py and src/bot/webull_paper.py.

THE RULE is _stop_flags of src/mft/backtest.py (see THE STOP there). It is called here, never copied, so both trade what was backtested.
There is one stop per (source, stock). At the first decision after a signal the price is written down (the start price). Once the
stock has moved more than k_stop daily volatilities (known before the day) against the signal since then, this source wants 0
dollars of it until it publishes a newer signal for that stock. Dividends that went ex since the start price are added back (from
data/corporate_actions.csv: keep it up to date).

THE STATE (start prices and hits) is in <account>.stops.json, so a restart goes on where the last run ended. It is written after every
decision that may trade, with a temporary file and a swap.
  * No file and a flat account is a first start: like on the first day of a backtest, this decision gives the start prices.
  * The state is LOST if there is no file although shares are held, or if the file cannot be used. The live loop then rebuilds it from
    its day logs, which hold the prices of every decision. A start price that they do not tell is saved as null (not known).
  * A stop without a start price can never be hit, so nothing is added to that stock until the source's next signal for it. To end
    this by hand, type the price of the first decision after the signal into the file, or close the book and delete the file.
  * A daily volatility that is missing is not guessed either: nothing is added to that stock while it is missing.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.live.broker import number, utc

NY = "America/New_York"


def path_for(folder, account):
    return Path(folder) / (re.sub(r"[^A-Za-z0-9]+", "_", account) + ".stops.json")


def _day(ts):
    """New York date of a time, as a naive midnight Timestamp."""
    return utc(ts).tz_convert(NY).tz_localize(None).normalize()


def _ns(ts):
    t = utc(ts)
    if t is pd.NaT:
        raise ValueError("a time is missing")
    return t.as_unit("ns").value


# ----------------------------------------------------------------------------------------------- the file
def read(path, account, now_ts):
    """The saved state {(source, stock): {"event_ns", "ref", "day", "hit"}}. FileNotFoundError = there is none; any other OSError or a
    ValueError = it cannot be used."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    state = {}
    try:
        if doc["account"] != account:
            raise ValueError("it belongs to %s" % doc["account"])
        if _ns(doc["ts"]) > _ns(now_ts):
            raise ValueError("it is from a later time, %s: was the clock wrong?" % doc["ts"])
        for name, row in doc["stops"].items():
            source, stock = name.split("|")
            ref = math.nan if row["ref"] is None else number(row["ref"])
            if ref is None or ref <= 0 or type(row["hit"]) is not bool:
                raise ValueError("%s: %r" % (name, row))
            state[source, stock] = {"event_ns": _ns(row["event"]), "ref": ref, "hit": row["hit"],
                                    "day": pd.Timestamp(dt.date.fromisoformat(row["day"]))}
    except (KeyError, TypeError, AttributeError, ValueError) as err:
        raise ValueError("%s: %s" % (type(err).__name__, err))
    return state


def write(path, account, now_ts, state):
    """Save the state. The swap at the end means that a reader (or a crash) sees the old file or the new one, never half a file."""
    rows = {"%s|%s" % key: {"event": pd.Timestamp(st["event_ns"], unit="ns", tz="UTC").isoformat(), "ref": number(st["ref"]),
                            "day": st["day"].strftime("%Y-%m-%d"), "hit": st["hit"]} for key, st in sorted(state.items())}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps({"account": account, "ts": utc(now_ts).isoformat(), "stops": rows}, indent=1))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------- one decision
def check(state, events, now_ts, marks, daily_vol, dividends=None, params=None):
    """
    The stops at one decision. marks = {stock: price} (a stock without a price is left out); daily_vol(stock, ts) -> the daily
    volatility known before that day; dividends() -> table (date, ticker, dividend), None = there are none; params = overrides of
    inventory.DEFAULTS. Changes `state` and returns two dicts:
      hit    {(source, stock): True / False, None = not known} for every source with a signal up to now (inventory.step's stop_hit)
      blind  {stock: why one of its stops cannot be checked}: nothing may be added to these stocks
    """
    from src.bot import inventory as inv                      # lazy, like the other modules of the bot (see loop.load_deps)
    prepared = inv.prepare_events(events)
    if not prepared.groups:
        return {}, {}
    from src.mft.backtest import _stop_flags
    now, today, p = utc(now_ts), _day(now_ts), inv.with_defaults(params)
    stocks = sorted({stock for _, stock in prepared.groups})
    vol, no_vol = {}, {}
    for s in stocks:
        try:
            v, no_vol[s] = number(daily_vol(s, now_ts)), ""
        except Exception as err:                              # also: there is no such function
            v, no_vol[s] = None, " (%s: %s)" % (type(err).__name__, err)
        vol[s] = v if v and v > 0 else math.nan
    table = dividends() if dividends else None

    def paid(stock, day):
        return 0.0 if table is None else float(table["dividend"][(table["ticker"] == stock) & (table["date"] <= day)].sum())

    for (_, stock), st in state.items():
        st["div"] = paid(stock, st["day"])                    # from today's table: it may have been corrected since
    hit = _stop_flags(prepared, inv.decayed_signal(prepared, now, p), _ns(now), {s: marks.get(s, math.nan) for s in stocks}, vol,
                      p["k_stop"], state, {s: paid(s, today) for s in stocks})
    blind = {}
    for key in hit:
        (source, stock), st = key, state[key]
        known = math.isfinite(st["ref"])
        if "day" not in st:                                   # a new signal: this decision gives the start price
            st["day"] = today
            if not known:
                del state[key]                                # no price now: the next decision with a price gives it
        if not st["hit"] and not (known and math.isfinite(vol[stock])):
            hit[key] = None
            blind[stock] = ("its daily volatility is missing%s, so its stop cannot be checked" % no_vol[stock]) if known else \
                "the start price of its stop (signal %s) is not known" % source
    return hit, blind


# ----------------------------------------------------------------------------------------------- the start of a run
def load(path, account, now_ts, events, flat, rebuild=lambda: None):
    """The state a run starts with. flat = the account holds none of our stocks; rebuild() -> the state the day logs tell (see replay),
    None if they know no decision of this account. Returns (state, '' or why the saved state is lost)."""
    try:
        return read(path, account, now_ts), ""
    except FileNotFoundError:
        lost = "" if flat else "there is no file %s, but shares are held" % path
    except (OSError, ValueError) as err:
        lost = "%s cannot be used (%s)" % (path, err)
    unknown = _unknown(events, now_ts)
    if not unknown:
        return {}, ""                                         # no signal up to now, so there was no stop to lose
    state = rebuild()
    if state is None:
        state = unknown if lost else {}
    if not lost:
        state = {key: st for key, st in state.items() if math.isfinite(st["ref"])}
    return state, lost


def _unknown(events, now_ts):
    """The state of somebody who knows none of the start prices of the signals up to now."""
    from src.bot import inventory as inv
    out = {}
    for key, (ns, _pos, _signed) in inv.prepare_events(events).groups.items():
        k = int(np.searchsorted(ns, _ns(now_ts), side="left"))
        if k:
            out[key] = {"event_ns": int(ns[k - 1]), "ref": math.nan, "day": _day(now_ts), "hit": False}
    return out


def replay(decisions, events, daily_vol, dividends=None, params=None):
    """The state after past decisions [(time, {stock: price}, {stock: shares held then})], oldest first; None without any. If the first of
    them already held shares, the start prices of the signals before it are not known: they were seen by a run that is not listed."""
    if not decisions:
        return None
    from src.bot import inventory as inv
    state, prepared = {}, inv.prepare_events(events)
    for ts, marks, _held in decisions:
        check(state, prepared, ts, marks, daily_vol, dividends, params)
    first, _marks, held = decisions[0]
    if any(abs(n) >= 1 for n in held.values()):
        for st in state.values():
            if st["event_ns"] < _ns(first):
                st.update(ref=math.nan, hit=False)
    return state
