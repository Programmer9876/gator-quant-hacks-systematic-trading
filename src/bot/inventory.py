"""
inventory.py -- v2 inventory + intraday strategy: the pure decision core (contract C1).

No I/O and no clock (the only module state is a cached NYSE session table): every function takes
its inputs and returns new objects (inputs are never mutated). Dollars are floats; positive = long / buy, negative = short / sell.
Stocks are 'MGM', 'WYNN', 'RRR', 'BYD' (STOCKS) but any name works.

The chain, one decision minute at a time (step() runs it):

    events (C3 rows)
      -> decayed_signal      signal strength per (source, stock), old events decayed by age
      -> desired_from_signal dollars wanted per (source, stock)
      -> risk_overrides      zero where a stop hit or the stock's kill switch is on
      -> net_by_stock        add the sources up into one dollar target per stock
      -> liquidity_limits    per-stock allocation limit from the stock's own hourly dollar volume
      -> allocate            clip to the limit, always allow decreases, share the gross room
                             (least-allocated stock first), keep long and short balanced
      -> orders              dollars to trade now, capped by a share of this hour's volume

FORMULAS (these define parity with the C++ core; floating point is computed in the order written)

  decayed_signal      sig[(s,k)] = sum over events e of source s, stock k, info_ts < now_ts of
                          strength * direction * 0.5 ** (age_sessions / tau_s)
                      (numpy, vectorised per (source, stock); only C1's allocate() and orders()
                      have a C++ twin, so this sum is not required to match bit for bit)
  desired_from_signal usd = base_usd * value if abs(value) >= theta else 0.0
  risk_overrides      usd = 0.0 if stop_hit[(s,k)] or kill_active[k] else usd
  net_by_stock        net[k] = sum over sources of usd[(s,k)]
  liquidity_limits    limit[k] = tier * hour_usd_volume_5d[k] * unwind_hours   (left to right)
  allocate            see allocate() -- steps (1) clip, (2) decreases, (3) increases, (4) neutrality
  orders              usd = clip(target - current, -c, +c) with c = part_cap * hour_usd_volume_now

AGE IN TRADING SESSIONS (session_position): time only runs while NYSE is open. Position of a
timestamp = (number of sessions before its New York date) + (fraction of that session elapsed,
09:30 -> 0.0, close -> 1.0; the close is 13:00 on the early-close days of src.lib.calendar).
Weekends, holidays and nights add nothing: Friday 16:00 and Monday 09:30 are the same position.
age_sessions = position(now) - position(info_ts). So a signal stamped at a close is exactly one
session old at the next close, and 0.5 sessions old at the next day's 12:45 -- decimals allowed.

Sources and their tau (half-life, in sessions): 'A' 6, 'B_live' 6, 'C20' 20, 'weekly' 3.

NOTES FOR THE C++ TWIN (ml_trainer inventory = allocate() + orders(); C2)
  * Stocks run in the key order of `net` (step() uses MGM, WYNN, RRR, BYD), then extra stocks of
    `current`; room, long and short are built-in sum() over that order. CPython 3.12+ sums floats
    with compensation, which the C++ twin copies by default (params key py_sum = 1; use py_sum = 0
    if this file ever moves to plain loops or runs on Python < 3.12).
  * Per stock, t = clipped net (a NaN net is 0; a missing, NaN or negative limit is 0), c = current:
      c != 0 and sign(t) == -sign(c): flip -> position after decreases 0, request |t|
      elif |t| <= |c|               : hold / decrease -> position after decreases t, no request
      else                          : request |t| - |c|, position after decreases c
    room = max(gross_cap - sum |position after decreases|, 0). Stocks with a request go in order
    of |c| / limit ascending, ties by stock name (plain string order); grant = min(request, room),
    room = room - grant; a full grant sets target = t exactly, else target = level + sign(t)*grant.
    Neutrality then cuts the larger side when |long - short| > neutral_tol*gross. Every request
    granted in full: all its targets times smaller/larger. Room ran short: with kept = sum |position
    after decreases| of that side, target = position * hold + (target - position) * share, where
    share = (smaller - kept)/(larger - kept) if kept < smaller else 0 and hold = smaller/kept if
    kept - smaller > neutral_tol*(kept + smaller) else 1.
  * Orders: cap = part_cap * volume (0 if the volume is missing / NaN / negative);
    order = max(-cap, min(cap, target - current)); zero orders are left out.
"""
import math

import numpy as np
import pandas as pd

STOCKS = ("MGM", "WYNN", "RRR", "BYD")

DEFAULTS = {
    "tier": 0.05,                # share of the stock's hourly dollar volume it may hold per unwind hour
    "unwind_hours": 6.5,         # hours we assume we need to unwind a full position
    "gross_cap_usd": 800000.0,   # cap on sum(|position|) over the stocks
    "k_stop": 2.0,               # stop distance in sigmas (used by whoever computes stop_hit)
    "part_cap": 0.05,            # max share of THIS hour's dollar volume we trade per minute step
    "neutral_tol": 0.05,         # allowed |long - short| as a share of gross (>= 1.0 turns it off)
    "tau_sessions": {"A": 6, "B_live": 6, "C20": 20, "weekly": 3},
    "base_usd": 100000.0,        # dollars per unit of decayed signal strength (z)
    "theta": 0.0,                # signals with abs(value) below theta are ignored
}


def with_defaults(params=None):
    """Return a NEW params dict: DEFAULTS overlaid with `params` (tau_sessions merged key by key)."""
    out = dict(DEFAULTS)
    out["tau_sessions"] = dict(DEFAULTS["tau_sessions"])
    if params:
        for key, val in params.items():
            if key == "tau_sessions":
                out["tau_sessions"].update(val)
            else:
                out[key] = val
    return out


# ---------------------------------------------------------------------------------------------
# Trading-session clock (age of a signal)
# ---------------------------------------------------------------------------------------------
_ET = "America/New_York"
_OPEN_MIN = 9 * 60 + 30      # 09:30 ET in minutes after midnight
_CLOSE_MIN = 16 * 60         # regular close 16:00 ET
_cal = None                  # (session day numbers, close minute per session) -- built once, lazily


def _calendar_arrays():
    """NYSE session days (int64 days since 1970-01-01) and each session's close in minutes."""
    global _cal
    if _cal is None:
        from src.lib import calendar as nyse   # lazy: pandas_market_calendars is slow to import
        days = nyse.trading_days("1990-01-01", "2035-12-31")
        sess = days.values.astype("datetime64[D]").astype("int64")
        close = np.full(len(sess), float(_CLOSE_MIN))
        for date, hhmm in nyse.EARLY_CLOSES.items():   # hard-coded 13:00 early closes
            day = np.datetime64(date, "D").astype("int64")
            hh, mm = hhmm.split(":")
            close[sess == day] = int(hh) * 60 + int(mm)
        for i in np.flatnonzero(days > nyse.EARLY_CLOSES_RANGE[1]):    # the table ends there: ask the exchange calendar
            shut = nyse.session_open_close(days[i])[1]
            close[i] = shut.hour * 60 + shut.minute
        _cal = (sess, close)
    return _cal


def session_position(ts):
    """
    Position on the trading-session clock (float, in sessions) of a timestamp or of a list /
    Series / DatetimeIndex of timestamps (returns an ndarray then). Naive timestamps are UTC.
    position = sessions before the New York date + fraction of that session elapsed (0..1);
    on a non-session day it is the count of sessions before it (= the next session's open).
    """
    scalar = not hasattr(ts, "__len__") or isinstance(ts, str)
    ix = pd.DatetimeIndex([ts] if scalar else ts)
    if ix.tz is None:
        ix = ix.tz_localize("UTC")
    et = ix.tz_convert(_ET)
    day = et.tz_localize(None).values.astype("datetime64[D]").astype("int64")
    minute = (np.asarray(et.hour, dtype=float) * 60.0 + np.asarray(et.minute, dtype=float)
              + np.asarray(et.second, dtype=float) / 60.0
              + np.asarray(et.microsecond, dtype=float) / 6e7)
    sess, close = _calendar_arrays()
    idx = np.searchsorted(sess, day, side="left")            # sessions strictly before `day`
    at = np.minimum(idx, len(sess) - 1)
    is_session = (idx < len(sess)) & (sess[at] == day)
    frac = np.clip((minute - _OPEN_MIN) / (close[at] - _OPEN_MIN), 0.0, 1.0)
    pos = idx + np.where(is_session, frac, 0.0)
    return float(pos[0]) if scalar else pos


# ---------------------------------------------------------------------------------------------
# Signal -> desired dollars
# ---------------------------------------------------------------------------------------------
def _as_frame(events):
    """Events as a DataFrame: accepts a DataFrame (C3 rows) or a list of dicts."""
    if isinstance(events, pd.DataFrame):
        return events
    return pd.DataFrame(list(events))


def _utc_ns(ts):
    """A timestamp (naive = UTC) as integer nanoseconds since 1970 UTC."""
    ts = pd.Timestamp(ts)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return int(ts.tz_localize(None).to_datetime64().astype("datetime64[ns]").astype("int64"))


class PreparedEvents:
    """
    The events of C3 cut into one block per (source, stock), each sorted by info_ts, with the
    session-clock position of every info_ts and signed strength = strength * direction already
    computed. Build it ONCE (prepare_events) and pass it to decayed_signal / step instead of the
    DataFrame: a call then costs about 0.2 ms instead of tens of ms. `variant` ('hedged' /
    'unhedged') keeps only that C3 variant, so a file with both stacked is not counted twice.
    """

    def __init__(self, events, variant=None):
        df = _as_frame(events)
        if variant is not None:
            if "variant" not in df.columns:
                raise ValueError("variant given but the events have no 'variant' column")
            df = df[df["variant"] == variant]
        self.groups = {}              # (source, stock) -> (info_ns, position, signed strength)
        if len(df) == 0:
            return
        info = pd.to_datetime(df["info_ts"], utc=True).values.astype("datetime64[ns]")   # UTC
        ns = info.astype("int64")
        pos = session_position(info)
        signed = df["strength"].to_numpy(dtype=float) * df["direction"].to_numpy(dtype=float)
        for key, idx in df.reset_index(drop=True).groupby(["source", "stock"], sort=True).indices.items():
            idx = idx[np.argsort(ns[idx], kind="stable")]
            self.groups[key] = (ns[idx], pos[idx], signed[idx])


def prepare_events(events, variant=None):
    """See PreparedEvents. Returns it unchanged if `events` already is one."""
    return events if isinstance(events, PreparedEvents) else PreparedEvents(events, variant)


def decayed_signal(events, now_ts, params=None):
    """
    Decayed signal per (source, stock):
        sig[(s, k)] = sum over events e (source s, stock k, info_ts < now_ts) of
                      strength * direction * 0.5 ** (age_sessions / tau_s)
    `events` = rows of C3 (DataFrame or list of dicts with source, stock, info_ts, direction,
    strength) or a PreparedEvents (fast for repeated calls). Only events strictly before now_ts
    count (an event stamped exactly now is not known yet). planned_exit is NOT used: the decay
    replaces the exit. Every source in the events needs an entry in params['tau_sessions'] (KeyError
    otherwise: filter the extra sources out first). Optional params['variant'] ('hedged' /
    'unhedged') keeps only that variant of raw events (ignored for PreparedEvents, which fixed it
    at prepare time). Keys with no event yet are absent (= 0). Each key is summed in info_ts order.
    """
    p = with_defaults(params)
    prepared = events if isinstance(events, PreparedEvents) else PreparedEvents(events, p.get("variant"))
    tau = p["tau_sessions"]
    for src, _stock in prepared.groups:
        if src not in tau:
            raise KeyError(f"no tau_sessions entry for event source {src!r}: filter it out or add its tau")
    if not prepared.groups:
        return {}
    now_ns = _utc_ns(now_ts)
    now_pos = session_position(pd.Timestamp(now_ts))           # naive = UTC here too
    out = {}
    for (src, stock), (ns, pos, signed) in prepared.groups.items():
        k = int(np.searchsorted(ns, now_ns, side="left"))      # events with info_ts < now
        if k:
            out[(src, stock)] = float((signed[:k] * 0.5 ** ((now_pos - pos[:k]) / tau[src])).sum())
    return out


def desired_from_signal(sig, params=None):
    """Dollars wanted per (source, stock): base_usd * value if abs(value) >= theta else 0.0."""
    p = with_defaults(params)
    return {key: (p["base_usd"] * value if abs(value) >= p["theta"] else 0.0)
            for key, value in sig.items()}


def risk_overrides(desired, stop_hit=None, kill_active=None):
    """
    desired with 0.0 wherever the (source, stock) stop is hit or the stock's kill switch is active.
    stop_hit: dict[(source, stock)] -> bool; kill_active: dict[stock] -> bool (missing = False).
    A kill switch zeroes the stock for EVERY source, so allocate() turns it into a flatten order.
    """
    stop_hit = stop_hit or {}
    kill_active = kill_active or {}
    out = {}
    for (src, stock), usd in desired.items():
        blocked = bool(stop_hit.get((src, stock), False)) or bool(kill_active.get(stock, False))
        out[(src, stock)] = 0.0 if blocked else usd
    return out


def net_by_stock(desired):
    """One dollar target per stock: the sum over sources (opposite signals cancel)."""
    net = {}
    for (_src, stock), usd in desired.items():
        net[stock] = net.get(stock, 0.0) + usd
    return net


def liquidity_limits(hour_usd_volume_5d, params=None):
    """limit[stock] = tier * hour_usd_volume_5d[stock] * unwind_hours (per-stock allocation limit)."""
    p = with_defaults(params)
    return {stock: p["tier"] * vol * p["unwind_hours"] for stock, vol in hour_usd_volume_5d.items()}


# ---------------------------------------------------------------------------------------------
# Allocation under the limits and the gross cap
# ---------------------------------------------------------------------------------------------
def _sign(x):
    return (x > 0) - (x < 0)


def _clean(x):
    """A usable non-negative limit: NaN, None or negative means 0 (no new risk, decreases only)."""
    return x if (x is not None and x >= 0) else 0.0


def _allocate(net, current, limits, params):
    """allocate() plus a diagnostics dict (what each stage did) for the step() log."""
    p = with_defaults(params)
    names = list(net) + [s for s in current if s not in net]   # sums follow this order
    # (1) clip each net target to the stock's own limit
    clipped = {}
    for s in names:
        n, lim = net.get(s, 0.0), _clean(limits.get(s, 0.0))
        n = 0.0 if n != n else n                              # a NaN target means no position
        clipped[s] = n if abs(n) <= lim else math.copysign(lim, n)
    # (2) decreases (toward zero, a sign change goes to 0 first) are always allowed; what is left
    #     above the post-decrease level is an increase request
    level, request = {}, {}
    for s in names:
        c, t = current.get(s, 0.0), clipped[s]
        if c != 0 and _sign(t) == -_sign(c):
            level[s], request[s] = 0.0, abs(t)               # flip: flatten, then open the other way
        elif abs(t) <= abs(c):
            level[s] = t                                     # hold or decrease
        else:
            level[s], request[s] = c, abs(t) - abs(c)        # increase from where we are (or from 0)
    # (3) increases share the room under the gross cap, least allocated stock first
    room_start = p["gross_cap_usd"] - sum(abs(v) for v in level.values())
    room = max(room_start, 0.0)
    order = sorted(request, key=lambda s: (abs(current.get(s, 0.0)) / _clean(limits.get(s, 0.0)), s))
    target, grants = dict(level), {}
    for s in order:
        grant = min(request[s], room)
        room = room - grant
        grants[s] = grant
        if grant >= request[s]:
            target[s] = clipped[s]                           # full increase: exactly the clipped net
        else:
            target[s] = level[s] + _sign(clipped[s]) * grant # partial: whatever room was left
    # (4) long and short totals must match within neutral_tol of gross: cut the larger side down
    long_ = sum(v for v in target.values() if v > 0)
    short_ = sum(-v for v in target.values() if v < 0)
    gross = long_ + short_
    scaled_side, factor = None, 1.0
    if gross > 0 and abs(long_ - short_) > p["neutral_tol"] * gross:
        scaled_side, side = ("long", 1) if long_ > short_ else ("short", -1)
        small, large = min(long_, short_), max(long_, short_)
        if all(grants[s] >= request[s] for s in order):
            factor = small / large
            target = {s: (v * factor if v * side > 0 else v) for s, v in target.items()}
        else:
            # The gross cap ran out. Selling what is held to make place for this step's increases would free
            # room that the next step hands out again: two stocks of one side then swap dollars for ever.
            # So take the increases back first; sell what is held only if it breaks the tolerance by itself.
            kept = sum(abs(level[s]) for s, v in target.items() if v * side > 0)
            share = (small - kept) / (large - kept) if kept < small else 0.0
            hold = small / kept if kept - small > p["neutral_tol"] * (kept + small) else 1.0
            factor = (kept * hold + (large - kept) * share) / large
            target = {s: (level[s] * hold + (v - level[s]) * share if v * side > 0 else v)
                      for s, v in target.items()}
    target = {s: v + 0.0 for s, v in target.items()}          # -0.0 -> 0.0
    info = {"clipped": clipped, "post_decrease": level, "requests": request,
            "increase_order": order, "grants": grants, "room_start": room_start,
            "room_left": room, "neutral_side_scaled": scaled_side, "neutral_factor": factor}
    return target, info


def allocate(net, current, limits, params=None):
    """
    Target dollars per stock. net / current / limits: dict[stock] -> usd (limits >= 0; a missing,
    NaN or negative limit counts as 0). Stocks are taken from net, then any extra from current
    (no net = target 0 = flatten). Sums run in that key order.
      (1) clip: |net| is clipped to the stock's limit (sign kept). This also forces a stock whose
          limit fell below its holding to shrink.
      (2) decreases are always allowed and cost no room: |target| < |current| on the same side,
          or target 0. A sign change goes to 0 first (that part is a decrease); the rest of the
          move, |target| on the new side, is an increase.
      (3) increases compete for room = gross_cap_usd - sum(|position after the decreases|)
          (never below 0). Order the stocks that increase by ascending |current| / limit (least
          allocated first, ties by stock name); each gets its full increase while room lasts, the
          stock where room runs short gets the remaining room, the rest get nothing.
      (4) if |long - short| > neutral_tol * gross, cut the larger side down to the smaller one.
          Every increase of (3) granted in full: all its stocks by the same factor smaller/larger.
          Room ran short: its increases of this step are taken back first (all by the same factor),
          and what was already held is sold (all by the same factor) only if it is more than
          neutral_tol out of balance by itself. Constant inputs therefore reach a fixed book; the
          room given back may stay unused. neutral_tol >= 1 turns this off (needed for unhedged
          long-only books).
    """
    return _allocate(net, current, limits, params)[0]


def orders(current, target, hour_usd_volume_now, params=None):
    """
    Dollars to trade now: usd = clip(target - current, -c, +c) with c = part_cap * hour_usd_volume_now
    (positive = buy). Returns [{'stock', 'usd'}] for the stocks in `target`, skipping zero orders;
    a missing / NaN volume gives c = 0 (no order). A part-filled move is finished on later steps.
    """
    p = with_defaults(params)
    out = []
    for s, tgt in target.items():
        vol = hour_usd_volume_now.get(s)
        cap = p["part_cap"] * vol if (vol is not None and vol >= 0) else 0.0
        usd = max(-cap, min(cap, tgt - current.get(s, 0.0)))
        if usd != 0:
            out.append({"stock": s, "usd": usd})
    return out


# ---------------------------------------------------------------------------------------------
# One decision step
# ---------------------------------------------------------------------------------------------
def step(state, inputs, params=None):
    """
    One decision minute. Returns (new_state, orders, log).
      state  : {'current': dict[stock] -> signed usd held (missing = 0), 'step': int (optional)}
      inputs : {'events', 'now_ts', 'hour_usd_volume_5d': dict[stock], 'hour_usd_volume_now': dict[stock],
                'stop_hit': dict[(source, stock)] -> bool (optional), 'kill_active': dict[stock] -> bool (optional)}
      params : overrides of DEFAULTS.
    new_state['current'] assumes each order fills in full at its dollar amount; a caller that marks
    to market or fills partly should overwrite it before the next step. `state` and `inputs` are
    not modified. log holds every stage (sig, desired, desired_after_risk, net, limits, alloc
    diagnostics, targets, orders, gross/long/short) and 'alloc_inputs', the exact arguments of
    allocate()/orders(), so a step can be replayed through the C++ core.
    """
    p = with_defaults(params)
    held = state.get("current", {})
    sig = decayed_signal(inputs["events"], inputs["now_ts"], p)
    desired = desired_from_signal(sig, p)
    safe = risk_overrides(desired, inputs.get("stop_hit"), inputs.get("kill_active"))
    net = net_by_stock(safe)
    limits = liquidity_limits(inputs["hour_usd_volume_5d"], p)
    # every known stock takes part, so a stock without a signal is unwound, not forgotten
    names = list(STOCKS) + [s for s in list(net) + list(held) if s not in STOCKS]
    names = list(dict.fromkeys(names))
    net_full = {s: net.get(s, 0.0) for s in names}
    cur_full = {s: held.get(s, 0.0) for s in names}
    targets, alloc_info = _allocate(net_full, cur_full, limits, p)
    vol_now = {s: inputs["hour_usd_volume_now"].get(s) for s in names}
    order_list = orders(cur_full, targets, vol_now, p)
    new_current = dict(cur_full)
    for o in order_list:
        s = o["stock"]
        full = targets[s] - cur_full[s]
        new_current[s] = targets[s] if o["usd"] == full else cur_full[s] + o["usd"]
    new_state = {"current": new_current, "step": state.get("step", 0) + 1, "ts": inputs["now_ts"]}
    long_ = sum(v for v in targets.values() if v > 0)
    short_ = sum(-v for v in targets.values() if v < 0)
    log = {"now_ts": inputs["now_ts"], "sig": sig, "desired": desired, "desired_after_risk": safe,
           "net": net_full, "limits": limits, "alloc": alloc_info, "targets": targets,
           "orders": order_list, "long": long_, "short": short_, "gross": long_ + short_,
           "alloc_inputs": {"net": net_full, "current": cur_full, "limits": limits,
                            "hour_usd_volume_now": vol_now}}
    return new_state, order_list, log
