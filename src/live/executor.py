"""
executor.py -- order-slicing executor for the live loop.

The live loop decides WHAT to trade (inventory manager -> {'stock', 'usd'} orders). This module decides
HOW to get it done without paying more than we should:

    execute(broker, stock, side, shares, params) -> result dict

`broker` is any object that follows contract K1 (src/live/broker.py): quotes(), positions(), cash(),
place_limit(), cancel(), open_orders(), fills_since().  FakeBroker and WebullBroker both fit.  This file
imports nothing from src.live.broker, so it can be tested on its own with a scripted fake.

THREE MODES  (params['mode'])
  'touch'          ONE marketable limit order at the far touch (BUY at the ask, SELL at the bid), left
                   working for `touch_wait_secs`, then cancelled.  The limit price is the price we saw on
                   arrival, so we can never pay more than that.  Anything unfilled is reported, not chased.
  'twap'           `twap_children` child limit orders spread evenly over `twap_minutes`.  Each child is
                   pegged at the touch (peg='near': BUY at the bid, SELL at the ask = join our own side;
                   peg='far': cross the spread).  Every `replace_secs` (default 1 minute) the unfilled
                   child is cancelled and re-pegged at the new touch.  Anything a slice did not fill rolls
                   into the next slice.  On the final tick the whole remainder is sent as a marketable
                   limit (`cross_at_end`, default True for twap) so the order finishes on time.
  'participation'  Every `replace_secs` the child size is p x recent traded volume (`participation`,
                   default 5%), up to `participation_minutes`.  Volume comes from params['volume_fn'], or
                   params['volume_per_min'], or (last resort, flagged in the notes) the displayed size at
                   the touch.  `cross_at_end` defaults to False here: staying under p matters more.

SAFETY RAILS (all modes)
  Quiet hours   Orders go out only inside the window (default 10:00-15:30 New York, start inclusive,
                end exclusive).  Outside it nothing is sent: status 'outside_window'.  A sliced run is
                clipped so it never works past the window end.  enforce_window=False switches this off.
                window_end_inclusive=True makes the end inclusive to the END OF THE NAMED MINUTE (15:30 means up
                to 15:30:59), so the live loop's last run at 15:30 can send.  Default False, so a plain
                execute() keeps the strict rule; the live loop turns it on (src/live/loop.py).
  Drift guard   If the touch we would pay (ask for BUY, bid for SELL) moves more than `max_drift_bps`
                AGAINST us from the arrival touch, all open children are cancelled and the run stops
                with status 'cancelled_drift' (what already filled stays filled).
  Clean exit    Whatever happens (including an exception in the broker), every order this run placed is
                cancelled before returning.  The function never leaves an order behind.

RESULT dict
  stock, side, mode, requested, filled, remaining, status, fills (list of K1 fill dicts for OUR orders),
  avg_price, fees, notional, arrival_bid/ask/mid/ts, slippage_bps (cost vs arrival mid, positive = we
  paid more / received less; fees not included), max_drift_bps, n_orders, notes (list of strings),
  error (None or text).
  status is one of: filled, partial, unfilled, cancelled_drift, outside_window, no_quote, empty, error.

CALENDAR  The window is time-of-day only.  It does NOT know weekends or holidays: the live loop decides
whether today is a trading day (the broker would also reject / never fill on a closed market).

TIME  Defaults are the wall clock (UTC) and time.sleep.  For tests and replays pass params['now_fn']
(returns a Timestamp) and params['sleep_fn'](seconds).  Broker timestamps are assumed to be on the same
clock as the broker's own quotes (the lookback for fills_since is taken from the arrival quote's 'ts').

Plain Python on purpose: small pure helpers on top, one small class that talks to the broker below.
"""
from __future__ import annotations

import math
import time

import pandas as pd

ET = "America/New_York"
VALID_MODES = ("touch", "twap", "participation")
VALID_PEGS = ("near", "far")

DEFAULTS = {
    "mode": "touch",
    # --- quiet hours (New York time) ---
    "enforce_window": True,
    "window_start": "10:00",
    "window_end": "15:30",
    "window_end_inclusive": False,   # True: the end minute is still open (15:30 -> through 15:30:59), see module docstring
    "tz": ET,
    # --- drift guard: cancel if the touch moves this many bps against us from arrival (None = off) ---
    "max_drift_bps": 15.0,
    # --- touch mode ---
    "touch_wait_secs": 30.0,
    # --- twap mode ---
    "twap_children": 5,
    "twap_minutes": 10.0,
    # --- participation mode ---
    "participation": 0.05,
    "participation_minutes": 30.0,
    "min_child_shares": 1,
    "max_child_shares": None,
    "volume_fn": None,          # volume_fn(stock, now_ts, lookback_secs) -> shares traded in that look-back
    "volume_per_min": None,     # fallback: a flat guess of shares traded per minute
    # --- shared by twap and participation ---
    "replace_secs": 60.0,       # cancel / replace the unfilled child this often
    "peg": "near",              # 'near' = join our own side of the touch, 'far' = cross the spread
    "cross_at_end": None,       # None -> True for twap, False for participation
    # --- plumbing ---
    "poll_secs": 5.0,           # how often to look for fills while waiting
    "max_quote_age_secs": None, # treat quotes older than this as unusable (None = do not check)
    "fills_lookback_secs": 3600.0,
    "now_fn": None,
    "sleep_fn": None,
}


# ============================================================================== pure helpers (no broker)
def _utc(ts) -> pd.Timestamp:
    """Any timestamp as a UTC-aware Timestamp (a naive one is taken to be UTC)."""
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def window_bounds(ts, params=None) -> tuple:
    """(start, end) of the quiet-hours window on the New York calendar day of `ts`, as UTC Timestamps.
    `end` is exclusive.  With window_end_inclusive the end is one minute after the named minute (15:30 -> 15:31)."""
    p = {**DEFAULTS, **(params or {})}
    day = _utc(ts).tz_convert(p["tz"]).strftime("%Y-%m-%d")
    start = pd.Timestamp(f"{day} {p['window_start']}", tz=p["tz"]).tz_convert("UTC")
    end = pd.Timestamp(f"{day} {p['window_end']}", tz=p["tz"]).tz_convert("UTC")
    if p["window_end_inclusive"]:
        end += pd.Timedelta(minutes=1)
    return start, end


def in_window(ts, params=None) -> bool:
    """True if `ts` is inside quiet hours: start <= ts < end (so 15:30:00 sharp is already outside, unless
    window_end_inclusive is set: then 15:30:00 to 15:30:59 are inside)."""
    start, end = window_bounds(ts, params)
    return start <= _utc(ts) < end


def good_quote(q) -> bool:
    """A quote we are willing to trade against: finite positive bid and ask, not crossed."""
    if not q:
        return False
    try:
        bid, ask = float(q["bid"]), float(q["ask"])
    except (KeyError, TypeError, ValueError):
        return False
    return math.isfinite(bid) and math.isfinite(ask) and bid > 0 and ask > 0 and ask >= bid


def limit_price(side: str, bid: float, ask: float, peg: str) -> float:
    """Limit price for a child order.  'far' = marketable (BUY at ask, SELL at bid); 'near' = rest on our
    own side (BUY at bid, SELL at ask)."""
    if peg == "far":
        price = ask if side == "BUY" else bid
    else:
        price = bid if side == "BUY" else ask
    return round(float(price), 4)


def adverse_drift_bps(side: str, arrival_bid: float, arrival_ask: float, bid: float, ask: float) -> float:
    """How far the touch we would PAY has moved against us since arrival, in bps (negative = in our favour).
    BUY pays the ask, so a rising ask is bad; SELL receives the bid, so a falling bid is bad."""
    if side == "BUY":
        return (ask / arrival_ask - 1.0) * 1e4
    return (1.0 - bid / arrival_bid) * 1e4


def slippage_bps(side: str, avg_price: float, arrival_mid: float) -> float:
    """Cost versus the arrival mid in bps: positive = worse than mid (paid more / received less)."""
    if side == "BUY":
        return (avg_price / arrival_mid - 1.0) * 1e4
    return (1.0 - avg_price / arrival_mid) * 1e4


def twap_target(total: int, n_slices: int, slice_index: int) -> int:
    """Shares that should be done by the END of slice `slice_index` (0-based): total x (i+1)/n, rounded up,
    so the last slice always reaches `total`."""
    i = min(max(int(slice_index), 0), n_slices - 1)
    return -((-total * (i + 1)) // n_slices)


def participation_child(remaining: int, volume: float, p: float, min_child: int = 1, max_child=None) -> int:
    """Child size = floor(p x recent volume), capped at max_child and at what is left.  A child smaller than
    min_child is skipped (0) unless it would finish the order."""
    size = int(math.floor(p * max(float(volume), 0.0)))
    if max_child:
        size = min(size, int(max_child))
    if size >= remaining:
        return int(remaining)
    return size if size >= min_child else 0


def summarize_fills(fills) -> tuple:
    """(shares, average price or None, fees) over a list of K1 fill dicts."""
    shares = sum(int(f["shares"]) for f in fills)
    fees = sum(float(f.get("fee", 0.0) or 0.0) for f in fills)
    if shares == 0:
        return 0, None, fees
    value = sum(int(f["shares"]) * float(f["price"]) for f in fills)
    return shares, value / shares, fees


def usd_to_trade(usd: float, quote: dict) -> tuple:
    """Turn an inventory order {'usd': +/-} into (side, whole shares) using the price we would pay (ask for
    buys, bid for sells).  Rounds DOWN so we never spend more than asked.  Returns (side, 0) if too small."""
    side = "BUY" if usd > 0 else "SELL"
    price = float(quote["ask"] if side == "BUY" else quote["bid"])
    return side, int(abs(usd) // price)


def _check_inputs(side, shares, p) -> tuple:
    """Validate and normalise (side, shares); raises ValueError on nonsense so bugs are loud."""
    side = str(side).upper()
    if side not in ("BUY", "SELL"):
        raise ValueError(f"side must be 'BUY' or 'SELL', got {side!r}")
    if float(shares) != int(shares) or int(shares) < 0:
        raise ValueError(f"shares must be a whole number >= 0, got {shares!r}")
    if p["mode"] not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {p['mode']!r}")
    if p["peg"] not in VALID_PEGS:
        raise ValueError(f"peg must be one of {VALID_PEGS}, got {p['peg']!r}")
    if p["mode"] == "twap" and int(p["twap_children"]) < 1:
        raise ValueError("twap_children must be >= 1")
    if p["mode"] == "participation" and not (0 < float(p["participation"]) <= 1):
        raise ValueError("participation must be in (0, 1]")
    return side, int(shares)


# ============================================================================== one run, talks to the broker
class _Run:
    """State of ONE execute() call.  Remaining shares are always worked out from the broker's fills (not
    from what we think we sent), so partial fills and cancel races cannot make us over- or under-trade."""

    def __init__(self, broker, stock, side, shares, p):
        self.broker, self.stock, self.side, self.shares, self.p = broker, stock, side, shares, p
        self.order_ids = []     # every order this run ever placed
        self.live = []          # the ones we believe are still working
        self.fills = []         # K1 fill dicts for OUR orders (rebuilt from the broker on every refresh)
        self.notes = []
        self.n_orders = 0
        self.max_drift = 0.0
        self.stop = None        # 'cancelled_drift' / 'error' when we ended early
        self.error = None
        self.arrival = None     # the first usable quote
        self.since = None       # look-back start for fills_since

    # ---- clock ----
    def now(self) -> pd.Timestamp:
        fn = self.p["now_fn"]
        return _utc(fn() if fn else pd.Timestamp.now(tz="UTC"))

    def sleep(self, secs: float):
        if secs <= 0:
            return
        fn = self.p["sleep_fn"]
        (fn or time.sleep)(secs)

    def wait(self, secs: float):
        """Wait up to `secs`, looking for fills every poll_secs; stop early once everything is filled."""
        end = self.now() + pd.Timedelta(seconds=secs)
        while True:
            left = (end - self.now()).total_seconds()
            if left <= 0:
                return
            self.sleep(min(float(self.p["poll_secs"]), left))
            self.refresh_fills()
            if self.remaining == 0:
                return

    # ---- reading the broker ----
    def get_quote(self):
        """A fresh usable quote for our stock, or None (with a note) if missing / crossed / too old."""
        q = (self.broker.quotes([self.stock]) or {}).get(self.stock)
        if not good_quote(q):
            self.notes.append(f"{self.now():%H:%M:%S} unusable quote: {q}")
            return None
        max_age = self.p["max_quote_age_secs"]
        if max_age is not None and q.get("ts") is not None:
            age = (self.now() - _utc(q["ts"])).total_seconds()
            if age > float(max_age):
                self.notes.append(f"{self.now():%H:%M:%S} stale quote ({age:.0f}s old)")
                return None
        return q

    def refresh_fills(self):
        """Re-read all fills for our orders from the broker (rebuilt each time, so nothing is double counted)."""
        mine = set(self.order_ids)
        rows = self.broker.fills_since(self.since) or []
        self.fills = sorted((dict(f) for f in rows if f.get("order_id") in mine), key=lambda f: str(f.get("ts")))

    @property
    def filled(self) -> int:
        return sum(int(f["shares"]) for f in self.fills)

    @property
    def remaining(self) -> int:
        return max(self.shares - self.filled, 0)

    def still_open(self) -> list:
        """Ids of our orders that the broker still shows as working."""
        mine = set(self.order_ids)
        return [o["order_id"] for o in (self.broker.open_orders() or []) if o.get("order_id") in mine]

    # ---- acting on the broker ----
    def place(self, shares: int, price: float, tag: str):
        oid = self.broker.place_limit(self.stock, self.side, int(shares), float(price), tag)
        self.order_ids.append(oid)
        self.live.append(oid)
        self.n_orders += 1

    def cancel_live(self):
        """Cancel every working child, then re-read fills (a cancel that returns False usually means the order
        filled just before).  If the broker still shows one of ours as open after a retry, stop loudly."""
        for oid in list(self.live):
            self.broker.cancel(oid)
        self.live = []
        self.refresh_fills()
        left = self.still_open()
        for oid in left:                                   # one retry
            self.broker.cancel(oid)
        self.refresh_fills()
        left = self.still_open()
        if left:
            raise RuntimeError(f"could not cancel orders {left}")

    # ---- the three modes ----
    def run_touch(self):
        bid, ask = float(self.arrival["bid"]), float(self.arrival["ask"])
        self.place(self.remaining, limit_price(self.side, bid, ask, "far"), "touch")
        self.wait(float(self.p["touch_wait_secs"]))
        self.cancel_live()
        q = self.get_quote()                               # report-only: the limit price already caps us
        if q:
            self.record_drift(q)

    def record_drift(self, q) -> float:
        d = adverse_drift_bps(self.side, float(self.arrival["bid"]), float(self.arrival["ask"]),
                              float(q["bid"]), float(q["ask"]))
        self.max_drift = max(self.max_drift, d)
        return d

    def recent_volume(self, q, secs: float) -> float:
        """Shares traded recently, for participation sizing (see module docstring for the fallbacks)."""
        fn = self.p["volume_fn"]
        if fn:
            return float(fn(self.stock, self.now(), secs))
        if self.p["volume_per_min"]:
            return float(self.p["volume_per_min"]) * secs / 60.0
        note = "participation: no volume_fn / volume_per_min, used the displayed touch size as a volume proxy"
        if note not in self.notes:
            self.notes.append(note)
        return float(q["ask_size"] if self.side == "BUY" else q["bid_size"])

    def run_sliced(self):
        """Shared tick loop of 'twap' and 'participation'."""
        p, mode = self.p, self.p["mode"]
        t_start = self.now()
        minutes = float(p["twap_minutes"] if mode == "twap" else p["participation_minutes"])
        t_end = t_start + pd.Timedelta(minutes=minutes)
        if p["enforce_window"]:
            t_end = min(t_end, window_bounds(t_start, p)[1])         # never work past the window end
        duration = max((t_end - t_start).total_seconds(), 1.0)
        n = int(p["twap_children"])
        tick = float(p["replace_secs"])
        cross_at_end = p["cross_at_end"] if p["cross_at_end"] is not None else (mode == "twap")

        while self.remaining > 0:
            now = self.now()
            if now >= t_end:
                break
            q = self.get_quote()
            if q is None:                                  # bad tick: skip it, try again next tick
                self.wait(min(tick, (t_end - now).total_seconds()))
                continue
            bid, ask = float(q["bid"]), float(q["ask"])

            # drift guard: touch ran away from us -> pull everything and stop
            drift = self.record_drift(q)
            limit = p["max_drift_bps"]
            if limit is not None and drift > float(limit):
                self.cancel_live()
                self.stop = "cancelled_drift"
                self.notes.append(f"drift {drift:.1f} bps > {float(limit):.1f} bps at {now:%H:%M:%S}: cancelled")
                return

            self.cancel_live()                              # cancel / replace the unfilled child
            if self.remaining == 0:
                break

            last_tick = (t_end - now).total_seconds() <= tick
            cross = last_tick and cross_at_end
            if mode == "twap":
                slice_len = duration / n
                i = int((now - t_start).total_seconds() // slice_len)
                size = min(self.remaining, twap_target(self.shares, n, i) - self.filled)
            else:
                vol = self.recent_volume(q, tick)
                size = participation_child(self.remaining, vol, float(p["participation"]),
                                           int(p["min_child_shares"]), p["max_child_shares"])
            if cross:
                size = self.remaining                       # final tick: sweep what is left
            if size > 0:
                self.place(size, limit_price(self.side, bid, ask, "far" if cross else p["peg"]), mode)
            self.wait(min(tick, max((t_end - now).total_seconds(), 0.0)))
        self.cancel_live()

    # ---- the whole call ----
    def go(self, mode):
        t0 = self.now()
        if self.shares == 0:
            return "empty"
        if self.p["enforce_window"] and not in_window(t0, self.p):
            self.notes.append(f"{t0.tz_convert(self.p['tz']):%H:%M} is outside {self.p['window_start']}-"
                              f"{self.p['window_end']} {self.p['tz']}: nothing sent")
            return "outside_window"
        self.arrival = self.get_quote()
        if self.arrival is None:
            return "no_quote"
        q_ts = self.arrival.get("ts")
        base = _utc(q_ts) if q_ts is not None else t0
        self.since = base - pd.Timedelta(seconds=float(self.p["fills_lookback_secs"]))
        if mode == "touch":
            self.run_touch()
        else:
            self.run_sliced()
        return None

    def cleanup(self):
        """Last line of defence: nothing we placed may stay working.  Never raises."""
        try:
            for oid in self.still_open():
                self.broker.cancel(oid)
            self.refresh_fills()
            left = self.still_open()
            if left:
                self.notes.append(f"WARNING: orders still open after cleanup: {left}")
        except Exception as e:
            self.notes.append(f"WARNING: cleanup failed ({type(e).__name__}: {e}); check open orders by hand")


# ============================================================================== public entry points
def execute(broker, stock, side, shares, params=None) -> dict:
    """Work `shares` of `stock` (side 'BUY'/'SELL') through `broker` using params['mode'].
    See the module docstring for modes, safety rails and the result dict."""
    p = {**DEFAULTS, **(params or {})}
    side, shares = _check_inputs(side, shares, p)
    run = _Run(broker, stock, side, shares, p)

    early = None
    try:
        early = run.go(p["mode"])
    except Exception as e:                                  # report it, but only after cleaning up
        run.stop, run.error = "error", f"{type(e).__name__}: {e}"
    finally:
        if run.order_ids:
            run.cleanup()

    if early:
        status = early
    elif run.filled >= shares:
        status = "filled"
    elif run.stop:
        status = run.stop
    else:
        status = "partial" if run.filled > 0 else "unfilled"
    if run.filled > shares:
        run.notes.append(f"WARNING: filled {run.filled} > requested {shares}")

    n_filled, avg, fees = summarize_fills(run.fills)
    arr = run.arrival or {}
    arr_mid = (float(arr["bid"]) + float(arr["ask"])) / 2.0 if arr else None
    return {
        "stock": stock, "side": side, "mode": p["mode"],
        "requested": shares, "filled": n_filled, "remaining": max(shares - n_filled, 0),
        "status": status, "fills": run.fills,
        "avg_price": avg, "fees": fees, "notional": (avg * n_filled) if avg is not None else 0.0,
        "arrival_bid": arr.get("bid"), "arrival_ask": arr.get("ask"), "arrival_mid": arr_mid,
        "arrival_ts": arr.get("ts"),
        "slippage_bps": slippage_bps(side, avg, arr_mid) if (avg is not None and arr_mid) else None,
        "max_drift_bps": run.max_drift, "n_orders": run.n_orders,
        "notes": run.notes, "error": run.error,
    }


def execute_orders(broker, orders, params=None) -> list:
    """Run inventory orders [{'stock', 'usd'}] ONE AFTER ANOTHER, sells first (they free cash), and return the
    list of result dicts.  Sizing uses a fresh quote per stock.  Sequential on purpose (simple): a twap of
    10 minutes per stock adds up, so the live loop may call execute() from threads instead."""
    results = []
    for o in sorted(orders, key=lambda o: o["usd"] > 0):              # False (sells) sorts before True (buys)
        stock = o["stock"]
        q = (broker.quotes([stock]) or {}).get(stock)
        if not good_quote(q):
            results.append({"stock": stock, "status": "no_quote", "requested": 0, "filled": 0,
                            "notes": [f"unusable quote: {q}"]})
            continue
        side, shares = usd_to_trade(o["usd"], q)
        results.append(execute(broker, stock, side, shares, params))
    return results
