"""
backtest.py -- minute-bar backtest of the v2 inventory + intraday strategy.   (job inventory_backtest)

WHAT IT DOES
  Replays src/bot/inventory.step (the real decision core, never copied) at 12 decision minutes per session,
  10:00, 10:30 ... 15:30 ET (6 on the 13:00 early closes: 10:00 ... 12:30), on the Databento minute bars:

    1. state    shares held per stock; current dollars = shares x the LAST CLOSE STRICTLY BEFORE the decision minute
    2. inputs   events of contract C3 (only info_ts < decision minute count), the stock's trailing-5-session $ volume
                of this clock hour (src.mft.data), the kill switch (src.mft.kill_switch) and, if switched on,
                the k_stop stop (below)
    3. step     inv.step(...) -> dollar orders (capped at part_cap x this hour's $ volume)
    4. fill     each order is filled at the CLOSE of the first minute bar at or after the decision minute (the bar of
                the decision minute itself in normal trading, so about one minute of delay), if that bar is within
                MAX_FILL_WAIT minutes; otherwise there is no fill this step. Shares = order dollars / last close
                before the decision (a full flatten sells exactly the shares held). Fractional shares.
    5. cost     fee 1 bp + half-spread(stock, half hour) + 0.7 x sigma_daily_20 x sqrt(dollars / DAY volume) x 1e4 bp
                (src.mft.costs, evaluated once per decision step in the Market; the self-test checks that a fill costs
                what cost_parts says). The orders of one session in one stock and one direction are one parent order: a
                later slice pays what it adds to the impact of the day's total (costs.impact_bps)
    6. mark     equity is marked to the last close EVERY minute: P&L(t) = sum over stocks of shares held after the
                previous minute x (close(t) - close(t-1)); prices are forward-filled through minutes without a trade
                and across the night, so the overnight gap is earned on the first print of the next session.
    7. carry    short borrow 0.5% a year on the short market value (the v1 rate, src.lib.costs), per calendar day;
                cash dividends (data/corporate_actions.csv, ex-date) are received on longs and paid on shorts,
                because the Databento prices are not adjusted for them.

  Nothing is forced flat at the close: signals decay over sessions, so positions are carried overnight.
  The book starts flat on the first session of the period. Events from before the period are visible (they were public).

THE STOP (k_stop)
  stop_hit[(source, stock)] is True once the stock has moved AGAINST that source's signal by more than k_stop daily
  sigmas (sigma_daily_20, known before the day) since the source's newest event was first seen (reference = the last
  close before the first decision at or after the event); it stays on until the source publishes a newer event for
  that stock. While on, that (source, stock) wants 0 dollars (risk_overrides), the other sources are unaffected.
  Cash dividends that went ex since the reference are added back to the price (here and in the exit tools below): the
  ex-date drop is cash received, not a price move.

THE D58 EXIT TOOLS (run(..., e1=, e2=, e3=); ALL OFF by default: with all three off the run is bit-for-bit the run without them)
  Same mechanism as the k_stop stop: a tool switches a (source, stock) to "wants 0" through inventory.step's
  stop_hit input (E1, E3 and the second E2 tier), or halves it (first E2 tier: the (source, stock) events enter
  inventory.step with strength x 0.5, so the desired dollars are halved before the net/limits/allocation chain).
  Nothing bypasses inventory.step. Every tool is sticky until the source publishes a newer event for that stock
  (then the reference price is re-set and the tools are re-armed), exactly like the stop. k_stop stays as it was
  and works next to the tools.
  Common definitions (all past-only, at the decision minute):
    reference price  ref = last close before the first decision at or after the source's newest event (same as the stop)
    side             sign of the (source, stock) decayed signal at this decision
    gain             side x (mark / ref - 1), mark = last close strictly before the decision minute + dividends since ref
    horizon H_src    EXIT_HORIZON_SESSIONS[source], the v1 plan's hold in sessions (median of planned_exit - info_ts on the
                     C3 table: A 7, B_live 21, C20 21, weekly 5); a fixed design number, not an outcome
    sigma_h          sigma_daily_20 (known before the day, src.mft.data) x sqrt(H_src)
  E1 fair-value take-profit  e1 = True (or a multiplier m > 0, default 1):  exit once   gain >= m x strength x sigma_h
        strength = |strength| of the newest event (the sleeve's own size, in base units: z capped at 2; 1.0 for C20).
        "Expected move over the horizon" = one sigma_h, scaled by how strongly the signal speaks.
  E2 tiered stop             e2 = True (or x > 0, or (a, b)):  first tier   gain <= -a x sigma_h  -> halve the source's position
        (a = 1, b = 2 by default; a number x gives (x, 2x)); second tier  gain <= -b x sigma_h -> exit the rest. Needs a < b.
        Halving acts on the decayed z, so with theta > 0 the theta gate sees the halved z (a z in [theta, 2 theta) drops to 0
        at the first tier; the default theta = 0 is exact).
        The first tier lies at a x sqrt(H_src) = 2.2 (weekly), 2.6 (A), 4.6 (B_live, C20) daily sigmas. A k_stop of 1.5 or 2 fires
        first and wants 0 already, so there E2 changes nothing (run() warns); with k_stop 3 it acts for A and weekly only.
  E3 time stop               e3 = True (or N > 0 sessions, default 3):  exit once the newest event is N sessions old
        (inventory.session_position clock), instead of waiting for the decay (inventory has no planned exit).
  run() returns res["exits"] (the settings) and res["exit_events"] = [(step, source, stock, tool)] for every first firing,
  tool in {"E1", "E2a", "E2b", "E3"}; diag["exits_on"] counts the (source, stock) pairs switched off or halved per step.
  Nothing is added to the result dict (or to summarize()) when all three are off.

NO LOOK-AHEAD
  signals: info_ts < decision minute (inventory.decayed_signal). Prices for sizing and stops: strictly before the
  decision minute. Hourly volume, sigma_daily_20, half-spreads and the venue share: past sessions only (src.mft.data,
  src.mft.costs). Kill windows: announce time <= decision < clear time (src.mft.kill_switch). The only prices from
  the decision minute onward are the FILL prices, which is what the strategy would really get.

USAGE (project root)
  python -m src.mft.backtest --selftest                     # accounting identity, cost formula, look-ahead checks
  python -m src.mft.backtest --start 2024-01-02 --end 2024-03-29 [--variant hedged] [--theta 0.25] [--tier 0.05] ...
Outputs of the full study: src/mft/walkforward.py -> sandbox/mft/backtest/.
"""
import src  # noqa: F401  (first import in every process: memory guard)

import argparse
import functools
import hashlib
import inspect
import math
import sys
import time
import warnings
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

from src.bot import inventory as inv
from src.mft import costs, data, events as mft_events, kill_switch

ROOT = data.ROOT
OUT_DIR = ROOT / "sandbox" / "mft" / "backtest"
DIVIDENDS = ROOT / "data" / "corporate_actions.csv"
STOCKS = inv.STOCKS                                   # ('MGM', 'WYNN', 'RRR', 'BYD'); column order of every array
SOURCES = ("A", "B_live", "C20", "weekly")            # the sources inventory.DEFAULTS has a half-life for
OPEN_MIN = 570                                        # 09:30 ET in minutes after midnight
FIRST_STEP, STEP_EVERY = 10 * 60, 30                  # first decision 10:00, then every 30 minutes
LAST_STEP, EARLY_LAST_STEP = 15 * 60 + 30, 12 * 60 + 30   # last decision 15:30 (12:30 on 13:00 early closes)
MAX_FILL_WAIT = 5                                     # minutes: no bar within 5 minutes -> no fill this step
BORROW_ANNUAL = 0.005                                 # = src.lib.costs.CostModel().borrow_annual (the v1 rate)
DEV = ("2018-05-01", "2024-12-31")                    # development sample (decision D20)
TEST = ("2025-01-01", "2026-09-30")                   # v2 test: shown next to the v1 holdout
SPLIT_NAMES = ("MGM", "WYNN", "RRR", "BYD")
# D58 exit tools: the v1 plan's hold per source in sessions (median planned_exit - info_ts on the C3 table; the test
# tests/test_mft_exit_tools.py re-derives it). A source without an entry falls back to its tau_sessions half-life.
EXIT_HORIZON_SESSIONS = {"A": 7.0, "B_live": 21.0, "C20": 21.0, "weekly": 5.0}
# the source files that decide what a run returns
ENGINE_SOURCES = ("src/mft/backtest.py", "src/mft/costs.py", "src/mft/data.py", "src/mft/events.py", "src/mft/kill_switch.py",
                  "src/bot/inventory.py", "src/lib/calendar.py")


# ------------------------------------------------------------------------------------------------
# What a saved result depends on
# ------------------------------------------------------------------------------------------------
_STAMP = {}


def file_hash(path) -> str:
    """Hash of a file's CONTENT (a copied but equal file keeps it); 'missing' if there is no such file."""
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "missing"


def engine_stamp(*more) -> str:
    """A short text that changes when anything a run's numbers come from changes: the engine's source files and the data
    files (minute bars, events, kill windows, dividends, half-spreads). `more` = further files, or functions / classes of the
    caller, that also decide the result. Studies save it with every result and compute again when it differs.
    Taken once per process, because the process also keeps the code and the data it started with."""
    if "engine" not in _STAMP:
        kill = []
        if all((data.RAW_DIR / f"{s}.parquet").exists() for s in STOCKS):
            end = data.sessions()["date"].iloc[-1] + pd.Timedelta(days=1)
            for w in map(kill_switch.windows, STOCKS):            # a window flipped by hand after the last bar changes nothing
                kill.append(w[w.start_et.dt.tz_localize(None) < end].to_csv())
        files = [ROOT / f for f in ENGINE_SOURCES] + [data._MARKER]
        files += [data.CACHE_DIR / f"{k}_{s}.parquet" for s in STOCKS for k in ("minutes", "hourly", "daily")]
        files += [mft_events.OUT_FILE, DIVIDENDS]
        files += [costs.TABLES / f"liquidity_{n}.csv" for n in ("daily_detail", "fullday_profile", "holdout_summary")]
        _STAMP["engine"] = " ".join([*kill, *(file_hash(f) for f in files)])
    for m in more:
        if m not in _STAMP:
            _STAMP[m] = file_hash(m) if isinstance(m, (str, Path)) else inspect.getsource(m)
    return hashlib.sha256("\n".join(_STAMP[k] for k in ("engine", *more)).encode()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------
# The minute grid and the per-step inputs that do not depend on the strategy parameters
# ------------------------------------------------------------------------------------------------
_FULL = {}


def _full_grid():
    """All sessions' minutes in one line. minute index = session offset + (minute of day - 570). Per stock: the bar
    closes on that grid (NaN = no trade that minute) and the forward-filled close ('mark'). Built once per process."""
    if _FULL:
        return _FULL
    sess = data.sessions()
    close_min = sess["close_min"].to_numpy(dtype=np.int64)
    length = close_min - OPEN_MIN
    offs = np.concatenate([[0], np.cumsum(length)]).astype(np.int64)
    day = ((sess["date"] - data.EPOCH).dt.days).to_numpy(dtype=np.int64)
    n_min = int(offs[-1])
    close, mark = {}, {}
    for s in STOCKS:
        m = data.load_minutes(s)
        local = m["ts"].dt.tz_localize(None)                          # New York wall clock
        d = ((local.dt.normalize() - data.EPOCH).dt.days).to_numpy(dtype=np.int64)
        mod = (local.dt.hour * 60 + local.dt.minute).to_numpy(dtype=np.int64)
        si = np.minimum(np.searchsorted(day, d), len(day) - 1)
        ok = (day[si] == d) & (mod >= OPEN_MIN) & (mod < close_min[si])
        arr = np.full(n_min, np.nan)
        arr[offs[si[ok]] + (mod[ok] - OPEN_MIN)] = m["close"].to_numpy(dtype=float)[ok]
        close[s] = arr
        mark[s] = pd.Series(arr).ffill().to_numpy()                   # last trade price, carried through quiet minutes
    _FULL.update(sess=sess, close_min=close_min, length=length, offs=offs, day=day, n_min=n_min, close=close, mark=mark)
    return _FULL


def decision_minutes(close_min: int) -> list:
    """Decision minutes (after midnight, ET) of one session: 600, 630 ... 930; a 13:00 close stops at 750."""
    last = EARLY_LAST_STEP if close_min < 960 else LAST_STEP
    return list(range(FIRST_STEP, last + 1, STEP_EVERY))


class Market:
    """
    Everything the strategy loop needs for the sessions in [start, end], computed once and shared by every
    parameter set: the minute-grid slice, and for each decision step k and stock j the numbers below (arrays
    n_steps x 4 in STOCKS order). All of them are past-only except fill_*, which are the prices the order gets.

      mark_before  last close strictly before the decision minute         vol_now   $ volume of this clock hour, 5-session mean
      vol_avg      mean of the 7 clock hours of that number               half_bps  half-spread of the half hour
      vol_day      $ volume of a whole session, 5-session mean (impact)
      sigma_cost   sigma_daily_20 for the impact term (NaN -> fallback)   sigma_stop  sigma_daily_20 (NaN stays NaN)
      kill         kill switch active at the decision minute             fill_idx  minute (relative to the slice) of the fill bar, -1 = none
      fill_px      close of the fill bar
    and per session:  paid = dividends per share gone ex since the first session (n_sess x 4; the file is read when first needed)
    """

    def __init__(self, start, end):
        g = _full_grid()
        sess = g["sess"]
        dates = sess["date"].to_numpy()
        s0 = int(np.searchsorted(dates, np.datetime64(pd.Timestamp(start)), side="left"))
        s1 = int(np.searchsorted(dates, np.datetime64(pd.Timestamp(end)), side="right"))
        if s1 <= s0:
            raise ValueError(f"no sessions between {start} and {end}")
        self.start, self.end = str(pd.Timestamp(start).date()), str(pd.Timestamp(end).date())
        self.s0, self.s1 = s0, s1
        self.base = int(g["offs"][s0])
        self.n_min = int(g["offs"][s1]) - self.base
        self.sess_dates = pd.DatetimeIndex(sess["date"].iloc[s0:s1])
        self.sess_offs = (g["offs"][s0:s1] - self.base).astype(np.int64)      # first minute of each session (relative)
        self.sess_len = g["length"][s0:s1].astype(np.int64)
        self.sess_close_min = g["close_min"][s0:s1]
        self.n_sess = s1 - s0
        # marks of the slice, with one extra leading value = the close before the slice (index -1)
        lo = max(self.base - 1, 0)
        self.mark = np.column_stack([g["mark"][s][lo:self.base + self.n_min] for s in STOCKS])
        if self.base == 0:
            self.mark = np.vstack([np.full((1, 4), np.nan), self.mark])
        # ---- decision steps
        step_sess, step_min = [], []
        for i in range(self.n_sess):
            for mnt in decision_minutes(int(self.sess_close_min[i])):
                step_sess.append(i)
                step_min.append(mnt)
        self.step_sess = np.array(step_sess, dtype=np.int64)
        self.step_min = np.array(step_min, dtype=np.int64)
        self.n_steps = len(step_sess)
        self.step_g = self.sess_offs[self.step_sess] + (self.step_min - OPEN_MIN)    # relative minute of the decision
        gabs = self.step_g + self.base                                               # absolute (grid) minute
        stamps = self.sess_dates[self.step_sess] + pd.to_timedelta(self.step_min, unit="m")
        self.step_ts = stamps.tz_localize(data.NY)                                   # DatetimeIndex, New York
        day_ord = g["day"][s0:s1][self.step_sess]
        n = self.n_steps
        self.mark_before = np.full((n, 4), np.nan)
        self.fill_idx = np.full((n, 4), -1, dtype=np.int64)
        self.fill_px = np.full((n, 4), np.nan)
        self.vol_now = np.full((n, 4), np.nan)
        self.vol_avg = np.full((n, 4), np.nan)
        self.vol_day = np.full((n, 4), np.nan)
        self.half_bps = np.full((n, 4), np.nan)
        self.sigma_cost = np.full((n, 4), np.nan)
        self.sigma_stop = np.full((n, 4), np.nan)
        self.kill = np.zeros((n, 4), dtype=bool)
        n_total = g["n_min"]
        sess_end_abs = g["offs"][s0 + 1:s1 + 1][self.step_sess]                      # first minute after the session
        hours = np.clip(self.step_min // 60, data.HOURS[0], data.HOURS[-1]) - data.HOURS[0]
        sess_date_of_step = self.sess_dates[self.step_sess]
        for j, s in enumerate(STOCKS):
            self.mark_before[:, j] = g["mark"][s][gabs - 1]
            has = ~np.isnan(g["close"][s])
            nxt = np.where(has, np.arange(n_total), n_total)
            nxt = np.minimum.accumulate(nxt[::-1])[::-1]                              # first trade at or after each minute
            fj = nxt[gabs]
            ok = (fj < n_total) & (fj - gabs <= MAX_FILL_WAIT) & (fj < sess_end_abs)
            self.fill_idx[:, j] = np.where(ok, fj - self.base, -1)
            self.fill_px[:, j] = np.where(ok, g["close"][s][np.minimum(fj, n_total - 1)], np.nan)
            hv = data.hour_volume_frame(s)
            pos = hv.index.get_indexer(sess_date_of_step)
            if (pos < 0).any():
                raise RuntimeError(f"hour_volume_frame({s}) misses some sessions")
            arr = hv.to_numpy(dtype=float)
            self.vol_now[:, j] = arr[pos, hours]
            self.vol_avg[:, j] = arr.mean(axis=1)[pos]
            self.vol_day[:, j] = data.day_volume_series(s).to_numpy(dtype=float)[pos]
            bps = costs.cost_bps_array(s, self.step_ts, np.zeros(n), np.ones(n))      # fee + half-spread + 0 impact
            self.half_bps[:, j] = bps - costs.FEE_BPS
            self.sigma_cost[:, j] = costs.sigma_array(s, day_ord)
            self.sigma_stop[:, j] = data.sigma_at_days(s, day_ord)
            self.kill[:, j] = kill_switch.active_mask(s, self.step_ts)
        self.step_ts_list = list(self.step_ts)                                       # Timestamps for inv.step
        self.step_ns = self.step_ts.tz_convert("UTC").as_unit("ns").asi8
        self.stock_index = {s: j for j, s in enumerate(STOCKS)}

    @functools.cached_property
    def paid(self):
        """Cash dividends per share gone ex after the first session, up to and including each session. Known before the open:
        a stock trades ex-dividend from the first minute of its ex-date."""
        out = np.zeros((self.n_sess, 4))
        d = _dividends()
        d = d[(d["date"] > self.sess_dates[0]) & (d["date"] <= self.sess_dates[-1])]
        for dt, tk, amt in zip(d["date"], d["ticker"], d["dividend"]):
            out[int(self.sess_dates.searchsorted(dt, side="left")):, self.stock_index[tk]] += float(amt)
        return out


_orig_session_position = inv.session_position
_POS_CACHE = {}


def _cached_session_position(ts):
    """inventory.session_position with a memo for the scalar-Timestamp calls decayed_signal makes. The function is pure
    (same timestamp -> same position) and every configuration of the grid asks for the same ~24,000 decision times, so
    the answer is computed once instead of ~150 times. Arrays go to the original function unchanged."""
    if isinstance(ts, pd.Timestamp):
        v = _POS_CACHE.get(ts.value)
        if v is None:
            v = _POS_CACHE[ts.value] = _orig_session_position(ts)
        return v
    return _orig_session_position(ts)


def use_position_cache(on=True):
    """Speed switch (default on in run()). The self-test checks that the cached and the original function agree."""
    inv.session_position = _cached_session_position if on else _orig_session_position


def load_prepared(variant: str):
    """C3 events of one variant (hedged / unhedged), the four sources inventory has a half-life for, cut per
    (source, stock) for fast repeated decayed_signal calls."""
    ev = mft_events.load_events(variant=variant, sources=list(SOURCES))
    return inv.prepare_events(ev)


# ------------------------------------------------------------------------------------------------
# One parameter set over one Market
# ------------------------------------------------------------------------------------------------
def _stop_flags(prepared, sig, now_ns, marks, sigma_today, k_stop, state, paid=None):
    """stop_hit[(source, stock)]: the stock moved AGAINST the source's signal by more than k_stop daily sigmas since the
    source's newest event was first seen. Stays on until the source publishes a newer event for that stock.
    paid = {stock: dividends per share gone ex so far}: what went ex since the reference is added back to the mark."""
    hit = {}
    for key, (ns, _pos, _signed) in prepared.groups.items():
        k = int(np.searchsorted(ns, now_ns, side="left"))
        if k == 0:
            continue
        stock = key[1]
        st, div = state.get(key), (paid or {}).get(stock, 0.0)
        if st is None or st["event_ns"] != int(ns[k - 1]):          # a newer event: new reference price, stop re-armed
            st = state[key] = {"event_ns": int(ns[k - 1]), "ref": marks[stock], "div": div, "hit": False}
        side = float(np.sign(sig.get(key, 0.0)))
        mark, sg = marks[stock] + (div - st["div"]), sigma_today[stock]
        if not st["hit"] and side != 0 and np.isfinite(mark) and np.isfinite(st["ref"]) and np.isfinite(sg):
            st["hit"] = bool(side * (mark / st["ref"] - 1.0) < -k_stop * sg)
        hit[key] = st["hit"]
    return hit


def _exit_config(e1=False, e2=False, e3=False):
    """Normalise the D58 exit-tool switches. Returns None when all are off, else a dict with e1 (multiplier or None),
    e2 ((a, b) or None) and e3 (sessions or None)."""
    def num(v, name):
        if v is None or v is False:
            return None
        if v is True:
            return True
        if isinstance(v, (int, float, np.integer, np.floating)):
            if not (math.isfinite(float(v)) and float(v) >= 0):
                raise ValueError(f"{name} must be a finite number >= 0, got {v!r}")
            return float(v) if float(v) > 0 else None             # 0 = off
        return v
    c1, c2, c3 = num(e1, "e1"), num(e2, "e2"), num(e3, "e3")
    out = {"e1": None, "e2": None, "e3": None}
    if c1 is not None:
        out["e1"] = 1.0 if c1 is True else float(c1)
    if c2 is not None:
        if c2 is True:
            out["e2"] = (1.0, 2.0)
        elif isinstance(c2, (tuple, list)):
            a, b = float(c2[0]), float(c2[1])
            if not (0 < a < b):
                raise ValueError(f"e2 tiers need 0 < a < b, got {c2!r}")
            out["e2"] = (a, b)
        else:
            out["e2"] = (float(c2), 2.0 * float(c2))
    if c3 is not None:
        out["e3"] = 3.0 if c3 is True else float(c3)
    return None if all(v is None for v in out.values()) else out


def e2_never_acts(first_tier, k_stop) -> bool:
    """True if the k_stop stop closes every source before E2's first tier (first_tier x sqrt(H) daily sigmas) is reached."""
    return all(first_tier * math.sqrt(h) > k_stop for h in EXIT_HORIZON_SESSIONS.values())


def _exit_flags(prepared, sig, now_ns, now_pos, marks, sigma_today, cfg, state, tau, paid=None):
    """D58 exit tools for one decision. Returns (hit, half, fired):
      hit    {(source, stock): True} where E1, the second E2 tier or E3 has fired (sticky until a newer event)
      half   {(source, stock): 0.5} where only the first E2 tier has fired
      fired  [(source, stock, tool)] for the tools that switched on at THIS decision
    state[(source, stock)] holds the newest event's ns, its reference price and the sticky flags. Everything here uses the
    marks strictly before the decision minute, sigma_daily_20 known before the day and events with info_ts < now.
    paid = dividends per share gone ex so far, added back to the mark as in _stop_flags."""
    hit, half, fired = {}, {}, []
    e1, e2, e3 = cfg["e1"], cfg["e2"], cfg["e3"]
    # E1 reads the UNSCALED strengths: a sizing view (sandbox/mft/sizing ScaledEvents) multiplies prepared.groups by
    # b x ADV / base_usd, which must not move E1's threshold. A plain PreparedEvents has no raw_groups: same object.
    groups = prepared.raw_groups if hasattr(prepared, "raw_groups") else prepared.groups
    for key, (ns, pos, signed) in groups.items():
        k = int(np.searchsorted(ns, now_ns, side="left"))
        if k == 0:
            continue
        source, stock = key
        st, div = state.get(key), (paid or {}).get(stock, 0.0)
        if st is None or st["event_ns"] != int(ns[k - 1]):          # a newer event: new reference, tools re-armed
            st = state[key] = {"event_ns": int(ns[k - 1]), "ref": marks[stock], "div": div,
                               "E1": False, "E2a": False, "E2b": False, "E3": False}
        mark, sg = marks[stock] + (div - st["div"]), sigma_today[stock]
        side = float(np.sign(sig.get(key, 0.0)))
        new = []
        if side != 0 and np.isfinite(mark) and np.isfinite(st["ref"]) and np.isfinite(sg):
            sig_h = sg * math.sqrt(EXIT_HORIZON_SESSIONS.get(source, float(tau.get(source, 5.0))))
            gain = side * (mark / st["ref"] - 1.0)
            if e1 is not None and not st["E1"] and gain >= e1 * abs(float(signed[k - 1])) * sig_h:
                st["E1"] = True
                new.append("E1")
            if e2 is not None:
                if not st["E2a"] and gain <= -e2[0] * sig_h:
                    st["E2a"] = True
                    new.append("E2a")
                if not st["E2b"] and gain <= -e2[1] * sig_h:
                    st["E2b"] = True
                    new.append("E2b")
        if e3 is not None and not st["E3"] and now_pos - float(pos[k - 1]) >= e3:
            st["E3"] = True
            new.append("E3")
        fired.extend((source, stock, t) for t in new)
        if st["E1"] or st["E2b"] or st["E3"]:
            hit[key] = True
        elif st["E2a"]:
            half[key] = 0.5
    return hit, half, fired


class _ScaledEvents(inv.PreparedEvents):
    """A PreparedEvents view whose (source, stock) groups in `factors` have their signed strengths multiplied (the first
    E2 tier halves a source's position this way, through the normal inventory.step chain). Built per step; the scaled
    arrays are memoised in `cache`. The base object is never modified.
    The memo holds a strong reference to the source array and is used only when that array IS the one now in the base
    (identity, not id()): an id() of a freed array can be reused by a new one (a sizing view rebuilds its arrays every
    session), which used to serve a stale scaled array."""

    def __init__(self, base, factors, cache):
        self.groups = {}
        for key, g in base.groups.items():
            f = factors.get(key)
            if f is None:
                self.groups[key] = g
            else:
                ck = (key, f)
                hit = cache.get(ck)
                if hit is None or hit[0] is not g[2]:
                    hit = cache[ck] = (g[2], (g[0], g[1], g[2] * f))
                self.groups[key] = hit[1]


def _binding_flags(log, orders):
    """Which rules bound in one step (same definitions as the live loop's log):
    limit_cut   per stock: the net target was clipped down to the stock's liquidity limit
    room_short  the gross cap left less room than the increases asked for
    tie         serving the MOST allocated stock first would have split the room differently, i.e. the
                'least allocated first' rule decided who got cut (needs two or more stocks asking to grow)
    neutral     0 none, 1 the long side was scaled down, 2 the short side
    capped      per stock: the order was cut by the participation cap (part_cap x hour volume)"""
    alloc, net, tgt = log["alloc"], log["net"], log["targets"]
    cur = log["alloc_inputs"]["current"]
    req, grants = alloc["requests"], alloc["grants"]
    short_of = [s for s in req if grants.get(s, 0.0) < req[s]]
    tie = False
    if short_of and len(req) >= 2:
        room, alt = max(alloc["room_start"], 0.0), {}
        for s in reversed(alloc["increase_order"]):
            alt[s] = min(req[s], room)
            room -= alt[s]
        tie = any(abs(alt[s] - grants[s]) > 1e-9 for s in req)
    done = {o["stock"]: o["usd"] for o in orders}
    limit_cut = {s: bool(net[s] == net[s] and alloc["clipped"][s] != net[s]) for s in net}
    capped = {s: bool(abs(usd) < abs(tgt[s] - cur[s]) - 1e-9) for s, usd in done.items()}
    side = alloc["neutral_side_scaled"]
    return limit_cut, bool(short_of), tie, (1 if side == "long" else 2 if side == "short" else 0), capped, len(req)


def run(mkt: Market, prepared, params=None, variant="hedged", use_kill=True, use_stops=True,
        limit_volume="hour", record_parity=False, tag="", min_order_usd=0.0, e1=False, e2=False, e3=False) -> dict:
    """
    Replay one parameter set over the sessions of `mkt`. params = overrides of inventory.DEFAULTS
    (tier, part_cap, theta, k_stop, tau_sessions, gross_cap_usd, ...). variant 'unhedged' (MGM + WYNN only) turns the
    long/short balance rule off (a long-only book cannot be neutral).
    limit_volume 'hour' = the liquidity limit uses the same clock hour's volume as the order cap (contract C1/C4, what the
    live loop does); 'avg' = the mean of the 7 clock hours (a limit that does not swing with the time of day).
    min_order_usd > 0 drops orders smaller than that (a no-trade band against drift trades; a full flatten is never
    dropped). It is a sensitivity switch outside inventory.py: the main grid never uses it.
    e1 / e2 / e3 switch on the D58 exit tools (fair-value take-profit, tiered stop, time stop; definitions in the module
    docstring). False/None/0 = off (the default: the run is then bit-for-bit what it was before the tools existed);
    True = the D58 setting (E1 multiplier 1, E2 tiers 1 and 2 sigma_h, E3 3 sessions); a number sets the multiplier /
    first-tier / session count; e2 also takes a tuple (a, b).
    Returns a dict: fills (list of tuples), per-step arrays, counts. Money bookkeeping is done by account().
    """
    exit_cfg = _exit_config(e1, e2, e3)
    if exit_cfg and not isinstance(prepared, inv.PreparedEvents):
        raise ValueError("the D58 exit tools need the C3 event table (inventory.PreparedEvents); a custom signal object "
                         "such as ml_backtest.MLSignal has no event ages or horizons")
    p = inv.with_defaults(params)
    if variant == "unhedged":
        p["neutral_tol"] = max(p["neutral_tol"], 1.0)
    if exit_cfg and exit_cfg["e2"] and use_stops and e2_never_acts(exit_cfg["e2"][0], p["k_stop"]):
        warnings.warn(f"E2 changes nothing here: its first tier lies behind the k_stop = {p['k_stop']:g} stop for every source")
    use_position_cache(True)
    n = mkt.n_steps
    shares = np.zeros(4)
    done = np.zeros((4, 2))                                     # dollars traded this session per stock: sold, bought
    vol_for_limit = mkt.vol_avg if limit_volume == "avg" else mkt.vol_now
    # per-step diagnostics (before the orders of that step)
    d_net, d_lim, d_cur, d_tgt = (np.full((n, 4), np.nan) for _ in range(4))
    d_limcut = np.zeros((n, 4), dtype=bool)
    d_capped = np.zeros((n, 4), dtype=bool)
    d_room = np.zeros(n, dtype=bool)
    d_tie = np.zeros(n, dtype=bool)
    d_neutral = np.zeros(n, dtype=np.int8)
    d_nreq = np.zeros(n, dtype=np.int16)
    d_stop = np.zeros(n, dtype=np.int16)
    d_active = np.zeros(n, dtype=bool)
    fills, parity_in, parity_out = [], [], []
    unfilled = skipped = small = 0
    stop_state = {}
    exit_state, exit_cache, exit_events = {}, {}, []
    d_exit = np.zeros(n, dtype=np.int16) if exit_cfg else None
    for k in range(n):
        if k and mkt.step_sess[k] != mkt.step_sess[k - 1]:
            done[:] = 0.0
        marks_arr = mkt.mark_before[k]
        if not np.all(np.isfinite(marks_arr)):
            skipped += 1                                        # start of the data: a stock has no price yet
            continue
        d_active[k] = True
        marks = {s: float(marks_arr[j]) for j, s in enumerate(STOCKS)}
        cur = {s: float(shares[j] * marks_arr[j]) for j, s in enumerate(STOCKS)}
        vnow = {s: float(mkt.vol_now[k, j]) for j, s in enumerate(STOCKS)}
        vlim = {s: float(vol_for_limit[k, j]) for j, s in enumerate(STOCKS)}
        kill = {s: bool(mkt.kill[k, j]) for j, s in enumerate(STOCKS)} if use_kill else {}
        ts = mkt.step_ts_list[k]
        stop_hit = {}
        events_in = prepared
        sig = None
        paid = dict(zip(STOCKS, mkt.paid[mkt.step_sess[k]].tolist())) if use_stops or exit_cfg else None
        if use_stops:
            sig = inv.decayed_signal(prepared, ts, p)
            sigma_today = {s: float(mkt.sigma_stop[k, j]) for j, s in enumerate(STOCKS)}
            stop_hit = _stop_flags(prepared, sig, int(mkt.step_ns[k]), marks, sigma_today, p["k_stop"], stop_state, paid)
            d_stop[k] = sum(stop_hit.values())
        if exit_cfg:                                            # D58 exit tools: through stop_hit / scaled events
            if sig is None:
                sig = inv.decayed_signal(prepared, ts, p)
            ex_hit, ex_half, ex_new = _exit_flags(
                prepared, sig, int(mkt.step_ns[k]), inv.session_position(ts), marks,
                {s: float(mkt.sigma_stop[k, j]) for j, s in enumerate(STOCKS)}, exit_cfg, exit_state, p["tau_sessions"], paid)
            if ex_hit:
                stop_hit = {**stop_hit, **ex_hit}
            if ex_half:
                events_in = _ScaledEvents(prepared, ex_half, exit_cache)
            d_exit[k] = len(ex_hit) + len(ex_half)
            exit_events.extend((k, src_, stk, tool) for src_, stk, tool in ex_new)
        _, planned, log = inv.step({"current": cur}, {
            "events": events_in, "now_ts": ts, "hour_usd_volume_5d": vlim, "hour_usd_volume_now": vnow,
            "stop_hit": stop_hit, "kill_active": kill}, p)
        limit_cut, room_short, tie, neutral, capped, nreq = _binding_flags(log, planned)
        d_room[k], d_tie[k], d_neutral[k], d_nreq[k] = room_short, tie, neutral, nreq
        ai = log["alloc_inputs"]
        for j, s in enumerate(STOCKS):
            d_net[k, j] = log["net"][s]
            lim = log["limits"].get(s)
            d_lim[k, j] = lim if (lim is not None and lim == lim and lim >= 0) else 0.0
            d_cur[k, j] = cur[s]
            d_tgt[k, j] = log["targets"][s]
            d_limcut[k, j] = limit_cut.get(s, False)
            d_capped[k, j] = capped.get(s, False)
        if record_parity:
            by_stock = {o["stock"]: o["usd"] for o in planned}
            for s in ai["net"]:
                v = ai["hour_usd_volume_now"].get(s)
                lim = ai["limits"].get(s)
                parity_in.append((k, s, ai["net"][s], ai["current"][s],
                                  lim if (lim is not None and lim == lim and lim >= 0) else 0.0,
                                  v if (v is not None and v == v and v >= 0) else 0.0))
                parity_out.append((k, s, log["targets"][s], by_stock.get(s, 0.0)))
        for o in planned:                                       # ---- fills
            s, usd = o["stock"], o["usd"]
            j = mkt.stock_index[s]
            flatten = log["targets"][s] == 0 and shares[j] != 0 and usd == -cur[s]
            nsh = -shares[j] if flatten else usd / marks_arr[j]
            fi = int(mkt.fill_idx[k, j])
            if nsh == 0:
                continue
            if abs(usd) < min_order_usd and not flatten:
                small += 1
                continue
            if fi < 0:
                unfilled += 1
                continue
            px = float(mkt.fill_px[k, j])
            notional = abs(nsh) * px
            side = int(nsh > 0)
            impact = costs.impact_bps(mkt.sigma_cost[k, j], notional, mkt.vol_day[k, j], done[j, side])
            cost = notional * (costs.FEE_BPS + mkt.half_bps[k, j] + impact) / 1e4
            if not math.isfinite(cost):
                unfilled += 1
                continue
            shares[j] += nsh
            done[j, side] += notional
            fills.append((fi, j, float(nsh), px, float(cost), k))
    out = {"fills": fills, "variant": variant, "params": p, "use_kill": use_kill, "use_stops": use_stops,
           "limit_volume": limit_volume, "unfilled": unfilled, "skipped_steps": skipped, "tag": tag,
           "min_order_usd": min_order_usd, "small_orders_dropped": small,
           "diag": {"net": d_net, "limit": d_lim, "cur": d_cur, "target": d_tgt, "limit_cut": d_limcut,
                    "capped": d_capped, "room_short": d_room, "tie": d_tie, "neutral": d_neutral,
                    "n_requests": d_nreq, "stops_on": d_stop, "active": d_active},
           "parity_in": parity_in, "parity_out": parity_out}
    if exit_cfg:
        out["exits"] = exit_cfg
        out["exit_events"] = exit_events
        out["diag"]["exits_on"] = d_exit
    return out


# ------------------------------------------------------------------------------------------------
# Money: minute-by-minute mark to market
# ------------------------------------------------------------------------------------------------
_DIV = {}


def _dividends():
    """Ex-date dividends of the four stocks from data/corporate_actions.csv: DataFrame(date, ticker, dividend)."""
    if "d" not in _DIV:
        d = pd.read_csv(DIVIDENDS, parse_dates=["date"])
        _DIV["d"] = d[d["ticker"].isin(STOCKS) & (d["dividend"] > 0)][["date", "ticker", "dividend"]].reset_index(drop=True)
    return _DIV["d"]


def account(mkt: Market, res: dict, borrow=True, dividends=True) -> dict:
    """
    Turn the fills of run() into money. Returns a dict with
      pnl_min    P&L per minute (before costs; carry and costs are added in the sessions that book them)
      daily      DataFrame per session: pnl (net of everything), pnl_gross_of_costs, cost, borrow, dividends, gross, long,
                 short, <stock>_usd (value at the last mark of the session)
      equity_min cumulative minute P&L (net)
    P&L(t) = sum_j shares_j(after minute t-1) x (mark_j(t) - mark_j(t-1)); a fill at minute f changes the shares AFTER
    minute f (its price is the close of minute f); the trade cost is booked at minute f.
    """
    n = mkt.n_min
    fills = res["fills"]
    delta = np.zeros((n, 4))
    cost_min = np.zeros(n)
    if fills:
        fi = np.fromiter((f[0] for f in fills), dtype=np.int64, count=len(fills))
        fj = np.fromiter((f[1] for f in fills), dtype=np.int64, count=len(fills))
        fn = np.fromiter((f[2] for f in fills), dtype=float, count=len(fills))
        fc = np.fromiter((f[4] for f in fills), dtype=float, count=len(fills))
        np.add.at(delta, (fi, fj), fn)
        np.add.at(cost_min, fi, fc)
    after = np.cumsum(delta, axis=0)                                   # shares held after each minute
    prev = np.vstack([np.zeros((1, 4)), after[:-1]])                   # shares held going INTO each minute
    dm = np.diff(mkt.mark, axis=0)                                     # mark(t) - mark(t-1); row 0 = first minute of the slice
    dm = np.where(np.isfinite(dm), dm, 0.0)
    pnl_min = (prev * dm).sum(axis=1)
    sid = np.repeat(np.arange(mkt.n_sess), mkt.sess_len)
    gross_of_costs = np.bincount(sid, weights=pnl_min, minlength=mkt.n_sess)
    cost_s = np.bincount(sid, weights=cost_min, minlength=mkt.n_sess)
    # carry, booked at the first minute of each session on what was held overnight
    first = mkt.sess_offs
    sh0 = prev[first]                                                  # shares going into each session
    mark_prev = mkt.mark[first]                                        # mark[i] in the (n+1)-row array = close before minute i
    gap = np.concatenate([[0], np.diff(mkt.sess_dates.values.astype("datetime64[D]").astype(np.int64))]).astype(float)
    short_val = np.where(np.isfinite(mark_prev), np.maximum(-sh0 * np.nan_to_num(mark_prev), 0.0), 0.0).sum(axis=1)
    borrow_s = short_val * BORROW_ANNUAL * gap / 365.0 if borrow else np.zeros(mkt.n_sess)
    div_s = np.zeros(mkt.n_sess)
    if dividends:
        d = _dividends()
        d = d[(d["date"] >= mkt.sess_dates[0]) & (d["date"] <= mkt.sess_dates[-1])]
        for dt, tk, amt in zip(d["date"], d["ticker"], d["dividend"]):
            i = int(mkt.sess_dates.searchsorted(dt, side="left"))      # the ex-date session (or the next one)
            if i < mkt.n_sess:
                div_s[i] += sh0[i, mkt.stock_index[tk]] * float(amt)
    pnl_net = gross_of_costs - cost_s - borrow_s + div_s
    # exposure at the last mark of each session
    last = mkt.sess_offs + mkt.sess_len - 1
    pos_usd = after[last] * np.nan_to_num(mkt.mark[last + 1])          # mark row i+1 = close at the end of minute i
    daily = pd.DataFrame({"date": mkt.sess_dates, "pnl": pnl_net, "pnl_before_costs": gross_of_costs + div_s - borrow_s,
                          "cost": cost_s, "borrow": borrow_s, "dividends": div_s,
                          "long": np.where(pos_usd > 0, pos_usd, 0.0).sum(axis=1),
                          "short": np.where(pos_usd < 0, -pos_usd, 0.0).sum(axis=1)})
    daily["gross"] = daily["long"] + daily["short"]
    for j, s in enumerate(STOCKS):
        daily[f"{s}_usd"] = pos_usd[:, j]
    # minute equity curve (net): the carry and dividends land on the first minute of their session
    adj = np.zeros(n)
    adj[first] = div_s - borrow_s
    equity_min = np.cumsum(pnl_min - cost_min + adj)
    return {"daily": daily, "equity_min": equity_min, "after": after}


# ------------------------------------------------------------------------------------------------
# Trade statistics (FIFO lots) and the summary of one run
# ------------------------------------------------------------------------------------------------
def lot_stats(fills) -> dict:
    """Round trips by FIFO matching per stock: a fill that adds to a position opens a lot, a fill against the position
    closes the oldest lots first. Lot P&L = price move x shares - the trade costs of its entry and exit share.
    Returns arrays pnl (USD), notional (USD at entry) and hold (minutes of trading time) of the CLOSED lots."""
    lots = [deque() for _ in STOCKS]
    pnl, notional, hold = [], [], []
    for fi, j, nsh, px, cost, _k in sorted(fills, key=lambda f: (f[0], f[1])):
        cps = cost / abs(nsh)
        q = lots[j]
        rem = nsh
        while rem != 0 and q and q[0][0] * rem < 0:
            lot = q[0]
            m = min(abs(rem), abs(lot[0]))
            sign = 1.0 if lot[0] > 0 else -1.0
            pnl.append(sign * m * (px - lot[1]) - m * lot[3] - m * cps)
            notional.append(m * lot[1])
            hold.append(fi - lot[2])
            lot[0] -= sign * m
            rem += sign * m
            if abs(lot[0]) < 1e-9:
                q.popleft()
        if abs(rem) > 1e-9:
            q.append([rem, px, fi, cps])
    return {"pnl": np.array(pnl), "notional": np.array(notional), "hold": np.array(hold, dtype=float)}


def sharpe(x, periods=252) -> float:
    """Annualised Sharpe of a daily P&L / return series (sample std, ddof 1); NaN if there is no variation."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan")
    sd = x.std(ddof=1)
    return float(x.mean() / sd * math.sqrt(periods)) if sd > 1e-12 else float("nan")


def max_drawdown(daily_pnl) -> float:
    """Largest peak-to-trough fall of the cumulative P&L (USD, negative number), starting from 0."""
    c = np.concatenate([[0.0], np.cumsum(np.asarray(daily_pnl, dtype=float))])
    return float((c - np.maximum.accumulate(c)).min())


def summarize(mkt: Market, res: dict, acct: dict) -> dict:
    """The metrics of one run (dollars unless stated). Returns on the gross cap, Sharpe on daily P&L."""
    p, d, fills, dg = res["params"], acct["daily"], res["fills"], res["diag"]
    cap = p["gross_cap_usd"]
    pnl = d["pnl"].to_numpy()
    years = len(pnl) / 252.0
    notional = sum(abs(f[2]) * f[3] for f in fills)
    cost_total = float(d["cost"].sum())
    avg_gross = float(d["gross"].mean()) if len(d) else float("nan")
    ls = lot_stats(fills)
    eq = acct["equity_min"]
    out = {
        "sessions": int(len(d)), "steps": int(dg["active"].sum()), "fills": len(fills), "unfilled": res["unfilled"],
        "net_pnl": float(pnl.sum()), "pnl_before_costs": float(d["pnl_before_costs"].sum()), "trade_costs": cost_total,
        "borrow": float(d["borrow"].sum()), "dividends": float(d["dividends"].sum()),
        "sharpe_net": sharpe(pnl), "sharpe_before_costs": sharpe(d["pnl_before_costs"].to_numpy()),
        "ann_return_on_cap": float(pnl.mean() * 252 / cap), "ann_vol_on_cap": float(pnl.std(ddof=1) * math.sqrt(252) / cap) if len(pnl) > 1 else float("nan"),
        "max_dd_usd": max_drawdown(pnl), "max_dd_pct_cap": max_drawdown(pnl) / cap,
        "max_dd_minute_usd": float((eq - np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]).min()) if len(eq) else float("nan"),
        "traded_usd": float(notional), "avg_gross": avg_gross, "peak_gross": float(d["gross"].max()),
        "turnover_x_gross_per_year": float(notional / avg_gross / years) if avg_gross > 0 else float("nan"),
        "traded_per_year": float(notional / years),
        "cost_per_fill_usd": cost_total / len(fills) if fills else float("nan"),
        "cost_bps_of_traded": cost_total / notional * 1e4 if notional else float("nan"),
        "avg_fill_usd": float(notional / len(fills)) if fills else float("nan"),
        "daily_hit_rate": float((pnl[d["gross"].to_numpy() > 0] > 0).mean()) if (d["gross"] > 0).any() else float("nan"),
        "days_invested": int((d["gross"] > 0).sum()),
        "lots_closed": int(len(ls["pnl"])),
        "lot_hit_rate": float((ls["pnl"] > 0).mean()) if len(ls["pnl"]) else float("nan"),
        "lot_mean_pnl": float(ls["pnl"].mean()) if len(ls["pnl"]) else float("nan"),
        "hold_sessions_mean_usd_weighted": float((ls["hold"] * ls["notional"]).sum() / ls["notional"].sum() / 390.0) if len(ls["pnl"]) else float("nan"),
        "hold_sessions_median": float(np.median(ls["hold"]) / 390.0) if len(ls["pnl"]) else float("nan"),
    }
    for yr in sorted(set(d["date"].dt.year)):
        m = (d["date"].dt.year == yr).to_numpy()
        out[f"pnl_{yr}"] = float(pnl[m].sum())
        out[f"sharpe_{yr}"] = sharpe(pnl[m])
    # ---- binding rules and inventory use (steps where the book was live)
    act = dg["active"]
    n_act = max(int(act.sum()), 1)
    asks = act & (dg["n_requests"] > 0)
    held = np.nan_to_num(dg["cur"][act])                           # the 5% balance rule is about targets; this is the book held
    held = held[np.abs(held).sum(axis=1) > 0]
    out.update({
        "held_one_sided_p95": float(np.quantile(np.abs(held.sum(axis=1)) / np.abs(held).sum(axis=1), 0.95)) if len(held) else float("nan"),
        "steps_with_request_share": float(asks.sum() / n_act),
        "bind_limit_share": float(dg["limit_cut"][act].any(axis=1).mean()) if act.any() else float("nan"),
        "bind_gross_cap_share": float(dg["room_short"][act].mean()) if act.any() else float("nan"),
        "bind_tiebreak_share": float(dg["tie"][act].mean()) if act.any() else float("nan"),
        "bind_neutral_share": float((dg["neutral"][act] > 0).mean()) if act.any() else float("nan"),
        "bind_part_cap_share": float(dg["capped"][act].any(axis=1).mean()) if act.any() else float("nan"),
        "bind_limit_share_of_requesting": float(dg["limit_cut"][asks].any(axis=1).mean()) if asks.any() else float("nan"),
        "bind_gross_cap_share_of_requesting": float(dg["room_short"][asks].mean()) if asks.any() else float("nan"),
        "bind_tiebreak_share_of_requesting": float(dg["tie"][asks].mean()) if asks.any() else float("nan"),
        "stops_on_mean": float(dg["stops_on"][act].mean()) if act.any() else float("nan"),
        "kill_steps_share": float(mkt.kill[act].any(axis=1).mean()) if act.any() else float("nan"),
    })
    for j, s in enumerate(STOCKS):
        lim = dg["limit"][:, j]
        use = np.where(act & (lim > 0), np.abs(dg["cur"][:, j]) / np.where(lim > 0, lim, np.nan), np.nan)
        pos = np.abs(dg["cur"][:, j])
        out[f"use_mean_{s}"] = float(np.nanmean(use)) if np.isfinite(use).any() else float("nan")
        out[f"use_p95_{s}"] = float(np.nanpercentile(use, 95)) if np.isfinite(use).any() else float("nan")
        out[f"use_ge90_{s}"] = float(np.nanmean(use >= 0.9)) if np.isfinite(use).any() else float("nan")
        out[f"avg_abs_pos_{s}"] = float(pos[act].mean()) if act.any() else float("nan")
        out[f"avg_limit_{s}"] = float(lim[act].mean()) if act.any() else float("nan")
    if res.get("exits"):                                       # only when a D58 exit tool was on
        ev = res["exit_events"]
        for tool in ("E1", "E2a", "E2b", "E3"):
            out[f"exit_fires_{tool}"] = int(sum(1 for e in ev if e[3] == tool))
        out["exits_on_mean"] = float(dg["exits_on"][act].mean()) if act.any() else float("nan")
    return out


def run_period(start, end, params=None, variant="hedged", mkt=None, prepared=None, **kw):
    """Convenience: Market + events + run + account + summary for one parameter set. Returns (summary, res, acct, mkt)."""
    mkt = mkt or Market(start, end)
    prepared = prepared or load_prepared(variant)
    res = run(mkt, prepared, params, variant, **kw)
    acct = account(mkt, res)
    return summarize(mkt, res, acct), res, acct, mkt


# ------------------------------------------------------------------------------------------------
# Self-test
# ------------------------------------------------------------------------------------------------
def selftest() -> int:
    """Checks that do not need the strategy to make money. Returns the number of failures."""
    bad = []

    def check(name, ok, info=""):
        print(f"[{'ok' if ok else 'FAIL'}] {name} {info}")
        if not ok:
            bad.append(name)

    t0 = time.time()
    mkt = Market("2024-03-01", "2024-03-29")
    g = _full_grid()
    # 1. step inputs equal the C4 functions called one at a time (random steps)
    rng = np.random.default_rng(1)
    ks = rng.choice(mkt.n_steps, size=40, replace=False)
    worst_v = worst_h = worst_s = worst_c = worst_d = 0.0
    for k in ks:
        ts = mkt.step_ts[k]
        for j, s in enumerate(STOCKS):
            worst_v = max(worst_v, abs(mkt.vol_now[k, j] / data.hour_usd_volume_now(s, ts) - 1))
            worst_h = max(worst_h, abs(mkt.vol_avg[k, j] / data.avg_hour_usd_volume_5d(s, ts) - 1))
            worst_d = max(worst_d, abs(mkt.vol_day[k, j] / data.day_usd_volume_5d(s, ts) - 1))
            usd = 37_000.0
            ref = costs.cost_parts(s, ts, usd, data.day_usd_volume_5d(s, ts))
            impact = costs.IMPACT_COEF * mkt.sigma_cost[k, j] * math.sqrt(usd / mkt.vol_day[k, j]) * 1e4
            mine = (costs.FEE_BPS, mkt.half_bps[k, j], impact)
            worst_c = max(worst_c, max(abs(a - b) for a, b in zip(ref, mine)))
            worst_s = max(worst_s, 0.0 if mkt.kill[k, j] == kill_switch.active(s, ts) else 1.0)
    check("hourly volume equals data.hour_usd_volume_now", worst_v < 1e-9, f"worst rel diff {worst_v:.1e}")
    check("average-hour volume equals data.avg_hour_usd_volume_5d", worst_h < 1e-9, f"worst rel diff {worst_h:.1e}")
    check("day volume equals data.day_usd_volume_5d", worst_d < 1e-9, f"worst rel diff {worst_d:.1e}")
    check("fee/half-spread/impact equal costs.cost_parts", worst_c < 1e-9, f"worst abs diff {worst_c:.1e} bp")
    check("kill flags equal kill_switch.active", worst_s == 0.0)
    # 2. marks are the last close strictly before the decision minute; fills are the close of the first bar at/after it
    worst = 0
    for k in ks[:20]:
        ts = mkt.step_ts[k]
        for j, s in enumerate(STOCKS):
            m = data.load_minutes(s)
            before = m[m["ts"] < ts]["close"].iloc[-1]
            after = m[(m["ts"] >= ts)].iloc[0]
            wait = (after["ts"] - ts).total_seconds() / 60
            worst += abs(before - mkt.mark_before[k, j]) > 1e-12
            if wait <= MAX_FILL_WAIT:
                worst += abs(after["close"] - mkt.fill_px[k, j]) > 1e-12
                worst += (mkt.fill_idx[k, j] - mkt.step_g[k]) != int(wait)
            else:
                worst += mkt.fill_idx[k, j] != -1
    check("marks strictly before the decision, fills at the first bar close at/after it", worst == 0, f"{worst} mismatches")
    # 3. accounting identity: a scripted round trip earns exactly price move x shares - cost; no fills -> zero
    prep = load_prepared("hedged")
    res0 = run(mkt, prep, {"base_usd": 0.0}, "hedged")
    ac0 = account(mkt, res0)
    check("zero signal -> no trades, zero P&L", len(res0["fills"]) == 0 and abs(ac0["daily"]["pnl"]).sum() == 0.0)
    k0, k1 = 5, 120                                       # buy at step 5, sell the same shares at step 120
    j = 0
    sh = 1234.5
    fl = [(int(mkt.fill_idx[k0, j]), j, sh, float(mkt.fill_px[k0, j]), 7.0, k0),
          (int(mkt.fill_idx[k1, j]), j, -sh, float(mkt.fill_px[k1, j]), 9.0, k1)]
    fake = {"fills": fl}
    acf = account(mkt, fake, borrow=False, dividends=False)
    want = sh * (mkt.fill_px[k1, j] - mkt.fill_px[k0, j]) - 16.0
    got = float(acf["daily"]["pnl"].sum())
    check("round-trip P&L = shares x price move - costs (minute marking adds up)", abs(got - want) < 1e-6, f"want {want:.4f} got {got:.4f}")
    short = [(a, b, -c, d, e, f) for (a, b, c, d, e, f) in fl]
    acs = account(mkt, {"fills": short}, borrow=False, dividends=False)
    check("short round trip is the mirror image", abs(float(acs["daily"]["pnl"].sum()) - (-sh * (mkt.fill_px[k1, j] - mkt.fill_px[k0, j]) - 16.0)) < 1e-6)
    # open position at the end is marked at the last close
    held = account(mkt, {"fills": fl[:1]}, borrow=False, dividends=False)
    last_mark = mkt.mark[-1, j]
    want_h = sh * (last_mark - mkt.fill_px[k0, j]) - 7.0
    check("open position is marked at the last close", abs(float(held["daily"]["pnl"].sum()) - want_h) < 1e-6, f"want {want_h:.4f} got {held['daily']['pnl'].sum():.4f}")
    # 4. borrow: a short held over a weekend pays 0.5% x 3/365 on its value
    sh_idx = np.where(np.diff(mkt.sess_dates.values.astype("datetime64[D]").astype(np.int64)) == 3)[0]
    if len(sh_idx):
        i = int(sh_idx[0])                                        # session i -> i+1 spans a weekend
        kk = int(np.where(mkt.step_sess == i)[0][-1])             # last step of session i
        fl_s = [(int(mkt.fill_idx[kk, j]), j, -100.0, float(mkt.fill_px[kk, j]), 0.0, kk)]
        a_b = account(mkt, {"fills": fl_s}, borrow=True, dividends=False)["daily"]
        a_n = account(mkt, {"fills": fl_s}, borrow=False, dividends=False)["daily"]
        exp = 100.0 * mkt.mark[mkt.sess_offs[i + 1]][j] * BORROW_ANNUAL * 3 / 365.0
        got_b = float(a_b["borrow"].iloc[i + 1])
        check("weekend borrow charge", abs(got_b - exp) < 1e-9 and abs(float((a_n["pnl"] - a_b["pnl"]).iloc[i + 1]) - exp) < 1e-9, f"{got_b:.6f} vs {exp:.6f}")
    # 5. a real run: one month, no exceptions, books balance
    res = run(mkt, prep, None, "hedged")
    ac = account(mkt, res)
    sm = summarize(mkt, res, ac)
    check("real month runs", sm["fills"] > 0 and np.isfinite(sm["sharpe_net"]) or sm["fills"] > 0, f"{sm['fills']} fills, net {sm['net_pnl']:.0f}")
    # final P&L from fills only (no carry): sum n*(final mark - px) - costs
    f_pnl = sum(n * (mkt.mark[-1, j] - px) - c for (_fi, j, n, px, c, _k) in res["fills"])
    ac_nc = account(mkt, res, borrow=False, dividends=False)
    check("run P&L equals the sum over fills of n x (last mark - fill price) - costs", abs(f_pnl - ac_nc["daily"]["pnl"].sum()) < 1e-6 * max(1.0, abs(f_pnl)) + 1e-6, f"{f_pnl:.4f} vs {ac_nc['daily']['pnl'].sum():.4f}")
    # 6. look-ahead: events published after the decision day cannot change the earlier fills
    ev = mft_events.load_events(variant="hedged", sources=list(SOURCES))
    cut = pd.Timestamp("2024-03-15", tz="UTC")
    mk2 = Market("2024-03-01", "2024-03-14")
    ra = run(mk2, inv.prepare_events(ev), None, "hedged")
    rb = run(mk2, inv.prepare_events(ev[ev["info_ts"] < cut]), None, "hedged")
    check("dropping events published after the period leaves the fills unchanged", ra["fills"] == rb["fills"], f"{len(ra['fills'])} fills")
    # 7. trade statistics sanity
    ls = lot_stats(fl)
    check("lot statistics: one closed round trip", len(ls["pnl"]) == 1 and abs(ls["pnl"][0] - want) < 1e-6)
    worst_pos = max(abs(_cached_session_position(t) - _orig_session_position(t)) for t in mkt.step_ts_list[:300:7])
    check("cached session_position equals inventory.session_position", worst_pos == 0.0, f"worst diff {worst_pos}")
    check("early-close session has 6 steps", len(decision_minutes(780)) == 6 and len(decision_minutes(960)) == 12 and decision_minutes(960)[-1] == 930)
    print(f"selftest done in {time.time() - t0:.0f}s, {len(bad)} failure(s)")
    return len(bad)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--start", default="2024-01-02")
    ap.add_argument("--end", default="2024-03-29")
    ap.add_argument("--variant", default="hedged", choices=["hedged", "unhedged"])
    for k in ("theta", "k_stop", "tier", "part_cap"):
        ap.add_argument(f"--{k}", type=float)
    for k, h in (("e1", "multiplier of the expected move"), ("e2", "first-tier sigma_h multiple, second tier = 2x"),
                 ("e3", "sessions")):
        ap.add_argument(f"--{k}", type=float, nargs="?", const=True, default=False,
                        help=f"D58 exit tool {k.upper()} on ({h}); a bare flag = the D58 setting")
    ap.add_argument("--no-kill", action="store_true")
    ap.add_argument("--no-stops", action="store_true")
    ap.add_argument("--limit-volume", default="hour", choices=["hour", "avg"])
    a = ap.parse_args(argv)
    if a.selftest:
        return 1 if selftest() else 0
    params = {k: getattr(a, k) for k in ("theta", "k_stop", "tier", "part_cap") if getattr(a, k) is not None}
    t0 = time.time()
    sm, _res, _ac, _mkt = run_period(a.start, a.end, params, a.variant, use_kill=not a.no_kill, use_stops=not a.no_stops,
                                     limit_volume=a.limit_volume, e1=a.e1, e2=a.e2, e3=a.e3)
    for k, v in sm.items():
        print(f"{k:38s} {v:.6g}" if isinstance(v, float) else f"{k:38s} {v}")
    print(f"({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
