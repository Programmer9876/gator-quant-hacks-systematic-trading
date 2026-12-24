"""
loop.py -- the intraday live loop of the v2 inventory bot.

    python -m src.live.loop                     # DRY RUN (default): reads quotes + positions, plans, logs; sends NOTHING
    python -m src.live.loop --paper             # same, but the orders are really sent to the PAPER account
    python -m src.live.loop --once              # one step right now instead of the whole day
    python -m src.live.loop --broker fake --once --paper    # offline smoke test against an in-memory FakeBroker
    python -m src.live.loop --replay 2024-06-12 --paper     # a whole past day on a FakeBroker, virtual clock, stored 1-minute prices
    python -m src.live.loop --replay 2024-06-12 --paper --replay-depth 1    # same, slow fills (1 share at the touch)

WHAT ONE STEP DOES (every 30 minutes at 10:00, 10:30 ... 15:30 New York time, on trading days; early-close days stop at 12:30)
  1. ask the kill switch (K3, src/mft/kill_switch.active) for every stock; cancel the orders the previous step left working in our
     four stocks and wait until they are gone (so nothing is double counted); read positions and cash from the Broker (contract K1,
     src/live/broker.py);
  2. close every killed stock (see KILL SWITCH). This comes first because it needs no valuation and no other stock's quote;
  3. read the quotes, value the account (cash + shares x mid, as they were before step 2) and check the risk stops;
  4. build the inputs of src/bot/inventory.step (K2): events (K3 parquet), the stops that are hit (see STOP), hour dollar volumes
     (src/mft/data), kill flags;
  5. turn the returned dollar orders into whole-share marketable limits (BUY at the ask, SELL at the bid);
  6. check the calendar gate (see INTEGRATION RULES), then hand them to the executor (src/live/executor.py, `execute` is imported
     lazily). If the executor is not there, send ONE marketable limit per order at the touch;
  7. compare the long and the short side of the book that is really held (see BALANCE);
  8. write JSON lines to results/live/<YYYY-MM-DD>.jsonl: begin, start (day's first equity), account (cash + positions, marks,
     book_pnl = the P&L of our four stocks alone), order, cancel, fill, snapshot (cash + positions AFTER the orders, same fields as
     account), step (the decision: orders, kill_active, stop_hit, gross_cap_usd, log = the inventory log, share_orders, exec, flatten +
     flatten_left, trim_orders + trim, market, alerts, notes, errors), skipped (a run time that was missed because the step before
     took too long), sweep (orders cancelled after the last step), halt, end. Field names follow the format documented at the top of
     src/live/dashboard.py. If the file cannot be written, the lines go to <YYYY-MM-DD>.fallback.jsonl.
     begin, start, account and halt also carry account_key (broker account + mode, see which_account): the log is one file per date
     for every broker and mode, and a restart only trusts the start equity / P&L / loss halt of ITS OWN account and mode.

THE LOOP STOPS AT ONCE (no more steps, our open orders cancelled, positions kept) ON
  * daily loss limit: down by loss_pct (default 1%) of capital (capital = --capital, else the equity at the day's first step). Both the
    equity and the P&L of the four stocks alone are checked and the worse one counts, so a deposit cannot hide a loss; a withdrawal
    looks like a loss and also stops the loop. The halt is remembered in the day's log (for that account and mode only), so a restart
    on the same day refuses to trade;
  * a gross exposure of more than 1.1 x the gross cap (or x the gross at the start, if that was larger): this loop did not build it;
  * --paper only: signals that ask for a book of more than 4 x the account's equity (more than 1 x is a warning): use --gross-cap;
  * a streak of failed steps: 3 in a row with broker errors, or 3 in a row with unusable inputs (no volume, no price, no events);
  * a STOP file (default results/live/STOP; checked before every step, every 5 s while waiting, before every order and while an order
    is working; delete it to run again);
  * an active kill switch, only with --no-flatten-on-kill (see below).
  Exit codes: 0 = normal end (day complete, --once, STOP file), 1 = error streak, the last step (or --once) failed, or an order could
  not be cancelled, 2 = refused (to start, or the book is too big for the account), 3 = risk stop (daily loss, gross over the cap,
  kill switch) or a killed stock is still held at the end.

KILL SWITCH (the rule is "hold zero")
  A killed stock is closed at any bid (a short: at any ask), with up to 3 orders per step and again in every later step until it is
  flat. A second order in the same step needs certainty about the first one (cancelled or filled, and the positions show the fills):
  if the account shows a fill late, the same shares would be sold twice. The loop does NOT stop: the kill flags go into the inventory
  step, which keeps this stock at zero and rebalances the others, as in the backtest. Every step raises an alert. Shares that could
  not be closed are in flatten_left with the reason, and a day that ends with some left has exit code 3.
  --no-flatten-on-kill: cancel our orders, leave ALL positions alone and stop the loop.

STOP AT 2 SIGMA (src/live/stops.py, on by default)
  The stop of the backtest, by calling its function: once a stock has moved k_stop (2) daily volatilities against a source's newest
  signal, that source wants 0 dollars of it until its next signal. The inventory step closes it and keeps the others balanced. The
  start prices and the hits are kept in <account>.stops.json in the log folder, for the next start. Nothing is added to a stock whose
  stop cannot be checked (no daily volatility, or that file is lost and the day logs do not tell the start price): an alert in every
  step. --no-stops turns the stop off: then stop_hit = null in the log, which the dashboard shows as 'not reported'.

BALANCE
  The inventory step keeps long and short within neutral_tol (5% of gross), but only for its targets: an order that is refused,
  skipped or not filled (or that only closes a position because the other side opens on a later step) would leave its hedge alone in
  the book. So orders that open or add are cut when their other side is not sent in full, the sells go first, and the buys are cut to
  what the short side can carry (the order's note says so). If the real book is still one-sided after the orders there is an alert,
  and its larger side is reduced, but only if positions and fills agree. A book that grows unevenly because the hour's volume limits
  an order is what the step planned: an alert, no reduction.

SAFETY RULES
  * Paper accounts only. A real-money account is refused unless --i-understand-real-money is given (also for a dry run).
  * --paper needs the inventory step, the kill switch and the hour-volume function to be importable; a dry run without the
    inventory module uses an empty fake step and says so.
  * --paper with --once outside 10:00-15:30 on a trading day is refused unless --ignore-hours.
  * Positions and open orders in stocks other than MGM, WYNN, RRR, BYD are ignored. A quote that is missing, crossed, older than
    2 minutes (15 s from the CLI for a real broker) or wider than 50 bp makes that stock skip its order this step (and is written to
    the log). So does an old order that is still working although we cancelled it.
  * One --paper loop per account: it holds the lock file <account>.lock in the log folder and a second one is refused. A loop with
    another --log-dir is not seen. --interval-min must be at least 5.
  * No new order goes out if the day log cannot be written at all.
  * The signal table and the take-over list are files built by hand. If the newest signal, or the last review of the list, is more
    than 10 sessions old there is an alert in every step; the loop goes on (the signals fade out by themselves).
  * Keys and the account id are never printed; the Webull broker scrubs them from every error text.

EXECUTOR (src/live/executor.py)
    execute(broker, stock, side, shares, params=None) -> result dict (status, filled, remaining, error, notes ...)
  The loop calls it once per share order, sells first (they free cash), with params = Config.executor_params
  (--executor-mode touch|twap|participation fills params['mode']; default = the executor's own defaults) plus the window (below),
  stop_fn (the STOP file), max_spread_bps = 50 and decision_price = the limit planned here: a quote that got too wide, or a touch that
  ran more than 50 bp away since the decision, sends nothing. Orders that close a killed stock have none of these price guards.
  twap / participation: the minutes per order are cut so that all orders of a step are done before the next decision.
  A result with a truthy 'error' counts as a failed order; if execute() raises, that order gets an error result and the
  fallback is NOT used (it could double-send); the next step cancels whatever is still working. Other statuses
  (unfilled, outside_window, no_quote, cancelled_drift, stopped) are written to the step's notes, not treated as errors.
  Every order the executor places (and every cancel that worked) is written to the day log as an 'order' / 'cancel' line.

INTEGRATION RULES (the fix list of notes/context/03_OPEN_ISSUES.md)
  * CALENDAR. Nothing is sent unless src/lib/calendar.py says today is an NYSE session and the time is inside the order
    window 10:00 to the LAST RUN, 15:30 (12:30 on a 13:00 early close: 30 minutes before the close). A weekend, a holiday, an
    early-close afternoon, or a calendar that cannot be read, means: plan and log, send nothing ("market" field of the step).
    --ignore-hours lifts this (and the executor's own window); use it for smoke tests on the FakeBroker only.
  * LAST RUN. order_gate() at the start of a step is the calendar / window authority: the 15:30 run (12:30 on a 13:00 early close)
    starts inside it. The orders of one run go out one after another and each touch order may wait up to touch_wait_secs (30 s),
    so the executor's own window must outlast the run: _exec_params sets window_end = last run + STEP_BUDGET_MIN (15:35, i.e. close
    minus 25 min; 12:35 on an early close) and window_end_inclusive=True. A bare executor.execute() keeps its strict 15:30 end.
    An order that still comes back 'outside_window' is written to the step's notes as DROPPED (never silent).
  * QUOTE AGE. For a real broker (Webull) the executor gets max_quote_age_secs = 15 and the loop's own check is 15 s too
    (live_executor_params / main). Webull stamps a quote with the time of the call, so this cannot catch a frozen feed.
  * FILLS. src.live.broker.WebullBroker.fills_since() is a best guess until the owner has checked it on the paper account
    (broker.fills_confirmed is False): then only the one-shot 'touch' executor mode is allowed.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import math
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

import src  # noqa: F401  (puts this process under the memory guard, see src/_memguard.py)
from src.config import ROOT, RESULTS
from src.live import stops
from src.live.broker import BrokerError, FakeBroker, WebullBroker, number, utc

# ----------------------------------------------------------------------------------------------- settings
STOCKS = ["MGM", "WYNN", "RRR", "BYD"]
NY = "America/New_York"
FIRST_RUN, LAST_RUN = (10, 0), (15, 30)           # first and last run time (hour, minute), New York
INTERVAL_MIN = 30
MIN_INTERVAL_MIN = 5                              # a shorter --interval-min is refused
POLL_S = 5                                        # while waiting, look at the STOP file this often
GRACE_S = 60                                      # a slot more than this late is skipped (no catch-up runs)
CANCEL_WAIT_S = 10                                # a cancel is only a request: wait this long for the order to disappear
                                                  # (after a flatten: this long for the positions to show its fills)
FLATTEN_ROUNDS = 3                                # kill switch: this many orders per stock and step, each at the then current touch
FLATTEN_PARAMS = {"mode": "touch", "touch_wait_secs": 10.0, "any_quote": True, "max_quote_age_secs": None,
                  "max_spread_bps": None, "decision_price": None}      # a stock under a bid has wide, jumping quotes: get out anyway
GROSS_OVER_CAP = 1.10                             # stop if the gross exposure read is more than this times the cap
MAX_GROSS_TO_EQUITY = 4.0                         # --paper refuses a target book of more than this times the account's equity
MAX_STALE_SESSIONS = 3                            # warn if the stored minute bars end more than this many sessions before today
MAX_SIGNAL_AGE_SESSIONS = 10                      # alert if the newest signal, or the review of the kill list, is older than this
MAX_SPREAD_BPS = 50.0                             # wider (or crossed) quote = stale / illiquid, skip the stock
MAX_QUOTE_AGE_S = 120.0
LIVE_QUOTE_AGE_S = 15.0                           # max quote age for a real broker: the loop's own check and the executor's
QUIET_BEFORE_CLOSE_MIN = 30                       # no orders in the last 30 minutes before the close (15:30 / 12:30 on early closes)
STEP_BUDGET_MIN = 5                               # the executor window ends this long after the last run (= close - 25 min), so the
                                                  # sequential orders of a run that STARTED inside the gate can all start (touch wait is 30 s each)
HOLDOUT_START = pd.Timestamp("2025-01-01")        # --replay refuses the frozen holdout period
EVENTS_PATH = ROOT / "sandbox" / "mft" / "events" / "signal_events.parquet"      # contract K3
LOG_DIR = RESULTS / "live"
SOURCES = ("A", "B_live", "C20", "weekly")        # sources the inventory has a half-life for
SOURCE_ALIAS = {"weekly_live": "weekly"}
EXIT_OK, EXIT_ERROR, EXIT_REFUSED, EXIT_RISK = 0, 1, 2, 3
EXIT_CODE = {"day_complete": EXIT_OK, "once_done": EXIT_OK, "stop_file": EXIT_OK,
             "once_failed": EXIT_ERROR, "last_step_failed": EXIT_ERROR, "orders_left": EXIT_ERROR,
             "broker_error_streak": EXIT_ERROR, "input_error_streak": EXIT_ERROR, "too_big_for_account": EXIT_REFUSED,
             "kill_switch": EXIT_RISK, "kill_not_flat": EXIT_RISK, "daily_loss_limit": EXIT_RISK, "gross_over_cap": EXIT_RISK}


@dataclass
class Config:
    """All settings in one place. The defaults are the plan."""
    send: bool = False                  # False = dry run (nothing is sent), True = --paper (orders go to the broker)
    once: bool = False                  # one step now instead of the whole day
    variant: str = "hedged"             # K3 variant: hedged (4 stocks) or unhedged (MGM + WYNN)
    capital: float | None = None        # None = the equity at the day's first step
    loss_pct: float = 0.01              # daily loss limit as a share of capital
    max_errors: int = 3                 # failed steps in a row before the loop stops
    interval_min: int = INTERVAL_MIN
    log_dir: Path = LOG_DIR
    stop_file: Path | None = None       # None = <log_dir>/STOP
    params: dict = field(default_factory=dict)       # overrides of inventory.DEFAULTS (gross_cap_usd, base_usd ...)
    executor_params: dict = field(default_factory=dict)   # passed to executor.execute (mode, window_end, touch_wait_secs ...)
    flatten_on_kill: bool = True
    use_stops: bool = True              # the stop at k_stop daily sigmas of the backtest (src/live/stops.py)
    real_money_ok: bool = False
    ignore_hours: bool = False
    max_quote_age_s: float = MAX_QUOTE_AGE_S
    events_path: Path = EVENTS_PATH

    @property
    def stop_path(self) -> Path:
        return Path(self.stop_file) if self.stop_file else Path(self.log_dir) / "STOP"

    @property
    def mode(self) -> str:
        return "paper" if self.send else "dry-run"


class InputError(Exception):
    """A step cannot be planned: no volume, no price, no events, kill switch unreadable ..."""


# ----------------------------------------------------------------------------------------------- the day's calendar
def day_info(day):
    """(is_session, close, source) for a calendar day. close is a tz-aware New York Timestamp (13:00 on early-close days).
    source is 'nyse' (src/lib/calendar.py answered) or 'weekday-fallback' (it failed: Monday-Friday and 16:00, holidays are
    NOT known -- order_gate() then refuses to send)."""
    try:
        from src.lib import calendar as nyse                 # lazy: pandas_market_calendars is slow to import
        if not nyse.is_trading_day(day):
            return False, None, "nyse"
        return True, nyse.session_open_close(day)[1], "nyse"
    except Exception:
        d = pd.Timestamp(day).normalize()
        return d.weekday() < 5, pd.Timestamp(d.year, d.month, d.day, 16, tz=NY), "weekday-fallback"


def session_close(day):
    """(is_session, close) for a calendar day, see day_info."""
    ok, close, _ = day_info(day)
    return ok, close


def as_ny(ts):
    """A Timestamp on the New York clock (a naive one is taken to be New York time already)."""
    t = pd.Timestamp(ts)
    return t.tz_localize(NY) if t.tzinfo is None else t.tz_convert(NY)


def date_only(ts):
    """The calendar date of a timestamp (as written on its own clock) as a naive midnight Timestamp."""
    t = pd.Timestamp(ts)
    return pd.Timestamp(t.year, t.month, t.day)


def last_run_time(day):
    """(hour, minute) of the last run / last minute orders may go out on `day`: 15:30, or 30 minutes before an early close
    (12:30). None if `day` is not a session."""
    d = date_only(day)
    ok, close, _ = day_info(d)
    if not ok:
        return None
    last = min(pd.Timestamp(d.year, d.month, d.day, LAST_RUN[0], LAST_RUN[1], tz=NY),
               close - pd.Timedelta(minutes=QUIET_BEFORE_CLOSE_MIN))
    return last.hour, last.minute


def scheduled_times(day, interval_min=INTERVAL_MIN):
    """The run times of one day: 10:00, 10:30 ... 15:30 New York (last run = last_run_time, 12:30 on an early close).
    [] if not a trading day."""
    if not interval_min >= 1:
        raise ValueError("interval_min must be at least 1, got %r" % (interval_min,))       # 0 would never end
    d = date_only(day)
    last_hm = last_run_time(d)
    if last_hm is None:
        return []
    t = pd.Timestamp(d.year, d.month, d.day, FIRST_RUN[0], FIRST_RUN[1], tz=NY)
    last = pd.Timestamp(d.year, d.month, d.day, last_hm[0], last_hm[1], tz=NY)
    out = []
    while t <= last:
        out.append(t)
        t += pd.Timedelta(minutes=interval_min)
    return out


def inside_window(now):
    """True on a trading day from 10:00 to the last run's minute (15:30:59; 12:30:59 on an early close), New York time."""
    now = as_ny(now)
    last_hm = last_run_time(date_only(now))
    if last_hm is None:
        return False
    return FIRST_RUN <= (now.hour, now.minute) <= last_hm


def order_gate(now):
    """'' if orders may be sent at `now`, else the reason they may not: not an NYSE session (weekend / holiday), outside the
    order window (before 10:00, after the last run, early-close afternoon) or the exchange calendar could not be read."""
    now = as_ny(now)
    ok, close, source = day_info(date_only(now))
    if source != "nyse":
        return "the exchange calendar (src/lib/calendar.py) could not be read: not sending"
    if not ok:
        return "%s is not an NYSE trading day (weekend or holiday)" % now.strftime("%a %Y-%m-%d")
    if not inside_window(now):
        last_hm = last_run_time(date_only(now))
        return "%s is outside the order window 10:00-%02d:%02d New York%s" % (
            now.strftime("%H:%M"), last_hm[0], last_hm[1], " (early close %s)" % close.strftime("%H:%M") if close.hour < 16 else "")
    return ""


def live_executor_params(broker_kind):
    """Executor settings the CLI uses: the end minute counts as open, and a real broker (not the fake) gets max_quote_age_secs = 15.
    (The window END itself is set per step by LiveLoop._exec_params: last run + STEP_BUDGET_MIN.)"""
    out = {"window_end_inclusive": True}
    if broker_kind != "fake":
        out["max_quote_age_secs"] = LIVE_QUOTE_AGE_S
    return out


# ----------------------------------------------------------------------------------------------- the day log (JSON lines)
def key_text(k):
    return "|".join(str(p) for p in k) if isinstance(k, tuple) else str(k)


def jsonable(x):
    """Anything the loop logs -> plain JSON types (tuple keys become 'A|MGM', NaN becomes null, Timestamps become text)."""
    if isinstance(x, dict):
        return {key_text(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [jsonable(v) for v in x]
    if isinstance(x, pd.Timestamp):
        return x.isoformat()
    if x is None or isinstance(x, (bool, str)):
        return x
    if isinstance(x, int):
        return x
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if hasattr(x, "item"):                                   # numpy scalar
        return jsonable(x.item())
    return str(x)


class DayLog:
    """Appends one JSON object per line to results/live/<date>.jsonl and reads them back. If that file cannot be written (disk
    full, opened in another program) the lines go to <date>.fallback.jsonl next to it; read() and the dashboard read both."""

    def __init__(self, path):
        self.path = Path(path)
        self.fallback = self.path.with_name(self.path.stem + ".fallback.jsonl")
        self._begin = None                                    # this run's begin line: it says whose lines follow, in each file
        self._fell_back = False

    @staticmethod
    def _append(path, line):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "ab+") as f:
            if f.seek(0, os.SEEK_END):
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":                        # a line cut off by a crash must not swallow this one
                    line = "\n" + line
            f.write(line.encode("utf-8"))

    def write(self, **fields):
        """Never raises, because orders may be working when it is called. False = the line is in no file, it was only printed."""
        line = json.dumps(jsonable(fields)) + "\n"
        if fields.get("kind") == "begin":
            self._begin = line
        try:
            self._append(self.path, line)
            return True
        except OSError as err:
            why = err
        try:
            if not self._fell_back:
                print("WARNING: cannot write %s (%s): logging to %s" % (self.path, why, self.fallback.name))
                if self._begin and self._begin != line:
                    self._append(self.fallback, self._begin)
                self._fell_back = True
            self._append(self.fallback, line)
            return True
        except OSError as err:
            print("WARNING: the day log cannot be written (%s): %s" % (err, line.strip()))
            return False

    def read(self):
        out = []
        for path in (self.path, self.fallback):
            if not path.exists():
                continue
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass                                      # a half-written line after a crash
        return [r for r in out if isinstance(r, dict)]


def which_account(broker, cfg):
    """Text naming the account AND the mode of this run, e.g. 'fakebroker:paper|dry-run' or 'webull:paper:ab12cd34|paper'.
    The day log is one file per date for every broker and mode, so each 'start' and 'halt' record carries this text and
    day_state() only trusts records with the same text. (A dry run and a --paper run have separate baselines on purpose.)"""
    try:
        who = str(broker.account_key())
    except Exception:                                          # a broker object without account_key()
        who = type(broker).__name__.lower()
    return "%s|%s" % (who, cfg.mode)


def day_state(records, account=None):
    """What a restart on the same day must remember: the first step's equity, and whether the loss limit already hit.
    account = which_account(...): only records of that account count. account=None counts every record (old behaviour).
    Records written before account tags existed are handled on the safe side: an untagged 'start' is never used as a
    baseline, but an untagged loss-limit 'halt' still blocks (delete the day's log file to override)."""
    equity0, loss_halt = None, False
    for r in records:
        if r.get("kind") == "start" and equity0 is None and (account is None or r.get("account_key") == account):
            equity0 = r.get("equity0")
        if r.get("kind") == "halt" and r.get("reason") == "daily_loss_limit" \
                and (account is None or r.get("account_key") in (None, account)):
            loss_halt = True
    return {"equity0": equity0, "loss_halt": loss_halt}


def book_state(records, account):
    """(marks, P&L of the four stocks) from the newest 'account' line of this account today, so a restart goes on from there."""
    rows = [r for r in records if r.get("kind") == "account" and r.get("account_key") == account and isinstance(r.get("marks"), dict)]
    if not rows:
        return {}, 0.0
    last = max(rows, key=lambda r: utc(r["ts"]))
    return {s: p for s, p in last["marks"].items() if number(p)}, number(last.get("book_pnl")) or 0.0


@contextlib.contextmanager
def only_loop(cfg, broker):
    """Holds a lock file for this account while the loop may send orders. Yields '' or the reason not to start: two loops on one
    account wake at the same moments, read the same positions and send every order twice. The system drops the lock when the program
    ends, however it ends. The file is in the log folder, so a loop started with another --log-dir is NOT seen."""
    if not cfg.send:
        yield ""
        return
    path = Path(cfg.log_dir) / (re.sub(r"[^A-Za-z0-9]+", "_", which_account(broker, cfg)) + ".lock")
    handle, why = None, ""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(path, "ab")
        try:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:                                   # Windows
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError as err:
        why = "another live loop is already running on this account, or its lock file %s cannot be used (%s)" % (path, err)
    try:
        yield why
    finally:
        if handle is not None:
            handle.close()                                    # this also releases the lock


# ----------------------------------------------------------------------------------------------- inputs
def load_events(variant, path=EVENTS_PATH):
    """K3 table -> rows of the wanted variant, only sources the inventory knows. The inventory itself keeps info_ts < now."""
    df = pd.read_parquet(path)
    need = ["source", "info_ts", "stock", "direction", "strength"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError("events file %s lacks column(s): %s" % (path, ", ".join(missing)))
    df = df.copy()
    df["source"] = df["source"].replace(SOURCE_ALIAS)
    df = df[df["source"].isin(SOURCES) & df["stock"].isin(STOCKS)]
    if "variant" in df.columns:
        df = df[df["variant"] == variant]
    df["info_ts"] = pd.to_datetime(df["info_ts"], utc=True)
    return df.reset_index(drop=True)


def try_import(name, problems):
    """Import a module that another job writes; on any failure note why and return None."""
    try:
        return importlib.import_module(name)
    except Exception as err:                                  # missing file, half-written module ...
        problems.append("%s: %s: %s" % (name, type(err).__name__, err))
        return None


def make_deps(step=None, hour_volume=None, kill_active=None, executor=None, load_events=load_events, last_data_day=None,
              kill_list_date=None, daily_vol=None, dividends=None):
    """The outside functions the loop needs, in one object (tests pass fakes).
    step(state, inputs, params) K2 | hour_volume(stock, ts) -> $ | kill_active(stock, ts) -> bool |
    executor(broker, stock, side, shares, params) -> result dict (= src.live.executor.execute) |
    last_data_day() -> last session of the stored minute bars (only to warn that they are old) |
    kill_list_date() -> day the take-over list behind kill_active was last reviewed (only to warn that it is old) |
    daily_vol(stock, ts) -> volatility of the 20 days before ts, dividends() -> table (both for the stop, see stops.check)."""
    return SimpleNamespace(step=step, hour_volume=hour_volume, kill_active=kill_active, executor=executor,
                           load_events=load_events, last_data_day=last_data_day, kill_list_date=kill_list_date,
                           daily_vol=daily_vol, dividends=dividends)


def load_deps():
    """Lazily import K2 (inventory), the volumes and volatilities (src/mft/data), K3 (kill switch), the backtest's dividends and the
    executor. -> (deps, problems)."""
    problems = []
    inv = try_import("src.bot.inventory", problems)
    data = try_import("src.mft.data", problems)
    kill = try_import("src.mft.kill_switch", problems)
    backtest = try_import("src.mft.backtest", problems)
    exe = try_import("src.live.executor", problems)
    last_day = (lambda: data.sessions()["date"].max()) if hasattr(data, "sessions") else None
    return make_deps(step=getattr(inv, "step", None), hour_volume=getattr(data, "hour_usd_volume_5d", None),
                     kill_active=getattr(kill, "active", None), executor=getattr(exe, "execute", None), last_data_day=last_day,
                     kill_list_date=(lambda: kill.ACCESSED) if hasattr(kill, "ACCESSED") else None,
                     daily_vol=getattr(data, "sigma_daily_20", None), dividends=getattr(backtest, "_dividends", None)), problems


def inventory_params(cfg):
    """The overrides handed to inventory.step. A long-only (unhedged) book has no short side, so the balance rule would scale it to
    zero: it is off there, as in the backtest and in webull_paper.build_params."""
    params = dict(cfg.params)
    if cfg.variant == "unhedged":
        params.setdefault("neutral_tol", 1.0)
    return params


def param_in_force(params, name):
    """One inventory parameter: the override in `params`, else the inventory default, else None (module not usable)."""
    if name in params:
        return params[name]
    try:
        return importlib.import_module("src.bot.inventory").DEFAULTS[name]
    except Exception:
        return None


def fake_step(state, inputs, params=None):
    """Stand-in for inventory.step when src/bot/inventory.py is missing (dry run only): no orders, state unchanged."""
    return dict(state), [], {"fake": True, "now_ts": inputs["now_ts"]}


def check_quote(q, now_ts, max_age_s=MAX_QUOTE_AGE_S):
    """'' if the quote can be traded on, else the reason it cannot."""
    if not q:
        return "no quote"
    bid, ask = number(q.get("bid")), number(q.get("ask"))
    if not bid or not ask or bid <= 0 or ask <= 0:
        return "no two-sided quote"
    if ask < bid:
        return "crossed quote"
    spread_bp = (ask - bid) / ((ask + bid) / 2) * 10_000
    if spread_bp > MAX_SPREAD_BPS:
        return "spread %.0f bp is wider than %.0f bp" % (spread_bp, MAX_SPREAD_BPS)
    if q.get("ts") is not None:
        age = (utc(now_ts) - utc(q["ts"])).total_seconds()
        if age > max_age_s:
            return "quote is %.0f s old" % age
    return ""


# ----------------------------------------------------------------------------------------------- orders
def usd_orders_to_shares(orders, held, quotes, marks, blocked=None, no_adds=None):
    """K2 dollar orders [{'stock','usd'}] -> rows {'stock','side','shares','limit','usd','note'}.
    BUY at the ask, SELL at the bid (marketable limit at the touch). Whole shares, rounded DOWN. A row with shares 0 is
    skipped and `note` says why. A reducing order is capped at the shares held; one that would flip a position through zero
    only closes it now (the other side opens on a later step), as in src/bot/webull_paper.py.
    held = {stock: signed shares}, quotes = usable quotes only, marks = {stock: price}, blocked = {stock: reason},
    no_adds = {stock: reason}: only an order that reduces the position goes out."""
    blocked = blocked or {}
    rows = []
    for o in orders:
        stock, usd = o["stock"], float(o["usd"])
        if usd == 0:
            continue
        side = "BUY" if usd > 0 else "SELL"
        row = {"stock": stock, "side": side, "shares": 0, "limit": None, "usd": usd, "note": ""}
        rows.append(row)
        if not math.isfinite(usd):
            row["note"] = "skipped: order amount is not a number"
            continue
        if stock in blocked:
            row["note"] = "skipped: " + blocked[stock]
            continue
        q = quotes.get(stock)
        px = (q["ask"] if side == "BUY" else q["bid"]) if q else None
        if not px:
            row["note"] = "skipped: no usable quote"
            continue
        row["limit"] = px
        h = held.get(stock, 0.0)
        cur = h * (marks.get(stock) or px)                    # dollars held now (signed)
        reducing = h != 0 and (usd > 0) == (h < 0)
        if not reducing and stock in (no_adds or {}):
            row["note"] = "skipped: " + no_adds[stock]
            continue
        if reducing and abs(usd) >= abs(cur) - 1.0:           # the order closes the position (or would go past zero)
            shares = int(abs(h))
            row["note"] = "closes the position" + ("; the other side opens on a later step" if abs(usd) > abs(cur) + px else "")
        else:
            shares = int(abs(usd) // px)
            if reducing:
                shares = min(shares, int(abs(h)))
        if shares < 1:
            row["note"] = "skipped: under 1 share ($%.0f)" % abs(usd)
            continue
        row["shares"] = shares
    return rows


def close_orders(stocks, held, quotes):
    """Orders that flatten `stocks`: the bid alone is enough to sell, the ask alone to buy (limit None = not even that)."""
    rows = []
    for s in stocks:
        h = held.get(s, 0.0)
        if int(abs(h)) < 1:
            continue
        side = "SELL" if h > 0 else "BUY"
        touch = number((quotes.get(s) or {}).get("bid" if side == "SELL" else "ask"))
        rows.append({"stock": s, "side": side, "shares": int(abs(h)), "limit": touch if touch and touch > 0 else None,
                     "usd": 0.0, "note": "flatten (kill switch)"})
    return rows


# --- the balance of long and short. inventory.step balances its TARGETS; an order that is skipped, refused or not filled would
# leave its hedge alone in the book. Books here are {stock: signed dollars}; killed stocks are left out (their rule is zero).
def dollar_book(held, marks, killed=()):
    return {s: 0.0 if s in killed else n * marks.get(s, 0.0) for s, n in held.items()}


def long_short(book):
    return sum(v for v in book.values() if v > 0), sum(-v for v in book.values() if v < 0)


def planned_book(book, orders, killed=()):
    """The book the inventory step asks for: every order done in full, also one that takes a position through zero (the loop only
    closes it now, see usd_orders_to_shares, so its hedge has to wait too)."""
    usd = {o["stock"]: float(o["usd"]) for o in orders if o["stock"] not in killed}
    return {s: v + usd.get(s, 0.0) for s, v in book.items()}


def excess_side(plan, book, tol, marks):
    """('BUY' | 'SELL', dollars): how much too large the long ('BUY') or short ('SELL') side of `book` is; dollars 0 = in balance.
    A side may be as large as the other one, or larger in the ratio of `plan`: orders are capped by the hour's volume, so a book
    may be planned to grow unevenly. Up to tol x gross plus one share per stock does not count (rounding)."""
    (pl, ps), (bl, bs) = long_short(plan), long_short(book)
    side, large, small, p_large, p_small = ("BUY", bl, bs, pl, ps) if bl >= bs else ("SELL", bs, bl, ps, pl)
    room = small * max(1.0, p_large / p_small) if p_small > 0 else max(small, p_large)
    usd = large - room
    return side, usd if usd > tol * (large + small) + sum(marks.get(s, 0.0) for s in plan) else 0.0


def wanted_gross(ilog, cap, tol):
    """Dollars (long + short) of the book the signals ask for, under the cap. The targets of ONE step can be smaller, because the
    hour's volume limits them too: a small account would be filled over several steps before anybody said that the book is too big."""
    long_, short_ = long_short(ilog.get("net") or {})
    wish = long_ + short_ if tol is None or tol >= 1 else 2 * min(long_, short_)
    return max(number(ilog.get("gross")) or 0.0, min(wish, cap or wish))


def cut_openings(rows, plan, book, held, tol, marks, why):
    """Reduce the orders that open or add on the side that would end too large, all by the same factor. rows = orders still to send,
    book = what is held now. Orders that reduce a position are never touched."""
    end = dict(book)
    for r in rows:
        if r["stock"] in end:
            end[r["stock"]] += r["shares"] * marks.get(r["stock"], 0.0) * (1 if r["side"] == "BUY" else -1)
    side, usd = excess_side(plan, end, tol, marks)
    sign = 1 if side == "BUY" else -1
    adding = [r for r in rows if r["side"] == side and r["shares"] >= 1 and held.get(r["stock"], 0.0) * sign >= 0]
    total = sum(r["shares"] * marks.get(r["stock"], 0.0) for r in adding)
    if not usd or not total:
        return
    keep = max(1.0 - usd / total, 0.0)
    for r in adding:
        r["note"] = "cut from %d to %d shares: %s" % (r["shares"], int(r["shares"] * keep), why)
        r["shares"] = int(r["shares"] * keep)


def fallback_execute(broker, orders, now_ts):
    """No executor available: ONE marketable limit per order at the touch. Returns one result dict per order."""
    stamp = pd.Timestamp(now_ts).strftime("%H%M")
    results = []
    for o in orders:
        row = {"stock": o["stock"], "side": o["side"], "shares": o["shares"], "limit": o["limit"]}
        try:
            row["order_id"] = broker.place_limit(o["stock"], o["side"], o["shares"], o["limit"], "live%s-%s" % (stamp, o["stock"]))
        except Exception as err:                              # one rejected order must not stop the others
            row["error"] = "%s: %s" % (type(err).__name__, err)
            row["order_id"] = getattr(err, "order_id", None)  # no clear answer: this order may be working
        results.append(row)
    return results


# ----------------------------------------------------------------------------------------------- the loop
class LiveLoop:
    """Holds the state of one trading day. step(now_ts) = one decision; run(times, now_fn, sleep_fn) = the whole day."""

    def __init__(self, broker, cfg, deps, log, now_fn=None, sleep_fn=None, say=None):
        self.broker, self.cfg, self.deps, self.log = broker, cfg, deps, log
        self.now_fn, self.sleep_fn = now_fn, sleep_fn         # the run's clock (run_day gives it; a replay's is virtual)
        self.say = say or (lambda line: None)                 # where alerts are printed (run_day gives print)
        self.account = which_account(broker, cfg)             # records of another account / mode in the same log are ignored
        records = log.read()
        self.equity0 = day_state(records, self.account)["equity0"]          # a restart keeps the day's starting equity
        self.book_marks, self.book_pnl = book_state(records, self.account)  # and the P&L of the four stocks so far
        self.gross0 = None                                    # gross exposure at this run's first step
        self.broker_errors = 0                                # failed steps in a row, by kind
        self.input_errors = 0
        self.halted = None                                    # the stop reason once the loop has stopped
        self.n_steps = 0
        self.events = None
        self.stops_path = stops.path_for(cfg.log_dir, self.account)
        self.stops = None                                     # state of the 2-sigma stop, loaded at the first decision
        self.marks = {}                                       # last good price per stock (to value a stock with a bad quote)
        self.last_fill_ts = None
        self.fills_logged = Counter()                         # fills already in the log (a step reads the fills more than once)
        self.order_refs = {}                                  # order id -> our mark when it was placed (the fill's reference price)
        self.kill_left = {}                                   # killed stocks still held after the last step
        self.orders_left = False                              # True = an order could not be cancelled when the loop stopped
        self.last_errors = []                                 # errors of the last step
        self._said = set()                                    # alerts already printed
        self._inputs_done = False                             # set once a step got as far as the inventory call
        self._fills_noted = False                             # the "fills are a guess" note is written once per run
        self._data_noted = False                              # same for the stale-hour-volume note
        self._bars_end = None                                 # last day of the stored minute bars, if that is long ago

    # --- small helpers
    def _b(self, name, *args):
        """Call a broker method; any error that is not a BrokerError becomes one."""
        try:
            return getattr(self.broker, name)(*args)
        except BrokerError:
            raise
        except Exception as err:
            raise BrokerError("%s: %s: %s" % (name, type(err).__name__, err))

    def stop_requested(self):
        return self.cfg.stop_path.exists()

    def _alert(self, rec, level, text):
        """Something the owner must see ('crit' or 'warn'): kept in the step's record for the dashboard, printed once."""
        rec.setdefault("alerts", []).append([level, text])
        if text not in self._said:
            self._said.add(text)
            self.say("%s: %s" % ("ALERT" if level == "crit" else "WARNING", text))

    def _stamp(self, now_ts):
        """Time for a log line written in the middle of a step: the run's clock if it has one, else the step's time."""
        return as_ny(self.now_fn()) if self.now_fn else now_ts

    def _exec_params(self, now_ts):
        """Params for executor.execute: the window end (last run + step budget, early-close aware), --ignore-hours, the run's
        clock, then cfg.executor_params on top. None if there is nothing to say (the executor then uses its own defaults)."""
        p = {}
        day = date_only(now_ts)
        ok, _, _ = day_info(day)
        if ok and "window_end" not in self.cfg.executor_params:      # last run (15:30, or 12:30 on an early close) + the step budget
            h, m = last_run_time(day)
            end = h * 60 + m + STEP_BUDGET_MIN
            p.update(window_end="%02d:%02d" % divmod(end, 60), window_end_inclusive=True)
        if self.cfg.ignore_hours:
            p["enforce_window"] = False
        if self.now_fn:
            p["now_fn"] = self.now_fn
        if self.sleep_fn:
            p["sleep_fn"] = self.sleep_fn
        p.update(self.cfg.executor_params)
        return p or None

    @contextlib.contextmanager
    def _order_log(self, now_ts):
        """While the executor works, write every order it places and every cancel that works to the day log (the executor
        itself logs nothing). Done by wrapping the two methods of the SAME broker object for the duration (the executor
        must get the real broker), then putting them back."""
        b, names = self.broker, ("place_limit", "cancel")
        try:
            real = {n: getattr(b, n) for n in names}
            had = {n: n in vars(b) for n in names}
        except (AttributeError, TypeError):                    # a broker we cannot wrap: no order lines, the trade still works
            yield
            return

        def note_order(oid, stock, side, shares, limit, tag, **more):
            self.order_refs[oid] = self.marks.get(stock)
            self.log.write(kind="order", ts=self._stamp(now_ts), order_id=oid, stock=stock, side=side, shares=shares,
                           limit=limit, tag=tag, ref_price=self.marks.get(stock), **more)

        def place(stock, side, shares, limit, tag):
            try:
                oid = real["place_limit"](stock, side, shares, limit, tag)
            except Exception as err:
                oid = getattr(err, "order_id", None)
                if oid is not None:                            # it may be working at the broker, so it must be in the log
                    note_order(oid, stock, side, shares, limit, tag, note="no clear answer from the broker: %s" % err)
                raise
            note_order(oid, stock, side, shares, limit, tag)
            return oid

        def cancel(order_id):
            done = real["cancel"](order_id)
            if done:
                self.log.write(kind="cancel", ts=self._stamp(now_ts), order_id=order_id)
            return done

        b.place_limit, b.cancel = place, cancel
        try:
            yield
        finally:
            for n in names:
                if had[n]:
                    setattr(b, n, real[n])
                else:
                    with contextlib.suppress(AttributeError):
                        delattr(b, n)

    def _fit_minutes(self, params, n_orders, now_ts, rec):
        """twap / participation: the orders of a step go out one after another and must be done before the next decision (and before
        the window ends), else whole decisions are missed. So each order gets at most an equal share of the time that is left."""
        name = {"twap": "twap_minutes", "participation": "participation_minutes"}.get(params.get("mode"))
        if name is None:
            return
        from src.live import executor as exe
        now, end = self._stamp(now_ts), now_ts + pd.Timedelta(minutes=self.cfg.interval_min - 1)
        if params.get("enforce_window", True):
            end = min(end, exe.window_bounds(now_ts, params)[1])
        share = max((end - now).total_seconds() / 60.0 / n_orders, 0.0)
        if share < float(params.get(name, exe.DEFAULTS[name])):
            params[name] = share
            if not any(n.startswith(name) for n in rec["notes"]):
                rec["notes"].append("%s cut to about %.1f minutes per order: %d order(s) must be done by %s"
                                    % (name, share, n_orders, as_ny(end).strftime("%H:%M")))

    def _send(self, orders, now_ts, rec, extra=None, later=0):
        """Executor if there is one (a failure there is a BrokerError, no fallback), else one limit per order at the touch.
        extra = executor params on top of all others; later = orders of this step that a second call will send."""
        if orders and self.stop_requested():
            rec["notes"].append("STOP file: %d order(s) not sent" % len(orders))
            return []
        if self.deps.executor is None:
            rec["executor"] = "fallback (src/live/executor.py not usable): one marketable limit at the touch"
            results = fallback_execute(self.broker, orders, now_ts)
            for r in results:                                  # the executor logs no orders itself; the fallback knows its ids
                if r.get("order_id"):
                    self.order_refs[r["order_id"]] = self.marks.get(r["stock"])
                    self.log.write(kind="order", ts=now_ts, order_id=r["order_id"], stock=r["stock"], side=r["side"],
                                   shares=r["shares"], limit=r["limit"], ref_price=self.marks.get(r["stock"]))
            return results
        rec["executor"] = "executor"
        results = []
        with self._order_log(now_ts):
            for o in sorted(orders, key=lambda o: o["side"] == "BUY"):            # sells first, like executor.execute_orders
                if self.stop_requested():
                    rec["notes"].append("STOP file: %d order(s) not sent" % (len(orders) - len(results)))
                    break
                params = {"stop_fn": self.stop_requested, "max_spread_bps": MAX_SPREAD_BPS, "decision_price": o["limit"],
                          **(self._exec_params(now_ts) or {}), **(extra or {})}    # our spread rule and price still hold when it sends
                self._fit_minutes(params, len(orders) - len(results) + later, now_ts, rec)
                try:
                    res = self.deps.executor(self.broker, o["stock"], o["side"], o["shares"], params)
                except Exception as err:                                           # this order failed; the others still go
                    res = {"stock": o["stock"], "side": o["side"], "status": "error", "error": "%s: %s" % (type(err).__name__, err)}
                results.append(res)
                status = res.get("status") if isinstance(res, dict) else None
                if status not in (None, "filled", "partial", "error"):             # unfilled / outside_window / no_quote ...
                    drop = " - ORDER DROPPED, the step ran past the executor window" if status == "outside_window" else ""
                    rec.setdefault("notes", []).append("%s %s %s: executor status %s%s" % (o["stock"], o["side"], o["shares"], status, drop))
        return results

    def _open_orders(self):
        """The open orders in our four stocks. The owner's orders in other stocks are not ours to touch."""
        return [o for o in self._b("open_orders") if o.get("stock") in STOCKS]

    def _cancel_open(self, now_ts):
        """Cancel every open order in our four stocks and wait until they are gone (an order that still fills after we read the
        positions would be traded twice). Returns (ids cancelled, stocks that still have an open order)."""
        opened = self._open_orders()
        done = [o["order_id"] for o in opened if self._b("cancel", o["order_id"])]
        for oid in done:
            self.log.write(kind="cancel", ts=now_ts, order_id=oid)
        left = self._open_orders() if opened else []
        for _ in range(CANCEL_WAIT_S):
            if not any(o["order_id"] in done for o in left):  # nothing to wait for (a refused cancel will not get better)
                break
            (self.sleep_fn or time.sleep)(1.0)
            left = self._open_orders()
        return done, {o["stock"] for o in left}

    def _positions(self, expected=None):
        """{stock: signed shares} of our four stocks, 0 = flat. expected = {stock: shares} that our fills say: the account may show a
        fill some seconds late, so ask again for up to CANCEL_WAIT_S seconds until it does (then the reply counts as it is)."""
        for _ in range(CANCEL_WAIT_S if expected else 0):
            held = self._positions()
            if all(abs(held[s] - n) < 1 for s, n in expected.items()):
                return held
            (self.sleep_fn or time.sleep)(1.0)
        positions = self._b("positions")
        held = {}
        for s in STOCKS:
            n = number(positions.get(s, 0))
            if n is None:
                raise BrokerError("position of %s is not a number: %r" % (s, positions.get(s)))
            held[s] = n
        return held

    # --- one decision
    def step(self, now_ts):
        """One step. Never raises; returns the record that was written to the log."""
        now_ts = pd.Timestamp(now_ts)
        now_ts = now_ts.tz_localize(NY) if now_ts.tzinfo is None else now_ts.tz_convert(NY)
        self.n_steps += 1
        self._inputs_done = False
        rec = {"kind": "step", "ts": now_ts, "n": self.n_steps, "mode": self.cfg.mode, "notes": [], "errors": []}
        broker_failed = input_failed = False
        try:
            self._plan_and_send(now_ts, rec)
        except BrokerError as err:
            broker_failed = True
            rec["errors"].append("broker: %s" % err)
        except InputError as err:
            input_failed = True
            rec["errors"].append("input: %s" % err)
        except Exception as err:                              # a bug must not kill the loop silently; counts as an input error
            input_failed = True
            rec["errors"].append("bug: %s: %s" % (type(err).__name__, err))
        # "in a row": a step where the broker answered resets the broker streak; one where the inputs were built resets the other
        self.broker_errors = self.broker_errors + 1 if broker_failed else 0
        if input_failed:
            self.input_errors += 1
        elif self._inputs_done:
            self.input_errors = 0
        rec["broker_error_streak"], rec["input_error_streak"] = self.broker_errors, self.input_errors
        self.last_errors = rec["errors"]
        self._kill_alerts(rec)
        if self.halted is None and self.broker_errors >= self.cfg.max_errors:
            self._halt("broker_error_streak", now_ts, detail=rec["errors"][-1])
        if self.halted is None and self.input_errors >= self.cfg.max_errors:
            self._halt("input_error_streak", now_ts, detail=rec["errors"][-1])
        rec["halted"] = self.halted
        self.log.write(**rec)
        return rec

    def _plan_and_send(self, now_ts, rec):
        cfg, deps = self.cfg, self.deps
        if cfg.send and (deps.step is None or deps.kill_active is None or deps.hour_volume is None):
            raise InputError("--paper needs the inventory step, the kill switch and the hour volumes (a module is missing)")

        # 1. kill switch flags, then a clean slate (send mode only: a dry run never changes anything at the broker)
        kill, kill_error = {s: False for s in STOCKS}, None
        if deps.kill_active is None:
            rec["notes"].append("kill switch module missing: not applied (dry run only)")
        else:
            try:
                kill = {s: bool(deps.kill_active(s, now_ts)) for s in STOCKS}
            except Exception as err:
                kill_error = "kill switch could not be read: %s: %s" % (type(err).__name__, err)
        killed = [s for s in STOCKS if kill[s]]
        if not kill_error:                                              # unknown must not look like "off"
            rec["kill_active"] = kill
        left_open = set()
        if cfg.send:
            ids, left_open = self._cancel_open(now_ts)
            rec["cancelled"] = len(ids)
        else:
            n_open = len(self._b("open_orders"))
            if n_open:
                rec["notes"].append("dry run: %d open order(s) at the broker were left alone" % n_open)

        # 2. out of the killed stocks, before anything else can go wrong: this needs no other price and no valuation
        held_before = held = self._positions()
        if killed and not cfg.flatten_on_kill:
            self._halt("kill_switch", now_ts, detail="active for %s; the positions are left alone (--no-flatten-on-kill)"
                       % ", ".join(killed))
            return
        cash = cash_error = None
        try:                                                            # now, together with the positions: right after an order one of
            cash = number(self._b("cash"))                              # the two may be late, and the account would seem to jump
        except BrokerError as err:
            cash_error = err                                            # it fails the step, but only after the flatten
        if killed:
            held = self._flatten_killed(killed, held, left_open, now_ts, rec)
        elif not kill_error:                                            # no kill any more: these stocks may be held again
            self.kill_left = {}

        # 3. quotes and the value of the account (as it was before the flatten)
        if cash_error:
            raise cash_error
        quotes = self._b("quotes", STOCKS)
        if cash is None:
            raise BrokerError("cash is not a number")
        rec["positions"], rec["cash"] = held_before, cash
        problems = {s: check_quote(quotes.get(s), now_ts, cfg.max_quote_age_s) for s in STOCKS}
        good = {s: quotes[s] for s in STOCKS if not problems[s]}
        rec["quotes"] = {s: {"bid": (quotes.get(s) or {}).get("bid"), "ask": (quotes.get(s) or {}).get("ask"),
                             "ts": (quotes.get(s) or {}).get("ts"), "problem": problems[s]} for s in STOCKS}
        marks = {}
        for s in STOCKS:
            if not problems[s]:
                price = (good[s]["bid"] + good[s]["ask"]) / 2
            else:
                last = number((quotes.get(s) or {}).get("last"))
                price = last if last and last > 0 else self.marks.get(s)
            if price:
                self.marks[s] = marks[s] = price
            if held_before[s] != 0 and not price:
                raise InputError("no price for %s, which is held (%s)" % (s, problems[s] or "no mark"))
        equity = cash + sum(held_before[s] * marks[s] for s in STOCKS if held_before[s] != 0)
        gross = sum(abs(held_before[s] * marks[s]) for s in STOCKS if held_before[s] != 0)
        self.gross0 = gross if self.gross0 is None else self.gross0
        # P&L of the four stocks alone: what was held since the last step x its price move. Cash that comes or goes cannot hide it.
        self.book_pnl += sum(held_before[s] * (marks[s] - self.book_marks[s]) for s in marks if s in self.book_marks)
        self.book_marks.update(marks)
        if self.equity0 is None:
            self.equity0 = equity
            self.log.write(kind="start", ts=now_ts, equity0=equity, capital=cfg.capital or equity, loss_pct=cfg.loss_pct,
                           account_key=self.account)
        capital = cfg.capital or self.equity0
        if capital <= 0:
            raise InputError("capital is %s" % capital)
        pnl, limit = equity - self.equity0, cfg.loss_pct * capital
        rec.update(equity=equity, pnl=pnl, book_pnl=self.book_pnl, loss_limit=limit)
        logged = self.log.write(kind="account", ts=now_ts, cash=cash, positions=held_before, equity=equity, marks=self.book_marks,
                                book_pnl=self.book_pnl, account_key=self.account)

        # 4. risk stops, then everything that must be readable before a new order
        if min(pnl, self.book_pnl) <= -limit:
            self._halt("daily_loss_limit", now_ts, detail="limit -%.2f, pnl of the account %.2f, of the four stocks alone %.2f (trading "
                       "costs, or cash that moved outside this loop, make the difference)" % (limit, pnl, self.book_pnl))
            return
        cap = param_in_force(cfg.params, "gross_cap_usd")
        if cap and gross > GROSS_OVER_CAP * max(cap, self.gross0):              # a book that was too big at the start is kept
            self._halt("gross_over_cap", now_ts, detail="gross $%s, cap $%s: this loop cannot have built that; check the positions"
                       % (format(gross, ",.0f"), format(cap, ",.0f")))
            return
        if kill_error:
            raise InputError(kill_error)
        if cfg.send and not logged:
            raise InputError("the day log cannot be written: no new orders")

        # 5. inputs of the inventory step
        if self.events is None:
            try:
                self.events = deps.load_events(cfg.variant, cfg.events_path)
            except Exception as err:
                raise InputError("cannot read the events: %s: %s" % (type(err).__name__, err))
        stop_hit, no_adds = self._check_stops(now_ts, marks, held_before, rec)      # first: a missing volume must not hide a hit
        if deps.hour_volume is None:
            raise InputError("hour volume function missing (src/mft/data.py)")
        vol = {}
        for s in STOCKS:
            try:
                v = number(deps.hour_volume(s, now_ts))
            except Exception as err:
                raise InputError("hour volume for %s: %s: %s" % (s, type(err).__name__, err))
            if v is None or v <= 0:
                raise InputError("no usable hour volume for %s (got %r): cannot size orders" % (s, v))
            vol[s] = v
        self._note_data_age(now_ts, rec)
        self._alert_old_lists(now_ts, rec)
        current_usd = {s: held[s] * marks.get(s, 0.0) for s in STOCKS}
        inputs = {"events": self.events, "now_ts": now_ts, "hour_usd_volume_5d": vol, "hour_usd_volume_now": vol,
                  "stop_hit": stop_hit, "kill_active": kill}
        step_fn = deps.step
        if step_fn is None:
            step_fn = fake_step
            rec["notes"].append("src/bot/inventory.py not usable: empty fake step (dry run only)")
        try:
            _, usd_orders, ilog = step_fn({"current": current_usd, "step": self.n_steps - 1}, inputs, inventory_params(cfg))
        except Exception as err:
            raise InputError("inventory.step failed: %s: %s" % (type(err).__name__, err))
        self._inputs_done = True
        rec["log"], rec["orders"] = ilog, usd_orders                   # names the dashboard reads (inventory log / K2 orders)
        rec["gross_cap_usd"] = cap
        tol = param_in_force(inventory_params(cfg), "neutral_tol")
        target_gross = wanted_gross(ilog, cap, tol) if isinstance(ilog, dict) else 0.0
        if target_gross > equity:
            text = "the target gross ($%.0f) is larger than the account's buying power / equity ($%.0f); use --gross-cap to fit it" \
                   % (target_gross, equity)
            self._alert(rec, "warn", text)
            if cfg.send and target_gross > MAX_GROSS_TO_EQUITY * equity:
                self._halt("too_big_for_account", now_ts, detail=text)
                return

        # 6. dollars -> shares -> broker
        blocked = {s: problems[s] for s in STOCKS if problems[s]}
        for s in left_open:
            blocked[s] = "an old order is still working"
        for s in killed:
            blocked[s] = "kill switch: closed separately"
        rows = usd_orders_to_shares(usd_orders, held, good, marks, blocked, no_adds)
        balance = None                                                  # what the balance of the real book is measured against
        if isinstance(ilog, dict) and ilog.get("targets") and tol is not None and tol < 1:
            book = dollar_book(held, marks, killed)
            balance = {"plan": planned_book(book, usd_orders, killed), "tol": tol, "marks": marks, "killed": killed}
            cut_openings(rows, balance["plan"], book, held, tol, marks, "the other side is not sent in full")
        rec["share_orders"] = rows
        to_send = [r for r in rows if r["shares"] >= 1]
        gate = "" if cfg.ignore_hours else order_gate(now_ts)                  # weekend / holiday / early-close afternoon / bad calendar
        rec["market"] = gate or "open"
        if cfg.send and to_send and gate:
            rec["notes"].append("market closed for orders (%s): %d order(s) planned, nothing sent" % (gate, len(to_send)))
        elif cfg.send and to_send:
            rec["exec"] = self._trade(to_send, held, balance, now_ts, rec)
        elif to_send:
            rec["notes"].append("dry run: %d order(s) planned, nothing sent" % len(to_send))
        if cfg.send:
            self._read_fills(rec, now_ts)
            if "exec" in rec:
                self._log_account_after(rec, now_ts, marks)
            if balance:
                usable = {s: q for s, q in good.items() if s not in left_open}
                self._check_balance(balance, held, usable, vol, gate, now_ts, rec)
            done = rec.get("exec", []) + rec.get("trim", [])
            bad = [r for r in done if isinstance(r, dict) and r.get("error")]
            if bad:                                                     # only now: the good orders of this step are in the log
                raise BrokerError("%d of %d order(s) failed: %s" % (len(bad), len(done), bad[0]["error"]))

    # --- the stop at 2 sigma
    def _check_stops(self, now_ts, marks, held, rec):
        """The backtest's stop at this decision, see src/live/stops.py. Returns (stop_hit for the inventory step, {stock: why nothing
        may be added to it}). Any error stops the orders of this step: "unknown" must never look like "no stop is hit"."""
        cfg, deps, params = self.cfg, self.deps, inventory_params(self.cfg)
        rec["stop_hit"] = None                                          # the dashboard shows that as "not reported"
        if not cfg.use_stops or deps.step is None:                      # (the fake step of a dry run trades nothing)
            return {}, {}
        sources = (getattr(deps, "daily_vol", None), getattr(deps, "dividends", None))
        try:
            if self.stops is None:
                flat = not any(abs(n) >= 1 for n in held.values())
                self.stops, lost = stops.load(self.stops_path, self.account, now_ts, self.events, flat, lambda: stops.replay(
                    self._past_decisions(now_ts), self.events, *sources, params))
                if lost:
                    self._alert(rec, "crit", "The saved state of the 2-sigma stop is lost: %s. It is rebuilt from the day logs, as far as "
                                "they tell it" % lost)
            before = {key for key, st in self.stops.items() if st["hit"]}
            hit, blind = stops.check(self.stops, self.events, now_ts, marks, *sources, params)
        except Exception as err:
            raise InputError("the 2-sigma stop cannot be checked: %s: %s" % (type(err).__name__, err))
        rec["stop_hit"] = hit
        for source, stock in [key for key, on in hit.items() if on and key not in before]:
            self._alert(rec, "warn", "Stop hit: %s moved too far against the signal %s (now %.2f, start price %.2f). %s holds none of it "
                        "until its next signal" % (stock, source, marks[stock], self.stops[source, stock]["ref"], source))
        if self.stops and (cfg.ignore_hours or not order_gate(now_ts)):          # a look at night must not become a start price
            try:
                stops.write(self.stops_path, self.account, now_ts, self.stops)
            except OSError as err:
                blind = dict.fromkeys(STOCKS, "the state of its stop cannot be saved (%s)" % err)
        for stock, why in blind.items():
            self._alert(rec, "crit", "Nothing is added to %s: %s. See src/live/stops.py" % (stock, why))
        return hit, blind

    def _past_decisions(self, now_ts):
        """[(time, marks, shares held)] of the earlier decisions of this account, from the day logs, oldest first. A log that cannot be
        read may hide a decision, so then there is none at all: the past is not known."""
        out = []
        for day in {p.name[:10] for p in Path(self.cfg.log_dir).glob("????-??-??*.jsonl")}:
            try:
                records = DayLog(Path(self.cfg.log_dir) / (day + ".jsonl")).read()
            except OSError:
                return []
            for r in records:
                if r.get("kind") == "account" and r.get("account_key") == self.account and isinstance(r.get("marks"), dict):
                    ts = as_ny(utc(r["ts"]))
                    if ts < now_ts and (self.cfg.ignore_hours or inside_window(ts)):
                        out.append((ts, {s: p for s, p in r["marks"].items() if number(p)}, r["positions"]))
        return sorted(out, key=lambda d: d[0])

    # --- kill switch
    def _flatten_killed(self, killed, held, left_open, now_ts, rec):
        """The kill-switch rule is "hold zero", so close the killed stocks now, at any quote. An order that does not fill is followed
        by another one at the new touch, FLATTEN_ROUNDS times in this step and again in every later step, until the stock is flat.
        Another one in the SAME step only if it is certain what the last one did (the executor says 'settled') and the positions show
        it: a positions reply that is some seconds late would sell the same shares twice, and every later step would double the error.
        Nothing here fails the step (the other stocks must still be balanced): why shares are left is written to
        rec['flatten_left'] and raised as an alert. Returns the positions afterwards."""
        rows = close_orders(killed, held, {})
        gate = "" if self.cfg.ignore_hours else order_gate(now_ts)
        why = {r["stock"]: "an old order is still working" if r["stock"] in left_open else "" for r in rows}
        if not self.cfg.send:
            rec["flatten_would"] = rows
            why = dict.fromkeys(why, "dry run")
        elif gate:
            why = dict.fromkeys(why, "market closed for orders (%s)" % gate)
        elif rows:
            rec["flatten"], no_more = [], set(left_open)                # no_more = stocks that get no (other) order in this step
            for _ in range(FLATTEN_ROUNDS if self.deps.executor is not None else 1):
                todo = [r["stock"] for r in close_orders(killed, held, {}) if r["stock"] not in no_more]
                if self.stop_requested():
                    why.update(dict.fromkeys(todo, "STOP file"))
                    break
                if not todo:
                    break
                try:
                    quotes = self._b("quotes", todo)
                except BrokerError as err:                              # the executor asks again by itself
                    quotes = {}
                    why.update(dict.fromkeys(todo, str(err)))
                rows = close_orders(todo, held, quotes)
                for r in rows:                                          # a stock with one side only may have no other price
                    if r["limit"] is not None:
                        self.marks.setdefault(r["stock"], r["limit"])
                if self.deps.executor is None:                          # the fallback needs a limit price from here
                    why.update({r["stock"]: "no bid to sell to / no ask to buy from" for r in rows if r["limit"] is None})
                    rows = [r for r in rows if r["limit"] is not None]
                expected = {}                                           # what must be left after an order we are sure about
                for res in self._send(rows, now_ts, rec, FLATTEN_PARAMS):
                    rec["flatten"].append(res)
                    s = res.get("stock") if isinstance(res, dict) else None
                    if s not in todo:                                   # a result that names no stock: nothing is certain
                        no_more.update(todo)
                        continue
                    said = [str(res.get("status") or "order sent")] + list(res.get("notes") or [])[-1:]
                    why[s] = str(res.get("error") or "; ".join(said))
                    filled = number(res.get("filled")) if res.get("settled") else None
                    if filled is None:
                        no_more.add(s)
                        why[s] += "; it is not certain what became of the order, so there was no second one"
                    else:
                        expected[s] = held[s] - math.copysign(filled, held[s])
                try:
                    held = self._positions(expected)
                except BrokerError as err:
                    why.update(dict.fromkeys(todo, "positions unknown after the order: %s" % err))
                    break
                for s, n in expected.items():
                    if abs(held[s] - n) >= 1:
                        no_more.add(s)
                        why[s] += ", but the account does not show it: %s should be left, so there was no second order" % format(n, ",.0f")
            self._read_fills(rec, now_ts)
            self._log_account_after(rec, now_ts, self.marks)
        self.kill_left = rec["flatten_left"] = {s: {"shares": held[s], "why": why.get(s) or "not tried"}
                                                for s in killed if abs(held[s]) >= 1}
        return held

    def _kill_alerts(self, rec):
        """A loud line for every killed stock at every step, also when it is flat: the rest of the book goes on without it."""
        for s in [s for s, on in (rec.get("kill_active") or {}).items() if on and self.halted != "kill_switch"]:
            left = rec.get("flatten_left")
            if left is None:
                self._alert(rec, "crit", "Kill switch is ON for %s, but the account could not be read: nothing was closed" % s)
            elif s in left:
                again = ". Every step tries again" if self.cfg.send else ""
                self._alert(rec, "crit", "Kill switch is ON for %s and %s shares are still held (%s)%s"
                            % (s, format(left[s]["shares"], ",.0f"), left[s]["why"], again))
            else:
                self._alert(rec, "warn", "Kill switch is ON for %s: it is held at zero, the other stocks are traded without it" % s)

    # --- the orders of a step
    def _trade(self, orders, held, balance, now_ts, rec):
        """Send the orders, sells first (they free cash). If a sell was not done in full, the buys that add to the long side are cut to
        what the short side can carry, so a refused short does not leave its hedge alone in the book."""
        if self.deps.executor is None:
            return self._send(orders, now_ts, rec)
        buys = [o for o in orders if o["side"] == "BUY"]
        results = self._send([o for o in orders if o["side"] == "SELL"], now_ts, rec, later=len(buys))
        if balance and buys and any(not isinstance(r, dict) or r.get("status") != "filled" for r in results):
            try:
                now_held = self._positions()
            except BrokerError as err:                                  # then trust the fills the executor saw
                rec["notes"].append("positions unknown after the sells (%s)" % err)
                now_held = dict(held)
                for r in results:
                    if isinstance(r, dict) and r.get("stock") in held:
                        now_held[r["stock"]] -= number(r.get("filled")) or 0.0
            cut_openings(buys, balance["plan"], dollar_book(now_held, balance["marks"], balance["killed"]), now_held, balance["tol"],
                         balance["marks"], "a sell order was not filled in full")
        return results + self._send([o for o in buys if o["shares"] >= 1], now_ts, rec)

    def _check_balance(self, balance, held, quotes, vol, gate, now_ts, rec):
        """Is the real book as balanced as planned? If one side is too large (an order on the other side was refused, skipped or not
        filled), reduce it and say so. It only trades when the positions and the fills tell the same story."""
        def look(positions):
            book = dollar_book(positions, balance["marks"], balance["killed"])
            return (*excess_side(balance["plan"], book, balance["tol"], balance["marks"]), book)

        results = rec.get("exec", [])
        after = rec["positions_after"] if "exec" in rec else held
        if after is None:
            self._alert(rec, "warn", "The positions could not be read after the orders: nobody checked whether long and short still match")
            return
        expected = dict(held)
        known = all(isinstance(r, dict) and r.get("stock") in held and number(r.get("filled")) is not None for r in results)
        for r in results if known else []:
            expected[r["stock"]] += number(r["filled"]) * (1 if r.get("side") == "BUY" else -1)
        side, usd, book = look(after)
        if known:                                                       # the account can be late: then the fills know it first
            side, usd, book = max(look(expected), (side, usd, book), key=lambda x: x[1])
        if not usd:
            if excess_side(dict.fromkeys(book, 0.0), book, balance["tol"], balance["marks"])[1]:
                self._alert(rec, "warn", "The book is one-sided for now, as planned, because the hour's volume limits an order: "
                            "long $%s, short $%s" % tuple(format(v, ",.0f") for v in long_short(book)))
            return
        if gate:
            why = "; the market is closed for orders"
        elif getattr(self.broker, "fills_estimated", False):
            why = "; the fills are only estimated from the positions, so nothing was trimmed"
        elif not known or any(abs(after[s] - expected[s]) >= 1 for s in held):
            why = "; the positions do not match the fills yet, so nothing was trimmed"
        else:
            why, sign = "", 1 if side == "BUY" else -1
            on_side = {s: abs(v) for s, v in book.items() if v * sign > 0 and s in quotes}
            part = min(usd / sum(on_side.values()), 1.0) if on_side else 0.0
            most = param_in_force(self.cfg.params, "part_cap") or 0.0   # like any order: at most this share of the hour's volume
            trims = [{"stock": s, "usd": -sign * min(v * part, most * vol[s])} for s, v in on_side.items()]
            rows = [r for r in usd_orders_to_shares(trims, after, quotes, balance["marks"]) if r["shares"] >= 1]
            if rows:
                rec["trim_orders"], rec["trim"] = rows, self._send(rows, now_ts, rec, {"mode": "touch"})
                self._read_fills(rec, now_ts)
                self._log_account_after(rec, now_ts, balance["marks"])
                if rec["positions_after"] is not None:
                    _, usd, book = look(rec["positions_after"])
        text = "long $%s, short $%s" % tuple(format(v, ",.0f") for v in long_short(book))
        if usd:
            self._alert(rec, "crit", "The book is one-sided after this step: %s%s" % (text, why))
        else:
            self._alert(rec, "warn", "One side came out smaller than planned (an order was refused, skipped, not filled or only closed a "
                        "position), so the larger side was reduced: now %s" % text)

    def _log_account_after(self, rec, now_ts, marks):
        """After orders went out: a 'snapshot' line (same fields as 'account', which the dashboard reads the same way) with the
        positions and cash AFTER them, so the dashboard's latest account line is not one step behind. Information only, so a
        failure here is a note, not an error."""
        rec["positions_after"] = rec["equity_after"] = None
        try:
            rec["positions_after"] = held = self._positions()
            cash = number(self._b("cash"))
            price = {s: marks.get(s) or self.marks.get(s) for s in STOCKS if held[s] != 0}
            equity = None if cash is None or None in price.values() else cash + sum(held[s] * p for s, p in price.items())
        except Exception as err:
            rec["notes"].append("account after the orders unknown (%s: %s)" % (type(err).__name__, err))
            return
        rec["equity_after"] = equity
        self.log.write(kind="snapshot", ts=self._stamp(now_ts), cash=cash, positions=held, equity=equity, after_orders=True)

    def _note_data_age(self, now_ts, rec):
        """Once per run: say so if the stored minute bars (the source of the hour volumes and of the stop's volatility) end several
        sessions before today. Both are then those of an older date: sizes and stop distances are rough. Information only."""
        if self._data_noted or getattr(self.deps, "last_data_day", None) is None:
            return
        self._data_noted = True
        try:
            from src.lib import calendar as nyse
            last, today = pd.Timestamp(self.deps.last_data_day()).normalize(), date_only(now_ts)
            missing = len(nyse.trading_days(last + pd.Timedelta(days=1), today - pd.Timedelta(days=1)))
        except Exception:
            return
        if missing > MAX_STALE_SESSIONS:
            self._bars_end = last.date()
            rec["notes"].append("hour volumes are stale: the stored 1-minute bars end %s, %d session(s) before today; refresh "
                                "data/raw/databento/ohlcv-1m (the cache rebuilds itself) or sizes, limits and stop distances are rough"
                                % (last.date(), missing))

    def _alert_old_lists(self, now_ts, rec):
        """The signal table, the take-over list and the minute bars are files built by hand: say so in every step when they are old.
        Nothing else would show it, because the loop goes on trading the fading signals and simply never sees a newer take-over."""
        def sessions_since(day):
            from src.lib import calendar as nyse
            first, last = date_only(day) + pd.Timedelta(days=1), date_only(now_ts) - pd.Timedelta(days=1)
            return len(nyse.trading_days(first, last)) if first <= last else 0

        with contextlib.suppress(Exception):                            # information only
            known = self.events["info_ts"][self.events["info_ts"] < utc(now_ts)]
            if not len(known):
                self._alert(rec, "warn", "The signal table has no signal up to now: every target is zero, so the book is closed")
            elif sessions_since(as_ny(known.max())) > MAX_SIGNAL_AGE_SESSIONS:
                self._alert(rec, "warn", "The newest signal is from %s, %d sessions ago: the book fades out on old signals"
                            % (as_ny(known.max()).date(), sessions_since(as_ny(known.max()))))
        if self._bars_end and self.cfg.use_stops:
            self._alert(rec, "warn", "The daily volatility behind the 2-sigma stop is old: the stored 1-minute bars end %s" % self._bars_end)
        with contextlib.suppress(Exception):
            day = self.deps.kill_list_date()
            if sessions_since(day) > MAX_SIGNAL_AGE_SESSIONS:
                self._alert(rec, "warn", "The take-over list of the kill switch was last reviewed on %s, %d sessions ago. A newer bid is "
                            "NOT in it: add it by hand, see src/mft/kill_switch.py" % (date_only(day).date(), sessions_since(day)))

    def _read_fills(self, rec, now_ts):
        """Fills since the last look. Only information (positions are the truth), so a failure here is a note, not an error."""
        since = now_ts.normalize() if self.last_fill_ts is None else self.last_fill_ts - pd.Timedelta(seconds=1)
        try:
            rows = self.broker.fills_since(since)
        except Exception as err:
            rec["notes"].append("fills unknown (%s: %s)" % (type(err).__name__, err))
            return
        fills, seen = [], Counter()                           # one second back, minus what is logged: two fills can have the same time
        for f in rows:
            key = tuple(str(f.get(k)) for k in ("order_id", "ts", "shares", "price"))
            seen[key] += 1
            if seen[key] > self.fills_logged[key]:
                fills.append(f)
        self.fills_logged |= seen
        note = getattr(self.broker, "fills_note", None)
        if note and not self._fills_noted and not getattr(self.broker, "fills_confirmed", True):
            self._fills_noted = True
            rec["notes"].append("fills are a best guess: " + note)
        missing = [str(oid) for oid in getattr(self.broker, "fills_missing", ())]
        if missing:
            rec["notes"].append("the fills of %d order(s) could not be read: %s" % (len(missing), ", ".join(missing[:3])))
        rec["fills"] = rec.get("fills", []) + fills
        for f in fills:                                       # f has ts, order_id, stock, side, shares, price, fee
            self.log.write(kind="fill", ref_price=self.order_refs.get(f.get("order_id")), **f)    # the mark at the ORDER's time
        if fills:
            self.last_fill_ts = max(utc(f["ts"]) for f in fills)

    # --- stopping
    def _halt(self, reason, now_ts, detail=""):
        """Stop the loop at once: cancel our open orders, write the halt record. Never raises."""
        self.halted = reason
        info = {"kind": "halt", "ts": now_ts, "reason": reason, "detail": detail, "mode": self.cfg.mode,
                "account_key": self.account}
        left = []
        if self.cfg.send:
            try:
                ids, left = self._cancel_open(now_ts)
                info["cancelled"] = len(ids)
                if left:
                    info["still_open"] = sorted(left)
            except Exception as err:
                info["cancel_error"] = "%s: %s" % (type(err).__name__, err)
                left = [info["cancel_error"]]
        self.log.write(**info)
        self._say_orders_left(left)

    def _say_orders_left(self, left):
        """left = the stocks (or the error) of orders that may still be working when the loop ends: nobody watches them any more."""
        if left:
            self.orders_left = True
            self.say("ALERT: orders may still be working at the broker (%s): check them by hand" % ", ".join(sorted(left)))

    def stop_from_file(self, now_ts):
        """STOP file found: cancel open orders and stop. No flattening (the owner decides what to do with the positions)."""
        self._halt("stop_file", pd.Timestamp(now_ts).tz_convert(NY), detail=str(self.cfg.stop_path))
        return "stop_file"

    def finish(self, reason, now_ts):
        """After the last step (day over, or --once) no later step repairs anything. So cancel what still works in our four stocks, and
        let the reason (= the exit code) say what was left undone. Returns the final reason."""
        if not self.halted and self.stop_requested():
            self.stop_from_file(now_ts)
        if self.halted not in (None, "stop_file"):
            return self.halted
        if self.halted:
            reason = self.halted
        elif self.last_errors:
            reason = "once_failed" if self.cfg.once else "last_step_failed"
        if self.cfg.send and not self.halted:
            rec = {"kind": "sweep", "ts": now_ts, "notes": []}
            try:
                for _ in range(6 if self.deps.executor is None else 0):         # the fallback leaves its orders working: 30 s to fill
                    if not self._open_orders():
                        break
                    (self.sleep_fn or time.sleep)(POLL_S)
                ids, left = self._cancel_open(now_ts)
            except BrokerError as err:
                ids, left = [], {"unknown: %s" % err}
            if ids or left:
                self._read_fills(rec, now_ts)
                self._log_account_after(rec, now_ts, self.marks)
                self.log.write(**rec, cancelled=len(ids), still_open=sorted(left))
            self._say_orders_left(left)
        return "kill_not_flat" if self.kill_left else "orders_left" if self.orders_left else reason

    # --- the day
    def run(self, times, now_fn, sleep_fn):
        """Wait for each run time and step. Returns the reason the loop ended ('day_complete' or a stop reason)."""
        for t in times:
            while True:
                if self.stop_requested():
                    return self.stop_from_file(now_fn())
                now = pd.Timestamp(now_fn())
                late = (now - t).total_seconds()
                if late >= 0:
                    break
                sleep_fn(min(-late, POLL_S))
            if late > GRACE_S:                                # the step before took too long: no catch-up run, but never silently
                self.log.write(kind="skipped", ts=now, slot=t, late_s=late)
                self.say("WARNING: the %s decision was skipped: the loop got there %.0f s late" % (as_ny(t).strftime("%H:%M"), late))
                continue
            if self.stop_requested():
                return self.stop_from_file(now)
            self.step(now)
            if self.halted:
                return self.halted
        return "day_complete"


# ----------------------------------------------------------------------------------------------- start-up checks
def preflight(cfg, broker, deps, log, now):
    """List of reasons NOT to start (empty = go). Runs before any quote, position or order call."""
    why = []
    if cfg.stop_path.exists():
        why.append("STOP file present (%s): delete it to run" % cfg.stop_path)
    if not getattr(broker, "is_paper", False) and not cfg.real_money_ok:
        why.append("this is a REAL-MONEY account: refused unless --i-understand-real-money is given (default: paper accounts only)")
    try:
        if day_state(log.read(), which_account(broker, cfg))["loss_halt"]:
            why.append("the daily loss limit already stopped the loop today; it will not trade again today "
                       "(delete %s to override)" % log.path)
    except OSError as err:
        why.append("the day log %s cannot be read, so nobody knows whether the loss limit already stopped the loop today (%s)"
                   % (log.path, err))
    if not cfg.interval_min >= MIN_INTERVAL_MIN:
        why.append("--interval-min %s is too short: at least %d minutes" % (cfg.interval_min, MIN_INTERVAL_MIN))
    if cfg.send:
        if deps.step is None:
            why.append("src/bot/inventory.py (K2) is not usable: --paper will not invent trades")
        if deps.kill_active is None:
            why.append("src/mft/kill_switch.py (K3) is not usable: --paper needs the kill switch")
        if deps.hour_volume is None:
            why.append("src/mft/data.py hour_usd_volume_5d is not usable: cannot size orders")
        gate = "" if cfg.ignore_hours else order_gate(now)
        if cfg.once and gate:
            why.append("--paper --once outside 10:00-15:30 on a trading day: %s (use --ignore-hours to override)" % gate)
        if cfg.executor_params.get("mode") in ("twap", "participation") and not getattr(broker, "fills_confirmed", True):
            why.append("the %s executor decides how much is left from fills_since(), and this broker's fills are not confirmed yet "
                       "(needs a paper-account check; then set WEBULL_FILLS_CONFIRMED=yes in .env). Use --executor-mode touch."
                       % cfg.executor_params["mode"])
    return why


def run_day(cfg, broker, deps, now_fn=None, sleep_fn=None, say=print):
    """Preflight, then one step (--once) or the whole day. Returns the exit code."""
    with only_loop(cfg, broker) as busy:
        return _run_day(cfg, broker, deps, now_fn, sleep_fn, say, busy)


def _run_day(cfg, broker, deps, now_fn, sleep_fn, say, busy):
    now_fn = now_fn or (lambda: pd.Timestamp.now(tz=NY))
    sleep_fn = sleep_fn or time.sleep
    now = pd.Timestamp(now_fn()).tz_convert(NY)
    log = DayLog(Path(cfg.log_dir) / ("%s.jsonl" % now.strftime("%Y-%m-%d")))
    why = ([busy] if busy else []) + preflight(cfg, broker, deps, log, now)
    if why:
        for line in why:
            say("REFUSED: " + line)
        log.write(kind="refused", ts=now, mode=cfg.mode, reasons=why)
        return EXIT_REFUSED
    times = [] if cfg.once else [t for t in scheduled_times(now, cfg.interval_min) if (now - t).total_seconds() <= GRACE_S]
    if not cfg.once and not times:
        say("Nothing to do: not a trading day, or no run time left today (%s New York)." % now.strftime("%a %Y-%m-%d %H:%M"))
        return EXIT_OK
    real = not getattr(broker, "is_paper", False)
    say("%s | %s%s | %s | stop at 2 sigma %s | log %s" % (
        now.strftime("%Y-%m-%d %H:%M"), cfg.mode.upper(), " (REAL MONEY)" if real else "",
        "once" if cfg.once else "%d run times left" % len(times), "ON" if cfg.use_stops else "OFF (--no-stops)", log.path))
    log.write(kind="begin", ts=now, mode=cfg.mode, real_money=real, once=cfg.once, variant=cfg.variant, use_stops=cfg.use_stops,
              loss_pct=cfg.loss_pct, max_errors=cfg.max_errors, times=times, account_key=which_account(broker, cfg))
    loop = LiveLoop(broker, cfg, deps, log, now_fn=now_fn, sleep_fn=sleep_fn, say=say)
    if cfg.once:
        loop.step(now)
        reason = "once_done"
    else:
        reason = loop.run(times, now_fn, sleep_fn)
    reason = loop.finish(reason, pd.Timestamp(now_fn()).tz_convert(NY))
    log.write(kind="end", ts=pd.Timestamp(now_fn()).tz_convert(NY), reason=reason, steps=loop.n_steps)
    say("END: %s after %d step(s)." % (reason, loop.n_steps))
    return EXIT_RISK if loop.kill_left else EXIT_CODE.get(reason, EXIT_ERROR)        # also if the loop stopped for another reason


# ----------------------------------------------------------------------------------------------- command line
DEMO_QUOTES = {"MGM": (40.00, 40.02), "WYNN": (100.00, 100.05), "RRR": (60.00, 60.04), "BYD": (70.00, 70.04)}


def minute_bar_prices(day, stocks=STOCKS):
    """price_fn(stock, ts) -> mid price from the stored 1-minute bars (src/mft/data.py) of one past day: the close of the last
    COMPLETED minute (a bar stamped 10:00 is known at 10:01), the day's first open before that. Raises ValueError if a stock
    has no bars that day."""
    from src.mft import data                                  # lazy: reads (and if needed builds) the minute cache
    d = date_only(day)
    lo = pd.Timestamp(d.year, d.month, d.day, tz=NY)
    bars = {}
    for s in stocks:
        m = data.load_minutes(s)
        m = m[(m["ts"] >= lo) & (m["ts"] < lo + pd.Timedelta(days=1))]
        if m.empty:
            raise ValueError("no stored 1-minute bars for %s on %s" % (s, d.date()))
        bars[s] = (pd.DatetimeIndex(m["ts"]), m["close"].to_numpy(dtype=float), float(m["open"].iloc[0]))

    def price(stock, ts):
        idx, closes, first_open = bars[stock]
        i = idx.searchsorted(as_ny(ts) - pd.Timedelta(minutes=1), side="right") - 1
        return first_open if i < 0 else float(closes[i])
    return price


class ReplayDay:
    """One past trading day played on a FakeBroker with a VIRTUAL clock (a whole day takes seconds, nothing really waits).
    Hand now() and sleep() to run_day: sleep() moves the clock and re-quotes every stock (quote time = clock time, so the
    quote-age checks work), and the executor's waits move the same clock. Quotes: the mid comes from price_fn(stock, ts)
    (default: the stored 1-minute bars of that day), bid/ask = mid -/+ half_spread_bp (flat, at least one cent apart) with
    depth_shares displayed on each side. Starts at 09:30 New York. A plumbing test, not a fill model: fills are at the touch."""

    def __init__(self, day, price_fn=None, stocks=STOCKS, half_spread_bp=1.5, depth_shares=100_000, cash=1_000_000.0):
        self.day = date_only(day)
        ok, self.close, _ = day_info(self.day)
        if not ok:
            raise ValueError("%s is not an NYSE trading day" % self.day.date())
        self.stocks, self.half_spread_bp, self.depth, self.cash0 = tuple(stocks), half_spread_bp, depth_shares, cash
        self.price_fn = price_fn or minute_bar_prices(self.day, self.stocks)
        self.t = pd.Timestamp(self.day.year, self.day.month, self.day.day, 9, 30, tz=NY)
        self.broker = FakeBroker(cash=cash, now=self.t)
        key = "fakebroker:replay-%s:paper" % self.day.date()           # each replayed day is its own account in the logs / dashboard
        self.broker.account_key = lambda: key
        self._requote()

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += pd.Timedelta(seconds=seconds)
        self._requote()

    def _requote(self):
        quotes = {}
        for s in self.stocks:
            mid = number(self.price_fn(s, self.t))
            if not mid or mid <= 0:
                continue                                       # no price for this stock now: it simply has no quote
            half = mid * self.half_spread_bp / 1e4
            bid, ask = round(mid - half, 2), round(mid + half, 2)
            quotes[s] = {"bid": bid, "ask": ask if ask > bid else round(bid + 0.01, 2),
                         "bid_size": self.depth, "ask_size": self.depth}
        self.broker.set_quotes(quotes, self.t)

    def summary(self):
        """Where the fake account stands now: cash, positions, equity (at the mids), P&L against the start, gross, fills."""
        q = self.broker.quotes(self.stocks)
        pos = self.broker.positions()
        mid = {s: (v["bid"] + v["ask"]) / 2 for s, v in q.items()}
        cash = self.broker.cash()
        equity = cash + sum(n * mid.get(s, 0.0) for s, n in pos.items())
        fills = self.broker.fills_since(None)
        return {"cash": cash, "positions": pos, "equity": equity, "pnl": equity - self.cash0,
                "gross": sum(abs(n * mid.get(s, 0.0)) for s, n in pos.items()), "n_fills": len(fills),
                "fees": sum(f["fee"] for f in fills)}


def make_broker(kind, cfg):
    """'webull' = the paper account stub; 'fake' = in-memory account with fixed made-up quotes (offline smoke test)."""
    if kind == "fake":
        return FakeBroker(quotes={s: {"bid": b, "ask": a} for s, (b, a) in DEMO_QUOTES.items()},
                          cash=1_000_000.0, now=pd.Timestamp.now(tz="UTC"))
    return WebullBroker(allow_real=cfg.real_money_ok)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="v2 inventory bot: intraday live loop (dry run by default).")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="default: plan and log, send nothing")
    mode.add_argument("--paper", action="store_true", help="send the orders to the PAPER account")
    p.add_argument("--once", action="store_true", help="one step right now instead of every 30 minutes")
    p.add_argument("--broker", choices=["webull", "fake"], default="webull")
    p.add_argument("--replay", metavar="YYYY-MM-DD",
                   help="play that past trading day on a FakeBroker with a virtual clock and the stored 1-minute prices "
                        "(add --paper to send the orders to the fake account; logs go to <log-dir>, default results/live/replay)")
    p.add_argument("--replay-depth", type=int, default=100_000, metavar="SHARES",
                   help="--replay only: shares shown at the touch (default 100000 = instant fills; a tiny number such as 1 makes "
                        "every order wait its touch time like a slow real fill)")
    p.add_argument("--allow-holdout-replay", action="store_true", help="let --replay use a day from the frozen holdout (2025-01 on)")
    p.add_argument("--variant", choices=["hedged", "unhedged"], default="hedged")
    p.add_argument("--capital", type=float, help="capital for the loss limit (default: equity at the day's first step)")
    p.add_argument("--loss-limit-pct", type=float, default=1.0, help="daily loss limit, percent of capital (default 1)")
    p.add_argument("--max-errors", type=int, default=3, help="failed steps in a row before stopping (default 3)")
    p.add_argument("--interval-min", type=int, default=INTERVAL_MIN)
    p.add_argument("--log-dir", help="default results/live")
    p.add_argument("--stop-file", help="default <log-dir>/STOP")
    p.add_argument("--gross-cap", type=float, help="override inventory gross_cap_usd")
    p.add_argument("--base-usd", type=float, help="override inventory base_usd")
    p.add_argument("--executor-mode", choices=["touch", "twap", "participation"], help="src/live/executor.py mode (default: its own)")
    p.add_argument("--ignore-hours", action="store_true", help="lift the calendar / 10:00-15:30 order gate and the executor's window (smoke tests on the FakeBroker)")
    p.add_argument("--no-flatten-on-kill", action="store_true",
                   help="kill switch: cancel our orders and stop the loop, leave the positions alone (default: close that stock, trade on)")
    p.add_argument("--no-stops", action="store_true",
                   help="turn off the stop at 2 daily sigmas (default: ON, it is part of the backtested strategy)")
    p.add_argument("--i-understand-real-money", action="store_true", help="allow a real-money (non-paper) account")
    return p.parse_args(argv)


def replay_lines(rep, code):
    """The few lines printed after a replay."""
    r = rep.summary()
    pos = ", ".join("%s %+d" % (k, v) for k, v in sorted(r["positions"].items())) or "flat"
    return ["REPLAY %s: exit code %d | fills %d | positions: %s" % (rep.day.date(), code, r["n_fills"], pos),
            "REPLAY %s: cash $%s, equity $%s, P&L $%s (fees $%s), gross $%s" % (
                rep.day.date(), format(r["cash"], ",.0f"), format(r["equity"], ",.0f"), format(r["pnl"], "+,.0f"),
                format(r["fees"], ",.2f"), format(r["gross"], ",.0f"))]


def main(argv=None, broker=None, deps=None, now_fn=None, sleep_fn=None, replay_prices=None) -> int:
    args = parse_args(argv)
    params = {}
    if args.gross_cap is not None:
        params["gross_cap_usd"] = args.gross_cap
    if args.base_usd is not None:
        params["base_usd"] = args.base_usd
    rep = None
    if args.replay:                                            # a past day on a FakeBroker, virtual clock
        day = pd.Timestamp(args.replay)
        if day >= HOLDOUT_START and not args.allow_holdout_replay:
            print("REFUSED: %s is in the frozen holdout period (2025-01 on); use --allow-holdout-replay to override" % args.replay)
            return EXIT_REFUSED
        try:
            rep = ReplayDay(day, price_fn=replay_prices, depth_shares=args.replay_depth)
        except (ValueError, OSError) as err:
            print("REFUSED: cannot replay %s: %s" % (args.replay, err))
            return EXIT_REFUSED
        args.broker, broker, now_fn, sleep_fn = "fake", rep.broker, rep.now, rep.sleep
    # executor: the 15:30 minute stays open; a real broker (and a replay, whose clock is consistent) gets a 15 s quote age
    executor_params = live_executor_params("fake" if args.broker == "fake" and rep is None else "live")
    if args.executor_mode:
        executor_params["mode"] = args.executor_mode
    cfg = Config(send=args.paper, once=args.once, variant=args.variant, capital=args.capital,
                 loss_pct=args.loss_limit_pct / 100.0, max_errors=args.max_errors, interval_min=args.interval_min,
                 log_dir=Path(args.log_dir) if args.log_dir else (LOG_DIR / "replay" if rep else LOG_DIR),
                 stop_file=Path(args.stop_file) if args.stop_file else None, params=params,
                 executor_params=executor_params, flatten_on_kill=not args.no_flatten_on_kill, real_money_ok=args.i_understand_real_money,
                 ignore_hours=args.ignore_hours, use_stops=not args.no_stops,
                 max_quote_age_s=float("inf") if (args.broker == "fake" and rep is None) else LIVE_QUOTE_AGE_S)
    if deps is None:
        deps, problems = load_deps()
        for line in problems:
            print("note: " + line)
    if broker is None:
        broker = make_broker(args.broker, cfg)
    if rep is not None:                                        # a replay is a new account: nothing is left of an earlier one
        stops.path_for(cfg.log_dir, which_account(broker, cfg)).unlink(missing_ok=True)
    code = run_day(cfg, broker, deps, now_fn, sleep_fn)
    if rep is not None:
        for line in replay_lines(rep, code):
            print(line)
    return code


if __name__ == "__main__":
    sys.exit(main())
