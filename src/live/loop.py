"""
loop.py -- the intraday live loop of the v2 inventory bot.

    python -m src.live.loop                     # DRY RUN (default): reads quotes + positions, plans, logs; sends NOTHING
    python -m src.live.loop --paper             # same, but the orders are really sent to the PAPER account
    python -m src.live.loop --once              # one step right now instead of the whole day
    python -m src.live.loop --broker fake --once --paper    # offline smoke test against an in-memory FakeBroker
    python -m src.live.loop --replay 2024-06-12 --paper     # a whole past day on a FakeBroker, virtual clock, stored 1-minute prices
    python -m src.live.loop --replay 2024-06-12 --paper --replay-depth 1    # same, slow fills (1 share at the touch)

WHAT ONE STEP DOES (every 30 minutes at 10:00, 10:30 ... 15:30 New York time, on trading days; early-close days stop at 12:30)
  1. cancel the orders the previous step left working (so nothing is double counted), then read positions, cash and quotes
     from the Broker (contract K1, src/live/broker.py);
  2. value the account (cash + shares x mid) and compare with the equity at the first step of the day;
  3. ask the kill switch (K3, src/mft/kill_switch.active) for every stock;
  4. build the inputs of src/bot/inventory.step (K2): events (K3 parquet), hour dollar volumes (src/mft/data), kill flags;
  5. turn the returned dollar orders into whole-share marketable limits (BUY at the ask, SELL at the bid);
  6. check the calendar gate (see INTEGRATION RULES), then hand them to the executor (src/live/executor.py, `execute` is imported
     lazily). If the executor is not there, send ONE marketable limit per order at the touch;
  7. write JSON lines to results/live/<YYYY-MM-DD>.jsonl: begin, start (day's first equity), account (cash + positions), order,
     cancel, fill, snapshot (cash + positions AFTER the orders, same fields as account), step (the decision: orders, kill_active,
     stop_hit, gross_cap_usd, log = the inventory log, share_orders, exec, market, notes, errors), halt, end. Field names follow
     the format documented at the top of src/live/dashboard.py.
     begin, start and halt also carry account_key (broker account + mode, see which_account): the log is one file per date
     for every broker and mode, and a restart only trusts the start equity / loss halt of ITS OWN account and mode.

THE LOOP STOPS AT ONCE (no more steps, open orders cancelled) ON
  * kill switch active for any stock -> also tries to flatten THAT stock (the kill-switch rule is "hold zero"); --no-flatten-on-kill
    turns the flattening off;
  * daily loss limit: equity down by loss_pct (default 1%) of capital (capital = --capital, else the equity at the day's first step).
    The halt is remembered in the day's log (for that account and mode only), so a restart on the same day refuses to trade;
  * a streak of failed steps: 3 in a row with broker errors, or 3 in a row with unusable inputs (no volume, no price, no events);
  * a STOP file (default results/live/STOP; it is checked before every step and every 5 s while waiting; delete it to run again).
  Exit codes: 0 = normal end (day complete, --once, STOP file), 1 = error streak (or --once failed), 2 = refused to start,
  3 = risk stop (kill switch or daily loss).

SAFETY RULES
  * Paper accounts only. A real-money account is refused unless --i-understand-real-money is given (also for a dry run).
  * --paper needs the inventory step, the kill switch and the hour-volume function to be importable; a dry run without the
    inventory module uses an empty fake step and says so.
  * --paper with --once outside 10:00-15:30 on a trading day is refused unless --ignore-hours.
  * Positions in stocks other than MGM, WYNN, RRR, BYD are ignored. A quote that is missing, crossed, older than 2 minutes (15 s
    from the CLI for a real broker) or wider than 50 bp makes that stock skip its order this step (and is written to the log).
  * Keys are never printed; the Webull broker scrubs them from every error text.

EXECUTOR (src/live/executor.py)
    execute(broker, stock, side, shares, params=None) -> result dict (status, filled, remaining, error, notes ...)
  The loop calls it once per share order, sells first (they free cash), with params = Config.executor_params
  (--executor-mode touch|twap|participation fills params['mode']; default = the executor's own defaults).
  A result with a truthy 'error' counts as a failed order; if execute() raises, that order gets an error result and the
  fallback is NOT used (it could double-send); the next step cancels whatever is still working. Other statuses
  (unfilled, outside_window, no_quote, cancelled_drift) are written to the step's notes, not treated as errors.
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
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

import src  # noqa: F401  (puts this process under the memory guard, see src/_memguard.py)
from src.config import ROOT, RESULTS
from src.live.broker import BrokerError, FakeBroker, WebullBroker, number, utc

# ----------------------------------------------------------------------------------------------- settings
STOCKS = ["MGM", "WYNN", "RRR", "BYD"]
NY = "America/New_York"
FIRST_RUN, LAST_RUN = (10, 0), (15, 30)           # first and last run time (hour, minute), New York
INTERVAL_MIN = 30
POLL_S = 5                                        # while waiting, look at the STOP file this often
GRACE_S = 60                                      # a slot more than this late is skipped (no catch-up runs)
MAX_STALE_SESSIONS = 3                            # warn if the stored minute bars end more than this many sessions before today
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
             "once_failed": EXIT_ERROR, "broker_error_streak": EXIT_ERROR, "input_error_streak": EXIT_ERROR,
             "kill_switch": EXIT_RISK, "daily_loss_limit": EXIT_RISK}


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
    """Appends one JSON object per line to results/live/<date>.jsonl and reads them back."""

    def __init__(self, path):
        self.path = Path(path)

    def write(self, **fields):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(jsonable(fields)) + "\n")

    def read(self):
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass                                          # a half-written last line after a crash
        return out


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


def make_deps(step=None, hour_volume=None, kill_active=None, executor=None, load_events=load_events, last_data_day=None):
    """The outside functions the loop needs, in one object (tests pass fakes).
    step(state, inputs, params) K2 | hour_volume(stock, ts) -> $ | kill_active(stock, ts) -> bool |
    executor(broker, stock, side, shares, params) -> result dict (= src.live.executor.execute) |
    last_data_day() -> last session of the stored minute bars (only to warn that the hour volumes are stale)."""
    return SimpleNamespace(step=step, hour_volume=hour_volume, kill_active=kill_active, executor=executor,
                           load_events=load_events, last_data_day=last_data_day)


def load_deps():
    """Lazily import K2 (inventory), the hour volumes (src/mft/data), K3 (kill switch) and the executor. -> (deps, problems)."""
    problems = []
    inv = try_import("src.bot.inventory", problems)
    data = try_import("src.mft.data", problems)
    kill = try_import("src.mft.kill_switch", problems)
    exe = try_import("src.live.executor", problems)
    last_day = (lambda: data.sessions()["date"].max()) if hasattr(data, "sessions") else None
    return make_deps(step=getattr(inv, "step", None), hour_volume=getattr(data, "hour_usd_volume_5d", None),
                     kill_active=getattr(kill, "active", None), executor=getattr(exe, "execute", None),
                     last_data_day=last_day), problems


def gross_cap(cfg):
    """The gross cap in force (for the log / dashboard): the override in cfg.params, else the inventory default, else None."""
    if "gross_cap_usd" in cfg.params:
        return cfg.params["gross_cap_usd"]
    try:
        return importlib.import_module("src.bot.inventory").DEFAULTS["gross_cap_usd"]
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
def usd_orders_to_shares(orders, held, quotes, marks, blocked=None):
    """K2 dollar orders [{'stock','usd'}] -> rows {'stock','side','shares','limit','usd','note'}.
    BUY at the ask, SELL at the bid (marketable limit at the touch). Whole shares, rounded DOWN. A row with shares 0 is
    skipped and `note` says why. A reducing order is capped at the shares held; one that would flip a position through zero
    only closes it now (the other side opens on a later step), as in src/bot/webull_paper.py.
    held = {stock: signed shares}, quotes = usable quotes only, marks = {stock: price}, blocked = {stock: reason}."""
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
    """Orders that flatten `stocks` (marketable limit at the touch). Stocks with no usable quote are left out."""
    rows = []
    for s in stocks:
        h = held.get(s, 0.0)
        q = quotes.get(s)
        if int(abs(h)) < 1 or not q:
            continue
        side = "SELL" if h > 0 else "BUY"
        rows.append({"stock": s, "side": side, "shares": int(abs(h)), "limit": q["bid"] if side == "SELL" else q["ask"],
                     "usd": 0.0, "note": "flatten (kill switch)"})
    return rows


def fallback_execute(broker, orders, quotes, now_ts):
    """No executor available: ONE marketable limit per order at the touch. Returns one result dict per order."""
    stamp = pd.Timestamp(now_ts).strftime("%H%M")
    results = []
    for o in orders:
        row = {"stock": o["stock"], "side": o["side"], "shares": o["shares"], "limit": o["limit"]}
        try:
            row["order_id"] = broker.place_limit(o["stock"], o["side"], o["shares"], o["limit"], "live%s-%s" % (stamp, o["stock"]))
        except Exception as err:                              # one rejected order must not stop the others
            row["error"] = "%s: %s" % (type(err).__name__, err)
        results.append(row)
    return results


# ----------------------------------------------------------------------------------------------- the loop
class LiveLoop:
    """Holds the state of one trading day. step(now_ts) = one decision; run(times, now_fn, sleep_fn) = the whole day."""

    def __init__(self, broker, cfg, deps, log, now_fn=None, sleep_fn=None):
        self.broker, self.cfg, self.deps, self.log = broker, cfg, deps, log
        self.now_fn, self.sleep_fn = now_fn, sleep_fn         # the run's clock (run_day gives it; a replay's is virtual)
        self.account = which_account(broker, cfg)             # records of another account / mode in the same log are ignored
        self.equity0 = day_state(log.read(), self.account)["equity0"]       # a restart keeps the day's starting equity
        self.broker_errors = 0                                # failed steps in a row, by kind
        self.input_errors = 0
        self.halted = None                                    # the stop reason once the loop has stopped
        self.n_steps = 0
        self.events = None
        self.marks = {}                                       # last good price per stock (to value a stock with a bad quote)
        self.last_fill_ts = None
        self._inputs_done = False                             # set once a step got as far as the inventory call
        self._fills_noted = False                             # the "fills are a guess" note is written once per run
        self._data_noted = False                              # same for the stale-hour-volume note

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

        def place(stock, side, shares, limit, tag):
            oid = real["place_limit"](stock, side, shares, limit, tag)
            self.log.write(kind="order", ts=self._stamp(now_ts), order_id=oid, stock=stock, side=side, shares=shares,
                           limit=limit, tag=tag, ref_price=self.marks.get(stock))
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

    def _send(self, orders, quotes, now_ts, rec):
        """Executor if there is one (a failure there is a BrokerError, no fallback), else one limit per order at the touch."""
        if self.deps.executor is None:
            rec["executor"] = "fallback (src/live/executor.py not usable): one marketable limit at the touch"
            results = fallback_execute(self.broker, orders, quotes, now_ts)
            for r in results:                                  # the executor logs no orders itself; the fallback knows its ids
                if r.get("order_id"):
                    self.log.write(kind="order", ts=now_ts, order_id=r["order_id"], stock=r["stock"], side=r["side"],
                                   shares=r["shares"], limit=r["limit"], ref_price=self.marks.get(r["stock"]))
            return results
        rec["executor"] = "executor"
        params = self._exec_params(now_ts)
        results = []
        with self._order_log(now_ts):
            for o in sorted(orders, key=lambda o: o["side"] == "BUY"):            # sells first, like executor.execute_orders
                try:
                    res = self.deps.executor(self.broker, o["stock"], o["side"], o["shares"], dict(params) if params else None)
                except Exception as err:                                           # this order failed; the others still go
                    res = {"stock": o["stock"], "side": o["side"], "status": "error", "error": "%s: %s" % (type(err).__name__, err)}
                results.append(res)
                status = res.get("status") if isinstance(res, dict) else None
                if status not in (None, "filled", "partial", "error"):             # unfilled / outside_window / no_quote ...
                    drop = " - ORDER DROPPED, the step ran past the executor window" if status == "outside_window" else ""
                    rec.setdefault("notes", []).append("%s %s %s: executor status %s%s" % (o["stock"], o["side"], o["shares"], status, drop))
        return results

    def _cancel_open(self):
        """Cancel every open order. Returns (ids cancelled, stocks that still have an open order)."""
        opened = self._b("open_orders")
        done = [o["order_id"] for o in opened if self._b("cancel", o["order_id"])]
        left = set()
        if opened and len(done) < len(opened):                # some cancels failed (filled meanwhile, or refused)
            left = {o["stock"] for o in self._b("open_orders")}
        return done, left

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

        # 1. clean slate (send mode only: a dry run never changes anything at the broker), then read the account
        left_open = set()
        if cfg.send:
            ids, left_open = self._cancel_open()
            rec["cancelled"] = len(ids)
            for oid in ids:
                self.log.write(kind="cancel", ts=now_ts, order_id=oid)
        else:
            n_open = len(self._b("open_orders"))
            if n_open:
                rec["notes"].append("dry run: %d open order(s) at the broker were left alone" % n_open)
        positions = self._b("positions")
        cash = number(self._b("cash"))
        quotes = self._b("quotes", STOCKS)
        if cash is None:
            raise BrokerError("cash is not a number")
        held = {}
        for s in STOCKS:
            n = number(positions.get(s, 0))
            if n is None:
                raise BrokerError("position of %s is not a number: %r" % (s, positions.get(s)))
            held[s] = n
        rec["positions"], rec["cash"] = held, cash

        # 2. quotes and the value of the account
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
            if held[s] != 0 and not price:
                raise InputError("no price for %s, which is held (%s)" % (s, problems[s] or "no mark"))
        equity = cash + sum(held[s] * marks[s] for s in STOCKS if held[s] != 0)
        if self.equity0 is None:
            self.equity0 = equity
            self.log.write(kind="start", ts=now_ts, equity0=equity, capital=cfg.capital or equity, loss_pct=cfg.loss_pct,
                           account_key=self.account)
        capital = cfg.capital or self.equity0
        if capital <= 0:
            raise InputError("capital is %s" % capital)
        pnl, limit = equity - self.equity0, cfg.loss_pct * capital
        rec.update(equity=equity, pnl=pnl, loss_limit=limit)
        self.log.write(kind="account", ts=now_ts, cash=cash, positions=held, equity=equity)

        # 3. kill switch (checked before the loss limit: it can flatten)
        if deps.kill_active is None:
            kill = {s: False for s in STOCKS}
            rec["notes"].append("kill switch module missing: not applied (dry run only)")
        else:
            try:
                kill = {s: bool(deps.kill_active(s, now_ts)) for s in STOCKS}
            except Exception as err:
                raise InputError("kill switch could not be read: %s: %s" % (type(err).__name__, err))
        rec["kill_active"] = kill
        if any(kill.values()):
            killed = [s for s in STOCKS if kill[s]]
            flat = close_orders(killed, held, good) if cfg.flatten_on_kill else []
            self._halt("kill_switch", now_ts, detail="active for " + ", ".join(killed), flatten=flat, quotes=good)
            return
        if pnl <= -limit:
            self._halt("daily_loss_limit", now_ts, detail="pnl %.2f <= -%.2f" % (pnl, limit))
            return

        # 4. inputs of the inventory step
        if self.events is None:
            try:
                self.events = deps.load_events(cfg.variant, cfg.events_path)
            except Exception as err:
                raise InputError("cannot read the events: %s: %s" % (type(err).__name__, err))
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
        current_usd = {s: held[s] * marks.get(s, 0.0) for s in STOCKS}
        inputs = {"events": self.events, "now_ts": now_ts, "hour_usd_volume_5d": vol, "hour_usd_volume_now": vol,
                  "stop_hit": {}, "kill_active": kill}
        step_fn = deps.step
        if step_fn is None:
            step_fn = fake_step
            rec["notes"].append("src/bot/inventory.py not usable: empty fake step (dry run only)")
        try:
            _, usd_orders, ilog = step_fn({"current": current_usd, "step": self.n_steps - 1}, inputs, dict(cfg.params))
        except Exception as err:
            raise InputError("inventory.step failed: %s: %s" % (type(err).__name__, err))
        self._inputs_done = True
        rec["log"], rec["orders"] = ilog, usd_orders                   # names the dashboard reads (inventory log / K2 orders)
        rec["stop_hit"] = inputs["stop_hit"]
        rec["gross_cap_usd"] = gross_cap(cfg)

        # 5. dollars -> shares -> broker
        blocked = {s: problems[s] for s in STOCKS if problems[s]}
        for s in left_open:
            blocked[s] = "an old order is still working"
        rows = usd_orders_to_shares(usd_orders, held, good, marks, blocked)
        rec["share_orders"] = rows
        to_send = [r for r in rows if r["shares"] >= 1]
        gate = "" if cfg.ignore_hours else order_gate(now_ts)                  # weekend / holiday / early-close afternoon / bad calendar
        rec["market"] = gate or "open"
        if cfg.send and to_send and gate:
            rec["notes"].append("market closed for orders (%s): %d order(s) planned, nothing sent" % (gate, len(to_send)))
        elif cfg.send and to_send:
            rec["exec"] = self._send(to_send, good, now_ts, rec)
            bad = [r for r in rec["exec"] if isinstance(r, dict) and r.get("error")]
            if bad:
                raise BrokerError("%d of %d order(s) failed: %s" % (len(bad), len(to_send), bad[0]["error"]))
        elif to_send:
            rec["notes"].append("dry run: %d order(s) planned, nothing sent" % len(to_send))
        if cfg.send:
            self._read_fills(rec, now_ts)
            if "exec" in rec:
                self._log_account_after(rec, now_ts, marks)

    def _log_account_after(self, rec, now_ts, marks):
        """After orders went out: a 'snapshot' line (same fields as 'account', which the dashboard reads the same way) with the
        positions and cash AFTER them, so the dashboard's latest account line is not one step behind. Information only, so a
        failure here is a note, not an error."""
        try:
            pos = self._b("positions")
            cash = number(self._b("cash"))
            held = {s: number(pos.get(s, 0)) or 0.0 for s in STOCKS}
            equity = None if cash is None else cash + sum(held[s] * (marks.get(s) or self.marks.get(s) or 0.0) for s in STOCKS)
        except Exception as err:
            rec["notes"].append("account after the orders unknown (%s: %s)" % (type(err).__name__, err))
            return
        rec["positions_after"], rec["equity_after"] = held, equity
        self.log.write(kind="snapshot", ts=self._stamp(now_ts), cash=cash, positions=held, equity=equity, after_orders=True)

    def _note_data_age(self, now_ts, rec):
        """Once per run: say so if the stored minute bars (the source of the hour volumes) end several sessions before today.
        The volumes are then the trailing 5 sessions of an older date: sizes are rough. Information only."""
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
            rec["notes"].append("hour volumes are stale: the stored 1-minute bars end %s, %d session(s) before today; refresh "
                                "data/raw/databento/ohlcv-1m (the cache rebuilds itself) or sizes and limits are rough"
                                % (last.date(), missing))

    def _read_fills(self, rec, now_ts):
        """Fills since the last look. Only information (positions are the truth), so a failure here is a note, not an error."""
        try:
            fills = self.broker.fills_since(self.last_fill_ts if self.last_fill_ts is not None else now_ts.normalize())
        except Exception as err:
            rec["notes"].append("fills unknown (%s: %s)" % (type(err).__name__, err))
            return
        note = getattr(self.broker, "fills_note", None)
        if note and not self._fills_noted and not getattr(self.broker, "fills_confirmed", True):
            self._fills_noted = True
            rec["notes"].append("fills are a best guess: " + note)
        rec["fills"] = fills
        for f in fills:
            self.log.write(kind="fill", ref_price=self.marks.get(f.get("stock")), **f)     # f has ts, order_id, stock, side, shares, price, fee
        if fills:
            self.last_fill_ts = max(utc(f["ts"]) for f in fills)

    # --- stopping
    def _halt(self, reason, now_ts, detail="", flatten=(), quotes=None):
        """Stop the loop at once: cancel open orders, optionally flatten, write the halt record. Never raises."""
        self.halted = reason
        info = {"kind": "halt", "ts": now_ts, "reason": reason, "detail": detail, "mode": self.cfg.mode,
                "account_key": self.account}
        if self.cfg.send:
            try:
                info["cancelled"] = sum(1 for o in self._b("open_orders") if self._b("cancel", o["order_id"]))
            except Exception as err:
                info["cancel_error"] = "%s: %s" % (type(err).__name__, err)
            gate = "" if self.cfg.ignore_hours else order_gate(now_ts)
            if flatten and gate:
                info["flatten_skipped"] = "market closed for orders (%s)" % gate
            elif flatten:
                try:
                    info["flatten"] = self._send(list(flatten), quotes or {}, now_ts, info)
                except Exception as err:
                    info["flatten_error"] = "%s: %s" % (type(err).__name__, err)
        elif flatten:
            info["flatten_would"] = list(flatten)
        self.log.write(**info)

    def stop_from_file(self, now_ts):
        """STOP file found: cancel open orders and stop. No flattening (the owner decides what to do with the positions)."""
        self._halt("stop_file", pd.Timestamp(now_ts).tz_convert(NY), detail=str(self.cfg.stop_path))
        return "stop_file"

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
            if late > GRACE_S:
                continue                                      # started late: this slot is over, wait for the next one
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
    if day_state(log.read(), which_account(broker, cfg))["loss_halt"]:
        why.append("the daily loss limit already stopped the loop today; it will not trade again today "
                   "(delete %s to override)" % log.path)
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
    now_fn = now_fn or (lambda: pd.Timestamp.now(tz=NY))
    sleep_fn = sleep_fn or time.sleep
    now = pd.Timestamp(now_fn()).tz_convert(NY)
    log = DayLog(Path(cfg.log_dir) / ("%s.jsonl" % now.strftime("%Y-%m-%d")))
    why = preflight(cfg, broker, deps, log, now)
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
    say("%s | %s%s | %s | log %s" % (now.strftime("%Y-%m-%d %H:%M"), cfg.mode.upper(), " (REAL MONEY)" if real else "",
                                     "once" if cfg.once else "%d run times left" % len(times), log.path))
    log.write(kind="begin", ts=now, mode=cfg.mode, real_money=real, once=cfg.once, variant=cfg.variant,
              loss_pct=cfg.loss_pct, max_errors=cfg.max_errors, times=times, account_key=which_account(broker, cfg))
    loop = LiveLoop(broker, cfg, deps, log, now_fn=now_fn, sleep_fn=sleep_fn)
    if cfg.once:
        rec = loop.step(now)
        reason = loop.halted or ("once_failed" if rec["errors"] else "once_done")
    else:
        reason = loop.run(times, now_fn, sleep_fn)
    log.write(kind="end", ts=pd.Timestamp(now_fn()).tz_convert(NY), reason=reason, steps=loop.n_steps)
    say("END: %s after %d step(s)." % (reason, loop.n_steps))
    return EXIT_CODE.get(reason, EXIT_OK)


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
    p.add_argument("--no-flatten-on-kill", action="store_true", help="on a kill switch stop only cancel orders, do not flatten")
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
                 ignore_hours=args.ignore_hours,
                 max_quote_age_s=float("inf") if (args.broker == "fake" and rep is None) else LIVE_QUOTE_AGE_S)
    if deps is None:
        deps, problems = load_deps()
        for line in problems:
            print("note: " + line)
    if broker is None:
        broker = make_broker(args.broker, cfg)
    code = run_day(cfg, broker, deps, now_fn, sleep_fn)
    if rep is not None:
        for line in replay_lines(rep, code):
            print(line)
    return code


if __name__ == "__main__":
    sys.exit(main())
