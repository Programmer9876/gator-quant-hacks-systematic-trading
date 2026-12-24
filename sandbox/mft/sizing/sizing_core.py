"""
sizing_core.py -- D59 sizing: % of moving-average dollar volume instead of a fixed dollar size.      (job mft_sizing)

WHAT THIS FILE DOES (it never edits src/bot/inventory.py, src/mft/costs.py, src/mft/data.py, src/mft/backtest.py or
src/mft/walkforward.py; it only calls them)

1. ADV_W, point in time.  Per stock, the CONSOLIDATED daily dollar volume of every session = the Nasdaq-bar dollar
   volume of data.daily_bars() divided by the point-in-time venue share data.venue_share_series() -- the same
   convention data.hour_usd_volume_5d uses (hourly bars / the same share).  ADV_W for session d = the mean of the W
   sessions BEFORE d (W = 5, 20, 60), "mix" = min(ADV_5, ADV_60).  Row d only uses sessions < d, so it is known at
   the prior close.  The first W sessions of the data use the sessions available so far, but at least 5 (otherwise
   NaN = no position, because the stock's hold cap would be 0).

2. Sizing WITHOUT editing inventory.py -- two hooks that the engine already offers, no monkeypatching of any module
   function:
   (a) base per stock.  inventory.step turns the decayed signal into dollars as  desired = base_usd x z.  We want
       desired = b x ADV_W[stock, day] x z.  `ScaledEvents` is a PreparedEvents (the object run() hands to
       inventory.step as `events`) whose per-(source, stock) signed strengths are multiplied by
       f[stock, day] = b x ADV_W[stock, day] / base_usd_ref.  The decayed sum is linear in the strengths, so the sum
       with scaled strengths = f x (unscaled sum), and desired = base_usd_ref x f x z = b x ADV_W x z EXACTLY.
       The day of the factor is the day of the decision.  PreparedEvents has no clock, so `SizedMarket` hands run() a
       step-timestamp list whose item access (`mkt.step_ts_list[k]`, called once per step by run(), before the
       events are read) tells the ScaledEvents which session is current.  This clock coupling is the one hacky
       piece; tests/test_mft_sizing.py pins it (the scaled target equals z x b x ADV_W for the right day), and the
       live check in the same file runs a real week.
   (b) hold cap per stock.  inventory.liquidity_limits gives  limit = tier x vol x unwind_hours.  run() reads `vol`
       from mkt.vol_avg when limit_volume="avg".  `SizedMarket` is a bt.Market subclass whose vol_avg =
       ADV_W / unwind_hours, so limit = tier x ADV_W.  The order cap (part_cap x this hour's volume) keeps using the
       real mkt.vol_now and the impact term the real mkt.vol_day, so per-minute trading is still <= part_cap x this
       hour's $ volume and costs are the engine's own.  gross_cap_usd = 1e15 (no fixed-dollar gross cap); the
       long/short neutrality rule of inventory.allocate stays on.
   (c) theta (ignore a decayed signal below theta) is applied inside ScaledEvents, to the UNSCALED signal; the engine gets
       theta 0.  The engine would compare theta with the scaled number b x ADV_W x z / base_usd_ref, a threshold that moves
       with b and with the stock's volume (that was the case until December 2026; the search itself used theta 0).
   SizedMarket is a thin VIEW of one shared Market (arrays are shared, only vol_avg and the clocked timestamp list
   differ), so a config costs no extra memory or Market build.

   A caveat for the exit tools (D58 E1): if the engine's E1 reads event strengths out of prepared.groups it will see
   the scaled strengths (b x ADV / base_usd_ref x strength).  ScaledEvents exposes the unscaled groups as `.raw_groups`;
   whoever adds E1 must read those (or tell us the hook).

3. One config = ONE run over a whole period (dev 2018-05..2024-12 by default) -> daily net P&L, pre-cost P&L, cost, gross exposure,
   fill rate, max participation AND the closed FIFO lots (pnl, gross pnl before costs, entry notional, hold in minutes of trading
   time, entry/exit date; lots_detail, equal to backtest.lot_stats), cached to cache/<hash>.parquet (daily + scalars) and
   cache/<hash>.lots.parquet (the hash covers everything that changes the result: the config, the code below, the engine's source
   files and the data files (backtest.engine_stamp), so a re-run skips configs already on disk only if all of that is unchanged).  The
   D60 scorecard (src/mft/scorecard.py) is then computed per config and per year range from the cache without re-running.
4. Intended horizon for scorecard gate 4 = the longest planned exit among the sources in the config (intended_horizon): the median
   planned hold per source from the C3 events table (planned_exit minus entry_session, in trading sessions: A 6, B_live 20,
   C20 20, weekly 4) -> 20 sessions; with the E3 time stop on it is 3.
"""
import src  # noqa: F401  (first import in every process: memory guard)

import hashlib
import inspect
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.bot import inventory as inv
from src.mft import backtest as bt
from src.mft import data

HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / "cache"
CACHE_VERSION = 2                       # bump if anything below changes a config's result
STOCKS = inv.STOCKS                     # ('MGM', 'WYNN', 'RRR', 'BYD')
UNWIND = float(inv.DEFAULTS["unwind_hours"])
BASE_REF = float(inv.DEFAULTS["base_usd"])
BIG_GROSS = 1e15                        # "no gross cap" for the %ADV configs
MIN_PERIODS = 5                         # shortest history an ADV may be built from
W_ORDER = ("5", "20", "60", "mix")      # the order in which W values are neighbours of each other
DEV = bt.DEV
TEST = bt.TEST

# ------------------------------------------------------------------------------------------------
# 1. ADV, point in time
# ------------------------------------------------------------------------------------------------


def adv_from_daily(usd: pd.Series, W, min_periods: int = MIN_PERIODS) -> pd.Series:
    """Moving-average dollar volume known at the PRIOR close.
    usd: consolidated $ volume per session, sorted by session date.  Value at date d = mean of the last W sessions
    strictly before d (fewer, but at least min_periods, at the start of the data).  W in {5, 20, 60, 'mix'}; 'mix' =
    min(ADV_5, ADV_60).  Changing usd at or after d never changes the value at d (unit-tested)."""
    usd = usd.astype(float)
    if str(W) == "mix":
        a = adv_from_daily(usd, 5, min_periods)
        b = adv_from_daily(usd, 60, min_periods)
        return pd.concat([a, b], axis=1).min(axis=1, skipna=False).rename(usd.name)
    w = int(W)
    return usd.rolling(w, min_periods=min(w, min_periods)).mean().shift(1)


def consolidated_daily_usd(stock: str) -> pd.Series:
    """Consolidated daily $ volume per session of `stock`: Nasdaq-bar $ (daily_bars) / point-in-time venue share."""
    d = data.daily_bars(stock)
    day_ords = ((d.index - data.EPOCH).days).to_numpy(dtype=np.int64)
    share, _fallback = data.venue_share_series(stock, day_ords)
    return (d["usd"].astype(float) / share).rename(stock)


_ADV = {}


def adv_tables() -> dict:
    """{'5'|'20'|'60'|'mix': DataFrame(index = session date, columns = STOCKS)}; built once per process."""
    if not _ADV:
        usd = pd.concat([consolidated_daily_usd(s) for s in STOCKS], axis=1)
        for W in W_ORDER:
            _ADV[W] = pd.concat([adv_from_daily(usd[s], W) for s in STOCKS], axis=1)
    return _ADV


def adv_vs_hour_volume(stock: str) -> dict:
    """Numerical check of the convention: ADV_5 / (6.5 x average-hour volume of data.hour_volume_frame) per session.
    Both are the mean of the same 5 prior sessions, so the ratio should be near 1 (the difference: the hour-9 rate is
    doubled in the hourly numbers and the 7-hour mean x 6.5 is not the day's sum).  Returns median / p05 / p95."""
    hv = data.hour_volume_frame(stock).mean(axis=1) * UNWIND
    a5 = adv_tables()["5"][stock]
    r = (a5 / hv.reindex(a5.index)).replace([np.inf, -np.inf], np.nan).dropna()
    r = r.iloc[5:]
    return {"stock": stock, "n": int(len(r)), "median": float(r.median()), "p05": float(r.quantile(0.05)),
            "p95": float(r.quantile(0.95)), "mean": float(r.mean())}


# ------------------------------------------------------------------------------------------------
# 2. The two hooks: scaled events (base per stock) and the sized market view (hold cap per stock)
# ------------------------------------------------------------------------------------------------
class ScaledEvents(inv.PreparedEvents):
    """A PreparedEvents whose signed strengths are multiplied, per stock, by the factor of the CURRENT session.
    factors: array (n_sessions, 4) in STOCKS order, NaN treated as 0 (no position).  set_session(i) selects the row;
    `groups` (what inventory.decayed_signal reads) is rebuilt only when the session (or the weak set) changes.
    theta > 0: a (source, stock) whose UNSCALED decayed signal is below theta at the decision time is weak = strength 0.
    params = the run's inventory settings (the half-lives of that decay)."""

    def __init__(self, base: inv.PreparedEvents, factors: np.ndarray, stocks=STOCKS, theta: float = 0.0, params: dict = None):
        self.raw_groups = base.groups
        self._base, self._theta, self._params = base, float(theta), params
        self._factors = np.nan_to_num(np.asarray(factors, dtype=float), nan=0.0)
        self._col = {s: j for j, s in enumerate(stocks)}
        self._session = None
        self._weak = frozenset()
        self._built = None
        self._built_for = None

    def set_session(self, i: int, now_ts=None):
        self._session = int(i)
        if self._theta > 0:
            z = inv.decayed_signal(self._base, now_ts, self._params)
            self._weak = frozenset(key for key, v in z.items() if abs(v) < self._theta)

    @property
    def groups(self):
        i = self._session
        if i is None:
            raise RuntimeError("ScaledEvents.groups read before a session was set (the clocked step list was bypassed)")
        if self._built_for != (i, self._weak):
            row = self._factors[i]
            self._built = {key: (ns, pos, signed * (0.0 if key in self._weak else row[self._col[key[1]]]))
                           for key, (ns, pos, signed) in self.raw_groups.items()}
            self._built_for = (i, self._weak)
        return self._built

    def factor(self, i: int, stock: str) -> float:
        return float(self._factors[i, self._col[stock]])


class _ClockedList(list):
    """The decision-timestamp list of a Market; reading item k tells `on_step` the session and the time of step k.  run()
    reads mkt.step_ts_list[k] exactly once per step, before it reads the events."""

    def __init__(self, items, step_sess, on_step):
        super().__init__(items)
        self._step_sess = step_sess
        self._on_step = on_step

    def __getitem__(self, k):
        v = super().__getitem__(k)
        if isinstance(k, (int, np.integer)):
            self._on_step(int(self._step_sess[k]), v)
        return v


class SizedMarket(bt.Market):
    """A Market whose liquidity-limit volume is ADV_W / unwind_hours, so inventory's limit = tier x vol x unwind_hours
    = tier x ADV_W (use run(..., limit_volume="avg")).  vol_now (order cap) and vol_day (impact) are untouched.  Build it with
    SizedMarket.view(base, ...): a view of an existing Market that shares all its arrays (no second Market build)."""

    @classmethod
    def view(cls, base, adv_steps: np.ndarray, events: ScaledEvents = None, unwind_hours: float = UNWIND):
        obj = object.__new__(cls)
        obj.__dict__.update(vars(base))
        obj.adv_steps = np.asarray(adv_steps, dtype=float)
        obj.vol_avg = obj.adv_steps / unwind_hours
        if events is not None:
            obj.step_ts_list = _ClockedList(base.step_ts_list, base.step_sess, events.set_session)
        return obj


def adv_per_session(mkt, W) -> np.ndarray:
    """ADV_W for each session of mkt's slice: array (n_sessions, 4); NaN where unknown."""
    return adv_tables()[str(W)].reindex(mkt.sess_dates).to_numpy(dtype=float)


# ------------------------------------------------------------------------------------------------
# 3. Configs, hashes, cache
# ------------------------------------------------------------------------------------------------
def make_config(kind="adv", b=None, W=None, tier=None, part_cap=None, base_usd=None, e1=False, e2=False, e3=False,
                k_stop=2.0, variant="hedged", theta=0.0, period=None) -> dict:
    """A config as a plain dict (JSON-able, hashable via config_hash).  kind 'adv' = D59 sizing, b = fraction of ADV_W per
    unit z (0.001 = 0.1%), W in '5','20','60','mix', tier / part_cap as fractions.  kind 'fixed' = a fixed-dollar reference
    (base_usd per z, today's tier 5% / part_cap 5% / gross cap $800k from inventory.DEFAULTS)."""
    per = tuple(period or DEV)
    c = {"kind": kind, "variant": variant, "theta": round(float(theta), 8), "k_stop": round(float(k_stop), 8),
         "e1": bool(e1), "e2": bool(e2), "e3": bool(e3), "period": [str(per[0]), str(per[1])]}
    if kind == "adv":
        c.update(b=round(float(b), 8), W=str(W), tier=round(float(tier), 8), part_cap=round(float(part_cap), 8))
    elif kind == "fixed":
        c.update(base_usd=float(base_usd), tier=float(inv.DEFAULTS["tier"]), part_cap=float(inv.DEFAULTS["part_cap"]))
    else:
        raise ValueError(f"unknown config kind {kind!r}")
    return c


def engine() -> str:
    """The version of everything but the config that decides a result: the code here, the engine's source files, the data."""
    return bt.engine_stamp(adv_from_daily, consolidated_daily_usd, adv_tables, adv_per_session, ScaledEvents, _ClockedList, SizedMarket,
                           lots_detail, exit_kwargs, run_config_arrays, scalars_of)


def config_hash(cfg: dict) -> str:
    blob = json.dumps({"v": CACHE_VERSION, "engine": engine(), **cfg}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def with_exit(cfg: dict, e1=False, e2=False, e3=False, k_stop=2.0) -> dict:
    c = dict(cfg)
    c.update(e1=bool(e1), e2=bool(e2), e3=bool(e3), k_stop=round(float(k_stop), 8))
    return c


def exit_key(cfg: dict) -> tuple:
    return (cfg["e1"], cfg["e2"], cfg["e3"], cfg["k_stop"])


def size_key(cfg: dict) -> tuple:
    return (cfg.get("b"), cfg.get("W"), cfg["tier"], cfg["part_cap"]) if cfg["kind"] == "adv" else ("fixed", cfg["base_usd"])


def label(cfg: dict) -> str:
    ex = "".join(n for n, on in (("E1", cfg["e1"]), ("E2", cfg["e2"]), ("E3", cfg["e3"])) if on) or "noE"
    if cfg["kind"] == "fixed":
        return f"fixed ${cfg['base_usd'] / 1e3:g}k|{ex}|k{cfg['k_stop']:g}"
    return f"b={cfg['b'] * 100:g}%|W={cfg['W']}|tier={cfg['tier'] * 100:g}%|part={cfg['part_cap'] * 100:g}%|{ex}|k{cfg['k_stop']:g}"


def cache_path(cfg: dict, cache_dir=None) -> Path:
    return Path(cache_dir or CACHE_DIR) / f"{config_hash(cfg)}.parquet"


def lots_path(cfg: dict, cache_dir=None) -> Path:
    return Path(cache_dir or CACHE_DIR) / f"{config_hash(cfg)}.lots.parquet"


def is_cached(cfg: dict, cache_dir=None) -> bool:
    """A config is cached when its daily file exists (it is written LAST, after the lots file)."""
    return cache_path(cfg, cache_dir).exists()


LOT_COLS = ["pnl", "gross_pnl", "notional", "hold", "entry_date", "exit_date", "stock"]   # hold = minutes of trading time (scorecard unit)


def write_cache(cfg: dict, daily: pd.DataFrame, scalars: dict, cache_dir=None, lots: pd.DataFrame = None):
    """Write the closed FIFO lots first, then the daily file (the marker `is_cached` looks for)."""
    path = cache_path(cfg, cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    if lots is None:
        lots = empty_lots()
    ltmp = lots_path(cfg, cache_dir).with_suffix(".tmp")
    lots[LOT_COLS].to_parquet(ltmp, index=False)
    os.replace(ltmp, lots_path(cfg, cache_dir))
    df = daily.copy()
    for k, v in scalars.items():
        df[k] = v
    df["cfg_json"] = json.dumps(cfg, sort_keys=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


DAILY_COLS = ["date", "pnl", "pnl_before_costs", "cost", "gross"]
SCALAR_COLS = ("fill_rate", "max_part", "n_fills", "n_unfilled", "traded_usd", "cost_bps", "seconds")


def read_cache(cfg: dict, cache_dir=None) -> tuple:
    """(daily DataFrame [date, pnl, pnl_before_costs, cost, gross], scalars dict)."""
    df = pd.read_parquet(cache_path(cfg, cache_dir))
    sc_ = {k: df[k].iloc[0] for k in SCALAR_COLS if k in df.columns}
    return df[DAILY_COLS].copy(), sc_


def read_lots(cfg: dict, cache_dir=None) -> pd.DataFrame:
    """The closed FIFO lots of a cached config (see lots_detail)."""
    p = lots_path(cfg, cache_dir)
    return pd.read_parquet(p) if p.exists() else empty_lots()


def empty_lots() -> pd.DataFrame:
    return pd.DataFrame({"pnl": np.array([], float), "gross_pnl": np.array([], float), "notional": np.array([], float),
                         "hold": np.array([], float),
                         "entry_date": pd.to_datetime(pd.Series([], dtype="datetime64[ns]")),
                         "exit_date": pd.to_datetime(pd.Series([], dtype="datetime64[ns]")), "stock": np.array([], dtype=np.int64)})


# ------------------------------------------------------------------------------------------------
# 3b. Closed FIFO lots with dates (D60 scorecard input) and the intended horizon (gate 4)
# ------------------------------------------------------------------------------------------------
def lots_detail(fills, sess_offs, sess_dates) -> pd.DataFrame:
    """Closed round trips by FIFO matching per stock, the SAME algorithm and the same numbers as backtest.lot_stats (pnl, notional,
    hold are equal to it; a test pins that) plus what the scorecard needs: gross_pnl (price move x shares BEFORE trade costs),
    entry_date / exit_date (the session of the entry and the exit fill) (hold stays in minutes of trading time, the unit of src/mft/scorecard.py; 390 per session).  One row per
    closed lot piece, in the order lot_stats returns them.  fills = run()['fills'] tuples (minute, stock, shares, price, cost, step)."""
    from collections import deque
    lots = [deque() for _ in STOCKS]
    rows = []
    for fi, j, nsh, px, cost, _k in sorted(fills, key=lambda f: (f[0], f[1])):
        cps = cost / abs(nsh)
        q = lots[j]
        rem = nsh
        while rem != 0 and q and q[0][0] * rem < 0:
            lot = q[0]
            m = min(abs(rem), abs(lot[0]))
            sign = 1.0 if lot[0] > 0 else -1.0
            gross = sign * m * (px - lot[1])
            rows.append((gross - m * lot[3] - m * cps, gross, m * lot[1], float(fi - lot[2]), lot[2], fi, j))
            lot[0] -= sign * m
            rem += sign * m
            if abs(lot[0]) < 1e-9:
                q.popleft()
        if abs(rem) > 1e-9:
            q.append([rem, px, fi, cps])
    if not rows:
        return empty_lots()
    a = np.array(rows, dtype=float)
    offs = np.asarray(sess_offs)
    dates = pd.DatetimeIndex(sess_dates)
    ent = np.clip(np.searchsorted(offs, a[:, 4], side="right") - 1, 0, len(dates) - 1)
    ext = np.clip(np.searchsorted(offs, a[:, 5], side="right") - 1, 0, len(dates) - 1)
    return pd.DataFrame({"pnl": a[:, 0], "gross_pnl": a[:, 1], "notional": a[:, 2], "hold": a[:, 3],
                         "entry_date": dates[ent], "exit_date": dates[ext],
                         "stock": a[:, 6].astype(np.int64)})


SESSION_MIN = 390.0
E3_SESSIONS = 3                      # D58 E3: the time stop


_HORIZON = {}


def planned_horizons() -> dict:
    """Planned hold of each source in trading sessions = the MEDIAN over its events of (planned exit session - entry session) in
    the C3 event table (src/mft/events.py: planned_exit is when the v1 plan closes the trade; entry_session its planned entry).
    Dev-period events only are not needed: the plan is fixed by the design (A 6, B_live 20, C20 20, weekly 4)."""
    if not _HORIZON:
        from src.lib import calendar as nyse
        from src.mft import events as mft_events
        ev = mft_events.load_events(variant="hedged", sources=list(bt.SOURCES))
        days = nyse.trading_days("2017-01-01", "2027-12-31")
        pe = pd.to_datetime(ev["planned_exit"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
        h = days.searchsorted(pd.to_datetime(ev["entry_session"])) * -1 + days.searchsorted(pe)
        for s_, g in pd.Series(np.asarray(h), index=ev["source"].to_numpy()).groupby(level=0):
            _HORIZON[str(s_)] = float(np.median(g.to_numpy()))
    return dict(_HORIZON)


def intended_horizon(cfg: dict, horizons: dict = None) -> float:
    """Intended horizon (sessions) for gate 4 of the D60 scorecard = the LONGEST planned exit among the sources in the config
    (all four of inventory.DEFAULTS' sources are always in: A, B_live, C20, weekly), taken from the C3 events' planned_exit minus
    entry_session (median per source).  With the E3 time stop switched on every source is exited after E3_SESSIONS sessions, so the
    intended horizon is min(that, 3)."""
    h = horizons or planned_horizons()
    longest = max(h[s_] for s_ in bt.SOURCES if s_ in h)
    return float(min(longest, E3_SESSIONS)) if cfg.get("e3") else float(longest)


# ------------------------------------------------------------------------------------------------
# 4. Engine exit options (D58): present only if another agent has added them
# ------------------------------------------------------------------------------------------------


def engine_exit_support() -> dict:
    """Which exit options bt.run offers.  style 'kwargs' = run(..., e1=, e2=, e3=); 'dict' = run(..., exits={...});
    None = absent (the exit alternation is skipped).  k_stop is an inventory parameter and always available."""
    names = set(inspect.signature(bt.run).parameters)
    if {"e1", "e2", "e3"} <= names:
        return {"style": "kwargs", "note": "bt.run has e1/e2/e3 keyword arguments"}
    if "exits" in names:
        return {"style": "dict", "note": "bt.run has an `exits` dict argument (keys e1, e2, e3)"}
    return {"style": None, "note": "bt.run (signature: " + ", ".join(sorted(names)) + ") has no e1/e2/e3 or exits option"}


def exit_kwargs(cfg: dict, style) -> dict:
    flags = {"e1": cfg["e1"], "e2": cfg["e2"], "e3": cfg["e3"]}
    if not any(flags.values()):
        return {}
    if style == "kwargs":
        return flags
    if style == "dict":
        return {"exits": flags}
    raise RuntimeError("an exit tool is switched on in the config but the engine has no exit option")


# ------------------------------------------------------------------------------------------------
# 5. Running one config
# ------------------------------------------------------------------------------------------------
_W = {}


def _setup(period):
    key = tuple(period)
    if key not in _W:
        _W[key] = bt.Market(*key)
    return _W[key]


def _prepared(variant):
    key = ("prep", variant)
    if key not in _W:
        _W[key] = bt.load_prepared(variant)
    return _W[key]


def run_config_arrays(base_mkt, prepared, cfg: dict, exit_style=None):
    """Run one config on an existing Market + prepared events.  Returns (res, acct, mkt_used)."""
    p = {"k_stop": cfg["k_stop"], "theta": cfg["theta"], "tier": cfg["tier"], "part_cap": cfg["part_cap"]}
    kw = exit_kwargs(cfg, exit_style)
    if cfg["kind"] == "fixed":
        p["base_usd"] = cfg["base_usd"]
        res = bt.run(base_mkt, prepared, p, cfg["variant"], **kw)
        return res, bt.account(base_mkt, res), base_mkt
    adv = adv_per_session(base_mkt, cfg["W"])                              # (n_sessions, 4)
    factors = cfg["b"] * adv / BASE_REF
    events = ScaledEvents(prepared, factors, theta=cfg["theta"], params=dict(p))
    mkt = SizedMarket.view(base_mkt, adv[base_mkt.step_sess], events)
    p.update(base_usd=BASE_REF, gross_cap_usd=BIG_GROSS, theta=0.0)          # `events` has applied theta already
    res = bt.run(mkt, events, p, cfg["variant"], limit_volume="avg", **kw)
    return res, bt.account(mkt, res), mkt


def scalars_of(mkt, res, acct, seconds: float) -> dict:
    fills = res["fills"]
    n_fills, n_unf = len(fills), int(res["unfilled"])
    if fills:
        k = np.fromiter((f[5] for f in fills), dtype=np.int64, count=n_fills)
        j = np.fromiter((f[1] for f in fills), dtype=np.int64, count=n_fills)
        notional = np.fromiter((abs(f[2]) * f[3] for f in fills), dtype=float, count=n_fills)
        part = notional / mkt.vol_now[k, j]
        part = part[np.isfinite(part)]
        traded = float(notional.sum())
        max_part = float(part.max()) if len(part) else float("nan")
    else:
        traded, max_part = 0.0, float("nan")
    cost = float(acct["daily"]["cost"].sum())
    return {"fill_rate": n_fills / (n_fills + n_unf) if (n_fills + n_unf) else float("nan"), "max_part": max_part,
            "n_fills": n_fills, "n_unfilled": n_unf, "traded_usd": traded,
            "cost_bps": cost / traded * 1e4 if traded > 0 else float("nan"), "seconds": float(seconds)}


def run_and_cache(cfg: dict, cache_dir=None) -> dict:
    """Worker entry point: run `cfg` (skipped if cached) and write its parquet.  Never raises: returns
    {'hash','label','status': 'cached'|'done'|'error','seconds','error'}."""
    h = config_hash(cfg)
    try:
        if is_cached(cfg, cache_dir):
            return {"hash": h, "label": label(cfg), "status": "cached", "seconds": 0.0}
        t0 = time.time()
        support = engine_exit_support()
        base = _setup(cfg["period"])
        res, acct, mkt = run_config_arrays(base, _prepared(cfg["variant"]), cfg, support["style"])
        sec = time.time() - t0
        lots = lots_detail(res["fills"], mkt.sess_offs, mkt.sess_dates)
        write_cache(cfg, acct["daily"][DAILY_COLS], scalars_of(mkt, res, acct, sec), cache_dir, lots)
        return {"hash": h, "label": label(cfg), "status": "done", "seconds": sec}
    except BaseException as e:  # noqa: BLE001  (a worker must report, not die; MemoryError included)
        return {"hash": h, "label": label(cfg), "status": "error", "seconds": 0.0, "error": f"{type(e).__name__}: {e}"}


def peak_memory_gb() -> float:
    """Peak working set of this process in GB (Windows psapi; psutil is not installed here).  NaN if unavailable."""
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        pm = PMC()
        pm.cb = ctypes.sizeof(pm)
        ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        if not ctypes.windll.psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pm), pm.cb):
            return float("nan")
        return pm.PeakWorkingSetSize / 2 ** 30
    except Exception:
        return float("nan")


def prefer_belownormal():
    """Windows below-normal priority for this process (other jobs share the machine)."""
    try:
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass


def worker_init():
    prefer_belownormal()
