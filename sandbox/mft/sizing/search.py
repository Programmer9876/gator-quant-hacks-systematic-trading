"""
search.py -- driver of the D59 sizing search (size = % of moving-average dollar volume) under the D60 scorecard, converging walk-forward.

RUN (project root; long runs in the background with a log; resumable -- cached configs are skipped)
    python sandbox/mft/sizing/search.py --plan                  # counts, worker plan, time estimate; runs nothing
    python sandbox/mft/sizing/search.py --time-one              # times ONE real dev config end to end, runs nothing else
    python sandbox/mft/sizing/search.py [--workers N] [--deadline 2026-10-04T08:30]      # the whole search (no deadline = the full grids)
    python sandbox/mft/sizing/search.py --describe-2025         # AFTER the search: final setting once on 2025-01..2026-09

PROCEDURE (decisions D58 / D59 / D60; every number comes from the engine's ONE run per config over the whole dev period)
  * config   b (fraction of ADV_W per unit z) x W (5, 20, 60, mix) x tier x part_cap, exit setting (E1/E2/E3, k_stop)
  * each config is cached with its daily P&L AND its closed FIFO lots (pnl, gross pnl, notional, hold, entry/exit date), so the D60
    scorecard (src/mft/scorecard.py) can be computed per config and per year range without re-running.
  * the D60 COMPARISON RULE picks (sizing_rules.select_d60): gates (expectancy > 0, PF >= 1.2, cost share <= 50%, p90 hold <= 3 x intended
    horizon) on the selection years; rank by after-cost expectancy in bps of traded notional; among configs within one SE of the best (the SE
    of that ratio, src/mft/scorecard.py expectancy_bps_se_nw; amended in December 2026) take the LARGEST mean gross exposure; ties PF then
    p90 hold; nothing passes -> same rule on all, labelled NOT DEPLOYABLE.  The pick with the SE used before is reported next to it.
  * walk-forward: test years = years with enough days (2021..2024 for the dev period); for each test year Y the rule is applied on lots
    closing and days in years < Y ONLY; its year-Y slice is out of sample.  Deployment pick = the rule on all dev years.
  * rounds: 1 = D59 grid; k+1 = refine around the deployment pick; stop when the pick repeats in two consecutive rounds, or after 4 rounds.
  * exit alternation (if the engine has e1/e2/e3): E1 x E2 x E3 x k_stop {1.5, 2, 3} at the sizing pick (E2 only with k_stop 3: a tighter stop
    always fires first), on ALL dev years, so the walk-forward of a pick with a searched exit is out of sample for the size only; same rule; fewer tools only breaks a tie on
    capacity / PF / p90 hold (D60: 'preferring fewer tools on ties'); then sizing refine rounds under that exit setting (same stopping rule as the sizing rounds,
    neighbours from the values tried under the old AND new exit); repeat until neither changes (max 3 alternations; reported as NOT converged if the cap is hit).
  * Sharpe and max drawdown (depth + duration) are computed for every config and used at the END: judge_table compares the final pick, its
    walk-forward OOS result and the fixed-dollar references on Sharpe and drawdown next to the scorecard.
  * every config ever run counts in n_trials of the deflated Sharpe of the deployment pick.
Outputs (sandbox/mft/sizing/): results_all.csv rounds.csv fold_picks.csv capacity_curve.csv gate_failures.csv exit_grid.csv final_judgement.csv
REPORT.md search_state.json run.log cache/<hash>.parquet + cache/<hash>.lots.parquet
"""
import ctypes
import itertools
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

PER_WORKER_GB = 0.8          # measured: one worker holds the minute grid + events, about 0.5 GB peak 0.7 GB
RESERVE_GB = 3.0             # leave this much of the available RAM to the rest of the machine


def available_gb() -> float:
    """Available physical RAM in GB (Windows GlobalMemoryStatusEx, Linux /proc/meminfo; psutil is not installed here)."""
    if os.name != "nt":
        try:
            with open("/proc/meminfo", encoding="ascii") as f:
                return next(int(line.split()[1]) for line in f if line.startswith("MemAvailable")) / 2 ** 20
        except (OSError, StopIteration):                    # macOS: only the installed RAM is known, plan with half of it
            return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 31
    class _M(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in
                                                                              "tp ap tpf apf tv av ae".split()]
    m = _M()
    m.length = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ap / 2 ** 30


def plan_workers(requested=None, per_worker_gb=PER_WORKER_GB, reserve_gb=RESERVE_GB, force=False) -> tuple:
    """(workers, note).  cores - 2, cut down so that workers x per_worker_gb <= available - reserve; at least 1."""
    cores = os.cpu_count() or 4
    by_cpu = max(1, cores - 2)
    avail = available_gb()
    by_mem = math.floor((avail - reserve_gb) / per_worker_gb)
    want = by_cpu if requested is None else int(requested)
    n = min(want, max(by_mem, 0))
    note = f"cores {cores}, available RAM {avail:.1f} GB, reserve {reserve_gb:g} GB, {per_worker_gb:g} GB per worker -> memory allows {max(by_mem, 0)}, cpu allows {by_cpu}"
    if force and requested:
        return int(requested), note + f"; FORCED to {int(requested)} workers (memory check overridden by --force-workers)"
    if n < 1:
        n = 1
        note += "; MEMORY IS BELOW THE BUDGET, running 1 worker anyway (the minimum that can run at all)"
    return n, note


# the memory guard reads its job cap at import: set it from the worker plan BEFORE `import src`
if "MEMGUARD_JOB_GB" not in os.environ:
    _w, _ = plan_workers()
    # safety net only (the planner below enforces the real budget): room for every cpu-allowed worker, since the plan is re-made per batch
    os.environ["MEMGUARD_JOB_GB"] = f"{min(14.0, max(4.0, max(1, (os.cpu_count() or 4) - 2) * 1.0 + 1.5)):.1f}"

import src  # noqa: E402,F401  (memory guard)

import concurrent.futures as cf  # noqa: E402
import multiprocessing as mp  # noqa: E402
from scipy import stats  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import sizing_core as sc  # noqa: E402
import sizing_rules as sr  # noqa: E402
import sizing_select as ss  # noqa: E402
from src.mft import backtest as bt  # noqa: E402

OUT = HERE
STOCKS = sc.STOCKS

# ------------------------------------------------------------------------------------------------
# Grids (b and the caps are given in PERCENT here, stored as fractions in the configs)
# ------------------------------------------------------------------------------------------------
ROUND1 = {"b": [0.05, 0.1, 0.25, 0.5, 1.0], "W": ["5", "20", "60", "mix"], "tier": [2.0, 5.0, 10.0],
          "part_cap": [2.5, 5.0, 10.0], "fixed": [50_000, 100_000, 250_000]}
EXIT_K = [2.0, 1.5, 3.0]          # incumbent k_stop first, so an exact tie keeps it
# E2 with k_stop 1.5 or 2 is left out: that stop always closes the position before E2's first tier, so those 8 settings were exact copies of
# the ones without E2 and only added trials
EXIT_GRID = [(e1, e2, e3, k) for e1, e2, e3 in itertools.product([False, True], repeat=3) for k in EXIT_K
             if not (e2 and bt.e2_never_acts(1.0, k))]
BASE_EXIT = dict(e1=False, e2=False, e3=False, k_stop=2.0)
# ways to shrink the round-1 grid if the clock says it will not fit (applied in this order, each one reported)
REDUCERS = [("part_cap", [5.0, 10.0], "part_cap {5,10}% only (2.5% dropped)"),
            ("tier", [5.0, 10.0], "tier {5,10}% only (2% dropped)"),
            ("W", ["5", "20", "60"], "W {5,20,60} only (mix dropped)"),
            ("b", [0.1, 0.25, 0.5, 1.0], "b {0.1..1}% only (0.05% dropped)")]


def refresh_workers(ctx):
    """Re-plan the worker count from the RAM available NOW (other jobs come and go).  If memory does not even allow one worker within the
    budget (available - 3 GB), wait up to --mem-wait-min minutes (never past the deadline minus 10 min) for it to free up; after that run
    ONE worker and say so in the log."""
    waited = 0.0
    while True:
        avail = available_gb()
        by_mem = math.floor((avail - RESERVE_GB) / PER_WORKER_GB)
        left = time_left_s(ctx)
        can_wait = waited < ctx.a.mem_wait_min * 60 and (left is None or left > 600) and not ctx.a.force_workers
        if by_mem >= 1 or not can_wait:
            break
        if waited == 0:
            ctx.log(f"memory: {avail:.1f} GB available, budget needs {RESERVE_GB + PER_WORKER_GB:.1f} GB for one worker; waiting up to {ctx.a.mem_wait_min} min")
        time.sleep(30)
        waited += 30
    w, note = plan_workers(ctx.a.workers, force=ctx.a.force_workers)
    if w != ctx.workers or waited:
        ctx.log(f"workers {ctx.workers} -> {w}: {note}" + (f" (waited {waited / 60:.1f} min for memory)" if waited else ""))
    ctx.workers, ctx.worker_note = w, note


class Ctx:
    """Everything the phases share."""

    def __init__(self, a):
        self.a = a
        self.cache_dir = Path(a.cache_dir)
        self.out = Path(a.out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.workers, self.worker_note = plan_workers(a.workers, force=a.force_workers)
        self.deadline = None if a.deadline.lower() == "none" else datetime.fromisoformat(a.deadline)
        self.period = (a.start, a.end)
        self.registry = {}                  # hash -> dict(cfg, phase, round)
        self.log_path = self.out / "run.log"
        self.seconds = []                   # measured seconds per freshly run config
        self.dropped = []
        self.notes = []

    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


# ------------------------------------------------------------------------------------------------
# Running configs (process pool, resumable)
# ------------------------------------------------------------------------------------------------
def run_configs(cfgs, workers, cache_dir, log=print, runner=None) -> list:
    """Run the configs that are not on disk yet.  runner(cfg) -> result dict replaces the real worker (tests).  Returns the
    result dicts of the configs that had to run.  With workers <= 1 or a runner, everything runs in this process."""
    uniq, seen = [], set()
    for c in cfgs:
        h = sc.config_hash(c)
        if h not in seen:
            seen.add(h)
            uniq.append(c)
    todo = [c for c in uniq if not sc.is_cached(c, cache_dir)]
    log(f"{len(uniq)} configs requested, {len(uniq) - len(todo)} already cached, {len(todo)} to run on {workers} worker(s)")
    out, t0, errors = [], time.time(), 0

    def progress(i, r):
        el = time.time() - t0
        eta = el / i * (len(todo) - i)
        log(f"{i}/{len(todo)} {r['status']:5s} {r['label']}  {r['seconds']:.0f}s   elapsed {el / 60:.1f} min, eta {eta / 60:.1f} min"
            + (f"   ERROR {r.get('error')}" if r["status"] == "error" else ""))

    if not todo:
        return out
    if runner is not None or workers <= 1:
        fn = runner or (lambda c: sc.run_and_cache(c, cache_dir))
        for i, c in enumerate(todo, 1):
            r = fn(c)
            out.append(r)
            progress(i, r)
    else:
        with cf.ProcessPoolExecutor(max_workers=min(workers, len(todo)), mp_context=mp.get_context("spawn"),
                                    initializer=sc.worker_init) as ex:
            futs = {ex.submit(sc.run_and_cache, c, str(cache_dir)): c for c in todo}
            for i, f in enumerate(cf.as_completed(futs), 1):
                try:
                    r = f.result()
                except Exception as e:  # a worker process died (e.g. out of memory): report, keep the others
                    c = futs[f]
                    r = {"hash": sc.config_hash(c), "label": sc.label(c), "status": "error", "seconds": 0.0,
                         "error": f"worker died: {type(e).__name__}: {e}"}
                out.append(r)
                progress(i, r)
    errors = [r for r in out if r["status"] == "error"]
    if errors:
        log(f"WARNING: {len(errors)} config(s) failed; they are left out of the selection (re-run to retry)")
    if any(r["hash"] not in seen for r in out):             # a worker started after a source or data file had changed
        raise RuntimeError("the engine or its data changed while the search was running: start it again")
    return out



# ------------------------------------------------------------------------------------------------
# Pools, validity mask, selection helpers
# ------------------------------------------------------------------------------------------------
def engine_valid(dates):
    """Boolean mask of the days the engine allows (COVID mask).  The current engine has none: COVID is handled by the v1 COVID
    rules in the events (signals absent) and by the kill-switch windows -- see sizing_core notes."""
    from src.mft import backtest as bt
    for name in ("covid_mask", "valid_days_mask", "regime_mask"):
        f = getattr(bt, name, None)
        if callable(f):
            return np.asarray(f(dates), dtype=bool), f"engine mask bt.{name}"
    return np.ones(len(dates), dtype=bool), "no day mask in the engine (COVID is handled by absent signals and kill-switch windows)"


def make_pool(cfgs, cache_dir):
    return ss.Pool.from_cache(cfgs, cache_dir)


def dev_years_of(pool):
    return sorted(set(pool.years.tolist()))


def evaluate(pool, test_years, idx=None, prefer_fewer_tools=False):
    """Deployment pick on ALL dev years (D60 rule) + the walk-forward procedure, for the pool (optionally only the configs `idx`)."""
    idx = list(range(len(pool))) if idx is None else list(idx)
    if not idx:
        return None
    dep = ss.select(pool, dev_years_of(pool), idx, prefer_fewer_tools)
    wf = ss.walk_forward_d60(pool, test_years, idx, prefer_fewer_tools=prefer_fewer_tools)
    return {"idx": idx, "dep": dep, "wf": wf, "pick_idx": dep["pool_pick"]}


# ------------------------------------------------------------------------------------------------
# Config builders and budget
# ------------------------------------------------------------------------------------------------
def adv_cfg(ctx, b_pct, W, tier_pct, part_pct, ex=None):
    ex = ex or BASE_EXIT
    return sc.make_config("adv", b=b_pct / 100.0, W=W, tier=tier_pct / 100.0, part_cap=part_pct / 100.0, e1=ex["e1"], e2=ex["e2"],
                          e3=ex["e3"], k_stop=ex["k_stop"], variant=ctx.a.variant, theta=ctx.a.theta, period=ctx.period)


def fixed_cfg(ctx, usd):
    return sc.make_config("fixed", base_usd=usd, variant=ctx.a.variant, theta=ctx.a.theta, period=ctx.period, **BASE_EXIT)


def grid_cfgs(ctx, axes, ex=None):
    return [adv_cfg(ctx, b, W, t, p, ex) for b, W, t, p in itertools.product(axes["b"], axes["W"], axes["tier"], axes["part_cap"])]


def pct(x):
    return round(float(x) * 100.0, 8)


def sec_per_config(ctx):
    return float(np.median(ctx.seconds)) if ctx.seconds else ctx.a.sec_per_config


def time_left_s(ctx):
    return None if ctx.deadline is None else (ctx.deadline - datetime.now()).total_seconds()


def fit_batch(ctx, cfgs, label_, priority, reducible_axes=None, builder=None):
    """Cut a batch that would not finish in time.  Allowed: frac_budget of the time left to the deadline.  Round 1 first
    shrinks axes in the order of REDUCERS; then (and in every later batch) drops the lowest-priority configs.  Every cut is
    logged and kept in ctx.dropped (printed in rounds.csv and REPORT.md) -- nothing is cut silently."""
    left = time_left_s(ctx)
    new = [c for c in cfgs if sc.config_hash(c) not in ctx.registry and not sc.is_cached(c, ctx.cache_dir)]
    if left is None or not new:
        return cfgs, ""
    budget = left * ctx.a.frac_budget
    est = len(new) * sec_per_config(ctx) / ctx.workers
    if est <= budget:
        return cfgs, ""
    msgs = []
    if reducible_axes is not None:
        axes = {k: list(v) for k, v in reducible_axes.items()}
        for key, keep, text in REDUCERS:
            if all(v in axes[key] for v in keep) and len(axes[key]) > len(keep):
                axes[key] = list(keep)
                msgs.append(text)
                cfgs = builder(axes)
                new = [c for c in cfgs if sc.config_hash(c) not in ctx.registry and not sc.is_cached(c, ctx.cache_dir)]
                est = len(new) * sec_per_config(ctx) / ctx.workers
                if est <= budget:
                    break
    if est > budget:
        keep_n = max(0, int(budget * ctx.workers / sec_per_config(ctx)))
        ranked = sorted(new, key=priority)
        cut = ranked[keep_n:]
        cutset = {sc.config_hash(c) for c in cut}
        cfgs = [c for c in cfgs if sc.config_hash(c) not in cutset]
        msgs.append(f"{len(cut)} lowest-priority configs dropped (kept {keep_n} new)")
    text = f"{label_}: over the time budget (est {est / 60:.0f} min vs {budget / 60:.0f} min allowed of {left / 60:.0f} min left): " + "; ".join(msgs)
    ctx.log("DROPPED " + text)
    ctx.dropped.append(text)
    return cfgs, text


def register(ctx, cfgs, phase, rnd):
    for c in cfgs:
        ctx.registry.setdefault(sc.config_hash(c), {"cfg": c, "phase": phase, "round": rnd})


def run_batch(ctx, cfgs, phase, rnd):
    t0 = time.time()
    if any(not sc.is_cached(c, ctx.cache_dir) for c in cfgs):
        refresh_workers(ctx)
    res = run_configs(cfgs, ctx.workers, ctx.cache_dir, ctx.log)
    for r in res:
        if r["status"] == "done":
            ctx.seconds.append(r["seconds"])
    register(ctx, [c for c in cfgs if sc.is_cached(c, ctx.cache_dir)], phase, rnd)
    return time.time() - t0


def tried_values(ctx, ex_key):
    pool = [v["cfg"] for v in ctx.registry.values() if v["cfg"]["kind"] == "adv" and sc.exit_key(v["cfg"]) == ex_key]
    return {"b": sorted({pct(c["b"]) for c in pool}), "tier": sorted({pct(c["tier"]) for c in pool}),
            "part_cap": sorted({pct(c["part_cap"]) for c in pool})}


def adv_pool_cfgs(ctx, ex_key, hashes=None):
    return [v["cfg"] for h, v in ctx.registry.items() if v["cfg"]["kind"] == "adv" and sc.exit_key(v["cfg"]) == ex_key
            and (hashes is None or h in hashes) and sc.is_cached(v["cfg"], ctx.cache_dir)]


# ------------------------------------------------------------------------------------------------
# Result tables
# ------------------------------------------------------------------------------------------------
def pick_row(pool, i, years):
    r = pool.row(i, years)
    return {"dev_sharpe": r["sharpe"], "dev_net_pnl": r["net_pnl"], "mean_gross": r["mean_gross"], "exp_bps": r["exp_bps"],
            "se_bps": r["se_bps"], "se_bps_old": r["se_bps_old"], "profit_factor": r["profit_factor"], "p90_hold": r["p90_hold"], "deployable": r["deployable"],
            "max_dd_usd": r["max_dd_usd"], "max_dd_days": r["max_dd_days"], "longest_underwater_days": r["longest_underwater_days"]}


def results_all(ctx):
    """One row per config ever registered (dev period): parameters, dev Sharpe, per-year Sharpe, mean gross, cost bps, fill rate, max
    participation, the 7 D60 metrics (selection years = all dev years) and the gate booleans.  Configs are loaded one at a time."""
    rows = []
    horizons = sc.planned_horizons()
    for h, v in ctx.registry.items():
        c = v["cfg"]
        if tuple(c["period"]) != tuple(ctx.period) or not sc.is_cached(c, ctx.cache_dir):
            continue
        pool = ss.Pool.from_cache([c], ctx.cache_dir, horizons)
        yrs = dev_years_of(pool)
        r = pool.row(0, yrs)
        card = r["_card"]
        scal = pool.scalars[0]
        row = {"hash": h, "phase": v["phase"], "round": v["round"], "kind": c["kind"], "variant": c["variant"],
               "b_pct": pct(c["b"]) if c["kind"] == "adv" else np.nan, "W": c.get("W", ""), "base_usd": c.get("base_usd", np.nan),
               "tier_pct": pct(c["tier"]), "part_cap_pct": pct(c["part_cap"]), "e1": c["e1"], "e2": c["e2"], "e3": c["e3"],
               "k_stop": c["k_stop"], "theta": c["theta"], "dev_sharpe": r["sharpe"], "dev_net_pnl": r["net_pnl"],
               "dev_cost_usd": float(pool.daily[0]["cost"].sum()), "mean_gross": r["mean_gross"], "cost_bps": float(scal.get("cost_bps", np.nan)),
               "fill_rate": float(scal.get("fill_rate", np.nan)), "max_participation": float(scal.get("max_part", np.nan)),
               "seconds": float(scal.get("seconds", np.nan)), "max_dd_usd": r["max_dd_usd"], "max_dd_days": r["max_dd_days"],
               "longest_underwater_days": r["longest_underwater_days"], "intended_horizon": r["intended_horizon"],
               "exp_bps": r["exp_bps"], "se_bps": r["se_bps"], "n_lots": r["n_lots"], "profit_factor": r["profit_factor"],
               "p90_hold": r["p90_hold"], "median_hold": r["median_hold"], "cost_share_ratio": r["cost_share"], "skew": r["skew"]}
        for k, val in card.items():
            if not k.startswith("_"):
                row[f"sc_{k}"] = val
        for k in sr.GATE_NAMES:
            row[f"gate_{k}"] = r[f"gate_{k}"]
        row["deployable"] = r["deployable"]
        row["flag_dd_duration"], row["flag_skew"] = r["flag_dd_duration"], r["flag_skew"]
        for y in yrs:
            row[f"sharpe_{y}"] = sr.sharpe(pool.daily[0]["pnl"].to_numpy(float)[pool.years == y])
        rows.append(row)
    return pd.DataFrame(rows)


def gate_failure_table(table: pd.DataFrame) -> pd.DataFrame:
    """How often each gate fails (on the selection years = all dev years), overall and by region of the grid: for each value of b, W,
    tier, part_cap (marginals over the others) and for the fixed-dollar references.  Shares are of the configs in the group."""
    gcols = [f"gate_{g}" for g in sr.GATE_NAMES]
    out = []

    def add(group, value, sub):
        if len(sub) == 0:
            return
        r = {"group": group, "value": value, "n_configs": len(sub)}
        for g in sr.GATE_NAMES:
            r[f"fail_{g}"] = float((~sub[f"gate_{g}"].astype(bool)).mean())
        r["fail_any"] = float((~sub["deployable"].astype(bool)).mean())
        r["n_pass_all"] = int(sub["deployable"].astype(bool).sum())
        out.append(r)

    if not len(table):
        return pd.DataFrame()
    adv = table[table["kind"] == "adv"]
    add("all", "all configs", table)
    add("kind", "%ADV", adv)
    add("kind", "fixed-dollar", table[table["kind"] == "fixed"])
    for col, name in (("b_pct", "b (% of ADV)"), ("W", "W"), ("tier_pct", "tier (%)"), ("part_cap_pct", "part_cap (%)"), ("k_stop", "k_stop")):
        for v in sorted(adv[col].dropna().unique(), key=lambda z: (str(type(z)), z)):
            add(name, v, adv[adv[col] == v])
    for e in ("e1", "e2", "e3"):
        add(e, "on", adv[adv[e].astype(bool)])
    return pd.DataFrame(out)


def fold_rows_of(wf, phase, rnd, what):
    f = wf["folds"].copy()
    if len(f):
        f.insert(0, "procedure", what)
        f.insert(0, "round", rnd)
        f.insert(0, "phase", phase)
    return f


# ------------------------------------------------------------------------------------------------
# The search
# ------------------------------------------------------------------------------------------------
def md_table(df, floatfmt="{:.3f}"):
    if df is None or len(df) == 0:
        return "(none)\n"
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append(floatfmt.format(v) if np.isfinite(v) else ("inf" if v == np.inf else ""))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def search(ctx):
    a = ctx.a
    ex_key = sc.exit_key(adv_cfg(ctx, 1, "5", 5, 5))
    axes = json.loads(a.grid_json) if a.grid_json else {k: ROUND1[k] for k in ("b", "W", "tier", "part_cap")}
    fixed = json.loads(a.fixed_json) if a.fixed_json else ROUND1["fixed"]
    history, rounds_rows, fold_frames = [], [], []
    r1_hashes = set()
    state = {"started": datetime.now().isoformat(timespec="seconds"), "workers": ctx.workers, "worker_note": ctx.worker_note}

    from src.mft import data
    sess = data.sessions()
    dates_all = pd.DatetimeIndex(sess["date"])
    dates_all = dates_all[(dates_all >= pd.Timestamp(ctx.period[0])) & (dates_all <= pd.Timestamp(ctx.period[1]))]
    mask, mask_note = engine_valid(dates_all)
    test_years = sr.eligible_test_years(dates_all, mask, a.min_test_days, a.min_train_days)
    scsrc = "src/mft/scorecard.py"
    horizons = sc.planned_horizons()
    ctx.log(f"test years {test_years} (>= {a.min_test_days} valid days in the year and >= {a.min_train_days} valid days before it); {mask_note}")
    ctx.log(f"scorecard from {scsrc}; planned horizons per source {horizons} -> intended horizon {sc.intended_horizon({'e3': False}, horizons):g} sessions "
            f"(E3 on: {sc.intended_horizon({'e3': True}, horizons):g})")
    ctx.log(f"workers {ctx.workers}: {ctx.worker_note}")
    state.update(test_years=test_years, mask_note=mask_note, min_train_days=a.min_train_days, min_test_days=a.min_test_days,
                 scorecard_source=scsrc, planned_horizons=horizons)

    # ---- rounds of the sizing search
    rnd, phase = 0, "sizing"
    pool, ev = None, None
    while True:
        rnd += 1
        pool = ev = ev1 = None            # free the previous round's pool (about 0.5 GB) while the next batch runs on the workers
        cur_axes = {k: list(v) for k, v in axes.items()}
        builder = lambda ax: grid_cfgs(ctx, ax)  # noqa: E731
        cfgs = builder(cur_axes)
        refs = [fixed_cfg(ctx, u) for u in fixed] if rnd == 1 else []
        pk = history[-1]["pick_cfg"] if history else None

        def priority(c, pk=pk):
            if c["kind"] != "adv":          # the fixed-dollar references have no b, W, ...: keep them first
                return (-1.0,)
            if pk is None:
                mid = {"b": sorted(axes["b"])[len(axes["b"]) // 2], "tier": 5.0, "part_cap": 5.0}
                return (abs(math.log(pct(c["b"]) / mid["b"])), abs(pct(c["tier"]) - mid["tier"]), abs(pct(c["part_cap"]) - mid["part_cap"]))
            return (sum(c[k] != pk[k] for k in ("W", "tier", "part_cap")) + (c["b"] != pk["b"]), abs(math.log(c["b"] / pk["b"])))

        cfgs, drop_txt = fit_batch(ctx, cfgs + refs, f"round {rnd}", priority, cur_axes if rnd == 1 else None,
                                   (lambda ax: grid_cfgs(ctx, ax) + refs) if rnd == 1 else None)
        if rnd == 1 and drop_txt:      # axes may have been reduced: recover the surviving axes from the configs
            kept = [c for c in cfgs if c["kind"] == "adv"]
            axes = {"b": sorted({pct(c["b"]) for c in kept}), "W": [w for w in sr.W_ORDER if w in {c["W"] for c in kept}],
                    "tier": sorted({pct(c["tier"]) for c in kept}), "part_cap": sorted({pct(c["part_cap"]) for c in kept})}
        n_new = len([c for c in cfgs if sc.config_hash(c) not in ctx.registry])
        secs = run_batch(ctx, cfgs, phase, rnd)
        if rnd == 1:
            r1_hashes = {sc.config_hash(c) for c in cfgs if c["kind"] == "adv" and sc.is_cached(c, ctx.cache_dir)}
        pool = make_pool(adv_pool_cfgs(ctx, ex_key), ctx.cache_dir)
        if not len(pool):
            raise SystemExit("no sizing configuration finished (too little time before the deadline, or errors: see run.log)")
        ev = evaluate(pool, test_years)
        ev1 = evaluate(pool, test_years, [i for i, h in enumerate(pool.hashes) if h in r1_hashes]) if r1_hashes else None
        pick = pool.cfgs[ev["pick_idx"]]
        yrs = dev_years_of(pool)
        info = pick_row(pool, ev["pick_idx"], yrs)
        wf = ev["wf"]
        row = {"phase": phase, "round": rnd, "pool_size": len(ev["idx"]), "new_configs": n_new, "pick_label": sc.label(pick),
               "pick_hash": sc.config_hash(pick), "b_pct": pct(pick["b"]), "W": pick["W"], "tier_pct": pct(pick["tier"]),
               "part_cap_pct": pct(pick["part_cap"]), "verdict": ev["dep"]["label"], "n_pass_gates": ev["dep"]["n_pass"],
               "exp_bps": info["exp_bps"], "se_bps": info["se_bps"], "mean_gross": info["mean_gross"], "profit_factor": info["profit_factor"],
               "p90_hold": info["p90_hold"], "dev_sharpe": info["dev_sharpe"], "dev_net_pnl": info["dev_net_pnl"],
               "max_dd_usd": info["max_dd_usd"], "max_dd_days": info["max_dd_days"],
               "oos_exp_bps": wf["exp_bps"], "oos_sharpe": wf["sharpe"], "oos_net_pnl": wf["net_pnl"], "oos_max_dd_usd": wf["max_dd_usd"],
               "oos_mean_gross": wf["mean_gross"],
               "oos_exp_bps_round1_pool": ev1["wf"]["exp_bps"] if ev1 else float("nan"),
               "oos_sharpe_round1_pool": ev1["wf"]["sharpe"] if ev1 else float("nan"),
               "test_years": ",".join(map(str, test_years)), "batch_minutes": secs / 60, "dropped": drop_txt}
        history.append({"pick": row["pick_hash"], "pick_cfg": pick})
        stop, reason = sr.converged(history, a.max_rounds)
        if time_left_s(ctx) is not None and time_left_s(ctx) < 120 and not stop:
            stop, reason = True, "out of time (deadline within 2 minutes)"
        row.update(stopped=stop, reason=reason)
        rounds_rows.append(row)
        fold_frames.append(fold_rows_of(wf, phase, rnd, "cumulative pool"))
        if ev1 and rnd > 1:
            fold_frames.append(fold_rows_of(ev1["wf"], phase, rnd, "round-1 pool only"))
        ctx.log(f"ROUND {rnd}: pick {row['pick_label']}  {ev['dep']['label']}  exp {info['exp_bps']:+.2f} bp (SE {info['se_bps']:.2f})  "
                f"mean gross ${info['mean_gross']:,.0f}  dev SR {info['dev_sharpe']:.2f}  OOS exp {wf['exp_bps']:+.2f} bp  OOS SR {wf['sharpe']:.2f}  -> {reason}")
        pd.DataFrame(rounds_rows).to_csv(ctx.out / "rounds.csv", index=False)
        if stop:
            break
        axes = sr.refine_axes({"b": pick["b"] * 100, "W": pick["W"], "tier": pick["tier"] * 100, "part_cap": pick["part_cap"] * 100},
                              tried_values(ctx, ex_key))

    # ---- fixed-dollar references through the same procedure
    refs = [fixed_cfg(ctx, u) for u in fixed]
    ref_pool = make_pool([c for c in refs if sc.is_cached(c, ctx.cache_dir)], ctx.cache_dir)
    ref_ev = evaluate(ref_pool, test_years) if len(ref_pool) else None
    if ref_ev:
        fold_frames.append(fold_rows_of(ref_ev["wf"], "reference", 0, "fixed-dollar references"))

    final_pick, final_ex = history[-1]["pick_cfg"], ex_key
    final_pool, final_ev = pool, ev
    exit_rows, exit_note = [], ""
    alt_log, alt_converged = [], False
    alt_state = {"converged": None, "max_alt": a.max_alt, "n_alternations": 0, "log": [], "text": "exit alternation not run"}
    support = sc.engine_exit_support()
    if a.no_exits:
        exit_note = "exit alternation skipped (--no-exits)"
    elif support["style"] is None:
        exit_note = "EXIT ALTERNATION SKIPPED: " + support["note"] + ". The sizing result above is with the engine's existing stop only (k_stop 2)."
    if exit_note:
        ctx.log(exit_note)
    else:
        ctx.log("exit alternation: " + support["note"])
        for alt in range(1, a.max_alt + 1):
            base = final_pick
            grid = [sc.with_exit(base, *ex) for ex in EXIT_GRID]
            grid, drop_txt = fit_batch(ctx, grid, f"exit grid {alt}", lambda c: (c["e1"] + c["e2"] + c["e3"], abs(c["k_stop"] - 2.0)))
            run_batch(ctx, grid, "exit", alt)
            gp = make_pool([c for c in grid if sc.is_cached(c, ctx.cache_dir)], ctx.cache_dir)
            gy = dev_years_of(gp)
            sel = ss.select(gp, gy, prefer_fewer_tools=True)
            if sel["pool_pick"] is None:
                ctx.log("exit grid: no usable configuration; alternation stopped")
                break
            new_ex = sc.exit_key(gp.cfgs[sel["pool_pick"]])
            for pos, rr in sel["rows"].iterrows():
                c = gp.cfgs[int(rr["pool_index"])]
                exit_rows.append({"alternation": alt, "e1": c["e1"], "e2": c["e2"], "e3": c["e3"], "k_stop": c["k_stop"], "exp_bps": rr["exp_bps"],
                                  "se_bps": rr["se_bps"], "profit_factor": rr["profit_factor"], "p90_hold": rr["p90_hold"],
                                  "intended_horizon": rr["intended_horizon"], "deployable": rr["deployable"], "mean_gross": rr["mean_gross"],
                                  "dev_sharpe": rr["sharpe"], "dev_net_pnl": rr["net_pnl"], "within_1se": pos in sel["candidates"], "picked": pos == sel["pick"]})
            exit_changed = new_ex != final_ex
            ctx.log(f"ALTERNATION {alt}: exit pick e1/e2/e3/k_stop = {new_ex} (was {final_ex}); {sel['label']}")
            size_changed = False
            if exit_changed:
                ex = dict(e1=new_ex[0], e2=new_ex[1], e3=new_ex[2], k_stop=new_ex[3])
                start_pick = final_pick
                inner_hist, pool2, ev2, new_pick = [], None, None, start_pick
                tp = start_pick
                for irnd in range(1, a.max_rounds + 1):
                    pool2 = ev2 = None
                    # neighbours for the refinement come from the values tried under the OLD and the NEW exit setting (the b axis is shared);
                    # reading only the old exit's values left the new exit's pool with an untried edge (fixed after review)
                    tv_old, tv_new = tried_values(ctx, final_ex), tried_values(ctx, new_ex)
                    tv = {k: sorted(set(tv_old[k]) | set(tv_new[k])) for k in tv_old}
                    ax = sr.refine_axes({"b": tp["b"] * 100, "W": tp["W"], "tier": tp["tier"] * 100, "part_cap": tp["part_cap"] * 100}, tv)
                    cfgs = grid_cfgs(ctx, ax, ex)
                    pk = tp
                    cfgs, drop2 = fit_batch(ctx, cfgs, f"sizing refine {alt}.{irnd}",
                                            lambda c, pk=pk: (sum(c[k] != pk[k] for k in ("W", "tier", "part_cap")) + (c["b"] != pk["b"]),
                                                              abs(math.log(c["b"] / pk["b"]))))
                    n_new2 = len([c for c in cfgs if sc.config_hash(c) not in ctx.registry])
                    run_batch(ctx, cfgs, "exit-sizing", alt)
                    pool2 = make_pool(adv_pool_cfgs(ctx, new_ex), ctx.cache_dir)
                    ev2 = evaluate(pool2, test_years)
                    new_pick = pool2.cfgs[ev2["pick_idx"]]
                    inner_hist.append({"pick": sc.config_hash(new_pick), "pick_cfg": new_pick})
                    istop, ireason = sr.converged(inner_hist, a.max_rounds)
                    if time_left_s(ctx) is not None and time_left_s(ctx) < 120 and not istop:
                        istop, ireason = True, "out of time (deadline within 2 minutes)"
                    info2 = pick_row(pool2, ev2["pick_idx"], dev_years_of(pool2))
                    w2 = ev2["wf"]
                    rounds_rows.append({"phase": "exit-sizing", "round": f"{alt}.{irnd}", "pool_size": len(ev2["idx"]), "new_configs": n_new2,
                                        "pick_label": sc.label(new_pick),
                                        "pick_hash": sc.config_hash(new_pick), "b_pct": pct(new_pick["b"]), "W": new_pick["W"],
                                        "tier_pct": pct(new_pick["tier"]), "part_cap_pct": pct(new_pick["part_cap"]), "verdict": ev2["dep"]["label"],
                                        "n_pass_gates": ev2["dep"]["n_pass"], "exp_bps": info2["exp_bps"], "se_bps": info2["se_bps"],
                                        "mean_gross": info2["mean_gross"], "profit_factor": info2["profit_factor"], "p90_hold": info2["p90_hold"],
                                        "dev_sharpe": info2["dev_sharpe"], "dev_net_pnl": info2["dev_net_pnl"], "max_dd_usd": info2["max_dd_usd"],
                                        "max_dd_days": info2["max_dd_days"], "oos_exp_bps": w2["exp_bps"], "oos_sharpe": w2["sharpe"],
                                        "oos_net_pnl": w2["net_pnl"], "oos_max_dd_usd": w2["max_dd_usd"], "oos_mean_gross": w2["mean_gross"],
                                        "test_years": ",".join(map(str, test_years)), "dropped": drop2, "stopped": istop,
                                        "reason": f"alternation {alt}, exit {new_ex}, sizing round {irnd}: {ireason}"})
                    pd.DataFrame(rounds_rows).to_csv(ctx.out / "rounds.csv", index=False)
                    fold_frames.append(fold_rows_of(w2, "exit-sizing", f"{alt}.{irnd}", "cumulative pool (this exit setting)"))
                    ctx.log(f"  exit-sizing {alt}.{irnd}: pick {sc.label(new_pick)} exp {info2['exp_bps']:+.2f} bp mean gross ${info2['mean_gross']:,.0f} -> {ireason}")
                    if istop:
                        break
                    tp = new_pick
                size_changed = sc.size_key(new_pick) != sc.size_key(final_pick)
                final_pick, final_ex, final_pool, final_ev = new_pick, new_ex, pool2, ev2
            alt_log.append({"alternation": alt, "exit": list(new_ex), "exit_changed": bool(exit_changed), "size_changed": bool(size_changed),
                            "inner_sizing": (ireason if exit_changed else "n/a"),
                            "state_after": [list(final_ex), sc.label(final_pick)]})
            if not exit_changed and not size_changed:
                alt_converged = True
                ctx.log("alternation converged: neither the exit setting nor the sizing changed")
                break
            if any(h["state_after"] == alt_log[-1]["state_after"] for h in alt_log[:-1]):
                ctx.log(f"alternation CYCLE: state after alternation {alt} was already seen -- not a fixed point")
        else:
            ctx.log(f"alternation stopped at the maximum of {a.max_alt} WITHOUT reaching a fixed point")
        alt_state = {"converged": alt_converged, "max_alt": a.max_alt, "n_alternations": len(alt_log), "log": alt_log,
                     "text": ("fixed point reached after %d alternation(s): neither the exit setting nor the sizing changed in the last one" % len(alt_log)
                              if alt_converged else
                              f"NOT converged: stopped at the maximum of {a.max_alt} alternations; the exit/sizing state had not reached a fixed point")}

    # ---- capacity curve: expectancy, exposure and net P&L against b at the pick's other settings
    ex = dict(e1=final_ex[0], e2=final_ex[1], e3=final_ex[2], k_stop=final_ex[3])
    b_vals = sorted(set(ROUND1["b"]) | {pct(final_pick["b"])})
    cap_cfgs = [adv_cfg(ctx, b, final_pick["W"], pct(final_pick["tier"]), pct(final_pick["part_cap"]), ex) for b in b_vals]
    cap_cfgs, _ = fit_batch(ctx, cap_cfgs, "capacity curve", lambda c: abs(math.log(c["b"] / final_pick["b"])))
    run_batch(ctx, cap_cfgs, "capacity", 0)

    # ---- outputs
    table = results_all(ctx)
    table.to_csv(ctx.out / "results_all.csv", index=False)
    gate_failure_table(table).to_csv(ctx.out / "gate_failures.csv", index=False)
    pd.DataFrame(rounds_rows).to_csv(ctx.out / "rounds.csv", index=False)
    folds_df = pd.concat([f for f in fold_frames if len(f)], ignore_index=True) if fold_frames else pd.DataFrame()
    folds_df.to_csv(ctx.out / "fold_picks.csv", index=False)
    pd.DataFrame(exit_rows).to_csv(ctx.out / "exit_grid.csv", index=False)
    capcols = ["b_pct", "exp_bps", "se_bps", "mean_gross", "dev_net_pnl", "dev_sharpe", "profit_factor", "p90_hold", "deployable", "max_dd_usd",
               "cost_bps", "fill_rate", "max_participation"]
    cap = table[(table["kind"] == "adv") & (table["W"] == final_pick["W"]) & np.isclose(table["tier_pct"], pct(final_pick["tier"]))
                & np.isclose(table["part_cap_pct"], pct(final_pick["part_cap"])) & (table["e1"] == ex["e1"]) & (table["e2"] == ex["e2"])
                & (table["e3"] == ex["e3"]) & np.isclose(table["k_stop"], ex["k_stop"])].sort_values("b_pct")[capcols].copy()
    cap["is_pick"] = np.isclose(cap["b_pct"], pct(final_pick["b"]))
    cap.to_csv(ctx.out / "capacity_curve.csv", index=False)

    # ---- the END: Sharpe and drawdown of the pick, its walk-forward OOS, the fixed-dollar references; deflated Sharpe over every trial
    judge = judge_table(ctx, final_pick, final_pool, final_ev, ref_pool, ref_ev, test_years, exit_searched=not exit_note)
    judge.to_csv(ctx.out / "final_judgement.csv", index=False)
    from src.lib import overfit
    yrs = dev_years_of(final_pool)
    x = final_pool.daily[final_ev["pick_idx"]]["pnl"].to_numpy(float)
    trial = [r_ for r_ in table["dev_sharpe"].to_numpy(float)]
    # the trials differ in size and so in cost: their variance counts only up to that of a skill-less Sharpe (as in walkforward.dsr_block)
    dsr, dsr_uncapped = (overfit.deflated_sharpe_ratio(sr.sharpe(x), len(x), float(stats.skew(x)), float(stats.kurtosis(x, fisher=False)), trial,
                                                       periods_per_year=252, cap_trial_variance=cap_) for cap_ in (True, False))
    pk_info = pick_row(final_pool, final_ev["pick_idx"], yrs)
    dep = final_ev["dep"]
    ref_rows = judge[judge["what"].str.startswith("reference")].to_dict("records")
    # edge check on the pool the pick was SELECTED from (before the capacity-curve configs b = 0.25/0.5/1 were added to the registry)
    rng = {"b": sorted({pct(c["b"]) for c in final_pool.cfgs}), "tier": sorted({pct(c["tier"]) for c in final_pool.cfgs}),
           "part_cap": sorted({pct(c["part_cap"]) for c in final_pool.cfgs}), "W": sorted({c["W"] for c in final_pool.cfgs})}
    edge = []
    for nm, v in (("b", pct(final_pick["b"])), ("tier", pct(final_pick["tier"])), ("part_cap", pct(final_pick["part_cap"]))):
        if v >= max(rng[nm]) - 1e-12 or v <= min(rng[nm]) + 1e-12:
            edge.append(f"{nm} = {v:g}% ({'max' if v >= max(rng[nm]) - 1e-12 else 'min'} of the {len(rng[nm])} values in its selection pool)")
    if final_pick["W"] in (sr.W_ORDER[0], sr.W_ORDER[-1]):
        edge.append(f"W = {final_pick['W']}")
    state.update(final_pick=final_pick, final_exit=list(final_ex), alternation=alt_state, selection_pool_ranges=rng, edge_params=edge,
                 selection_pool_size=len(final_pool), verdict=dep["label"], deployable=bool(dep["deployable"]),
                 pick_old_se=sc.label(final_pool.cfgs[dep["pool_pick_old_se"]]), engine=sc.engine(),
                 worst_gate=dep["worst_gate"], gate_fail_counts=dep["fails"], n_trials=int(dsr.n_trials), dsr=float(dsr.dsr), dsr_uncapped=float(dsr_uncapped.dsr),
                 sr0_annual=float(dsr.sr0 * math.sqrt(252)), pick_dev=pk_info, exit_note=exit_note, dropped=ctx.dropped, references=ref_rows,
                 oos={"sharpe": final_ev["wf"]["sharpe"], "net_pnl": final_ev["wf"]["net_pnl"], "exp_bps": final_ev["wf"]["exp_bps"],
                      "mean_gross": final_ev["wf"]["mean_gross"], "max_dd_usd": final_ev["wf"]["max_dd_usd"],
                      "max_dd_days": final_ev["wf"]["max_dd_days"]},
                 finished=datetime.now().isoformat(timespec="seconds"), sec_per_config=sec_per_config(ctx),
                 seconds_total=float(np.sum(ctx.seconds)) if ctx.seconds else 0.0)
    (ctx.out / "search_state.json").write_text(json.dumps(state, indent=1, default=str), encoding="utf-8")
    write_report(ctx, state, pd.DataFrame(rounds_rows), folds_df, pd.DataFrame(exit_rows), cap, table, judge, final_ev)
    ctx.log(f"DONE. Final pick {sc.label(final_pick)}: {dep['label']}; n_trials {dsr.n_trials}; DSR {dsr.dsr:.3f}")
    return state


def judge_table(ctx, final_pick, pool, ev, ref_pool, ref_ev, test_years, exit_searched=False):
    """The END comparison (Sharpe and max drawdown next to the scorecard): the pick on all dev years (in sample for it) and walk-forward
    by year, and each fixed-dollar reference on all dev years and on the test years only.  exit_searched: the exit setting of the pool was
    chosen on all dev years, so the walk-forward row has seen its test years through that choice and says so."""
    rows = []

    def entry(what, lots, daily, hz):
        c = ss.scorecard_for(lots, daily, hz)
        rows.append({"what": what, "sharpe": c["sharpe_net"], "net_pnl": c["daily_net_pnl_usd"], "max_dd_usd": c["max_dd_usd"],
                     "max_dd_days": c["max_dd_duration_days"], "longest_underwater_days": c["longest_underwater_days"],
                     "mean_gross": c["mean_gross_exposure_usd"], "exp_bps": c["expectancy_bps"], "se_bps": c["expectancy_bps_se_nw"],
                     "n_lots": c["n_trades"], "profit_factor": c["profit_factor"], "win_rate": c["win_rate"], "payoff": c["payoff_ratio"],
                     "p90_hold_sessions": c["hold_p90_sessions"], "median_hold_sessions": c["hold_median_sessions"],
                     "cost_share_ratio": c["cost_share_of_gross_edge"], "skew": c["skew_lot_pnl"], "deployable": bool(c["deployable"]),
                     "failed_gates": c["failed_gates"]})

    yrs = dev_years_of(pool)
    i = ev["pick_idx"]
    l_, d_ = pool.slice(i, yrs)
    entry("pick, all dev years (in sample for the pick)", l_, d_, pool.horizon[i])
    ty = [y for y in yrs if y in test_years]
    l_, d_ = pool.slice(i, ty)
    entry(f"pick, test years {ty[0]}-{ty[-1]} only (in sample for the pick)" if ty else "pick, test years", l_, d_, pool.horizon[i])
    wf = ev["wf"]
    if wf["card"] is not None:
        entry("pick procedure, walk-forward: size picked on earlier years, but exit setting picked on ALL dev years (partly in sample)" if exit_searched
              else "pick procedure, walk-forward OUT OF SAMPLE (each year picked on earlier years)", wf["oos_lots"], wf["oos_daily"], pool.horizon[i])
    if ref_ev is not None:
        ryrs = dev_years_of(ref_pool)
        for k in range(len(ref_pool)):
            l_, d_ = ref_pool.slice(k, ryrs)
            entry("reference " + sc.label(ref_pool.cfgs[k]) + ", all dev years", l_, d_, ref_pool.horizon[k])
            l_, d_ = ref_pool.slice(k, ty)
            entry("reference " + sc.label(ref_pool.cfgs[k]) + f", test years {ty[0]}-{ty[-1]}" if ty else "reference test years", l_, d_, ref_pool.horizon[k])
        rw = ref_ev["wf"]
        if rw["card"] is not None:
            entry("reference procedure (3 fixed sizes), walk-forward OUT OF SAMPLE", rw["oos_lots"], rw["oos_daily"], ref_pool.horizon[0])
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------
# Report
# ------------------------------------------------------------------------------------------------
def adv_check_text():
    rows = [sc.adv_vs_hour_volume(s) for s in STOCKS]
    df = pd.DataFrame(rows)
    return df, ("ADV_5 is built as (Nasdaq-bar daily $ volume / point-in-time venue share), the same share data.hour_usd_volume_5d divides its hourly bars by. "
                "Against 6.5 x the average-hour volume (data.hour_volume_frame) the median ratio per stock is "
                + ", ".join(f"{r['stock']} {r['median']:.3f}" for r in rows) + " (pooled median "
                + f"{float(np.median([r['median'] for r in rows])):.3f}).  It is not exactly 1 because the hourly numbers double the 09:30-10:00 half hour to an hourly rate "
                "and a 7-hour mean x 6.5 is not the day's sum.")


def write_report(ctx, state, rounds, folds, exits, cap, table, judge, final_ev):
    fp = state["final_pick"]
    adv_df, adv_txt = adv_check_text()
    pk = state["pick_dev"]
    L = []
    L.append("# D59 sizing search under the D60 scorecard -- plain-English report\n")
    L.append(f"_Written {state['finished']}.  Everything below uses the development period {ctx.period[0]} .. {ctx.period[1]} only; "
             "the 2025-26 run (if present, last section) is a description, not a test._\n")
    L.append("## Verdict\n")
    L.append(f"**{state['verdict']}.**  Final setting: **{sc.label(fp)}**.")
    if not state["deployable"]:
        L.append("No setting passed all four gates (expectancy after costs > 0, profit factor >= 1.2, cost share <= 50%, p90 hold <= 3 x the intended horizon).  "
                 f"Number of configurations failing each gate (of {int(len(table))}): { {g: int((~table['gate_' + g].astype(bool)).sum()) for g in sr.GATE_NAMES} }.  The pick is the best of a set that fails the "
                 "gates: read it as the least-bad setting, not as a recommendation to trade it.")
    al = state.get("alternation", {})
    L.append("")
    L.append(f"**Exit/sizing alternation: {al.get('text', 'not recorded')}.**  " + ("" if al.get("converged") else
             "The word 'converged' is therefore NOT claimed for the final setting; it is the last state reached, selected by the D60 rule at that point.  ")
             + "Steps: " + "; ".join(f"alt {h['alternation']}: exit {tuple(h['exit'])}, "
                                     f"{'exit changed' if h['exit_changed'] else 'exit kept'}, {'sizing changed' if h['size_changed'] else 'sizing kept'}, inner sizing search: {h.get('inner_sizing', 'n/a')} -> {h['state_after'][1]}"
                                     for h in al.get("log", [])) + ".\n")
    jr = judge[judge["what"].str.startswith("pick")] if len(judge) and "cost_share_ratio" in judge.columns else judge.iloc[0:0]
    if len(jr):
        L.append("**Cost share is a RATIO, not a percent.**  It is trade costs divided by pre-cost (gross) P&L; the gate is `<= 0.5` (costs at most 50% of the gross edge).  "
                 + "; ".join(f"{r['what']}: " + (f"{r['cost_share_ratio']:.1f}x" if np.isfinite(r["cost_share_ratio"]) else "no gross edge (pre-cost P&L <= 0)") for _, r in jr.iterrows())
                 + ".  A value such as 24.3 means costs are 24.3 TIMES the pre-cost P&L (not 24%, and not 0.243): there is a sliver of gross edge and costs are many times larger.  The gate failure stands.\n")
    L.append("## What was searched\n")
    L.append("Instead of a fixed $100k per unit of signal, each stock's position is `signal x b x ADV_W`, where ADV_W is the stock's own "
             "moving-average consolidated dollar volume as of the prior close, and its hold cap is `tier x ADV_W`.  Per-minute trading is "
             "capped at `part_cap` of that clock hour's dollar volume.  There is no fixed-dollar gross cap (the per-stock caps and the "
             "long/short balance rule do that job).  Each configuration is ONE run of the minute-bar engine over the whole development "
             "period; years are then sliced from that run (daily P&L by day, round trips by the year in which they CLOSE).\n")
    L.append("**How settings are compared (D60 comparison rule, not Sharpe):** (i) keep settings that pass all four gates on the selection years; "
             "(ii) rank by after-cost expectancy in bps of traded notional (sum of round-trip P&L / sum of entry notional), with the standard error "
             "of that ratio (round trips grouped by exit day, Newey-West weights over 20 sessions); (iii) among settings within one SE of the "
             "best, take the one with the largest mean gross exposure (capacity); ties: higher profit factor, then shorter p90 hold.  If nothing passes "
             "the gates the same (ii)-(iii) is applied to all settings and the pick is labelled NOT DEPLOYABLE.  Sharpe and max drawdown are computed "
             "for everything and used at the END (last sections) to judge the final pick next to the scorecard.\n")
    L.append("**Amended in December 2026:** the rule used to take the standard error of the plain mean of the daily bps, which for this strategy is "
             "1.6 to 2.5 times too small (measured on simulated prices; src/mft/scorecard.py).  The pick of the old error is given next to the pick below.\n")
    L.append(f"* Variant `{ctx.a.variant}`, theta {ctx.a.theta:g}.  Workers used: {state['workers']} ({state['worker_note']}).")
    L.append(f"* Scorecard code: {state['scorecard_source']} (drawdown durations are in calendar days there; flag at 365 days).  Intended horizon for gate 4 = the longest planned exit among the sources in the config "
             f"(median planned hold per source from the C3 events table, planned_exit minus entry_session, in sessions: {state['planned_horizons']}) = "
             f"{max(state['planned_horizons'].values()):g} sessions; with the E3 time stop on it is 3.")
    L.append(f"* Configurations run (all counted as trials in the deflated Sharpe): **{state['n_trials']}**; measured {state['sec_per_config']:.0f} s per configuration.")
    L.append(f"* Test years of the walk-forward: **{', '.join(map(str, state['test_years']))}** -- a year qualifies with at least {state['min_test_days']} valid sessions "
             f"and at least {state['min_train_days']} valid sessions before it.  Day mask: {state['mask_note']}.\n")
    L.append("## ADV convention check\n")
    L.append(adv_txt + "\n")
    L.append(md_table(adv_df))
    L.append("## Rounds\n")
    cols = [c for c in ["phase", "round", "pool_size", "new_configs", "b_pct", "W", "tier_pct", "part_cap_pct", "verdict", "exp_bps", "se_bps", "mean_gross",
                        "profit_factor", "p90_hold", "dev_sharpe", "max_dd_usd", "oos_exp_bps", "oos_sharpe", "oos_exp_bps_round1_pool", "reason"] if c in rounds.columns]
    L.append(md_table(rounds[cols]))
    L.append("`oos_*` is the walk-forward procedure run on every configuration tried so far; `oos_*_round1_pool` uses only the pre-registered "
             "round-1 grid, so it is the number that the later, pick-guided rounds could not have influenced.  In the exit-sizing rows the exit "
             "setting was picked on ALL development years, so there `oos_*` is out of sample for the size only and looks somewhat too good.\n")
    L.append("## The deployment pick\n")
    L.append(f"**{sc.label(fp)}** -- {state['verdict']}.  On all development years: after-cost expectancy {pk['exp_bps']:+.2f} bp of traded notional "
             f"(SE {pk['se_bps']:.2f}), profit factor {pk['profit_factor']:.2f}, p90 hold {pk['p90_hold']:.1f} sessions, mean gross exposure ${pk['mean_gross']:,.0f}, "
             f"net P&L ${pk['dev_net_pnl']:,.0f}.  Sharpe {pk['dev_sharpe']:.2f}, max drawdown ${pk['max_dd_usd']:,.0f} lasting {pk['max_dd_days']:.0f} calendar days "
             f"(longest under water {pk['longest_underwater_days']:.0f} days).  Deflated Sharpe (n_trials = {state['n_trials']}): DSR {state['dsr']:.3f}, "
             f"benchmark Sharpe SR0 = {state['sr0_annual']:.2f} per year (DSR without the cap on the trial variance: {state['dsr_uncapped']:.3f}).\n")
    L.append(f"With the standard error the rule used until December 2026 ({pk['se_bps_old']:.2f} bp) the pick from the same configurations is "
             + ("the same setting.\n" if state["pick_old_se"] == sc.label(fp) else f"**{state['pick_old_se']}**.\n"))
    edge = state.get("edge_params", [])
    rg = state.get("selection_pool_ranges", {})
    L.append("Pick sits at the edge of the searched range for: " + ("; ".join(edge) if edge else "none (interior optimum)") + ".  "
             f"(Measured on the {state.get('selection_pool_size', '?')} configurations of the final exit setting that the pick was selected from; "
             f"b values in that pool, % of ADV: {', '.join(f'{v:g}' for v in rg.get('b', []))}.)  "
             "An edge pick means the true optimum may lie outside the grid.\n")
    L.append("## Gate failures\n")
    gf = gate_failure_table(table)
    L.append("Share of configurations failing each gate on the selection years (all dev years), by region of the grid (full table: gate_failures.csv):\n")
    L.append(md_table(gf[gf["group"].isin(["all", "kind", "b (% of ADV)", "W"])] if len(gf) else gf))
    L.append("## Walk-forward detail (out of sample" + ("" if state["exit_note"] else " for the size only: the exit setting was picked on all development years") + ")\n")
    last = folds[folds["procedure"].astype(str).str.startswith("cumulative")] if len(folds) else folds
    if len(last):
        lr = last[(last["phase"] == last["phase"].iloc[-1]) & (last["round"] == last["round"].iloc[-1])]
        cols = [c for c in ["test_year", "pick_label", "label", "train_exp_bps", "train_se_bps", "n_pass_gates", "n_candidates", "train_mean_gross",
                            "test_exp_bps", "test_net_pnl", "test_sharpe", "test_mean_gross"] if c in lr.columns]
        L.append(md_table(lr[cols]))
    L.append("## The END: Sharpe and drawdown next to the scorecard (D60 amendment)\n")
    L.append("In-sample rows are the pick judged on years it was selected on; the walk-forward rows pick the size of each year only on earlier years.  "
             + ("" if state["exit_note"] else "The pick's exit setting was chosen on ALL development years, so its walk-forward row is not fully out of sample and looks somewhat too good.  ")
             + "The fixed-dollar references use today's caps ($800k gross cap).\n")
    L.append(md_table(judge))
    L.append("## Capacity curve (b varied, the pick's other settings)\n")
    L.append(md_table(cap))
    L.append("## Exit tools (D58)\n")
    if state["exit_note"]:
        L.append(state["exit_note"] + "\n")
    else:
        L.append("Exit grid: the D60 rule (within one SE of the best expectancy, largest mean gross exposure, then profit factor, then shorter p90 hold); only when two settings tie on all of those does the one with fewer exit tools win (D60: 'preferring fewer tools on ties').\n")
        L.append(md_table(exits))
        L.append(f"Final exit setting (E1, E2, E3, k_stop): {tuple(state['final_exit'])}.\n")
        L.append("E2 was run with k_stop 3 only.  With k_stop 1.5 or 2 the ordinary stop always closes the position before E2's first tier, so this grid says "
                 "nothing about E2 there.\n")
        L.append("Note for the E1 implementation: ScaledEvents multiplies event strengths by b x ADV / base_usd_ref inside `prepared.groups`; E1 must read "
                 "`raw_groups` for the unscaled strengths.\n")
    L.append("## Time budget\n")
    L.append("\n".join(f"* {d}" for d in state["dropped"]) if state["dropped"] else "Nothing was dropped: the full pre-registered grids ran.")
    L.append("\n## Caveats\n")
    L.append("* The year-by-year size picks are honest (they use only earlier years" + ("" if state["exit_note"] else "; the exit setting does not") + "), but the CANDIDATE GRID of rounds 2+ was centred on a full-sample pick, so only "
             "`oos_*_round1_pool` is untouched by that.")
    L.append("* Walk-forward folds where every configuration in the pool lies within one SE of the best (n_candidates equals the pool size in the fold table) cannot separate settings; the rule then returns the largest-capacity setting, i.e. the largest b of the grid.  Those fold picks are not evidence of an optimum.")
    L.append("* All configurations share one run of the engine over the dev period, so a position opened in December carries into January; the year split is a slice, not a restart.  "
             "A round trip belongs to the year it closes in.")
    L.append("* Expectancy is sum of round-trip P&L / sum of entry notional; its SE is the standard error of that ratio (round trips grouped by exit day, Newey-West weights over 20 sessions), expectancy_bps_se_nw in src/mft/scorecard.py.")
    L.append("* Round-trip P&L is price move minus trade costs.  Dividends and short borrow are in the daily P&L, the Sharpe and the drawdown, but not in the expectancy, the profit factor and the win rate (about 1 bp at most).")
    L.append("* ADV is consolidated through a venue share that carries about +-15% error; tier and b are only as precise as that.")
    L.append("* 2025-26 is not used anywhere in the selection.")
    d25 = ctx.out / "describe_2025.json"
    d = json.loads(d25.read_text(encoding="utf-8")) if d25.exists() else None
    if d and d.get("hash") != sc.config_hash({**fp, "period": list(sc.TEST)}):
        L.append("\nThe saved 2025-26 description was made with another setting, engine or data set and is left out: run --describe-2025 again.\n")
    elif d:
        L.append("\n## v2 post-holdout description: 2025-01 .. 2026-09 (run once, NOT a test)\n")
        L.append(f"Setting {d['label']}: net P&L ${d['net_pnl']:,.0f}, net Sharpe {d['sharpe']:.2f}, max drawdown ${d['max_dd_usd']:,.0f} for {d['max_dd_days']:.0f} calendar days, "
                 f"mean gross ${d['mean_gross']:,.0f}, after-cost expectancy {d['exp_bps']:+.2f} bp (SE {d['se_bps']:.2f}), profit factor {d['profit_factor']:.2f}, "
                 f"cost {d['cost_bps']:.1f} bp of traded, cost share {(str(round(d['cost_share_ratio'], 1)) + 'x the pre-cost P&L (a ratio; the gate is <= 0.5)') if d.get('cost_share_ratio') is not None and np.isfinite(d['cost_share_ratio']) else 'none: no gross edge (pre-cost P&L <= 0), the cost-share gate fails'}, fill rate {d['fill_rate']:.4f}, max participation {d['max_part']:.3f}; gates failed: {d['gates']}.  "
                 "This period was already seen at the v1 holdout, so this is a description of how the final setting behaves there, not out-of-sample evidence.")
    (ctx.out / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def describe_2025(ctx):
    sp = ctx.out / "search_state.json"
    if not sp.exists():
        raise SystemExit("run the search first (search_state.json missing)")
    st = json.loads(sp.read_text(encoding="utf-8"))
    if st.get("engine") != sc.engine():
        raise SystemExit("the saved search was made with another engine or other data: run the search again first, then --describe-2025")
    cfg = dict(st["final_pick"])
    cfg["period"] = list(sc.TEST)
    ctx.log(f"describe-2025: {sc.label(cfg)} on {sc.TEST} (v2 post-holdout, description only)")
    r = sc.run_and_cache(cfg, ctx.cache_dir)
    if r["status"] == "error":
        raise SystemExit(r["error"])
    pool = ss.Pool.from_cache([cfg], ctx.cache_dir)
    yrs = dev_years_of(pool)
    lots, daily = pool.slice(0, yrs)
    card = ss.scorecard_for(lots, daily, pool.horizon[0])
    scal = pool.scalars[0]
    out = {"label": sc.label(cfg) + " [v2 post-holdout]", "hash": r["hash"], "period": list(sc.TEST), "net_pnl": card["daily_net_pnl_usd"], "sharpe": card["sharpe_net"],
           "mean_gross": card["mean_gross_exposure_usd"], "cost_bps": float(scal["cost_bps"]), "fill_rate": float(scal["fill_rate"]),
           "max_part": float(scal["max_part"]), "sessions": int(len(daily)), "max_dd_usd": card["max_dd_usd"], "max_dd_days": card["max_dd_duration_days"],
           "exp_bps": card["expectancy_bps"], "se_bps": card["expectancy_bps_se_nw"], "profit_factor": card["profit_factor"], "n_lots": card["n_trades"],
           "cost_share_ratio": card["cost_share_of_gross_edge"],
           "gates": card["failed_gates"] or "none (all four gates pass)", "scorecard": {k: v for k, v in card.items() if not isinstance(v, (dict, list))}}
    (ctx.out / "describe_2025.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    daily.to_csv(ctx.out / "describe_2025_daily.csv", index=False)
    lots.to_csv(ctx.out / "describe_2025_lots.csv", index=False)
    ctx.log(f"describe-2025: net ${out['net_pnl']:,.0f}, Sharpe {out['sharpe']:.2f}, mean gross ${out['mean_gross']:,.0f}, exp {out['exp_bps']:+.2f} bp")
    try:   # rebuild the report with the new section (all configs are cached, nothing is re-run)
        rounds = pd.read_csv(ctx.out / "rounds.csv")
        folds = pd.read_csv(ctx.out / "fold_picks.csv")
        exits = pd.read_csv(ctx.out / "exit_grid.csv") if (ctx.out / "exit_grid.csv").stat().st_size > 5 else pd.DataFrame()
        cap = pd.read_csv(ctx.out / "capacity_curve.csv")
        table = pd.read_csv(ctx.out / "results_all.csv")
        judge = pd.read_csv(ctx.out / "final_judgement.csv")
        for p in ctx.cache_dir.glob("*.parquet"):
            if p.name.endswith(".lots.parquet"):
                continue
            c = json.loads(pd.read_parquet(p, columns=["cfg_json"])["cfg_json"].iloc[0])
            if tuple(c["period"]) == tuple(ctx.period):
                ctx.registry[sc.config_hash(c)] = {"cfg": c, "phase": "", "round": 0}
        write_report(ctx, st, rounds, folds, exits, cap, table, judge, None)
    except Exception as e:  # the d25 json is written; the report can be rebuilt by re-running the search (all cached)
        ctx.log(f"could not rebuild REPORT.md ({type(e).__name__}: {e}); re-run the search (cached) to rebuild it")


# ------------------------------------------------------------------------------------------------
# Plan and timing
# ------------------------------------------------------------------------------------------------
def plan(ctx):
    a = ctx.a
    ax = json.loads(a.grid_json) if a.grid_json else ROUND1
    fx = json.loads(a.fixed_json) if a.fixed_json else ROUND1["fixed"]
    n_adv = len(ax["b"]) * len(ax["W"]) * len(ax["tier"]) * len(ax["part_cap"])
    n = n_adv + len(fx)
    s = sec_per_config(ctx)
    cap = ctx.workers
    ctx.log(f"round 1 = {n_adv} %ADV configs + {len(fx)} fixed-dollar references = {n} configs")
    ctx.log(f"workers {cap} ({ctx.worker_note})")
    cpu_w = max(1, (os.cpu_count() or 4) - 2)
    ctx.log(f"at {s:.0f} s/config: {n * s / cap / 60:.0f} min with {cap} worker(s); {n * s / cpu_w / 60:.0f} min with {cpu_w} workers (cores - 2, if memory allowed)")
    cached = sum(sc.is_cached(c, ctx.cache_dir) for c in grid_cfgs(ctx, ax)) + sum(sc.is_cached(fixed_cfg(ctx, u), ctx.cache_dir) for u in fx)
    ctx.log(f"already cached: {cached} of {n}")
    # a whole run: round 1 + up to 3 refine rounds (about 30 new configs each) + exit alternation (the exit grid + about 30 refine configs,
    # up to 3 times, only if the engine has the exit options) + 7 capacity points
    extra = 3 * 30 + 3 * (len(EXIT_GRID) + 30) + 7
    for w in sorted({cap, 2, 4, cpu_w}):
        ctx.log(f"whole run ~{n + extra} configs at {s:.0f} s: {(n + extra) * s / w / 3600:.1f} h with {w} worker(s) "
                f"(round 1 alone {n * s / w / 60:.0f} min)")
    if ctx.deadline:
        ctx.log(f"time left to the deadline {ctx.deadline}: {time_left_s(ctx) / 60:.0f} min")


def time_one(ctx):
    cfg = adv_cfg(ctx, 0.25, "20", 5.0, 5.0)
    t0 = time.time()
    base = sc._setup(cfg["period"])
    t1 = time.time()
    prep = sc._prepared(cfg["variant"])
    t2 = time.time()
    res, acct, mkt = sc.run_config_arrays(base, prep, cfg, None)
    t3 = time.time()
    scal = sc.scalars_of(mkt, res, acct, t3 - t2)
    lots = sc.lots_detail(res["fills"], mkt.sess_offs, mkt.sess_dates)
    t4 = time.time()
    x = acct["daily"]["pnl"].to_numpy()
    ref = bt.lot_stats(res["fills"])
    same = len(ref["pnl"]) == len(lots) and np.allclose(ref["pnl"], lots["pnl"].to_numpy()) and np.allclose(ref["notional"], lots["notional"].to_numpy())
    c = ss.scorecard_for(lots, acct["daily"], sc.intended_horizon({"e3": False}))
    exp, se, nl = c["expectancy_bps"], c["expectancy_bps_se_nw"], c["n_trades"]
    ctx.log(f"TIME ONE {sc.label(cfg)}: market build {t1 - t0:.1f}s, events {t2 - t1:.1f}s, run+account {t3 - t2:.1f}s, lots {t4 - t3:.1f}s; "
            f"net ${x.sum():,.0f}, Sharpe {c['sharpe_net']:.2f}, mean gross ${acct['daily']['gross'].mean():,.0f}, fills {scal['n_fills']}, lots {len(lots)} "
            f"(equal to bt.lot_stats: {same}), expectancy {exp:+.2f} bp (SE {se:.2f}), fill rate {scal['fill_rate']:.4f}, "
            f"max participation {scal['max_part']:.3f}, cost {scal['cost_bps']:.1f} bp; peak memory of this process {sc.peak_memory_gb():.2f} GB")
    return t3 - t2


def parse_args(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="D59 sizing search under the D60 scorecard")
    ap.add_argument("--workers", type=int, default=None, help="request (still cut to what memory allows)")
    ap.add_argument("--force-workers", action="store_true", dest="force_workers", help="smoke tests only: ignore the memory check")
    ap.add_argument("--deadline", default="none", help="local ISO time the results must be written by (cuts the grids to fit, each cut is reported), or 'none'")
    ap.add_argument("--frac-budget", type=float, default=0.6, dest="frac_budget", help="share of the time left one batch may use")
    ap.add_argument("--sec-per-config", type=float, default=40.0, dest="sec_per_config")
    ap.add_argument("--start", default=sc.DEV[0])
    ap.add_argument("--end", default=sc.DEV[1])
    ap.add_argument("--variant", default="hedged", choices=["hedged", "unhedged"])
    ap.add_argument("--theta", type=float, default=0.0)
    ap.add_argument("--cache-dir", default=str(sc.CACHE_DIR), dest="cache_dir")
    ap.add_argument("--out-dir", default=str(HERE), dest="out_dir")
    ap.add_argument("--grid-json", default=None, dest="grid_json", help='override round-1 axes, e.g. {"b":[0.1,0.5],"W":["5","20"],"tier":[5],"part_cap":[5]} (percent)')
    ap.add_argument("--fixed-json", default=None, dest="fixed_json")
    ap.add_argument("--max-rounds", type=int, default=4, dest="max_rounds")
    ap.add_argument("--max-alt", type=int, default=3, dest="max_alt")
    ap.add_argument("--min-train-days", type=int, default=600, dest="min_train_days",
                    help="valid sessions needed before a test year (600 makes 2021 the first test year, D59)")
    ap.add_argument("--min-test-days", type=int, default=200, dest="min_test_days")
    ap.add_argument("--mem-wait-min", type=float, default=20.0, dest="mem_wait_min", help="minutes to wait for memory before running a single worker below the budget")
    ap.add_argument("--no-exits", action="store_true", dest="no_exits")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--time-one", action="store_true", dest="time_one")
    ap.add_argument("--describe-2025", action="store_true", dest="describe_2025")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    ctx = Ctx(a)
    sc.prefer_belownormal()
    if a.plan:
        plan(ctx)
    elif a.time_one:
        time_one(ctx)
    elif a.describe_2025:
        describe_2025(ctx)
    else:
        plan(ctx)
        search(ctx)
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    sys.exit(main())
