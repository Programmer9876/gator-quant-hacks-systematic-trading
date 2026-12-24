"""
walkforward.py -- threshold grid, walk-forward selection and the 2025-26 test of the v2 inventory strategy.   (job inventory_backtest)

v2 IS A REDESIGN MADE AFTER REVIEWING v1 (execution at the open, no event-risk control). Its thresholds are chosen ONLY
inside the development sample 2018-05-01 .. 2024-12-31; the 2025-01 .. 2026-09 run is shown next to the v1 holdout
and nothing is tuned on it (the grid is NOT run on 2025-26: only the one chosen configuration and clearly labelled
sensitivity runs of that configuration).

THE GRID (144 configurations, all decided in advance)
  variant   hedged (long MGM+WYNN, short RRR+BYD for positive strength) / unhedged (MGM+WYNN only)
  theta     0, 0.25, 0.5, 1.0      signals with |decayed strength| < theta count as zero
  k_stop    1.5, 2, 3              stop distance in daily sigmas (always on in the grid)
  tier      0.02, 0.05, 0.10       liquidity limit = tier x hour volume x 6.5
  part_cap  0.02, 0.05             max share of this hour's volume per order
  fixed     tau_sessions = inventory.DEFAULTS (A 6, B_live 6, C20 20, weekly 3): none of the three decay sweeps
            (sandbox/mft/sweep/*/REPORT.md) had a result that survives the multiple-testing correction (combined: BH q < 0.10 in 0 of 15,360
            tests, best-of-512 max-T p >= 0.05 in all 30 cells; monthly: q >= 0.996 everywhere; weekly: 0 of 576), so there is no
            sweep-selected tau to use. (These are rank correlations, weak evidence against a signal that fades within about 3 sessions; the
            monthly and weekly sweeps now show a dollar-weighted one as well.)  gross cap $800k, base $100k per z, neutral_tol 5% (off for unhedged).

WALK-FORWARD (expanding folds by year, inside 2018-05..2024)
  for each test year Y = 2019 .. 2024: choose the configuration with the highest NET Sharpe on all sessions before Y,
  run the next year with it (the configuration's own continuous backtest is sliced by year). The out-of-fold (OOF) series is
  the six test years joined. Deflated Sharpe (Bailey & Lopez de Prado 2014) uses the configuration count (144) and
  the spread of the 144 Sharpes. PBO (CSCV, S=16) on the 144 daily P&L columns.

USAGE (project root; long runs go to the background with a log)
  python -m src.mft.walkforward --grid [--workers 4]      # 144 dev backtests -> sandbox/mft/backtest/grid/, then the selection files
  python -m src.mft.walkforward --select                  # only the selection step from the finished grid
  python -m src.mft.walkforward --test [--workers 4]      # chosen config on 2025-26 + sensitivity runs + placebo + parity export
  python -m src.mft.walkforward --parity                  # only the C2 parity export + C++ comparison

SAVED RESULTS
  Every run is saved with everything it depends on: the setting, the dates, and a stamp of the engine's source files and the data
  files (backtest.engine_stamp). A saved run is used again only if all of that is unchanged, so after a new selection, a bug fix or
  new data the same commands compute again. --force computes everything again in any case.
"""
import src  # noqa: F401  (first import in every process: memory guard)

import argparse
import itertools
import json
import math
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.mft import backtest as bt

OUT = bt.OUT_DIR
GRID_DIR, ABL_DIR, PARITY_DIR = OUT / "grid", OUT / "sensitivity", OUT / "parity"
GRID = {
    "variant": ["hedged", "unhedged"],
    "theta": [0.0, 0.25, 0.5, 1.0],
    "k_stop": [1.5, 2.0, 3.0],
    "tier": [0.02, 0.05, 0.10],
    "part_cap": [0.02, 0.05],
}
FIRST_TEST_YEAR, LAST_TEST_YEAR = 2019, 2024
# results/checkpoint_holdout.md (v1, one-time holdout 2025-01..2026-09, combined book). These are the registered numbers: 10%
# volatility target with up to 5x leverage, the cost of the scaling itself not charged. se = standard error of the Sharpe
# (0.82 and 0.80 in the old checkpoint came from a wrong formula).
V1_BOOK = "10% volatility target up to 5x, as registered, scaling costs not charged"
V1_HOLDOUT = {
    "primary ($1M / plain / open)": {"sharpe": -0.64, "se": 0.75, "max_dd": -0.228, "ann_return": -0.102, "trades": 42},
    "realistic ($250k / D54+D53 / close)": {"sharpe": -0.56, "se": 0.74, "max_dd": -0.217, "ann_return": -0.097, "trades": 42},
}
V1_INSAMPLE = {"primary ($1M / plain / open)": 0.29, "realistic ($250k / D54+D53 / close)": 0.42}


def configs() -> list:
    """The 144 configurations in a fixed order, each {'id', 'variant', 'theta', 'k_stop', 'tier', 'part_cap'}."""
    keys = list(GRID)
    out = []
    for i, vals in enumerate(itertools.product(*[GRID[k] for k in keys])):
        c = dict(zip(keys, vals))
        c["id"] = f"c{i:03d}"
        out.append(c)
    return out


def label(c: dict) -> str:
    return f"{c['variant']}|theta={c['theta']:g}|k_stop={c['k_stop']:g}|tier={c['tier']:g}|part_cap={c['part_cap']:g}"


# ------------------------------------------------------------------------------------------------
# Workers: each process builds the minute grid and the events once
# ------------------------------------------------------------------------------------------------
_W = {}


def _setup():
    if "mkt" not in _W:
        _W["mkt"] = {"dev": bt.Market(*bt.DEV), "test": bt.Market(*bt.TEST)}
        _W["prep"] = {v: bt.load_prepared(v) for v in ("hedged", "unhedged")}


def placebo_events(variant: str, seed: int):
    """C3 events with the info_ts of the events shuffled among the events of the SAME source (payload and dates
    unlinked, event counts and cadence kept). Both stocks-legs of an event move together."""
    from src.bot import inventory as inv
    from src.mft import events as mft_events
    ev = mft_events.load_events(variant=variant, sources=list(bt.SOURCES)).copy()
    rng = np.random.default_rng(seed)
    new_ts = {}
    for src_name, g in ev.groupby("source"):
        ids = g.drop_duplicates("event_id")[["event_id", "info_ts"]]
        perm = rng.permutation(len(ids))
        for eid, ts in zip(ids["event_id"], ids["info_ts"].to_numpy()[perm]):
            new_ts[(src_name, eid)] = ts
    ev["info_ts"] = [new_ts[(s, e)] for s, e in zip(ev["source"], ev["event_id"])]
    return inv.prepare_events(ev)


def _stamp() -> str:
    """The version of the engine, of this file's runner and of the data."""
    return bt.engine_stamp(_run_task, placebo_events)


def _key(task: dict, stamp: str) -> dict:
    """Everything a task's numbers depend on (as JSON gives it back)."""
    setting = {k: v for k, v in task.items() if k not in ("name", "folder")}
    return json.loads(json.dumps({**setting, "dates": bt.DEV if task["period"] == "dev" else bt.TEST, "stamp": stamp}))


def _saved(task: dict, stamp: str):
    """The saved summary of a task; None if there is none or if it was made with another setting, engine or data."""
    f = Path(task["folder"]) / f"{task['name']}.json"
    sm = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    return sm if sm.pop("key", None) == _key(task, stamp) else None


def _run_task(job: tuple) -> dict:
    """job = (task, stamp). task: name, period ('dev'/'test'), variant, params (inventory overrides), use_kill, use_stops,
    limit_volume, min_order_usd, placebo_seed, folder. Runs, saves daily arrays + summary under the folder, returns the summary."""
    task, stamp = job
    if stamp != _stamp():
        raise RuntimeError("the engine or its data changed while the study was running: start it again")
    _setup()
    t0 = time.time()
    mkt = _W["mkt"][task["period"]]
    prepared = _W["prep"][task["variant"]] if task.get("placebo_seed") is None else placebo_events(task["variant"], task["placebo_seed"])
    res = bt.run(mkt, prepared, task.get("params"), task["variant"], use_kill=task.get("use_kill", True),
                 use_stops=task.get("use_stops", True), limit_volume=task.get("limit_volume", "hour"),
                 min_order_usd=task.get("min_order_usd", 0.0))
    ac = bt.account(mkt, res)
    sm = bt.summarize(mkt, res, ac)
    sm.update({"name": task["name"], "period": task["period"], "variant": task["variant"], "seconds": time.time() - t0})
    folder = Path(task["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    d = ac["daily"]
    np.savez_compressed(folder / f"{task['name']}.npz", date=d["date"].values.astype("datetime64[D]").astype(np.int64),
                        pnl=d["pnl"].to_numpy(), pnl_before_costs=d["pnl_before_costs"].to_numpy(),
                        gross=d["gross"].to_numpy(), cost=d["cost"].to_numpy())
    (folder / f"{task['name']}.json").write_text(json.dumps({**sm, "key": _key(task, stamp)}), encoding="utf-8")
    return sm


def run_tasks(tasks: list, workers: int, log=print, force=False) -> list:
    """Run tasks in a spawn pool; returns all summaries in task order. A saved result is used again only if it was made with
    the same setting, engine and data (force = never)."""
    stamp = _stamp()
    todo = [t for t in tasks if force or _saved(t, stamp) is None]
    old = sum((Path(t["folder"]) / f"{t['name']}.json").exists() for t in todo)
    log(f"{len(tasks)} tasks, {len(tasks) - len(todo)} already done, {len(todo)} to run on {workers} workers"
        + (f" ({old} replace a result of another setting, engine or data)" if old and not force else ""))
    t0 = time.time()
    if todo:
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers) as pool:
            for i, sm in enumerate(pool.imap_unordered(_run_task, [(t, stamp) for t in todo]), 1):
                log(f"[{i}/{len(todo)}] {sm['name']} sharpe_net {sm['sharpe_net']:.3f} net {sm['net_pnl']:.0f} fills {sm['fills']} "
                    f"({sm['seconds']:.0f}s, elapsed {time.time() - t0:.0f}s)")
    return [_saved(t, stamp) for t in tasks]


def grid_tasks(period="dev") -> list:
    tasks = []
    for c in configs():
        tasks.append({"name": f"{c['id']}_{period}", "period": period, "variant": c["variant"], "folder": str(GRID_DIR),
                      "params": {"theta": c["theta"], "k_stop": c["k_stop"], "tier": c["tier"], "part_cap": c["part_cap"]}})
    return tasks


# ------------------------------------------------------------------------------------------------
# Assemble the grid, walk forward, deflate
# ------------------------------------------------------------------------------------------------
def load_grid(period="dev"):
    """(dates, matrix of daily net P&L [sessions x configs], DataFrame of the per-config summaries). Refuses a grid that is
    incomplete or was made with other settings, another engine or other data."""
    cs, stamp = configs(), _stamp()
    sums = [_saved(t, stamp) for t in grid_tasks(period)]
    if None in sums:
        raise RuntimeError(f"{sums.count(None)} of the {len(sums)} grid results are missing or were made with another setting, engine or "
                           "data: run  python -m src.mft.walkforward --grid")
    cols, rows, dates = [], [], None
    for c, sm in zip(cs, sums):
        z = np.load(GRID_DIR / f"{c['id']}_{period}.npz")
        cols.append(z["pnl"])
        dates = pd.to_datetime(z["date"], unit="D") if dates is None else dates
        rows.append({**{k: c[k] for k in ("id", "variant", "theta", "k_stop", "tier", "part_cap")}, **sm})
    return dates, np.column_stack(cols), pd.DataFrame(rows)


def _sr_cols(M):
    return np.array([bt.sharpe(M[:, j]) for j in range(M.shape[1])])


def walk_forward(dates, M, cs):
    """Expanding folds by year. Returns (folds DataFrame, OOF DataFrame[date, pnl, config_id])."""
    years = np.asarray(dates.year)
    folds, oof = [], []
    for Y in range(FIRST_TEST_YEAR, LAST_TEST_YEAR + 1):
        tr, te = years < Y, years == Y
        sr_tr = _sr_cols(M[tr])
        sr_te = _sr_cols(M[te])
        best = int(np.nanargmax(sr_tr))
        rank = int((sr_te > sr_te[best]).sum()) + 1                 # 1 = best of the 144 in the test year
        folds.append({"test_year": Y, "train_sessions": int(tr.sum()), "test_sessions": int(te.sum()), "chosen": cs[best]["id"],
                      "chosen_label": label(cs[best]), "train_sharpe": sr_tr[best], "test_sharpe": sr_te[best],
                      "test_pnl": float(M[te, best].sum()), "test_rank_of_144": rank,
                      "mean_test_sharpe_all_configs": float(np.nanmean(sr_te)), "median_test_sharpe_all_configs": float(np.nanmedian(sr_te)),
                      "best_test_sharpe_hindsight": float(np.nanmax(sr_te)), "share_configs_test_positive": float(np.nanmean(sr_te > 0))})
        oof.append(pd.DataFrame({"date": dates[te], "pnl": M[te, best], "config_id": cs[best]["id"]}))
    return pd.DataFrame(folds), pd.concat(oof, ignore_index=True)


def dsr_block(x, trial_srs_daily, n_trials):
    """Deflated Sharpe of a daily P&L series x. trial_srs_daily: DAILY (non-annualised) Sharpes of every configuration.
    Their variance stands for luck, so it counts at most as much as the variance of a skill-less Sharpe, 1/(n_obs - 1): the
    rest is real difference between the configurations (costs, hedging, skill). dsr_uncapped = without that limit, as this
    study reported it before December 2026."""
    from src.lib import overfit
    x = np.asarray(x, dtype=float)
    sd = x.std(ddof=1)
    sr = x.mean() / sd
    r, r_uncapped = (overfit.deflated_sharpe_ratio(sr, len(x), float(stats.skew(x)), float(stats.kurtosis(x, fisher=False)), trial_srs_daily,
                                                   cap_trial_variance=cap) for cap in (True, False))
    psr0 = overfit.probabilistic_sharpe_ratio(sr, len(x), float(stats.skew(x)), float(stats.kurtosis(x, fisher=False)), 0.0)
    return {"sharpe_annual": sr * math.sqrt(252), "sharpe_daily": sr, "n_obs": len(x), "skew": float(stats.skew(x)),
            "kurtosis": float(stats.kurtosis(x, fisher=False)), "n_trials": n_trials, "trial_var_daily": r.variance_sr,
            "sr0_daily": r.sr0, "sr0_annual": r.sr0 * math.sqrt(252), "dsr": r.dsr, "dsr_uncapped": r_uncapped.dsr, "psr_vs_zero": psr0}


def select(log=print) -> dict:
    """Walk-forward + deflation on the finished dev grid. Writes the files and returns the selection record."""
    dates, M, gm = load_grid("dev")
    cs = configs()
    n = M.shape[1]
    gm.to_csv(OUT / "grid_metrics.csv", index=False)
    pd.DataFrame(M, index=dates, columns=[c["id"] for c in cs]).rename_axis("date").to_csv(OUT / "grid_daily_pnl.csv", float_format="%.4f")
    sr_full = _sr_cols(M)
    best = int(np.nanargmax(sr_full))
    folds, oof = walk_forward(dates, M, cs)
    folds.to_csv(OUT / "walkforward_folds.csv", index=False)
    oof.to_csv(OUT / "walkforward_oof_daily.csv", index=False, float_format="%.4f")
    # marginals: how the net Sharpe depends on each parameter (all other parameters averaged)
    marg = []
    for k in GRID:
        for v in GRID[k]:
            m = gm[gm[k] == v]
            marg.append({"param": k, "level": v, "n": len(m), "mean_sharpe_net": m["sharpe_net"].mean(), "median_sharpe_net": m["sharpe_net"].median(),
                         "best_sharpe_net": m["sharpe_net"].max(), "mean_sharpe_before_costs": m["sharpe_before_costs"].mean(),
                         "mean_net_pnl": m["net_pnl"].mean(), "mean_trade_costs": m["trade_costs"].mean(),
                         "mean_turnover_x": m["turnover_x_gross_per_year"].mean(), "mean_lot_hit_rate": m["lot_hit_rate"].mean(),
                         "mean_hold_sessions": m["hold_sessions_mean_usd_weighted"].mean(), "mean_bind_gross_cap": m["bind_gross_cap_share"].mean(),
                         "mean_bind_limit": m["bind_limit_share"].mean(), "mean_bind_tiebreak": m["bind_tiebreak_share"].mean(),
                         "mean_bind_part_cap": m["bind_part_cap_share"].mean()})
    pd.DataFrame(marg).to_csv(OUT / "grid_marginals.csv", index=False)
    # the oof series
    o = oof["pnl"].to_numpy()
    oof_sum = {"sharpe_net": bt.sharpe(o), "net_pnl": float(o.sum()), "max_dd_usd": bt.max_drawdown(o), "sessions": len(o),
               "ann_return_on_cap": float(o.mean() * 252 / 800000.0), "by_year": {int(y): bt.sharpe(g["pnl"].to_numpy()) for y, g in oof.groupby(oof["date"].dt.year)}}
    trial_daily = sr_full / math.sqrt(252)
    dsr_best = dsr_block(M[:, best], trial_daily[np.isfinite(trial_daily)], n)
    dsr_oof = dsr_block(o, trial_daily[np.isfinite(trial_daily)], n)
    pbo_v = None
    try:
        from src.lib import overfit
        pbo_v = float(overfit.pbo(np.nan_to_num(M), S=16).pbo)
    except Exception as e:                                   # PBO is a side check: never block the selection on it
        log(f"PBO not computed: {e}")
    spearman_in_out = []
    years = np.asarray(dates.year)
    for Y in range(FIRST_TEST_YEAR, LAST_TEST_YEAR + 1):
        a, b = _sr_cols(M[years < Y]), _sr_cols(M[years == Y])
        ok = np.isfinite(a) & np.isfinite(b)
        spearman_in_out.append(float(stats.spearmanr(a[ok], b[ok])[0]))
    rec = {"chosen_index": best, "chosen": cs[best], "chosen_label": label(cs[best]), "dev_sessions": len(dates),
           "chosen_dev_summary": gm.iloc[best].to_dict(), "n_configs": n, "taus": "inventory.DEFAULTS (no sweep survived FDR)",
           "dsr_chosen_full_dev": dsr_best, "oof": oof_sum, "dsr_oof": dsr_oof, "pbo_cscv_S16": pbo_v,
           "median_sharpe_all_configs": float(np.nanmedian(sr_full)), "share_configs_sharpe_positive": float(np.nanmean(sr_full > 0)),
           "max_sharpe_all_configs": float(np.nanmax(sr_full)), "min_sharpe_all_configs": float(np.nanmin(sr_full)),
           "spearman_train_vs_next_year_by_fold": spearman_in_out, "stamp": _stamp()}
    (OUT / "selection.json").write_text(json.dumps(rec, indent=1, default=float), encoding="utf-8")
    log(f"chosen on all dev: {label(cs[best])}  net Sharpe {sr_full[best]:.3f}")
    log(folds[["test_year", "chosen", "train_sharpe", "test_sharpe", "test_pnl", "test_rank_of_144"]].to_string(index=False))
    log(f"OOF (2019-2024): Sharpe {oof_sum['sharpe_net']:.3f} net P&L {oof_sum['net_pnl']:.0f} maxDD {oof_sum['max_dd_usd']:.0f}")
    log(f"DSR chosen {dsr_best['dsr']:.3f} (N={n}, SR0 annual {dsr_best['sr0_annual']:.2f}); DSR OOF {dsr_oof['dsr']:.3f}; PBO {pbo_v}")
    return rec


# ------------------------------------------------------------------------------------------------
# 2025-26 test of the chosen configuration + sensitivity runs
# ------------------------------------------------------------------------------------------------
def chosen_params(rec):
    c = rec["chosen"]
    return c["variant"], {"theta": c["theta"], "k_stop": c["k_stop"], "tier": c["tier"], "part_cap": c["part_cap"]}


def sensitivity_tasks(rec, n_placebo=20) -> list:
    """The chosen configuration with ONE thing changed at a time, on both periods. These are descriptions of the chosen
    design, never used to choose another configuration."""
    variant, params = chosen_params(rec)
    base = {"variant": variant, "params": params, "folder": str(ABL_DIR)}
    variants = [("base", {}), ("no_stops", {"use_stops": False}), ("no_kill", {"use_kill": False}),
                ("no_stops_no_kill", {"use_stops": False, "use_kill": False}),
                ("limit_volume_avg", {"limit_volume": "avg"}),
                ("min_order_5k", {"min_order_usd": 5000.0}), ("min_order_10k", {"min_order_usd": 10000.0}),
                ("min_order_25k", {"min_order_usd": 25000.0})]
    tasks = []
    for period in ("dev", "test"):
        for name, kw in variants:
            tasks.append({**base, "name": f"{name}_{period}", "period": period, **kw})
        for seed in range(n_placebo):
            tasks.append({**base, "name": f"placebo{seed:02d}_{period}", "period": period, "placebo_seed": 1000 + seed})
    return tasks


def capacity_tasks(rec, scales=(5, 25, 100)) -> list:
    """The chosen configuration with the book scaled up (base_usd and gross cap x s): where do the liquidity limits, the
    participation cap and the gross cap start to bind, and how fast do costs grow? Descriptive, not used for selection.
    The holding limit uses the average hour: with the clock hour's volume it falls at midday, and a large book would be sold
    and bought back every day for no other reason."""
    variant, params = chosen_params(rec)
    tasks = []
    for period in ("dev", "test"):
        for sc in scales:
            tasks.append({"name": f"capacity_x{sc}_{period}", "period": period, "variant": variant, "folder": str(ABL_DIR),
                          "limit_volume": "avg", "params": {**params, "base_usd": 100000.0 * sc, "gross_cap_usd": 800000.0 * sc}})
    return tasks


def run_capacity(workers=4, log=print, force=False) -> pd.DataFrame:
    rec = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    sums = run_tasks(capacity_tasks(rec), workers, log, force)
    keep = ["name", "sharpe_net", "sharpe_before_costs", "net_pnl", "pnl_before_costs", "trade_costs", "cost_bps_of_traded", "avg_gross", "peak_gross",
            "bind_limit_share", "bind_gross_cap_share", "bind_tiebreak_share", "bind_part_cap_share", "bind_neutral_share", "held_one_sided_p95",
            "use_mean_MGM", "use_p95_MGM", "use_mean_WYNN", "use_p95_WYNN", "use_mean_RRR", "use_p95_RRR", "use_mean_BYD", "use_p95_BYD"]
    df = pd.DataFrame(sums)[keep]
    df.assign(config=rec["chosen_label"], stamp=_stamp()).to_csv(OUT / "capacity_summary.csv", index=False)
    return df


def run_hedged_diagnostics(workers=4, log=print, force=False) -> pd.DataFrame:
    """Why does the hedged book lose so much more than the unhedged one? Takes the best HEDGED configuration of the dev grid
    and switches off, one at a time, the stops and the long/short balance rule (DEV only; a diagnosis, never a selection)."""
    gm = load_grid("dev")[2]
    h = gm[gm["variant"] == "hedged"].sort_values("sharpe_net", ascending=False).iloc[0]
    params = {"theta": float(h["theta"]), "k_stop": float(h["k_stop"]), "tier": float(h["tier"]), "part_cap": float(h["part_cap"])}
    base = {"variant": "hedged", "period": "dev", "folder": str(ABL_DIR)}
    tasks = [{**base, "name": "hedged_best_dev", "params": params},
             {**base, "name": "hedged_best_no_stops_dev", "params": params, "use_stops": False},
             {**base, "name": "hedged_best_no_neutral_dev", "params": {**params, "neutral_tol": 1.0}},
             {**base, "name": "hedged_best_no_stops_no_neutral_dev", "params": {**params, "neutral_tol": 1.0}, "use_stops": False}]
    sums = run_tasks(tasks, workers, log, force)
    keep = ["name", "sharpe_net", "sharpe_before_costs", "net_pnl", "pnl_before_costs", "trade_costs", "fills", "turnover_x_gross_per_year",
            "avg_gross", "cost_bps_of_traded", "bind_neutral_share", "bind_gross_cap_share", "bind_tiebreak_share", "stops_on_mean"]
    df = pd.DataFrame(sums)[keep]
    df.insert(1, "base_config", label({**params, "variant": "hedged"}))
    df.assign(stamp=_stamp()).to_csv(OUT / "hedged_diagnostics.csv", index=False)
    return df


def crosscheck_bot_replay(start="2024-01-02", end="2024-12-31", log=print) -> pd.DataFrame:
    """Independent check: src/bot/strategy.replay_inventory (the bot's own replay: fills at the OPEN of the decision minute,
    whole shares) against this module (fills at the CLOSE of the decision minute, fractional shares) on the chosen configuration
    over one dev year. Both call inventory.step, so the numbers should be close but not identical."""
    from src.bot import strategy
    rec = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    variant, params = chosen_params(rec)
    r = strategy.replay_inventory(start, end, params, variant=variant, use_stops=True)["summary"]
    sm, _res, _ac, _mkt = bt.run_period(start, end, params, variant)
    rows = [("net P&L $", r["net_pnl"], sm["net_pnl"]), ("P&L before costs $", r["pnl_before_costs"], sm["pnl_before_costs"]),
            ("trade costs $", r["trade_costs"], sm["trade_costs"]), ("net Sharpe", r["sharpe"], sm["sharpe_net"]),
            ("max drawdown $", r["max_drawdown_usd"], sm["max_dd_usd"]), ("traded $", r["traded_usd"], sm["traded_usd"]),
            ("avg gross $", r["avg_gross"], sm["avg_gross"]), ("cost bps of traded", r["cost_bps_of_traded"], sm["cost_bps_of_traded"]),
            ("orders / fills", r["orders"], sm["fills"])]
    df = pd.DataFrame(rows, columns=["metric", "bot_replay_open_fills", "backtest_close_fills"])
    df.insert(0, "window", f"{start}..{end} {label({**params, 'variant': variant})}")
    df.assign(config=label({**params, "variant": variant}), stamp=_stamp()).to_csv(OUT / "crosscheck_bot_replay.csv", index=False)
    log("cross-check vs src/bot/strategy.replay_inventory:\n" + df.round(3).to_string(index=False))
    return df


def run_test(workers=4, n_placebo=20, log=print, force=False) -> dict:
    rec = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    if rec.get("stamp") != _stamp():
        log("NOTE: this configuration was selected with another engine or other data; --grid selects again")
    sums = run_tasks(sensitivity_tasks(rec, n_placebo), workers, log, force)
    by = {s["name"]: s for s in sums}
    # daily series of the chosen config on the test period
    z = np.load(ABL_DIR / "base_test.npz")
    d = pd.DataFrame({"date": pd.to_datetime(z["date"], unit="D"), "pnl": z["pnl"], "pnl_before_costs": z["pnl_before_costs"], "gross": z["gross"], "cost": z["cost"]})
    d.to_csv(OUT / "test_chosen_daily.csv", index=False, float_format="%.4f")
    zd = np.load(ABL_DIR / "base_dev.npz")
    pd.DataFrame({"date": pd.to_datetime(zd["date"], unit="D"), "pnl": zd["pnl"], "pnl_before_costs": zd["pnl_before_costs"], "gross": zd["gross"], "cost": zd["cost"]}).to_csv(
        OUT / "dev_chosen_daily.csv", index=False, float_format="%.4f")
    rows = []
    for s in sums:
        if s["name"].startswith("placebo"):
            continue
        rows.append(s)
    pd.DataFrame(rows).to_csv(OUT / "sensitivity_summary.csv", index=False)
    pl = {}
    for period in ("dev", "test"):
        v = np.array([by[f"placebo{i:02d}_{period}"]["sharpe_net"] for i in range(n_placebo)])
        pl[period] = {"sharpes": v.tolist(), "mean": float(np.nanmean(v)), "sd": float(np.nanstd(v, ddof=1)), "max": float(np.nanmax(v)),
                      "share_ge_actual": float((v >= by[f"base_{period}"]["sharpe_net"]).mean()),
                      "actual": by[f"base_{period}"]["sharpe_net"]}
    pd.DataFrame([{"period": k, **{kk: vv for kk, vv in v.items() if kk != "sharpes"}} for k, v in pl.items()]).to_csv(OUT / "placebo_summary.csv", index=False)
    test_sm = by["base_test"]
    x = d["pnl"].to_numpy()
    from src.lib import overfit
    psr0 = overfit.probabilistic_sharpe_ratio(x.mean() / x.std(ddof=1), len(x), float(stats.skew(x)), float(stats.kurtosis(x, fisher=False)), 0.0)
    rec2 = {"test_summary": test_sm, "test_psr_vs_zero": psr0, "placebo": pl, "v1_holdout": V1_HOLDOUT, "v1_insample": V1_INSAMPLE,
            "chosen": rec["chosen"], "stamp": _stamp()}
    (OUT / "test_result.json").write_text(json.dumps(rec2, indent=1, default=float), encoding="utf-8")
    log(f"v2 test 2025-01..2026-09 (chosen config): net Sharpe {test_sm['sharpe_net']:.3f}, net P&L {test_sm['net_pnl']:.0f}, "
        f"max DD {test_sm['max_dd_usd']:.0f}, placebo mean {pl['test']['mean']:.2f} sd {pl['test']['sd']:.2f}")
    return rec2


# ------------------------------------------------------------------------------------------------
# C2 parity export
# ------------------------------------------------------------------------------------------------
def _g17(x) -> str:
    return format(float(x), ".17g")


def export_parity(log=print, variant=None, params=None, folder=None) -> dict:
    """steps.csv / params.csv / python_out.csv for every decision step of the chosen config (dev run, then the 2025-26 run),
    then run `ml_trainer inventory` on them and compare bit for bit. Step ids: d000123 (dev) / t000123 (test).
    variant / params / folder override the chosen configuration (used for the extra parity sets that exercise the hedged
    book's neutrality and tie-break rules and the liquidity limits)."""
    PARITY_DIR = Path(folder) if folder else globals()["PARITY_DIR"]
    if variant is None:
        rec = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
        variant, params = chosen_params(rec)
    PARITY_DIR.mkdir(parents=True, exist_ok=True)
    prep = bt.load_prepared(variant)
    rows_in, rows_out, p_used = [], [], None
    for tag, period in (("d", bt.DEV), ("t", bt.TEST)):
        mkt = bt.Market(*period)
        res = bt.run(mkt, prep, params, variant, record_parity=True)
        p_used = res["params"]
        for (k, s, net, cur, lim, vol) in res["parity_in"]:
            rows_in.append((f"{tag}{k:06d}", s, net, cur, lim, vol))
        for (k, s, tgt, od) in res["parity_out"]:
            rows_out.append((f"{tag}{k:06d}", s, tgt, od))
        log(f"parity export {tag}: {len(res['parity_in']) // 4} steps")
    with open(PARITY_DIR / "steps.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("step_id,stock,net_usd,current_usd,limit_usd,hour_usd_volume_now\n")
        for r in rows_in:
            f.write(f"{r[0]},{r[1]},{_g17(r[2])},{_g17(r[3])},{_g17(r[4])},{_g17(r[5])}\n")
    with open(PARITY_DIR / "params.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("key,value\n")
        for k in ("gross_cap_usd", "part_cap", "neutral_tol"):
            f.write(f"{k},{_g17(p_used[k])}\n")
    with open(PARITY_DIR / "python_out.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("step_id,stock,target_usd,order_usd\n")
        for r in rows_out:
            f.write(f"{r[0]},{r[1]},{_g17(r[2] + 0.0)},{_g17(r[3] + 0.0)}\n")
    build = bt.ROOT / "cpp" / "ml_trainer" / "build"              # a CMake build on Linux / macOS may be called ml_trainer
    exe = max((f for f in (build / "ml_trainer.exe", build / "ml_trainer") if f.is_file()),
              key=lambda f: f.stat().st_mtime, default=build / "ml_trainer.exe")
    out = {"steps": len(rows_in) // 4, "rows": len(rows_in), "cpp_exe": str(exe), "cpp_run": False}
    if exe.exists():
        r = subprocess.run([str(exe), "inventory", "--steps", str(PARITY_DIR / "steps.csv"), "--params", str(PARITY_DIR / "params.csv"),
                            "--out", str(PARITY_DIR / "cpp_out.csv")], capture_output=True, text=True)
        out["cpp_run"] = r.returncode == 0
        out["cpp_returncode"] = r.returncode
        out["cpp_stderr"] = r.stderr[-500:]
        if r.returncode == 0:
            py = pd.read_csv(PARITY_DIR / "python_out.csv", float_precision="round_trip")
            cp = pd.read_csv(PARITY_DIR / "cpp_out.csv", float_precision="round_trip")
            same_keys = (py["step_id"].tolist() == cp["step_id"].tolist()) and (py["stock"].tolist() == cp["stock"].tolist())
            tgt_eq = bool((py["target_usd"].to_numpy() == cp["target_usd"].to_numpy()).all()) if same_keys else False
            ord_eq = bool((py["order_usd"].to_numpy() == cp["order_usd"].to_numpy()).all()) if same_keys else False
            out.update({"same_keys": same_keys, "targets_bit_identical": tgt_eq, "orders_bit_identical": ord_eq,
                        "max_abs_diff_target": float(np.abs(py["target_usd"] - cp["target_usd"]).max()) if same_keys else None,
                        "max_abs_diff_order": float(np.abs(py["order_usd"] - cp["order_usd"]).max()) if same_keys else None})
    out["config"], out["stamp"] = f"{variant} {params}", _stamp()
    (PARITY_DIR / "parity_result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    log(f"parity: {out}")
    return out


def export_parity_extra(log=print) -> list:
    """Two more real-data parity sets, each through the C++ core: (1) the best HEDGED grid config (neutrality rule, gross-cap
    sharing and the least-allocated-first tie-break all fire), (2) the chosen config with the book scaled x25 (liquidity limits and
    the participation cap fire). Written to parity/extra_hedged/ and parity/extra_capacity_x25/."""
    gm = load_grid("dev")[2]
    h = gm[gm["variant"] == "hedged"].sort_values("sharpe_net", ascending=False).iloc[0]
    hp = {"theta": float(h["theta"]), "k_stop": float(h["k_stop"]), "tier": float(h["tier"]), "part_cap": float(h["part_cap"])}
    rec = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    cv, cp = chosen_params(rec)
    res = [export_parity(log, "hedged", hp, PARITY_DIR / "extra_hedged"),
           export_parity(log, cv, {**cp, "base_usd": 2.5e6, "gross_cap_usd": 2.0e7}, PARITY_DIR / "extra_capacity_x25")]
    return res


# ------------------------------------------------------------------------------------------------
# Plain-text summary of everything (written by the script from the saved files; nothing typed by hand)
# ------------------------------------------------------------------------------------------------
def cost_scaling(period: str, mults=(0.0, 0.25, 0.5, 0.75, 1.0)) -> dict:
    """Net Sharpe of the chosen config if every trading cost were scaled by m (gross P&L unchanged), from the daily files that
    run_test wrote together with test_result.json."""
    z = pd.read_csv(OUT / f"{period}_chosen_daily.csv")
    return {m: bt.sharpe(z["pnl_before_costs"] - m * z["cost"]) for m in mults}


def _stale(rec, config=None) -> str:
    """Why a saved side result must not be shown under the present selection ('' = it may be shown)."""
    if config is not None and rec.get("config") != config:
        return "made for another configuration"
    return "" if rec.get("stamp") == _stamp() else "made with another engine version or other data"


def write_summary(log=print) -> str:
    sel = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    marg = pd.read_csv(OUT / "grid_marginals.csv")
    folds = pd.read_csv(OUT / "walkforward_folds.csv")
    sens = pd.read_csv(OUT / "sensitivity_summary.csv")
    tr = json.loads((OUT / "test_result.json").read_text(encoding="utf-8"))
    if tr.get("chosen") != sel["chosen"]:
        raise RuntimeError("the saved 2025-26 result belongs to another configuration than selection.json: run  python -m src.mft.walkforward --test")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    L = []
    add = L.append

    def side_table(file, title, command, config=None):
        """A table of another command, or one line that says why it is left out."""
        if not (OUT / file).exists():
            return
        df = pd.read_csv(OUT / file)
        why = _stale(df.iloc[0], config)
        add(f"{title} LEFT OUT: {why}; run  python -m src.mft.walkforward {command}" if why else title)
        if not why:
            add(df.drop(columns=["window", "config", "stamp"], errors="ignore").round(3).to_string(index=False))
        add("")

    add("v2 INVENTORY + INTRADAY STRATEGY -- BACKTEST SUMMARY (written by src/mft/walkforward.py)")
    for what, rec, command in (("selection", sel, "--grid"), ("2025-26 test", tr, "--test")):
        if _stale(rec):
            add(f"WARNING: the {what} below was {_stale(rec)}; run  python -m src.mft.walkforward {command}")
    add("v2 is a redesign made after reviewing v1 (execution at the open, missing event-risk control); its design changes came from the v1 review.")
    add("Thresholds chosen ONLY by walk-forward inside 2018-05-01..2024-12-31; 2025-01..2026-09 is a test of the one chosen configuration.")
    add("Decisions every 30 min 10:00-15:30 ET; fills at the close of the decision minute (or the first bar within 5 min) +/- cost_bps; marked to market every minute.")
    add(f"Half-lives: {sel['taus']} = A 6, B_live 6, C20 20, weekly 3 sessions. Gross cap $800k, base $100k per z, borrow 0.5%/yr, dividends booked.")
    add("ASSUMPTION: the weekly signals (public one day after the week ends) and B_live (first session of the next month) need a live flight feed. The "
        "official counts come 31 days after the end of the month, so the results below could not have been reached with official data.")
    add("")
    add(f"GRID: {sel['n_configs']} configurations on {sel['dev_sessions']} dev sessions. Net Sharpe: median {sel['median_sharpe_all_configs']:.2f}, "
        f"best {sel['max_sharpe_all_configs']:.3f}, worst {sel['min_sharpe_all_configs']:.2f}; share with net Sharpe > 0: {sel['share_configs_sharpe_positive']:.1%}")
    add("Marginal effect of each parameter level (mean over the other parameters):")
    add(marg[["param", "level", "n", "mean_sharpe_net", "best_sharpe_net", "mean_sharpe_before_costs", "mean_net_pnl", "mean_trade_costs", "mean_turnover_x",
              "mean_lot_hit_rate", "mean_hold_sessions", "mean_bind_limit", "mean_bind_gross_cap", "mean_bind_tiebreak", "mean_bind_part_cap"]].round(3).to_string(index=False))
    add("")
    add("WALK-FORWARD (expanding folds by year; choose by net Sharpe on all earlier sessions, run the next year):")
    add(folds[["test_year", "chosen_label", "train_sharpe", "test_sharpe", "test_pnl", "test_rank_of_144", "median_test_sharpe_all_configs", "best_test_sharpe_hindsight"]].round(3).to_string(index=False))
    o = sel["oof"]
    add(f"OUT-OF-FOLD 2019-2024: net Sharpe {o['sharpe_net']:.3f}, net P&L ${o['net_pnl']:,.0f}, max drawdown ${o['max_dd_usd']:,.0f}, "
        f"annual return on the $800k cap {o['ann_return_on_cap']:.2%}; by year {json.dumps({k: round(v, 2) for k, v in o['by_year'].items()})}")
    d1, d2 = sel["dsr_chosen_full_dev"], sel["dsr_oof"]
    add(f"DEFLATED SHARPE with N={d1['n_trials']} configurations: chosen config (dev) SR {d1['sharpe_annual']:.3f}/yr, benchmark SR0 {d1['sr0_annual']:.2f}/yr, DSR {d1['dsr']:.2e} (PSR vs 0: {d1['psr_vs_zero']:.3f}); "
        f"OOF series SR {d2['sharpe_annual']:.3f}/yr, DSR {d2['dsr']:.2e}. Without the cap on the trial variance: DSR {d1['dsr_uncapped']:.2e} and {d2['dsr_uncapped']:.2e}. PBO (CSCV, S=16) = {sel['pbo_cscv_S16']}  (a low PBO is not evidence of an edge: a lasting difference between the configurations, such as hedged or unhedged, is enough for it).")
    add(f"Rank correlation (Spearman) of train-period Sharpe with next-year Sharpe across the 144 configs, by fold: {[round(x, 2) for x in sel['spearman_train_vs_next_year_by_fold']]}")
    add("")
    c = sel["chosen"]
    add(f"CHOSEN ON ALL OF 2018-05..2024: {sel['chosen_label']}  (id {c['id']}; ties in tier are broken by the lowest index)")
    cd = sel["chosen_dev_summary"]
    t = tr["test_summary"]
    keys = [("net Sharpe", "sharpe_net", "{:.3f}"), ("Sharpe before costs", "sharpe_before_costs", "{:.3f}"), ("net P&L $", "net_pnl", "{:,.0f}"),
            ("P&L before costs $", "pnl_before_costs", "{:,.0f}"), ("trade costs $", "trade_costs", "{:,.0f}"), ("borrow $", "borrow", "{:,.0f}"),
            ("dividends $", "dividends", "{:,.0f}"), ("annual return on $800k cap", "ann_return_on_cap", "{:.2%}"),
            ("max drawdown $ (daily)", "max_dd_usd", "{:,.0f}"), ("max drawdown % of cap", "max_dd_pct_cap", "{:.1%}"),
            ("fills", "fills", "{:,.0f}"), ("unfilled orders", "unfilled", "{:,.0f}"), ("traded $", "traded_usd", "{:,.0f}"),
            ("turnover x avg gross / yr", "turnover_x_gross_per_year", "{:.0f}"), ("avg gross $", "avg_gross", "{:,.0f}"), ("peak gross $", "peak_gross", "{:,.0f}"),
            ("cost per fill $", "cost_per_fill_usd", "{:.2f}"), ("cost bps of traded", "cost_bps_of_traded", "{:.1f}"), ("avg fill $", "avg_fill_usd", "{:,.0f}"),
            ("hit rate, closed FIFO lots", "lot_hit_rate", "{:.1%}"), ("hit rate, days invested", "daily_hit_rate", "{:.1%}"),
            ("holding time sessions ($-weighted mean)", "hold_sessions_mean_usd_weighted", "{:.2f}"), ("holding time sessions (median)", "hold_sessions_median", "{:.2f}"),
            ("steps requesting to grow", "steps_with_request_share", "{:.1%}"), ("limit binds (share of steps)", "bind_limit_share", "{:.2%}"),
            ("gross cap binds", "bind_gross_cap_share", "{:.2%}"), ("tie-break decides", "bind_tiebreak_share", "{:.2%}"),
            ("neutrality rule scales", "bind_neutral_share", "{:.2%}"), ("part_cap cuts an order", "bind_part_cap_share", "{:.2%}"),
            ("(source,stock) stops on, mean", "stops_on_mean", "{:.2f}"), ("steps with a kill switch on", "kill_steps_share", "{:.2%}")]
    for s_ in ("MGM", "WYNN", "RRR", "BYD"):
        keys += [(f"{s_} use of limit: mean / p95 / share>=90%", (f"use_mean_{s_}", f"use_p95_{s_}", f"use_ge90_{s_}"), None),
                 (f"{s_} avg |position| $ / avg limit $", (f"avg_abs_pos_{s_}", f"avg_limit_{s_}"), None)]
    rows = []
    for name, k, fmt in keys:
        if fmt is None:
            if len(k) == 3:
                def f(r, k=k):
                    return f"{r[k[0]]:.1%} / {r[k[1]]:.1%} / {r[k[2]]:.1%}"
            else:
                def f(r, k=k):
                    return f"{r[k[0]]:,.0f} / {r[k[1]]:,.0f}"
            rows.append((name, f(cd), f(t)))
        else:
            rows.append((name, fmt.format(cd[k]) if cd.get(k) is not None else "", fmt.format(t[k]) if t.get(k) is not None else ""))
    add(f"{'metric':46s} {'dev 2018-05..2024':>22s} {'v2 test 2025-01..2026-09':>26s}")
    for r in rows:
        add(f"{r[0]:46s} {r[1]:>22s} {r[2]:>26s}")
    add("per year (net Sharpe / net P&L $): " + ", ".join(f"{y}: {cd[f'sharpe_{y}']:.2f} / {cd[f'pnl_{y}']:,.0f}" for y in range(2018, 2025)) +
        " | test: " + ", ".join(f"{y}: {t[f'sharpe_{y}']:.2f} / {t[f'pnl_{y}']:,.0f}" for y in (2025, 2026)))
    add("")
    add(f"v2 NEXT TO v1 (v1 = pre-registered strategy, one-time holdout 2025-01..2026-09, combined book, {V1_BOOK}, results/checkpoint_holdout.md):")
    for k, v in tr["v1_holdout"].items():
        add(f"  v1 holdout {k}: Sharpe {v['sharpe']:+.2f} (+-{v['se']:.2f}), max drawdown {v['max_dd']:.1%}, annual return {v['ann_return']:+.1%}, {v['trades']} trades; v1 in-sample 2016-24 Sharpe {tr['v1_insample'][k]:+.2f}")
    add(f"  v2 test (this chosen config): Sharpe {t['sharpe_net']:+.2f} (PSR vs 0 {tr['test_psr_vs_zero']:.2f}), max drawdown {t['max_dd_pct_cap']:.1%} of the $800k cap, annual return {t['ann_return_on_cap']:+.1%} on the cap, {t['fills']:,} fills")
    add("  The v2 numbers use a different book (cap $800k, daily decay, 30-minute execution) and a different risk base than v1, so only the sign and the size of the Sharpe are comparable.")
    add("")
    add("COST SCALING of the chosen config (net Sharpe if every cost were m x the model; gross P&L unchanged):")
    for period in ("dev", "test"):
        add(f"  {period}: " + ", ".join(f"m={m:g}: {v:+.2f}" for m, v in cost_scaling(period).items()))
    add("")
    add("SENSITIVITY of the chosen configuration, one change at a time (descriptions of the design, NOT used to choose another configuration):")
    sub = sens[["name", "sharpe_net", "sharpe_before_costs", "net_pnl", "trade_costs", "fills", "max_dd_usd", "turnover_x_gross_per_year", "avg_gross"]].copy()
    add(sub.round(3).to_string(index=False))
    add("")
    side_table("capacity_summary.csv", "CAPACITY of the chosen configuration (base_usd and the gross cap scaled by x, holding limit on the average hour; descriptive): "
               "where do the rules start to bind? held_one_sided_p95 = 95th percentile of |long - short| / gross of the book held.", "--capacity", sel["chosen_label"])
    side_table("hedged_diagnostics.csv", "THE HEDGED BOOK WITH ONE RULE SWITCHED OFF AT A TIME (best hedged config of the grid, dev; a diagnosis, not a selection):", "--hedged-diag")
    cc_file = OUT / "crosscheck_bot_replay.csv"
    window = pd.read_csv(cc_file)["window"].iloc[0] if cc_file.exists() else ""
    side_table(cc_file.name, f"CROSS-CHECK against the bot's own replay (src/bot/strategy.replay_inventory; open fills, whole shares), window {window}:",
               "--crosscheck", sel["chosen_label"])
    add("PLACEBO (event dates shuffled among the events of the same source, chosen config):")
    for period in ("dev", "test"):
        pl = tr["placebo"][period]
        add(f"  {period}: actual net Sharpe {pl['actual']:+.3f}; placebo mean {pl['mean']:+.3f}, sd {pl['sd']:.3f}, max {pl['max']:+.3f}; share of placebos >= actual: {pl['share_ge_actual']:.0%}")
    add("")
    variant, params = chosen_params(sel)
    for what, f_, command, config in (("chosen config", PARITY_DIR / "parity_result.json", "--parity", f"{variant} {params}"),
                                      ("extra_hedged", PARITY_DIR / "extra_hedged" / "parity_result.json", "--parity-extra", None),
                                      ("extra_capacity_x25", PARITY_DIR / "extra_capacity_x25" / "parity_result.json", "--parity-extra", None)):
        if f_.exists():
            par = json.loads(f_.read_text(encoding="utf-8"))
            why = _stale(par, config)
            add(f"C2 PARITY EXPORT ({what}): " + (f"LEFT OUT, {why}; run  python -m src.mft.walkforward {command}" if why else f"{par}"))
    text = "\n".join(L)
    (OUT / "summary.txt").write_text(text, encoding="utf-8")
    log(f"summary written: {OUT / 'summary.txt'}")
    return text


# ------------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--parity", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--capacity", action="store_true")
    ap.add_argument("--hedged-diag", action="store_true")
    ap.add_argument("--crosscheck", action="store_true")
    ap.add_argument("--parity-extra", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--placebo", type=int, default=20)
    ap.add_argument("--force", action="store_true", help="compute again even if a fitting saved result exists")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "run.log", "a", encoding="utf-8")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    if a.grid:
        run_tasks(grid_tasks("dev"), a.workers, log, a.force)
        select(log)
    if a.select and not a.grid:
        select(log)
    if a.test:
        run_test(a.workers, a.placebo, log, a.force)
    if a.capacity:
        run_capacity(a.workers, log, a.force)
    if a.hedged_diag:
        run_hedged_diagnostics(a.workers, log, a.force)
    if a.crosscheck:
        crosscheck_bot_replay(log=log)
    if a.parity:
        export_parity(log)
    if a.parity_extra:
        export_parity_extra(log)
    if a.summary:
        print(write_summary(log))
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    sys.exit(main())
