"""
sweep_decay.py -- how fast should an old signal fade?  Correlation sweep of the decay half-life tau (job sweep_monthly).

  python -m src.mft.sweep_decay --family monthly               # full run (resumable) + REPORT.md
  python -m src.mft.sweep_decay --family monthly --selftest    # checks
  Outputs: sandbox/mft/sweep/<family>/  (prep.npz, chunks/, results_full.csv, best_tau.csv, ic_grid.csv, REPORT.md,
           results_dollar.csv and best_tau_dollar.csv: the same tables for the dollar-weighted correlation, see below)
  prep.npz is built new at every start. A finished shuffle chunk is used again only if its inputs (events, decision times,
  returns, chunk size) and this file are unchanged: their hash is in its name.

WHAT THIS FILE DOES (and what it borrows)
  This file only (1) builds the decayed-signal columns for the tau grid and the forward-return targets at the decision
  minutes, and (2) hands them to the verified sweep library src/lib/sweep.py (read-only, not copied):
    * libsweep.mc_stats        exact Pearson r (here on ranks = Spearman) + 90% moving-block bootstrap CI (GPU if free)
    * libsweep._mc_obs_r       cross-check of the observed IC
    * libsweep._split_half     split-half r in 2018-05..2021-12 vs 2022-01..2024-12 and the same-sign flag
    * statsmodels multipletests  Benjamini-Hochberg q, the same call sweep() makes
  The one thing the library cannot do is the permutation test: mc_stats shuffles ROWS, which is only valid for
  exchangeable rows. Our 19,680 decision rows overlap and the signal persists for weeks, so the real sample size is the
  ~57 events. The permutation unit here is therefore the EVENT DATE (below). That is about 15 lines (null_ics).

DEFINITIONS
  Events: C3 rows, variant 'hedged', period 'dev', sources A, B_live, C20. Groups: each source alone, and ALL (the three
  summed with the same tau = the hybrid signal). The hedged table has MGM == WYNN == -RRR == -BYD exactly, so one
  number u per time holds the signal: u_t = sum over events with info_ts < t of strength*direction*w(age), and the
  signal of stock k is SIGN[k]*u (SIGN = +1,+1,-1,-1).
  Decay settings (8): w = 0.5**(age/tau) for tau in 1,2,3,5,10,20,40 trading sessions (age on the session clock of
  src.bot.inventory.session_position, so it matches inventory.decayed_signal, checked in --selftest), and 'hold' =
  weight 1 until the event's planned exit, then 0. An event counts only if info_ts < decision time (strict).
  Decision minutes: every 30 min, 10:00..15:30 ET (12 a day). Forward log returns from the last trade price strictly
  before the decision minute to: 1h (or the close if sooner), eod, and the same clock time 1/3/5/10 sessions later
  (or that day's close). Each is divided by the stock's past-only 20-day sigma (data.sigma_frame).
  Targets: pooled (4 stocks stacked), MGM, WYNN, RRR, BYD, spread = (MGM+WYNN-RRR-BYD)/4 against the same-weighted
  signal. IC = Spearman rank correlation over all decision times that have every horizon; positive = trading the
  signal paid. Only sessions up to 2024-12-31 are read; the sample ends before the first event the v1 table moved to the
  holdout (D20), so no known event is missing from the signal.
  Tests: 4 groups x 8 decay settings x 6 horizons x 6 targets = 1152.
  Dollar-weighted correlation (added in December 2026, another 1152 tests): the ordinary Pearson correlation of the same signal and
  returns, which is what a position proportional to the signal earns. The rank IC is weak where this sweep needs it: between two
  events every half-life only shrinks the signal, which hardly changes its ranks, and a signal that has faded to almost nothing is
  ranked like a real one. A real effect with a half-life up to about 3 sessions is often missed by it.

SIGNIFICANCE
  p (two-sided) = (1 + #{|IC_shuffled| >= |IC|}) / (B + 1) where a shuffle gives each source's event contents
  (strength*direction) to random event dates of that source (each date keeps its own planned exit); returns, calendar
  and timing are untouched. B = 250 per chunk x chunks (10,000 for the full run). p_best_tau: same shuffles, statistic =
  the best IC over the 8 settings (one-sided), i.e. the p after choosing tau. q_bh: Benjamini-Hochberg over the whole
  table (as sweep() does) and q_bh_target within each target. stable = full-sample IC and both half-sample r have
  the same sign. works = IC > 0, q_bh_target <= 0.10, stable. The dollar-weighted correlation uses the same shuffles; its q
  (q_both, used for its `works`) counts the tests of both statistics, 2304.
"""
import src  # noqa: F401  (always first: puts this process under the memory cap)

import argparse
import hashlib
import inspect
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src.lib import sweep as libsweep   # verified correlation-sweep code, used read-only

ROOT = Path(__file__).resolve().parents[2]
EVENTS_PATH = ROOT / "sandbox" / "mft" / "events" / "signal_events.parquet"
SWEEP_DIR = ROOT / "sandbox" / "mft" / "sweep"

FAMILIES = {"monthly": ("A", "B_live", "C20")}
STOCKS = ("MGM", "WYNN", "RRR", "BYD")
SIGN = np.array([1.0, 1.0, -1.0, -1.0])            # hedged leg sign of each stock
TAUS = (1, 2, 3, 5, 10, 20, 40, "hold")           # half-lives in sessions, or hold until the planned exit
HORIZONS = ("1h", "eod", "1s", "3s", "5s", "10s")
TARGETS = ("pooled", "MGM", "WYNN", "RRR", "BYD", "spread")
SLOTS = tuple(range(600, 931, 30))                 # decision minutes: 10:00 .. 15:30 ET
OPEN_MIN, SESSION_MIN = 570, 390
DEV_START, DEV_END = "2018-05-01", "2024-12-31"
HALF1, HALF2 = ("2018-05", "2021-12"), ("2022-01", "2024-12")
BLOCK_ROWS = 130                                   # bootstrap block = about 10 sessions of decision rows
SEED = 20261004
TOL = 1e-9


# ---------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------
def lower_priority():
    """Below-normal CPU priority so the other jobs keep the machine (workers call this too)."""
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)   # BELOW_NORMAL_PRIORITY_CLASS
    except Exception:
        pass


def log(msg, path=None):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    if path is not None:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def to_ns(index):
    """UTC nanoseconds (int64) of a tz-aware DatetimeIndex, whatever unit pandas stores it in."""
    return pd.DatetimeIndex(index).as_unit("ns").asi8.astype(np.int64)


def tau_name(tau):
    return "hold" if tau == "hold" else str(tau)


def unit(v):
    """A vector (or each column) centred and scaled to length 1: a dot product of two of these is exactly the Pearson
    correlation. Constant input -> zeros."""
    r = v - v.mean(axis=0)
    norm = np.sqrt((r * r).sum(axis=0))
    return r / np.where(norm > 0, norm, 1.0)


def unit_rank(v):
    """unit() of the average ranks: a dot product of two of these is exactly the Spearman correlation (ties averaged)."""
    return unit(rankdata(v, axis=0))


# ---------------------------------------------------------------------------------------------
# Prices -> forward returns, and decay weights
# ---------------------------------------------------------------------------------------------
def ffill_prices(session_idx, minute_idx, close, n_sessions):
    """F[i*390 + m] = close of the last bar that STARTED at or before minute m of session i (forward-filled across
    gaps and sessions). The price known strictly before minute m is therefore F[i*390 + m - 1]."""
    flat = np.full(n_sessions * SESSION_MIN, np.nan)
    flat[session_idx * SESSION_MIN + minute_idx] = close
    idx = np.where(np.isnan(flat), 0, np.arange(flat.size))
    np.maximum.accumulate(idx, out=idx)
    return flat[idx]


def forward_log_returns(F, close_min, sess_i, tm, n_sessions):
    """Log forward returns (n, 6) in HORIZONS order for decisions at session `sess_i`, minute-of-day `tm`."""
    def price(si, minute):
        return F[si * SESSION_MIN + (minute - OPEN_MIN) - 1]

    cm = close_min[sess_i]
    p0 = price(sess_i, tm)
    exits = [price(sess_i, np.minimum(tm + 60, cm)), price(sess_i, cm)]
    for n in (1, 3, 5, 10):
        j = sess_i + n
        jj = np.where(j < n_sessions, j, 0)
        exits.append(np.where(j < n_sessions, price(jj, np.minimum(tm, close_min[jj])), np.nan))
    out = np.full((len(sess_i), len(exits)), np.nan)
    for h, p1 in enumerate(exits):
        good = (p0 > 0) & (p1 > 0)
        out[good, h] = np.log(p1[good] / p0[good])
    return out


def decay_weights(dec_ns, dec_pos, ev_ns, ev_pos, ex_ns, tau):
    """W[t, e]: 0.5 ** ((pos_t - pos_e) / tau) if info_ts < t else 0  (as inventory.decayed_signal);
    'hold': 1 if info_ts < t < planned_exit else 0."""
    known = ev_ns[None, :] < dec_ns[:, None]                       # strictly before the decision time
    if tau == "hold":
        return (known & (dec_ns[:, None] < ex_ns[None, :])).astype(float)
    age = dec_pos[:, None] - ev_pos[None, :]
    return np.where(known, 0.5 ** (np.maximum(age, 0.0) / float(tau)), 0.0)


# ---------------------------------------------------------------------------------------------
# Building prep.npz: decision grid, normalised forward returns, events
# ---------------------------------------------------------------------------------------------
def load_dev_events(sources):
    """Per source: info_ts, planned_exit and sgn = strength*direction of the MGM leg (the other legs are +/- the same)."""
    ev = pd.read_parquet(EVENTS_PATH)
    ev = ev[ev["source"].isin(sources) & (ev["variant"] == "hedged")]
    out, cut = {}, []
    for s in sources:
        e = ev[ev["source"] == s]
        late = e[(e["period"] != "dev") & (e["info_ts"] <= pd.Timestamp(DEV_END + " 23:59", tz="America/New_York"))]
        if len(late):
            cut.append(late["info_ts"].min())
        d = e[e["period"] == "dev"].copy()
        d["signed"] = d["strength"].astype(float) * d["direction"].astype(float)
        wide = d.pivot(index="event_id", columns="stock", values="signed")[list(STOCKS)]
        if wide.isna().any().any() or not np.allclose(wide.to_numpy(), wide.to_numpy()[:, [0]] * SIGN):
            raise ValueError(f"source {s}: events are not MGM == WYNN == -RRR == -BYD")
        first = d.drop_duplicates("event_id").set_index("event_id").loc[wide.index]
        order = np.argsort(first["info_ts"].values, kind="stable")
        out[s] = {"ev_ts": pd.DatetimeIndex(first["info_ts"].iloc[order]), "ex_ts": pd.DatetimeIndex(first["planned_exit"].iloc[order]),
                  "sgn": wide.to_numpy(float)[order, 0]}
    return out, (min(cut) if cut else pd.Timestamp(DEV_END + " 23:59", tz="America/New_York").tz_convert("UTC"))


def build_prep(sources, path):
    """Decision grid, sigma-normalised forward returns Z (n, 4 stocks, 6 horizons) and the events, saved to `path`."""
    from src.bot.inventory import session_position
    from src.mft import data

    events, cut_ts = load_dev_events(sources)
    sess = data.sessions()
    sess = sess[(sess["date"] >= DEV_START) & (sess["date"] <= DEV_END)].reset_index(drop=True)
    n_sess = len(sess)
    close_min = sess["close_min"].to_numpy(dtype=np.int64)
    dates = sess["date"].to_numpy(dtype="datetime64[D]")
    si = np.repeat(np.arange(n_sess), len(SLOTS))
    tm = np.tile(np.array(SLOTS, dtype=np.int64), n_sess)
    keep = tm < close_min[si]
    si, tm = si[keep], tm[keep]
    et = pd.DatetimeIndex(dates[si].astype("datetime64[ns]")) + pd.to_timedelta(tm, unit="m")
    dec_ts = et.tz_localize("America/New_York").tz_convert("UTC")

    Zs = []
    for stock in STOCKS:
        m = data.load_minutes(stock)
        m = m[m["ts"] < pd.Timestamp("2025-01-01", tz="America/New_York")]          # development data only
        wall = m["ts"].dt.tz_localize(None)
        wday = wall.dt.normalize().to_numpy(dtype="datetime64[D]")
        day = np.searchsorted(dates, wday)
        ok = (day < n_sess) & (dates[np.minimum(day, n_sess - 1)] == wday)
        minute = (wall.dt.hour * 60 + wall.dt.minute).to_numpy() - OPEN_MIN
        ok &= (minute >= 0) & (minute < SESSION_MIN)
        F = ffill_prices(day[ok], minute[ok], m["close"].to_numpy(float)[ok], n_sess)
        sf = data.sigma_frame(stock)                                                # past-only, known before the open
        sig = pd.Series(sf.to_numpy(float), index=sf.index.as_unit("ns")).reindex(
            pd.DatetimeIndex(sess["date"]).as_unit("ns")).to_numpy(float)
        Zs.append(forward_log_returns(F, close_min, si, tm, n_sess) / sig[si][:, None])
    Z = np.stack(Zs, axis=1)

    good = (dec_ts < cut_ts) & np.isfinite(Z).all(axis=(1, 2))                       # sample ends before holdout events
    dec_ts, si, Z = dec_ts[good], si[good], Z[good]
    pack = {"dec_ns": to_ns(dec_ts), "dec_pos": np.asarray(session_position(dec_ts), float), "Z": Z,
            "date_ord": dates[si].astype("int64")}
    for s, e in events.items():
        pack[f"{s}_ns"], pack[f"{s}_ex"] = to_ns(e["ev_ts"]), to_ns(e["ex_ts"])
        pack[f"{s}_pos"], pack[f"{s}_sgn"] = np.asarray(session_position(e["ev_ts"]), float), e["sgn"]
    pack["meta"] = np.array(json.dumps({
        "sources": list(sources), "cut_ts": str(cut_ts), "n_obs": int(len(Z)), "n_sessions": int(len(np.unique(si))),
        "first": str(dec_ts.min()), "last": str(dec_ts.max()),
        "n_events": {s: int(len(e["sgn"])) for s, e in events.items()},
        "n_events_in_sample": {s: int((e["ev_ts"] >= dec_ts.min()).sum()) for s, e in events.items()}}))
    tmp = Path(str(path) + ".tmp.npz")
    np.savez(tmp, **pack)
    os.replace(tmp, path)


def load_prep(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ---------------------------------------------------------------------------------------------
# IC of a signal and the event-date shuffle null
# ---------------------------------------------------------------------------------------------
def target_ranks(Z, scale=unit_rank):
    """Unit ranks of the targets: list over TARGETS of (rows, 6 horizons) matrices (pooled has 4x the rows).
    scale=unit gives the returns themselves (centred, length 1) for the dollar-weighted correlation."""
    spread = (Z[:, 0] + Z[:, 1] - Z[:, 2] - Z[:, 3]) / 4.0
    return [scale(np.concatenate([Z[:, k] for k in range(4)]))] + [scale(Z[:, k]) for k in range(4)] + [scale(spread)]


def pooled_signal(u):
    return np.concatenate([u, u, -u, -u])          # stocks stacked in STOCKS order, each with its SIGN


def ics(u, R, scale=unit_rank):
    """Spearman IC array (6 targets, 6 horizons) of the hedged signal u (n,) against the target ranks R.
    Stock k's signal is SIGN[k]*u and Spearman(-u, z) = -Spearman(u, z) exactly, so one ranking of u serves all stocks;
    the spread signal (s0+s1-s2-s3)/4 equals u. scale=unit with R = target_ranks(Z, unit): Pearson, the same way."""
    ru = scale(u)
    out = np.empty((len(TARGETS), len(HORIZONS)))
    out[0] = scale(pooled_signal(u)) @ R[0]
    for k in range(4):
        out[1 + k] = SIGN[k] * (ru @ R[1 + k])
    out[5] = ru @ R[5]
    return out


def group_signals(W, prep, sources, perms):
    """u per group (each source alone, then ALL = their sum) when source s hands its event contents out as perms[s]."""
    parts = [W[s] @ prep[f"{s}_sgn"][perms[s]] for s in sources]
    return parts + [parts[0] + parts[1] + parts[2]]


def draw_perms(sources, prep, b):
    """Event-date shuffle number b for each source (b = 0 is the real data: identity)."""
    sizes = [len(prep[f"{s}_sgn"]) for s in sources]
    if b == 0:
        return {s: np.arange(n) for s, n in zip(sources, sizes)}
    rng = np.random.default_rng([SEED, b])
    return {s: rng.permutation(n) for s, n in zip(sources, sizes)}


_CACHE = {}


def inputs_key(prep, chunk):
    """Hash of everything a shuffle chunk comes from: the arrays of prep.npz, the chunk size and this file (group_signals can be
    replaced by a wrapper, so its source is read separately)."""
    h = hashlib.sha256(Path(__file__).read_bytes() + inspect.getsource(group_signals).encode() + str(chunk).encode())
    for name in sorted(prep):
        h.update(name.encode() + prep[name].tobytes())
    return h.hexdigest()[:12]


def chunk_file(out_dir, key, ti, k):
    return Path(out_dir) / "chunks" / f"tau{ti}_k{k:04d}_{key}.npy"


def _state(prep_path, chunk):
    """Per worker: prep and its inputs key; read again when prep.npz was written again."""
    version = (str(prep_path), os.stat(prep_path).st_mtime_ns, chunk)
    if _CACHE.get("version") != version:
        _CACHE.clear()
        prep = load_prep(prep_path)
        _CACHE.update(version=version, prep=prep, key=inputs_key(prep, chunk))
    return _CACHE


def null_ics(prep_path, family, ti, k, chunk, out_dir):
    """Shuffle numbers k*chunk .. (k+1)*chunk-1 for decay setting TAUS[ti] -> (chunk, 2, groups 4, targets 6, horizons 6);
    second axis: rank IC, dollar-weighted correlation."""
    lower_priority()
    c = _state(prep_path, chunk)
    f = chunk_file(out_dir, c["key"], ti, k)
    if f.exists():
        return str(f)
    sources, prep = FAMILIES[family], c["prep"]
    if "R" not in c:                                                           # the targets for both statistics
        c.update(R=target_ranks(prep["Z"]), D=target_ranks(prep["Z"], unit))
    if c.get("ti") != ti:                                                      # one decay setting kept in memory
        c.update(ti=ti, W={s: decay_weights(prep["dec_ns"], prep["dec_pos"], prep[f"{s}_ns"], prep[f"{s}_pos"],
                                            prep[f"{s}_ex"], TAUS[ti]) for s in sources})
    res = []
    for b in range(k * chunk, (k + 1) * chunk):
        us = group_signals(c["W"], prep, sources, draw_perms(sources, prep, b))
        res.append([[ics(u, c["R"]) for u in us], [ics(u, c["D"], unit) for u in us]])
    np.save(str(f) + ".tmp.npy", np.array(res))
    os.replace(str(f) + ".tmp.npy", f)
    return str(f)


def assemble(out_dir, key):
    """Read the chunks of these inputs that every decay setting has (a common prefix k = 0..K-1) -> shuffle arrays and B."""
    K = min(next(k for k in range(10 ** 6) if not chunk_file(out_dir, key, ti, k).exists()) for ti in range(len(TAUS)))
    if K == 0:
        raise SystemExit("no complete chunk for these inputs yet (chunks of other data, code or --chunk are not used): run without --report-only")
    arr = np.stack([np.concatenate([np.load(chunk_file(out_dir, key, ti, k)) for k in range(K)]) for ti in range(len(TAUS))], axis=1)
    return arr[0], arr[1:], len(arr) - 1             # observed (taus, 2, G, T, H), null (B, taus, 2, G, T, H), B


# ---------------------------------------------------------------------------------------------
# Library-backed statistics and tables
# ---------------------------------------------------------------------------------------------
def observed_signals(prep, sources):
    """u per decay setting and group for the real data: list over TAUS of lists over groups."""
    out = []
    for ti in range(len(TAUS)):
        W = {s: decay_weights(prep["dec_ns"], prep["dec_pos"], prep[f"{s}_ns"], prep[f"{s}_pos"], prep[f"{s}_ex"], TAUS[ti]) for s in sources}
        out.append(group_signals(W, prep, sources, draw_perms(sources, prep, 0)))
    return out


def library_stats(prep, sources, R, obs, backend, n_boot, scale=unit_rank):
    """From src/lib/sweep.py: bootstrap CI + observed r for the spread target (mc_stats), and split-half r for all cells."""
    U = observed_signals(prep, sources)
    G = len(sources) + 1
    xs, ys = [], []
    for ti in range(len(TAUS)):
        for gi in range(G):
            for h in range(len(HORIZONS)):
                xs.append(scale(U[ti][gi]))
                ys.append(R[5][:, h])
    X, Y = np.array(xs), np.array(ys)
    mc = libsweep.mc_stats(X, Y, np.ones(X.shape, bool), n_perm=0, n_boot=n_boot, block=BLOCK_ROWS, seed=42,
                           backend=backend, n_jobs=1)
    own = obs[:, :, 5, :].reshape(-1)
    parity = float(np.abs(mc["r_obs"].to_numpy() - own).max())
    ci = {(ti, gi, h): (mc["ci_lo"].iat[i], mc["ci_hi"].iat[i], mc["backend"].iat[i])
          for i, (ti, gi, h) in enumerate((a, b, c) for a in range(len(TAUS)) for b in range(G) for c in range(len(HORIZONS)))}
    months = pd.PeriodIndex(pd.to_datetime(prep["date_ord"], unit="D"), freq="M")
    months4 = months.append(months).append(months).append(months)             # the pooled rows are the 4 stocks stacked
    half = {}
    for ti in range(len(TAUS)):
        for gi in range(G):
            u = U[ti][gi]
            ru, rp = scale(u), scale(pooled_signal(u))
            for ki in range(len(TARGETS)):
                x, m = (rp, months4) if ki == 0 else (SIGN[ki - 1] * ru if ki < 5 else ru, months)
                for h in range(len(HORIZONS)):
                    half[(ti, gi, ki, h)] = libsweep._split_half(x, R[ki][:, h], m, HALF1, HALF2)
    return ci, half, parity, U


def make_tables(prep, sources, R, obs, null, B, backend, n_boot, scale=unit_rank):
    """All tests and the best tau per cell, for the rank IC (default) or, with scale=unit, for the dollar-weighted correlation."""
    from statsmodels.stats.multitest import multipletests
    groups = list(sources) + ["ALL"]
    ci, half, parity, _ = library_stats(prep, sources, R, obs, backend, n_boot, scale)
    n_obs = len(prep["dec_ns"])
    c_abs = (np.abs(null) >= np.abs(obs) - TOL).sum(axis=0)
    c_up = (null >= obs - TOL).sum(axis=0)
    rows = []
    for ti, tau in enumerate(TAUS):
        for gi, g in enumerate(groups):
            for ki, tg in enumerate(TARGETS):
                for h, hz in enumerate(HORIZONS):
                    r1, n1, r2, n2, same = half[(ti, gi, ki, h)]
                    lo, hi, be = ci.get((ti, gi, h), (np.nan, np.nan, "")) if ki == 5 else (np.nan, np.nan, "")
                    rows.append({"group": g, "tau": tau_name(tau), "horizon": hz, "target": tg,
                                 "n_obs": n_obs * (4 if ki == 0 else 1), "ic": obs[ti, gi, ki, h],
                                 "p_two": (1 + c_abs[ti, gi, ki, h]) / (B + 1), "p_up": (1 + c_up[ti, gi, ki, h]) / (B + 1),
                                 "ci90_lo": lo, "ci90_hi": hi, "ic_h1": r1, "ic_h2": r2, "n_h1": n1, "n_h2": n2})
    df = pd.DataFrame(rows)
    df["q_bh"] = multipletests(df["p_two"], method="fdr_bh")[1]                      # whole table, as sweep() does
    df["q_bh_target"] = np.nan
    for _, idx in df.groupby("target").groups.items():
        df.loc[idx, "q_bh_target"] = multipletests(df.loc[idx, "p_two"], method="fdr_bh")[1]
    df["stable"] = (np.sign(df["ic_h1"]) == np.sign(df["ic"])) & (np.sign(df["ic_h2"]) == np.sign(df["ic"]))
    df["works"] = (df["ic"] > 0) & (df["q_bh_target"] <= 0.10) & df["stable"]

    best = []
    for gi, g in enumerate(groups):
        for ki, tg in enumerate(TARGETS):
            for h, hz in enumerate(HORIZONS):
                sub = df[(df["group"] == g) & (df["target"] == tg) & (df["horizon"] == hz)].reset_index(drop=True)
                row = sub.loc[int(sub["ic"].idxmax())].to_dict()
                row["p_best_tau"] = (1 + int((null[:, :, gi, ki, h].max(axis=1) >= obs[:, gi, ki, h].max() - TOL).sum())) / (B + 1)
                row["ic_hold"] = float(sub.loc[sub["tau"] == "hold", "ic"].iloc[0])
                best.append(row)
    best = pd.DataFrame(best).rename(columns={"tau": "best_tau"})
    return df, best, parity, ",".join(sorted({v[2] for v in ci.values()}))


def count_both(usd, best_usd, rank):
    """The dollar-weighted statistic was added to the rank IC, so its q counts the tests of both; `works` then uses that q."""
    from statsmodels.stats.multitest import multipletests
    usd = usd.assign(q_both=multipletests(np.r_[usd["p_two"], rank["p_two"]], method="fdr_bh")[1][:len(usd)])
    usd["works"] = (usd["ic"] > 0) & (usd["q_both"] <= 0.10) & usd["stable"]
    q = usd.rename(columns={"tau": "best_tau"})[["group", "best_tau", "horizon", "target", "q_both", "works"]]
    return usd, best_usd.drop(columns="works").merge(q, on=["group", "best_tau", "horizon", "target"], how="left")


def iid_diagnostic(prep, sources, R, backend):
    """Why not the library's own permutation p? Compare it (rows shuffled, 2000 times) with the event-date p for the
    spread target at tau = 5, using mc_stats(n_perm=2000)."""
    U = observed_signals(prep, sources)
    ti = TAUS.index(5)
    cells = [(gi, h) for gi in (0, len(sources)) for h in range(len(HORIZONS))]
    X = np.array([unit_rank(U[ti][gi]) for gi, h in cells])
    Y = np.array([R[5][:, h] for gi, h in cells])
    mc = libsweep.mc_stats(X, Y, np.ones(X.shape, bool), n_perm=2000, n_boot=0, backend=backend, n_jobs=1)
    return [(("A", "ALL")[gi > 0], HORIZONS[h], mc["r_obs"].iat[i], mc["p_perm"].iat[i]) for i, (gi, h) in enumerate(cells)]


# ---------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------
def fmt(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def write_report(out_dir, family, df, best, B, meta, parity, diag, backend_used, usd, best_usd):
    groups = list(FAMILIES[family]) + ["ALL"]
    L = [f"# Decay sweep, family `{family}` (sources {', '.join(FAMILIES[family])}), development 2018-05..2024", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python -m src.mft.sweep_decay --family {family}`. Development data only "
         "(sessions up to 2024-12-31; nothing from 2025-26 is read). Statistics come from `src/lib/sweep.py` (read-only); "
         "this file only builds the signal columns and targets and the event-date shuffles.", "",
         "## Test count and sample", "",
         f"- Tests: **{len(df)}** = {len(groups)} groups ({', '.join(groups)}) x {len(TAUS)} decay settings x {len(HORIZONS)} horizons x "
         f"{len(TARGETS)} targets. BH q over the whole table (`q_bh`, as sweep() does) and within each target (`q_bh_target`, 192 tests; used for `works`).",
         f"- Event-date shuffles: **{B}** per test (smallest possible p = {1 / (B + 1):.5f}); `p best-tau` reuses the same shuffles.",
         f"- Decision times: {meta['n_obs']} ({meta['n_sessions']} sessions, {meta['first'][:10]} to {meta['last'][:10]}; 12 per day, 10:00-15:30 ET); pooled stacks 4 stocks.",
         f"- Events per source (dev): {meta['n_events']}; with info date inside the sample window: {meta['n_events_in_sample']} "
         "(older events still feed the signal). **Rows overlap heavily; the event count is the real sample size**, which is why the permutation unit is the event date.",
         f"- The sample ends at {meta['cut_ts'][:16]} UTC, the first event the v1 table moved to the holdout (D20).",
         f"- Library cross-check: `mc_stats` observed r vs this file's IC, max difference {parity:.1e} (spread target, all 192 cells). "
         f"Bootstrap CI: 90% moving-block, block {BLOCK_ROWS} rows (about 10 sessions), backend {backend_used}.", "",
         "## Why the library's permutation p is not used", "",
         "`mc_stats(n_perm=...)` shuffles rows, which assumes exchangeable rows. With overlapping, persistent rows it is far too optimistic. "
         "Spread target, tau 5 (library row-shuffle p with 2000 shuffles vs event-date p):", "",
         md_table(["group", "horizon", "IC", "row-shuffle p (library)", "event-date p"],
                  [[g, hz, fmt(r), fmt(p, 4), fmt(float(df[(df.group == g) & (df.tau == '5') & (df.horizon == hz) & (df.target == 'spread')]['p_two'].iloc[0]), 4)]
                   for g, hz, r, p in diag]), "",
         "## Method in short", "",
         "Signal = sum of past events strength*direction*0.5**(age/tau), age on the trading-session clock (matches `inventory.decayed_signal`, "
         "checked in the selftest); `hold` = full weight until the planned exit. Forward return = log(price at the horizon / last trade price strictly "
         "before the decision minute) / past-only 20-day sigma. IC = Spearman (positive = trading the signal paid). Horizons: 1h, eod, 1/3/5/10 sessions later. "
         "Split-half r = Pearson on full-sample ranks inside each half (`sweep._split_half`), 2018-05..2021-12 vs 2022-01..2024-12.", ""]

    for target, title in (("spread", "long-short spread"), ("pooled", "four stocks pooled")):
        rows = []
        for g in groups:
            for hz in HORIZONS:
                r = best[(best["group"] == g) & (best["target"] == target) & (best["horizon"] == hz)].iloc[0]
                rows.append([g, hz, r["best_tau"], fmt(r["ic"]), fmt(r["p_two"], 4), fmt(r["q_bh_target"], 3), fmt(r["p_best_tau"], 4),
                             f"{fmt(r['ci90_lo'])} .. {fmt(r['ci90_hi'])}" if target == "spread" else "", fmt(r["ic_h1"]), fmt(r["ic_h2"]),
                             "yes" if r["stable"] else "no", "YES" if r["works"] else "", fmt(r["ic_hold"])])
        L += [f"## Best decay by source and horizon: {title}", "",
              "`best tau` = highest full-sample IC of the 8 settings; `p` its own two-sided event-date p; `p best-tau` the one-sided p after picking the best of 8; "
              "`q` = BH within the target. `works` = IC>0, q<=0.10, same sign in both halves.", "",
              md_table(["group", "horizon", "best tau", "IC", "p", "q", "p best-tau", "90% CI", "r 18-21", "r 22-24", "stable", "works", "IC hold"], rows), ""]

    L += ["## Dollar-weighted correlation (added in December 2026)", "",
          "The rank IC above hardly sees the decay speed: between two events every half-life only shrinks the signal, which keeps its ranks, and a signal faded to "
          "almost nothing is ranked like a real one. A real effect with a half-life up to about 3 sessions is often missed by it. The same tests with the ordinary "
          "correlation (what a position proportional to the signal earns), same shuffles: "
          f"**{int((usd['q_both'] <= 0.10).sum())} of {len(usd)}** have q <= 0.10 and {int(usd['works'].sum())} pass `works`. "
          f"`q both` = Benjamini-Hochberg over the {len(usd) + len(df)} tests of both statistics. All tests: `results_dollar.csv`.", ""]
    for target in ("spread", "pooled"):
        rows = [[r.group, r.horizon, r.best_tau, fmt(r.ic), fmt(r.p_two, 4), fmt(r.q_both, 3), fmt(r.p_best_tau, 4), fmt(r.ic_h1), fmt(r.ic_h2),
                 "YES" if r.works else ""] for r in best_usd[best_usd["target"] == target].itertuples()]
        L += [f"**{target}**", "", md_table(["group", "horizon", "best tau", "correlation", "p", "q both", "p best-tau", "r 18-21", "r 22-24", "works"], rows), ""]

    L += ["## IC by decay setting (spread target; `*` = q within target <= 0.10)", ""]
    for g in groups:
        sub = df[(df["group"] == g) & (df["target"] == "spread")]
        cols = [tau_name(t) for t in TAUS]
        ic = sub.pivot(index="horizon", columns="tau", values="ic").reindex(index=HORIZONS, columns=cols)
        q = sub.pivot(index="horizon", columns="tau", values="q_bh_target").reindex(index=HORIZONS, columns=cols)
        L += [f"**{g}**", "", md_table(["horizon"] + cols, [[hz] + [fmt(ic.loc[hz, c]) + ("*" if q.loc[hz, c] <= 0.10 else "") for c in cols] for hz in HORIZONS]), ""]

    works = df[df["works"] & df["target"].isin(["spread", "pooled"])]
    L += ["## Settings that work (spread and pooled targets)", ""]
    L += ["None.", ""] if len(works) == 0 else [md_table(
        ["group", "target", "horizon", "tau", "IC", "p", "q (target)"],
        [[r.group, r.target, r.horizon, r.tau, fmt(r.ic), fmt(r.p_two, 4), fmt(r.q_bh_target, 3)]
         for r in works.sort_values(["group", "target", "horizon", "q_bh_target"]).itertuples()]), ""]
    notes = Path(out_dir) / "NOTES.md"
    if notes.exists():
        L += [notes.read_text(encoding="utf-8").strip(), ""]
    (Path(out_dir) / "REPORT.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------------------------------------
# Selftest
# ---------------------------------------------------------------------------------------------
def selftest(family, prep_path):
    from scipy.stats import spearmanr
    from src.bot import inventory
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(("PASS  " if cond else "FAIL  ") + name + (f"  {detail}" if detail else ""), flush=True)

    sources = FAMILIES[family]
    prep = load_prep(prep_path)
    n = len(prep["dec_ns"])
    rng = np.random.default_rng(1)

    # 1. signal == inventory.decayed_signal for all four stocks
    ev = pd.read_parquet(EVENTS_PATH)
    ev = ev[(ev["variant"] == "hedged") & (ev["period"] == "dev")]
    worst = 0.0
    for s in sources:
        for tau in (3, 10):
            u = decay_weights(prep["dec_ns"], prep["dec_pos"], prep[f"{s}_ns"], prep[f"{s}_pos"], prep[f"{s}_ex"], tau) @ prep[f"{s}_sgn"]
            for t in rng.choice(n, 25, replace=False):
                sig = inventory.decayed_signal(ev[ev["source"] == s], pd.Timestamp(int(prep["dec_ns"][t]), tz="UTC"), {"tau_sessions": {s: tau}})
                worst = max(worst, max(abs(sig.get((s, st), 0.0) - SIGN[k] * u[t]) for k, st in enumerate(STOCKS)))
    check("signal equals inventory.decayed_signal (3 sources x tau 3,10 x 25 times x 4 stocks)", worst < 1e-9, f"max diff {worst:.2e}")

    # 2. no look-ahead in the signal
    W = decay_weights(np.array([100, 200, 300]), np.array([1.0, 1.1, 1.2]), np.array([200]), np.array([1.1]), np.array([300]), 5)
    check("event with info_ts == decision time carries zero weight", W[0, 0] == 0 and W[1, 0] == 0 and W[2, 0] > 0)
    Wh = decay_weights(np.array([100, 200, 250, 300]), np.zeros(4), np.array([200]), np.zeros(1), np.array([300]), "hold")
    check("hold: 0 before info, 0 at info, 1 inside, 0 at planned exit", list(Wh[:, 0]) == [0, 0, 1, 0])
    s0, t = sources[0], n // 2
    keep = prep[f"{s0}_ns"] < prep["dec_ns"][t]
    a = decay_weights(prep["dec_ns"][[t]], prep["dec_pos"][[t]], prep[f"{s0}_ns"], prep[f"{s0}_pos"], prep[f"{s0}_ex"], 6) @ prep[f"{s0}_sgn"]
    b = decay_weights(prep["dec_ns"][[t]], prep["dec_pos"][[t]], prep[f"{s0}_ns"][keep], prep[f"{s0}_pos"][keep], prep[f"{s0}_ex"][keep], 6) @ prep[f"{s0}_sgn"][keep]
    check("signal at t does not depend on events from t on (events from t on removed: same value)", np.allclose(a, b, rtol=1e-12, atol=1e-15))

    # 3. prices: entry price uses bars strictly before the decision minute; exits as defined
    day, minute = np.repeat(np.arange(3), SESSION_MIN), np.tile(np.arange(SESSION_MIN), 3)
    close = 100.0 + np.arange(3 * SESSION_MIN) * 0.01
    F1 = ffill_prices(day, minute, close, 3)
    tm, cmin = np.array([600]), np.array([960, 960, 960])
    base = forward_log_returns(F1, cmin, np.array([0]), tm, 3)
    close2 = close.copy()
    close2[(600 - OPEN_MIN):] += 50.0
    F2 = ffill_prices(day, minute, close2, 3)
    i0 = (600 - OPEN_MIN) - 1
    check("entry price uses only bars strictly before the decision minute", F1[i0] == F2[i0] == close[i0])
    check("1h exit is the price before t+60 min, eod exit is the last bar",
          np.isclose(base[0, 0], np.log(close[(660 - OPEN_MIN) - 1] / close[i0])) and np.isclose(base[0, 1], np.log(close[SESSION_MIN - 1] / close[i0])))
    Fg = ffill_prices(np.array([0, 0]), np.array([0, 100]), np.array([10.0, 11.0]), 1)
    check("forward fill keeps the last trade price over a gap", Fg[50] == 10.0 and Fg[100] == 11.0 and Fg[99] == 10.0)

    # 4. ics == scipy spearmanr for every target, with ties; and the library's mc_stats gives the same r on ranks
    r0 = np.random.default_rng(3)
    Zt, ut = r0.normal(size=(300, 4, 6)), np.round(r0.normal(size=300), 1)
    R = target_ranks(Zt)
    ic = ics(ut, R)
    ref = np.empty_like(ic)
    for h in range(6):
        ref[0, h] = spearmanr(pooled_signal(ut), np.concatenate([Zt[:, k, h] for k in range(4)]))[0]
        for k in range(4):
            ref[1 + k, h] = spearmanr(SIGN[k] * ut, Zt[:, k, h])[0]
        ref[5, h] = spearmanr(ut, (Zt[:, 0, h] + Zt[:, 1, h] - Zt[:, 2, h] - Zt[:, 3, h]) / 4)[0]
    check("ics equals scipy spearmanr for all 36 target/horizon cells (with ties)", np.abs(ic - ref).max() < 1e-12, f"max diff {np.abs(ic - ref).max():.1e}")
    mc = libsweep.mc_stats(np.array([unit_rank(ut)] * 6), np.array([R[5][:, h] for h in range(6)]), np.ones((6, 300), bool), n_perm=0, n_boot=0, backend="cpu")
    check("libsweep.mc_stats r_obs on ranks equals ics (spread)", np.abs(mc["r_obs"].to_numpy() - ic[5]).max() < 1e-12)

    # 5. calibration: real signal vs returns rolled by >= 2500 rows (link destroyed) -> about 10% false positives at p<=0.10
    X0 = prep[f"{s0}_sgn"]
    W0 = decay_weights(prep["dec_ns"], prep["dec_pos"], prep[f"{s0}_ns"], prep[f"{s0}_pos"], prep[f"{s0}_ex"], 5)
    nulls = [W0 @ X0[draw_perms((s0,), {f"{s0}_sgn": X0}, b)[s0]] for b in range(100)]      # b = 0 is the real signal
    pv = []
    for _ in range(20):
        Rs = target_ranks(np.roll(prep["Z"], int(rng.integers(2500, n - 2500)), axis=0))
        v = np.array([ics(u, Rs)[5, 1] for u in nulls])
        pv.append((1 + (np.abs(v[1:]) >= abs(v[0]) - TOL).sum()) / 100)
    pv = np.array(pv)
    check("rolled returns: false-positive rate at p<=0.10 is about 10% (event-date shuffle is calibrated)",
          (pv <= 0.10).mean() <= 0.25, f"{(pv <= 0.10).sum()} of 20 at p<=0.10, median p {np.median(pv):.2f}")

    # 6. planted effect: returns = noise + the tau=5 signal -> best tau is 3, 5 or 10 and p tiny
    taus_num = [x for x in TAUS if x != "hold"]
    Us = {x: decay_weights(prep["dec_ns"], prep["dec_pos"], prep[f"{s0}_ns"], prep[f"{s0}_pos"], prep[f"{s0}_ex"], x) @ X0 for x in taus_num}
    Zp = rng.normal(size=(n, 4, 6)) + 0.5 * SIGN[None, :, None] * Us[5][:, None, None] / Us[5].std()
    Rp = target_ranks(Zp)
    by_tau = {x: ics(Us[x], Rp)[5, 1] for x in taus_num}
    best_t = max(by_tau, key=by_tau.get)
    nl = np.array([ics(W0 @ X0[draw_perms((s0,), {f"{s0}_sgn": X0}, b)[s0]], Rp)[5, 1] for b in range(1, 201)])
    p_pl = (1 + (np.abs(nl) >= abs(by_tau[5])).sum()) / 201
    check("planted tau=5 effect: best tau is 3, 5 or 10", best_t in (3, 5, 10), f"best {best_t}, IC by tau {({k: round(float(v), 3) for k, v in by_tau.items()})}")
    check("planted effect is significant (p <= 0.01 with 200 shuffles)", p_pl <= 0.01, f"p={p_pl:.4f}")
    return ok


# ---------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="decay sweep")
    ap.add_argument("--family", default="monthly", choices=sorted(FAMILIES))
    ap.add_argument("--shuffles", type=int, default=10000, help="event-date shuffles (rounded up to a multiple of --chunk)")
    ap.add_argument("--chunk", type=int, default=250)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap replications for the spread-target CI")
    ap.add_argument("--backend", default="auto", choices=("auto", "cpu", "gpu"), help="mc_stats backend")
    ap.add_argument("--rebuild", action="store_true", help="delete all saved chunks first")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--report-only", action="store_true", help="use the chunks that exist (common prefix) and write the report")
    a = ap.parse_args(argv)

    lower_priority()
    out_dir = SWEEP_DIR / a.family
    (out_dir / "chunks").mkdir(parents=True, exist_ok=True)
    logp, prep_path, sources = out_dir / "run.log", out_dir / "prep.npz", FAMILIES[a.family]
    if a.rebuild:
        for f in (out_dir / "chunks").glob("*.npy"):
            f.unlink()
    log("building decision grid, forward returns and events ...", logp)
    build_prep(sources, prep_path)
    prep = load_prep(prep_path)
    meta = json.loads(str(prep["meta"]))
    log(f"prep: {meta}", logp)

    if a.selftest:
        good = selftest(a.family, prep_path)
        log("SELFTEST " + ("PASSED" if good else "FAILED"), logp)
        return 0 if good else 1

    if not a.report_only:
        K = -(-a.shuffles // a.chunk)
        todo = [(ti, k) for k in range(K) for ti in range(len(TAUS))]          # round by round: a partial run is usable
        log(f"{len(todo)} tasks ({len(TAUS)} decay settings x {K} chunks of {a.chunk}), B={K * a.chunk - 1}, jobs={a.jobs}", logp)
        from joblib import Parallel, delayed
        t0 = time.time()
        gen = Parallel(n_jobs=a.jobs, backend="loky", return_as="generator_unordered")(
            delayed(null_ics)(str(prep_path), a.family, ti, k, a.chunk, str(out_dir)) for ti, k in todo)
        for i, f in enumerate(gen, 1):
            if i % 10 == 0 or i == len(todo):
                log(f"{i}/{len(todo)} tasks done, {time.time() - t0:.0f}s elapsed, last {Path(f).name}", logp)

    obs, null, B = assemble(out_dir, inputs_key(prep, a.chunk))
    R = target_ranks(prep["Z"])
    df, best, parity, be = make_tables(prep, sources, R, obs[:, 0], null[:, :, 0], B, a.backend, a.boot)
    usd, best_usd, _, _ = make_tables(prep, sources, target_ranks(prep["Z"], unit), obs[:, 1], null[:, :, 1], B, a.backend, a.boot, unit)
    usd, best_usd = count_both(usd, best_usd, df)
    diag = iid_diagnostic(prep, sources, R, a.backend)
    df.to_csv(out_dir / "results_full.csv", index=False)
    best.to_csv(out_dir / "best_tau.csv", index=False)
    usd.to_csv(out_dir / "results_dollar.csv", index=False)
    best_usd.to_csv(out_dir / "best_tau_dollar.csv", index=False)
    df[df["target"].isin(["spread", "pooled"])].pivot_table(index=["group", "target", "horizon"], columns="tau", values="ic")[
        [tau_name(t) for t in TAUS]].to_csv(out_dir / "ic_grid.csv")
    write_report(out_dir, a.family, df, best, B, meta, parity, diag, be, usd, best_usd)
    log(f"B={B}; wrote results_full.csv ({len(df)} tests), best_tau.csv, ic_grid.csv, the *_dollar.csv tables, REPORT.md; "
        f"library parity {parity:.1e}", logp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
