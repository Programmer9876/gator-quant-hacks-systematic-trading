"""
sweep_weekly_own.py -- independent cross-check engine: correlation sweep of the DECAY (tau) for the weekly jets signal family.

(Job sweep_weekly. The shared wrapper src/mft/sweep_decay_weekly.py + src/mft/sweep_decay.py writes the main files in the parent folder;
this script is a second, separately written engine kept in own_engine/ so the two can be compared. It shares no code with sweep_decay.py.)

Question: if the v2 bot keeps every old weekly signal alive and lets it fade (contract C1 decayed_signal), which fade speed (tau, the
half-life in trading sessions) lines up best with what the four stocks do next?  Sources: 'weekly' (assumed live, public Monday 17:00 ET)
and 'weekly_lag30' (public 30 days after the week).

Run (from the project root):
  python sandbox/mft/sweep/weekly/own_engine/sweep_weekly_own.py --selftest      checks, about 5 minutes
  python sandbox/mft/sweep/weekly/own_engine/sweep_weekly_own.py --quick         200 shuffles into quick/
  python sandbox/mft/sweep/weekly/own_engine/sweep_weekly_own.py --perms 10000   full run (at least 2000 is the owner's minimum)
Out (this folder): cells.csv best_tau.csv cells_dollar.csv best_tau_dollar.csv by_halfhour.csv fwd_returns.parquet calibration.json REPORT.md
selftest.log run.log chunks/ (finished tasks; one is used again only if its inputs and this file are unchanged: their hash is in its name)

WHAT IS MEASURED (development sample only: decisions 2018-05-01..2024-12-31, whole forward window <= 2024-12-31, D20)
  Decision minutes  every 30 min from 10:00 to 15:30 ET (12 a day; 10:00..12:30 on the 13:00 early-close days).
  Hybrid signal     S(t) = sum over the source's events with info_ts < t of  signed_strength * 0.5 ** (age_sessions / tau)
                    = exactly C1 decayed_signal restricted to one source (checked against src.bot.inventory in --selftest).
                    tau grid {1,2,3,5,10,20,40} sessions plus 'hold' = the event counts fully from info_ts until its planned_exit
                    and then drops to zero (the v1 rule). Age runs on the trading-session clock of src.bot.inventory.session_position.
  Prices            price(t) = close of the LAST one-minute bar stamped strictly before t, on the same session (Nasdaq-venue bars).
  Forward returns   from price(t) to price(t + 1 hour), to the end of the day (last bar before the close), and to the same
                    clock time 1, 3, 5, 10 sessions later (capped at that session's close). Simple returns.
  Targets (5)       MGM, WYNN, RRR, BYD each in the direction the hedged signal holds it (RRR and BYD are the short hedge, so their
                    return is multiplied by -1), and SPREAD = mean(MGM, WYNN) - mean(RRR, BYD). IC > 0 always means
                    "trading WITH the signal made money".
  IC                Spearman correlation, pooled over all decision times, between S(t) and the target's forward return.
  Dollar-weighted   (added in December 2026) the ordinary Pearson correlation of the same two series = what a position proportional to
  correlation       the signal earns. Between two events every tau only shrinks S, which hardly changes its ranks, so the IC often misses a
                    real effect with a half-life up to about 3 sessions. Same shuffles; its q counts the tests of both statistics (960).
  Shuffle p         the signed strengths are shuffled across the event dates (info_ts and planned_exit stay in place; one shuffle moves
                    all four stocks of an event together) and the whole IC is recomputed. Two-sided: p = (1 + #{|IC*| >= |IC|}) / (B + 1).
                    The same B shuffles are used for every tau, horizon and target of a source.
  Shift p           cross-check: the whole event sequence is slid round a circle by 1..E-1 places (keeps all persistence of the
                    signal; only E-1 draws, so p cannot go below 1/E).
  BH q              Benjamini-Hochberg over ALL cells (2 sources x 8 taus x 6 horizons x 5 targets = 480 tests), on the shuffle p.
  p_best_adj        for the best tau of a (source, horizon, target): the chance that the BEST of the 8 taus of a shuffled signal beats
                    the observed best IC (max-statistic, one-sided). The honest p of "pick the best tau".
  Split half        the same IC on decisions before 2022-01-01 and from 2022-01-01 (ranks recomputed inside each half).
  Skip window       decisions whose forward window touches 2020-03-01..2021-11-30 are left out: v1 skips those weeks for the weekly
                    sleeve (no events exist inside it), so S is just a fading memory there and the crash would dominate.

NO LOOK-AHEAD (checked by --selftest): an event counts only if info_ts < t; prices used for the entry are strictly before t; the
forward window is a TARGET, never an input. Volume and volatility are not used. The 2025-26 holdout is never read.
Everything here is DATA-MINED exploration of 480 cells (label it so); the pre-registered use of the result is the v2 walk-forward.

Data: Databento XNAS.ITCH ohlcv-1m (https://databento.com/docs/schemas-and-data-formats/ohlcv, accessed 2026-10-03) through src.mft.data;
signals from sandbox/mft/events/signal_events.parquet (contract C3), built from FAA TFMSC and OPSNET counts (docs/SOURCES.md [9], [10]).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]                 # sandbox/mft/sweep/weekly/own_engine -> project root
sys.path.insert(0, str(ROOT))          # so `import src` works when this file is run as a script

import src  # noqa: F401,E402  (always first: puts this process under the memory cap)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import pickle  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

from src.bot.inventory import session_position  # noqa: E402
from src.mft import data  # noqa: E402

EVENTS = ROOT / "sandbox" / "mft" / "events" / "signal_events.parquet"
OUT = HERE

SOURCES = ("weekly", "weekly_lag30")
TAUS = (1, 2, 3, 5, 10, 20, 40)
TAU_LABELS = tuple(str(t) for t in TAUS) + ("hold",)
HORIZONS = ("1h", "eod", "1s", "3s", "5s", "10s")
SESSIONS_AHEAD = {"1s": 1, "3s": 3, "5s": 5, "10s": 10}
STOCKS = ("MGM", "WYNN", "RRR", "BYD")
TARGETS = STOCKS + ("SPREAD",)
TARGET_SIGN = np.array([1.0, 1.0, -1.0, -1.0, 1.0])     # +1 = held long by a positive signal, -1 = held short (the hedge)
DEV_START, DEV_END = pd.Timestamp("2018-05-01"), pd.Timestamp("2024-12-31")
SPLIT = pd.Timestamp("2022-01-01")                       # halves: 2018-05..2021-12 and 2022-01..2024-12
SKIP_START, SKIP_END = pd.Timestamp("2020-03-01"), pd.Timestamp("2021-11-30")   # v1 weekly COVID skip window
DECISION_MINUTES = list(range(10 * 60, 15 * 60 + 31, 30))   # 10:00 .. 15:30 ET
OPEN_MIN = 9 * 60 + 30
SEED = 20261004
NY = "America/New_York"
NS_MIN = 60 * 10 ** 9
PARTS = ("all", "h1", "h2")


# ============================================================================== small helpers
def log(msg):
    """Print with a time stamp and flush, so a background log can be polled."""
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def lower_priority():
    """Run this process at below-normal priority (Windows), so the laptop stays usable."""
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)   # BELOW_NORMAL_PRIORITY_CLASS


def to_ns(idx):
    """DatetimeIndex / Series of timestamps (tz-aware = UTC instants) -> integer nanoseconds."""
    return pd.DatetimeIndex(idx).as_unit("ns").asi8


def et_ns(days, minutes):
    """New York wall-clock (day + minutes after midnight) -> UTC nanoseconds. days: datetime64 array, minutes: int array."""
    naive = pd.DatetimeIndex(days).as_unit("ns") + pd.to_timedelta(np.asarray(minutes), unit="m")
    return to_ns(naive.tz_localize(NY).tz_convert("UTC"))


def bh_qvalues(p):
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    q = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out


def std_cols(x):
    """Every column centred and scaled to unit length (so a dot product = Pearson correlation)."""
    r = x - x.mean(axis=0)
    return r / np.sqrt((r ** 2).sum(axis=0))


def std_ranks(x):
    """std_cols of the average ranks (so a dot product = Spearman rho)."""
    return std_cols(rankdata(x, axis=0))


# ============================================================================== the decision grid and forward returns
def make_grid():
    """One row per (session, decision minute) of the development window. Returns the grid and the full session table."""
    sess = data.sessions().reset_index(drop=True)
    days = sess["date"].to_numpy().astype("datetime64[ns]")
    close_min = sess["close_min"].to_numpy()
    sel = np.where((days >= DEV_START.to_datetime64()) & (days <= DEV_END.to_datetime64()))[0]
    si, mm = [], []
    for i in sel:
        for m in DECISION_MINUTES:
            if m <= close_min[i] - 30:       # the last decision is 30 minutes before the close (12:30 on early closes)
                si.append(i)
                mm.append(m)
    si, mm = np.array(si), np.array(mm)
    grid = pd.DataFrame({"sess": si, "minute": mm, "date": days[si]})
    grid["t_ns"] = et_ns(grid["date"].to_numpy(), mm)
    grid["pos"] = session_position(pd.DatetimeIndex(grid["t_ns"].to_numpy(), tz="UTC"))
    return grid, sess


def asof_close(bar_ns, bar_close, q_ns, floor_ns):
    """Close of the last bar stamped strictly before q (and not earlier than floor = that session's open); NaN otherwise."""
    idx = np.searchsorted(bar_ns, q_ns, side="left") - 1
    ok = idx >= 0
    idx = np.where(ok, idx, 0)
    ok &= bar_ns[idx] >= floor_ns
    return np.where(ok, bar_close[idx], np.nan)


def horizon_queries(grid, sess):
    """For every grid row and horizon: the query time (ns), a validity flag, the session open (floor) and the exit day."""
    days = sess["date"].to_numpy().astype("datetime64[ns]")
    close_min = sess["close_min"].to_numpy()
    n, nh = len(grid), len(HORIZONS)
    q = np.zeros((n, nh), dtype=np.int64)
    ok = np.zeros((n, nh), dtype=bool)
    floor = np.zeros((n, nh), dtype=np.int64)
    exit_day = np.zeros((n, nh), dtype="datetime64[ns]")
    i = grid["sess"].to_numpy()
    m = grid["minute"].to_numpy()
    for h, name in enumerate(HORIZONS):
        if name == "1h":
            q[:, h] = grid["t_ns"].to_numpy() + 60 * NS_MIN
            ok[:, h] = m + 60 <= close_min[i]
            j = i
        elif name == "eod":
            q[:, h] = et_ns(days[i], close_min[i])
            ok[:, h] = True
            j = i
        else:
            j = i + SESSIONS_AHEAD[name]
            jj = np.minimum(j, len(sess) - 1)
            ok[:, h] = (j < len(sess)) & (days[jj] <= DEV_END.to_datetime64())      # the whole window stays in development
            q[:, h] = et_ns(days[jj], np.minimum(m, close_min[jj]))                  # same clock time, capped at that close
            j = jj
        floor[:, h] = et_ns(days[j], np.full(n, OPEN_MIN))
        exit_day[:, h] = days[j]
    return q, ok, floor, exit_day


def forward_returns(grid, sess):
    """Forward returns per stock and horizon. Returns (rets dict stock -> (N, H), exit_day (N, H))."""
    q, ok, floor, exit_day = horizon_queries(grid, sess)
    days = sess["date"].to_numpy().astype("datetime64[ns]")
    open_ns = et_ns(days[grid["sess"].to_numpy()], np.full(len(grid), OPEN_MIN))
    rets = {}
    for stock in STOCKS:
        bars = data.load_minutes(stock)
        bar_ns = to_ns(bars["ts"].dt.tz_convert("UTC"))
        bar_close = bars["close"].to_numpy(dtype=float)
        p0 = asof_close(bar_ns, bar_close, grid["t_ns"].to_numpy(), open_ns)
        r = np.full((len(grid), len(HORIZONS)), np.nan)
        for h in range(len(HORIZONS)):
            p1 = asof_close(bar_ns, bar_close, q[:, h], floor[:, h])
            r[:, h] = np.where(ok[:, h], p1 / p0 - 1.0, np.nan)
        rets[stock] = r
    return rets, exit_day


def build_returns():
    """Grid + signed target returns (N, H, 5) + validity masks (N, H)."""
    grid, sess = make_grid()
    rets, exit_day = forward_returns(grid, sess)
    spread = 0.5 * (rets["MGM"] + rets["WYNN"]) - 0.5 * (rets["RRR"] + rets["BYD"])
    raw = np.stack([rets["MGM"], rets["WYNN"], rets["RRR"], rets["BYD"], spread], axis=2)       # (N, H, 5) plain returns
    signed = raw * TARGET_SIGN                                                                    # IC > 0 = follow the signal
    date = grid["date"].to_numpy()
    # a row is usable for a horizon if every stock has a return and the window does not touch the COVID skip window
    finite = np.isfinite(raw[:, :, :4]).all(axis=2)
    touches = (exit_day >= SKIP_START.to_datetime64()) & (date[:, None] <= SKIP_END.to_datetime64())
    valid = finite & ~touches
    return grid, signed, valid


# ============================================================================== events and the signal kernel
def load_source_events(source, path=EVENTS):
    """Development events of one source, hedged variant, one row per event: info_ns, session position, planned exit, signed value.
    Checks the shape this sweep relies on: all four stocks share one strength, the hedge is the exact opposite of the basket."""
    ev = pd.read_parquet(path)
    ev = ev[(ev["source"] == source) & (ev["variant"] == "hedged") & (ev["period"] == "dev")]
    assert ev["info_ts"].max() < pd.Timestamp("2025-01-01", tz="UTC"), "a development event is public after 2024"
    signed = (ev["strength"] * ev["direction"]).to_numpy()
    wide = ev.assign(v=signed).pivot(index="event_id", columns="stock", values="v")
    wide = wide[list(STOCKS)]
    assert not wide.isna().any().any(), f"{source}: an event lacks a stock"
    assert np.allclose(wide["MGM"], wide["WYNN"]) and np.allclose(wide["MGM"], -wide["RRR"]) and \
        np.allclose(wide["MGM"], -wide["BYD"]), f"{source}: events are not the symmetric hedged shape this sweep assumes"
    one = ev[ev["stock"] == "MGM"].sort_values("info_ts").reset_index(drop=True)
    info_ts = pd.DatetimeIndex(one["info_ts"])
    return {
        "source": source,
        "info_ns": to_ns(info_ts),
        "info_pos": session_position(info_ts),
        "exit_ns": to_ns(pd.DatetimeIndex(one["planned_exit"])),
        "v": (one["strength"] * one["direction"]).to_numpy(dtype=float),    # basket-side signed strength (hedge = minus this)
    }


def build_kernel(dec_ns, dec_pos, ev, tau):
    """K[j, e] so that S = K @ v. Decay: 0.5 ** (age_sessions / tau); 'hold': 1 from info_ts until planned_exit. Only info_ts < t counts."""
    known = ev["info_ns"][None, :] < dec_ns[:, None]
    if tau == "hold":
        return (known & (dec_ns[:, None] <= ev["exit_ns"][None, :])).astype(float)
    age = np.where(known, dec_pos[:, None] - ev["info_pos"][None, :], 0.0)    # future events get age 0 and are zeroed below
    return np.where(known, 0.5 ** (age / float(tau)), 0.0)


# ============================================================================== IC from a block of signals
class Targets:
    """Standardised target ranks for every (horizon, part) once, so each shuffle only ranks the signal.
    scale=std_cols: the returns themselves, for the dollar-weighted correlation."""

    def __init__(self, grid, signed, valid, scale=std_ranks):
        self.scale = scale
        date = grid["date"].to_numpy()
        part_mask = {"all": np.ones(len(grid), bool), "h1": date < SPLIT.to_datetime64(), "h2": date >= SPLIT.to_datetime64()}
        self.rows, self.z = {}, {}
        for h in range(len(HORIZONS)):
            for part in PARTS:
                rows = valid[:, h] & part_mask[part]
                self.rows[(h, part)] = rows
                self.z[(h, part)] = scale(signed[rows, h, :])


def ic_block(S, tg, h, part):
    """IC (or dollar-weighted correlation, by tg.scale) of every column of S (N, b) with the 5 targets at horizon h: returns (b, 5)."""
    rows = tg.rows[(h, part)]
    return tg.scale(S[rows]).T @ tg.z[(h, part)]


def shift_perms(n_events):
    """Rows k = 1..E-1: the whole event sequence moved k places round a circle (keeps ALL persistence; only E-1 of them)."""
    return (np.arange(n_events)[None, :] - np.arange(1, n_events)[:, None]) % n_events


def null_ics(K, v, perm, tg, chunk):
    """IC (H, len(perm), 5) of the signal K @ v[perm[b]] for every row b of perm."""
    out = np.empty((len(HORIZONS), len(perm), len(TARGETS)))
    for a in range(0, len(perm), chunk):
        S = K @ v[perm[a:a + chunk]].T                                      # (N, b): the signal if the event values sat elsewhere
        for h in range(len(HORIZONS)):
            out[h, a:a + chunk, :] = ic_block(S, tg, h, "all")
    return out


def run_cell_task(source, tau_label, ev, grid, tg, n_perm, chunk, seed):
    """All horizons and targets for one (source, tau): observed IC (all / halves) and two nulls. Runs in a worker process.
    Nulls: 'plain' = event values shuffled across the event dates one by one (the owner's test), 'shift' = the whole sequence slid round a
    circle (keeps all persistence; E-1 draws). The seed depends on the source only, so every tau of a source sees the same shuffles."""
    lower_priority()
    tau = tau_label if tau_label == "hold" else float(tau_label)
    K = build_kernel(grid["t_ns"].to_numpy(), grid["pos"].to_numpy(), ev, tau)
    v = ev["v"]
    nh = len(HORIZONS)
    obs = {part: np.stack([ic_block((K @ v)[:, None], tg, h, part)[0] for h in range(nh)]) for part in PARTS}   # (H, 5)
    plain = np.argsort(np.random.default_rng(seed).random((n_perm, len(v))), axis=1)
    nulls = {"plain": null_ics(K, v, plain, tg, chunk), "shift": null_ics(K, v, shift_perms(len(v)), tg, chunk)}
    n_obs = {part: [int(tg.rows[(h, part)].sum()) for h in range(nh)] for part in PARTS}
    return source, tau_label, obs, nulls, n_obs


def inputs_key(ev, grid, tg, seed):
    """Hash of everything a task comes from: events, decision times, returns, statistic, seed and this file."""
    h = hashlib.sha256(Path(__file__).read_bytes() + f"{tg.scale.__name__} {seed}".encode())
    for a in (ev["info_ns"], ev["info_pos"], ev["exit_ns"], ev["v"], grid["t_ns"], grid["pos"], *tg.rows.values(), *tg.z.values()):
        h.update(np.asarray(a).tobytes())
    return h.hexdigest()[:12]


def cached_task(cache_dir, source, tau_label, ev, grid, tg, n_perm, chunk, seed):
    """run_cell_task with a checkpoint file per (source, tau, B, inputs): a killed run restarts where it stopped, and a run with
    other data or code computes again."""
    path = cache_dir / f"{source}_{tau_label}_B{n_perm}_{inputs_key(ev, grid, tg, seed)}.pkl"
    if path.exists():
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception:
            pass                                                            # half-written file: compute again
    res = run_cell_task(source, tau_label, ev, grid, tg, n_perm, chunk, seed)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(res, f)
    os.replace(tmp, path)
    return res


# ============================================================================== assemble the result tables
def p_two_sided(null, ic):
    """(1 + number of null ICs at least as large in size as the observed one) / (draws + 1)."""
    return (1 + np.sum(np.abs(null) >= abs(ic) - 1e-12)) / (len(null) + 1)


def assemble(results, n_perm):
    """cells (480 rows) and best_tau (60 rows) from the task outputs."""
    rows = []
    null_by, obs_by = {}, {}          # (source, horizon, target) -> {tau: ...}
    for source, tau_label, obs, nulls, n_obs in results:
        for h, hname in enumerate(HORIZONS):
            for t, tname in enumerate(TARGETS):
                ic = obs["all"][h, t]
                nl = {k: nulls[k][h, :, t] for k in nulls}
                ic1, ic2 = obs["h1"][h, t], obs["h2"][h, t]
                rows.append({
                    "source": source, "tau": tau_label, "horizon": hname, "target": tname, "n_obs": n_obs["all"][h], "ic": ic,
                    "p_perm_2s": p_two_sided(nl["plain"], ic), "p_shift_2s": p_two_sided(nl["shift"], ic),
                    "p_perm_1s_pos": (1 + np.sum(nl["plain"] >= ic - 1e-12)) / (n_perm + 1),
                    "ic_null_sd": nl["plain"].std(), "ic_null_sd_shift": nl["shift"].std(),
                    "ic_null_q95abs": np.quantile(np.abs(nl["plain"]), 0.95),
                    "n_h1": n_obs["h1"][h], "ic_h1": ic1, "n_h2": n_obs["h2"][h], "ic_h2": ic2,
                    "stable": bool(np.sign(ic1) == np.sign(ic2) == np.sign(ic) and ic != 0), "n_perm": n_perm})
                null_by.setdefault((source, hname, tname), {})[tau_label] = nl
                obs_by.setdefault((source, hname, tname), {})[tau_label] = ic
    cells = pd.DataFrame(rows)
    cells["q_bh"] = bh_qvalues(cells["p_perm_2s"].to_numpy())
    cells["robust"] = (cells["q_bh"] < 0.10) & (cells["p_shift_2s"] < 0.05)       # BH survivor that also holds under the circular shift
    order = {"source": SOURCES, "horizon": HORIZONS, "target": TARGETS, "tau": TAU_LABELS}
    for col, labels in order.items():
        cells["o_" + col] = cells[col].map({lab: i for i, lab in enumerate(labels)})
    cells = cells.sort_values(["o_source", "o_target", "o_horizon", "o_tau"]).drop(columns=[f"o_{c}" for c in order]).reset_index(drop=True)
    n_tests = len(cells)
    best_rows = []
    for (source, hname, tname), nl in null_by.items():
        ic_by = obs_by[(source, hname, tname)]
        best = max(TAU_LABELS, key=lambda lab: ic_by[lab])                       # highest signed IC (follow the signal)
        best_abs = max(TAU_LABELS, key=lambda lab: abs(ic_by[lab]))
        worst = min(TAU_LABELS, key=lambda lab: ic_by[lab])                      # most negative IC (strongest reversal)
        p_adj = {}
        for kind in ("plain", "shift"):                                          # best-of-8 IC of each shuffle vs the observed best
            max_null = np.max(np.stack([nl[lab][kind] for lab in TAU_LABELS]), axis=0)
            p_adj[kind] = (1 + np.sum(max_null >= ic_by[best] - 1e-12)) / (len(max_null) + 1)
        c = cells[(cells.source == source) & (cells.horizon == hname) & (cells.target == tname) & (cells.tau == best)].iloc[0]
        best_rows.append({
            "source": source, "horizon": hname, "target": tname, "best_tau": best, "ic": c["ic"], "p_perm_2s": c["p_perm_2s"],
            "q_bh": c["q_bh"], "p_shift_2s": c["p_shift_2s"], "p_best_adj": p_adj["plain"], "p_best_adj_shift": p_adj["shift"],
            "ic_h1": c["ic_h1"], "ic_h2": c["ic_h2"], "stable": c["stable"],
            "ic_positive": bool(c["ic"] > 0), "worst_tau": worst, "ic_worst": ic_by[worst],
            "best_tau_by_abs_ic": best_abs, "ic_at_best_abs": ic_by[best_abs], "n_obs": c["n_obs"],
            "ic_min_over_taus": min(ic_by.values()), "ic_max_over_taus": max(ic_by.values()),
            "n_tests_family": n_tests, "n_perm": n_perm})
    best = pd.DataFrame(best_rows)
    for col, labels in {"source": SOURCES, "horizon": HORIZONS, "target": TARGETS}.items():
        best["o_" + col] = best[col].map({lab: i for i, lab in enumerate(labels)})
    best = best.sort_values(["o_source", "o_target", "o_horizon"]).drop(columns=["o_source", "o_target", "o_horizon"]).reset_index(drop=True)
    return cells, best


def count_both(usd, best_usd, rank):
    """The dollar-weighted statistic was added to the rank IC, so its q counts the tests of both; `robust` then uses that q."""
    usd = usd.assign(q_both=bh_qvalues(np.r_[usd["p_perm_2s"], rank["p_perm_2s"]])[:len(usd)])
    usd["robust"] = (usd["q_both"] < 0.10) & (usd["p_shift_2s"] < 0.05)
    q = usd.rename(columns={"tau": "best_tau"})[["source", "best_tau", "horizon", "target", "q_both"]]
    return usd, best_usd.merge(q, on=["source", "best_tau", "horizon", "target"], how="left")


def by_halfhour(best, grid, signed, valid, events):
    """Descriptive: 1-hour IC of the spread by decision time, at each source's best 1-hour tau. NOT part of the 480 tests."""
    out = []
    minute = grid["minute"].to_numpy()
    h = HORIZONS.index("1h")
    for source in SOURCES:
        row = best[(best.source == source) & (best.target == "SPREAD") & (best.horizon == "1h")].iloc[0]
        tau = row["best_tau"] if row["best_tau"] == "hold" else float(row["best_tau"])
        S = build_kernel(grid["t_ns"].to_numpy(), grid["pos"].to_numpy(), events[source], tau) @ events[source]["v"]
        for m in DECISION_MINUTES:
            rows = valid[:, h] & (minute == m)
            if rows.sum() < 100:                       # 15:30 has no full hour before the close
                continue
            z = std_ranks(signed[rows, h, 4][:, None])[:, 0]
            sr = std_ranks(S[rows][:, None])[:, 0]
            out.append({"source": source, "tau": row["best_tau"], "decision_et": f"{m // 60:02d}:{m % 60:02d}",
                        "n_obs": int(rows.sum()), "ic_spread_1h": float(sr @ z)})
    return pd.DataFrame(out)


# ============================================================================== report
def md_table(df, floats=3):
    """DataFrame -> markdown table (no tabulate needed)."""
    def fmt(x):
        if isinstance(x, (float, np.floating)):
            return "" if np.isnan(x) else (f"{x:.{floats}f}" if abs(x) >= 0.001 or x == 0 else f"{x:.1e}")
        return str(x)
    head = "| " + " | ".join(df.columns) + " |\n|" + "|".join("---" for _ in df.columns) + "|\n"
    return head + "\n".join("| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)) + "\n"


def write_report(cells, best, hh, grid, valid, n_perm, minutes, out_dir, usd, best_usd):
    """REPORT.md: plain-words answer, best tau tables, IC against tau, survivors, time of day, limits."""
    n_tests = len(cells)
    surv = cells[cells.q_bh < 0.10]
    rob = cells[cells.robust]
    sp = best[best.target == "SPREAD"]
    weeks = int(round(len(np.unique(grid["date"][valid[:, 2]])) / 5))
    top12 = cells.sort_values("p_perm_2s").head(12)
    ratio = float((top12["p_shift_2s"] / top12["p_perm_2s"]).median())
    calib_file = OUT / "calibration.json"
    calib = json.loads(calib_file.read_text()) if calib_file.exists() else None
    L = ["# Weekly jets signal: which decay speed (tau) lines up with the next price moves? (own_engine cross-check)\n",
         "Job `sweep_weekly` (v2 research; sources `weekly` and `weekly_lag30`). **Development sample only** (decisions 2018-05-01..2024-12-31, "
         "forward window also inside it; the 2025-26 holdout is never read). **Data-mined exploration of "
         f"{n_tests} cells, not a pre-registered test**: its only job is to say which tau values deserve a place in the v2 walk-forward grid.\n",
         "## 1. Answer in plain words\n"]
    # --- the headline sentences, all computed from the tables
    if len(surv) == 0:
        L.append(f"- **No cell survives the multiple-testing correction.** None of the {n_tests} tests has a Benjamini-Hochberg q below 0.10: at no decay speed "
                 "does the weekly signal line up, in rank order, with the next moves of the stocks more than shuffled event dates do.")
    else:
        up, down = surv[surv.ic > 0], surv[surv.ic < 0]
        L.append(f"- **{len(surv)} of {n_tests} cells have BH q < 0.10** ({len(up)} with IC > 0 = trading with the signal paid, {len(down)} with IC < 0 = "
                 f"the market moved against the signal); {len(rob)} of them also have a circular-shift p < 0.05 and {int(surv.stable.sum())} keep the same sign in "
                 "both halves. By source: "
                 + "; ".join(f"{src}: {int(((surv.source == src) & (surv.ic > 0)).sum())} positive / {int(((surv.source == src) & (surv.ic < 0)).sum())} negative"
                             for src in SOURCES) + ". See section 4.")
    L.append(f"- {int((cells.ic > 0).sum())} of {n_tests} IC values are positive (pure noise would give about half). p < 0.05 (plain shuffle) in "
             f"{int((cells.p_perm_2s < 0.05).sum())} cells, of which {int(((cells.p_perm_2s < 0.05) & (cells.ic > 0)).sum())} positive (noise alone gives about "
             f"{0.05 * n_tests:.0f} significant cells).")
    L.append(f"- **Dollar-weighted correlation (added in December 2026):** {int((usd.q_both < 0.10).sum())} of {len(usd)} cells have q < 0.10, counting the "
             f"{n_tests + len(usd)} tests of both statistics. It is there because the rank IC hardly sees the decay speed (fading keeps the ranks) and often misses a "
             "real effect with a half-life up to about 3 sessions. Same shuffles; all cells in `cells_dollar.csv`.")
    for src in SOURCES:
        top = sp[(sp.source == src)].sort_values("ic", ascending=False).iloc[0]
        L.append(f"- `{src}`, spread: the most favourable cell is tau {top['best_tau']} at horizon {top['horizon']} with IC {top['ic']:+.3f} "
                 f"(p {top['p_perm_2s']:.3f}, q {top['q_bh']:.2f}, p after choosing the best of 8 taus {top['p_best_adj']:.2f}).")
    L.append(f"- **Test count: {n_tests}** = 2 sources x 8 taus x 6 horizons x 5 targets (4 stocks + the spread). Choosing the best tau of the 8 for every "
             f"(source, horizon, target) is a further {len(best)} selections; `p_best_adj` prices that choice in. "
             f"{n_perm} shuffles per test (smallest possible p = {1 / (n_perm + 1):.1e}); the same shuffles serve every tau, horizon and target of a source.")
    if calib:
        L.append(f"- **How far to trust the p-values.** On fake signals that are unrelated to returns by construction, the shuffle test called "
                 f"{calib['iid_plain_rate']:.0%} of {calib['iid_reps']} independent fakes and {calib['plain_rate']:.0%} of {calib['reps']} persistent fakes "
                 f"(AR 0.9 over weeks) significant at p < 0.05 (nominal 5%; selftest.log). The real weekly signal is persistent too; the circular-shift check "
                 "(slides the whole event sequence, keeps all persistence, but has only E-1 draws) gives, for the 12 cells with the smallest shuffle p, a p that is a "
                 f"median {ratio:.1f} times the shuffle p, so read the shuffle p as optimistic by about that factor for the strongest cells.")
    rec = []
    for src in SOURCES:
        ok_pos = surv[(surv.source == src) & (surv.ic > 0) & (surv.target == "SPREAD")]
        if len(ok_pos):
            taus = ", ".join(sorted(set(ok_pos.tau), key=TAU_LABELS.index))
            rec.append(f"`{src}`: positive and corrected-significant on the spread for tau in {{{taus}}} (see section 4); carry those into the walk-forward grid.")
        else:
            rec.append(f"`{src}`: no tau earns a positive, corrected-significant spread IC; do not tune tau on this table. Keep the contract default (3 sessions) "
                       "as a fixed placeholder and let the walk-forward decide whether this source gets any weight.")
        neg = surv[(surv.source == src) & (surv.ic < 0) & (surv.target == "SPREAD")]
        if len(neg):
            rec.append(f"`{src}` also shows a corrected-significant REVERSAL on the spread (IC < 0) for tau in {{{', '.join(sorted(set(neg.tau), key=TAU_LABELS.index))}}} at horizons "
                       f"{{{', '.join(sorted(set(neg.horizon), key=HORIZONS.index))}}}: do not follow this signal at those speeds; trading it backwards would need its own pre-registration.")
    L.append("- **What to do with it:** " + " ".join(rec) + "\n")

    L.append("## 2. Best tau per source and horizon\n")
    L.append("`best_tau` = the tau with the highest IC (IC > 0 means trading with the signal paid; if every tau is negative the 'best' is just the least bad). "
             "`p_perm` is the raw shuffle p of that cell, `q_bh` its Benjamini-Hochberg q over all cells, `p_shift` the circular-shift check, `p_adj` the shuffle p after "
             "allowing the choice among 8 taus, `ic_h1/ic_h2` the IC in 2018-05..2021-12 and in 2022-2024, `worst` the tau with the most negative IC "
             "(strongest reversal).\n")
    L.append("### Target: SPREAD (long MGM+WYNN, short RRR+BYD when the signal is positive)\n")
    t = sp.copy()
    t["worst"] = [f"{a} ({b:+.3f})" for a, b in zip(t["worst_tau"], t["ic_worst"])]
    L.append(md_table(t[["source", "horizon", "best_tau", "ic", "p_perm_2s", "q_bh", "p_shift_2s", "p_best_adj", "ic_h1", "ic_h2", "stable", "worst"]]
                      .rename(columns={"p_perm_2s": "p_perm", "p_shift_2s": "p_shift", "p_best_adj": "p_adj"})))
    L.append("### Target: SPREAD, dollar-weighted correlation instead of the rank IC (`q_both` counts the tests of both statistics)\n")
    L.append(md_table(best_usd.loc[best_usd.target == "SPREAD", ["source", "horizon", "best_tau", "ic", "p_perm_2s", "q_both", "p_shift_2s", "p_best_adj", "ic_h1", "ic_h2"]]
                      .rename(columns={"ic": "correlation", "p_perm_2s": "p_perm", "p_shift_2s": "p_shift", "p_best_adj": "p_adj", "ic_h1": "r_h1", "ic_h2": "r_h2"})))
    L.append("### Single stocks (hedge legs RRR and BYD are scored as shorts): best tau, its IC and p after the tau choice\n")
    for src in SOURCES:
        d = best[(best.source == src) & (best.target != "SPREAD")]
        cell = pd.DataFrame({"horizon": list(HORIZONS)})
        for stock in STOCKS:
            r = d[d.target == stock].set_index("horizon").reindex(HORIZONS)
            cell[stock] = [f"tau {a}: {b:+.3f} (p_adj {c:.2f})" for a, b, c in zip(r["best_tau"], r["ic"], r["p_best_adj"])]
        L.append(f"**{src}**\n")
        L.append(md_table(cell))

    L.append("## 3. IC of the spread against tau\n")
    L.append("Marks: `*` shuffle p < 0.05; `**` BH q < 0.10.\n")
    for src in SOURCES:
        sub = cells[(cells.source == src) & (cells.target == "SPREAD")]
        mark = np.where(sub.q_bh < 0.10, "**", np.where(sub.p_perm_2s < 0.05, "*", ""))
        sub = sub.assign(txt=[f"{a:+.3f}{b}" for a, b in zip(sub["ic"], mark)])
        wide = sub.pivot(index="horizon", columns="tau", values="txt").reindex(HORIZONS)[list(TAU_LABELS)]
        L.append(f"**{src}** (tau in trading sessions; `hold` = the v1 rule)\n")
        L.append(md_table(wide.reset_index()))
    n1 = cells[cells.target == "SPREAD"].groupby("horizon")["ic_null_q95abs"].mean().reindex(HORIZONS)
    L.append("The IC needed for a two-sided p of 0.05 (95th percentile of |IC| over the shuffles; spread, average over taus): "
             + ", ".join(f"{h} {v:.3f}" for h, v in n1.items()) + ". Anything smaller is indistinguishable from chance.\n")

    L.append("## 4. Cells that survive the multiple-testing correction (BH q < 0.10)\n")
    keep = ["source", "tau", "horizon", "target", "ic", "p_perm_2s", "p_shift_2s", "q_bh", "ic_h1", "ic_h2", "stable"]
    ren = {"p_perm_2s": "p_perm", "p_shift_2s": "p_shift"}
    if len(surv) == 0:
        L.append("None.\n")
    else:
        L.append(md_table(surv.sort_values("q_bh")[keep].head(40).rename(columns=ren)))
        if len(surv) > 40:
            L.append(f"(first 40 of {len(surv)}; all are in `cells.csv`)\n")
    L.append("Smallest shuffle p-values (top 12), for context. `p_shift` = the circular-shift check (the event sequence slid by 1..E-1 weeks; "
             "keeps all persistence; smallest possible p = 1/E, so it cannot be tiny):\n")
    L.append(md_table(cells.sort_values("p_perm_2s").head(12)[keep].rename(columns=ren)))

    L.append("## 5. Does the time of day matter? (descriptive, not part of the tests)\n")
    L.append("1-hour IC of the spread by decision time, at each source's best 1-hour tau. About 1,200 rows per line; neighbouring times share events, so "
             "read the pattern rather than single values. The signal itself is slow (it changes weekly), so time of day mostly decides cost, not signal.\n")
    for src in SOURCES:
        d = hh[hh.source == src]
        L.append(f"**{src}** (tau {d['tau'].iloc[0]})\n")
        L.append(md_table(d[["decision_et", "n_obs", "ic_spread_1h"]]))

    L.append("## 6. How to read this, and the limits\n")
    L.append("- **Multiple testing.** 480 cells from one data set: about 24 cells have p < 0.05 by luck. Trust `q_bh` and `p_best_adj`, not the raw p.\n"
             "- **The test.** Shuffle test as specified: the signed strengths are shuffled across the event dates (all four stocks of an event move together) and the IC "
             "is recomputed; two-sided p = (1 + number of shuffles at least as large in size) / (shuffles + 1). The circular shift is a cross-check only: it keeps "
             "the persistence of the signal, but only E-1 distinct slides exist, so it cannot show p below about 0.003 and cannot be corrected for 480 tests.\n"
             "- **Overlap.** Decisions 30 minutes apart share events and (for the multi-session horizons) most of the return window. The shuffles keep all "
             f"of that overlap, so it does not inflate p; the effective sample is the number of weekly events (about {weeks} usable weeks), not the number of rows.\n"
             "- **Signal timing.** `weekly` is public on Monday 17:00 ET only if a live ADS-B/FAA feed reproduces the official counts (an assumption, "
             "`live_assumed`); `weekly_lag30` needs such a feed too, because the official counts come 31 days after the end of the month, later than 30 days after "
             "any week of it.\n"
             "- **Skip window.** Decisions whose forward window touches 2020-03-01..2021-11-30 are dropped (v1 skips those weeks, so no events exist there); "
             "the first half is therefore 2018-05..2020-02 plus Dec 2021 only, the second half is 2022-2024.\n"
             "- **Prices.** Nasdaq-venue one-minute bars only; the closing auction is not in them, so 'end of day' means the last minute before 16:00 "
             "(13:00 early close). RRR trades thinly: its last bar before a decision can be a few minutes old.\n"
             "- **Hold rule.** `hold` mimics v1 (full weight until planned_exit, then zero); consecutive events overlap for about a day.\n"
             "- **IC is not P&L.** No costs here. A positive IC says the signal points the right way; whether it pays is the walk-forward's job.\n"
             "- **Sign.** IC < 0 means the market moved against the signal (a reversal). It is reported as it is, never flipped after the fact.\n"
             "- **Versioning.** This is v2 research on 2018-05..2024-12 only. Nothing here touches the v1 pre-registered holdout or the 2025-26 data.\n")
    L.append("## 7. Files and reproduction\n")
    L.append(f"`python sandbox/mft/sweep/weekly/own_engine/sweep_weekly_own.py --perms {n_perm}` (run time {minutes:.1f} min, below-normal priority, seed {SEED}); "
             "`--selftest` runs the checks logged in `selftest.log`. Outputs in this folder: `cells.csv` (all cells: IC, shuffle p, circular-shift p, BH q, null spread, "
             "halves, stability), `best_tau.csv` (best tau per source, horizon, target; `n_tests_family` = the test count), `by_halfhour.csv`, "
             "`fwd_returns.parquet` (decision times and signed forward returns), `calibration.json`, `run.log`.\n"
             "Data: Databento XNAS.ITCH ohlcv-1m, https://databento.com/docs/schemas-and-data-formats/ohlcv (accessed 2026-10-03); events from FAA TFMSC and OPSNET "
             "counts (docs/SOURCES.md [9], [10]) via sandbox/mft/events/signal_events.parquet.\n")
    (out_dir / "REPORT.md").write_text("\n".join(L), encoding="utf-8")


# ============================================================================== self-test
def selftest():
    """Checks: kernel == C1 decayed_signal, no look-ahead in prices and events, BH vs statsmodels, IC vs scipy, null generators, calibration, power."""
    from scipy.signal import lfilter
    from scipy.stats import spearmanr
    from statsmodels.stats.multitest import multipletests
    from src.bot import inventory
    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        log(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}")

    grid, sess = make_grid()
    log(f"grid: {len(grid)} decision rows, {grid['date'].nunique()} sessions")
    check("decision times are 10:00..15:30 (12:30 last on early closes)", set(grid["minute"]) == set(DECISION_MINUTES))
    check("grid inside development window", grid["date"].min() >= DEV_START.to_datetime64() and grid["date"].max() <= DEV_END.to_datetime64())

    # 1. the kernel signal equals C1 decayed_signal
    rng = np.random.default_rng(1)
    raw = pd.read_parquet(EVENTS)
    pick = rng.choice(len(grid), 25, replace=False)
    worst = 0.0
    for source in SOURCES:
        ev = load_source_events(source)
        rows = raw[(raw["source"] == source) & (raw["variant"] == "hedged") & (raw["period"] == "dev")]
        for tau in (1, 3, 20):
            S = build_kernel(grid["t_ns"].to_numpy()[pick], grid["pos"].to_numpy()[pick], ev, float(tau)) @ ev["v"]
            for k, j in enumerate(pick):
                now = pd.Timestamp(grid["t_ns"].iloc[j], tz="UTC")
                sig = inventory.decayed_signal(rows, now, {"tau_sessions": {source: tau}})
                for stock, sgn in (("MGM", 1.0), ("RRR", -1.0)):
                    worst = max(worst, abs(sig.get((source, stock), 0.0) - sgn * S[k]))
    check("kernel signal == src.bot.inventory.decayed_signal (MGM and RRR, tau 1/3/20, 2 sources, 25 times)", worst < 1e-9, f"max abs diff {worst:.2e}")

    # 2. no look-ahead: kernel weight is zero for events not yet public; 'hold' is zero after planned_exit
    ev = load_source_events("weekly")
    K = build_kernel(grid["t_ns"].to_numpy(), grid["pos"].to_numpy(), ev, 3.0)
    future = ev["info_ns"][None, :] >= grid["t_ns"].to_numpy()[:, None]
    check("no weight on an event with info_ts >= decision time", (K[future] == 0).all())
    Kh = build_kernel(grid["t_ns"].to_numpy(), grid["pos"].to_numpy(), ev, "hold")
    check("hold kernel is 0 after planned_exit", (Kh[grid["t_ns"].to_numpy()[:, None] > ev["exit_ns"][None, :]] == 0).all())
    one = np.searchsorted(grid["t_ns"].to_numpy(), ev["info_ns"][100])      # first decision after event 100
    check("a decision just after an event sees it with weight <= 1 and age >= 0", 0 < K[one, 100] <= 1.0, f"(weight {K[one, 100]:.3f})")

    # 3. prices strictly before the decision: compare with a slow, obvious loop on 200 random rows
    bars = data.load_minutes("RRR")
    bar_ns = to_ns(bars["ts"].dt.tz_convert("UTC"))
    days = sess["date"].to_numpy().astype("datetime64[ns]")
    open_ns = et_ns(days[grid["sess"].to_numpy()], np.full(len(grid), OPEN_MIN))
    p0 = asof_close(bar_ns, bars["close"].to_numpy(float), grid["t_ns"].to_numpy(), open_ns)
    bad = 0
    for j in rng.choice(len(grid), 200, replace=False):
        t = grid["t_ns"].iloc[j]
        before = bars[(bar_ns < t) & (bar_ns >= open_ns[j])]
        want = before["close"].iloc[-1] if len(before) else np.nan
        bad += not (np.isnan(want) and np.isnan(p0[j]) or want == p0[j])
        if len(before):
            bad += not (before["ts"].iloc[-1].tz_convert("UTC").value < t)
    check("entry price = close of the last bar stamped before the decision (200 rows, RRR)", bad == 0, f"{bad} mismatches")
    q, okh, floor, exit_day = horizon_queries(grid, sess)
    check("1h horizon exists only when the hour fits before the close", okh[:, 0].sum() < len(grid) and (grid["minute"][okh[:, 0]] <= 15 * 60).all())
    check("multi-session horizons never leave the development window", (exit_day[:, 2:][okh[:, 2:]] <= DEV_END.to_datetime64()).all())

    # 4. BH vs statsmodels, IC vs scipy
    p = rng.random(300) ** 3
    check("BH q-values == statsmodels fdr_bh", np.allclose(bh_qvalues(p), multipletests(p, method="fdr_bh")[1]))
    grid2, signed, valid = build_returns()
    tg = Targets(grid2, signed, valid)
    S = (build_kernel(grid2["t_ns"].to_numpy(), grid2["pos"].to_numpy(), ev, 5.0) @ ev["v"])[:, None]
    worst = 0.0
    for h in (0, 2, 4):
        mine = ic_block(S, tg, h, "all")[0]
        for t in range(5):
            r = spearmanr(S[tg.rows[(h, "all")], 0], signed[tg.rows[(h, "all")], h, t]).statistic
            worst = max(worst, abs(r - mine[t]))
    check("vectorised Spearman IC == scipy.stats.spearmanr (horizons 1h/1s/5s, 5 targets)", worst < 1e-9, f"max abs diff {worst:.2e}")

    # 5. the null generators, then calibration on fake signals that are unrelated to returns by construction
    E = len(ev["v"])
    check("circular shifts equal np.roll", all(np.array_equal(ev["v"][shift_perms(E)[k - 1]], np.roll(ev["v"], k)) for k in (1, 7, E - 1)))

    def calib(make_fake, reps, draws=200):
        """p-values (plain shuffle, circular shift) of fake signals at tau 10, horizon 5 sessions, spread."""
        out = []
        for rep in range(reps):
            fake = np.random.default_rng(100 + rep)
            vv = make_fake(fake)
            Kf = build_kernel(grid2["t_ns"].to_numpy(), grid2["pos"].to_numpy(), dict(ev, v=vv), 10.0)
            obs = ic_block((Kf @ vv)[:, None], tg, 4, "all")[0, 4]
            row = []
            for perm in (np.argsort(fake.random((draws, E)), axis=1), shift_perms(E)):
                row.append(p_two_sided(ic_block(Kf @ vv[perm].T, tg, 4, "all")[:, 4], obs))
            out.append(row)
        return np.array(out)

    iid = calib(lambda g: g.normal(size=E), 30)
    pers = calib(lambda g: lfilter([1.0], [1.0, -0.9], g.normal(size=E)), 50)
    rate = lambda a: (a < 0.05).mean(axis=0)
    log(f"share of fake signals called significant at p<0.05 (plain, shift): independent {rate(iid).round(2)}, persistent AR(0.9) {rate(pers).round(2)}")
    check("plain shuffle is calibrated on independent fake signals (30 reps, share p<0.05 <= 20%)", rate(iid)[0] <= 0.20, f"{rate(iid)[0]:.2f}")
    check("plain shuffle is calibrated on persistent fake signals (50 reps, share p<0.05 <= 20%)", rate(pers)[0] <= 0.20, f"{rate(pers)[0]:.2f}")
    check("circular shift is calibrated on persistent fake signals (50 reps, share p<0.05 <= 20%)", rate(pers)[1] <= 0.20, f"{rate(pers)[1]:.2f}")
    (OUT / "calibration.json").write_text(json.dumps({"reps": int(len(pers)), "plain_rate": float(rate(pers)[0]), "shift_rate": float(rate(pers)[1]),
                                                       "iid_reps": int(len(iid)), "iid_plain_rate": float(rate(iid)[0]), "iid_shift_rate": float(rate(iid)[1]),
                                                       "persistence": "AR(1) 0.9 over the event sequence"}))

    # 6. power: a planted weak effect must be found
    Kp = build_kernel(grid2["t_ns"].to_numpy(), grid2["pos"].to_numpy(), ev, 5.0)
    sp_s = Kp @ ev["v"]
    z = (sp_s - sp_s.mean()) / sp_s.std()
    sd = np.nanstd(signed[:, 4, 4])
    planted = signed.copy()
    planted[:, 4, 4] = signed[:, 4, 4] + 0.15 * sd * z                      # a weak planted effect (R2 about 2%)
    tg2 = Targets(grid2, planted, valid)
    obs = ic_block(sp_s[:, None], tg2, 4, "all")[0, 4]
    pm = np.argsort(rng.random((300, E)), axis=1)
    p_planted = p_two_sided(ic_block(Kp @ ev["v"][pm].T, tg2, 4, "all")[:, 4], obs)
    check("shuffle test finds a planted weak effect", p_planted < 0.05, f"(IC {obs:+.3f}, p {p_planted:.3f})")
    log("SELFTEST " + ("ALL PASSED" if ok else "FAILED"))
    return ok


# ============================================================================== main
def main(argv=None):
    ap = argparse.ArgumentParser(description="Decay sweep for the weekly jets signal (own_engine cross-check).")
    ap.add_argument("--perms", type=int, default=10000, help="number of shuffles (>= 2000 for a real run)")
    ap.add_argument("--jobs", type=int, default=4, help="worker processes (owner rule: at most 6)")
    ap.add_argument("--chunk", type=int, default=250, help="shuffles ranked at once")
    ap.add_argument("--quick", action="store_true", help="200 shuffles into the quick/ sub-folder")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    lower_priority()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    out_dir = OUT / "quick" if args.quick else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    n_perm = 200 if args.quick else args.perms
    if not args.quick and n_perm < 2000:
        raise SystemExit("a real run needs at least 2000 shuffles (use --quick for a trial)")
    t0 = time.time()
    log("building decision grid and forward returns ...")
    grid, signed, valid = build_returns()
    pd.concat([grid[["date", "minute", "t_ns"]].reset_index(drop=True),
               pd.DataFrame({f"{h}_{t}": signed[:, i, j] for i, h in enumerate(HORIZONS) for j, t in enumerate(TARGETS)})], axis=1
              ).to_parquet(out_dir / "fwd_returns.parquet")
    log(f"{len(grid)} decision rows; usable rows per horizon: " + ", ".join(f"{h} {int(valid[:, i].sum())}" for i, h in enumerate(HORIZONS)))
    targets = (Targets(grid, signed, valid), Targets(grid, signed, valid, std_cols))      # rank IC, dollar-weighted correlation
    events = {s: load_source_events(s) for s in SOURCES}
    log("events: " + ", ".join(f"{s} {len(e['v'])}" for s, e in events.items()))
    tasks = [(s, lab) for s in SOURCES for lab in TAU_LABELS]
    log(f"2 x {len(tasks)} (source, tau) tasks x {n_perm} shuffles on {args.jobs} workers ...")
    cache_dir = out_dir / "chunks"
    cache_dir.mkdir(exist_ok=True)
    results = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(cached_task)(cache_dir, s, lab, events[s], grid, tg, n_perm, args.chunk, SEED + SOURCES.index(s)) for tg in targets for s, lab in tasks)
    cells, best = assemble(results[:len(tasks)], n_perm)
    usd, best_usd = count_both(*assemble(results[len(tasks):], n_perm), cells)
    hh = by_halfhour(best, grid, signed, valid, events)
    cells.to_csv(out_dir / "cells.csv", index=False)
    best.to_csv(out_dir / "best_tau.csv", index=False)
    usd.to_csv(out_dir / "cells_dollar.csv", index=False)
    best_usd.to_csv(out_dir / "best_tau_dollar.csv", index=False)
    hh.to_csv(out_dir / "by_halfhour.csv", index=False)
    minutes = (time.time() - t0) / 60
    write_report(cells, best, hh, grid, valid, n_perm, minutes, out_dir, usd, best_usd)
    log(f"done in {minutes:.1f} min: {len(cells)} cells, {int((cells.q_bh < 0.10).sum())} with q<0.10, "
        f"{int((cells.p_perm_2s < 0.05).sum())} with p<0.05; report {out_dir / 'REPORT.md'}")


if __name__ == "__main__":
    main()
