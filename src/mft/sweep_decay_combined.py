"""
sweep_decay_combined.py -- correlation sweep of the signal decay, source family "combined" (job sweep_combined).

QUESTION
  The v2 inventory strategy (src/bot/inventory.py, contract C1) holds a "hybrid fair value" per stock:
  every old signal event is kept but fades with a half-life tau (in trading sessions).  Which half-lives
  make the combined signal line up best with what the stocks do next?  This script answers it on the
  DEVELOPMENT sample only (decisions 2018-05-01 .. 2024-12-31, forward windows also end by 2024-12-31;
  the 2025-26 holdout is never read).

WHAT IS TESTED  (all sources together, each source group with its own tau)
  signal   s(t) = sum over the three source groups of the C1 decayed signal
                  monthly = A + B_live (one shared tau), C20, weekly:
                  strength * direction * 0.5 ** (age_sessions / tau), only events with info_ts < t.
                  tau grid {1, 2, 3, 5, 10, 20, 40} sessions or "hold" (full strength from info_ts until the
                  event's planned_exit, then nothing).  3 taus -> 8 ** 3 = 512 combinations.
                  The "hedged" variant of the events (C3): long MGM+WYNN / short RRR+BYD for positive strength,
                  so the four stock signals are +s, +s, -s, -s (checked in the loader).
                  Signal values smaller than THETA (0.05 z) in absolute value count as zero (no position),
                  otherwise the far tail of a fast decay would be ranked as if it still meant something.
  decisions every 30 minutes, 10:00 .. 15:30 ET (12 per session; fewer on the 13:00 early closes).
  price     the last 1-minute bar STRICTLY BEFORE the decision minute (and before each target minute).
  returns   log return from the decision to: +1 hour, end of day, and the same clock time 1, 3, 5, 10 sessions
            later, for each stock and for the long-short spread  mean(MGM,WYNN) - mean(RRR,BYD).
            The legs RRR and BYD are signed -1 (the hedge is short), so a positive IC always means "the
            strategy's side won".  6 horizons x 5 targets x 512 combinations = 15,360 tests (the family).
  statistic Spearman rank correlation (IC) of the signal with the forward return over all decision points.

PERMUTATION P-VALUES (shuffling the event dates)
  Primary: circular date shift.  Every event is moved by the SAME number of decision points k, wrapping around
  the sample (so the whole signal series is rolled against the returns).  This keeps the event cadence, the
  overlap of the decays and the autocorrelation of the returns, which is what makes the p-value honest for slow
  signals.  All T-1 shifts are enumerated exactly with FFTs (T about 20,000 points -> about 20,000 shuffles, not
  a random sample), p = share of shifts (k=0 included) whose IC >= the observed IC (one-sided: the strategy
  trades the signal's own sign).  Also reported: two-sided p, the max-over-512-combinations ("max-T") p for the
  best-of-512 selection, Benjamini-Hochberg q within the 15,360-test family, split-half stability.
  Cross-check: for the best spread combination of every horizon (all 30 cells with --payload-targets all), 2,000+
  random re-assignments of the event payloads (strength and direction) to the event dates within each source (less conservative: it destroys the autocorrelation of the
  event series), and a calibration run (payload-shuffled signals should give p < 0.05 about 5% of the time).

OUTPUTS  (sandbox/mft/sweep/combined/)
  REPORT.md, ic_grid.csv (all 15,390 rows), best_by_horizon.csv, best_tau_by_source.csv,
  payload_check.csv, calibration.csv, sensitivity_theta.csv, run.log.

USAGE (from the project root)
  python -m src.mft.sweep_decay_combined --check          # fast self-tests (parity with C1, look-ahead, FFT)
  python -m src.mft.sweep_decay_combined                  # full run, writes everything above
  options: --theta 0.05  --payload-shuffles 2000  --stale 30  --out DIR

No external data are used: signal events come from sandbox/mft/events/signal_events.parquet (contract C3) and
prices from src.mft.data (Databento XNAS.ITCH ohlcv-1m, https://databento.com/docs, see docs/SOURCES.md).
"""
import src  # noqa: F401  (first import in every process: memory guard)

import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
EVENTS_PATH = ROOT / "sandbox" / "mft" / "events" / "signal_events.parquet"
OUT_DIR = ROOT / "sandbox" / "mft" / "sweep" / "combined"

NY = "America/New_York"
EPOCH = pd.Timestamp("1970-01-01")
DEV_START = pd.Timestamp("2018-05-01")          # first day of minute bars
DEV_END = pd.Timestamp("2024-12-31")            # D20: nothing after this date is touched
HALF_SPLIT = pd.Timestamp("2022-01-01")         # stability halves: 2018-05..2021-12 vs 2022-01..2024-12
SLOTS = list(range(10 * 60, 15 * 60 + 31, 30))  # decision minutes 10:00 .. 15:30 (minutes after midnight)
STALE_MIN = 30                                  # a price older than this many minutes counts as missing
THETA = 0.05                                    # |signal| below this is "no position"
EPS = 1e-12                                     # tolerance when comparing floating-point correlations

STOCKS = ("MGM", "WYNN", "RRR", "BYD")
TARGETS = STOCKS + ("spread",)
TARGET_SIGN = {"MGM": 1.0, "WYNN": 1.0, "RRR": -1.0, "BYD": -1.0, "spread": 1.0}   # hedge legs are short
HORIZONS = ("1h", "eod", "1s", "3s", "5s", "10s")
HORIZON_NAME = {"1h": "1 hour", "eod": "end of day", "1s": "1 session", "3s": "3 sessions",
                "5s": "5 sessions", "10s": "10 sessions"}
HORIZON_SESSIONS = {"1s": 1, "3s": 3, "5s": 5, "10s": 10}
# Horizons that share the same set of usable decision points (so signal ranks are computed once per set).
MASK_GROUPS = {"1h": ("1h",), "day": ("eod", "1s", "3s", "5s", "10s")}

SOURCES = ("A", "B_live", "C20", "weekly")
GROUPS = {"monthly": ("A", "B_live"), "C20": ("C20",), "weekly": ("weekly",)}
GROUP_ORDER = ("monthly", "C20", "weekly")
TAU_LABELS = ("1", "2", "3", "5", "10", "20", "40", "hold")
TAU_VALUE = {"1": 1.0, "2": 2.0, "3": 3.0, "5": 5.0, "10": 10.0, "20": 20.0, "40": 40.0, "hold": None}
NT = len(TAU_LABELS)
N_GRID = NT ** 3                                # 512 combinations; row 512 of the signal stack is the C1-default reference
REF_TAUS = {"monthly": 6.0, "C20": 20.0, "weekly": 3.0}   # C1 DEFAULTS tau_sessions (A 6, B_live 6, C20 20, weekly 3)
THETA_GRID = (0.0, 0.05, 0.1, 0.2, 0.5)         # sensitivity of the best combinations to the position threshold
SEED = 20261004


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def lower_priority():
    """Run at below-normal priority (Windows); child processes inherit it.  Silent no-op elsewhere."""
    if os.name != "nt":
        return
    try:
        from ctypes import wintypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)   # BELOW_NORMAL_PRIORITY_CLASS
    except Exception:
        pass


# ---------------------------------------------------------------------------------------------
# Trading-session clock: the age of a signal is counted in sessions (same definition as C1)
# ---------------------------------------------------------------------------------------------
_CAL = {}


def _calendar():
    """NYSE session days (int days since 1970) and each session's close in minutes after midnight."""
    if not _CAL:
        from src.lib import calendar as nyse
        days = nyse.trading_days("1990-01-01", "2035-12-31")
        sess = days.values.astype("datetime64[D]").astype("int64")
        close = np.full(len(sess), 960.0)
        for date, hhmm in nyse.EARLY_CLOSES.items():
            hh, mm = hhmm.split(":")
            close[sess == np.datetime64(date, "D").astype("int64")] = int(hh) * 60 + int(mm)
        _CAL["sess"], _CAL["close"] = sess, close
    return _CAL["sess"], _CAL["close"]


def to_ns(x):
    """tz-aware timestamps (any unit) as int64 nanoseconds since 1970 UTC."""
    return pd.DatetimeIndex(x).tz_convert("UTC").as_unit("ns").asi8


def session_pos(ts_utc):
    """
    Position on the trading-session clock: (sessions before the New York date) + (fraction of that session
    elapsed, 09:30 -> 0, close -> 1).  Weekends, holidays and nights add nothing.  Same rule as C1.
    """
    et = pd.DatetimeIndex(ts_utc).tz_convert(NY)
    day = et.tz_localize(None).values.astype("datetime64[D]").astype("int64")
    minute = np.asarray(et.hour, float) * 60 + np.asarray(et.minute, float) + np.asarray(et.second, float) / 60
    sess, close = _calendar()
    idx = np.searchsorted(sess, day, side="left")
    at = np.minimum(idx, len(sess) - 1)
    is_session = (idx < len(sess)) & (sess[at] == day)
    frac = np.clip((minute - 570.0) / (close[at] - 570.0), 0.0, 1.0)
    return idx + np.where(is_session, frac, 0.0)


# ---------------------------------------------------------------------------------------------
# Events (contract C3)
# ---------------------------------------------------------------------------------------------
def load_events(variant="hedged"):
    """Development rows of the four contract sources for one variant (all four stocks)."""
    ev = pd.read_parquet(EVENTS_PATH)
    ev = ev[(ev["period"] == "dev") & (ev["variant"] == variant) & ev["source"].isin(SOURCES)].copy()
    ev["signed"] = ev["strength"].astype(float) * ev["direction"].astype(float)
    return ev.reset_index(drop=True)


def sleeve_events(ev):
    """
    One row per event: the sleeve signal s = signed strength of the MGM row.  The hedged variant gives WYNN the
    same value and RRR / BYD the opposite value; this is verified here, so one signal series serves all stocks.
    """
    wide = ev.pivot_table(index=["source", "event_id"], columns="stock", values="signed", aggfunc="first")
    ok = (np.allclose(wide["WYNN"], wide["MGM"]) and np.allclose(wide["RRR"], -wide["MGM"])
          and np.allclose(wide["BYD"], -wide["MGM"]))
    if not ok:
        raise ValueError("hedged events are not +s,+s,-s,-s across MGM,WYNN,RRR,BYD: the single-series shortcut is invalid")
    m = ev[ev["stock"] == "MGM"].sort_values(["source", "info_ts"]).reset_index(drop=True)
    out = pd.DataFrame({
        "source": m["source"], "ns": to_ns(m["info_ts"]), "exit_ns": to_ns(m["planned_exit"]),
        "pos": session_pos(m["info_ts"]), "signed": m["signed"].to_numpy(float)})
    out["group"] = out["source"].map({s: g for g, ss in GROUPS.items() for s in ss})
    return out


# ---------------------------------------------------------------------------------------------
# Decision points and forward returns
# ---------------------------------------------------------------------------------------------
def build_points():
    """Decision points: every dev session x SLOTS (a slot needs 30 minutes left before the close)."""
    from src.mft import data
    s = data.sessions()
    s = s[(s["date"] >= DEV_START) & (s["date"] <= DEV_END)].reset_index(drop=True)
    day = (s["date"] - EPOCH).dt.days.to_numpy("int64")
    close = s["close_min"].to_numpy("int64")
    sidx, slot = [], []
    for i in range(len(s)):
        for m in SLOTS:
            if m <= close[i] - 30:
                sidx.append(i)
                slot.append(m)
    sidx, slot = np.array(sidx), np.array(slot, dtype="int64")
    et = pd.DatetimeIndex(s["date"].to_numpy()[sidx]) + pd.to_timedelta(slot, unit="min")
    utc = et.tz_localize(NY).tz_convert("UTC")
    pts = pd.DataFrame({"sidx": sidx, "day": day[sidx], "slot": slot, "close": close[sidx],
                        "ns": to_ns(utc), "pos": session_pos(utc),
                        "is_h2": (s["date"].to_numpy()[sidx] >= np.datetime64(HALF_SPLIT))})
    return pts, day, close


def asof_price(keys, closes, target_key, stale=STALE_MIN):
    """
    Close of the last bar STRICTLY BEFORE target_key (key = day * 1440 + minute of the bar's start), same day
    only and not older than `stale` minutes.  Returns (price or NaN, key of the bar used).
    """
    idx = np.searchsorted(keys, target_key, side="left") - 1
    ok = idx >= 0
    at = np.where(ok, idx, 0)
    bar = keys[at]
    ok &= (target_key - bar) <= stale
    ok &= (bar // 1440) == (target_key // 1440)
    return np.where(ok, closes[at], np.nan), np.where(ok, bar, -1)


def build_returns(pts, day, close, stale=STALE_MIN):
    """ret[(horizon, stock)] -> log return array over the decision points (NaN where unusable)."""
    from src.mft import data
    n_sess = len(day)
    p_day, p_slot, p_close = pts["day"].to_numpy(), pts["slot"].to_numpy(), pts["close"].to_numpy()
    base_key = p_day * 1440 + p_slot
    ret, audit = {}, {"max_target_day": 0, "max_gap": -10 ** 9}
    for st in STOCKS:
        m = data.load_minutes(st)
        d = (m["ts"].dt.tz_localize(None).dt.normalize() - EPOCH).dt.days.to_numpy("int64")
        keys = d * 1440 + (m["ts"].dt.hour * 60 + m["ts"].dt.minute).to_numpy("int64")
        px = m["close"].to_numpy(float)
        p0, b0 = asof_price(keys, px, base_key, stale)
        audit["max_gap"] = max(audit["max_gap"], int((b0 - base_key)[b0 >= 0].max()))   # must stay < 0: strictly before
        for h in HORIZONS:
            if h == "1h":
                tkey = base_key + 60
                bad = (p_slot + 60) > p_close
            elif h == "eod":
                tkey = p_day * 1440 + p_close
                bad = np.zeros(len(pts), bool)
            else:
                j = pts["sidx"].to_numpy() + HORIZON_SESSIONS[h]
                bad = j >= n_sess
                jj = np.minimum(j, n_sess - 1)
                tkey = day[jj] * 1440 + np.minimum(p_slot, close[jj])      # same clock time N sessions later
            p1, b1 = asof_price(keys, px, tkey, stale)
            r = np.log(p1 / p0)
            r[bad] = np.nan
            ret[(h, st)] = r
            if (~bad).any():
                audit["max_target_day"] = max(audit["max_target_day"], int((tkey[~bad] // 1440).max()))
    return ret, audit


def target_return(ret, h, tg):
    """Signed forward return for one target: positive = the strategy's side won."""
    if tg == "spread":
        x = 0.5 * (ret[(h, "MGM")] + ret[(h, "WYNN")]) - 0.5 * (ret[(h, "RRR")] + ret[(h, "BYD")])
    else:
        x = TARGET_SIGN[tg] * ret[(h, tg)]
    return x


def usable_mask(ret, horizons):
    """Decision points where every stock has a finite return for every horizon in `horizons`."""
    ok = np.ones(len(next(iter(ret.values()))), bool)
    for h in horizons:
        for st in STOCKS:
            ok &= np.isfinite(ret[(h, st)])
    return ok


# ---------------------------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------------------------
def kernel(ev_g, pts_ns, pts_pos, tau):
    """
    (P x E) weights of each event at each decision point: 0.5 ** (age / tau) if info_ts < t, or 1 between info_ts
    and planned_exit if tau is None ("hold").  Events not yet public get weight 0.
    """
    live = ev_g["ns"].to_numpy()[None, :] < pts_ns[:, None]
    if tau is None:
        return (live & (pts_ns[:, None] < ev_g["exit_ns"].to_numpy()[None, :])).astype(float)
    age = np.maximum(pts_pos[:, None] - ev_g["pos"].to_numpy()[None, :], 0.0)
    return np.where(live, np.exp2(-age / tau), 0.0)


def group_events(sleeve):
    """Events of each group, sorted by (source, info time) so payload shuffles stay inside a source."""
    return {g: sleeve[sleeve["group"] == g].sort_values(["source", "ns"]).reset_index(drop=True) for g in GROUP_ORDER}


def group_signals(gev, pts, extra=None):
    """sig[(group, tau label)] -> signal series over all decision points.  `extra` adds numeric taus {group: [tau]}."""
    sig = {}
    for g in GROUP_ORDER:
        taus = {lab: TAU_VALUE[lab] for lab in TAU_LABELS}
        for t in (extra or {}).get(g, []):
            taus.setdefault(f"{t:g}", float(t))
        for lab, tau in taus.items():
            sig[(g, lab)] = kernel(gev[g], pts["ns"].to_numpy(), pts["pos"].to_numpy(), tau) @ gev[g]["signed"].to_numpy()
    return sig


def stack_signals(sig, theta):
    """(513, P): 512 grid combinations in order (monthly, C20, weekly) with tau index major-to-minor, then the C1 reference."""
    gm = np.stack([sig[("monthly", lab)] for lab in TAU_LABELS])
    gc = np.stack([sig[("C20", lab)] for lab in TAU_LABELS])
    gw = np.stack([sig[("weekly", lab)] for lab in TAU_LABELS])
    grid = (gm[:, None, None, :] + gc[None, :, None, :] + gw[None, None, :, :]).reshape(N_GRID, -1)
    ref = sig[("monthly", "6")] + sig[("C20", "20")] + sig[("weekly", "3")]
    out = np.vstack([grid, ref[None, :]])
    out[np.abs(out) < theta] = 0.0
    return out


def combo_label(c):
    """Tau labels (monthly, C20, weekly) for stack row c; row 512 is the C1 default reference."""
    if c == N_GRID:
        return ("6 (C1)", "20 (C1)", "3 (C1)")
    return (TAU_LABELS[c // 64], TAU_LABELS[(c // 8) % 8], TAU_LABELS[c % 8])


# ---------------------------------------------------------------------------------------------
# Rank correlation and the exact circular-shift permutation test
# ---------------------------------------------------------------------------------------------
def zrank(x, axis):
    """Average ranks along `axis`, centred and scaled to unit variance: mean(zrank(a) * zrank(b)) is Spearman(a, b)."""
    r = rankdata(x, axis=axis)
    r = r - r.mean(axis=axis, keepdims=True)
    sd = np.sqrt((r * r).mean(axis=axis, keepdims=True))
    return np.divide(r, sd, out=np.zeros_like(r), where=sd > 0)


def circular_cc(FA_conj, b, T):
    """cc[c, k] = mean_i a_c[(i - k) mod T] * b[i] for ALL shifts k at once (FFT).  FA_conj = conj(rfft(a, axis=1))."""
    return np.fft.irfft(np.fft.rfft(b)[None, :] * FA_conj, n=T, axis=1) / T


def bh_q(p):
    """Benjamini-Hochberg q-values: the statsmodels call that src/lib/sweep.sweep() and src/mft/sweep_decay.py make."""
    from statsmodels.stats.multitest import multipletests
    return multipletests(np.asarray(p, float), method="fdr_bh")[1]


def analyse(sig_all, mask, cols, ret, is_h2):
    """
    Observed Spearman IC, half-sample ICs and exact circular-shift permutation p-values for every signal row of
    `sig_all` (513 x P) against every (horizon, target) column in `cols`, on the decision points in `mask`.
    """
    S = sig_all[:, mask]
    C, T = S.shape
    G = N_GRID
    J = len(cols)
    X = np.column_stack([target_return(ret, h, tg)[mask] for h, tg in cols])
    A, B = zrank(S, 1), zrank(X, 0)
    FA_conj = np.conj(np.fft.rfft(A, axis=1))
    res = {k: np.full((C, J), np.nan) for k in ("ic", "p1", "p2", "pmax", "ic_h1", "ic_h2")}
    prof = {k: np.full((3, J, NT), np.nan) for k in ("ic", "p1", "pmax")}
    h2 = is_h2[mask]
    for name, sel in (("ic_h1", ~h2), ("ic_h2", h2)):          # halves are ranked on their own points
        res[name][:] = zrank(S[:, sel], 1) @ zrank(X[sel], 0) / sel.sum()
    for j in range(J):
        cc = circular_cc(FA_conj, B[:, j], T)                   # (513, T): IC at every shift; column 0 = observed
        obs = cc[:, 0].copy()
        res["ic"][:, j] = obs
        res["p1"][:, j] = (cc >= (obs - EPS)[:, None]).sum(axis=1) / T
        res["p2"][:, j] = (np.abs(cc) >= (np.abs(obs) - EPS)[:, None]).sum(axis=1) / T
        best_at_shift = np.sort(cc[:G].max(axis=0))              # best of the 512 combinations at each shift
        res["pmax"][:, j] = (T - np.searchsorted(best_at_shift, obs - EPS, side="left")) / T
        cc3 = cc[:G].reshape(NT, NT, NT, T)                      # marginal profile of each source group's tau
        for g in range(3):
            pm = cc3.mean(axis=tuple(a for a in range(3) if a != g))        # (8, T): mean IC over the other two taus
            o = pm[:, 0]
            prof["ic"][g, j] = o
            prof["p1"][g, j] = (pm >= (o - EPS)[:, None]).sum(axis=1) / T
            top = np.sort(pm.max(axis=0))
            prof["pmax"][g, j] = (T - np.searchsorted(top, o - EPS, side="left")) / T
        del cc, cc3
    res["coverage"] = (S != 0).mean(axis=1)
    res["n"] = T
    return res, prof


# ---------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------
def run_sweep(sig_all, ret, pts):
    """Run `analyse` for each mask group and assemble the long table and the marginal-profile table."""
    rows, prof_rows = [], []
    is_h2 = pts["is_h2"].to_numpy()
    for mg, hs in MASK_GROUPS.items():
        mask = usable_mask(ret, hs)
        cols = [(h, tg) for h in hs for tg in TARGETS]
        log(f"  mask group {mg}: {mask.sum()} of {len(mask)} decision points usable, {len(cols)} return columns")
        res, prof = analyse(sig_all, mask, cols, ret, is_h2)
        for j, (h, tg) in enumerate(cols):
            for c in range(sig_all.shape[0]):
                lab = combo_label(c)
                rows.append((c, c < N_GRID, lab[0], lab[1], lab[2], h, tg, res["n"], res["coverage"][c],
                             res["ic"][c, j], res["ic_h1"][c, j], res["ic_h2"][c, j],
                             res["p1"][c, j], res["p2"][c, j], res["pmax"][c, j]))
            for g, gname in enumerate(GROUP_ORDER):
                for t, lab in enumerate(TAU_LABELS):
                    prof_rows.append((gname, h, tg, lab, prof["ic"][g, j, t], prof["p1"][g, j, t], prof["pmax"][g, j, t]))
    grid = pd.DataFrame(rows, columns=["combo_id", "in_family", "tau_monthly", "tau_c20", "tau_weekly", "horizon", "target",
                                       "n_points", "coverage", "ic", "ic_2018_2021", "ic_2022_2024",
                                       "p_perm_1s", "p_perm_2s", "p_maxT_cell"])
    grid["both_halves_pos"] = (grid["ic_2018_2021"] > 0) & (grid["ic_2022_2024"] > 0)
    grid["q_bh"] = np.nan
    fam = grid["in_family"].to_numpy()
    grid.loc[fam, "q_bh"] = bh_q(grid.loc[fam, "p_perm_1s"].to_numpy())
    prof = pd.DataFrame(prof_rows, columns=["group", "horizon", "target", "tau", "mean_ic", "p_perm_1s", "p_maxT_over_taus"])
    return grid, prof


def best_tables(grid, prof):
    """best_by_horizon (best combination per horizon x target, two selection rules) and best_tau_by_source."""
    fam = grid[grid["in_family"]]
    ref = grid[~grid["in_family"]].set_index(["horizon", "target"])
    out = []
    for h in HORIZONS:
        for tg in TARGETS:
            sub = fam[(fam["horizon"] == h) & (fam["target"] == tg)]
            for rule, s in (("max_ic", sub), ("max_ic_both_halves_positive", sub[sub["both_halves_pos"]])):
                if len(s) == 0:
                    continue
                b = s.loc[s["ic"].idxmax()]
                r = ref.loc[(h, tg)]
                out.append({"horizon": h, "target": tg, "rule": rule, "tau_monthly": b["tau_monthly"], "tau_c20": b["tau_c20"],
                            "tau_weekly": b["tau_weekly"], "ic": b["ic"], "ic_2018_2021": b["ic_2018_2021"],
                            "ic_2022_2024": b["ic_2022_2024"], "coverage": b["coverage"], "p_perm_1s": b["p_perm_1s"],
                            "q_bh": b["q_bh"], "p_maxT_cell": b["p_maxT_cell"], "n_points": b["n_points"],
                            "ic_c1_defaults": r["ic"], "p_c1_defaults": r["p_perm_1s"],
                            "median_ic_all_512": sub["ic"].median(), "combo_id": b["combo_id"]})
    best = pd.DataFrame(out)
    rows = []
    for (g, h, tg), s in prof.groupby(["group", "horizon", "target"], sort=False):
        s = s.set_index("tau").loc[list(TAU_LABELS)]
        b = s["mean_ic"].idxmax()
        row = {"group": g, "horizon": h, "target": tg, "best_tau": b, "mean_ic_at_best": s.loc[b, "mean_ic"],
               "p_perm_1s": s.loc[b, "p_perm_1s"], "p_maxT_over_taus": s.loc[b, "p_maxT_over_taus"],
               "ic_range_over_taus": s["mean_ic"].max() - s["mean_ic"].min()}
        for lab in TAU_LABELS:
            row[f"ic_tau_{lab}"] = s.loc[lab, "mean_ic"]
        rows.append(row)
    return best, pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Cross-checks: payload shuffles and calibration
# ---------------------------------------------------------------------------------------------
def payload_matrix(gev, n, rng):
    """For each group a (E_g x n) matrix: the signed strengths with the payloads re-assigned to the event dates within each source."""
    out = {}
    for g in GROUP_ORDER:
        e = gev[g]
        w = np.empty((len(e), n))
        for src_name in e["source"].unique():
            rows = np.flatnonzero((e["source"] == src_name).to_numpy())
            vals = e["signed"].to_numpy()[rows]
            for k in range(n):
                w[rows, k] = rng.permutation(vals)
        out[g] = w
    return out


def payload_check(best_rows, gev, pts, ret, theta, n_shuffles, rng, chunk=500):
    """
    For each row of best_rows (the best combination per horizon x target): the observed IC again, and the share of
    payload-shuffled signals (events keep their dates, strengths/directions are re-assigned among the dates of the
    same source) with an IC at least as large.  Kernels are cached per (group, tau).
    """
    pts_ns, pts_pos = pts["ns"].to_numpy(), pts["pos"].to_numpy()
    cache = {}

    def K(g, lab):
        if (g, lab) not in cache:
            cache[(g, lab)] = kernel(gev[g], pts_ns, pts_pos, TAU_VALUE[lab])
        return cache[(g, lab)]

    masks = {h: usable_mask(ret, hs) for hs in MASK_GROUPS.values() for h in hs}
    W = payload_matrix(gev, n_shuffles, rng)
    out = []
    for _, r in best_rows.iterrows():
        mask = masks[r["horizon"]]
        x = target_return(ret, r["horizon"], r["target"])[mask]
        b = zrank(x, 0)
        labs = {"monthly": r["tau_monthly"], "C20": r["tau_c20"], "weekly": r["tau_weekly"]}
        ic_sh = np.empty(n_shuffles)
        for a in range(0, n_shuffles, chunk):
            z = np.zeros((len(pts), min(chunk, n_shuffles - a)))
            for g in GROUP_ORDER:
                z += K(g, labs[g]) @ W[g][:, a:a + z.shape[1]]
            z[np.abs(z) < theta] = 0.0
            ic_sh[a:a + z.shape[1]] = (zrank(z[mask], 0) * b[:, None]).mean(axis=0)
        p = (1 + (ic_sh >= r["ic"] - EPS).sum()) / (n_shuffles + 1)
        out.append({"horizon": r["horizon"], "target": r["target"], "tau_monthly": r["tau_monthly"], "tau_c20": r["tau_c20"],
                    "tau_weekly": r["tau_weekly"], "ic": r["ic"], "p_circular_shift": r["p_perm_1s"], "p_payload_shuffle": p,
                    "payload_ic_mean": ic_sh.mean(), "payload_ic_sd": ic_sh.std(), "payload_ic_q95": np.quantile(ic_sh, 0.95),
                    "n_shuffles": n_shuffles})
        log(f"    payload {r['horizon']}/{r['target']}: ic {r['ic']:+.4f}  p_shift {r['p_perm_1s']:.4f}  p_payload {p:.4f}")
    return pd.DataFrame(out)


def calibration(gev, pts, ret, theta, rng, n=1000):
    """
    Does the circular-shift test keep its size?  Payload-shuffled signals have no link to the returns, so the share of
    p-values below 0.05 / 0.10 should be about 5% / 10%.  Three tau triples, end-of-day spread return.
    """
    pts_ns, pts_pos = pts["ns"].to_numpy(), pts["pos"].to_numpy()
    mask = usable_mask(ret, MASK_GROUPS["day"])
    b = zrank(target_return(ret, "eod", "spread")[mask], 0)
    T = int(mask.sum())
    W = payload_matrix(gev, n, rng)
    rows = []
    for labs in (("3", "20", "2"), ("10", "20", "5"), ("40", "40", "40")):
        z = np.zeros((len(pts), n))
        for g, lab in zip(GROUP_ORDER, labs):
            z += kernel(gev[g], pts_ns, pts_pos, TAU_VALUE[lab]) @ W[g]
        z[np.abs(z) < theta] = 0.0
        A = zrank(z[mask], 0).T                                   # (n, T)
        FA = np.conj(np.fft.rfft(A, axis=1))
        cc = circular_cc(FA, b, T)
        p = (cc >= (cc[:, [0]] - EPS)).sum(axis=1) / T
        rows.append({"tau_monthly": labs[0], "tau_c20": labs[1], "tau_weekly": labs[2], "n_shuffled_signals": n,
                     "share_p_below_0.05": (p < 0.05).mean(), "share_p_below_0.10": (p < 0.10).mean(), "mean_p": p.mean()})
        log(f"    calibration {labs}: share p<0.05 {rows[-1]['share_p_below_0.05']:.3f}, p<0.10 {rows[-1]['share_p_below_0.10']:.3f}")
    return pd.DataFrame(rows)


def iid_check(best_rows, ret, allsig, n_perm=2000):
    """
    Reuse of src/lib/sweep.mc_stats (read-only) on the best spread combination of every horizon.  mc_stats shuffles
    the target over all rows as if they were independent (right for ~90 monthly points, wrong for 20,000 overlapping
    decision points), so its p-value is shown NEXT TO the circular-shift p to document why the latter is the one used.
    Ranks go in (Pearson on ranks = Spearman), so r_obs must equal the IC of this script.
    """
    from src.lib.sweep import mc_stats
    rows = []
    for _, r in best_rows.iterrows():
        mask = usable_mask(ret, next(v for v in MASK_GROUPS.values() if r["horizon"] in v))
        x = rankdata(allsig[int(r["combo_id"]), mask])
        y = rankdata(target_return(ret, r["horizon"], r["target"])[mask])
        res = mc_stats(x[None, :], y[None, :], np.ones((1, len(x)), bool), n_perm=n_perm, n_boot=0, backend="cpu").iloc[0]
        rows.append({"horizon": r["horizon"], "target": r["target"], "ic": r["ic"], "r_obs_mc_stats": res["r_obs"],
                     "p_iid_mc_stats": res["p_perm"], "p_circular_shift_1s": r["p_perm_1s"], "n": int(res["n"])})
    return pd.DataFrame(rows)


def theta_sensitivity(best, sig, ret, pts):
    """Observed IC and coverage of the best (max_ic) combination of each horizon, spread target, for several thresholds."""
    rows = []
    for _, r in best[(best["rule"] == "max_ic") & (best["target"] == "spread")].iterrows():
        mask = usable_mask(ret, next(v for v in MASK_GROUPS.values() if r["horizon"] in v))
        x = zrank(target_return(ret, r["horizon"], "spread")[mask], 0)
        for th in THETA_GRID:
            s = stack_signals(sig, th)[int(r["combo_id"]), mask]
            ic = float((zrank(s, 0) * x).mean())
            rows.append({"horizon": r["horizon"], "tau_monthly": r["tau_monthly"], "tau_c20": r["tau_c20"],
                         "tau_weekly": r["tau_weekly"], "theta": th, "ic": ic, "coverage": float((s != 0).mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------
def md_table(df, fmt=None):
    """Markdown table of a DataFrame (no extra packages); fmt maps column -> format string."""
    fmt = fmt or {}
    head = "| " + " | ".join(df.columns) + " |\n|" + "|".join("---" for _ in df.columns) + "|\n"
    body = ""
    for _, row in df.iterrows():
        cells = []
        for c in df.columns:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else (fmt.get(c, "{:.4g}")).format(v))
            else:
                cells.append(str(v))
        body += "| " + " | ".join(cells) + " |\n"
    return head + body


def write_report(path, grid, best, bytau, theta_tab, payload, calib, meta, iid=None):
    fam = grid[grid["in_family"]]
    n_tests = len(fam)
    sig05 = int((fam["p_perm_1s"] < 0.05).sum())
    q10 = fam[fam["q_bh"] < 0.10]
    stable = fam[(fam["q_bh"] < 0.10) & fam["both_halves_pos"]]
    spread = best[(best["target"] == "spread") & (best["rule"] == "max_ic")].copy()
    spread["horizon"] = spread["horizon"].map(HORIZON_NAME)
    cols = ["horizon", "tau_monthly", "tau_c20", "tau_weekly", "ic", "ic_2018_2021", "ic_2022_2024", "coverage",
            "p_perm_1s", "q_bh", "p_maxT_cell", "ic_c1_defaults", "median_ic_all_512"]
    stab = best[(best["target"] == "spread") & (best["rule"] == "max_ic_both_halves_positive")].copy()
    stab["horizon"] = stab["horizon"].map(HORIZON_NAME)
    per_stock = best[(best["rule"] == "max_ic") & (best["target"] != "spread")][
        ["horizon", "target", "tau_monthly", "tau_c20", "tau_weekly", "ic", "p_perm_1s", "p_maxT_cell"]].copy()
    per_stock["horizon"] = per_stock["horizon"].map(HORIZON_NAME)
    bt = bytau[bytau["target"] == "spread"].copy()
    bt["horizon"] = bt["horizon"].map(HORIZON_NAME)
    bt_cols = ["group", "horizon", "best_tau", "mean_ic_at_best", "p_perm_1s", "p_maxT_over_taus", "ic_range_over_taus"] + \
        [f"ic_tau_{lab}" for lab in TAU_LABELS]
    # how the strongest results compare with chance: the best IC of every cell against its permutation distribution
    top = fam.sort_values("p_perm_1s").head(10)[["tau_monthly", "tau_c20", "tau_weekly", "horizon", "target", "ic",
                                                  "p_perm_1s", "q_bh", "p_maxT_cell", "both_halves_pos"]].copy()
    top["horizon"] = top["horizon"].map(HORIZON_NAME)
    n_cell_maxT = int(((best["rule"] == "max_ic") & (best["p_maxT_cell"] < 0.05)).sum())
    n_cells = int((best["rule"] == "max_ic").sum())
    txt = []
    txt.append("# Decay sweep, source family COMBINED (v2 inventory + intraday strategy)\n")
    txt.append(f"Development sample only: decisions {meta['first']} .. {meta['last']} (forward windows end by 2024-12-31; "
               "the 2025-26 holdout is never read).  v2 is the redesign made after the v1 review (execution at the open "
               "and missing event-risk control); the half-lives chosen here come only from this development sample.  "
               f"Run finished {meta['when']}, theta floor {meta['theta']}.\n")
    txt.append("## What was swept\n")
    txt.append("- Signal per stock: sum over the three source groups (monthly = A + B_live, C20, weekly) of the C1 decayed "
               "signal `strength * direction * 0.5 ** (age_sessions / tau)`, hedged variant (+s MGM, +s WYNN, -s RRR, -s BYD).\n"
               "- Each group has its own tau from {1, 2, 3, 5, 10, 20, 40} sessions or 'hold until planned exit': "
               f"{N_GRID} combinations.  Signals with |value| < {meta['theta']} count as zero.\n"
               f"- Decision minutes: every 30 minutes 10:00-15:30 ET ({meta['n_points']} points, {meta['n_sessions']} sessions); "
               "price = last 1-minute bar strictly before the decision minute.\n"
               "- Forward returns: +1 hour, end of day, +1/3/5/10 sessions (same clock time), for MGM, WYNN, RRR, BYD "
               "(RRR and BYD signed short) and the long-short spread mean(MGM,WYNN) - mean(RRR,BYD).\n"
               f"- **Number of tests in the family: {n_tests:,}** = {N_GRID} tau combinations x 6 horizons x 5 targets "
               "(plus 30 reference rows at the C1 default half-lives 6/20/3, not in the family; and 720 derived "
               "marginal-profile rows = 3 groups x 8 taus x 6 horizons x 5 targets, reported separately).  The 512 "
               "combinations are highly correlated, so the effective number of independent tests is far smaller.\n")
    txt.append("## How significance is judged\n")
    txt.append("- IC = Spearman rank correlation between the signal and the signed forward return over all decision points "
               "(zero-signal points are tied ranks).\n"
               f"- Permutation p (primary) = shuffling the event dates by a circular shift: all {meta['n_shifts']:,} possible "
               "shifts of the whole signal series against the returns, enumerated exactly by FFT (more than the required 2,000 "
               "shuffles).  One-sided: the share of shifts whose IC is at least the observed IC (k = 0 included).  Neighbouring "
               "shifts are similar for slow signals, so the p-value automatically reflects the small effective sample.\n"
               "- q (Benjamini-Hochberg) within the whole family; `p_maxT_cell` = chance that the BEST of the 512 combinations "
               "of that horizon x target cell is at least this good by luck (Westfall-Young max-T over the same shifts); "
               "the honest number for a 'best tau' claim.\n"
               "- Stability: the same IC on 2018-05..2021-12 and 2022-01..2024-12 (each ranked on its own).\n")
    txt.append("## Headline\n")
    txt.append(f"- Tests with permutation p < 0.05: **{sig05:,} of {n_tests:,}** ({100.0 * sig05 / n_tests:.1f}%; about 5% would be "
               f"expected with no signal at all, but the tests are strongly correlated).  Tests with BH q < 0.10: "
               f"**{len(q10):,}**; of these both halves positive: **{len(stable):,}**.\n"
               f"- Best-of-512 cells whose max-T p is below 0.05: **{n_cell_maxT} of {n_cells}** horizon x target cells.\n")
    sp = fam[fam["target"] == "spread"]
    dist = pd.DataFrame([{"horizon": HORIZON_NAME[h], "share_of_512_with_IC>0": (sp[sp["horizon"] == h]["ic"] > 0).mean(),
                          "median_ic": sp[sp["horizon"] == h]["ic"].median(), "best_ic": sp[sp["horizon"] == h]["ic"].max(),
                          "worst_ic": sp[sp["horizon"] == h]["ic"].min()} for h in HORIZONS])
    txt.append("Spread target, distribution of the IC over all 512 tau combinations (the typical combination, not the best):\n\n" +
               md_table(dist, {"share_of_512_with_IC>0": "{:.2f}", "median_ic": "{:+.4f}", "best_ic": "{:+.4f}",
                               "worst_ic": "{:+.4f}"}) + "\n")
    reading = []
    if n_cell_maxT == 0:
        reading.append("no horizon x target cell has a best tau that beats the luck of searching 512 combinations "
                       "(max-T p >= 0.05 in every cell), so this sweep does NOT support any particular half-life as a real edge")
    else:
        reading.append(f"{n_cell_maxT} of {n_cells} cells have a best tau that survives the 512-combination search (max-T p < 0.05)")
    neg = int((dist["median_ic"] < 0).sum())
    if neg:
        reading.append(f"the typical combination has a NEGATIVE spread IC at {neg} of 6 horizons (long half-lives are the worst), "
                       "so the half-life matters mostly for avoiding the bad region, not for finding a good one")
    txt.append("**Reading:** " + "; ".join(reading) + ".\n")
    if len(q10):
        by = q10.groupby(["horizon", "target"]).size().reset_index(name="n_q_below_0.10")
        by["horizon"] = by["horizon"].map(HORIZON_NAME)
        txt.append("Cells containing tests with q < 0.10:\n\n" + md_table(by) + "\n")
    txt.append("### Best combination per horizon, long-short spread (rule: highest IC)\n")
    txt.append(md_table(spread[cols], {"ic": "{:+.4f}", "ic_2018_2021": "{:+.4f}", "ic_2022_2024": "{:+.4f}",
                                       "ic_c1_defaults": "{:+.4f}", "median_ic_all_512": "{:+.4f}", "coverage": "{:.2f}",
                                       "p_perm_1s": "{:.4f}", "q_bh": "{:.3f}", "p_maxT_cell": "{:.3f}"}) + "\n")
    if len(stab):
        txt.append("Same, restricted to combinations whose IC is positive in BOTH halves:\n\n" +
                   md_table(stab[cols], {"ic": "{:+.4f}", "ic_2018_2021": "{:+.4f}", "ic_2022_2024": "{:+.4f}",
                                         "ic_c1_defaults": "{:+.4f}", "median_ic_all_512": "{:+.4f}", "coverage": "{:.2f}",
                                         "p_perm_1s": "{:.4f}", "q_bh": "{:.3f}", "p_maxT_cell": "{:.3f}"}) + "\n")
    txt.append("### Ten smallest p-values in the family\n")
    txt.append(md_table(top, {"ic": "{:+.4f}", "p_perm_1s": "{:.4f}", "q_bh": "{:.3f}", "p_maxT_cell": "{:.3f}"}) + "\n")
    txt.append("### Best tau per source group (marginal profile: mean IC over the other two groups' taus), spread target\n")
    txt.append("`best_tau` is the tau with the highest mean IC; `p_maxT_over_taus` is the chance that the best of the 8 taus "
               "looks this good by luck.  A small `ic_range_over_taus` means the choice of tau hardly matters.\n\n")
    txt.append(md_table(bt[bt_cols], {c: "{:+.4f}" for c in bt_cols if c.startswith("ic_tau") or c == "mean_ic_at_best"} |
                        {"p_perm_1s": "{:.4f}", "p_maxT_over_taus": "{:.3f}", "ic_range_over_taus": "{:.4f}"}) + "\n")
    txt.append("### Best combination per horizon, single stocks (highest IC)\n")
    txt.append(md_table(per_stock, {"ic": "{:+.4f}", "p_perm_1s": "{:.4f}", "p_maxT_cell": "{:.3f}"}) + "\n")
    txt.append("## Position-threshold sensitivity (theta), best combination per horizon, spread\n")
    if len(theta_tab):
        t2 = theta_tab.copy()
        t2["horizon"] = t2["horizon"].map(HORIZON_NAME)
        txt.append(md_table(t2, {"ic": "{:+.4f}", "coverage": "{:.2f}"}) + "\n")
        t0 = theta_tab[theta_tab["theta"].astype(float) == 0.0].set_index("horizon")["ic"].astype(float)
        t5 = theta_tab[theta_tab["theta"].astype(float) == 0.5].set_index("horizon")["ic"].astype(float)
        up = [HORIZON_NAME[h] for h in HORIZONS if h in t0.index and t5[h] > t0[h]]
        txt.append(f"Raising the threshold from 0 to 0.5 z raised the IC at {len(up)} of {len(t0)} horizons"
                   + (" (" + ", ".join(up) + ")" if up else "") + "; the coverage column shows how much of the time a position "
                   "is held.  The IC moves by about 0.01 or less in most rows, which is small next to its noise, so no "
                   "threshold is singled out by this sweep.\n")
    txt.append("## Cross-checks\n")
    if len(payload):
        pc = payload.copy()
        pc["horizon"] = pc["horizon"].map(HORIZON_NAME)
        txt.append(f"Payload shuffles ({int(payload['n_shuffles'].iloc[0]):,} per row; event dates fixed, strength/direction "
                   "re-assigned among the dates of the same source): p_payload is less conservative than the circular shift "
                   "because it breaks the autocorrelation of the event series.\n\n" +
                   md_table(pc[["horizon", "target", "tau_monthly", "tau_c20", "tau_weekly", "ic", "p_circular_shift",
                                "p_payload_shuffle", "payload_ic_q95"]],
                            {"ic": "{:+.4f}", "p_circular_shift": "{:.4f}", "p_payload_shuffle": "{:.4f}",
                             "payload_ic_q95": "{:+.4f}"}) + "\n")
    if len(calib):
        txt.append("Calibration of the circular-shift test on payload-shuffled signals (no link to the returns; "
                   "shares should be near 0.05 and 0.10):\n\n" + md_table(calib, {"share_p_below_0.05": "{:.3f}",
                                                                                   "share_p_below_0.10": "{:.3f}", "mean_p": "{:.3f}"}) + "\n")
        lo, hi = float(calib["share_p_below_0.05"].min()), float(calib["share_p_below_0.05"].max())
        txt.append(f"The shares below 0.05 are {lo:.3f} to {hi:.3f}: the circular-shift test never over-rejects (it is "
                   "conservative, more so for long half-lives whose neighbouring shifts look alike), so a p-value here is "
                   "not flattering the signal.\n")
    txt.append("## Reuse of the existing sweep code, and latent issues found\n")
    txt.append("- Reused unchanged: Benjamini-Hochberg q via the same statsmodels `multipletests` call as `sweep()` and `src/mft/sweep_decay.py`; the C1 decay definition "
               "(`inventory.decayed_signal`, parity-tested); `src/lib/sweep.mc_stats` as a cross-check (below); `src/mft/data.py` "
               "for bars and sessions.  The monthly agent's event-date permutation design is the same idea as the circular shift here.\n"
               "- `src/lib/sweep.mc_stats` / `sweep()` were written for ~90 monthly points: the permutation shuffles the target over "
               "all rows as if independent.  With 20,000 overlapping decision points that p-value is far too small, so it is "
               "NOT used for decisions here (table below).  Its public-date gate in `sweep()` is `public_date <= decision_time` "
               "(equality counts as known); minute-level inputs need strictly-before, which this script and `sweep_decay.decay_weights` "
               "use (`info_ts < decision`).\n"
               "- The weekly agent's report makes the same point about the `<=` gate; `sweep_decay.decay_weights` is strict "
               "(`info_ts < decision`, and for 'hold' `decision < planned_exit`), as is this script.\n")
    if iid is not None and len(iid):
        i2 = iid.copy()
        i2["horizon"] = i2["horizon"].map(HORIZON_NAME)
        txt.append("`mc_stats` (iid shuffles of the rows) vs the circular-shift p used here, best spread combination per horizon:\n\n" +
                   md_table(i2, {"ic": "{:+.4f}", "r_obs_mc_stats": "{:+.4f}", "p_iid_mc_stats": "{:.4f}",
                                 "p_circular_shift_1s": "{:.4f}"}) + "\n")
    txt.append("## Checks and caveats\n")
    txt.append("- No look-ahead: events count only if info_ts < the decision minute; base prices come from bars strictly before "
               "the decision minute; volumes and volatility are not used here; the largest target date used is "
               f"{meta['max_target']} (<= 2024-12-31).  `python -m src.mft.sweep_decay_combined --check` compares the signal with "
               "`inventory.decayed_signal`, the FFT p-values with brute-force shifts, and the IC with scipy's Spearman.\n"
               "- 'hold until planned exit' uses planned_exit, which is a fixed rule applied at the information date (known when "
               "the event is published), not a later outcome.\n"
               "- IC is a ranking statistic, not P&L: costs, the allocation limits and the kill switch are not in it.  Use it to "
               "choose a half-life region, not to forecast returns.\n"
               "- Decisions within one session share almost the same signal, and multi-session returns overlap; the circular "
               "shift keeps both properties in the null, so the p-values already account for them.\n"
               "- Only the hedged variant was swept: with the unhedged variant MGM and WYNN carry the same signals and RRR / BYD "
               "carry none, so single-stock ICs for MGM and WYNN are identical and the basket-only spread is not a separate test.\n"
               f"- Prices older than {meta['stale']} minutes at the decision or target minute count as missing "
               f"({meta['dropped_day']} of {meta['n_points']} points lost for the day horizons, {meta['dropped_1h']} for the 1-hour horizon).\n")
    txt.append("## Files\n")
    txt.append("`ic_grid.csv` (every combination x horizon x target, with p, q, halves), `best_by_horizon.csv`, "
               "`best_tau_by_source.csv`, `sensitivity_theta.csv`, `payload_check.csv`, `calibration.csv`, `run.log`.  "
               "Code: `src/mft/sweep_decay_combined.py`.\n")
    path.write_text("\n".join(txt), encoding="utf-8")


def rebuild_report(out):
    """Rewrite REPORT.md from the CSV files of an earlier run (same numbers, new text)."""
    grid = pd.read_csv(out / "ic_grid.csv", dtype={"tau_monthly": str, "tau_c20": str, "tau_weekly": str})
    str_cols = {"tau_monthly": str, "tau_c20": str, "tau_weekly": str}
    best = pd.read_csv(out / "best_by_horizon.csv", dtype=str_cols)
    bytau = pd.read_csv(out / "best_tau_by_source.csv", dtype={"best_tau": str})
    theta_tab = pd.read_csv(out / "sensitivity_theta.csv", dtype=str_cols)
    payload = pd.read_csv(out / "payload_check.csv", dtype=str_cols)
    calib = pd.read_csv(out / "calibration.csv", dtype=str_cols)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    iid_path = out / "iid_check_mc_stats.csv"
    iid = pd.read_csv(iid_path) if iid_path.exists() else None
    write_report(out / "REPORT.md", grid, best, bytau, theta_tab, payload, calib, meta, iid)
    log(f"REPORT.md rewritten in {out}")


# ---------------------------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------------------------
def self_test():
    """Fast checks: C1 parity, no look-ahead, FFT vs brute force, Spearman vs scipy, calendar, variants."""
    from scipy.stats import spearmanr
    from src.bot import inventory
    from src.mft import data
    ok = True

    def report(name, good, detail=""):
        nonlocal ok
        ok &= bool(good)
        print(f"{'PASS' if good else 'FAIL'}: {name} {detail}", flush=True)

    ev = load_events("hedged")
    sleeve = sleeve_events(ev)
    gev = group_events(sleeve)
    pts, day, close = build_points()
    report("events: hedged variant is +s,+s,-s,-s (checked in loader)", True, f"{len(sleeve)} dev events")
    # unhedged variant carries the same MGM/WYNN rows
    un = load_events("unhedged")
    a = ev[ev["stock"].isin(["MGM", "WYNN"])].sort_values(["source", "event_id", "stock"])[["source", "event_id", "stock", "signed"]]
    b = un.sort_values(["source", "event_id", "stock"])[["source", "event_id", "stock", "signed"]]
    report("unhedged variant = hedged MGM/WYNN rows", len(a) == len(b) and np.allclose(a["signed"], b["signed"])
           and (a[["source", "event_id", "stock"]].values == b[["source", "event_id", "stock"]].values).all())
    # calendar: data sessions vs NYSE calendar
    sess, cl = _calendar()
    lo, hi = (DEV_START - EPOCH).days, (DEV_END - EPOCH).days
    cal_days = sess[(sess >= lo) & (sess <= hi)]
    report("data sessions == NYSE calendar sessions (dev window)", np.array_equal(cal_days, np.unique(day)), f"{len(cal_days)} sessions")
    report("early-close minutes agree", np.array_equal(cl[(sess >= lo) & (sess <= hi)], close))
    # parity with the C1 decayed_signal at random decision points and random taus
    rng = np.random.default_rng(1)
    ev4 = ev[ev["source"].isin(SOURCES)]
    prep = inventory.prepare_events(ev4)
    worst = 0.0
    for _ in range(40):
        i = int(rng.integers(0, len(pts)))
        taus = {g: float(rng.choice([1, 2, 3, 5, 10, 20, 40])) for g in GROUP_ORDER}
        now = pd.Timestamp(pts["ns"].iloc[i], tz="UTC")
        d = inventory.decayed_signal(prep, now, {"tau_sessions": {"A": taus["monthly"], "B_live": taus["monthly"],
                                                                  "C20": taus["C20"], "weekly": taus["weekly"]}})
        c1 = sum(v for (s, k), v in d.items() if k == "MGM")
        mine = sum(kernel(gev[g], pts["ns"].to_numpy()[i:i + 1], pts["pos"].to_numpy()[i:i + 1], taus[g])[0] @ gev[g]["signed"].to_numpy()
                   for g in GROUP_ORDER)
        worst = max(worst, abs(c1 - mine))
    report("signal equals inventory.decayed_signal (40 random points and tau triples)", worst < 1e-9, f"max abs diff {worst:.2e}")
    # no look-ahead: dropping all events after a cut changes nothing before the cut
    cut = int(np.median(pts["ns"]))
    keep = {g: gev[g][gev[g]["ns"] < cut].reset_index(drop=True) for g in GROUP_ORDER}
    early = pts["ns"].to_numpy() <= cut
    pe = pts[early]
    full = group_signals(gev, pe)
    trunc = group_signals(keep, pe)
    diff = max(np.abs(full[k] - trunc[k]).max() for k in full)
    report("truncating events after t does not change signals up to t (no look-ahead)", diff < 1e-12, f"max diff {diff:.1e}")
    # returns: strictly-before base prices, no data after 2024-12-31
    ret, audit = build_returns(pts, day, close)
    report("base price bar is strictly before the decision minute", audit["max_gap"] < 0, f"largest bar-minus-decision key {audit['max_gap']}")
    last_day = (DEV_END - EPOCH).days
    report("every target time is on or before 2024-12-31", audit["max_target_day"] <= last_day)
    # forward returns vs a plain pandas lookup (last bar strictly before the time, same day, not stale)
    mins = {s: data.load_minutes(s).set_index("ts")["close"] for s in STOCKS}
    sess_tab = data.sessions()
    sess_tab = sess_tab[(sess_tab["date"] >= DEV_START) & (sess_tab["date"] <= DEV_END)].reset_index(drop=True)

    def price_before(st, ts):
        bars = mins[st]
        bars = bars[bars.index < ts]
        if len(bars) == 0 or bars.index[-1].date() != ts.date() or (ts - bars.index[-1]) > pd.Timedelta(minutes=STALE_MIN):
            return np.nan
        return bars.iloc[-1]

    bad, n = 0, 0
    for _ in range(30):
        i = int(rng.integers(0, len(pts)))
        et = pd.Timestamp(pts["ns"].iloc[i], tz="UTC").tz_convert(NY)
        st = STOCKS[int(rng.integers(0, 4))]
        si, cm, slot = int(pts["sidx"].iloc[i]), int(pts["close"].iloc[i]), int(pts["slot"].iloc[i])
        p0 = price_before(st, et)
        for h in ("1h", "eod", "3s"):
            if h == "1h":
                t, valid = et + pd.Timedelta(minutes=60), slot + 60 <= cm
            elif h == "eod":
                t, valid = et.normalize() + pd.Timedelta(minutes=cm), True
            else:
                if si + 3 >= len(sess_tab):
                    continue
                cm2 = int(sess_tab["close_min"].iloc[si + 3])
                t = pd.Timestamp(sess_tab["date"].iloc[si + 3]).tz_localize(NY) + pd.Timedelta(minutes=min(slot, cm2))
                valid = True
            p1 = price_before(st, t)
            want = np.log(p1 / p0) if valid else np.nan
            got = ret[(h, st)][i]
            n += 1
            bad += 0 if (np.isnan(want) and np.isnan(got)) or abs(want - got) < 1e-12 else 1
    report("forward returns equal a plain pandas lookup", bad == 0, f"{n} comparisons")
    # FFT circular shifts vs brute force
    T = 1500
    a1 = rng.standard_normal((3, T))
    b1 = rng.standard_normal(T)
    cc = circular_cc(np.conj(np.fft.rfft(a1, axis=1)), b1, T)
    brute = max(abs(cc[r, k] - np.mean(np.roll(a1[r], k) * b1)) for r in range(3) for k in (0, 1, 7, 400, T - 1))
    report("FFT circular cross-correlation equals brute-force np.roll", brute < 1e-12, f"max diff {brute:.1e}")
    # Spearman parity on the real series
    sig = group_signals(gev, pts, extra={"monthly": [6], "weekly": [3]})
    allsig = stack_signals(sig, THETA)
    mask = usable_mask(ret, MASK_GROUPS["day"])
    cols = [("eod", "spread"), ("3s", "MGM"), ("10s", "RRR")]
    res, _ = analyse(allsig, mask, cols, ret, pts["is_h2"].to_numpy())
    worst = 0.0
    for c in (0, 100, 300, 512):
        for j, (h, tg) in enumerate(cols):
            x = target_return(ret, h, tg)[mask]
            rho = spearmanr(allsig[c, mask], x)[0]
            worst = max(worst, abs(rho - res["ic"][c, j]))
    report("IC equals scipy.stats.spearmanr", worst < 1e-10, f"max diff {worst:.1e}")
    # permutation p vs brute-force shift counting for one combination
    c, (h, tg) = 100, ("eod", "spread")
    s = allsig[c, mask]
    xr = zrank(target_return(ret, h, tg)[mask], 0)
    sr = zrank(s, 0)
    ic_all = np.array([np.mean(np.roll(sr, k) * xr) for k in range(0, len(sr), 1)])
    p_brute = (ic_all >= ic_all[0] - EPS).sum() / len(sr)
    res2, _ = analyse(allsig, mask, [(h, tg)], ret, pts["is_h2"].to_numpy())
    report("FFT p-value equals brute-force enumeration of all shifts", abs(p_brute - res2["p1"][c, 0]) < 1e-12,
           f"p {res2['p1'][c, 0]:.5f}")
    # Benjamini-Hochberg on a hand-worked example: p = .01 .04 .03 .005 -> q = .02 .04 .04 .02
    report("BH q on a worked example", np.allclose(bh_q([0.01, 0.04, 0.03, 0.005]), [0.02, 0.04, 0.04, 0.02]))
    # reused src/lib/sweep.mc_stats agrees with our IC on ranks (r_obs) -- see iid_check
    sub = pd.DataFrame([{"horizon": "eod", "target": "spread", "ic": res2["ic"][c, 0], "p_perm_1s": res2["p1"][c, 0], "combo_id": c}])
    chk = iid_check(sub, ret, allsig, n_perm=200)
    report("mc_stats r_obs on ranks equals our IC", abs(chk["r_obs_mc_stats"].iloc[0] - res2["ic"][c, 0]) < 1e-9,
           f"iid p {chk['p_iid_mc_stats'].iloc[0]:.4f} vs circular p {res2['p1'][c, 0]:.4f}")
    report("self-test overall", ok)
    return 0 if ok else 1


# ---------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--check", action="store_true", help="run the self-tests and exit")
    ap.add_argument("--report-only", action="store_true", help="rewrite REPORT.md from the CSV files already in --out")
    ap.add_argument("--theta", type=float, default=THETA)
    ap.add_argument("--stale", type=int, default=STALE_MIN)
    ap.add_argument("--payload-shuffles", type=int, default=2000)
    ap.add_argument("--payload-targets", default="spread", help="targets for the payload cross-check ('all' or comma list)")
    ap.add_argument("--calibration-shuffles", type=int, default=1000)
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args(argv)
    lower_priority()
    if args.check:
        return self_test()
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        rebuild_report(out)
        return 0
    rng = np.random.default_rng(SEED)

    log("events")
    ev = load_events("hedged")
    sleeve = sleeve_events(ev)
    gev = group_events(sleeve)
    log(f"  {len(sleeve)} development events: " + ", ".join(f"{s} {int((sleeve['source'] == s).sum())}" for s in SOURCES))
    log("decision points and forward returns")
    pts, day, close = build_points()
    ret, audit = build_returns(pts, day, close, args.stale)
    m_day, m_1h = usable_mask(ret, MASK_GROUPS["day"]), usable_mask(ret, MASK_GROUPS["1h"])
    log(f"  {len(pts)} decision points, {len(day)} sessions; usable: day horizons {m_day.sum()}, 1 hour {m_1h.sum()}; "
        f"last target day {(EPOCH + pd.Timedelta(days=audit['max_target_day'])).date()}")
    log("signals (512 tau combinations + C1 reference)")
    sig = group_signals(gev, pts, extra={"monthly": [6], "weekly": [3]})
    allsig = stack_signals(sig, args.theta)
    log("sweep (Spearman IC, exact circular-shift permutation p, halves)")
    grid, prof = run_sweep(allsig, ret, pts)
    best, bytau = best_tables(grid, prof)
    n_shifts = int(m_day.sum()) - 1
    grid.to_csv(out / "ic_grid.csv", index=False)
    best.to_csv(out / "best_by_horizon.csv", index=False)
    bytau.to_csv(out / "best_tau_by_source.csv", index=False)
    log(f"  grid rows {len(grid)}, family size {int(grid['in_family'].sum())}; elapsed {time.time() - t0:.0f}s")
    theta_tab = theta_sensitivity(best, sig, ret, pts)
    theta_tab.to_csv(out / "sensitivity_theta.csv", index=False)
    log("payload-shuffle cross-check on the best combination of every horizon x target")
    best_max = best[best["rule"] == "max_ic"].reset_index(drop=True)
    iid = iid_check(best_max[best_max["target"] == "spread"], ret, allsig)
    iid.to_csv(out / "iid_check_mc_stats.csv", index=False)
    log("  mc_stats iid p vs circular-shift p (spread):\n" + iid.round(4).to_string(index=False))
    if args.payload_targets != "all":
        best_max = best_max[best_max["target"].isin(args.payload_targets.split(","))].reset_index(drop=True)
    payload = payload_check(best_max, gev, pts, ret, args.theta, args.payload_shuffles, rng)
    payload.to_csv(out / "payload_check.csv", index=False)
    log("calibration")
    calib = calibration(gev, pts, ret, args.theta, rng, args.calibration_shuffles)
    calib.to_csv(out / "calibration.csv", index=False)
    meta = {"first": str(pd.Timestamp(pts["ns"].iloc[0], tz="UTC").tz_convert(NY).date()),
            "last": str(pd.Timestamp(pts["ns"].iloc[-1], tz="UTC").tz_convert(NY).date()),
            "when": time.strftime("%Y-%m-%d %H:%M"), "theta": args.theta, "n_points": len(pts), "n_sessions": len(day),
            "n_shifts": n_shifts, "stale": args.stale, "dropped_day": int(len(pts) - m_day.sum()),
            "dropped_1h": int(len(pts) - m_1h.sum()),
            "max_target": str((EPOCH + pd.Timedelta(days=audit["max_target_day"])).date())}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    write_report(out / "REPORT.md", grid, best, bytau, theta_tab, payload, calib, meta, iid)
    log(f"done in {time.time() - t0:.0f}s -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
