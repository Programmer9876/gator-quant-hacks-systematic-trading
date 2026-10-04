"""
robust_gpu.py -- GPU robustness layer on the per-config daily P&L / lot caches of the sizing search (D59) and the
bracket test (D61).  Decision D62.  It REPORTS next to the pick; it never changes the pick (the pick rule is D60).

WHAT IT COMPUTES (dev window only, 2018-05-01 .. 2024-12-31; the 2025-26 holdout is never read)
  1. boot_metrics  stationary block bootstrap (Politis & Romano 1994; geometric block lengths, mean 10 days, 10,000
                   resamples, the SAME resample indices for every config so cross-config comparisons are paired):
                   point value and 5% / 95% bootstrap interval of mean daily P&L, annualised Sharpe, max drawdown and
                   -- when the closed lots are given -- expectancy (bps of entry notional) and profit factor,
                   resampled BY EXIT DAY with the same day indices.
  2. spa_test      Hansen (2005) Superior Predictive Ability test: "is the best of all N configs better than the
                   benchmark (zero, or a P&L vector such as the fixed-$100k reference)?"  Studentised statistic, the
                   consistent re-centring (p_consistent) plus the lower and upper p-values.
  3. pbo_matrix    Probability of Backtest Overfitting (CSCV) through src.lib.overfit.pbo (C++ with python fallback).
  4. run_on_cache  loads sandbox/mft/sizing/cache or sandbox/mft/bracket/ style caches, aligns days, writes
                   robust_metrics.csv, spa.csv, pbo.csv (+ pbo_lambdas.csv) and REPORT.md.

BACKEND AND PARITY
  backend='auto' uses CuPy when src.lib.sweep._gpu() finds a working GPU, else NumPy; 'cpu' / 'gpu' force one.
  Exact parity by construction: the resample indices are ALWAYS drawn on the CPU with NumPy's Generator (one fixed
  SeedSequence([seed, block]) per block of 250 replications, so a replication's indices do not depend on n_reps or on
  the chunk size) and moved to the GPU as integers.  Everything after that is plain float64 array code (take,
  sum, einsum, cumsum, matmul, bincount); the small final statistics (quantiles, studentisation, p-values) are done
  on the CPU from the arrays the device returns.  CPU and GPU therefore differ only by float64 summation order
  (about 1e-15 relative).
  The GPU work is chunked over replications with src.lib.sweep._gpu_chunk_size so a chunk fits the card (4 GB
  Quadro P1000 here) and the CuPy memory pool is freed between chunks (_gpu_free_pool); an out-of-memory error halves
  the chunk and retries the same replications (same numbers).  CuPy has no maximum.accumulate, so the running peak of
  the drawdown uses a log2(T)-step doubling scan made of plain xp.maximum calls (same result as the NumPy one).

EXPECTED INPUT FORMAT of run_on_cache (the same pair of files for the sizing cache and the bracket cache)
    <cache_dir>/<name>.parquet        daily file, one row per day the config has a P&L:  date, pnl     (extra columns ignored)
                                      optional column cfg_json (the sizing cache has it) gives a readable label
    <cache_dir>/<name>.lots.parquet   OPTIONAL closed lots:  pnl, notional, exit_date (or exit_day)
  Missing day for a config = 0 P&L (flat that day).  The common calendar is the union of all configs' dates inside
  the dev window.  If a bracket cache is written in another shape, write a 10-line adapter that returns
  (daily DataFrame dates x configs, {config: lots DataFrame}) and call run_on_matrix(); load_wide_csv() reads a wide
  'date,c000,c001,...' csv such as sandbox/mft/backtest/grid_daily_pnl.csv.

CLI (project root)
    python -m src.lib.robust_gpu run   --cache-dir sandbox/mft/sizing/cache --out-dir sandbox/mft/sizing/robust
    python -m src.lib.robust_gpu bench --configs 400 --days 1400 --reps 10000
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import os
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd

if __name__ == "__main__" and __package__ in (None, ""):          # `python src/lib/robust_gpu.py` from anywhere
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import src  # noqa: F401,E402  (always first: puts this process under the memory cap)
from src.lib import overfit as _overfit  # noqa: E402
from src.lib import sweep as _sw  # noqa: E402

PERIODS = 252
DEV_START, DEV_END = "2018-05-01", "2024-12-31"        # decision D20; the holdout is never read
GEN_BLOCK = 250                                         # replications per independently seeded index block
GPU_BUDGET_BYTES = 1_200_000_000                        # device working set per chunk (card has ~3.5 GB free of 4)
CPU_BUDGET_BYTES = 500_000_000                          # host working set per chunk (laptop has little free RAM)


# ===================================================================================================
# backend
# ===================================================================================================
def _resolve(backend: str):
    """-> (xp module, 'gpu' | 'cpu')."""
    if backend not in ("auto", "cpu", "gpu"):
        raise ValueError("backend must be 'auto', 'cpu' or 'gpu'")
    if backend == "cpu":
        return np, "cpu"
    cp = _sw._gpu()
    if cp is None:
        if backend == "gpu":
            raise RuntimeError("backend='gpu' but CuPy / a working CUDA device is not available")
        return np, "cpu"
    return cp, "gpu"


def _to_cpu(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _free(xp) -> None:
    if xp is not np:
        _sw._gpu_free_pool(xp)


def _is_oom(exc: BaseException) -> bool:
    try:
        return bool(_sw._is_gpu_oom(exc))
    except Exception:
        return "out of memory" in str(exc).lower()


def _chunk_reps(n_cfg: int, T: int, budget: int, itemsize: int = 8) -> int:
    """Replications per chunk when each replication holds an (N configs x T days) block of `itemsize`-byte numbers.
    Reuses src.lib.sweep._gpu_chunk_size (it assumes float32 and 6 buffers = 24 bytes per element; the drawdown
    kernel below needs 3 float64 buffers = also 24 bytes per element, so the budget is passed through unchanged)."""
    scale = itemsize * 3 / 24.0
    return max(1, int(_sw._gpu_chunk_size(n_cfg, T, int(budget / scale))))


# ===================================================================================================
# stationary bootstrap indices
# ===================================================================================================
def _stationary_block(T: int, mean_block: float, seed: int, b: int) -> np.ndarray:
    """GEN_BLOCK replications of Politis-Romano indices, drawn from SeedSequence([seed, b]) (CPU, NumPy)."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(b)]))
    restart = rng.random((GEN_BLOCK, T)) < (1.0 / mean_block)       # a new block starts here (geometric lengths)
    restart[:, 0] = True
    starts = rng.integers(0, T, size=(GEN_BLOCK, T))
    ar = np.arange(T)
    last = np.maximum.accumulate(np.where(restart, ar, 0), axis=1)  # position of the most recent block start
    base = np.take_along_axis(starts, last, axis=1)
    return ((base + ar - last) % T).astype(np.int32)                # circular continuation inside a block


def _index_range(T: int, mean_block: float, seed: int, r0: int, r1: int) -> np.ndarray:
    """Replications r0..r1-1 (CPU int32 array); replication r always comes from block r // GEN_BLOCK, row r % GEN_BLOCK."""
    parts = []
    for b in range(r0 // GEN_BLOCK, (r1 - 1) // GEN_BLOCK + 1):
        blk = _stationary_block(T, mean_block, seed, b)
        lo = max(r0, b * GEN_BLOCK) - b * GEN_BLOCK
        hi = min(r1, (b + 1) * GEN_BLOCK) - b * GEN_BLOCK
        parts.append(blk[lo:hi])
    return np.concatenate(parts, axis=0)


def stationary_indices(T: int, mean_block: float, n_reps: int, seed: int, xp=np):
    """Politis-Romano (1994) stationary bootstrap: an (n_reps x T) int array of day positions.  Each replication
    starts at a uniform day; at every next step it continues to the next day (circularly) with probability
    1 - 1/mean_block and otherwise jumps to a fresh uniform day, so block lengths are geometric with mean
    `mean_block`.  Always drawn on the CPU (exact CPU/GPU parity) and moved to `xp` (np or cupy)."""
    if T < 2 or n_reps < 1 or mean_block < 1:
        raise ValueError("stationary_indices: need T >= 2, n_reps >= 1, mean_block >= 1")
    idx = _index_range(T, float(mean_block), seed, 0, n_reps)
    return idx if xp is np else xp.asarray(idx)


# ===================================================================================================
# helpers: input shaping
# ===================================================================================================
def _as_matrix(daily, names=None):
    """-> (float64 T x N array, column names list, day index or None)."""
    if isinstance(daily, pd.DataFrame):
        X = daily.to_numpy(dtype=float)
        cols = [str(c) for c in daily.columns]
        days = pd.Index(daily.index)
    else:
        X = np.asarray(daily, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        cols = [str(c) for c in names] if names is not None else [f"c{j:03d}" for j in range(X.shape[1])]
        days = None
    if X.ndim != 2:
        raise ValueError("daily_pnl_matrix must be 2-D (T days x N configs)")
    if not np.isfinite(X).all():
        raise ValueError("daily_pnl_matrix has NaN/inf: fill missing days with 0 before calling")
    if names is not None and isinstance(daily, pd.DataFrame):
        cols = [str(c) for c in names]
    return np.ascontiguousarray(X), cols, days


def _day_positions(exit_day, days: Optional[pd.Index], T: int) -> np.ndarray:
    """Map a lot's exit day to its row in the daily matrix (-1 if outside it)."""
    ed = pd.Series(exit_day)
    if days is None or pd.api.types.is_integer_dtype(ed):
        pos = ed.to_numpy(dtype=np.int64)
        return np.where((pos >= 0) & (pos < T), pos, -1)
    dt = pd.to_datetime(ed).dt.normalize()
    return pd.DatetimeIndex(days).normalize().get_indexer(dt)


def _lot_matrices(lots_by_config, cols, days, T):
    """-> (M of shape T x 4N = [pnl | notional | wins | losses] summed by exit day, has_lots bool N)."""
    N = len(cols)
    M = np.zeros((T, 4 * N))
    has = np.zeros(N, bool)
    if not lots_by_config:
        return M, has
    for key, lots in lots_by_config.items():
        j = cols.index(str(key)) if str(key) in cols else (int(key) if isinstance(key, (int, np.integer)) and 0 <= int(key) < N else None)
        if j is None or lots is None or len(lots) == 0:
            continue
        if not isinstance(lots, pd.DataFrame):
            lots = pd.DataFrame(lots, columns=["pnl", "notional", "exit_day"])
        ecol = "exit_date" if "exit_date" in lots.columns else "exit_day"
        pnl = lots["pnl"].to_numpy(float)
        notional = lots["notional"].to_numpy(float)
        pos = _day_positions(lots[ecol], days, T)
        ok = np.isfinite(pnl) & np.isfinite(notional) & (notional > 0) & (pos >= 0)
        pnl, notional, pos = pnl[ok], notional[ok], pos[ok]
        has[j] = True
        M[:, j] = np.bincount(pos, weights=pnl, minlength=T)
        M[:, N + j] = np.bincount(pos, weights=notional, minlength=T)
        M[:, 2 * N + j] = np.bincount(pos, weights=np.where(pnl > 0, pnl, 0.0), minlength=T)
        M[:, 3 * N + j] = np.bincount(pos, weights=np.where(pnl < 0, -pnl, 0.0), minlength=T)
    return M, has


def _ratio(num, den, scale=1.0):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0) * scale, np.nan)


def _pf(wins, losses):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(losses > 0, wins / np.where(losses > 0, losses, 1.0), np.where(wins > 0, np.inf, np.nan))


def _sharpe_from_sums(s1, s2, T, periods=PERIODS):
    mean = s1 / T
    var = np.maximum((s2 - T * mean * mean) / (T - 1), 0.0)
    sd = np.sqrt(var)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sd > 1e-12, mean / np.where(sd > 1e-12, sd, 1.0) * math.sqrt(periods), np.nan)


def _max_dd_cpu_point(X):
    """Max drawdown (negative USD) of cumulative P&L from 0, per column of the T x N matrix."""
    c = np.cumsum(X, axis=0)
    peak = np.maximum(np.maximum.accumulate(c, axis=0), 0.0)
    return np.minimum((c - peak).min(axis=0), 0.0)


def _cummax_last(xp, a):
    """Running maximum along the last axis, in place.  NumPy: maximum.accumulate.  CuPy (no accumulate for maximum):
    Hillis-Steele doubling scan with plain xp.maximum -- after the step with offset k every element holds the max of
    the k*2 elements ending at it, so ceil(log2 T) steps give the exact running max."""
    if xp is np:
        np.maximum.accumulate(a, axis=-1, out=a)
        return a
    n = a.shape[-1]
    k = 1
    while k < n:
        a[..., k:] = xp.maximum(a[..., k:], a[..., :-k])
        k *= 2
    return a


# ===================================================================================================
# 1. bootstrap metrics
# ===================================================================================================
def _run_chunks(T, mean_block, seed, n_reps, chunk0, xp, fn, free=True):
    """Call fn(idx_device, r0, r1) over consecutive replication chunks; on a GPU out-of-memory halve the chunk and
    redo the SAME replications (identical numbers).  Frees the CuPy pool between chunks."""
    r0, chunk = 0, max(1, min(chunk0, n_reps))
    while r0 < n_reps:
        r1 = min(n_reps, r0 + chunk)
        try:
            idx = _index_range(T, float(mean_block), seed, r0, r1)
            fn(idx if xp is np else xp.asarray(idx), r0, r1)
        except Exception as exc:                       # noqa: BLE001
            if xp is not np and _is_oom(exc) and chunk > 1:
                _free(xp)
                chunk = max(1, chunk // 2)
                continue
            raise
        if free:
            _free(xp)
        r0 = r1


def boot_metrics(daily_pnl_matrix, lots_by_config=None, n_reps: int = 10_000, mean_block: float = 10, seed: int = 0,
                 backend: str = "auto", ci=(0.05, 0.95), names=None, budget_bytes: Optional[int] = None,
                 periods: int = PERIODS) -> pd.DataFrame:
    """Stationary-bootstrap robustness of every config.

    daily_pnl_matrix  T days x N configs (DataFrame with a date index, or an array).  No NaN (missing day = 0).
    lots_by_config    optional {config name (or column number): DataFrame[pnl, notional, exit_date|exit_day]}; with a
                      date-indexed DataFrame exit days are dates, with a plain array they are integer day positions.
                      Lots whose exit day is outside the matrix are dropped.  Resampled by exit day with the SAME
                      day indices as the daily series: expectancy = sum pnl / sum notional x 1e4, profit factor =
                      sum of winning lot pnl / sum of losing lot pnl, both of the resampled days.
    Returns one row per config: <metric> (point value on the real data), <metric>_lo / <metric>_hi (the ci quantiles
    of the bootstrap distribution) for mean_pnl, sharpe, max_dd (negative USD, 'lo' = the deeper drawdown),
    expectancy_bps, profit_factor.  DataFrame.attrs carries backend, n_reps, mean_block, seed, n_days.
    """
    X, cols, days = _as_matrix(daily_pnl_matrix, names)
    T, N = X.shape
    if T < 20:
        raise ValueError("boot_metrics: need at least 20 days")
    xp, used = _resolve(backend)
    budget = budget_bytes or (GPU_BUDGET_BYTES if used == "gpu" else CPU_BUDGET_BYTES)
    chunk0 = _chunk_reps(N, T, budget)
    M, has = _lot_matrices(lots_by_config, cols, days, T)
    any_lots = bool(has.any())

    PT = xp.asarray(np.ascontiguousarray(X.T))                      # N x T
    Mx = xp.asarray(M) if any_lots else None
    s1 = np.empty((n_reps, N)); s2 = np.empty((n_reps, N)); dd = np.empty((n_reps, N))
    lot_sums = np.empty((n_reps, 4 * N)) if any_lots else None

    def work(idx, r0, r1):
        R = r1 - r0
        G = xp.take(PT, idx, axis=1)                                # N x R x T   (one gather, shared by all metrics)
        s1[r0:r1] = _to_cpu(G.sum(axis=2)).T
        s2[r0:r1] = _to_cpu(xp.einsum("nrt,nrt->nr", G, G)).T
        xp.cumsum(G, axis=2, out=G)                                 # cumulative P&L curve, in place
        peak = G.copy()
        _cummax_last(xp, peak)
        xp.maximum(peak, 0.0, out=peak)                             # the curve starts at 0
        xp.subtract(G, peak, out=peak)
        dd[r0:r1] = np.minimum(_to_cpu(peak.min(axis=2)).T, 0.0)
        del G, peak
        if any_lots:                                                # counts matrix: how often each day is drawn
            flat = (idx.astype(xp.int64) + xp.arange(R, dtype=xp.int64)[:, None] * T).ravel()
            C = xp.bincount(flat, minlength=R * T).reshape(R, T).astype(xp.float64)
            lot_sums[r0:r1] = _to_cpu(C @ Mx)

    _run_chunks(T, mean_block, seed, n_reps, chunk0, xp, work)

    mean_b = s1 / T
    sharpe_b = _sharpe_from_sums(s1, s2, T, periods)
    out = {}
    lo_q, hi_q = ci

    def put(name, point, boot):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            q = np.nanquantile(boot, [lo_q, hi_q], axis=0)
        out[name], out[name + "_lo"], out[name + "_hi"] = point, q[0], q[1]

    put("mean_pnl", X.mean(axis=0), mean_b)
    put("sharpe", _sharpe_from_sums(X.sum(axis=0), (X * X).sum(axis=0), T, periods), sharpe_b)
    put("max_dd", _max_dd_cpu_point(X), dd)
    if any_lots:
        P0 = M.sum(axis=0)
        e_pt = _ratio(P0[:N], P0[N:2 * N], 1e4)
        f_pt = _pf(P0[2 * N:3 * N], P0[3 * N:])
        e_b = _ratio(lot_sums[:, :N], lot_sums[:, N:2 * N], 1e4)
        f_b = _pf(lot_sums[:, 2 * N:3 * N], lot_sums[:, 3 * N:])
        put("expectancy_bps", np.where(has, e_pt, np.nan), np.where(has, e_b, np.nan))
        put("profit_factor", np.where(has, f_pt, np.nan), np.where(has, f_b, np.nan))
    df = pd.DataFrame(out, index=pd.Index(cols, name="config"))
    df.attrs.update(backend=used, n_reps=n_reps, mean_block=mean_block, seed=seed, n_days=T)
    return df


# ===================================================================================================
# 2. Hansen (2005) SPA test
# ===================================================================================================
@dataclass
class SpaResult:
    t_spa: float                 # studentised statistic max(0, max_k sqrt(n) dbar_k / omega_k)
    p_consistent: float          # Hansen's consistent p-value (the one to report)
    p_lower: float               # lower bound p (poor models keep their negative mean)
    p_upper: float               # upper bound p (every model re-centred to 0, like White's reality check)
    best_index: int
    best_name: str
    n_models: int
    n_days: int
    n_reps: int
    mean_block: float
    backend: str
    detail: pd.DataFrame = field(repr=False, default=None)   # per config: dbar, omega, t_stat

    @property
    def p_value(self) -> float:
        return self.p_consistent

    def as_dict(self) -> dict:
        d = {k: getattr(self, k) for k in ("t_spa", "p_consistent", "p_lower", "p_upper", "best_index", "best_name",
                                           "n_models", "n_days", "n_reps", "mean_block", "backend")}
        return d


def spa_test(daily_pnl_matrix, benchmark="zero", n_reps: int = 10_000, mean_block: float = 10, seed: int = 0,
             backend: str = "auto", names=None, budget_bytes: Optional[int] = None) -> SpaResult:
    """Hansen (2005) SPA test.  H0: no config has a higher mean daily P&L than the benchmark.

    d_{t,k} = pnl_{t,k} - benchmark_t (positive = better than the benchmark); benchmark 'zero' or a T-vector.
    Statistic: T = max(0, max_k sqrt(n) dbar_k / omega_k), omega_k^2 = bootstrap variance of sqrt(n) dbar*_k
    (stationary bootstrap, shared indices).  The null distribution re-centres the bootstrap means at mu_k:
        consistent  mu_k = dbar_k if sqrt(n) dbar_k / omega_k <= -sqrt(2 log log n) else 0     (p_consistent)
        lower       mu_k = min(dbar_k, 0)                                                      (p_lower, smallest)
        upper       mu_k = 0                                                                   (p_upper, largest)
    p = share of bootstrap maxima max(0, max_k sqrt(n)(dbar*_k - dbar_k + mu_k)/omega_k) at or above T
    (>= so that T = 0, i.e. no config beats the benchmark, gives p = 1 rather than 0).
    Size (measured, 50 iid null configs, mean block 10, 5% level): about 6.5% rejections at T = 1400 days, about 10% at
    T = 500 -- the bootstrap-variance studentisation is mildly liberal in short samples, so read p-values from short
    samples (under ~3 years) as optimistic.
    A config with omega_k = 0 (identical to the benchmark) contributes a statistic of 0.
    """
    X, cols, _days = _as_matrix(daily_pnl_matrix, names)
    T, N = X.shape
    if T < 20:
        raise ValueError("spa_test: need at least 20 days")
    if isinstance(benchmark, str):
        if benchmark != "zero":
            raise ValueError("benchmark must be 'zero' or a T-vector")
        bvec = np.zeros(T)
    else:
        bvec = np.asarray(benchmark, dtype=float).ravel()
        if bvec.shape[0] != T or not np.isfinite(bvec).all():
            raise ValueError("benchmark vector must have T finite values")
    D = np.ascontiguousarray(X - bvec[:, None])
    xp, used = _resolve(backend)
    budget = budget_bytes or (GPU_BUDGET_BYTES if used == "gpu" else CPU_BUDGET_BYTES)
    chunk0 = max(1, min(4000, int(budget // (T * 8 * 4))))          # counts matrix R x T float64 + temporaries
    Dx = xp.asarray(D)
    dstar = np.empty((n_reps, N))

    def work(idx, r0, r1):
        R = r1 - r0
        flat = (idx.astype(xp.int64) + xp.arange(R, dtype=xp.int64)[:, None] * T).ravel()
        C = xp.bincount(flat, minlength=R * T).reshape(R, T).astype(xp.float64)
        dstar[r0:r1] = _to_cpu(C @ Dx) / T

    _run_chunks(T, mean_block, seed, n_reps, chunk0, xp, work)

    n = T
    dbar = D.mean(axis=0)
    sq = math.sqrt(n)
    omega = sq * dstar.std(axis=0)                                   # ddof 0
    pos = omega > 1e-14 * max(1.0, float(np.abs(D).max()))
    om = np.where(pos, omega, 1.0)
    t_k = np.where(pos, sq * dbar / om, 0.0)
    t_obs = float(max(0.0, t_k.max()))
    thr = math.sqrt(2.0 * math.log(math.log(n)))
    mus = {"consistent": np.where(t_k <= -thr, dbar, 0.0),
           "lower": np.minimum(dbar, 0.0),
           "upper": np.zeros(N)}
    pvals = {}
    for key, mu in mus.items():
        Z = np.where(pos, sq * (dstar - dbar + mu) / om, 0.0)
        tstar = np.maximum(Z.max(axis=1), 0.0)
        pvals[key] = float((tstar >= t_obs).mean())
    best = int(np.argmax(t_k))
    detail = pd.DataFrame({"config": cols, "dbar": dbar, "omega": omega, "t_stat": t_k})
    return SpaResult(t_spa=t_obs, p_consistent=pvals["consistent"], p_lower=pvals["lower"], p_upper=pvals["upper"],
                     best_index=best, best_name=cols[best], n_models=N, n_days=T, n_reps=n_reps,
                     mean_block=mean_block, backend=used, detail=detail)


# ===================================================================================================
# 3. PBO
# ===================================================================================================
def pbo_matrix(daily_pnl_matrix, S: int = 16, backend: str = "auto") -> dict:
    """Probability of Backtest Overfitting (CSCV, S blocks) of the T x N matrix, via src.lib.overfit.pbo.
    `backend` here is overfit's ('auto' = C++ if built, else python).  Returns {pbo, lambdas, S, n_configs, n_days, backend}."""
    X, _cols, _ = _as_matrix(daily_pnl_matrix)
    if X.shape[0] < S:
        raise ValueError(f"pbo_matrix: need at least S={S} days")
    if X.shape[1] < 2:
        raise ValueError("pbo_matrix: need at least 2 configs")
    r = _overfit.pbo(X, S=S, backend="auto" if backend in ("auto", "cpu", "gpu") else backend)
    return {"pbo": float(r.pbo), "lambdas": np.asarray(r.lambdas), "S": S, "n_configs": X.shape[1],
            "n_days": X.shape[0], "backend": r.backend}


# ===================================================================================================
# 4. caches -> reports
# ===================================================================================================
def _cfg_label(cfg_json: str, stem: str) -> str:
    """Readable label from a sizing-cache cfg_json (same text as sizing_core.label), else the file stem."""
    try:
        cfg = json.loads(cfg_json)
        ex = "".join(n for n, k in (("E1", "e1"), ("E2", "e2"), ("E3", "e3")) if cfg.get(k)) or "noE"
        if cfg.get("kind") == "fixed":
            return f"fixed ${cfg['base_usd'] / 1e3:g}k|{ex}|k{cfg.get('k_stop', 0):g}"
        if cfg.get("kind") == "adv":
            return (f"b={cfg['b'] * 100:g}%|W={cfg['W']}|tier={cfg['tier'] * 100:g}%|part={cfg['part_cap'] * 100:g}%"
                    f"|{ex}|k{cfg.get('k_stop', 0):g}")
        return "|".join(f"{k}={v}" for k, v in sorted(cfg.items()))
    except Exception:
        return stem


def load_wide_csv(path, start=DEV_START, end=DEV_END) -> pd.DataFrame:
    """Wide 'date,c000,c001,...' csv -> DataFrame (dates x configs) inside the dev window; NaN -> 0."""
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    end = min(pd.Timestamp(end), pd.Timestamp(DEV_END))               # never past the dev window (holdout guard)
    return df.loc[start:end].fillna(0.0)


def load_cache_dir(cache_dir, start=DEV_START, end=DEV_END):
    """Read every <name>.parquet (not *.lots.parquet) of a cache dir.
    -> (daily DataFrame dates x config stems [missing day = 0], {stem: lots}, labels {stem: text}, info DataFrame)."""
    cache_dir = Path(cache_dir)
    files = sorted(p for p in cache_dir.glob("*.parquet") if not p.name.endswith(".lots.parquet"))
    series, lots, labels, rows = {}, {}, {}, []
    lo, hi = pd.Timestamp(start), min(pd.Timestamp(end), pd.Timestamp(DEV_END))   # holdout guard
    for p in files:
        head = pd.read_parquet(p)
        if "date" not in head.columns or "pnl" not in head.columns:
            continue
        stem = p.name[:-len(".parquet")]
        d = pd.to_datetime(head["date"]).dt.normalize()
        keep = (d >= lo) & (d <= hi)
        s = pd.Series(head.loc[keep, "pnl"].to_numpy(float), index=pd.DatetimeIndex(d[keep]))
        s = s.groupby(level=0).sum()
        series[stem] = s
        labels[stem] = _cfg_label(head["cfg_json"].iloc[0], stem) if "cfg_json" in head.columns and len(head) else stem
        cfg = {}
        if "cfg_json" in head.columns and len(head):
            try:
                cfg = json.loads(head["cfg_json"].iloc[0])
            except Exception:
                cfg = {}
        rows.append({"config": stem, "label": labels[stem], "kind": cfg.get("kind", ""), "base_usd": cfg.get("base_usd", np.nan),
                     "noE": not any(cfg.get(k) for k in ("e1", "e2", "e3")) if cfg else True, "n_days_own": len(s),
                     "dropped_outside_dev": int((~keep).sum())})
        lp = cache_dir / f"{stem}.lots.parquet"
        if lp.exists():
            lots[stem] = pd.read_parquet(lp)
    if not series:
        raise FileNotFoundError(f"no daily *.parquet files with columns date, pnl in {cache_dir}")
    calendar = pd.DatetimeIndex(sorted(set().union(*[s.index for s in series.values()])))
    daily = pd.DataFrame({k: s.reindex(calendar).fillna(0.0) for k, s in series.items()})
    info = pd.DataFrame(rows).set_index("config")
    info["missing_days_filled_0"] = [int(len(calendar) - r.n_days_own) for r in info.itertuples()]
    return daily, lots, labels, info


def _find_benchmark(spec, daily, info):
    """benchmark_config -> (name, vector) or (None, None).  spec: None (auto: fixed-$100k with no exit tools),
    a config stem / label, or an array of T values."""
    if spec is None:
        cand = info[(info["kind"] == "fixed") & np.isclose(info["base_usd"].astype(float), 100_000.0) & info["noE"].astype(bool)]
        if cand.empty:
            cand = info[(info["kind"] == "fixed") & np.isclose(info["base_usd"].astype(float), 100_000.0)]
        if cand.empty:
            return None, None
        return cand.index[0], daily[cand.index[0]].to_numpy(float)
    if isinstance(spec, str):
        if spec in daily.columns:
            return spec, daily[spec].to_numpy(float)
        m = info.index[info["label"] == spec]
        if len(m):
            return m[0], daily[m[0]].to_numpy(float)
        raise KeyError(f"benchmark_config {spec!r} is not a config stem or label in the cache")
    v = np.asarray(spec, float).ravel()
    if len(v) != len(daily):
        raise ValueError("benchmark vector must have one value per aligned day")
    return "custom vector", v


def run_on_matrix(daily: pd.DataFrame, out_dir, lots=None, labels=None, info=None, benchmark_config=None, n_reps=10_000,
                  mean_block=10, seed=20241231, backend="auto", S=16, pick=None, source="(matrix)") -> dict:
    """The whole D62 report on an aligned daily matrix (dates x configs).  Writes robust_metrics.csv, spa.csv,
    pbo.csv, pbo_lambdas.csv, REPORT.md into out_dir and returns the tables."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(daily.index, pd.DatetimeIndex):                      # holdout guard for matrices passed in directly
        daily = daily.loc[:pd.Timestamp(DEV_END)]
    with threadpool_limits(limits=int(os.environ.get("ROBUST_CPU_THREADS", "2"))):   # owner rule: few CPU workers
        return _run_on_matrix(daily, out_dir, lots, labels, info, benchmark_config, n_reps, mean_block, seed, backend, S, pick, source)


def _run_on_matrix(daily, out_dir, lots, labels, info, benchmark_config, n_reps, mean_block, seed, backend, S, pick, source):
    labels = labels or {c: c for c in daily.columns}
    if info is None:
        info = pd.DataFrame({"label": [labels[c] for c in daily.columns], "kind": "", "base_usd": np.nan, "noE": True,
                             "missing_days_filled_0": 0}, index=daily.columns)
    t0 = time.time()
    met = boot_metrics(daily, lots, n_reps=n_reps, mean_block=mean_block, seed=seed, backend=backend)
    t_boot = time.time() - t0
    met.insert(0, "label", [labels.get(c, c) for c in met.index])
    met.insert(1, "missing_days_filled_0", info["missing_days_filled_0"].reindex(met.index).to_numpy())
    met.to_csv(out_dir / "robust_metrics.csv")

    t0 = time.time()
    rows = []
    spa_runs = [("zero", "zero", None)]
    bname, bvec = _find_benchmark(benchmark_config, daily, info)
    if bname is not None:
        spa_runs.append(("reference", bname, bvec))
    bench_note = ""
    for kind, bn, vec in spa_runs:
        cols_use = [c for c in daily.columns if c != bn]
        r = spa_test(daily[cols_use], "zero" if vec is None else vec, n_reps=n_reps, mean_block=mean_block, seed=seed, backend=backend)
        rows.append({"benchmark": "zero" if vec is None else f"{bn} ({labels.get(bn, bn)})", **r.as_dict(),
                     "best_label": labels.get(r.best_name, r.best_name)})
    if bname is None:
        bench_note = "No fixed-$100k reference config was found in the cache (and none was given), so only the test against zero was run."
    spa = pd.DataFrame(rows)
    spa.to_csv(out_dir / "spa.csv", index=False)
    t_spa = time.time() - t0

    t0 = time.time()
    pb = pbo_matrix(daily, S=S)
    t_pbo = time.time() - t0
    pd.DataFrame({"lambda_c": pb["lambdas"]}).to_csv(out_dir / "pbo_lambdas.csv", index=False)
    pbo_row = pd.DataFrame([{"pbo": pb["pbo"], "S": S, "n_combinations": len(pb["lambdas"]), "n_configs": pb["n_configs"],
                             "n_days": pb["n_days"], "median_lambda": float(np.median(pb["lambdas"])), "backend": pb["backend"]}])
    pbo_row.to_csv(out_dir / "pbo.csv", index=False)

    used = met.attrs.get("backend")
    top = met.sort_values("sharpe", ascending=False).head(10)
    f = lambda v, nd=2: "n/a" if v is None or not np.isfinite(v) else f"{v:,.{nd}f}"  # noqa: E731
    lines = [
        "# D62 robustness layer (stationary bootstrap, Hansen SPA, PBO)", "",
        f"Source: `{source}`. {daily.shape[1]} configs x {daily.shape[0]} days "
        f"({daily.index[0]:%Y-%m-%d} .. {daily.index[-1]:%Y-%m-%d}), dev window only ({DEV_START} .. {DEV_END}); the holdout is never read.",
        f"Resamples: {n_reps:,} stationary-bootstrap replications, mean block {mean_block} days, seed {seed}; the same day indices "
        f"for every config (paired). Backend: {used} (CPU and GPU give the same numbers for the same seed). "
        f"Time: bootstrap {t_boot:.1f}s, SPA {t_spa:.1f}s, PBO {t_pbo:.1f}s.", "",
        "Day alignment: the calendar is the union of all configs' dates in the window; a day a config has no row for counts as 0 P&L "
        f"(flat). Configs with filled days: {int((met['missing_days_filled_0'] > 0).sum())}, "
        f"max filled days for one config: {int(met['missing_days_filled_0'].max())}.", "",
        "This page reports; it does not change the pick (the pick rule is D60).", "",
        "## 1. Hansen SPA test (is the best of ALL configs better than the benchmark?)", "",
        "| benchmark | configs | T_SPA | p consistent | p lower | p upper | best config |", "|---|---|---|---|---|---|---|"]
    for r in spa.itertuples():
        lines.append(f"| {r.benchmark} | {r.n_models} | {f(r.t_spa)} | {f(r.p_consistent, 4)} | {f(r.p_lower, 4)} | {f(r.p_upper, 4)} | {r.best_label} |")
    lines += ["", "p consistent is the number to quote. Small = the best config beats the benchmark by more than searching over this "
              "many configs would produce by luck.  " + bench_note, "",
              "Size note: in null simulations at about 1,400 days this p-value rejects about 7% of the time at the 5% level "
              "(bootstrap-variance studentisation is mildly liberal; about 10% at 500 days), so treat 0.05 as roughly 0.07.", "",
              "## 2. PBO (CSCV)", "",
              f"PBO = **{pb['pbo']:.3f}** with S={S} blocks, {len(pb['lambdas']):,} train/test splits, {pb['n_configs']} configs, "
              f"{pb['n_days']} days (backend {pb['backend']}). Near 0.5 or above means the in-sample winner is as likely to land below the "
              "median out of sample as above it, i.e. the selection adds little; near 0 means the in-sample winner keeps winning. "
              "PBO measures whether the RANKING holds up, not whether anything makes money: configs that differ in a persistent way "
              "(e.g. bigger size = more cost every year) give a low PBO even when every config loses.", "",
              "## 3. Bootstrap intervals, top 10 configs by point Sharpe (90% interval = 5% .. 95%)", "",
              "| config | Sharpe [lo, hi] | mean daily P&L [lo, hi] | max DD [lo, hi] | expectancy bps [lo, hi] | profit factor [lo, hi] |",
              "|---|---|---|---|---|---|"]
    def rng(r, k, nd=2):
        if k not in r.index:
            return "n/a"
        return f"{f(r[k], nd)} [{f(r[k + '_lo'], nd)}, {f(r[k + '_hi'], nd)}]"
    for c, r in top.iterrows():
        lines.append(f"| {r['label']} | {rng(r, 'sharpe')} | {rng(r, 'mean_pnl', 0)} | {rng(r, 'max_dd', 0)} | "
                     f"{rng(r, 'expectancy_bps')} | {rng(r, 'profit_factor')} |")
    if pick is not None and pick in met.index:
        r = met.loc[pick]
        lines += ["", f"Pick `{pick}` ({r['label']}): Sharpe {rng(r, 'sharpe')}, max DD {rng(r, 'max_dd', 0)}, "
                      f"rank by point Sharpe {int((met['sharpe'] > r['sharpe']).sum()) + 1} of {len(met)}."]
    lines += ["", "Files: robust_metrics.csv (every config), spa.csv, pbo.csv, pbo_lambdas.csv."]
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"metrics": met, "spa": spa, "pbo": pb}


def run_on_cache(cache_dir, out_dir, benchmark_config=None, n_reps: int = 10_000, mean_block: float = 10, seed: int = 20241231,
                 backend: str = "auto", S: int = 16, pick: Optional[str] = None, start: str = DEV_START, end: str = DEV_END) -> dict:
    """Load the per-config caches in `cache_dir` (see the module note for the file format), align days (missing day = 0
    P&L), run the bootstrap metrics, SPA (vs zero and vs the reference) and PBO, and write robust_metrics.csv, spa.csv,
    pbo.csv, REPORT.md into `out_dir`.  `benchmark_config`: None = auto-detect the fixed-$100k config (no exit tools),
    or a config stem / label / T-vector.  `end` is clamped to the dev end: the holdout is never read."""
    if pd.Timestamp(end) > pd.Timestamp(DEV_END):
        end = DEV_END
    daily, lots, labels, info = load_cache_dir(cache_dir, start, end)
    return run_on_matrix(daily, out_dir, lots=lots, labels=labels, info=info, benchmark_config=benchmark_config, n_reps=n_reps,
                         mean_block=mean_block, seed=seed, backend=backend, S=S, pick=pick, source=str(cache_dir))


# ===================================================================================================
# timing
# ===================================================================================================
def benchmark_timing(n_cfg=400, T=1400, n_reps=10_000, seed=7, with_cpu=True) -> dict:
    """Time boot_metrics (with lots) and spa_test on a synthetic matrix, GPU then CPU; check the numbers agree."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((T, n_cfg)) * 1000.0 + 20.0
    lots = {}
    for j in range(0, n_cfg, 1):
        m = 600
        lots[j] = pd.DataFrame({"pnl": rng.standard_normal(m) * 500 + 10, "notional": np.full(m, 1e5),
                                "exit_day": rng.integers(0, T, m)})
    res = {}
    for be in (["gpu"] if _sw._gpu() is not None else []) + (["cpu"] if with_cpu else []):
        t0 = time.time()
        bm = boot_metrics(X, lots, n_reps=n_reps, seed=seed, backend=be)
        t1 = time.time()
        sp = spa_test(X, "zero", n_reps=n_reps, seed=seed, backend=be)
        t2 = time.time()
        res[be] = {"boot_metrics_s": t1 - t0, "spa_test_s": t2 - t1, "bm": bm, "spa": sp}
    if "gpu" in res and "cpu" in res:
        a, b = res["gpu"]["bm"], res["cpu"]["bm"]
        res["max_abs_diff_boot"] = float(np.nanmax(np.abs(a.drop(columns=[]).to_numpy() - b.to_numpy())))
        res["max_abs_diff_spa_p"] = max(abs(res["gpu"]["spa"].p_consistent - res["cpu"]["spa"].p_consistent),
                                        abs(res["gpu"]["spa"].t_spa - res["cpu"]["spa"].t_spa))
    return res


def _main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--cache-dir", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--benchmark", default=None, help="config stem or label (default: auto fixed-$100k)")
    r.add_argument("--pick", default=None)
    r.add_argument("--reps", type=int, default=10_000)
    r.add_argument("--backend", default="auto", choices=["auto", "cpu", "gpu"])
    r.add_argument("--seed", type=int, default=20241231)
    r.add_argument("--mean-block", type=float, default=10)
    r.add_argument("--S", type=int, default=16)
    b = sub.add_parser("bench")
    b.add_argument("--configs", type=int, default=400)
    b.add_argument("--days", type=int, default=1400)
    b.add_argument("--reps", type=int, default=10_000)
    b.add_argument("--no-cpu", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        out = run_on_cache(a.cache_dir, a.out_dir, a.benchmark, n_reps=a.reps, backend=a.backend, pick=a.pick,
                           seed=a.seed, mean_block=a.mean_block, S=a.S)
        print(out["spa"].to_string(index=False))
        print("PBO", out["pbo"]["pbo"])
    else:
        res = benchmark_timing(a.configs, a.days, a.reps, with_cpu=not a.no_cpu)
        for k, v in res.items():
            if isinstance(v, dict):
                print(k, {kk: round(vv, 2) for kk, vv in v.items() if kk.endswith("_s")})
            else:
                print(k, v)


if __name__ == "__main__":
    _main()
