"""
sweep.py -- reusable correlation-sweep engine (Step 5, src/step5_correlation_sweep.py).

sweep(X_df, Y_df, lags, meta) computes, for every (signal in X_df, target in Y_df, lag in lags):
    Pearson r, Spearman rho, N, two-sided p (t-distribution, via scipy), Benjamini-Hochberg q
    (computed ONCE over the whole output table, not per cell), a 90% moving-block bootstrap CI
    for Pearson r (Kunsch 1989; block = 6 months, 2000 reps, seed 42), and split-half stability
    (r in 2016-2019 vs 2022-2024, both windows already excluding COVID months, + a same-sign flag).

Lag convention: "X at t-k" -- lag k pairs X's value from month (t - k) with Y's value from month t.
k > 0: X leads (older information predicting a later target) -- the usual "signal -> outcome" case.
k < 0: X is measured after the target's month (included for completeness per the pre-registered
       lag grid, k = -2..+6; useful mostly as a placebo / sanity check, since a positive hit at a
       negative lag cannot be traded on).

No-look-ahead for TRADEABLE targets: this module does not special-case any particular factor.
Instead, the caller (step5_correlation_sweep.py) passes meta['public_date'] (a DataFrame shaped
like X_df giving the calendar date each (month, signal) value actually became public) and
meta['decision_time'] (a DataFrame shaped like Y_df giving each target's decision timestamp, for
tradeable targets only). For any target whose meta['target_type'] is 'tradeable', a cell is only
used if public_date(signal, t-k) < decision_time(target, t); otherwise that observation is
dropped (NaN), never silently filled with a stale value. Both are days, and a release without a time
of day counts as public at 17:00, after the close at which the targets start: a value released on the
decision day itself is therefore not used. Descriptive targets (gaming YoY prints, hold_luck,
"surprises") are never directly tradeable regardless of lag, so no such gating is applied to them --
every row for a descriptive target carries an explicit note to that effect.

This module is intentionally generic (plain pandas/numpy/scipy/statsmodels) and does not touch
src/lib/engine.py, prices.py, costs.py or metrics.py.

GPU (CuPy) note -- see "Optional GPU acceleration" below for the full explanation: the exact
analytic statistics (Pearson/Spearman r, the t-test p-value, the Benjamini-Hochberg q) are always
plain float64 numpy/scipy/statsmodels on the CPU, never touched by the GPU. The GPU, when available,
is only ever used to speed up the Monte Carlo pieces (the block-bootstrap CI, and the optional exact
permutation p-value) -- both are approximate-by-design already, so running them in float32 on the
GPU trades a little precision (way smaller than their own Monte Carlo sampling noise) for a large
speed-up. Nothing about this module's *output columns* or required inputs changes based on whether a
GPU is present; `meta["use_gpu"]` simply controls whether one is tried.

MEMORY SAFETY (added after the 2026-10-03 06:56 crash; see docs/incidents/2026-10-03_memory_crash.md and
results/crash_audit/memory_risk.md section 3B): the Monte Carlo steps NEVER build an array whose size is
cells x replications x months. Everything is streamed in small blocks (a few MB each):
  * the CPU kernels process the cells of a group in chunks and the bootstrap replications / permutations
    in blocks, so the biggest array alive at any moment is about CPU_BLOCK_BYTES (4 MB) whatever the
    number of cells, `n_boot` or `n_perm` -- 2000 cells x 2000 reps x N=96 adds ~15 MB to the idle
    process, not 16 GB, and 100,000 permutations need no more memory than 1,000;
  * a GPU failure part-way through a group keeps the chunks that already finished on the GPU and redoes
    ONLY the unfinished cells on that same streamed CPU kernel (it never falls back to an un-chunked path);
  * the Monte Carlo joblib parallelism is capped at MC_MAX_JOBS (3) workers.
The results are the same numbers as before (same random plans, same arithmetic): see the notes at
"Memory-safe streamed CPU kernels" below and tests/test_sweep_stream.py.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

# scipy.stats and statsmodels are imported INSIDE _corr_stats() / sweep(), not here, on purpose: importing
# scipy.stats alone commits ~400 MB of memory (measured 2026-10-03: scipy ships its own OpenBLAS with
# per-thread buffers), and a process that only runs mc_stats() -- a benchmark, or one of the joblib workers
# of the Monte Carlo pass, each of which imports this module -- never needs either library.

DEFAULT_BLOCK_MONTHS = 6
DEFAULT_N_BOOT = 2000
DEFAULT_SEED = 42
DEFAULT_CI = 0.90
DEFAULT_MIN_N = 12          # minimum N to trust a correlation/p-value (expanding_z uses the same convention)
DEFAULT_MIN_N_CORR = 4      # absolute floor below which Pearson/Spearman are not even computed
DEFAULT_SPLIT_MIN_N = 8
DEFAULT_SPLIT_HALF1 = ("2016-01", "2019-12")
DEFAULT_SPLIT_HALF2 = ("2022-01", "2024-12")
DEFAULT_N_PERM = 0                   # permutation p-value is OFF unless meta["n_perm"] asks for it
# GPU memory budget per chunk (see _gpu_chunk_size). Lowered from 1536 to 256 MB on 2026-10-03 after
# measuring on this Windows machine (Quadro P1000, WDDM driver) that memory allocated on the GPU is ALSO
# charged to the Python process's committed memory (allocating 500 MB on the card raised the process commit
# by 504 MB), so it counts against the 4 GB memguard cap and against the system commit limit that the
# 06:56 crash hit. A 256 MB budget is just as fast (2000 cells x 2000 reps x N=96: 0.86 s at 256 MB vs
# 0.88 s at 1536 MB; 100,000 permutations on 64 cells: 0.75 s vs 0.92 s) and cut the process's peak commit
# for the 2000 x 2000 x 96 bootstrap from 1.87 GB to 1.42 GB.
DEFAULT_GPU_MEM_BUDGET_MB = 256

# --- memory limits for the CPU Monte Carlo kernels (see "Memory-safe streamed CPU kernels" below) ---
MC_MAX_JOBS = 3                      # most joblib worker processes the Monte Carlo pass may use (crash audit)
DEFAULT_CPU_MEM_BUDGET_MB = 256      # host RAM one mc_stats() call may use for its working arrays (all workers together)
CPU_BLOCK_BYTES = 4 * 1024 * 1024    # target size of ONE working array: small enough to stay in the CPU cache
CPU_MAX_CELLS_PER_CHUNK = 256        # cells handled per chunk (wider chunks are no faster; measured)


# ===================================================================================================
# Optional GPU acceleration (notes/ANALYSIS_PLAN.md "GPU SWEEP PASS" / "Compute plan v2").
#
# What this is for: this sweep can run tens of thousands of (signal, target, lag) cells, and two of
# its statistics -- the block-bootstrap CI and the (optional) permutation p-value -- are Monte Carlo
# estimates built by resampling the same ~small handful of numbers (at most a few hundred months)
# thousands of times. That resampling is "embarrassingly parallel" (every replication is independent
# of every other), which is exactly the kind of work a GPU is good at and a CPU core, doing one
# replication after another, is not.
#
# What is sent to the GPU, and why float32: only the two already-masked, already-aligned columns of
# monthly numbers for the cells being resampled (at most a few hundred floats per cell) -- never the
# raw input DataFrames, and never the exact statistics (those stay float64 on the CPU, see the module
# docstring). Those numbers are downcast to float32 before the transfer. The reason is hardware, not
# convenience: this project's GPU (an NVIDIA Quadro P1000) runs float64 ("double precision") math at
# only 1/32 the speed of float32 -- it is a consumer/workstation chip built for graphics, where
# float32 is normal and float64 is a rarely-used extra. Using float64 on it would throw away almost
# all of the speed-up. float32 keeps about 7 significant decimal digits, far more precision than a
# Monte Carlo estimate with a few thousand resamples needs (its own sampling noise is bigger than
# float32 rounding error by several orders of magnitude) -- this is the "approximate statistics only"
# Monte Carlo path the plan describes, never the exact p/q-values.
#
# Chunking for a small (4 GB) GPU: the P1000 has only 4 GB of video memory, shared with the Windows
# desktop, so a batch of cells is never sent over all at once -- _gpu_chunk_size() works out how many
# cells' worth of resampled data (the biggest thing kept in GPU memory at once) fit in a conservative
# memory budget (meta["gpu_mem_budget_mb"], default 256 MB -- see DEFAULT_GPU_MEM_BUDGET_MB for why it is
# that small) and the work is done in that many chunks. Note the budget also counts against the host: on
# this machine's Windows driver, GPU allocations are charged to the Python process's committed memory.
#
# Auto-fallback: every GPU call below is wrapped in try/except. If CuPy is not installed, there is no
# CUDA driver, or a GPU call fails for any reason (including running out of GPU memory mid-sweep),
# this module redoes just the cells that had NOT finished on the GPU, on the memory-safe streamed CPU
# kernels (plain float64 numpy; a RuntimeWarning says it happened, and the `backend` column of the result
# says which cells ran where) -- the owner's laptop (or CI) with no GPU at all gets the exact same
# columns, just slower. Chunks that already finished on the GPU are kept, never thrown away.
# `meta["use_gpu"]=False` also forces the CPU path, e.g. for a reproducible/offline run.
# ===================================================================================================
_GPU_MODULE = "not probed yet"   # sentinel: try to import/initialise CuPy at most once per process
_GPU_STATS = {"pool_peak_bytes": 0}   # largest GPU memory-pool size seen when a group finished (benchmark info only)


def _gpu():
    """Return the cupy module if a real, working CUDA GPU is available, else None (cached).

    `import cupy` can succeed even when there is no usable driver or device (it only fails later,
    on first real use), so this also runs one tiny kernel on the device as an actual smoke test
    before trusting the GPU path.
    """
    global _GPU_MODULE
    if _GPU_MODULE == "not probed yet":
        try:
            import cupy as cp  # optional dependency (pip package "cupy-cuda12x"); NOT required to run
            (cp.asarray([1.0], dtype=cp.float32) + 1).get()  # smoke test: actually run on the device
            _GPU_MODULE = cp
        except Exception:
            _GPU_MODULE = None
    return _GPU_MODULE


def _gpu_free_pool(cp) -> None:
    """Hand cupy's cached GPU memory back to the driver between n-groups.

    cupy keeps freed arrays around in a per-size-class memory pool so the *next* allocation of that
    same size is fast, rather than returning memory to the driver right away. That is normally a
    good trade, but this sweep moves through many different n-groups, each with its own (C, n_reps,
    n) shape -- so the pool cannot reuse an old block for a new shape, and without this call usage
    only grows, group after group, instead of staying near one group's budget. On a 4 GB card (no
    bigger GPU to fall back to) that growth can eventually hit the hardware ceiling, so this is
    called once per group even though it costs a small amount of reallocation overhead.

    Just before freeing, it also records how much GPU memory the pool had grown to (the group's
    high-water mark) in _GPU_STATS["pool_peak_bytes"] -- only so src/bench_sweep.py can report the
    device-side peak; nothing in the sweep reads it.
    """
    try:
        pool = cp.get_default_memory_pool()
        _GPU_STATS["pool_peak_bytes"] = max(_GPU_STATS["pool_peak_bytes"], int(pool.total_bytes()))
        pool.free_all_blocks()
    except Exception:
        pass  # purely a memory-hygiene step; never worth failing the sweep over


def _gpu_chunk_size(n_reps: int, n: int, budget_bytes: int) -> int:
    """How many cells can be resampled on the GPU at once and stay under `budget_bytes`.

    The dominant GPU array in _bootstrap_ci_batch / _permutation_pvalue_batch has shape
    (C cells, n_reps, n months) in float32 (4 bytes); a handful of same-shaped temporaries exist
    briefly alongside it (the resampled x and y, their centred versions, ...), so this counts 6 such
    buffers per cell rather than just 1-2, to leave real headroom on a small 4 GB card.
    """
    bytes_per_cell = max(n_reps, 1) * max(n, 1) * 4 * 6
    return max(1, budget_bytes // bytes_per_cell)


def _to_period_index(idx) -> pd.PeriodIndex:
    if isinstance(idx, pd.PeriodIndex):
        return idx
    return pd.PeriodIndex(pd.to_datetime(idx), freq="M")


def _shift_array(arr: np.ndarray, k: int) -> np.ndarray:
    """Return arr2 with arr2[i] = arr[i-k] (NaN/NaT where i-k is out of range)."""
    n = len(arr)
    out = np.full(n, arr[0], dtype=arr.dtype) if arr.dtype.kind == "M" else np.full(n, np.nan, dtype=float)
    if arr.dtype.kind == "M":
        out[:] = np.datetime64("NaT")
    if k >= 0:
        if n - k > 0:
            out[k:] = arr[: n - k]
    else:
        kk = -k
        if n - kk > 0:
            out[: n - kk] = arr[kk:]
    return out


def _block_bootstrap_indices(n: int, block: int, n_reps: int, seed: int) -> np.ndarray:
    """The moving-block resample plan itself (Kunsch 1989): for each of n_reps replications, which
    of the original 0..n-1 month-positions to copy into each resampled slot. This plan depends only
    on (n, block, n_reps, seed) -- never on the actual x/y values -- so every (signal, target, lag)
    cell that happens to have the same number of usable months n shares exactly one of these (always
    built on the CPU: it is tiny, just integers, regardless of whether the resampling itself then
    runs on the GPU or the CPU).
    """
    max_start = n - block
    n_blocks = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, max_start + 1, size=(n_reps, n_blocks))
    offsets = np.arange(block)
    return (starts[:, :, None] + offsets[None, None, :]).reshape(n_reps, n_blocks * block)[:, :n]


def _block_bootstrap_ci(x: np.ndarray, y: np.ndarray, block: int, n_reps: int, seed: int, ci: float):
    """Moving-block bootstrap percentile CI for Pearson r (Kunsch 1989 / Efron 1979).

    Single cell, plain CPU float64 -- this is both the exact reference implementation (used to prove
    the batched/GPU version below correct) and the safety net it falls back to, cell by cell, for
    any cell the fast path could not resolve cleanly.
    """
    n = len(x)
    if n < max(block, DEFAULT_SPLIT_MIN_N) or np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan
    if n - block < 0:
        return np.nan, np.nan
    idx = _block_bootstrap_indices(n, block, n_reps, seed)
    xb = x[idx]
    yb = y[idx]
    xm = xb.mean(axis=1, keepdims=True)
    ym = yb.mean(axis=1, keepdims=True)
    cov = ((xb - xm) * (yb - ym)).mean(axis=1)
    sx = xb.std(axis=1)
    sy = yb.std(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = cov / (sx * sy)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return np.nan, np.nan
    lo_q, hi_q = (1 - ci) / 2 * 100, (1 - (1 - ci) / 2) * 100
    return float(np.percentile(r, lo_q)), float(np.percentile(r, hi_q))


def _bootstrap_r_batch(xp, X: "np.ndarray", Y: "np.ndarray", idx: "np.ndarray"):
    """Pearson r of every resample: apply ONE shared resample plan `idx` (shape (n_reps, n)) to C
    independent cells at once. X, Y: shape (C, n). `xp` is the array module to compute with -- plain
    `numpy` (CPU) or `cupy` (GPU); the arithmetic is identical either way, only where it executes
    differs. Returns r, shape (C, n_reps), in whatever array type `xp` is.

    MEMORY: this is the one place that makes an array of shape (C, n_reps, n) -- so callers must keep
    C * n_reps * n small (the CPU caller streams it in blocks of a few MB, the GPU caller sizes its
    chunks with _gpu_chunk_size). It holds 3 such arrays at its peak: the two resamples xb, yb plus one
    temporary inside .std(). (Before the 2026-10-03 crash fix it held 5, because it built (xb - xm),
    (yb - ym) and their product as new arrays; the in-place operations below give bit-for-bit the same
    numbers, they just reuse xb's memory.)
    """
    xb = X[:, idx]           # (C, n_reps, n)
    yb = Y[:, idx]
    xm = xb.mean(axis=2, keepdims=True)
    ym = yb.mean(axis=2, keepdims=True)
    sx = xb.std(axis=2)      # std of the RAW resample, so compute it before xb is centred in place
    sy = yb.std(axis=2)
    xb -= xm                 # in place: xb is now (xb - xm)
    yb -= ym                 # in place: yb is now (yb - ym)
    xb *= yb                 # in place: xb is now (xb - xm) * (yb - ym)
    cov = xb.mean(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return cov / (sx * sy)  # (C, n_reps) -- one bootstrap distribution of r per cell, all at once


def _percentile_ci(xp, r, ci: float):
    """The two percentile-interval endpoints (lo, hi) of each row of r (shape (C, n_reps))."""
    lo_q, hi_q = (1 - ci) / 2 * 100, (1 - (1 - ci) / 2) * 100
    lo = xp.percentile(r, lo_q, axis=1)
    hi = xp.percentile(r, hi_q, axis=1)
    return lo, hi


def _bootstrap_ci_batch(xp, X: "np.ndarray", Y: "np.ndarray", idx: "np.ndarray", ci: float):
    """Batched form of _block_bootstrap_ci's inner loop (see _bootstrap_r_batch for the arithmetic and
    the memory note): returns (lo, hi), each shape (C,), in whatever array type `xp` is (the caller is
    responsible for moving a GPU result back to the host). The GPU path calls this once per chunk of
    cells; the CPU path uses the streamed version, _bootstrap_ci_streamed.
    """
    return _percentile_ci(xp, _bootstrap_r_batch(xp, X, Y, idx), ci)


def _permutation_indices(n: int, n_perm: int, seed: int) -> np.ndarray:
    """n_perm independent random permutations of 0..n-1, vectorised (argsort of random keys) rather
    than a Python loop of n_perm separate np.random.permutation() calls. Shared across every cell in
    an n-group, same idea as _block_bootstrap_indices -- a permutation ordering does not depend on
    the data being permuted.

    REFERENCE ONLY since the 2026-10-03 memory fix: this builds the whole (n_perm, n) plan in one go
    (n_perm * n * 16 bytes at its peak), so the production CPU path no longer calls it --
    _permutation_pvalue_streamed draws the SAME rows (same generator, same seed offset) one block at a
    time. Kept because tests/test_sweep_stream.py uses it as the oracle for "same plan, same numbers".
    """
    rng = np.random.default_rng(seed + 1_000_003)  # offset so this never reuses the bootstrap stream
    return np.argsort(rng.random((n_perm, n)), axis=1)


# ===================================================================================================
# mc_stats() -- the single, reusable batched Monte Carlo entry point (notes/ANALYSIS_PLAN.md
# "GPU SWEEP PASS" / "Compute plan v2"). Everything above this point (the plain-numpy index-plan
# builders and the xp-generic _bootstrap_r_batch / _bootstrap_ci_batch kernels) is reused here, as
# are the xp-generic permutation kernels defined just below; sweep()'s own call into mc_stats is kept
# thin on purpose so there is exactly ONE place that decides GPU-vs-CPU and does the chunking.
#
# On-device RNG, and why GPU/CPU draws are allowed to differ: earlier in this module (the
# _fill_bootstrap_cis / _fill_permutation_pvalues history this replaces) the *same* CPU-generated
# index array was copied to the GPU for both backends, so they always agreed bit-for-bit -- tidy,
# but it meant every permutation/resample was still "thought up" on the CPU, defeating some of the
# point of a GPU path (building a (n_perm, n) index array for n_perm=100,000 is itself nontrivial
# work) and understating how a real GPU run behaves. mc_stats instead draws its permutation orders
# and bootstrap block-starts directly on whichever device will consume them: CuPy's own seeded
# generator (`cp.random.default_rng(seed)`, a counter-based XORWOW/Philox-family bit generator) on
# the GPU, NumPy's seeded generator (`np.random.default_rng(seed)`, PCG64) on the CPU. Both are
# reproducible -- same backend + same seed + same (n, n_perm/n_boot) always gives the same answer --
# but a GPU run and a CPU run of the *same* cell draw genuinely different random permutations/resamples
# from each other, because the two bit-generator algorithms are different. That is fine, and expected:
# p_perm and the bootstrap CI are Monte Carlo ESTIMATES of quantities that do not themselves depend on
# the RNG, so two different-but-valid draws should AGREE STATISTICALLY (within Monte Carlo sampling
# error -- see tests/test_sweep_gpu.py's parity test, which checks exactly this with an explicit
# Monte-Carlo-standard-error tolerance) even though they will almost never agree bit-for-bit. The one
# thing that must never depend on the RNG or the backend is r_obs itself (the actual Pearson r) --
# that is always computed first, in plain float64 CPU numpy, from the real (unresampled, unshuffled)
# data, identically regardless of `backend`.
# ===================================================================================================
DEFAULT_MC_MIN_N = max(DEFAULT_BLOCK_MONTHS, DEFAULT_SPLIT_MIN_N)  # need >=1 full block to bootstrap


def _permutation_indices_gpu(cp, n: int, n_perm: int, seed: int):
    """GPU twin of _permutation_indices: same recipe (argsort of random keys), but the random keys
    and the argsort both run on the device, via CuPy's own seeded generator -- see the module note
    above for why this deliberately does NOT reuse the CPU-generated plan.
    """
    rng = cp.random.default_rng(seed + 1_000_003)
    keys = rng.random((n_perm, n), dtype=cp.float32)
    return cp.argsort(keys, axis=1).astype(cp.int32)


def _block_bootstrap_indices_gpu(cp, n: int, block: int, n_reps: int, seed: int):
    """GPU twin of _block_bootstrap_indices -- same Kunsch (1989) moving-block recipe, drawn with
    CuPy's own seeded generator directly on the device (see the module note above).
    """
    max_start = n - block
    n_blocks = int(np.ceil(n / block))
    rng = cp.random.default_rng(seed)
    starts = rng.integers(0, max_start + 1, size=(n_reps, n_blocks))
    offsets = cp.arange(block)
    return (starts[:, :, None] + offsets[None, None, :]).reshape(n_reps, n_blocks * block)[:, :n].astype(cp.int32)


def _extract_valid(arr: np.ndarray, mask: np.ndarray, n: int) -> np.ndarray:
    """Gather the `n` valid (mask==True) columns out of each row of `arr`, keeping their original
    left-to-right order (this is a TIME SERIES -- the moving-block bootstrap depends on that order
    being preserved, so this cannot just be a boolean-mask-and-reshape). Every row of `mask` here is
    assumed to have exactly `n` True values (the caller groups rows by their True-count first, see
    mc_stats). Implemented as one vectorised gather rather than a Python loop over rows:
    `argsort(~mask)` puts every True (valid) position before every False position within a row, and
    argsort is stable, so the True positions keep their original relative order -- exactly the column
    indices we want, for every row at once.
    """
    order = np.argsort(~mask, axis=1, kind="stable")[:, :n]
    return np.take_along_axis(arr, order, axis=1)


def _resolve_mc_backend(backend: str):
    """Turn the user-facing `backend` argument into an actual (maybe-None) cupy module.

    'cpu'  -> None, always (no GPU attempted at all).
    'gpu'  -> try CuPy; if it is not installed/working, warn ONCE and fall back to None (CPU) rather
              than crashing a long sweep over one bad GPU -- consistent with every other GPU call in
              this module being wrapped in try/except (see the "Optional GPU acceleration" note above).
    'auto' -> try CuPy; silently use None (CPU) if unavailable, no warning (this is the expected,
              normal path on a machine with no GPU at all, e.g. CI).
    """
    if backend not in ("auto", "gpu", "cpu"):
        raise ValueError(f"mc_stats backend must be 'auto', 'gpu', or 'cpu', got {backend!r}")
    if backend == "cpu":
        return None
    cp = _gpu()
    if cp is None and backend == "gpu":
        warnings.warn(
            "mc_stats(backend='gpu') requested but CuPy/the GPU is not available -- "
            "falling back to the CPU numpy path.",
            RuntimeWarning,
        )
    return cp


def _mc_obs_r(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact Pearson r for every row of (G, n) arrays x, y -- plain float64 CPU numpy, ALWAYS (never
    resampled, never on the GPU): this is the real statistic the Monte Carlo pieces below are
    estimating properties of, so it must not inherit any GPU float32 rounding or RNG choice.
    """
    xm = x.mean(axis=1, keepdims=True)
    ym = y.mean(axis=1, keepdims=True)
    xc, yc = x - xm, y - ym
    sx, sy = xc.std(axis=1), yc.std(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (xc * yc).mean(axis=1) / (sx * sy)


# ===================================================================================================
# Memory-safe streamed CPU kernels   (crash audit 2026-10-03; results/crash_audit/memory_risk.md 3B)
#
# Why: the CPU path used to build, for each group of G same-length cells, the whole (G, n_reps, n)
# float64 array of bootstrap resamples (G x 2000 x n) and the whole (G, n_perm, n) array of permuted
# targets (G x 100,000 x n), plus 3-5 temporaries of the same size. At the real sweep's sizes that is
# ~10 GB (bootstrap) to ~300 GB (100,000 permutations) for the biggest group, and the benchmark that ran
# the bootstrap at 2000 x 2000 x 96 reached 16.3 GB and took the laptop down.
#
# What now: the kernels below do the work in BLOCKS --
#   * cells: at most CPU_MAX_CELLS_PER_CHUNK (256) at a time;
#   * bootstrap replications / permutations: as many per block as fit in CPU_BLOCK_BYTES (4 MB) per array;
# and reduce each block straight away: the bootstrap keeps only the r values of the current chunk of
# cells (n_reps numbers per cell) and takes their percentiles; the permutation test only COUNTS how many
# |r_perm| reach |r_obs| and never stores the r_perm values. So the memory in use is set by the budget,
# not by the problem size: 100,000 permutations need no more memory than 1,000.
#
# The numbers are the same as before:
#   * same random plans: the bootstrap block-starts come from the same one-shot draw, and the permutation
#     orders are drawn block by block from the same numpy generator -- consecutive draws of (b, n)
#     uniform keys are exactly the consecutive rows of the old one-shot (n_perm, n) draw, so block k of
#     the stream is rows [k*b, (k+1)*b) of the old permutation plan;
#   * same arithmetic: each (cell, replication) goes through the same operations as before, just on a
#     slice of the rows. When a whole group fits in one block (every small input, e.g. the unit tests)
#     these are literally the old calls, so the results are bit-for-bit identical. When a group needs
#     several blocks the only possible difference is in the last bit (~1e-16): numpy picks the order in
#     which it adds up a reduction partly by the array's shape, and a block has a different shape. That
#     cannot change a p-value: a |r_perm| that equals |r_obs| up to rounding (an exact mathematical tie)
#     always counts as "at least as extreme" (the tolerance in _permutation_count_batch).
# ===================================================================================================
def _mc_n_jobs(n_jobs) -> int:
    """How many joblib worker processes the Monte Carlo pass may use: 1 (run in this process) unless
    the caller asked for more, and never more than MC_MAX_JOBS (3) -- the crash audit's cap, because
    each worker is a whole extra Python process (numpy, pandas, scipy, statsmodels are imported in all
    of them). None, 0 and negative values mean 1.
    """
    if not n_jobs or n_jobs < 1:
        return 1
    return int(min(n_jobs, MC_MAX_JOBS))


def _as_count(value, name: str) -> int:
    """A replication count (n_perm / n_boot) as a plain int >= 0. None means 0 (= that step is off)."""
    if value is None:
        return 0
    try:
        ok = value >= 0 and value == int(value)
    except (TypeError, ValueError, OverflowError):   # e.g. NaN or inf
        ok = False
    if not ok:
        raise ValueError(f"mc_stats {name} must be a whole number >= 0, got {value!r}")
    return int(value)


def _stream_shape(n_cells: int, n_reps: int, n: int, budget_bytes: int, n_arrays: int,
                  keep_bytes_per_cell: int = 0):
    """Block shape for a streamed CPU kernel: (cells per chunk, replications per block).

    One working array holds cells x reps x n float64 numbers and the kernel keeps up to `n_arrays` of
    them alive at once (3 for the bootstrap, 2 for the permutation test). Its size is capped at
    CPU_BLOCK_BYTES or, if the caller's memory budget is smaller, at budget / (2 * n_arrays), so the
    working arrays use at most half of the budget. `keep_bytes_per_cell` is extra memory held for each
    cell of a chunk while the chunk is being processed (the bootstrap keeps its n_reps r values per cell,
    plus the copy np.percentile makes); at most the other half of the budget goes to that.
    Cells come first (chunks of up to CPU_MAX_CELLS_PER_CHUNK cells, which measured fastest because
    numpy then works on long runs), then as many replications per block as still fit (at least 1).
    """
    block_bytes = max(1, min(CPU_BLOCK_BYTES, budget_bytes // (2 * n_arrays)))
    max_rows = max(1, block_bytes // (8 * max(n, 1)))        # (cell, replication) rows per block
    cb = max(1, min(n_cells, max_rows, CPU_MAX_CELLS_PER_CHUNK))
    if keep_bytes_per_cell:
        cb = max(1, min(cb, (budget_bytes // 2) // keep_bytes_per_cell))
    rb = max(1, min(n_reps, max_rows // cb))
    return cb, rb


def _bootstrap_ci_streamed(X: np.ndarray, Y: np.ndarray, idx: np.ndarray, ci: float, budget_bytes: int):
    """Memory-safe CPU form of _bootstrap_ci_batch: the same (lo, hi) for each of the C cells in X, Y
    (shape (C, n)) under the shared resample plan idx (shape (n_reps, n)), computed in blocks so that
    no array of shape (C, n_reps, n) ever exists -- only blocks of about CPU_BLOCK_BYTES. For each chunk
    of cells the r values of all n_reps replications are collected block by block (n_reps floats per
    cell), then the percentile interval is taken, exactly as before.
    """
    C, n = X.shape
    n_reps = idx.shape[0]
    cb, rb = _stream_shape(C, n_reps, n, budget_bytes, n_arrays=3, keep_bytes_per_cell=2 * 8 * n_reps)
    lo = np.empty(C)
    hi = np.empty(C)
    for c0 in range(0, C, cb):
        c1 = min(c0 + cb, C)
        r = np.empty((c1 - c0, n_reps))                      # this chunk's bootstrap distribution of r
        for r0 in range(0, n_reps, rb):
            r[:, r0:r0 + rb] = _bootstrap_r_batch(np, X[c0:c1], Y[c0:c1], idx[r0:r0 + rb])
        lo[c0:c1], hi[c0:c1] = _percentile_ci(np, r, ci)
    return lo, hi


def _permutation_count_batch(xp, X, Y, perm_idx, obs_r):
    """How many of the permutations in `perm_idx` (shape (b, n)) give each cell a Pearson r at least
    as extreme as its observed r: returns an int array of shape (C,) -- the number of
    {|r_perm| >= |r_obs|}. Shuffle y b different ways (the same b shuffles for all C cells, x stays
    fixed), recompute r for each shuffle, and compare with the ACTUAL observed correlation `obs_r` (the
    exact float64 value computed elsewhere in this module -- never recomputed here). X, Y: (C, n);
    obs_r: (C,). `xp` is numpy (CPU) or cupy (GPU).

    A tie counts, also when rounding puts r_perm just below r_obs: signals with few distinct values have
    many exact ties, and losing them makes p too small.

    MEMORY: makes an array of shape (C, b, n) -- keep C * b * n small (the CPU caller streams it in
    blocks of a few MB; the GPU caller sizes its chunks with _gpu_chunk_size). Peak is 2 such arrays
    (the shuffled y, plus one temporary inside .std() / the product); the old version held 3 because it
    built yc = yp - ym as a new array. The in-place subtraction gives bit-for-bit the same numbers.
    """
    xm = X.mean(axis=1, keepdims=True)
    xc = X - xm
    sx = xc.std(axis=1)                       # (C,) -- x itself is never shuffled, so this is fixed
    yp = Y[:, perm_idx]                       # (C, b, n): y, reshuffled b different ways
    ym = yp.mean(axis=2, keepdims=True)
    yp -= ym                                  # in place: yp is now the centred reshuffles
    sy = yp.std(axis=2)                       # (C, b)
    cov = (xc[:, None, :] * yp).mean(axis=2)  # (C, b)
    with np.errstate(invalid="ignore", divide="ignore"):
        r_perm = cov / (sx[:, None] * sy)
    tol = 1e-12 if r_perm.dtype == np.float64 else 1e-6       # rounding of r: below 1e-15 in float64, about 5e-7 in float32 (GPU)
    return (xp.abs(r_perm) >= xp.abs(obs_r)[:, None] - tol).sum(axis=1)


def _permutation_pvalue_batch(xp, X: "np.ndarray", Y: "np.ndarray", perm_idx: "np.ndarray", obs_r):
    """Exact (Monte Carlo) two-sided permutation p-value for Pearson r: shuffle y (perm_idx.shape[0]
    independent shuffles, shared across the C cells in this call -- x stays fixed) and count how
    often a random pairing of x with a reshuffled y is at least as extreme as the ACTUAL observed
    correlation `obs_r`. X, Y: (C, n); perm_idx: (n_perm, n); obs_r: (C,). Returns p, shape (C,), with
    +1/+1 ("add-one") smoothing (Davison & Hinkley 1997) so a p-value is never reported as exactly 0.
    One-shot form (the GPU path calls it once per chunk of cells); the CPU path uses the streamed
    version below, which adds up the counts of many blocks of permutations instead.
    """
    count = _permutation_count_batch(xp, X, Y, perm_idx, obs_r)
    return (count + 1) / (perm_idx.shape[0] + 1)


def _permutation_pvalue_streamed(X: np.ndarray, Y: np.ndarray, obs_r: np.ndarray, n_perm: int, seed: int,
                                 budget_bytes: int):
    """Memory-safe CPU form of _permutation_pvalue_batch(np, X, Y, _permutation_indices(n, n_perm, seed),
    obs_r): the same p-values, but the permutation plan is drawn one block of rows at a time and the
    exceedance counts of the blocks are added up, so the (C, n_perm, n) array never exists. Memory
    does not grow with n_perm.
    """
    C, n = X.shape
    cb, rb = _stream_shape(C, n_perm, n, budget_bytes, n_arrays=2)
    rng = np.random.default_rng(seed + 1_000_003)            # the same stream _permutation_indices uses
    count = np.zeros(C, dtype=np.int64)
    for b0 in range(0, n_perm, rb):
        b = min(rb, n_perm - b0)
        perm_idx = np.argsort(rng.random((b, n)), axis=1)    # rows b0 .. b0+b-1 of the old (n_perm, n) plan
        for c0 in range(0, C, cb):
            c1 = min(c0 + cb, C)
            count[c0:c1] += _permutation_count_batch(np, X[c0:c1], Y[c0:c1], perm_idx, obs_r[c0:c1])
    return (count + 1) / (n_perm + 1)


def _mc_cpu_streamed(x: np.ndarray, y: np.ndarray, obs_r: np.ndarray, n: int, *, can_boot: bool,
                     do_perm: bool, n_perm: int, n_boot: int, block: int, seed: int, ci: float,
                     cpu_mem_budget_mb: float):
    """(ci_lo, ci_hi, p_perm) for G cells that share `n` months, computed with the memory-safe streamed
    CPU kernels in plain float64 numpy. Components that are switched off come back as NaN arrays. x, y:
    (G, n), time-ordered, no NaNs. Used for the whole group on the CPU backend, and for just the
    unfinished cells after a GPU failure (so those are the same numbers a pure-CPU run would give).
    """
    G = x.shape[0]
    budget = max(1, int(cpu_mem_budget_mb * 1024 * 1024))
    lo = np.full(G, np.nan)
    hi = np.full(G, np.nan)
    p = np.full(G, np.nan)
    if can_boot:
        plan_bytes = int(n_boot) * int(n) * 8                # the shared resample plan: (n_boot, n) int64
        if plan_bytes > (1 << 30):
            raise MemoryError(f"bootstrap plan of {n_boot} x {n} indices needs {plan_bytes / 2**30:.1f} GB; "
                              f"refusing (> 1 GB) -- lower n_boot")
        idx = _block_bootstrap_indices(n, block, n_boot, seed)
        lo, hi = _bootstrap_ci_streamed(x, y, idx, ci, budget)
    if do_perm:
        p = _permutation_pvalue_streamed(x, y, obs_r, n_perm, seed, budget)
    return lo, hi, p


def _is_gpu_oom(exc: BaseException) -> bool:
    """True if `exc` looks like 'out of memory': cupy's OutOfMemoryError is a MemoryError, and a raw CUDA
    runtime error with status 2 is cudaErrorMemoryAllocation."""
    return isinstance(exc, MemoryError) or getattr(exc, "status", None) == 2 or "out of memory" in str(exc).lower()


def _mc_gpu_chunks(cp, x: np.ndarray, y: np.ndarray, obs_r: np.ndarray, n: int, lo: np.ndarray,
                   hi: np.ndarray, p: np.ndarray, *, can_boot: bool, do_perm: bool, n_perm: int,
                   n_boot: int, block: int, seed: int, ci: float, budget_bytes: int) -> np.ndarray:
    """Run the cells of ONE group on the GPU, one chunk of cells at a time, writing each finished chunk's
    results straight into lo / hi / p. Returns a bool array saying which cells FINISHED on the GPU.

    If anything goes wrong (no memory, a CUDA error, a driver hiccup), the cells of the chunk that was
    running and every later chunk are simply left unfinished (False) for the caller to redo on the
    streamed CPU kernel -- the chunks that already finished keep their GPU results. A chunk is all-or-
    nothing: its bootstrap and permutation results are only stored once both succeeded. On an
    out-of-memory error the chunk is first halved and retried (smaller chunks need less GPU memory),
    and only a failure at one cell per chunk, or any other kind of error, gives up on the GPU for the
    rest of this group.
    """
    G = x.shape[0]
    done = np.zeros(G, dtype=bool)
    try:
        # ---- sent to the GPU: only this group's (x, y) monthly values (float32) and the index
        # plans built directly on the device -- see the module note above for why the GPU gets
        # its own RNG draws instead of a CPU-built plan. Never the raw input DataFrames, never
        # the exact r/p/q (those are float64 CPU, computed outside this function entirely). ----
        Xg_full = cp.asarray(x, dtype=cp.float32)
        Yg_full = cp.asarray(y, dtype=cp.float32)
        obs_g_full = cp.asarray(obs_r, dtype=cp.float32)
        boot_idx_g = _block_bootstrap_indices_gpu(cp, n, block, n_boot, seed) if can_boot else None
        perm_idx_g = _permutation_indices_gpu(cp, n, n_perm, seed) if do_perm else None

        chunk = max(1, min(
            _gpu_chunk_size(n_boot, n, budget_bytes) if can_boot else G,
            _gpu_chunk_size(n_perm, n, budget_bytes) if do_perm else G,
        ))
        s = 0
        while s < G:
            e = min(s + chunk, G)
            try:
                lo_h = hi_h = p_h = None
                if can_boot:
                    lo_g, hi_g = _bootstrap_ci_batch(cp, Xg_full[s:e], Yg_full[s:e], boot_idx_g, ci)
                    lo_h, hi_h = cp.asnumpy(lo_g), cp.asnumpy(hi_g)
                if do_perm:
                    p_g = _permutation_pvalue_batch(cp, Xg_full[s:e], Yg_full[s:e], perm_idx_g, obs_g_full[s:e])
                    p_h = cp.asnumpy(p_g)
            except Exception as exc:
                if _is_gpu_oom(exc) and chunk > 1:
                    chunk = max(1, chunk // 2)       # retry the SAME cells with a smaller chunk
                    _gpu_free_pool(cp)
                    continue
                raise
            if can_boot:
                lo[s:e], hi[s:e] = lo_h, hi_h
            if do_perm:
                p[s:e] = p_h
            done[s:e] = True
            s = e
    except Exception as exc:  # incl. cupy's CUDARuntimeError / OutOfMemoryError: never abort the sweep over the GPU
        warnings.warn(
            f"mc_stats: the GPU failed on a group of {G} cells with n={n} ({type(exc).__name__}: {exc}). "
            f"Keeping the {int(done.sum())} cells that already finished on the GPU; redoing the other "
            f"{int((~done).sum())} on the memory-safe streamed CPU kernel.",
            RuntimeWarning, stacklevel=3,
        )
    finally:
        _gpu_free_pool(cp)
    return done


def _mc_stats_group(x: np.ndarray, y: np.ndarray, obs_r: np.ndarray, n: int, *, do_boot: bool,
                     do_perm: bool, n_perm: int, n_boot: int, block: int, seed: int, ci: float,
                     cp, gpu_mem_budget_mb: int, cpu_mem_budget_mb: float = DEFAULT_CPU_MEM_BUDGET_MB):
    """Compute (ci_lo, ci_hi, p_perm, backend) for one group of G cells that all share the same
    number of usable months `n` -- the unit of work GPU-chunking operates on throughout this module
    (see _gpu_chunk_size). x, y: (G, n) float64, already time-ordered, no NaNs. `cp` is the resolved
    backend module from _resolve_mc_backend (None means CPU-only for this call).

    With a GPU, the cells go through it chunk by chunk (_mc_gpu_chunks); whatever did not finish there
    -- everything, if there is no GPU or it failed at once -- is computed by the streamed CPU kernels
    (_mc_cpu_streamed). Neither path ever holds a (cells x replications x months) array.
    """
    G = x.shape[0]
    lo = np.full(G, np.nan)
    hi = np.full(G, np.nan)
    p = np.full(G, np.nan)
    backend_used = np.full(G, "", dtype=object)

    can_boot = do_boot and n_boot > 0 and n >= block
    do_perm = do_perm and n_perm > 0
    if not (can_boot or do_perm):
        return lo, hi, p, backend_used

    budget_bytes = int(gpu_mem_budget_mb * 1024 * 1024)
    done = np.zeros(G, dtype=bool)
    if cp is not None:
        done = _mc_gpu_chunks(cp, x, y, obs_r, n, lo, hi, p, can_boot=can_boot, do_perm=do_perm,
                              n_perm=n_perm, n_boot=n_boot, block=block, seed=seed, ci=ci,
                              budget_bytes=budget_bytes)
        backend_used[done] = "gpu"

    todo = np.nonzero(~done)[0]
    if len(todo):
        lo_c, hi_c, p_c = _mc_cpu_streamed(
            x[todo], y[todo], obs_r[todo], n, can_boot=can_boot, do_perm=do_perm, n_perm=n_perm,
            n_boot=n_boot, block=block, seed=seed, ci=ci, cpu_mem_budget_mb=cpu_mem_budget_mb,
        )
        lo[todo], hi[todo], p[todo] = lo_c, hi_c, p_c
        backend_used[todo] = "cpu"

    if can_boot:
        bad = ~(np.isfinite(lo) & np.isfinite(hi))
        # Essentially never for real, continuous monthly data (would need a resampled block with
        # exactly zero variance) -- checked rather than assumed, patched with the slow, exact,
        # single-cell CPU function instead of silently reporting a bad CI (same safety net the old
        # per-sweep code used).
        for j in np.nonzero(bad)[0]:
            lo[j], hi[j] = _block_bootstrap_ci(x[j], y[j], block, n_boot, seed, ci)
            if backend_used[j] == "":
                backend_used[j] = "cpu"

    # A cell with zero variance has no Pearson r (r_obs is NaN), so it has no permutation p-value either
    # -- the documented contract is NaN, not the "1/(n_perm+1)" that "no permutation reached NaN" would give.
    p[~np.isfinite(obs_r)] = np.nan

    return lo, hi, p, backend_used


def _run_group(idxs, xg: np.ndarray, yg: np.ndarray, n: int, *, cp, do_perm: bool, n_perm: int,
               n_boot: int, block: int, seed: int, ci: float, gpu_mem_budget_mb: int,
               cpu_mem_budget_mb: float):
    """One n-group of cells: exact r_obs plus the Monte Carlo columns. A plain module-level function (not
    a closure over the full X / Y / mask arrays) so joblib sends each worker only its own group's
    (G, n) arrays. Returns (idxs, r_obs, ci_lo, ci_hi, p_perm, backend), each aligned with `idxs`."""
    obs = _mc_obs_r(xg, yg)  # exact, float64 CPU, same regardless of backend (see _mc_obs_r)
    lo, hi, p, be = _mc_stats_group(
        xg, yg, obs, n, do_boot=n_boot > 0, do_perm=do_perm, n_perm=n_perm, n_boot=n_boot,
        block=block, seed=seed, ci=ci, cp=cp, gpu_mem_budget_mb=gpu_mem_budget_mb,
        cpu_mem_budget_mb=cpu_mem_budget_mb,
    )
    return idxs, obs, lo, hi, p, be


def mc_stats(X, Y, valid_mask, n_perm: int = 100_000, n_boot: int = DEFAULT_N_BOOT,
             block: int = DEFAULT_BLOCK_MONTHS, seed: int = DEFAULT_SEED, backend: str = "auto", *,
             ci: float = DEFAULT_CI, gpu_mem_budget_mb: int = DEFAULT_GPU_MEM_BUDGET_MB,
             n_jobs: int = 1, min_n: int = None,
             cpu_mem_budget_mb: float = DEFAULT_CPU_MEM_BUDGET_MB) -> pd.DataFrame:
    """Batched Monte Carlo statistics for MANY (signal, target, lag) cells at once.

    This is the one public GPU/CPU entry point for the module (see "mc_stats()" note above): both
    sweep()'s own Monte Carlo pass and tests/test_sweep_gpu.py's parity tests call this, so there is
    exactly one implementation of "GPU if available, else CPU, chunked to fit the card" to keep in
    sync, instead of two (there used to be a separate bootstrap-CI pass and permutation-p pass; both
    are now one call here).

    Memory: bounded whatever the number of cells, n_boot or n_perm. The GPU path is chunked to
    gpu_mem_budget_mb of GPU memory; the CPU path is streamed (see "Memory-safe streamed CPU kernels"
    above) and uses about min(cpu_mem_budget_mb, a few tens of MB) of working arrays, split across the
    workers when n_jobs > 1. Measured 2026-10-03 (src/bench_sweep.py -> results/tables/compute_benchmark_sweep.csv):
    2,000 cells x 2,000 bootstrap reps x N=96 -- the workload that used 16.3 GB before the fix -- peaks at
    0.46 GB of committed memory for the whole Python process on the CPU backend (0.13 GB of it resident RAM) and
    1.21 GB on the GPU backend (0.46 GB resident). Almost all of that is the fixed cost of the Python libraries
    (~0.43 GB) and, on the GPU, the CUDA/CuPy libraries (~0.4 GB) plus the GPU memory pool (~0.09 GB), which
    Windows charges as commit; the CPU kernel itself adds about 15 MB. Even 2,000 cells x 8,000 permutations x
    N=96 (37 GB in the old kernel) stays at 0.45 GB (CPU) / 1.24 GB (GPU).

    Parameters
    ----------
    X, Y : array-like, shape (C, T) -- C cells (signal, target, lag combinations) x up to T raw
        monthly values each. Need not be pre-trimmed: entries outside valid_mask are ignored
        entirely (their actual values, even NaN, never matter), so the caller can simply pad every
        cell's time series to a common T with anything.
    valid_mask : array-like bool, shape (C, T) -- True at every (cell, month) position that is a
        real, usable observation for that cell (already dev-sample-filtered, non-COVID, look-ahead
        gated, etc. -- whatever the caller already decided). Column ORDER matters within a row (this
        is a time series for the moving-block bootstrap), so valid positions must already be in
        chronological order; they need not be contiguous.
    n_perm : exact-permutation two-sided p-value replications. 0 skips the permutation step
        entirely (p_perm comes back all-NaN) -- it is the more expensive of the two MC steps, so a
        caller that only wants the bootstrap CI should pass n_perm=0 rather than pay for it unused.
    n_boot, block, seed, ci : moving-block bootstrap params (Kunsch 1989 / Efron 1979); block is in
        the same units as one column of X/Y (months, for this project). n_boot=0 skips the bootstrap
        (ci_lo / ci_hi come back all-NaN) -- e.g. a caller that only wants the permutation p-value.
    backend : 'gpu' (CuPy float32, batched + chunked to fit gpu_mem_budget_mb; falls back to CPU
        with a warning if CuPy/the GPU is not actually available), 'cpu' (plain float64 numpy,
        streamed, optionally joblib-parallel across n-groups when n_jobs>1), or 'auto' (gpu if a
        working CuPy GPU is found, else cpu, no warning -- the normal default). If the GPU fails
        part-way (out of memory, driver error, ...) a RuntimeWarning is issued, the cells that already
        finished on the GPU are kept, and ONLY the unfinished cells are redone on the streamed CPU
        kernel; the `backend` column says which rows ran where.
    n_jobs : CPU path only (ignored when the GPU actually runs): joblib parallelism across the
        groups of same-length cells described below. Capped at MC_MAX_JOBS (3) here, whatever is
        asked, because every worker is a whole extra Python process (crash audit 2026-10-03).
    cpu_mem_budget_mb : cap on the working arrays of one streamed CPU call (shared by the workers, so
        each gets budget / n_workers). The default (256) is far more than the kernels need; a tiny value
        just means smaller blocks (slower, same results to within the last bit -- see the note above).
    min_n : cells with fewer than `min_n` valid months get NaN for everything (not even r_obs) --
        default max(block, 8), i.e. "need at least one full bootstrap block and a handful of points".

    Returns
    -------
    DataFrame, one row per input cell, same order as X/Y's rows, columns:
        n        -- valid months used (= valid_mask.sum(axis=1))
        r_obs    -- exact Pearson r on the real (unresampled) data, float64 CPU always, identical
                    regardless of `backend` (this is the invariant tests/test_sweep_gpu.py checks)
        p_perm   -- exact-permutation two-sided p-value, (1 + #{|r_perm|>=|r_obs|}) / (n_perm+1);
                    NaN when n_perm==0 or the cell was below min_n / had zero variance
        ci_lo, ci_hi -- moving-block bootstrap percentile CI for r at level `ci` (default 90%);
                    NaN when n_boot==0
        backend  -- "gpu" or "cpu", whichever actually computed THAT row's MC values (a GPU failure
                    mid-run falls back to CPU for just the cells that had not finished, not the whole call)

    GPU vs CPU reproducibility: see the module note above mc_stats -- same backend + same seed always
    reproduces; GPU and CPU draw genuinely different random permutations/resamples from each other
    (different bit generators), so their p_perm/CI outputs will be close but not bit-identical. They
    are built to agree STATISTICALLY (within Monte Carlo sampling error for the n_perm/n_boot used),
    which is what tests/test_sweep_gpu.py's parity test checks, not bit-for-bit equality.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    mask = np.asarray(valid_mask, dtype=bool)
    if X.shape != mask.shape or Y.shape != mask.shape:
        raise ValueError(f"X {X.shape}, Y {Y.shape}, and valid_mask {mask.shape} must all have the same shape")
    if min_n is None:
        min_n = DEFAULT_MC_MIN_N
    if backend not in ("auto", "gpu", "cpu"):
        raise ValueError(f"mc_stats backend must be 'auto', 'gpu', or 'cpu', got {backend!r}")
    n_perm = _as_count(n_perm, "n_perm")
    n_boot = _as_count(n_boot, "n_boot")

    C = X.shape[0]
    n_per_cell = mask.sum(axis=1)
    do_perm = n_perm > 0

    r_obs = np.full(C, np.nan)
    p_perm = np.full(C, np.nan)
    ci_lo = np.full(C, np.nan)
    ci_hi = np.full(C, np.nan)
    backend_col = np.full(C, "", dtype=object)

    groups: dict = {}
    for i in range(C):
        n = int(n_per_cell[i])
        if n >= min_n:
            groups.setdefault(n, []).append(i)
    # Cells below min_n: left as all-NaN/"" -- exactly like sweep()'s own eligibility gate, nothing
    # silently invented for a cell with too little history to resample meaningfully.

    cp = _resolve_mc_backend(backend)   # resolved ONCE per call, so the "GPU not available" warning is issued once
    n_workers = _mc_n_jobs(n_jobs)
    use_pool = cp is None and n_workers > 1 and len(groups) > 1
    run_kwargs = dict(
        do_perm=do_perm, n_perm=n_perm, n_boot=n_boot, block=block, seed=seed, ci=ci,
        gpu_mem_budget_mb=gpu_mem_budget_mb,
        cpu_mem_budget_mb=cpu_mem_budget_mb / (n_workers if use_pool else 1),
    )

    def group_inputs(n, idxs):
        """The (G, n) time-ordered x and y arrays of one group -- built one group at a time."""
        return _extract_valid(X[idxs], mask[idxs], n), _extract_valid(Y[idxs], mask[idxs], n)

    if use_pool:
        # CPU path, multiple n-groups, parallelism asked for: joblib across groups (embarrassingly
        # parallel -- a 2016 excess_natl-vs-hedged_sleeveA cell's bootstrap does not touch a 2019
        # bizjet_yoy-vs-strip_total_win_yoy cell's), biggest groups first so the workers finish together.
        # Never used on the GPU path: one process already owns the device, and CuPy is not
        # fork/thread-safe to hand across joblib workers here. At most MC_MAX_JOBS workers.
        ordered = sorted(groups.items(), key=lambda kv: -(len(kv[1]) * kv[0]))
        out = Parallel(n_jobs=n_workers)(
            delayed(_run_group)(idxs, *group_inputs(n, idxs), n, cp=None, **run_kwargs)
            for n, idxs in ordered
        )
    else:
        out = [_run_group(idxs, *group_inputs(n, idxs), n, cp=cp, **run_kwargs) for n, idxs in groups.items()]

    for idxs, obs, lo, hi, p, be in out:
        r_obs[idxs] = obs
        ci_lo[idxs] = lo
        ci_hi[idxs] = hi
        p_perm[idxs] = p
        backend_col[idxs] = be

    return pd.DataFrame({
        "n": n_per_cell.astype(int), "r_obs": r_obs, "p_perm": p_perm,
        "ci_lo": ci_lo, "ci_hi": ci_hi, "backend": backend_col,
    })


def _corr_stats(x: np.ndarray, y: np.ndarray) -> dict:
    if len(x) < DEFAULT_MIN_N_CORR or np.std(x) == 0 or np.std(y) == 0:
        return dict(pearson_r=np.nan, pearson_p=np.nan, spearman_rho=np.nan, spearman_p=np.nan)
    from scipy.stats import pearsonr, spearmanr   # lazy: see the note at the top of the file
    try:
        r, p = pearsonr(x, y)
    except Exception:
        r, p = np.nan, np.nan
    try:
        rho, ps = spearmanr(x, y)
    except Exception:
        rho, ps = np.nan, np.nan
    return dict(pearson_r=float(r), pearson_p=float(p), spearman_rho=float(rho), spearman_p=float(ps))


def _split_half(x: np.ndarray, y: np.ndarray, months: pd.PeriodIndex, half1, half2, min_n=DEFAULT_SPLIT_MIN_N):
    p1a, p1b = pd.Period(half1[0], "M"), pd.Period(half1[1], "M")
    p2a, p2b = pd.Period(half2[0], "M"), pd.Period(half2[1], "M")
    m1 = (months >= p1a) & (months <= p1b)
    m2 = (months >= p2a) & (months <= p2b)
    n1, n2 = int(m1.sum()), int(m2.sum())
    r1 = r2 = np.nan
    if n1 >= min_n and np.std(x[m1]) > 0 and np.std(y[m1]) > 0:
        r1 = float(np.corrcoef(x[m1], y[m1])[0, 1])
    if n2 >= min_n and np.std(x[m2]) > 0 and np.std(y[m2]) > 0:
        r2 = float(np.corrcoef(x[m2], y[m2])[0, 1])
    same_sign = np.nan
    if not np.isnan(r1) and not np.isnan(r2) and r1 != 0 and r2 != 0:
        same_sign = bool(np.sign(r1) == np.sign(r2))
    return r1, n1, r2, n2, same_sign


def sweep(X_df: pd.DataFrame, Y_df: pd.DataFrame, lags, meta: dict) -> pd.DataFrame:
    """
    Run the full correlation sweep.

    Parameters
    ----------
    X_df : DataFrame, index = monthly dates/periods, one column per signal (raw monthly values,
        NOT pre-lagged -- the lag shift happens in here).
    Y_df : DataFrame, same monthly index, one column per target.
    lags : iterable[int] -- e.g. range(-2, 7) for k = -2..+6.
    meta : dict with (all optional except where noted):
        category        : {signal_name: category_str}            (required for useful output)
        target_type     : {target_name: 'descriptive'|'tradeable'} (required; default 'descriptive')
        covid_flag      : Series indexed like X_df/Y_df, 1 where the month is skipped
        public_date     : DataFrame shaped like X_df, datetime64 "became public" date per cell
                          (only consulted for tradeable targets)
        decision_time   : DataFrame shaped like Y_df, datetime64 decision timestamp per cell
                          (only consulted for tradeable targets)
        block_months, n_boot, seed, ci : bootstrap params (defaults 6, 2000, 42, 0.90)
        min_n           : minimum N to trust p/q (default 12; rows below this are still
                          returned, flagged low_n=True, but excluded from "top" selections)
        split_half1, split_half2 : (start,end) month strings, default 2016-2019 / 2022-2024
        n_jobs          : joblib parallelism over signals (default 1) -- CPU-only analytic stats
                          (Pearson/Spearman/p); per the owner's compute plan this should stay <= 6.
                          The Monte Carlo pass (bootstrap CI / permutation p) uses at most
                          MC_MAX_JOBS (3) workers whatever this is, and none at all on the GPU
        n_perm          : exact permutation-test replications for an additional Monte Carlo
                          p-value, column p_perm, plus q_bh_perm (its own BH-FDR pass) (default
                          0 = off; this is extra, optional evidence -- the analytic pearson_p/q_bh
                          above are still the primary p/q)
        use_gpu         : try CuPy for the Monte Carlo steps (bootstrap CI, and permutation p-value
                          if n_perm>0) and fall back to the memory-safe streamed CPU kernels if it is
                          not installed, not working, or fails part-way (default True; set False to
                          force the plain-CPU path, e.g. for a fully offline/reproducible run). A
                          mid-run GPU failure keeps the chunks already finished on the GPU, redoes
                          only the unfinished cells on the CPU, and issues a RuntimeWarning
        gpu_mem_budget_mb : how much GPU memory the Monte Carlo steps are allowed to use at once,
                          chunking the work to stay under it (default 256 MB: as fast as 1.5 GB, and
                          Windows charges GPU memory to the process's committed memory too);
                          irrelevant when no GPU is used
        cpu_mem_budget_mb : cap on the working arrays of the streamed CPU Monte Carlo kernels
                          (default 256 MB; they normally need only a few MB, whatever n_boot / n_perm)

    Returns
    -------
    One row per (signal, target, lag) -- long DataFrame, BH-q already applied over the whole table.
    boot_ci_low/high (+ boot_backend: "gpu"/"cpu", whichever actually ran) are always present;
    p_perm and q_bh_perm only exist as columns at all when meta["n_perm"] > 0 (they are extra,
    optional Monte Carlo evidence, not a required output).
    """
    from statsmodels.stats.multitest import multipletests   # lazy: see the note at the top of the file
    lags = list(lags)
    category = meta.get("category", {})
    target_type = meta.get("target_type", {})
    block = meta.get("block_months", DEFAULT_BLOCK_MONTHS)
    n_boot = meta.get("n_boot", DEFAULT_N_BOOT)
    seed = meta.get("seed", DEFAULT_SEED)
    ci = meta.get("ci", DEFAULT_CI)
    min_n = meta.get("min_n", DEFAULT_MIN_N)
    half1 = meta.get("split_half1", DEFAULT_SPLIT_HALF1)
    half2 = meta.get("split_half2", DEFAULT_SPLIT_HALF2)
    n_jobs = meta.get("n_jobs", 1)
    n_perm = meta.get("n_perm", DEFAULT_N_PERM)
    use_gpu = meta.get("use_gpu", True)
    gpu_mem_budget_mb = meta.get("gpu_mem_budget_mb", DEFAULT_GPU_MEM_BUDGET_MB)
    cpu_mem_budget_mb = meta.get("cpu_mem_budget_mb", DEFAULT_CPU_MEM_BUDGET_MB)

    full_idx = _to_period_index(X_df.index).union(_to_period_index(Y_df.index)).sort_values()
    full_idx = pd.period_range(full_idx.min(), full_idx.max(), freq="M")

    X = X_df.copy()
    X.index = _to_period_index(X.index)
    X = X.reindex(full_idx)
    Y = Y_df.copy()
    Y.index = _to_period_index(Y.index)
    Y = Y.reindex(full_idx)

    covid = meta.get("covid_flag")
    if covid is not None:
        covid = covid.copy()
        covid.index = _to_period_index(covid.index)
        covid = covid.reindex(full_idx).fillna(0).astype(float).values != 0
    else:
        covid = np.zeros(len(full_idx), dtype=bool)

    pub = meta.get("public_date")
    if pub is not None:
        pub = pub.copy()
        pub.index = _to_period_index(pub.index)
        pub = pub.reindex(full_idx)

    dec = meta.get("decision_time")
    if dec is not None:
        dec = dec.copy()
        dec.index = _to_period_index(dec.index)
        dec = dec.reindex(full_idx)

    signals = list(X.columns)
    targets = list(Y.columns)
    n_months = len(full_idx)

    def process_signal(sig):
        rows = []
        x_full = X[sig].astype(float).values
        pub_full = pub[sig].values if (pub is not None and sig in pub.columns) else None
        cat = category.get(sig, "uncategorized")
        for tgt in targets:
            y_full = Y[tgt].astype(float).values
            ttype = target_type.get(tgt, "descriptive")
            dec_full = dec[tgt].values if (ttype == "tradeable" and dec is not None and tgt in dec.columns) else None
            for k in lags:
                xk = _shift_array(x_full, k)
                covid_k = _shift_array(covid.astype(float), k)
                covid_k = np.nan_to_num(covid_k, nan=1.0) != 0  # out-of-range history treated as "excluded"
                valid = ~np.isnan(xk) & ~np.isnan(y_full) & ~covid & ~covid_k

                gated_for_lookahead = False
                if ttype == "tradeable" and pub_full is not None and dec_full is not None:
                    gated_for_lookahead = True
                    pubk = _shift_array(pub_full, k)
                    with np.errstate(invalid="ignore"):
                        known = pubk < dec_full  # NaT comparisons are False -> conservative default
                    known = np.where(pd.isna(pubk) | pd.isna(dec_full), False, known)
                    valid = valid & known

                months_valid = full_idx[valid]
                x = xk[valid]
                y = y_full[valid]
                n = len(x)

                row = dict(
                    signal=sig, category=cat, target=tgt, target_type=ttype, lag=k,
                    is_contemporaneous=(k == 0), lookahead_gated=gated_for_lookahead,
                    n=n, low_n=(n < min_n), data_mined=True,
                    notes="descriptive, not tradeable" if ttype == "descriptive" else "",
                )
                stats = _corr_stats(x, y) if n >= DEFAULT_MIN_N_CORR else dict(
                    pearson_r=np.nan, pearson_p=np.nan, spearman_rho=np.nan, spearman_p=np.nan
                )
                row.update(stats)

                # Monte Carlo steps (bootstrap CI, optional permutation p) do NOT run here, one cell
                # at a time -- that is exactly the "one Python/GPU call per cell" pattern that makes
                # a GPU not worth using. Instead, eligible cells stash their own masked (x, y) arrays
                # under private keys and are resampled afterwards, batched across EVERY eligible
                # cell in the whole sweep in one mc_stats() call (see "mc_stats()" module note and
                # mc_stats' own docstring, further down this file). Ineligible cells are left as NaN
                # immediately, same as before.
                if n >= min_n and not np.isnan(stats["pearson_r"]):
                    row["_boot_x"] = x
                    row["_boot_y"] = y
                else:
                    row["boot_ci_low"] = np.nan
                    row["boot_ci_high"] = np.nan
                    row["boot_backend"] = ""
                row["boot_block_months"] = block
                row["boot_n_reps"] = n_boot
                row["boot_seed"] = seed
                row["boot_ci_level"] = ci

                r1, n1, r2, n2, same_sign = _split_half(x, y, months_valid, half1, half2)
                row["split_half1_r"] = r1
                row["split_half1_n"] = n1
                row["split_half2_r"] = r2
                row["split_half2_n"] = n2
                row["split_half_same_sign"] = same_sign

                rows.append(row)
        return rows

    if n_jobs and n_jobs > 1:
        results = Parallel(n_jobs=n_jobs)(delayed(process_signal)(s) for s in signals)
    else:
        results = [process_signal(s) for s in signals]

    flat = [r for sub in results for r in sub]

    # Monte Carlo pass -- ONE batched call to mc_stats() for every eligible cell at once (boot CI
    # always; p_perm too when n_perm > 0), GPU-accelerated when available (see mc_stats' docstring
    # and the "mc_stats()" module note above it). This is the only place in sweep() that ever
    # touches the GPU; everything above (Pearson/Spearman r, the t-test p) and below (BH-q) is
    # plain CPU float64, exactly as before.
    #
    # mc_stats wants fixed-width (C, T) arrays + a boolean mask rather than this function's own
    # ragged per-cell lists (cells have different numbers of valid months) -- so every eligible
    # row's already-masked "_boot_x"/"_boot_y" (produced above, no NaNs, already in chronological
    # order) is right-padded with NaN out to the longest eligible cell's length T, with `mc_mask`
    # marking which of those T slots are real. mc_stats regroups internally by valid-count anyway
    # (see its _extract_valid), so padding at the end (rather than lining cells up some cleverer
    # way) costs nothing but a little memory and is trivial to get right.
    eligible = [i for i, row in enumerate(flat) if "_boot_x" in row]
    for row in flat:
        if "_boot_x" not in row:
            row["boot_ci_low"] = np.nan
            row["boot_ci_high"] = np.nan
            row["boot_backend"] = ""
            row["p_perm"] = np.nan

    if eligible:
        lens = [len(flat[i]["_boot_x"]) for i in eligible]
        T = max(lens)
        n_elig = len(eligible)
        Xpad = np.full((n_elig, T), np.nan, dtype=np.float64)
        Ypad = np.full((n_elig, T), np.nan, dtype=np.float64)
        mc_mask = np.zeros((n_elig, T), dtype=bool)
        for j, i in enumerate(eligible):
            L = lens[j]
            Xpad[j, :L] = flat[i]["_boot_x"]
            Ypad[j, :L] = flat[i]["_boot_y"]
            mc_mask[j, :L] = True

        mc_backend = "auto" if use_gpu else "cpu"
        mc = mc_stats(
            Xpad, Ypad, mc_mask,
            n_perm=(n_perm if n_perm and n_perm > 0 else 0), n_boot=n_boot, block=block, seed=seed,
            backend=mc_backend, ci=ci, gpu_mem_budget_mb=gpu_mem_budget_mb,
            cpu_mem_budget_mb=cpu_mem_budget_mb,
            n_jobs=_mc_n_jobs(n_jobs),   # at most MC_MAX_JOBS (3) workers for the Monte Carlo pass, whatever n_jobs is
            min_n=min(lens),
        )
        for j, i in enumerate(eligible):
            flat[i]["boot_ci_low"] = mc["ci_lo"].iat[j]
            flat[i]["boot_ci_high"] = mc["ci_hi"].iat[j]
            flat[i]["boot_backend"] = mc["backend"].iat[j]
            flat[i]["p_perm"] = mc["p_perm"].iat[j]  # NaN throughout when n_perm == 0 (off)

    for row in flat:
        row.pop("_boot_x", None)
        row.pop("_boot_y", None)

    out = pd.DataFrame(flat)
    if not (n_perm and n_perm > 0):
        out = out.drop(columns=["p_perm"])  # extra, optional column: omit entirely when never requested

    out["q_bh"] = np.nan
    mask = out["pearson_p"].notna()
    if mask.sum() > 0:
        _, qvals, _, _ = multipletests(out.loc[mask, "pearson_p"].values, method="fdr_bh")
        out.loc[mask, "q_bh"] = qvals

    out["q_bh_spearman"] = np.nan
    mask_s = out["spearman_p"].notna()
    if mask_s.sum() > 0:
        _, qvals_s, _, _ = multipletests(out.loc[mask_s, "spearman_p"].values, method="fdr_bh")
        out.loc[mask_s, "q_bh_spearman"] = qvals_s

    # q_bh_perm: BH-FDR over the SAME family definition as q_bh (every cell with a computable exact
    # p-value) but applied to p_perm instead of the analytic t-test pearson_p -- reported side by
    # side (per notes/ANALYSIS_PLAN.md "GPU SWEEP PASS") so a reader can see whether the exact
    # permutation p-value (no i.i.d./normality assumption, but itself only as fine-grained as
    # 1/(n_perm+1)) agrees with the analytic one, NOT as a replacement for q_bh.
    if "p_perm" in out.columns:
        out["q_bh_perm"] = np.nan
        mask_p = out["p_perm"].notna()
        if mask_p.sum() > 0:
            _, qvals_p, _, _ = multipletests(out.loc[mask_p, "p_perm"].values, method="fdr_bh")
            out.loc[mask_p, "q_bh_perm"] = qvals_p

    return out
