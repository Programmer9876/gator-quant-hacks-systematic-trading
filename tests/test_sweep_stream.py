"""Tests for the memory-safe (streamed) Monte Carlo kernels in src/lib/sweep.py -- the 2026-10-03 crash fix
(docs/incidents/2026-10-03_memory_crash.md, results/crash_audit/memory_risk.md section 3B).

What went wrong: mc_stats' CPU path built one (cells x replications x months) array per group of
same-length cells -- 3 GB for 2000 x 2000 x 96, times ~5 temporaries = the 16.3 GB process that took the
laptop down -- and any GPU error threw away all finished GPU work and fell back to that same un-chunked
path. These tests pin down the fix:

  1. same numbers as before (a frozen copy of the OLD kernels is the oracle -- "legacy_*" below);
  2. results do not depend on how the work is chunked (tiny memory budgets give the same answers);
  3. memory really is bounded (tracemalloc peaks; the biggest array a kernel is handed);
  4. mc_stats(n_boot=0) works (it used to raise IndexError);
  5. the Monte Carlo joblib pool never has more than 3 workers;
  6. a GPU failure keeps the chunks that finished and redoes ONLY the unfinished cells on the streamed CPU
     kernel (tested with a fake CuPy so it needs no GPU, plus one test on the real GPU if there is one).

Run: python -m pytest -q tests/test_sweep_stream.py
(Each test is small; the whole file takes about a minute. No GPU is needed except for the one marked test.)
"""
from __future__ import annotations

import tracemalloc
import types
import warnings

import numpy as np
import pandas as pd
import pytest

import src.lib.sweep as sw
from src.lib.sweep import mc_stats

GPU_AVAILABLE = sw._gpu() is not None
requires_gpu = pytest.mark.skipif(not GPU_AVAILABLE, reason="no working CuPy/CUDA GPU on this machine")


# ===================================================================================================
# The ORACLE: a frozen, line-for-line copy of the pre-fix (un-chunked) CPU implementation. It builds the
# full (cells, reps, n) arrays, so it must only ever be called on small inputs.
# ===================================================================================================
def legacy_block_bootstrap_indices(n, block, n_reps, seed):
    max_start = n - block
    n_blocks = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, max_start + 1, size=(n_reps, n_blocks))
    offsets = np.arange(block)
    return (starts[:, :, None] + offsets[None, None, :]).reshape(n_reps, n_blocks * block)[:, :n]


def legacy_permutation_indices(n, n_perm, seed):
    rng = np.random.default_rng(seed + 1_000_003)
    return np.argsort(rng.random((n_perm, n)), axis=1)


def legacy_bootstrap_ci_batch(xp, X, Y, idx, ci):
    xb = X[:, idx]
    yb = Y[:, idx]
    xm = xb.mean(axis=2, keepdims=True)
    ym = yb.mean(axis=2, keepdims=True)
    cov = ((xb - xm) * (yb - ym)).mean(axis=2)
    sx = xb.std(axis=2)
    sy = yb.std(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = cov / (sx * sy)
    lo_q, hi_q = (1 - ci) / 2 * 100, (1 - (1 - ci) / 2) * 100
    return xp.percentile(r, lo_q, axis=1), xp.percentile(r, hi_q, axis=1)


def legacy_permutation_pvalue_batch(xp, X, Y, perm_idx, obs_r):
    xm = X.mean(axis=1, keepdims=True)
    xc = X - xm
    sx = xc.std(axis=1)
    yp = Y[:, perm_idx]
    ym = yp.mean(axis=2, keepdims=True)
    yc = yp - ym
    sy = yc.std(axis=2)
    cov = (xc[:, None, :] * yc).mean(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        r_perm = cov / (sx[:, None] * sy)
    n_perm = perm_idx.shape[0]
    count = (xp.abs(r_perm) >= xp.abs(obs_r)[:, None]).sum(axis=1)
    return (count + 1) / (n_perm + 1)


def legacy_block_bootstrap_ci(x, y, block, n_reps, seed, ci):
    n = len(x)
    if n < max(block, sw.DEFAULT_SPLIT_MIN_N) or np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan
    idx = legacy_block_bootstrap_indices(n, block, n_reps, seed)
    xb, yb = x[idx], y[idx]
    xm, ym = xb.mean(axis=1, keepdims=True), yb.mean(axis=1, keepdims=True)
    cov = ((xb - xm) * (yb - ym)).mean(axis=1)
    sx, sy = xb.std(axis=1), yb.std(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = cov / (sx * sy)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return np.nan, np.nan
    lo_q, hi_q = (1 - ci) / 2 * 100, (1 - (1 - ci) / 2) * 100
    return float(np.percentile(r, lo_q)), float(np.percentile(r, hi_q))


def legacy_extract_valid(arr, mask, n):
    order = np.argsort(~mask, axis=1, kind="stable")[:, :n]
    return np.take_along_axis(arr, order, axis=1)


def legacy_obs_r(x, y):
    xm, ym = x.mean(axis=1, keepdims=True), y.mean(axis=1, keepdims=True)
    xc, yc = x - xm, y - ym
    sx, sy = xc.std(axis=1), yc.std(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (xc * yc).mean(axis=1) / (sx * sy)


def legacy_cpu_mc_stats(X, Y, valid_mask, n_perm, n_boot, block=6, seed=42, ci=0.90, min_n=8):
    """The old mc_stats(backend='cpu', n_jobs=1), group by group, un-chunked. (n_boot must be > 0: the old
    code hard-coded do_boot=True and crashed for 0 -- that is bug #4 above.)"""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    mask = np.asarray(valid_mask, dtype=bool)
    C = X.shape[0]
    n_per_cell = mask.sum(axis=1)
    r_obs, p_perm, ci_lo, ci_hi = (np.full(C, np.nan) for _ in range(4))
    groups: dict = {}
    for i in range(C):
        n = int(n_per_cell[i])
        if n >= min_n:
            groups.setdefault(n, []).append(i)
    for n, idxs in groups.items():
        xg = legacy_extract_valid(X[idxs], mask[idxs], n)
        yg = legacy_extract_valid(Y[idxs], mask[idxs], n)
        obs = legacy_obs_r(xg, yg)
        lo = np.full(len(idxs), np.nan)
        hi = np.full(len(idxs), np.nan)
        p = np.full(len(idxs), np.nan)
        can_boot = n >= block
        if can_boot:
            lo, hi = legacy_bootstrap_ci_batch(np, xg, yg, legacy_block_bootstrap_indices(n, block, n_boot, seed), ci)
        if n_perm > 0:
            p = legacy_permutation_pvalue_batch(np, xg, yg, legacy_permutation_indices(n, n_perm, seed), obs)
        if can_boot:
            for j in np.nonzero(~(np.isfinite(lo) & np.isfinite(hi)))[0]:
                lo[j], hi[j] = legacy_block_bootstrap_ci(xg[j], yg[j], block, n_boot, seed, ci)
        r_obs[idxs], ci_lo[idxs], ci_hi[idxs], p_perm[idxs] = obs, lo, hi, p
    return pd.DataFrame({"n": n_per_cell.astype(int), "r_obs": r_obs, "p_perm": p_perm,
                         "ci_lo": ci_lo, "ci_hi": ci_hi})


# ------------------------------------------------------------------ synthetic cells
def make_cells(n_cells: int, seed: int = 0, n_lo: int = 20, n_hi: int = 150, T: int = 150):
    """n_cells synthetic (signal, target) pairs with varied N (n_lo..n_hi valid months, left-packed with
    NaN padding, as sweep() builds them) and true correlation in (-0.8, 0.8). Returns (X, Y, mask)."""
    rng = np.random.default_rng(seed)
    ns = rng.integers(n_lo, n_hi + 1, size=n_cells)
    true_r = rng.uniform(-0.8, 0.8, size=n_cells)
    X = np.full((n_cells, T), np.nan)
    Y = np.full((n_cells, T), np.nan)
    mask = np.zeros((n_cells, T), dtype=bool)
    for i, (n, r) in enumerate(zip(ns, true_r)):
        x = rng.normal(size=n)
        z = rng.normal(size=n)
        X[i, :n] = x
        Y[i, :n] = r * x + np.sqrt(max(1 - r ** 2, 1e-6)) * z
        mask[i, :n] = True
    return X, Y, mask


def same_group_cells(n_cells: int, n: int, seed: int = 0):
    """n_cells cells that ALL have exactly n valid months (one big n-group) -- the shape of the real sweep's
    big groups (up to ~1,650 cells share one N). Returns (X, Y, mask) of shape (n_cells, n)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_cells, n))
    Y = 0.3 * X + rng.normal(size=(n_cells, n))
    return X, Y, np.ones((n_cells, n), dtype=bool)


@pytest.fixture(scope="module")
def cells80():
    return make_cells(80, seed=11)


def assert_frames_identical(a: pd.DataFrame, b: pd.DataFrame, cols=("n", "r_obs", "p_perm", "ci_lo", "ci_hi")):
    for c in cols:
        np.testing.assert_array_equal(a[c].to_numpy(), b[c].to_numpy(), err_msg=f"column {c} differs")


# ===================================================================================================
# 1. Same numbers as before
# ===================================================================================================
@pytest.mark.parametrize("n_perm,n_boot,seed", [(500, 300, 3), (300, 800, 42)])
def test_streamed_cpu_is_bitwise_identical_to_legacy_on_small_inputs(cells80, n_perm, n_boot, seed):
    """On small inputs a whole group fits in one block, so the streamed path runs the old arithmetic on the
    old random plans: every column must be IDENTICAL (not just close) to the frozen un-chunked oracle."""
    X, Y, mask = cells80
    old = legacy_cpu_mc_stats(X, Y, mask, n_perm=n_perm, n_boot=n_boot, seed=seed)
    new = mc_stats(X, Y, mask, n_perm=n_perm, n_boot=n_boot, seed=seed, backend="cpu")
    assert_frames_identical(old, new)
    assert (new["backend"].isin(["cpu", ""])).all()


def test_in_place_kernels_are_bitwise_the_old_arithmetic():
    """The memory-saving in-place operations in _bootstrap_r_batch / _permutation_count_batch must give
    exactly the numbers of the old out-of-place code, for any number of cells in the call (1 cell and
    several cells take different numpy summation paths, so both are checked)."""
    rng = np.random.default_rng(5)
    n = 37
    idx = legacy_block_bootstrap_indices(n, 6, 120, seed=1)
    perm = legacy_permutation_indices(n, 150, seed=1)
    for n_cells in (1, 2, 5, 33):
        X = rng.normal(size=(n_cells, n))
        Y = 0.4 * X + rng.normal(size=(n_cells, n))
        obs = legacy_obs_r(X, Y)
        lo_old, hi_old = legacy_bootstrap_ci_batch(np, X, Y, idx, 0.9)
        lo_new, hi_new = sw._bootstrap_ci_batch(np, X, Y, idx, 0.9)
        np.testing.assert_array_equal(lo_old, lo_new)
        np.testing.assert_array_equal(hi_old, hi_new)
        p_old = legacy_permutation_pvalue_batch(np, X, Y, perm, obs)
        p_new = sw._permutation_pvalue_batch(np, X, Y, perm, obs)
        np.testing.assert_array_equal(p_old, p_new)


@pytest.mark.parametrize("block_sizes", [(1,), (7,), (100, 300, 1, 599), (1000,)])
def test_streamed_permutation_draws_are_the_rows_of_the_oneshot_plan(block_sizes):
    """The streamed kernel relies on this numpy property: consecutive rng.random((b, n)) draws are exactly the
    consecutive rows of one rng.random((total, n)) draw, so the block-by-block permutation plan IS the
    old one-shot plan (and a numpy upgrade that broke it would be caught here)."""
    n, seed, total = 13, 7, 1000
    rng = np.random.default_rng(seed + 1_000_003)
    pieces, done, k = [], 0, 0
    while done < total:
        b = min(block_sizes[k % len(block_sizes)], total - done)
        pieces.append(np.argsort(rng.random((b, n)), axis=1))
        done += b
        k += 1
    np.testing.assert_array_equal(np.concatenate(pieces, axis=0), legacy_permutation_indices(n, total, seed))


# ===================================================================================================
# 2. Results do not depend on the chunking
# ===================================================================================================
@pytest.mark.parametrize("budget_mb", [0.001, 0.05, 4])
def test_results_do_not_depend_on_the_memory_budget(cells80, budget_mb):
    """A tiny budget forces 1-cell chunks and a few replications per block (thousands of blocks); the answers
    must not change: p_perm exactly (it is a count), the CI endpoints to float64 rounding (numpy adds up a
    reduction in a shape-dependent order, ~1e-16)."""
    X, Y, mask = (a[:24] for a in cells80)
    ref = legacy_cpu_mc_stats(X, Y, mask, n_perm=150, n_boot=100, seed=9)
    got = mc_stats(X, Y, mask, n_perm=150, n_boot=100, seed=9, backend="cpu", cpu_mem_budget_mb=budget_mb)
    np.testing.assert_array_equal(ref["p_perm"].to_numpy(), got["p_perm"].to_numpy())
    np.testing.assert_array_equal(ref["r_obs"].to_numpy(), got["r_obs"].to_numpy())
    np.testing.assert_allclose(ref["ci_lo"].to_numpy(), got["ci_lo"].to_numpy(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(ref["ci_hi"].to_numpy(), got["ci_hi"].to_numpy(), rtol=0, atol=1e-12)


def test_randomised_shapes_and_budgets_match_the_legacy_oracle():
    """Property-style: 14 random problems (1-39 cells, N from 8 to ~70, any n_perm / n_boot / block, memory
    budgets from half a kilobyte to 256 MB, so every block boundary and ragged last block gets exercised) must
    reproduce the frozen un-chunked oracle: p_perm exactly, everything else to float64 rounding. (A 160-case
    run of this at the time of the fix gave 0 p-value mismatches and a worst difference of 6.7e-16.)"""
    rng = np.random.default_rng(2026)
    for _ in range(14):
        C = int(rng.integers(1, 40))
        n_lo = int(rng.integers(8, 30))
        n_hi = n_lo + int(rng.integers(0, 40))
        X, Y, mask = make_cells(C, seed=int(rng.integers(1_000_000)), n_lo=n_lo, n_hi=n_hi, T=n_hi)
        n_perm, n_boot = int(rng.integers(1, 260)), int(rng.integers(1, 260))
        seed, block = int(rng.integers(1, 1000)), int(rng.integers(2, 9))
        budget = float(rng.choice([0.0005, 0.003, 0.02, 0.2, 4.0, 256.0]))
        old = legacy_cpu_mc_stats(X, Y, mask, n_perm=n_perm, n_boot=n_boot, block=block, seed=seed, min_n=max(block, 8))
        new = mc_stats(X, Y, mask, n_perm=n_perm, n_boot=n_boot, block=block, seed=seed, backend="cpu",
                       cpu_mem_budget_mb=budget, min_n=max(block, 8))
        ctx = f"C={C} n={n_lo}..{n_hi} n_perm={n_perm} n_boot={n_boot} block={block} budget={budget}MB"
        np.testing.assert_array_equal(old["p_perm"].to_numpy(), new["p_perm"].to_numpy(), err_msg=ctx)
        np.testing.assert_array_equal(old["n"].to_numpy(), new["n"].to_numpy(), err_msg=ctx)
        for col in ("r_obs", "ci_lo", "ci_hi"):
            np.testing.assert_allclose(old[col].to_numpy(), new[col].to_numpy(), rtol=0, atol=1e-12, err_msg=f"{col}: {ctx}")


def test_one_big_group_streamed_in_many_blocks_matches_oneshot_kernels():
    """60 cells that all share n=40 (one big group): streamed in many cell chunks x rep blocks must equal the
    one-shot kernels on the same plans."""
    X, Y, _ = same_group_cells(60, 40, seed=2)
    obs = legacy_obs_r(X, Y)
    idx = legacy_block_bootstrap_indices(40, 6, 120, seed=4)
    perm = legacy_permutation_indices(40, 200, seed=4)
    lo0, hi0 = legacy_bootstrap_ci_batch(np, X, Y, idx, 0.9)
    p0 = legacy_permutation_pvalue_batch(np, X, Y, perm, obs)
    for budget in (3_000, 60_000, 1 << 20):               # bytes: absurdly small .. small
        lo1, hi1 = sw._bootstrap_ci_streamed(X, Y, idx, 0.9, budget)
        p1 = sw._permutation_pvalue_streamed(X, Y, obs, 200, 4, budget)
        np.testing.assert_allclose(lo0, lo1, rtol=0, atol=1e-12)
        np.testing.assert_allclose(hi0, hi1, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(p0, p1)


def test_stream_shape_respects_budget_and_covers_everything():
    """_stream_shape never asks for an array bigger than its cap, and its chunks x blocks tile the work."""
    for n_cells, n_reps, n, budget in [(2000, 2000, 96, 256 << 20), (1649, 100_000, 76, 256 << 20),
                                       (5, 10, 30, 1000), (1, 1, 3, 1), (31_758, 2000, 12, 64 << 20)]:
        for n_arrays, keep in [(3, 16 * n_reps), (2, 0)]:
            cb, rb = sw._stream_shape(n_cells, n_reps, n, budget, n_arrays=n_arrays, keep_bytes_per_cell=keep)
            assert 1 <= cb <= min(n_cells, sw.CPU_MAX_CELLS_PER_CHUNK)
            assert 1 <= rb <= n_reps
            cap = max(8 * n, min(sw.CPU_BLOCK_BYTES, budget // (2 * n_arrays)))   # at least one row
            assert cb * rb * n * 8 <= cap
            if keep:
                assert max(cb * keep, keep) <= max(budget // 2, keep)


# ===================================================================================================
# 3. Memory really is bounded
# ===================================================================================================
def _traced_peak_mb(fn):
    """Peak numpy/python allocation (MB) while fn() runs. numpy reports its buffers to tracemalloc."""
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        fn()
        return tracemalloc.get_traced_memory()[1] / 2**20
    finally:
        tracemalloc.stop()


def test_tracemalloc_sees_numpy_buffers():
    """Sanity check of the measuring tool itself (otherwise the memory tests below could pass vacuously)."""
    peak = _traced_peak_mb(lambda: np.ones((1000, 1000)).sum())      # 8 MB array
    assert 7.5 < peak < 40


def test_bootstrap_memory_is_bounded_and_does_not_grow_with_the_number_of_cells():
    """THE crash workload, scaled down 20x: 100 cells x 2000 reps x N=96 would need 5.04 x 0.15 GB = 0.8 GB in the
    old kernel (measured multiplier). Streamed: tens of MB, and 4x more cells does not mean more memory."""
    n, reps = 96, 2000
    X, Y, mask = same_group_cells(100, n, seed=1)
    X4, Y4, mask4 = same_group_cells(400, n, seed=1)
    old_would_need_mb = 5.04 * 100 * reps * n * 8 / 2**20
    peak_small = _traced_peak_mb(lambda: mc_stats(X, Y, mask, n_perm=0, n_boot=reps, backend="cpu"))
    peak_big = _traced_peak_mb(lambda: mc_stats(X4, Y4, mask4, n_perm=0, n_boot=reps, backend="cpu"))
    assert old_would_need_mb > 700
    assert peak_small < 60, f"streamed bootstrap peaked at {peak_small:.0f} MB"
    assert peak_big < 60, f"streamed bootstrap with 4x the cells peaked at {peak_big:.0f} MB"
    assert peak_big < 2.0 * peak_small + 10


def test_permutation_memory_does_not_grow_with_n_perm():
    """20 cells x N=16: 2,000 vs 60,000 permutations. The old kernel needed 3 x C*n_perm*n*8 bytes (0.23 GB at 60,000;
    ~300 GB for the real sweep's biggest group at 100,000). Streamed: the same few MB either way."""
    X, Y, mask = same_group_cells(20, 16, seed=3)
    peak_small = _traced_peak_mb(lambda: mc_stats(X, Y, mask, n_perm=2_000, n_boot=0, backend="cpu"))
    peak_big = _traced_peak_mb(lambda: mc_stats(X, Y, mask, n_perm=60_000, n_boot=0, backend="cpu"))
    assert 3 * 20 * 60_000 * 16 * 8 / 2**20 > 400          # what the old kernel would have needed
    assert peak_big < 30, f"60,000 permutations peaked at {peak_big:.0f} MB"
    assert peak_big < peak_small + 15


def test_no_kernel_call_ever_gets_a_giant_array(monkeypatch):
    """Spy on the kernels: whatever the problem size, every call must be handed a (cells x perms x n) block
    that fits the block budget -- this is the 'never materialise cells x permutations x n' rule, checked
    directly rather than through a memory measurement."""
    seen = []
    real_count = sw._permutation_count_batch
    real_r = sw._bootstrap_r_batch

    def spy_count(xp, X, Y, perm_idx, obs_r):
        seen.append(X.shape[0] * perm_idx.shape[0] * X.shape[1] * 8)
        return real_count(xp, X, Y, perm_idx, obs_r)

    def spy_r(xp, X, Y, idx):
        seen.append(X.shape[0] * idx.shape[0] * X.shape[1] * 8)
        return real_r(xp, X, Y, idx)

    monkeypatch.setattr(sw, "_permutation_count_batch", spy_count)
    monkeypatch.setattr(sw, "_bootstrap_r_batch", spy_r)
    X, Y, mask = same_group_cells(300, 40, seed=6)
    total_if_unchunked = 300 * 3000 * 40 * 8                 # ~288 MB for the perm array alone
    mc_stats(X, Y, mask, n_perm=3000, n_boot=1500, backend="cpu")
    assert len(seen) > 20, "expected many small blocks"
    assert max(seen) <= sw.CPU_BLOCK_BYTES * 1.01
    assert total_if_unchunked > 50 * max(seen)


def test_refuses_a_bootstrap_plan_over_1gb():
    """The shared resample plan is (n_boot, n) int64s; a silly n_boot must fail loudly, not allocate."""
    x = np.random.default_rng(0).normal(size=(2, 100))
    with pytest.raises(MemoryError, match="refusing"):
        mc_stats(x, x[::-1], np.ones((2, 100), bool), n_perm=0, n_boot=2_000_000, backend="cpu")


# ===================================================================================================
# 4. n_boot = 0 (the old IndexError) and other degenerate inputs
# ===================================================================================================
def test_n_boot_zero_does_not_crash_and_leaves_ci_nan(cells80):
    X, Y, mask = cells80
    out = mc_stats(X, Y, mask, n_perm=200, n_boot=0, backend="cpu", seed=1)
    assert out["ci_lo"].isna().all() and out["ci_hi"].isna().all()
    assert out["p_perm"].notna().sum() >= 70                   # the permutation step still ran
    assert out["r_obs"].notna().sum() >= 70
    # and the permutation numbers equal what a bootstrap-too run gives
    both = mc_stats(X, Y, mask, n_perm=200, n_boot=100, backend="cpu", seed=1)
    np.testing.assert_array_equal(out["p_perm"].to_numpy(), both["p_perm"].to_numpy())


def test_both_steps_off_returns_only_r_obs(cells80):
    X, Y, mask = cells80
    out = mc_stats(X, Y, mask, n_perm=0, n_boot=0, backend="cpu")
    assert out["p_perm"].isna().all() and out["ci_lo"].isna().all() and out["ci_hi"].isna().all()
    assert out["r_obs"].notna().sum() >= 70
    assert (out["backend"] == "").all()


@pytest.mark.parametrize("kw", [dict(n_perm=-1), dict(n_boot=-5), dict(n_boot=2.5), dict(n_perm=float("nan"))])
def test_bad_replication_counts_raise(kw):
    X, Y, mask = same_group_cells(3, 20)
    with pytest.raises(ValueError):
        mc_stats(X, Y, mask, backend="cpu", **kw)


def test_whole_number_floats_and_numpy_ints_are_accepted():
    X, Y, mask = same_group_cells(4, 20, seed=8)
    a = mc_stats(X, Y, mask, n_perm=np.int64(50), n_boot=np.float64(40), backend="cpu", seed=2)
    b = mc_stats(X, Y, mask, n_perm=50, n_boot=40, backend="cpu", seed=2)
    assert_frames_identical(a, b)


def test_zero_variance_cell_has_nan_p_perm_and_ci():
    """A constant series has no Pearson r, so no permutation p-value either (documented contract: NaN, not
    the 1/(n_perm+1) the old code returned because 'no permutation reached NaN')."""
    X, Y, mask = same_group_cells(4, 24, seed=4)
    X[1, :] = 3.0                                              # constant signal in cell 1
    out = mc_stats(X, Y, mask, n_perm=200, n_boot=100, backend="cpu", seed=1)
    assert np.isnan(out["r_obs"].iat[1]) and np.isnan(out["p_perm"].iat[1])
    assert np.isnan(out["ci_lo"].iat[1]) and np.isnan(out["ci_hi"].iat[1])
    assert out["p_perm"].drop(1).notna().all() and out["ci_lo"].drop(1).notna().all()


def test_sweep_with_n_boot_zero_runs_end_to_end():
    """sweep() passes meta['n_boot'] straight through: 0 must give NaN CI columns, not an IndexError."""
    rng = np.random.default_rng(0)
    months = pd.period_range("2016-01", periods=60, freq="M")
    X = pd.DataFrame({"s1": rng.normal(size=60), "s2": rng.normal(size=60)}, index=months)
    Y = pd.DataFrame({"t1": rng.normal(size=60)}, index=months)
    out = sw.sweep(X, Y, [0, 1], {"n_boot": 0, "use_gpu": False, "n_perm": 100, "category": {"s1": "a", "s2": "b"}})
    assert out["boot_ci_low"].isna().all() and out["boot_ci_high"].isna().all()
    assert out["p_perm"].notna().sum() == 4 and out["pearson_r"].notna().all()


# ===================================================================================================
# 5. At most 3 joblib workers for the Monte Carlo pass
# ===================================================================================================
def test_mc_n_jobs_is_capped_at_three():
    assert sw.MC_MAX_JOBS == 3
    got = [sw._mc_n_jobs(v) for v in (None, 0, -1, 1, 2, 3, 4, 6, 12, 64)]
    assert got == [1, 1, 1, 1, 2, 3, 3, 3, 3, 3]


class _RecordingParallel:
    """Stand-in for joblib.Parallel that runs the tasks inline and remembers how many workers were asked for."""
    calls: list = []

    def __init__(self, n_jobs=None, **kwargs):
        self.n_jobs = n_jobs

    def __call__(self, tasks):
        tasks = list(tasks)
        _RecordingParallel.calls.append((self.n_jobs, [getattr(f, "__name__", "?") for f, _, _ in tasks]))
        return [f(*a, **k) for f, a, k in tasks]


def test_mc_stats_never_asks_joblib_for_more_than_three_workers(monkeypatch, cells80):
    monkeypatch.setattr(sw, "Parallel", _RecordingParallel)
    _RecordingParallel.calls = []
    X, Y, mask = cells80
    for requested in (2, 6, 24):
        mc_stats(X, Y, mask, n_perm=20, n_boot=20, backend="cpu", n_jobs=requested)
    asked = [n for n, names in _RecordingParallel.calls if "_run_group" in names]
    assert asked == [2, 3, 3]


def test_sweep_caps_its_monte_carlo_pool_even_when_the_analytic_pool_uses_six(monkeypatch):
    monkeypatch.setattr(sw, "Parallel", _RecordingParallel)
    _RecordingParallel.calls = []
    rng = np.random.default_rng(1)
    months = pd.period_range("2015-01", periods=70, freq="M")
    X = pd.DataFrame({f"s{i}": rng.normal(size=70) for i in range(4)}, index=months)
    Y = pd.DataFrame({"t": rng.normal(size=70)}, index=months)
    sw.sweep(X, Y, range(-2, 7), {"n_boot": 30, "n_jobs": 6, "use_gpu": False, "category": {}})
    mc_pool = [n for n, names in _RecordingParallel.calls if "_run_group" in names]
    signal_pool = [n for n, names in _RecordingParallel.calls if "process_signal" in names]
    assert signal_pool == [6]                  # the analytic (non Monte Carlo) pass keeps the owner's <= 6 rule
    assert mc_pool and max(mc_pool) <= 3


def test_real_worker_pool_gives_the_same_answers_as_one_process(cells80):
    """Real joblib/loky workers (module-level _run_group is pickled by reference and the worker imports
    src, so the memory guard is installed there too): same numbers as the single-process run."""
    X, Y, mask = cells80
    one = mc_stats(X, Y, mask, n_perm=60, n_boot=60, backend="cpu", seed=5, n_jobs=1)
    three = mc_stats(X, Y, mask, n_perm=60, n_boot=60, backend="cpu", seed=5, n_jobs=3)
    assert_frames_identical(one, three)


# ===================================================================================================
# 6. GPU failure: keep what finished, redo only the unfinished cells, on the streamed CPU kernel
# ===================================================================================================
class FakeCupy:
    """A numpy-backed stand-in for the few CuPy calls mc_stats' GPU branch makes. It runs the SAME kernels
    (in float32, like the real GPU) so the 'GPU' results are real numbers, but needs no device -- which lets
    us inject failures at exact chunks."""
    float32 = np.float32
    int32 = np.int32

    def __init__(self):
        self.random = types.SimpleNamespace(default_rng=np.random.default_rng)
        self.freed = 0

    def asarray(self, a, dtype=None):
        return np.asarray(a, dtype=dtype)

    asnumpy = staticmethod(np.asarray)
    argsort = staticmethod(np.argsort)
    arange = staticmethod(np.arange)
    percentile = staticmethod(np.percentile)
    abs = staticmethod(np.abs)

    def get_default_memory_pool(self):
        return types.SimpleNamespace(total_bytes=lambda: 0, free_all_blocks=self._free)

    def _free(self):
        self.freed += 1


@pytest.fixture
def fake_gpu(monkeypatch):
    fake = FakeCupy()
    monkeypatch.setattr(sw, "_GPU_MODULE", fake)       # _gpu() now returns the fake
    yield fake
    monkeypatch.setattr(sw, "_GPU_MODULE", "not probed yet")


def _fail_on_kth_call(monkeypatch, name, k, exc):
    """Make sw.<name> raise `exc` on its k-th call (1-based) and behave normally otherwise. Returns the call log."""
    real = getattr(sw, name)
    log = {"calls": 0, "cells": []}

    def wrapper(xp, X, Y, *args, **kwargs):
        log["calls"] += 1
        if log["calls"] == k:
            raise exc
        log["cells"].append(X.shape[0])
        return real(xp, X, Y, *args, **kwargs)

    monkeypatch.setattr(sw, name, wrapper)
    return log


def _chunk_budget_mb_for(cells_per_chunk: int, n_reps: int, n: int) -> float:
    """A gpu_mem_budget that makes _gpu_chunk_size return exactly cells_per_chunk (for the tests below)."""
    per_cell = n_reps * n * 4 * 6
    return (cells_per_chunk * per_cell + per_cell // 2) / 2**20


def test_fake_gpu_baseline_runs_every_chunk_on_the_gpu(fake_gpu):
    X, Y, mask = same_group_cells(10, 30, seed=1)
    out = mc_stats(X, Y, mask, n_perm=200, n_boot=100, backend="gpu", seed=1,
                   gpu_mem_budget_mb=_chunk_budget_mb_for(2, 200, 30))
    assert (out["backend"] == "gpu").all()
    assert out["p_perm"].notna().all() and out["ci_lo"].notna().all()


def test_gpu_failure_midgroup_keeps_finished_chunks_and_redoes_only_the_rest(fake_gpu, monkeypatch):
    n, n_perm, n_boot = 30, 200, 100
    X, Y, mask = same_group_cells(10, n, seed=2)
    budget = _chunk_budget_mb_for(2, n_perm, n)                 # 10 cells -> 5 chunks of 2
    assert sw._gpu_chunk_size(n_perm, n, int(budget * 2**20)) == 2
    base = mc_stats(X, Y, mask, n_perm=n_perm, n_boot=n_boot, backend="gpu", seed=1, gpu_mem_budget_mb=budget)
    assert (base["backend"] == "gpu").all()

    # now make the 3rd bootstrap chunk blow up with a CUDA-style error
    log = _fail_on_kth_call(monkeypatch, "_bootstrap_ci_batch", 3, RuntimeError("simulated CUDA error 700"))
    with pytest.warns(RuntimeWarning, match="GPU failed.*Keeping the 4 cells that already finished.*redoing the other 6"):
        out = mc_stats(X, Y, mask, n_perm=n_perm, n_boot=n_boot, backend="gpu", seed=1, gpu_mem_budget_mb=budget)

    assert list(out["backend"]) == ["gpu"] * 4 + ["cpu"] * 6
    # the GPU was tried for exactly 3 chunks (2 finished + the one that failed) -- it was NOT re-run for the rest
    assert log["calls"] == 3
    # finished GPU chunks are kept untouched (same numbers as the all-GPU baseline)
    for col in ("p_perm", "ci_lo", "ci_hi"):
        np.testing.assert_array_equal(out[col].to_numpy()[:4], base[col].to_numpy()[:4])
    # the unfinished cells equal what a pure-CPU run gives for them (same plan, same seed)
    cpu = mc_stats(X, Y, mask, n_perm=n_perm, n_boot=n_boot, backend="cpu", seed=1)
    np.testing.assert_array_equal(out["p_perm"].to_numpy()[4:], cpu["p_perm"].to_numpy()[4:])
    np.testing.assert_allclose(out["ci_lo"].to_numpy()[4:], cpu["ci_lo"].to_numpy()[4:], rtol=0, atol=1e-12)
    np.testing.assert_allclose(out["ci_hi"].to_numpy()[4:], cpu["ci_hi"].to_numpy()[4:], rtol=0, atol=1e-12)
    assert out["p_perm"].notna().all() and out["ci_lo"].notna().all()
    assert fake_gpu.freed >= 1                                  # the GPU pool was released after the failure


def test_gpu_failure_in_the_permutation_step_is_handled_the_same_way(fake_gpu, monkeypatch):
    n, n_perm = 25, 150
    X, Y, mask = same_group_cells(6, n, seed=3)
    budget = _chunk_budget_mb_for(3, n_perm, n)                 # 2 chunks of 3
    _fail_on_kth_call(monkeypatch, "_permutation_pvalue_batch", 2, RuntimeError("simulated CUDA error 999"))
    with pytest.warns(RuntimeWarning, match="GPU failed"):
        out = mc_stats(X, Y, mask, n_perm=n_perm, n_boot=0, backend="gpu", seed=4, gpu_mem_budget_mb=budget)
    assert list(out["backend"]) == ["gpu"] * 3 + ["cpu"] * 3
    assert out["p_perm"].notna().all()


def test_gpu_setup_failure_sends_the_whole_group_to_the_cpu(fake_gpu, monkeypatch):
    def broken_asarray(*a, **k):
        raise RuntimeError("simulated: CUDA driver is gone")

    monkeypatch.setattr(fake_gpu, "asarray", broken_asarray)
    X, Y, mask = same_group_cells(5, 20, seed=5)
    with pytest.warns(RuntimeWarning, match="GPU failed"):
        out = mc_stats(X, Y, mask, n_perm=100, n_boot=50, backend="gpu", seed=6)
    assert (out["backend"] == "cpu").all()
    cpu = mc_stats(X, Y, mask, n_perm=100, n_boot=50, backend="cpu", seed=6)
    assert_frames_identical(out, cpu)


def test_gpu_out_of_memory_halves_the_chunk_and_retries_the_same_cells(fake_gpu, monkeypatch):
    n, n_perm = 20, 100
    X, Y, mask = same_group_cells(8, n, seed=7)
    budget = _chunk_budget_mb_for(4, n_perm, n)                 # 8 cells -> 2 chunks of 4
    base = mc_stats(X, Y, mask, n_perm=n_perm, n_boot=0, backend="gpu", seed=2, gpu_mem_budget_mb=budget)
    log = _fail_on_kth_call(monkeypatch, "_permutation_pvalue_batch", 1, MemoryError("simulated cupy OutOfMemoryError"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = mc_stats(X, Y, mask, n_perm=n_perm, n_boot=0, backend="gpu", seed=2, gpu_mem_budget_mb=budget)
    assert not [w for w in caught if "GPU failed" in str(w.message)]   # an OOM that a smaller chunk fixes must NOT warn
    assert (out["backend"] == "gpu").all()
    assert log["cells"][0] == 2                                  # first retry used half the chunk (4 -> 2)
    assert sum(log["cells"]) == 8                                # every cell computed exactly once
    np.testing.assert_array_equal(out["p_perm"].to_numpy(), base["p_perm"].to_numpy())


def test_gpu_failure_fallback_never_builds_the_big_array(fake_gpu, monkeypatch):
    """The audit's worst case: the GPU dies and the fallback must not need cells x perms x n memory. A
    group of 200 cells x 2,000 perms x N=40 would be 128 MB (x3 temporaries) un-chunked."""
    seen = []
    real_count = sw._permutation_count_batch

    def spy(xp, X, Y, perm_idx, obs_r):
        if xp is np:                                             # only the CPU kernel calls matter here
            seen.append(X.shape[0] * perm_idx.shape[0] * X.shape[1] * 8)
        return real_count(xp, X, Y, perm_idx, obs_r)

    monkeypatch.setattr(sw, "_permutation_count_batch", spy)
    monkeypatch.setattr(fake_gpu, "asarray", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("simulated")))
    X, Y, mask = same_group_cells(200, 40, seed=9)
    with pytest.warns(RuntimeWarning):
        out = mc_stats(X, Y, mask, n_perm=2000, n_boot=0, backend="gpu", seed=3)
    assert (out["backend"] == "cpu").all() and out["p_perm"].notna().all()
    assert seen and max(seen) <= sw.CPU_BLOCK_BYTES * 1.01
    assert 200 * 2000 * 40 * 8 > 25 * max(seen)


def test_gpu_unavailable_warns_once_per_call_not_once_per_group(monkeypatch):
    """backend='gpu' without a GPU: one RuntimeWarning for the whole call (the old code resolved the backend,
    and so warned, once per n-group)."""
    monkeypatch.setattr(sw, "_GPU_MODULE", None)               # "probed, no GPU"
    try:
        X, Y, mask = make_cells(40, seed=2)                     # ~35 different n-groups
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            mc_stats(X, Y, mask, n_perm=10, n_boot=10, backend="gpu")
        assert sum("CuPy/the GPU is not available" in str(x.message) for x in w) == 1
    finally:
        monkeypatch.setattr(sw, "_GPU_MODULE", "not probed yet")


@requires_gpu
def test_real_gpu_failure_midway_falls_back_for_just_the_unfinished_cells(monkeypatch):
    """Same scenario on the real card: the first GPU chunk really runs on the device, then we inject an error."""
    n, n_perm = 40, 400
    X, Y, mask = same_group_cells(12, n, seed=10)
    budget = _chunk_budget_mb_for(4, n_perm, n)                 # 3 chunks of 4
    log = _fail_on_kth_call(monkeypatch, "_permutation_pvalue_batch", 2, RuntimeError("simulated CUDA failure"))
    with pytest.warns(RuntimeWarning, match="GPU failed"):
        out = mc_stats(X, Y, mask, n_perm=n_perm, n_boot=100, backend="gpu", seed=1, gpu_mem_budget_mb=budget)
    assert list(out["backend"]) == ["gpu"] * 4 + ["cpu"] * 8
    assert log["calls"] == 2
    assert out["p_perm"].notna().all() and out["ci_lo"].notna().all()
    # a later healthy call on the same process still works on the GPU (the failure left no sticky state)
    monkeypatch.undo()
    again = mc_stats(X, Y, mask, n_perm=n_perm, n_boot=100, backend="gpu", seed=1, gpu_mem_budget_mb=budget)
    assert (again["backend"] == "gpu").all()


@requires_gpu
def test_gpu_results_still_agree_with_cpu_after_the_refactor():
    """Quick statistical-parity smoke test on the real GPU (the full parity suite is tests/test_sweep_gpu.py):
    same r_obs, p_perm within Monte Carlo error, CI endpoints close."""
    X, Y, mask = same_group_cells(40, 48, seed=12)
    cpu = mc_stats(X, Y, mask, n_perm=3000, n_boot=1000, backend="cpu", seed=8)
    gpu = mc_stats(X, Y, mask, n_perm=3000, n_boot=1000, backend="gpu", seed=8)
    assert (gpu["backend"] == "gpu").all()
    np.testing.assert_allclose(cpu["r_obs"], gpu["r_obs"], atol=1e-12)
    se = np.sqrt(np.clip(cpu["p_perm"] * (1 - cpu["p_perm"]), 1e-6, None) / 3000)
    assert (np.abs(cpu["p_perm"] - gpu["p_perm"]) <= 5 * se + 2e-3).mean() > 0.95
    assert np.abs(cpu["ci_lo"] - gpu["ci_lo"]).max() < 0.08 and np.abs(cpu["ci_hi"] - gpu["ci_hi"]).max() < 0.08


# ===================================================================================================
# 7. Process footprint: the default GPU budget, and lazy scipy / statsmodels imports
# ===================================================================================================
def test_importing_sweep_does_not_load_scipy_or_statsmodels():
    """`import scipy.stats` alone commits ~400 MB (scipy's own OpenBLAS thread buffers, measured), and every
    joblib worker of the Monte Carlo pass imports src.lib.sweep, so sweep.py must only import scipy /
    statsmodels inside the functions that need them (_corr_stats, sweep). Checked in a fresh interpreter,
    because this pytest process has long since imported both."""
    import subprocess
    import sys
    from pathlib import Path
    root = Path(sw.__file__).resolve().parents[2]
    code = ("import src.lib.sweep, sys; "
            "print(sorted(m for m in ('scipy', 'scipy.stats', 'statsmodels') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], cwd=str(root), capture_output=True, text=True, timeout=180)
    assert out.returncode == 0, out.stderr[-500:]
    assert out.stdout.strip().splitlines()[-1] == "[]", f"heavy libraries imported at module import: {out.stdout}"


def test_lazy_imports_still_work_when_sweep_runs():
    """The lazily imported libraries are really used: sweep() on a small frame gives analytic p, q and Spearman."""
    rng = np.random.default_rng(3)
    months = pd.period_range("2016-01", periods=48, freq="M")
    X = pd.DataFrame({"a": rng.normal(size=48), "b": rng.normal(size=48)}, index=months)
    Y = pd.DataFrame({"t": rng.normal(size=48)}, index=months)
    out = sw.sweep(X, Y, [0, 1], {"n_boot": 20, "use_gpu": False})
    assert out["pearson_p"].between(0, 1).all() and out["spearman_p"].between(0, 1).all()
    assert out["q_bh"].between(0, 1).all() and out["q_bh_spearman"].between(0, 1).all()


def test_default_gpu_budget_is_small_because_gpu_memory_counts_as_host_commit():
    """Measured 2026-10-03 on this Windows/WDDM machine: allocating 500 MB on the card raised the process's
    committed memory by 504 MB, so the GPU budget counts against the memguard cap. 256 MB is as fast as the
    old 1,536 MB (see the note above DEFAULT_GPU_MEM_BUDGET_MB); this guards against it creeping back up."""
    assert sw.DEFAULT_GPU_MEM_BUDGET_MB <= 512
    assert sw.DEFAULT_CPU_MEM_BUDGET_MB <= 512
