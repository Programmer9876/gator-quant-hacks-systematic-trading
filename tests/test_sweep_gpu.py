"""GPU/CPU parity tests for src/lib/sweep.py's mc_stats() (notes/ANALYSIS_PLAN.md "GPU SWEEP PASS" /
"Compute plan v2"). Independent of tests/test_sweep.py, which covers sweep() end to end; this file
is only about mc_stats() itself: does the GPU path (when a real CuPy GPU is present) agree with the
CPU path, and does mc_stats still work correctly when CuPy is not available at all.

What "agree" means here: r_obs (the exact Pearson r, always plain float64 CPU numpy, see mc_stats'
docstring) must match to float32-rounding precision regardless of backend -- that part is NOT a
Monte Carlo estimate, so there is no sampling error to allow for. p_perm and the bootstrap CI ARE
Monte Carlo estimates built from backend-specific random draws (GPU: CuPy's own seeded generator;
CPU: numpy's) that deliberately do not share a draw (see the "mc_stats()" module note in
src/lib/sweep.py) -- so a GPU run and a CPU run of the same cell will not agree bit-for-bit, only
statistically. This file checks that explicitly, with a numeric tolerance derived from the Monte
Carlo sampling error itself, rather than an arbitrary fixed number:
  - p_perm: a count/(n_perm+1) proportion has a textbook binomial standard error
    sqrt(p(1-p)/n_perm); the test allows 4 of those.
  - the bootstrap CI endpoints have no such textbook formula (they are percentiles of a resampled
    statistic), so their Monte Carlo error is instead estimated EMPIRICALLY: two independent CPU
    draws (different seeds) of the same cells are run, and the standard deviation of their
    difference (divided by sqrt(2), since Var(A-B) = 2*sigma^2 for two independent draws of the
    same sigma) estimates sigma directly from the data. The GPU-vs-CPU difference must then be
    within 4 sigma of that empirical estimate.

Memory safety of mc_stats (streamed CPU kernels, per-chunk GPU fallback, n_boot=0, the 3-worker cap, bounded
memory) is tested separately in tests/test_sweep_stream.py; the benchmark script in tests/test_sweep_bench.py.

Run: python -m pytest -q tests/test_sweep_gpu.py
"""
from __future__ import annotations

import builtins

import numpy as np
import pytest

import src.lib.sweep as sweep_mod
from src.lib.sweep import mc_stats

GPU_AVAILABLE = sweep_mod._gpu() is not None
requires_gpu = pytest.mark.skipif(not GPU_AVAILABLE, reason="no working CuPy/CUDA GPU on this machine")


# ------------------------------------------------------------------ synthetic cells
def _make_cells(n_cells: int, seed: int = 0):
    """n_cells synthetic (signal, target) pairs, varied N (20..150 valid months) and true
    correlation strength (0 .. 0.8, mixed signs), left-packed valid months (NaN padding at the
    end) -- the same layout sweep() itself builds before calling mc_stats (see sweep()'s own
    Monte Carlo pass). Returns (X, Y, mask), each shape (n_cells, T=150).
    """
    rng = np.random.default_rng(seed)
    T = 150
    ns = rng.integers(20, T + 1, size=n_cells)
    true_r = rng.uniform(-0.8, 0.8, size=n_cells)
    X = np.full((n_cells, T), np.nan)
    Y = np.full((n_cells, T), np.nan)
    mask = np.zeros((n_cells, T), dtype=bool)
    for i, (n, r) in enumerate(zip(ns, true_r)):
        x = rng.normal(size=n)
        z = rng.normal(size=n)
        y = r * x + np.sqrt(max(1 - r ** 2, 1e-6)) * z  # Var(y)=1, corr(x,y)=r approx, for n large
        X[i, :n] = x
        Y[i, :n] = y
        mask[i, :n] = True
    return X, Y, mask


@pytest.fixture(scope="module")
def cells200():
    return _make_cells(200, seed=7)


# ------------------------------------------------------------------ r_obs: exact, backend-independent
@requires_gpu
def test_r_obs_identical_gpu_vs_cpu(cells200):
    """r_obs is computed once, in plain float64 CPU numpy, before any GPU/CPU branching -- it must
    be EXACTLY the same object/value regardless of `backend`, not just close. (It differs very
    slightly, float64 rounding only, from the fact that mc_stats recomputes it per call rather than
    caching it -- so this checks "effectively identical", 1e-5, rather than bit-identical, matching
    the task's own |r_obs_gpu - r_obs_cpu| < 1e-5 spec.)
    """
    X, Y, mask = cells200
    cpu = mc_stats(X, Y, mask, n_perm=0, n_boot=50, backend="cpu", seed=1)
    gpu = mc_stats(X, Y, mask, n_perm=0, n_boot=50, backend="gpu", seed=1)
    diff = (cpu["r_obs"] - gpu["r_obs"]).abs()
    assert diff.max() < 1e-5, f"max |r_obs gpu-cpu| = {diff.max()!r}"
    assert (gpu["backend"] == "gpu").all()  # the GPU really did run, this was not a silent fallback


# ------------------------------------------------------------------ p_perm: statistical agreement
@requires_gpu
def test_p_perm_gpu_vs_cpu_within_mc_error(cells200):
    X, Y, mask = cells200
    n_perm = 4000
    cpu = mc_stats(X, Y, mask, n_perm=n_perm, n_boot=200, backend="cpu", seed=11)
    gpu = mc_stats(X, Y, mask, n_perm=n_perm, n_boot=200, backend="gpu", seed=11)
    assert (gpu["backend"] == "gpu").all()

    p_cpu = cpu["p_perm"].to_numpy()
    p_gpu = gpu["p_perm"].to_numpy()
    ok = np.isfinite(p_cpu) & np.isfinite(p_gpu)
    assert ok.sum() > 150  # almost every one of the 200 cells should be eligible (n>=8 here)

    # textbook binomial standard error of a count/(n_perm+1) proportion, +4 SE, +a tiny floor so a
    # p_perm that landed near 0 or 1 (SE -> 0) still gets a nonzero, sane tolerance.
    se = np.sqrt(np.clip(p_cpu * (1 - p_cpu), 1e-6, None) / n_perm)
    tol = 4 * se + 1e-3
    diff = np.abs(p_cpu[ok] - p_gpu[ok])
    bad = diff > tol[ok]
    assert bad.sum() <= max(1, int(0.01 * ok.sum())), (
        f"{bad.sum()}/{ok.sum()} cells exceeded 4 Monte Carlo SE for p_perm "
        f"(worst diff={diff.max():.4f}, tol there={tol[ok][diff.argmax()]:.4f})"
    )


# ------------------------------------------------------------------ bootstrap CI: statistical agreement
@requires_gpu
def test_bootstrap_ci_gpu_vs_cpu_within_mc_error(cells200):
    X, Y, mask = cells200
    n_boot = 1500
    cpu_a = mc_stats(X, Y, mask, n_perm=0, n_boot=n_boot, backend="cpu", seed=21)
    cpu_b = mc_stats(X, Y, mask, n_perm=0, n_boot=n_boot, backend="cpu", seed=22)  # independent draw
    gpu = mc_stats(X, Y, mask, n_perm=0, n_boot=n_boot, backend="gpu", seed=21)
    assert (gpu["backend"] == "gpu").all()

    for col in ("ci_lo", "ci_hi"):
        a, b, g = cpu_a[col].to_numpy(), cpu_b[col].to_numpy(), gpu[col].to_numpy()
        ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(g)
        assert ok.sum() > 150
        # empirical per-cell Monte Carlo SE, from two independent CPU draws of the SAME cells:
        # Var(a-b) = 2*sigma^2 for two independent draws of the same sigma -> sigma = std(a-b)/sqrt(2).
        # Pooled (one sigma for the whole batch, not per-cell) because 200 cells is already a decent
        # sample of "how big is one draw's sampling wobble for this n_boot", and a per-cell sigma from
        # a single (a-b) pair would be a noisy single-draw estimate of its own variance.
        sigma = np.std(a[ok] - b[ok]) / np.sqrt(2)
        tol = 4 * sigma + 1e-3
        diff = np.abs(g[ok] - a[ok])
        bad = diff > tol
        assert bad.sum() <= max(1, int(0.02 * ok.sum())), (
            f"{col}: {bad.sum()}/{ok.sum()} cells exceeded 4 Monte Carlo SE (sigma={sigma:.4f}, "
            f"worst diff={diff.max():.4f})"
        )


# ------------------------------------------------------------------ CPU-only correctness (no GPU needed)
def test_cpu_backend_sane_without_gpu(cells200):
    """backend='cpu' never touches the GPU at all (checked by running this test identically whether
    or not a GPU is present on the machine) and must return finite, well-ordered results.
    """
    X, Y, mask = cells200
    out = mc_stats(X, Y, mask, n_perm=1000, n_boot=500, backend="cpu", seed=3, n_jobs=4)   # capped at 3 workers inside
    assert (out["backend"].isin(["cpu", ""])).all()
    ok = out.dropna(subset=["ci_lo", "ci_hi"])
    assert len(ok) > 150
    assert (ok["ci_lo"] <= ok["ci_hi"]).all()
    assert (ok["ci_lo"].between(-1, 1)).all() and (ok["ci_hi"].between(-1, 1)).all()
    p = out["p_perm"].dropna()
    assert (p > 0).all() and (p <= 1).all()  # add-one smoothing: never exactly 0


def test_cpu_backend_deterministic(cells200):
    """Same seed, same backend, same inputs -> identical output (no hidden global RNG state)."""
    X, Y, mask = cells200
    a = mc_stats(X, Y, mask, n_perm=500, n_boot=300, backend="cpu", seed=5)
    b = mc_stats(X, Y, mask, n_perm=500, n_boot=300, backend="cpu", seed=5)
    pd_eq = (a.fillna(-999) == b.fillna(-999)).all()
    assert pd_eq.all(), pd_eq[~pd_eq]


def test_r_obs_matches_plain_numpy_corrcoef(cells200):
    """mc_stats' own r_obs (independent of backend, since it is plain CPU float64) must agree with
    numpy's own corrcoef on the same extracted (masked, time-ordered) values -- i.e. mc_stats is
    really computing Pearson r on the cell, not something merely close to it.
    """
    X, Y, mask = cells200
    out = mc_stats(X, Y, mask, n_perm=0, n_boot=10, backend="cpu", seed=1)
    for i in range(0, 200, 17):  # a spread of cells, not all 200 (corrcoef-per-cell is slow in a loop)
        n = int(mask[i].sum())
        x, y = X[i, mask[i]], Y[i, mask[i]]
        if n < sweep_mod.DEFAULT_MC_MIN_N or np.std(x) == 0 or np.std(y) == 0:
            continue
        expected = np.corrcoef(x, y)[0, 1]
        assert out["r_obs"].iat[i] == pytest.approx(expected, abs=1e-9)


# ------------------------------------------------------------------ extraction helper correctness
def test_extract_valid_preserves_chronological_order_even_when_scattered():
    """_extract_valid (mc_stats' gather step) must keep valid entries in their original left-to-right
    order even when the mask is NOT a simple left-packed block -- the moving-block bootstrap depends
    on x/y staying a genuine, correctly-ordered time series.
    """
    arr = np.arange(10.0)[None, :].repeat(3, axis=0)  # each row: 0..9
    mask = np.array([
        [True, False, True, False, True, False, True, False, True, False],  # evens: 0,2,4,6,8
        [False, True, False, True, False, True, False, True, False, True],  # odds:  1,3,5,7,9
        [True, True, True, True, True, False, False, False, False, False],  # first 5: 0,1,2,3,4
    ])
    out = sweep_mod._extract_valid(arr, mask, n=5)
    np.testing.assert_array_equal(out[0], [0, 2, 4, 6, 8])
    np.testing.assert_array_equal(out[1], [1, 3, 5, 7, 9])
    np.testing.assert_array_equal(out[2], [0, 1, 2, 3, 4])


# ------------------------------------------------------------------ fallback when CuPy is unavailable
def test_fallback_when_cupy_import_fails(monkeypatch, cells200):
    """Simulate "no CuPy installed" by making `import cupy` raise, exactly what happens on the
    owner's laptop if CuPy/the driver is missing -- not by monkeypatching mc_stats' own internals,
    so this genuinely exercises the `import cupy` line inside _gpu(). backend='auto' and
    backend='gpu' must both silently (auto) or with a warning (gpu) produce correct CPU results
    instead of crashing; backend='cpu' is unaffected (it never calls _gpu() at all).
    """
    X, Y, mask = cells200
    X, Y, mask = X[:20], Y[:20], mask[:20]  # a few cells is enough to prove the fallback path works

    real_import = builtins.__import__

    def _no_cupy(name, *args, **kwargs):
        if name == "cupy" or name.startswith("cupy."):
            raise ImportError("simulated: CuPy not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_cupy)
    monkeypatch.setattr(sweep_mod, "_GPU_MODULE", "not probed yet")  # force _gpu() to re-probe

    try:
        out_auto = mc_stats(X, Y, mask, n_perm=300, n_boot=200, backend="auto", seed=9)
        assert (out_auto["backend"].isin(["cpu", ""])).all()
        ok = out_auto.dropna(subset=["ci_lo", "ci_hi"])
        assert len(ok) > 10
        assert (ok["ci_lo"] <= ok["ci_hi"]).all()

        with pytest.warns(RuntimeWarning, match="CuPy/the GPU is not available"):
            out_gpu = mc_stats(X, Y, mask, n_perm=300, n_boot=200, backend="gpu", seed=9)
        assert (out_gpu["backend"].isin(["cpu", ""])).all()

        # identical to an explicit backend='cpu' call (same seed) -- the fallback really is the
        # plain CPU path, not some third thing.
        out_cpu = mc_stats(X, Y, mask, n_perm=300, n_boot=200, backend="cpu", seed=9)
        pd_eq = (out_auto.fillna(-999) == out_cpu.fillna(-999)).all()
        assert pd_eq.all()
    finally:
        monkeypatch.setattr(sweep_mod, "_GPU_MODULE", "not probed yet")  # don't poison later tests


def test_invalid_backend_raises():
    X = np.zeros((2, 10))
    with pytest.raises(ValueError):
        mc_stats(X, X, X.astype(bool), backend="quantum")


def test_shape_mismatch_raises():
    X = np.zeros((2, 10))
    Y = np.zeros((2, 5))
    mask = np.ones((2, 10), dtype=bool)
    with pytest.raises(ValueError):
        mc_stats(X, Y, mask)


def test_n_perm_zero_skips_permutation_entirely(cells200):
    """n_perm=0 (mc_stats' own default-off switch, mirroring sweep()'s meta['n_perm']) must return
    all-NaN p_perm -- and do so without error even though no permutation work happened at all.
    """
    X, Y, mask = cells200
    out = mc_stats(X, Y, mask, n_perm=0, n_boot=50, backend="cpu", seed=1)
    assert out["p_perm"].isna().all()
    assert out["ci_lo"].notna().sum() > 150  # bootstrap still ran


def test_cells_below_min_n_are_nan_not_crashed():
    X = np.random.default_rng(0).normal(size=(5, 10))
    Y = np.random.default_rng(1).normal(size=(5, 10))
    mask = np.zeros((5, 10), dtype=bool)
    mask[:, :3] = True  # only 3 valid months each -- below DEFAULT_MC_MIN_N (8)
    out = mc_stats(X, Y, mask, n_perm=100, n_boot=100, backend="cpu", seed=1)
    assert out["r_obs"].isna().all()
    assert out["ci_lo"].isna().all() and out["p_perm"].isna().all()
    assert (out["n"] == 3).all()
