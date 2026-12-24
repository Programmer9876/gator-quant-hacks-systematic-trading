"""Independent verifier tests (round 1) for the "sweep_stream" memory fix of src/lib/sweep.py mc_stats.

Why this file exists: on 2026-10-03 at 06:56 the laptop crashed because mc_stats' CPU path built one
(cells x replications x months) array per group (docs/incidents/2026-10-03_memory_crash.md,
results/crash_audit/memory_risk.md section 3B). The builder rewrote it as streamed kernels. These tests
check the fix WITHOUT trusting the builder's own oracle:

  A. parity: the real PRE-FIX module (tests/fixtures/sweep_pre_stream_oracle.py, a byte-for-byte copy of the
     06:40 backup of src/lib/sweep.py taken before the fix) is the oracle -- not a re-typed copy;
  B. no array scales with cells x n_perm x n (or cells x n_boot x n): tracemalloc peaks do not grow with
     n_perm / cells, and every numpy array the kernels are handed is small;
  C. GPU failure mid-run (a REAL CuPy exception class, raised part-way through a group) keeps the finished
     GPU chunks and redoes only the unfinished cells, through the streamed CPU kernel;
  D. n_boot = 0 works;
  E. the Monte Carlo joblib pool never gets more than 3 workers;
  F. peak memory of the 2,000 cells x 2,000 reps x N=96 bootstrap (the 16.3 GB workload) is < 1.5 GB, measured
     in a fresh child process two ways: the Windows kernel's own peak counters, and an outside sampler that
     polls the child's memory every 20 ms.

Run (from the project root):  python -m pytest -q tests/test_recovery_sweep_stream.py
The F tests take ~40 s and each starts ONE child process at a time.
"""
from __future__ import annotations

import ctypes
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
import tracemalloc
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src  # noqa: F401  -- installs the memory guard (src/_memguard.py) in this test process
import src.lib.sweep as sw
from src.lib.sweep import mc_stats

ROOT = Path(__file__).resolve().parent.parent
ORACLE_PATH = ROOT / "tests" / "fixtures" / "sweep_pre_stream_oracle.py"
GPU_AVAILABLE = sw._gpu() is not None
requires_gpu = pytest.mark.skipif(not GPU_AVAILABLE, reason="no working CuPy/CUDA GPU on this machine")
COLS = ["n", "r_obs", "p_perm", "ci_lo", "ci_hi"]


def _load_oracle():
    """Import the pre-fix sweep.py under a private module name (it never replaces src.lib.sweep)."""
    spec = importlib.util.spec_from_file_location("sweep_pre_stream_oracle", ORACLE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


OLD = _load_oracle()


def make_cells(n_cells, T=120, seed=0, n_lo=10, contiguous=False, rho=0.3):
    """Random (X, Y, mask) with a spread of valid-month counts (so several n-groups), gaps in the masks,
    and NaN junk outside the mask (mc_stats must ignore it)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_cells, T))
    Y = rho * X + rng.normal(size=(n_cells, T))
    mask = np.zeros((n_cells, T), dtype=bool)
    for i in range(n_cells):
        n = int(rng.integers(n_lo, T + 1))
        if contiguous:
            s = int(rng.integers(0, T - n + 1))
            mask[i, s:s + n] = True
        else:
            mask[i, np.sort(rng.choice(T, size=n, replace=False))] = True
    X[~mask] = np.nan
    Y[~mask] = np.nan
    return X, Y, mask


def assert_identical(new: pd.DataFrame, old: pd.DataFrame, exact=True):
    for c in COLS:
        a, b = new[c].to_numpy(dtype=float), old[c].to_numpy(dtype=float)
        if exact:
            np.testing.assert_array_equal(a, b, err_msg=f"column {c}")
        else:
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-12, err_msg=f"column {c}")


# ===================================================================================================
# A. Parity with the REAL pre-fix module
# ===================================================================================================
def test_oracle_really_is_the_old_unchunked_code():
    """Guard against a mix-up: the oracle must be the pre-fix file (no streaming, do_boot hard-coded True)."""
    src_text = ORACLE_PATH.read_text(encoding="utf-8")
    assert "_bootstrap_ci_streamed" not in src_text and "_permutation_pvalue_streamed" not in src_text
    assert "do_boot=True" in src_text
    assert "_bootstrap_ci_streamed" in Path(sw.__file__).read_text(encoding="utf-8")


@pytest.mark.parametrize("seed", [0, 1, 7, 42, 12345])
@pytest.mark.parametrize("n_perm,n_boot", [(0, 300), (499, 200), (1500, 1000)])
def test_new_cpu_is_bitwise_identical_to_old_cpu(seed, n_perm, n_boot):
    X, Y, mask = make_cells(60, seed=seed)
    new = mc_stats(X, Y, mask, n_perm=n_perm, n_boot=n_boot, seed=seed, backend="cpu")
    old = OLD.mc_stats(X, Y, mask, n_perm=n_perm, n_boot=n_boot, seed=seed, backend="cpu")
    assert set(new["backend"][new["n"] >= 8]) == {"cpu"}
    assert_identical(new, old, exact=True)


@pytest.mark.parametrize("budget_mb", [0.002, 0.05, 1.0])
def test_new_cpu_matches_old_when_forced_into_many_blocks(budget_mb):
    """Tiny budgets force many cell chunks and replication blocks; only last-bit differences are allowed
    in the CI, and p-values must be exactly the old ones."""
    X, Y, mask = make_cells(70, seed=3)
    new = mc_stats(X, Y, mask, n_perm=777, n_boot=333, seed=9, backend="cpu", cpu_mem_budget_mb=budget_mb)
    old = OLD.mc_stats(X, Y, mask, n_perm=777, n_boot=333, seed=9, backend="cpu")
    np.testing.assert_array_equal(new["p_perm"].to_numpy(), old["p_perm"].to_numpy())
    np.testing.assert_array_equal(new["r_obs"].to_numpy(), old["r_obs"].to_numpy())
    assert_identical(new, old, exact=False)


def test_the_only_documented_difference_is_zero_variance_p_perm():
    """Old code gave a constant cell p = 1/(n_perm+1); new gives NaN (as the docstring always promised)."""
    X, Y, mask = make_cells(10, seed=5)
    X[2, mask[2]] = 3.0                      # constant x in cell 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        new = mc_stats(X, Y, mask, n_perm=99, n_boot=50, backend="cpu")
        old = OLD.mc_stats(X, Y, mask, n_perm=99, n_boot=50, backend="cpu")
    assert np.isnan(new.loc[2, "p_perm"]) and old.loc[2, "p_perm"] == pytest.approx(1 / 100)
    keep = new.index != 2
    assert_identical(new[keep], old[keep], exact=True)


def test_new_cpu_with_three_workers_is_bitwise_identical_to_old_serial():
    X, Y, mask = make_cells(40, seed=11)
    new = mc_stats(X, Y, mask, n_perm=300, n_boot=200, backend="cpu", n_jobs=3)
    old = OLD.mc_stats(X, Y, mask, n_perm=300, n_boot=200, backend="cpu", n_jobs=1)
    assert_identical(new, old, exact=True)


@requires_gpu
def test_new_gpu_matches_old_gpu_and_cpu_statistically():
    """Same CuPy RNG, so new and old GPU should agree to float32 noise; and GPU vs CPU within MC error."""
    X, Y, mask = make_cells(80, seed=21, contiguous=True)
    new_g = mc_stats(X, Y, mask, n_perm=2000, n_boot=1000, backend="gpu")
    old_g = OLD.mc_stats(X, Y, mask, n_perm=2000, n_boot=1000, backend="gpu")
    new_c = mc_stats(X, Y, mask, n_perm=2000, n_boot=1000, backend="cpu")
    ok = new_g["n"] >= 8
    assert set(new_g.loc[ok, "backend"]) == {"gpu"}
    np.testing.assert_array_equal(new_g["r_obs"].to_numpy(), old_g["r_obs"].to_numpy())
    np.testing.assert_allclose(new_g["p_perm"], old_g["p_perm"], atol=2 / 2001)  # a float32 tie at most
    np.testing.assert_allclose(new_g["ci_lo"], old_g["ci_lo"], atol=1e-5)
    np.testing.assert_allclose(new_g["ci_hi"], old_g["ci_hi"], atol=1e-5)
    # GPU vs CPU: different RNGs -> Monte Carlo agreement only (5 binomial SEs + 1/n_perm slack)
    p = new_c["p_perm"].to_numpy()
    se = np.sqrt(np.clip(p * (1 - p), 1e-4, None) / 2000)
    d = np.abs(new_g["p_perm"].to_numpy() - p)
    assert np.all(d[ok] <= 6 * np.sqrt(2) * se[ok] + 1e-3)
    assert np.all(np.abs(new_g["ci_lo"].to_numpy() - new_c["ci_lo"].to_numpy())[ok] < 0.15)


# ===================================================================================================
# B. Nothing scales with cells x replications x months
# ===================================================================================================
def _traced_peak_mb(fn):
    tracemalloc.start()
    tracemalloc.reset_peak()
    try:
        fn()
        return tracemalloc.get_traced_memory()[1] / 2**20
    finally:
        tracemalloc.stop()


def test_permutation_peak_does_not_grow_with_n_perm():
    """400 cells x N=48: the old kernel needed 400 x 20,000 x 48 x 8 B = 2.9 GB (x3 temporaries). The new one
    must use about the same few MB at n_perm=20,000 as at n_perm=500."""
    X, Y, mask = make_cells(400, T=48, seed=2, n_lo=48)        # one group, N = 48
    small = _traced_peak_mb(lambda: mc_stats(X, Y, mask, n_perm=500, n_boot=0, backend="cpu"))
    big = _traced_peak_mb(lambda: mc_stats(X, Y, mask, n_perm=20_000, n_boot=0, backend="cpu"))
    print(f"perm peak: n_perm=500 {small:.1f} MB, n_perm=20000 {big:.1f} MB")
    assert big < 40 and big < small + 5


def test_bootstrap_peak_does_not_grow_like_cells_times_reps():
    """Bootstrap keeps n_boot r-values per cell in a chunk (<=256 cells), so peak is O(256 x n_boot), never
    O(cells x n_boot x n). 1,500 cells x 2,000 x 96 would be 2.3 GB per array in the old kernel."""
    X, Y, mask = make_cells(1500, T=96, seed=4, n_lo=96)
    peak = _traced_peak_mb(lambda: mc_stats(X, Y, mask, n_perm=0, n_boot=2000, backend="cpu"))
    print(f"boot peak 1500x2000x96: {peak:.1f} MB")
    assert peak < 60


def test_every_array_handed_to_a_kernel_is_small(monkeypatch):
    """Spy on the two kernels that make (C, b, n) arrays: C*b*n*8 bytes must stay <= CPU_BLOCK_BYTES."""
    seen = []
    real_r, real_c = sw._bootstrap_r_batch, sw._permutation_count_batch

    def spy_r(xp, X, Y, idx):
        seen.append(X.shape[0] * idx.shape[0] * idx.shape[1] * 8)
        return real_r(xp, X, Y, idx)

    def spy_c(xp, X, Y, perm_idx, obs_r):
        seen.append(X.shape[0] * perm_idx.shape[0] * perm_idx.shape[1] * 8)
        return real_c(xp, X, Y, perm_idx, obs_r)

    monkeypatch.setattr(sw, "_bootstrap_r_batch", spy_r)
    monkeypatch.setattr(sw, "_permutation_count_batch", spy_c)
    X, Y, mask = make_cells(600, T=96, seed=8, n_lo=60)
    mc_stats(X, Y, mask, n_perm=5000, n_boot=1000, backend="cpu")
    assert seen and max(seen) <= sw.CPU_BLOCK_BYTES


# ===================================================================================================
# C. GPU failure part-way through: keep finished chunks, redo only the rest on the streamed CPU kernel
# ===================================================================================================
def _gpu_fail_on_call(monkeypatch, k, exc_factory):
    """Make the GPU permutation kernel raise a REAL CuPy exception on its k-th call (on the GPU only)."""
    import cupy as cp
    real = sw._permutation_pvalue_batch
    calls = {"n": 0}

    def wrapper(xp, *a, **kw):
        if xp is cp:
            calls["n"] += 1
            if calls["n"] == k:
                raise exc_factory()
        return real(xp, *a, **kw)

    monkeypatch.setattr(sw, "_permutation_pvalue_batch", wrapper)
    return calls


def _spy_cpu_paths(monkeypatch):
    """Record every call to the streamed CPU kernel (how many cells), and fail if the OLD un-chunked CPU
    kernels are ever used with numpy."""
    log = []
    real_stream = sw._mc_cpu_streamed

    def stream_spy(x, *a, **kw):
        log.append(x.shape[0])
        return real_stream(x, *a, **kw)

    real_boot, real_perm = sw._bootstrap_ci_batch, sw._permutation_pvalue_batch

    def boot_guard(xp, *a, **kw):
        assert xp is not np, "un-chunked CPU bootstrap kernel used"
        return real_boot(xp, *a, **kw)

    monkeypatch.setattr(sw, "_mc_cpu_streamed", stream_spy)
    monkeypatch.setattr(sw, "_bootstrap_ci_batch", boot_guard)
    return log, real_perm


@requires_gpu
@pytest.mark.parametrize("kind", ["cuda_runtime_error", "asnumpy_failure"])
def test_real_gpu_failure_midrun_redoes_only_unfinished_cells(monkeypatch, kind):
    import cupy as cp
    from cupy_backends.cuda.api.runtime import CUDARuntimeError
    n, G, n_perm, n_boot = 64, 90, 3000, 400
    X, Y, mask = make_cells(G, T=n, seed=31, n_lo=n)                  # ONE group of 90 cells, N = 64
    # budget so a chunk holds 10 cells: bytes/cell = n_perm * n * 4 * 6
    budget_mb = 10 * n_perm * n * 24 / 2**20 + 0.01
    pure_gpu = mc_stats(X, Y, mask, n_perm=n_perm, n_boot=n_boot, backend="gpu", gpu_mem_budget_mb=budget_mb)
    pure_cpu = mc_stats(X, Y, mask, n_perm=n_perm, n_boot=n_boot, backend="cpu")
    assert set(pure_gpu["backend"]) == {"gpu"}

    log, _ = _spy_cpu_paths(monkeypatch)
    if kind == "cuda_runtime_error":
        _gpu_fail_on_call(monkeypatch, 4, lambda: CUDARuntimeError(700))   # chunk 4 fails: cells 30..89 redo
    else:
        real_asnumpy = cp.asnumpy
        calls = {"n": 0}

        def flaky_asnumpy(a, *args, **kw):
            calls["n"] += 1
            if calls["n"] == 3 * 4:          # 3 asnumpy per chunk (lo, hi, p): the 4th chunk's p transfer
                raise CUDARuntimeError(719)  # cudaErrorLaunchFailure
            return real_asnumpy(a, *args, **kw)
        monkeypatch.setattr(cp, "asnumpy", flaky_asnumpy)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        got = mc_stats(X, Y, mask, n_perm=n_perm, n_boot=n_boot, backend="gpu", gpu_mem_budget_mb=budget_mb)
    monkeypatch.undo()
    assert any("redoing the other 60" in str(x.message) for x in w), [str(x.message) for x in w]
    be = got["backend"].to_numpy()
    assert list(be[:30]) == ["gpu"] * 30 and list(be[30:]) == ["cpu"] * 60
    assert log == [60], "streamed CPU kernel must get exactly the 60 unfinished cells, once"
    assert_identical(got.iloc[:30], pure_gpu.iloc[:30], exact=True)      # finished GPU chunks kept as-is
    assert_identical(got.iloc[30:], pure_cpu.iloc[30:], exact=True)      # redone cells = pure CPU numbers


@requires_gpu
def test_real_gpu_out_of_memory_halves_chunk_and_stays_on_gpu(monkeypatch):
    from cupy.cuda.memory import OutOfMemoryError
    X, Y, mask = make_cells(40, T=50, seed=33, n_lo=50)
    budget_mb = 20 * 2000 * 50 * 24 / 2**20 + 0.01                         # 20-cell chunks
    calls = _gpu_fail_on_call(monkeypatch, 1, lambda: OutOfMemoryError(10**9, 0))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        got = mc_stats(X, Y, mask, n_perm=2000, n_boot=300, backend="gpu", gpu_mem_budget_mb=budget_mb)
    assert set(got["backend"]) == {"gpu"} and not [x for x in w if "GPU failed" in str(x.message)]
    assert calls["n"] == 1 + 4                                             # 1 failed + 4 chunks of 10


@requires_gpu
def test_gpu_failure_in_one_group_does_not_poison_other_groups(monkeypatch):
    X, Y, mask = make_cells(50, seed=35)                                   # many n-groups
    _gpu_fail_on_call(monkeypatch, 1, lambda: RuntimeError("simulated driver hiccup"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = mc_stats(X, Y, mask, n_perm=500, n_boot=200, backend="gpu")
    ok = got["n"] >= 8
    counts = got.loc[ok, "backend"].value_counts()
    assert counts.get("cpu", 0) >= 1 and counts.get("gpu", 0) >= 1
    assert got.loc[ok, ["p_perm", "ci_lo", "ci_hi"]].notna().all().all()


# ===================================================================================================
# D. n_boot = 0
# ===================================================================================================
def test_old_code_crashed_on_n_boot_zero_and_new_code_does_not():
    X, Y, mask = make_cells(30, seed=6)
    with pytest.raises(IndexError):
        OLD.mc_stats(X, Y, mask, n_perm=100, n_boot=0, backend="cpu")
    new = mc_stats(X, Y, mask, n_perm=100, n_boot=0, backend="cpu")
    ref = OLD.mc_stats(X, Y, mask, n_perm=100, n_boot=50, backend="cpu")
    assert new["ci_lo"].isna().all() and new["ci_hi"].isna().all()
    np.testing.assert_array_equal(new["p_perm"].to_numpy(), ref["p_perm"].to_numpy())
    np.testing.assert_array_equal(new["r_obs"].to_numpy(), ref["r_obs"].to_numpy())


@pytest.mark.parametrize("backend", ["cpu", pytest.param("gpu", marks=requires_gpu)])
def test_n_boot_zero_and_n_perm_zero_together(backend):
    X, Y, mask = make_cells(12, seed=7)
    got = mc_stats(X, Y, mask, n_perm=0, n_boot=0, backend=backend)
    assert got[["p_perm", "ci_lo", "ci_hi"]].isna().all().all()
    assert got.loc[got["n"] >= 8, "r_obs"].notna().all()


# ===================================================================================================
# E. Monte Carlo joblib pool <= 3 workers
# ===================================================================================================
@pytest.mark.parametrize("asked,expected", [(1, 1), (2, 2), (3, 3), (6, 3), (12, 3), (-1, 1), (0, 1), (None, 1)])
def test_mc_worker_count_is_capped(asked, expected):
    assert sw._mc_n_jobs(asked) == expected


def test_mc_stats_parallel_receives_at_most_three(monkeypatch):
    asked = []
    real_parallel = sw.Parallel

    class Spy(real_parallel):
        def __init__(self, n_jobs=None, **kw):
            asked.append(n_jobs)
            super().__init__(n_jobs=n_jobs, **kw)

    monkeypatch.setattr(sw, "Parallel", Spy)
    X, Y, mask = make_cells(30, seed=9)
    for nj in (4, 6, 32):
        mc_stats(X, Y, mask, n_perm=50, n_boot=50, backend="cpu", n_jobs=nj)
    assert asked and max(asked) <= 3


# ===================================================================================================
# F. Peak memory, measured in a fresh child process (kernel peak counters + outside 20 ms sampler)
# ===================================================================================================
class _PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def _mem_of_pid(handle):
    pmc = _PMC()
    pmc.cb = ctypes.sizeof(_PMC)
    fn = ctypes.WinDLL("psapi").GetProcessMemoryInfo
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    if not fn(handle, ctypes.byref(pmc), pmc.cb):
        return None
    return pmc


CHILD = r"""
import src                      # memory guard first
import ctypes, json, time, numpy as np
import src.lib.sweep as sw
class PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("a", ctypes.c_ulong), ("PeakWS", ctypes.c_size_t), ("WS", ctypes.c_size_t),
                ("b", ctypes.c_size_t), ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("e", ctypes.c_size_t),
                ("Commit", ctypes.c_size_t), ("PeakCommit", ctypes.c_size_t)]
def mem():
    p = PMC(); p.cb = ctypes.sizeof(PMC)
    k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p
    fn = ctypes.WinDLL("psapi").GetProcessMemoryInfo; fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    fn(k.GetCurrentProcess(), ctypes.byref(p), p.cb)
    return p
backend, cells, n, n_boot, n_perm = "{backend}", {cells}, {n}, {n_boot}, {n_perm}
rng = np.random.default_rng(0)
X = rng.normal(size=(cells, n)); Y = 0.2 * X + rng.normal(size=(cells, n)); M = np.ones((cells, n), bool)
if backend == "gpu":
    assert sw._gpu() is not None
base = mem().Commit
t = time.perf_counter()
df = sw.mc_stats(X, Y, M, n_perm=n_perm, n_boot=n_boot, backend=backend)
secs = time.perf_counter() - t
m = mem()
print("RESULT " + json.dumps(dict(base_mb=base / 2**20, peak_commit_mb=m.PeakCommit / 2**20,
      peak_ws_mb=m.PeakWS / 2**20, secs=secs, backends=sorted(set(df["backend"])),
      ci_ok=bool(df["ci_lo"].notna().all()) if n_boot else True)))
"""


def _free_commit_gb():
    if os.name != "nt":
        pytest.skip("reads the Windows memory counters of a child process")
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
                   [(k, ctypes.c_ulonglong) for k in ("tp", "ap", "tpf", "apf", "tv", "av", "aev")]
    ms = MS()
    ms.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
    return ms.apf / 2**30


def run_measured_child(backend, cells, n, n_boot, n_perm, log_name):
    """Start ONE child, poll its commit / working set every 20 ms from outside, return both views."""
    if _free_commit_gb() < 3:
        pytest.skip("less than 3 GB of free commit on the machine: not starting a measurement child")
    code = CHILD.format(backend=backend, cells=cells, n=n, n_boot=n_boot, n_perm=n_perm)
    log_dir = ROOT / "results" / "crash_audit" / "logs_verify_sweep_stream"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / log_name
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen([sys.executable, "-c", code], cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
        k32 = ctypes.windll.kernel32
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        h = k32.OpenProcess(0x1000, False, proc.pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        sampled = {"commit": 0, "ws": 0, "n": 0}
        while proc.poll() is None:
            pmc = _mem_of_pid(h) if h else None
            if pmc is not None:
                sampled["commit"] = max(sampled["commit"], pmc.PagefileUsage)
                sampled["ws"] = max(sampled["ws"], pmc.WorkingSetSize)
                sampled["n"] += 1
            time.sleep(0.02)
        if h:
            k32.CloseHandle(h)
    text = log_path.read_text(encoding="utf-8")
    assert proc.returncode == 0, text[-3000:]
    res = json.loads([ln for ln in text.splitlines() if ln.startswith("RESULT ")][-1][7:])
    res.update(sampled_commit_mb=sampled["commit"] / 2**20, sampled_ws_mb=sampled["ws"] / 2**20,
               samples=sampled["n"])
    with open(log_path, "a", encoding="utf-8") as log:
        log.write("MEASURED " + json.dumps(res) + "\n")
    print(backend, res)
    return res


@pytest.mark.parametrize("backend", ["cpu", pytest.param("gpu", marks=requires_gpu)])
def test_peak_memory_2000_cells_2000_reps_N96_under_1_5_gb(backend):
    res = run_measured_child(backend, 2000, 96, 2000, 0, f"verify_peak_boot_{backend}.log")
    assert res["backends"] == [backend]
    assert res["ci_ok"]
    assert res["peak_commit_mb"] < 1536 and res["sampled_commit_mb"] < 1536
    assert res["peak_ws_mb"] < 1536
    assert res["samples"] > 10


@pytest.mark.parametrize("backend", ["cpu", pytest.param("gpu", marks=requires_gpu)])
def test_peak_memory_500_cells_10000_perms_N96_under_1_5_gb(backend):
    res = run_measured_child(backend, 500, 96, 0, 10_000, f"verify_peak_perm_{backend}.log")
    assert res["backends"] == [backend]
    assert res["peak_commit_mb"] < 1536 and res["sampled_commit_mb"] < 1536


# ===================================================================================================
# G. Verifier round 1, extension: more failure points on the REAL GPU, the fallback's memory on a big group,
#    sweep() end to end, tie-heavy data, and the n_jobs=3 process tree.
# ===================================================================================================
def _guard_no_unchunked_numpy_kernels(monkeypatch):
    """Fail if the OLD one-shot kernels (_bootstrap_ci_batch / _permutation_pvalue_batch) are ever called with
    numpy: on the CPU only the streamed kernels may run."""
    real_boot, real_perm = sw._bootstrap_ci_batch, sw._permutation_pvalue_batch

    def boot_guard(xp, *a, **kw):
        assert xp is not np, "un-chunked CPU bootstrap kernel used"
        return real_boot(xp, *a, **kw)

    def perm_guard(xp, *a, **kw):
        assert xp is not np, "un-chunked CPU permutation kernel used"
        return real_perm(xp, *a, **kw)

    monkeypatch.setattr(sw, "_bootstrap_ci_batch", boot_guard)
    monkeypatch.setattr(sw, "_permutation_pvalue_batch", perm_guard)


@requires_gpu
def test_real_gpu_bootstrap_kernel_failure_midrun_redoes_only_unfinished(monkeypatch):
    """Same as the permutation-failure test in section C, but the CuPy error comes from the BOOTSTRAP kernel
    of chunk 3 (so that chunk's permutation step never ran: the chunk must be redone whole on the CPU)."""
    import cupy as cp
    from cupy_backends.cuda.api.runtime import CUDARuntimeError
    n, G, n_perm, n_boot = 60, 70, 2000, 500
    X, Y, mask = make_cells(G, T=n, seed=41, n_lo=n)
    budget_mb = 10 * n_perm * n * 24 / 2**20 + 0.01                      # 10-cell chunks (perm is the binding one)
    pure_gpu = mc_stats(X, Y, mask, n_perm=n_perm, n_boot=n_boot, backend="gpu", gpu_mem_budget_mb=budget_mb)
    pure_cpu = mc_stats(X, Y, mask, n_perm=n_perm, n_boot=n_boot, backend="cpu")

    log = []
    real_stream = sw._mc_cpu_streamed

    def stream_spy(x, *a, **k):
        log.append(x.shape[0])
        return real_stream(x, *a, **k)

    monkeypatch.setattr(sw, "_mc_cpu_streamed", stream_spy)
    _guard_no_unchunked_numpy_kernels(monkeypatch)
    guarded_boot = sw._bootstrap_ci_batch
    calls = {"n": 0}

    def flaky_boot(xp, *a, **kw):
        if xp is cp:
            calls["n"] += 1
            if calls["n"] == 3:
                raise CUDARuntimeError(700)                              # cudaErrorIllegalAddress
        return guarded_boot(xp, *a, **kw)

    monkeypatch.setattr(sw, "_bootstrap_ci_batch", flaky_boot)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        got = mc_stats(X, Y, mask, n_perm=n_perm, n_boot=n_boot, backend="gpu", gpu_mem_budget_mb=budget_mb)
    monkeypatch.undo()
    msgs = [str(x.message) for x in w]
    assert any("Keeping the 20 cells" in m and "redoing the other 50" in m for m in msgs), msgs
    be = got["backend"].to_numpy()
    assert list(be[:20]) == ["gpu"] * 20 and list(be[20:]) == ["cpu"] * 50
    assert log == [50]
    assert_identical(got.iloc[:20], pure_gpu.iloc[:20], exact=True)
    assert_identical(got.iloc[20:], pure_cpu.iloc[20:], exact=True)


@requires_gpu
def test_real_gpu_setup_failure_sends_whole_group_to_streamed_cpu(monkeypatch):
    """The GPU dies while building the permutation plan on the device (before any chunk): every cell is redone
    on the streamed CPU kernel and the numbers are exactly the pure-CPU ones."""
    from cupy_backends.cuda.api.runtime import CUDARuntimeError
    X, Y, mask = make_cells(45, seed=43)                                  # many n-groups
    pure_cpu = mc_stats(X, Y, mask, n_perm=800, n_boot=300, backend="cpu")
    _guard_no_unchunked_numpy_kernels(monkeypatch)

    def broken_plan(*a, **k):
        raise CUDARuntimeError(2)                                         # status 2 = cudaErrorMemoryAllocation
    monkeypatch.setattr(sw, "_permutation_indices_gpu", broken_plan)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        got = mc_stats(X, Y, mask, n_perm=800, n_boot=300, backend="gpu")
    ok = got["n"] >= 8
    assert set(got.loc[ok, "backend"]) == {"cpu"}
    assert sum("GPU failed" in str(x.message) for x in w) == got.loc[ok, "n"].nunique()   # one warning per group
    assert_identical(got, pure_cpu, exact=True)


def _toy_sweep_inputs(seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("2015-01", "2024-12", freq="M")
    X = pd.DataFrame(rng.normal(size=(len(idx), 4)), index=idx, columns=[f"s{i}" for i in range(4)])
    Y = pd.DataFrame(0.3 * X.values[:, :3] + rng.normal(size=(len(idx), 3)), index=idx, columns=["t0", "t1", "t2"])
    X.iloc[:7, 1] = np.nan                                                # different N per signal -> several n-groups
    X.iloc[-15:, 2] = np.nan
    covid = pd.Series(((idx >= pd.Period("2020-03", "M")) & (idx <= pd.Period("2021-06", "M"))).astype(int), index=idx)
    meta = dict(category={c: "test" for c in X.columns}, covid_flag=covid, n_perm=600, n_boot=250, seed=42)
    return X, Y, meta


@requires_gpu
def test_sweep_end_to_end_gpu_failure_keeps_gpu_rows_and_redoes_rest_on_cpu(monkeypatch):
    from src.lib.sweep import sweep
    X, Y, meta = _toy_sweep_inputs()
    lags = range(-1, 3)
    pure_gpu = sweep(X, Y, lags, dict(meta, use_gpu=True))
    pure_cpu = sweep(X, Y, lags, dict(meta, use_gpu=False))
    assert set(pure_gpu.loc[pure_gpu["boot_backend"] != "", "boot_backend"]) == {"gpu"}
    _gpu_fail_on_call(monkeypatch, 3, lambda: RuntimeError("simulated CUDA hiccup"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = sweep(X, Y, lags, dict(meta, use_gpu=True))
    monkeypatch.undo()
    be = got["boot_backend"].to_numpy()
    assert (be == "gpu").sum() >= 1 and (be == "cpu").sum() >= 1
    for col in ["boot_ci_low", "boot_ci_high", "p_perm", "pearson_r", "pearson_p", "q_bh"]:
        g, c, x = pure_gpu[col].to_numpy(float), pure_cpu[col].to_numpy(float), got[col].to_numpy(float)
        np.testing.assert_array_equal(x[be == "gpu"], g[be == "gpu"], err_msg=col)
        np.testing.assert_array_equal(x[be == "cpu"], c[be == "cpu"], err_msg=col)


def test_sweep_end_to_end_cpu_matches_old_module_and_n_boot_zero_works():
    """sweep() on the CPU gives the old module's numbers (exactly), and meta n_boot=0 no longer crashes."""
    from src.lib.sweep import sweep
    X, Y, meta = _toy_sweep_inputs(seed=1)
    lags = range(0, 3)
    new = sweep(X, Y, lags, dict(meta, use_gpu=False))
    old = OLD.sweep(X, Y, lags, dict(meta, use_gpu=False))
    for col in ["n", "pearson_r", "pearson_p", "q_bh", "boot_ci_low", "boot_ci_high", "p_perm", "q_bh_perm"]:
        np.testing.assert_array_equal(new[col].to_numpy(float), old[col].to_numpy(float), err_msg=col)
    with pytest.raises(IndexError):
        OLD.sweep(X, Y, lags, dict(meta, use_gpu=False, n_boot=0))
    z = sweep(X, Y, lags, dict(meta, use_gpu=False, n_boot=0))
    assert z["boot_ci_low"].isna().all() and z["boot_ci_high"].isna().all()
    np.testing.assert_array_equal(z["p_perm"].to_numpy(float), new["p_perm"].to_numpy(float))


@pytest.mark.parametrize("kind", ["binary", "small_ints"])
@pytest.mark.parametrize("budget_mb", [0.003, 256])
def test_tie_heavy_data_counts_every_tie_however_the_work_is_split(kind, budget_mb):
    """Discrete data make |r_perm| == |r_obs| ties common. In the old one-shot kernel rounding decided them, so its
    p-values were too small (audit finding SO-15). With whole numbers every tie can be counted exactly: check that
    blocking the permutations (tiny budget = many blocks/chunks) does not lose any of them."""
    rng = np.random.default_rng(77)
    C, T = 60, 40
    if kind == "binary":
        X = rng.integers(0, 2, size=(C, T)).astype(float)
        Y = rng.integers(0, 2, size=(C, T)).astype(float)
    else:
        X = rng.integers(0, 4, size=(C, T)).astype(float)
        Y = rng.integers(0, 3, size=(C, T)).astype(float)
    mask = np.ones((C, T), bool)
    mask[: C // 2, :5] = False                                             # two n-groups
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        new = mc_stats(X, Y, mask, n_perm=3000, n_boot=0, backend="cpu", cpu_mem_budget_mb=budget_mb)
        old = OLD.mc_stats(X, Y, mask, n_perm=3000, n_boot=50, backend="cpu")
    finite = np.isfinite(new["r_obs"].to_numpy())
    np.testing.assert_array_equal(new["r_obs"].to_numpy(), old["r_obs"].to_numpy())
    exact = np.full(C, np.nan)
    for n, rows in ((T - 5, np.arange(C // 2)), (T, np.arange(C // 2, C))):
        shuffles = OLD._permutation_indices(n, 3000, 42)                    # the shuffles of the old kernel (and of the new one)
        for i in rows[finite[rows]]:
            x, y = X[i, mask[i]].astype(int), Y[i, mask[i]].astype(int)
            cov = np.abs(n * (x * y[shuffles]).sum(axis=1) - x.sum() * y.sum())              # n^2 x covariance, no rounding
            exact[i] = (1 + (cov >= abs(n * (x * y).sum() - x.sum() * y.sum())).sum()) / 3001
    np.testing.assert_array_equal(new["p_perm"].to_numpy()[finite], exact[finite])
    lost = old["p_perm"].to_numpy()[finite] < exact[finite]
    print(f"{kind} budget={budget_mb}: the old kernel lost ties in {lost.sum()} of {finite.sum()} cells")
    assert lost.any() and (old["p_perm"].to_numpy()[finite] <= exact[finite]).all()


# --- memory of the GPU-failure fallback on a big group, and of the n_jobs=3 process tree -----------------
CHILD_FAIL = r'''
import src                      # memory guard first
import ctypes, json, time, warnings, numpy as np
import src.lib.sweep as sw
class PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("a", ctypes.c_ulong), ("PeakWS", ctypes.c_size_t), ("WS", ctypes.c_size_t),
                ("b", ctypes.c_size_t), ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("e", ctypes.c_size_t),
                ("Commit", ctypes.c_size_t), ("PeakCommit", ctypes.c_size_t)]
def mem():
    p = PMC(); p.cb = ctypes.sizeof(PMC)
    k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p
    fn = ctypes.WinDLL("psapi").GetProcessMemoryInfo; fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    fn(k.GetCurrentProcess(), ctypes.byref(p), p.cb)
    return p
mode, cells, n, n_boot, n_perm, n_jobs = "{mode}", {cells}, {n}, {n_boot}, {n_perm}, {n_jobs}
rng = np.random.default_rng(0)
if mode == "gpu_fail":
    X = rng.normal(size=(cells, n)); Y = 0.2 * X + rng.normal(size=(cells, n)); M = np.ones((cells, n), bool)
    import cupy as cp
    from cupy_backends.cuda.api.runtime import CUDARuntimeError
    real = sw._permutation_pvalue_batch
    calls = [0]
    def flaky(xp, *a, **k):
        if xp is cp:
            calls[0] += 1
            if calls[0] == 3:
                raise CUDARuntimeError(700)
        return real(xp, *a, **k)
    sw._permutation_pvalue_batch = flaky
    backend = "gpu"
else:   # many n-groups for the 3-worker joblib pool
    T = n
    X = rng.normal(size=(cells, T)); Y = 0.2 * X + rng.normal(size=(cells, T)); M = np.zeros((cells, T), bool)
    for i in range(cells):
        M[i, : 40 + (i % 50)] = True
    backend = "cpu"
base = mem().Commit
t = time.perf_counter()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    df = sw.mc_stats(X, Y, M, n_perm=n_perm, n_boot=n_boot, backend=backend, n_jobs=n_jobs)
secs = time.perf_counter() - t
m = mem()
vc = {{k: int(v) for k, v in df["backend"].value_counts().items()}}
print("RESULT " + json.dumps(dict(base_mb=base / 2**20, peak_commit_mb=m.PeakCommit / 2**20,
      peak_ws_mb=m.PeakWS / 2**20, secs=secs, backend_counts=vc,
      gpu_warnings=sum("GPU failed" in str(x.message) for x in w),
      ci_ok=bool(df["ci_lo"].notna().all()), p_ok=bool(df["p_perm"].notna().all()))))
'''


class _PE32(ctypes.Structure):
    _fields_ = [("dwSize", ctypes.c_ulong), ("cntUsage", ctypes.c_ulong), ("th32ProcessID", ctypes.c_ulong),
                ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", ctypes.c_ulong), ("cntThreads", ctypes.c_ulong),
                ("th32ParentProcessID", ctypes.c_ulong), ("pcPriClassBase", ctypes.c_long), ("dwFlags", ctypes.c_ulong),
                ("szExeFile", ctypes.c_char * 260)]


def _descendants(root_pid):
    """PIDs of root_pid and all its descendants (Toolhelp snapshot)."""
    k32 = ctypes.windll.kernel32
    k32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    k32.Process32First.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    k32.Process32Next.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    snap = k32.CreateToolhelp32Snapshot(0x2, 0)
    parent = {}
    e = _PE32()
    e.dwSize = ctypes.sizeof(_PE32)
    ok = k32.Process32First(snap, ctypes.byref(e))
    while ok:
        parent[e.th32ProcessID] = e.th32ParentProcessID
        ok = k32.Process32Next(snap, ctypes.byref(e))
    k32.CloseHandle(snap)
    tree, grew = {root_pid}, True
    while grew:
        new = {p for p, pp in parent.items() if pp in tree and p not in tree}
        tree |= new
        grew = bool(new)
    return tree


def run_tree_measured_child(mode, cells, n, n_boot, n_perm, n_jobs, log_name):
    """ONE child; every 50 ms sum the commit of the child and all its descendants (joblib workers)."""
    if _free_commit_gb() < 4:
        pytest.skip("less than 4 GB of free commit on the machine: not starting a measurement child")
    code = CHILD_FAIL.format(mode=mode, cells=cells, n=n, n_boot=n_boot, n_perm=n_perm, n_jobs=n_jobs)
    log_dir = ROOT / "results" / "crash_audit" / "logs_verify_sweep_stream"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / log_name
    k32 = ctypes.windll.kernel32
    k32.OpenProcess.restype = ctypes.c_void_p
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    peak_tree, peak_procs, samples = 0, 0, 0
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen([sys.executable, "-c", code], cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            total, nproc = 0, 0
            for pid in _descendants(proc.pid):
                h = k32.OpenProcess(0x1000, False, pid)
                if h:
                    pmc = _mem_of_pid(h)
                    k32.CloseHandle(h)
                    if pmc is not None:
                        total += pmc.PagefileUsage
                        nproc += 1
            peak_tree, peak_procs = max(peak_tree, total), max(peak_procs, nproc)
            samples += 1
            time.sleep(0.05)
    text = log_path.read_text(encoding="utf-8")
    assert proc.returncode == 0, text[-3000:]
    res = json.loads([ln for ln in text.splitlines() if ln.startswith("RESULT ")][-1][7:])
    res.update(sampled_tree_commit_mb=peak_tree / 2**20, max_processes=peak_procs, samples=samples)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write("MEASURED " + json.dumps(res) + "\n")
    print(mode, res)
    return res


@requires_gpu
def test_peak_memory_gpu_failure_fallback_on_big_group_under_1_5_gb():
    """400 cells x 20,000 permutations x N=76 (+2,000 bootstrap reps), the GPU dies on chunk 3. The OLD fallback
    would rebuild 386 x 20,000 x 76 float64 = 4.7 GB (x3 temporaries) in one go; the new one streams it."""
    res = run_tree_measured_child("gpu_fail", 400, 76, 2000, 20_000, 1, "verify_peak_gpu_fail_fallback.log")
    assert res["gpu_warnings"] == 1
    assert res["backend_counts"].get("gpu", 0) > 0 and res["backend_counts"].get("cpu", 0) > 300
    assert res["ci_ok"] and res["p_ok"]
    assert res["peak_commit_mb"] < 1536 and res["sampled_tree_commit_mb"] < 1536


def test_peak_memory_cpu_three_workers_process_tree():
    """Many n-groups, n_jobs=6 asked -> at most 3 workers; whole process tree measured from outside."""
    res = run_tree_measured_child("cpu_pool", 1500, 96, 2000, 2000, 6, "verify_peak_cpu_pool_tree.log")
    assert res["backend_counts"] == {"cpu": 1500}
    assert res["max_processes"] <= 1 + 3 + 1          # parent + <=3 loky workers (+1 loky resource tracker)
    assert res["sampled_tree_commit_mb"] < 3 * 1024    # informational bound; the 1.5 GB target is per n_jobs=1 run
