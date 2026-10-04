"""
tests/test_ml_perf_determinism.py -- PERFORMANCE + DETERMINISM checks for the two ML
trainers (Python reference src/ml/trainer_py.py and C++ cpp/ml_trainer/), per
notes/ML_SPEC.md.

What this file checks, in plain words
-------------------------------------
1. Thread-count invariance (C++): the same input run with n_threads = 1, 2, 6, 12 must
   give BYTE-IDENTICAL output files (spec section 0: "results identical for any thread
   count"). Covers walkforward for every model, and pbo (which reads OMP_NUM_THREADS).
2. Worker-count invariance (Python): walkforward with n_jobs 1 vs 6 must give
   byte-identical files.
3. Repeatability: bootstrap / permtest run twice with the same seed -> identical bytes.
4. Cross-language exactness of the SUMMARY files (`<out>_summary.csv`): the comparison
   harness (src/ml/compare_py_cpp.py) only diffs the per-rep tables, so the quantile /
   PBO / p-value summaries were never compared. The spec says stats must match EXACTLY.
5. A realistic benchmark (only when the environment variable ML_BENCH=1 is set, because
   the Python side takes several minutes): 150 monthly rows x 20 features walk-forward
   for every model, pbo S=16 (12870 combos) on a 500x40 matrix, bootstrap B=10000,
   permtest B=10000. Prints wall times + peak memory, and writes
   results/tables/ml_perf_benchmark.csv.

How to run:
    pytest tests/test_ml_perf_determinism.py -q                 # determinism (~1-2 min)
    ML_BENCH=1 pytest tests/test_ml_perf_determinism.py -q -s -k bench   # benchmark

Numbers are compared BITWISE (float.hex), never with a tolerance, except the linear
models' cross-language check, which uses the spec's 1e-9.
"""

import csv
import ctypes
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from src.ml.make_synthetic import (
    make_dataset,
    make_return_series,
    make_strategy_matrix,
    make_xy_pair,
    write_dataset_csv,
    write_matrix_csv,
    write_series_csv,
)

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "cpp" / "ml_trainer" / "build" / "ml_trainer.exe"

pytestmark = pytest.mark.skipif(not BIN.exists(), reason="C++ trainer not built (run cpp/ml_trainer/build.sh)")

QUANTILE_LEVELS = [0.025, 0.05, 0.10, 0.25, 0.5, 0.75, 0.90, 0.95, 0.975]


# ------------------------------------------------------------------------- helpers --
def _peak_mb(proc: subprocess.Popen) -> float:
    """Peak memory (working set, MB) of a FINISHED child process, read from Windows'
    GetProcessMemoryInfo via its still-open process handle. NaN if unavailable."""
    if os.name != "nt":
        return float("nan")

    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

    try:
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(int(proc._handle)),
                                                      ctypes.byref(pmc), pmc.cb)
        return pmc.PeakWorkingSetSize / 1e6 if ok else float("nan")
    except Exception:
        return float("nan")


def run(argv, omp_threads=None, timeout=1800):
    """Runs one command; returns (wall_seconds, peak_MB). Raises if it fails."""
    env = dict(os.environ)
    if omp_threads is not None:
        env["OMP_NUM_THREADS"] = str(omp_threads)
    t0 = time.perf_counter()
    proc = subprocess.Popen([str(a) for a in argv], cwd=str(ROOT), env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out, err = proc.communicate(timeout=timeout)
    wall = time.perf_counter() - t0
    peak = _peak_mb(proc)
    assert proc.returncode == 0, f"command failed: {argv}\nstdout={out}\nstderr={err}"
    return wall, peak


def cpp(*args, omp_threads=None):
    return run([BIN, *args], omp_threads=omp_threads)


def py(*args):
    return run([sys.executable, "-m", "src.ml.trainer_py", *args])


def write_config(path: Path, **kv) -> None:
    path.write_text("".join(f"{k}={v}\n" for k, v in kv.items()), encoding="utf-8")


def summary_of(out: Path) -> Path:
    return out.with_name(out.stem + "_summary.csv")


def read_table(path: Path):
    """CSV -> (header, rows); every numeric cell turned into its exact bit pattern
    (float.hex) so equality below is BITWISE; NaN normalized to 'nan'."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    out = []
    for r in body:
        cells = []
        for c in r:
            try:
                v = float(c)
                cells.append("nan" if math.isnan(v) else v.hex())
            except ValueError:
                cells.append(c)            # text cell (status, dates)
        out.append(cells)
    return header, out


def first_bitwise_diffs(path_a: Path, path_b: Path, limit=5):
    ha, ra = read_table(path_a)
    hb, rb = read_table(path_b)
    assert ha == hb, f"headers differ: {ha} vs {hb}"
    assert len(ra) == len(rb), f"row counts differ: {len(ra)} vs {len(rb)}"
    diffs = []
    for i, (x, y) in enumerate(zip(ra, rb)):
        for j, (a, b) in enumerate(zip(x, y)):
            if a != b:
                diffs.append((i, ha[j], a, b))
    return diffs[:limit], len(diffs)


# ------------------------------------------------------------------- shared inputs --
MODELS = {
    "ridge": dict(model="ridge", **{"lambda": 1.0}),
    "ridge_inner_cv": dict(model="ridge", inner_cv=1),
    "enet": dict(model="enet", **{"lambda": 0.05}, alpha=0.5),
    "logit": dict(model="logit", **{"lambda": 0.1}),
    "gbm": dict(model="gbm", gbm_n_trees=100),
}


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    """Writes every synthetic input once: the realistic 150 x 20 dataset, a small
    Python-friendly dataset, a 500 x 40 strategy matrix, a return series and an x/y pair."""
    d = tmp_path_factory.mktemp("ml_perf")
    # 150 monthly rows (2012-01 .. 2024-06) x 20 features -- the realistic shape.
    write_dataset_csv(make_dataset(n_features=20, seed=42, end_month="2024-06", y_mode="logit_friendly"),
                      d / "big.csv")
    # Small dataset for the slow Python determinism checks (72 rows x 6 features).
    write_dataset_csv(make_dataset(n_features=6, seed=7, start_month="2018-01", end_month="2023-12",
                                   y_mode="logit_friendly"), d / "small.csv")
    write_matrix_csv(make_strategy_matrix(n_rows=500, n_strategies=40, seed=9, skill_strategies=(0, 3)),
                     d / "matrix.csv")
    write_series_csv(make_return_series(n=500, seed=13), d / "series.csv")
    xy = make_xy_pair(n=150, seed=17)
    write_series_csv(xy["x"].to_numpy(), d / "x.csv", col="x")
    write_series_csv(xy["y"].to_numpy(), d / "y.csv", col="y")
    return d


# ============================================ 1. C++ walkforward thread invariance ==
@pytest.mark.parametrize("name", list(MODELS))
def test_cpp_walkforward_identical_for_1_2_6_12_threads(work, name):
    outs = {}
    for nt in (1, 2, 6, 12):
        cfg = work / f"cfg_{name}_{nt}.txt"
        write_config(cfg, **MODELS[name], n_threads=nt)
        preds, coefs = work / f"cpp_{name}_t{nt}.csv", work / f"cpp_{name}_t{nt}_coefs.csv"
        cpp("walkforward", "--data", work / "big.csv", "--config", cfg, "--out", preds, "--coefs", coefs)
        outs[nt] = (preds.read_bytes(), coefs.read_bytes() if coefs.exists() else b"")
    ok_rows = sum(1 for line in outs[1][0].decode().splitlines() if line.endswith(",ok"))
    assert ok_rows > 50, "sanity: most rows should have produced a prediction"
    for nt in (2, 6, 12):
        assert outs[nt][0] == outs[1][0], f"{name}: preds.csv differs between 1 and {nt} threads"
        assert outs[nt][1] == outs[1][1], f"{name}: coefs.csv differs between 1 and {nt} threads"


# ==================================================== 2. C++ pbo thread invariance ==
def test_cpp_pbo_identical_for_1_2_6_12_threads(work):
    blobs = {}
    for nt in (1, 2, 6, 12):
        out = work / f"pbo_t{nt}.csv"
        cpp("pbo", "--matrix", work / "matrix.csv", "--S", 16, "--out", out, omp_threads=nt)
        blobs[nt] = (out.read_bytes(), summary_of(out).read_bytes())
    n_combos = len(blobs[1][0].decode().splitlines()) - 1
    assert n_combos == 12870, "C(16,8) combinations expected"
    for nt in (2, 6, 12):
        assert blobs[nt] == blobs[1], f"pbo output differs between OMP_NUM_THREADS=1 and {nt}"


# ===================================== 3. C++ bootstrap / permtest repeatability ==
def test_cpp_bootstrap_and_permtest_repeatable_across_runs_and_thread_env(work):
    for nt in (1, 12, 12):          # same seed, different thread env, run twice at 12
        b, p = work / f"boot_rep_{nt}.csv", work / f"perm_rep_{nt}.csv"
        cpp("bootstrap", "--series", work / "series.csv", "--block", 10, "--reps", 2000, "--seed", 5,
            "--out", b, omp_threads=nt)
        cpp("permtest", "--x", work / "x.csv", "--y", work / "y.csv", "--reps", 2000, "--seed", 5,
            "--out", p, omp_threads=nt)
    for f in ("boot_rep_{}.csv", "perm_rep_{}.csv"):
        a, z = work / f.format(1), work / f.format(12)
        assert a.read_bytes() == z.read_bytes()
        assert summary_of(a).read_bytes() == summary_of(z).read_bytes()


# ========================================= 4. Python walkforward n_jobs invariance ==
PY_SMALL = {
    "ridge": dict(model="ridge", min_train=24),
    "ridge_inner_cv": dict(model="ridge", inner_cv=1, inner_folds=3, min_train=24),
    "enet": dict(model="enet", **{"lambda": 0.05}, min_train=24),
    "logit": dict(model="logit", **{"lambda": 0.1}, min_train=24),
    "gbm": dict(model="gbm", gbm_n_trees=15, min_train=24),
}


@pytest.fixture(scope="module")
def py_small_runs(work):
    """Runs Python with n_jobs 1 and 6, and C++ with 12 threads, on the small dataset,
    once per model (shared by the two tests below)."""
    res = {}
    for name, kv in PY_SMALL.items():
        paths = {}
        for tag, nt, runner in (("py1", 1, py), ("py6", 6, py), ("cpp12", 12, cpp)):
            cfg = work / f"small_cfg_{name}_{tag}.txt"
            write_config(cfg, **kv, n_threads=nt)
            preds, coefs = work / f"small_{name}_{tag}.csv", work / f"small_{name}_{tag}_coefs.csv"
            runner("walkforward", "--data", work / "small.csv", "--config", cfg, "--out", preds, "--coefs", coefs)
            paths[tag] = (preds, coefs)
        res[name] = paths
    return res


@pytest.mark.parametrize("name", list(PY_SMALL))
def test_python_walkforward_identical_for_njobs_1_and_6(py_small_runs, name):
    (p1, c1), (p6, c6) = py_small_runs[name]["py1"], py_small_runs[name]["py6"]
    assert p1.read_bytes() == p6.read_bytes(), f"{name}: Python preds differ between n_jobs=1 and 6"
    assert c1.read_bytes() == c6.read_bytes(), f"{name}: Python coefs differ between n_jobs=1 and 6"


@pytest.mark.parametrize("name", list(PY_SMALL))
def test_python_njobs6_vs_cpp_12threads(py_small_runs, name):
    """gbm must be bit-exact; linear models within the spec's 1e-9."""
    (pp, _), (cp, _) = py_small_runs[name]["py6"], py_small_runs[name]["cpp12"]
    if name == "gbm":
        diffs, n = first_bitwise_diffs(pp, cp)
        assert n == 0, f"gbm py vs cpp not bit-identical: {n} cells, e.g. {diffs}"
        return
    hp, rp = read_table(pp)
    _, rc = read_table(cp)
    for a, b in zip(rp, rc):
        for col, x, y in zip(hp, a, b):
            if col in ("pred", "prob", "lambda_used") and x != y:
                fx, fy = float.fromhex(x), float.fromhex(y)
                assert abs(fx - fy) <= 1e-9, f"{name} {col}: {fx!r} vs {fy!r}"


# ================================ 5. Cross-language exactness of SUMMARY files ======
def test_bootstrap_summary_quantiles_bit_identical_py_vs_cpp(work):
    """Spec section 5/7: bootstrap quantiles are numpy 'linear' (type 7), exact equality.
    numpy's linear interpolation uses  b - (b-a)*(1-g)  when g >= 0.5 (and a + (b-a)*g
    otherwise); a C++ that always uses a + g*(b-a) is 1 ULP off for some inputs. Seed 25
    on this 120-value series with 2000 reps is a known trigger (q=0.10 -> g=0.9)."""
    write_series_csv(make_return_series(n=120, seed=11), work / "r120.csv")
    co, po = work / "bq_cpp.csv", work / "bq_py.csv"
    args = ["bootstrap", "--series", work / "r120.csv", "--block", 6, "--reps", 2000, "--seed", 25]
    cpp(*args, "--out", co)
    py(*args, "--out", po)
    diffs, n = first_bitwise_diffs(co, po)
    assert n == 0, f"per-rep tables differ: {diffs}"
    diffs, n = first_bitwise_diffs(summary_of(co), summary_of(po))
    assert n == 0, (f"bootstrap SUMMARY quantiles differ between C++ and Python in {n} cell(s) "
                    f"(row, column, cpp_hex, py_hex): {diffs}")


def test_cpp_bootstrap_summary_equals_numpy_quantile_of_its_own_reps(work):
    """Same defect, checked without running Python: recompute numpy type-7 quantiles from
    C++'s own per-rep table and compare to C++'s summary file, over several seeds."""
    write_series_csv(make_return_series(n=120, seed=11), work / "r120b.csv")
    bad = []
    for seed in range(20, 40):
        out = work / f"bq_seed{seed}.csv"
        cpp("bootstrap", "--series", work / "r120b.csv", "--block", 6, "--reps", 2000, "--seed", seed,
            "--out", out)
        _, rows = read_table(out)
        means = np.array([float.fromhex(r[1]) for r in rows])
        _, summ = read_table(summary_of(out))
        ref = np.quantile(means, QUANTILE_LEVELS, method="linear")
        for i, r in enumerate(summ):
            if float.fromhex(r[1]) != ref[i]:
                bad.append((seed, QUANTILE_LEVELS[i], float.fromhex(r[1]), float(ref[i])))
    assert not bad, f"C++ quantile_linear != numpy 'linear' in {len(bad)} case(s), e.g. {bad[:3]}"


def test_pbo_and_permtest_summaries_bit_identical_py_vs_cpp(work):
    """Smaller sizes than the benchmark so this stays fast in Python."""
    write_matrix_csv(make_strategy_matrix(n_rows=160, n_strategies=10, seed=4), work / "m_small.csv")
    co, po = work / "pbo_c.csv", work / "pbo_p.csv"
    cpp("pbo", "--matrix", work / "m_small.csv", "--S", 8, "--out", co)
    py("pbo", "--matrix", work / "m_small.csv", "--S", 8, "--out", po)
    assert first_bitwise_diffs(co, po)[1] == 0
    assert first_bitwise_diffs(summary_of(co), summary_of(po))[1] == 0

    co, po = work / "perm_c.csv", work / "perm_p.csv"
    args = ["permtest", "--x", work / "x.csv", "--y", work / "y.csv", "--reps", 1000, "--seed", 3]
    cpp(*args, "--out", co)
    py(*args, "--out", po)
    assert first_bitwise_diffs(co, po)[1] == 0
    assert first_bitwise_diffs(summary_of(co), summary_of(po))[1] == 0


def test_pbo_40_strategies_lambda_diffs_are_only_libm_log_ulps(work):
    """With N=40 strategies, omega = 21/41 gives omega/(1-omega) = 1.05, and Windows'
    UCRT math.log(1.05) (Python) is 1 ULP below the correctly-rounded value that MinGW's
    std::log returns (C++). So per-combination lambda_c can differ by 1 ULP between the
    languages, i.e. pbo is NOT bit-exact for every N, contrary to the integration report.
    This test pins the difference down to exactly that cause: every differing cell must
    be 1 ULP apart and equal +-log(1.05); the PBO value itself must be identical."""
    write_matrix_csv(make_strategy_matrix(n_rows=160, n_strategies=40, seed=9, skill_strategies=(0, 3)),
                     work / "m40.csv")
    co, po = work / "pbo40_c.csv", work / "pbo40_p.csv"
    cpp("pbo", "--matrix", work / "m40.csv", "--S", 8, "--out", co)
    py("pbo", "--matrix", work / "m40.csv", "--S", 8, "--out", po)
    _, rc = read_table(co)
    _, rp = read_table(po)
    for a, b in zip(rc, rp):
        if a[1] != b[1]:
            fa, fb = float.fromhex(a[1]), float.fromhex(b[1])
            assert abs(fa - fb) <= math.ulp(fa), f"combo {a[0]}: {fa!r} vs {fb!r} more than 1 ULP apart"
            assert abs(abs(fa) - 0.0487901641694320) < 1e-15, f"unexpected differing lambda {fa!r}"
    assert summary_of(co).read_text().split()[-1] == summary_of(po).read_text().split()[-1]


# ======================================================= 6. Realistic benchmark ======
@pytest.mark.skipif(os.environ.get("ML_BENCH") != "1", reason="set ML_BENCH=1 to run the multi-minute benchmark")
def test_bench_realistic_workload(work):
    """Times the realistic workload in both languages and checks the two agree.
    Python walkforward uses n_jobs=6 (its fastest sensible setting); C++ is timed at
    1, 6 and 12 threads. Results -> results/tables/ml_perf_benchmark.csv."""
    rows = []

    def record(case, py_t, py_mb, c1, c6, c12, c_mb, ok):
        rows.append(dict(case=case, py_s=round(py_t, 3), py_peak_mb=round(py_mb, 1),
                         cpp_1t_s=round(c1, 3), cpp_6t_s=round(c6, 3), cpp_12t_s=round(c12, 3),
                         cpp_peak_mb=round(c_mb, 1), speedup_1t=round(py_t / c1, 1),
                         speedup_best=round(py_t / min(c1, c6, c12), 1), outputs_agree=ok))
        print(rows[-1], flush=True)

    # walkforward, every model, 150 x 20
    for name, kv in MODELS.items():
        times, mbs = {}, []
        for nt in (1, 6, 12):
            cfg = work / f"bench_{name}_{nt}.txt"
            write_config(cfg, **kv, n_threads=nt)
            t, mb = cpp("walkforward", "--data", work / "big.csv", "--config", cfg,
                        "--out", work / f"bench_c_{name}_{nt}.csv", "--coefs", work / f"bench_c_{name}_{nt}_co.csv")
            times[nt] = t
            mbs.append(mb)
        cfg = work / f"bench_{name}_py.txt"
        write_config(cfg, **kv, n_threads=6)
        pp = work / f"bench_p_{name}.csv"
        pt, pmb = py("walkforward", "--data", work / "big.csv", "--config", cfg, "--out", pp,
                     "--coefs", work / f"bench_p_{name}_co.csv")
        hp, rp = read_table(pp)
        _, rc = read_table(work / f"bench_c_{name}_12.csv")
        maxdiff = 0.0
        for a, b in zip(rp, rc):
            for col, x, y in zip(hp, a, b):
                if col == "pred" and x != y and "nan" not in (x, y):
                    maxdiff = max(maxdiff, abs(float.fromhex(x) - float.fromhex(y)))
        record(f"walkforward_{name}_150x20", pt, pmb, times[1], times[6], times[12], max(mbs),
               f"max|dpred|={maxdiff:.3g}")

    # pbo 500 x 40, S=16
    times, mbs = {}, []
    for nt in (1, 6, 12):
        out = work / f"bench_pbo_c{nt}.csv"
        t, mb = cpp("pbo", "--matrix", work / "matrix.csv", "--S", 16, "--out", out, omp_threads=nt)
        times[nt] = t
        mbs.append(mb)
    pt, pmb = py("pbo", "--matrix", work / "matrix.csv", "--S", 16, "--out", work / "bench_pbo_p.csv")
    n_diff = first_bitwise_diffs(work / "bench_pbo_c12.csv", work / "bench_pbo_p.csv")[1]
    n_diff += first_bitwise_diffs(summary_of(work / "bench_pbo_c12.csv"), summary_of(work / "bench_pbo_p.csv"))[1]
    record("pbo_500x40_S16", pt, pmb, times[1], times[6], times[12], max(mbs), f"diff_cells={n_diff}")

    # bootstrap B=10000 (n=500, L=10) and permtest B=10000 (n=150): single-threaded by design
    for case, args in (
        ("bootstrap_n500_B10000", ["bootstrap", "--series", work / "series.csv", "--block", 10,
                                   "--reps", 10000, "--seed", 1]),
        ("permtest_n150_B10000", ["permtest", "--x", work / "x.csv", "--y", work / "y.csv",
                                  "--reps", 10000, "--seed", 1]),
    ):
        co, po = work / f"bench_{case}_c.csv", work / f"bench_{case}_p.csv"
        t1, mb = cpp(*args, "--out", co, omp_threads=1)
        pt, pmb = py(*args, "--out", po)
        n_rep = first_bitwise_diffs(co, po)[1]
        n_sum = first_bitwise_diffs(summary_of(co), summary_of(po))[1]
        record(case, pt, pmb, t1, t1, t1, mb, f"rep_diff_cells={n_rep} summary_diff_cells={n_sum}")

    import pandas as pd
    out_dir = ROOT / "results" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "ml_perf_benchmark.csv", index=False)
    total_py = sum(r["py_s"] for r in rows)
    total_c1 = sum(r["cpp_1t_s"] for r in rows)
    total_cb = sum(min(r["cpp_1t_s"], r["cpp_6t_s"], r["cpp_12t_s"]) for r in rows)
    print(f"TOTAL python={total_py:.1f}s cpp_1thread={total_c1:.2f}s cpp_best={total_cb:.2f}s "
          f"speedup_1t={total_py / total_c1:.1f}x speedup_best={total_py / total_cb:.1f}x", flush=True)


# ================================================================ 7. ROUND 2 ========
# Extra checks added by the round-2 perf/determinism tester. Plain words for each:
#   7a. n_threads=0 ("use all cores") must follow OMP_NUM_THREADS without changing
#       results; asking for MORE threads than rows (64) must not change them either.
#   7b. Race-condition stress: run the same 12-thread job several times. A data race
#       (two threads writing shared memory) usually shows up as runs that differ.
#   7c. Python n_jobs 1 vs 6 vs 0 (= all cores) on the FULL 150 x 20 dataset (ridge only,
#       since it is the fastest Python model; the other models are covered on the small set).
#   7d. Memory must stay small and grow only linearly with the number of reps/combos.
#   7e. Run time must grow at the expected rate (no hidden blow-up) when rows double.
def _cpp_walk(work, data, name, kv, tag, omp_threads=None):
    """Runs one C++ walkforward; returns (preds bytes, coefs bytes, wall seconds, peak MB)."""
    cfg = work / f"r2_cfg_{name}_{tag}.txt"
    write_config(cfg, **kv)
    preds, coefs = work / f"r2_{name}_{tag}.csv", work / f"r2_{name}_{tag}_coefs.csv"
    t, mb = cpp("walkforward", "--data", data, "--config", cfg, "--out", preds, "--coefs", coefs,
                omp_threads=omp_threads)
    return preds.read_bytes(), (coefs.read_bytes() if coefs.exists() else b""), t, mb


R2_MODELS = {
    "gbm30": dict(model="gbm", gbm_n_trees=30),
    "ridge_inner_cv": dict(model="ridge", inner_cv=1),
    "logit_inner_cv": dict(model="logit", inner_cv=1),
    "enet": dict(model="enet", **{"lambda": 0.05}, alpha=0.5),
}


@pytest.mark.parametrize("name", list(R2_MODELS))
def test_r2_cpp_nthreads0_follows_omp_env_and_oversubscription_is_harmless(work, name):
    kv = R2_MODELS[name]
    base = _cpp_walk(work, work / "big.csv", name, dict(kv, n_threads=1), "t1")[:2]
    for tag, threads_cfg, omp in (("all_omp1", 0, 1), ("all_omp12", 0, 12), ("t64", 64, None)):
        got = _cpp_walk(work, work / "big.csv", name, dict(kv, n_threads=threads_cfg), tag, omp)[:2]
        assert got == base, f"{name}: output with {tag} differs from n_threads=1"


@pytest.mark.parametrize("name", ["gbm30", "logit_inner_cv"])
def test_r2_cpp_repeated_12_thread_runs_are_identical(work, name):
    kv = dict(R2_MODELS[name], n_threads=12)
    first = _cpp_walk(work, work / "big.csv", name, kv, "rep0")[:2]
    for k in range(1, 5):
        assert _cpp_walk(work, work / "big.csv", name, kv, f"rep{k}")[:2] == first, \
            f"{name}: 12-thread run {k} differs from run 0 (possible data race)"


def test_r2_python_big_ridge_njobs_1_6_all_identical(work):
    blobs = {}
    for nj in (1, 6, 0):
        cfg = work / f"r2_py_ridge_{nj}.txt"
        write_config(cfg, model="ridge", n_threads=nj)
        preds, coefs = work / f"r2_py_ridge_{nj}.csv", work / f"r2_py_ridge_{nj}_co.csv"
        py("walkforward", "--data", work / "big.csv", "--config", cfg, "--out", preds, "--coefs", coefs)
        blobs[nj] = (preds.read_bytes(), coefs.read_bytes())
    assert blobs[6] == blobs[1], "Python ridge 150x20: n_jobs=6 differs from n_jobs=1"
    assert blobs[0] == blobs[1], "Python ridge 150x20: n_jobs=0 (all cores) differs from n_jobs=1"


def test_r2_cpp_memory_small_and_linear_in_reps(work):
    """bootstrap/permtest keep two doubles per rep (16 bytes) -> 10x the reps should add
    only ~1.5 MB. pbo keeps one double + one 8-int combo per combination."""
    peaks = {}
    for reps in (10_000, 100_000):
        _, peaks[("boot", reps)] = cpp("bootstrap", "--series", work / "series.csv", "--block", 10,
                                       "--reps", reps, "--seed", 1, "--out", work / f"r2_mem_b{reps}.csv")
        _, peaks[("perm", reps)] = cpp("permtest", "--x", work / "x.csv", "--y", work / "y.csv",
                                       "--reps", reps, "--seed", 1, "--out", work / f"r2_mem_p{reps}.csv")
    for S in (16, 18):
        _, peaks[("pbo", S)] = cpp("pbo", "--matrix", work / "matrix.csv", "--S", S,
                                   "--out", work / f"r2_mem_pbo{S}.csv", omp_threads=12)
    print("C++ peak MB:", {k: round(v, 1) for k, v in peaks.items()})
    if any(math.isnan(v) for v in peaks.values()):
        pytest.skip("peak memory not measurable on this platform")
    assert max(peaks.values()) < 100, f"unexpectedly large peak memory: {peaks}"
    assert peaks[("boot", 100_000)] - peaks[("boot", 10_000)] < 10
    assert peaks[("perm", 100_000)] - peaks[("perm", 10_000)] < 10


def test_r2_cpp_scaling_is_not_pathological(work):
    """Each walk-forward row refits on up to N rows, so total work grows ~N^2 (gbm: N^2 log N).
    Doubling rows should cost ~4-5x, not 8x+ (which would hint at an avoidable O(N^3)).
    pbo time should grow ~linearly with the number of combinations (C(18,9)/C(16,8) = 3.78).
    Best of 2 runs each, single thread, to damp noise from other jobs on the machine."""
    write_dataset_csv(make_dataset(n_features=20, seed=42, start_month="1999-01", end_month="2024-06",
                                   y_mode="logit_friendly"), work / "big300.csv")
    kv = dict(model="gbm", gbm_n_trees=30, n_threads=1)
    t150 = min(_cpp_walk(work, work / "big.csv", "sc150", kv, f"r{k}")[2] for k in range(2))
    t300 = min(_cpp_walk(work, work / "big300.csv", "sc300", kv, f"r{k}")[2] for k in range(2))
    tp16 = min(cpp("pbo", "--matrix", work / "matrix.csv", "--S", 16, "--out", work / "r2_sc16.csv",
                   omp_threads=1)[0] for _ in range(2))
    tp18 = min(cpp("pbo", "--matrix", work / "matrix.csv", "--S", 18, "--out", work / "r2_sc18.csv",
                   omp_threads=1)[0] for _ in range(2))
    print(f"gbm walkforward 150 rows {t150:.3f}s, 300 rows {t300:.3f}s (x{t300 / t150:.2f}); "
          f"pbo S16 {tp16:.3f}s, S18 {tp18:.3f}s (x{tp18 / tp16:.2f})")
    assert t300 / t150 < 8.0
    assert tp18 / tp16 < 6.0
